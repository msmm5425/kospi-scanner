from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import time
from datetime import datetime
from typing import Any

from config.settings import (
    KST,
    classify_market_session,
    get_dynamic_min_trading_val_krw,
    get_intraday_turnover_scale,
    sanitize_public_log,
    settings,
)
from engines.auto_learner import check_learned_guards
from engines.scanner_loop import (
    _LoopSessionCacheProvider,
    _git_sync_commit_signals,
    _git_sync_pull,
    run_loop_mode,
)
from engines.scanner_tracks import (
    _TRACK_SHORT_SUFFIX,
    _build_signal_record,
    _evaluate_candidate_tracks,
    _evaluate_priority_tracks,
)
from indicators.orderflow_shield import evaluate_krx_orderflow_shield
from indicators.technicals import compute_indicators, evaluate_intraday_confirmation, evaluate_weekly_mtf
from notify.telegram_bot import TelegramNotifier
from providers.base import MarketDataProvider, get_market_index_ohlcv
from risk.krx_tick import round_to_tick
from risk.rr_geometry import evaluate_rr_geometry
from storage.repo import StorageRepo, repo as default_repo
from strategies.common_gate import evaluate_common_gate

logger = logging.getLogger(__name__)


def run_scan(
    provider: MarketDataProvider,
    storage: StorageRepo | None = None,
    notifier: TelegramNotifier | None = None,
    now_kst: datetime | None = None,
    dry_run: bool = False,
    min_trading_val_override: int | None = None,
    send_notifications: bool = True,
    origin: str = "LIVE",
    learning_profile_override: dict[str, Any] | None = None,
    session_override: str | None = None,
) -> dict[str, Any]:
    """장전/정규장/장후 코스피 1:3 스윙 스캔 실행 (프리·애프터장도 정규장 기준 타점 산출)."""
    t_start = time.time()
    store = storage or default_repo
    bot = notifier or TelegramNotifier(dry_run=dry_run)
    eff_now = now_kst or datetime.now(tz=KST)
    today_kst = eff_now.strftime("%Y-%m-%d")
    session_type = (session_override or classify_market_session(eff_now)).upper()

    learning_profile = learning_profile_override or store.load_learning_profile()
    adaptive = learning_profile.get("adaptive_params") or {}
    promoted_track_d = learning_profile.get("promoted_track_d_patterns") or []
    dynamic_dna_formula = learning_profile.get("dynamic_dna_formula") or {}
    toxic_patterns = learning_profile.get("toxic_patterns") or {}
    learned_guards = learning_profile.get("learned_guards") or {}

    universe = provider.get_universe()
    markets_in_universe = {str(u.get("market") or "KOSPI").upper() for u in universe} or {"KOSPI"}

    index_df = get_market_index_ohlcv(provider, bars=settings.index_bars, market="KOSPI")
    index_by_market: dict[str, Any] = {"KOSPI": index_df}
    if "KOSDAQ" in markets_in_universe:
        index_by_market["KOSDAQ"] = get_market_index_ohlcv(provider, bars=settings.index_bars, market="KOSDAQ")
        if index_df.empty and not index_by_market["KOSDAQ"].empty:
            index_df = index_by_market["KOSDAQ"]

    trading_dates = index_df["date"].astype(str).tolist() if not index_df.empty else []
    # 프리장은 당일 정규장 개장 전이므로 오늘 날짜로 시그널 ID·쿨다운 관리 (전략 평가는 T-1 정규장 일봉 기준)
    if session_type == "PREMARKET":
        signal_date = today_kst
        if signal_date not in trading_dates:
            trading_dates = [*trading_dates, signal_date]
    else:
        signal_date = trading_dates[-1] if trading_dates else today_kst

    stats: dict[str, int] = {
        "universe_count": len(universe),
        "pre_filtered_out": 0,
        "cooldown_skipped": 0,
        "safety_rejected": 0,
        "gate_rejected": 0,
        "strategy_rejected": 0,
        "rr_rejected": 0,
        "matched_count": 0,
        "new_signals_saved": 0,
        "inspect_errors": 0,
    }
    captured_signals: list[dict[str, Any]] = []
    rr_rejections: list[dict[str, Any]] = []
    near_misses: list[dict[str, Any]] = []
    error_samples: list[str] = []
    candidates: list[dict[str, Any]] = []
    signals_snapshot = store.get_signals() if hasattr(store, "get_signals") else None

    for item in universe:
        code = str(item["code"]).zfill(6)
        name = str(item["name"]).strip()
        item_market = str(item.get("market") or "KOSPI").upper()
        item_min_tval = (
            int(min_trading_val_override)
            if min_trading_val_override is not None
            else get_dynamic_min_trading_val_krw(eff_now, market=item_market)
        )
        marcap = float(item.get("marcap", 0.0))
        u_tval = float(item.get("trading_val", 0.0))
        u_chg = float(item.get("chg_pct", 0.0))

        max_cap_krw = (
            settings.kosdaq_max_marcap_krw if item_market == "KOSDAQ" else settings.max_marcap_krw
        )
        if marcap > 0 and max_cap_krw > 0 and marcap > max_cap_krw:
            stats["pre_filtered_out"] += 1
            continue

        # 유니버스 스냅샷 단계 사전 가지치기 (시총 대비 회전율 예외 포함, 불필요한 API 호출 절감)
        u_turn_mc_pct = (u_tval / marcap) * 100.0 if (u_tval > 0 and marcap > 0) else 0.0
        tval_mult = 0.85 if session_type == "AFTERMARKET" else 0.5
        pre_turn_ok = (
            min_trading_val_override is None
            and marcap > 0
            and u_tval >= (settings.turnover_exception_abs_floor_krw * tval_mult)
            and u_turn_mc_pct >= (settings.min_turnover_marcap_ratio_pct * 0.85)
        )
        tval_floor = item_min_tval * tval_mult
        if u_tval > 0 and u_tval < tval_floor and not pre_turn_ok:
            stats["pre_filtered_out"] += 1
            continue
        if session_type == "AFTERMARKET" and u_chg != 0.0 and (
            u_chg < (settings.min_chg_pct - 0.5) or u_chg > (settings.max_chg_pct + 0.5)
        ):
            stats["pre_filtered_out"] += 1
            continue
        if session_type == "REGULAR" and u_chg != 0.0 and (u_chg < -1.0 or u_chg > (settings.max_chg_pct + 1.0)):
            stats["pre_filtered_out"] += 1
            continue

        in_cd, cd_reason = store.is_in_cooldown(
            code=code,
            target_date=signal_date,
            trading_dates=trading_dates,
            cooldown_days=settings.cooldown_trading_days,
            signals_cache=signals_snapshot,
            exclude_bootstrap=(str(origin or "LIVE").upper() != "BOOTSTRAP"),
        )
        if in_cd:
            stats["cooldown_skipped"] += 1
            logger.debug("Cooldown skip %s (%s): %s", name, code, cd_reason)
            continue

        candidates.append(
            {
                "code": code,
                "name": name,
                "market": item_market,
                "eff_min_tval": item_min_tval,
                "using_default_tval": min_trading_val_override is None,
                "marcap": marcap,
                "u_tval": u_tval,
                "u_price": float(item.get("price") or 0.0),
            }
        )

    def _inspect_candidate(cand: dict[str, Any]) -> dict[str, Any]:
        code = cand["code"]
        name = cand["name"]
        item_market = cand["market"]
        cand_min_tval = cand["eff_min_tval"]
        marcap = cand["marcap"]
        u_tval = cand["u_tval"]
        mkt_index_df = index_by_market.get(item_market, index_df)

        safety = provider.get_safety_status(code)
        if not safety.get("is_safe", False):
            logger.debug("Safety skip %s (%s): %s", name, code, safety.get("reject_reason"))
            return {"outcome": "safety_rejected"}

        if session_type in {"REGULAR", "AFTERMARKET"}:
            s_tval = float(safety.get("trading_val") or 0.0)
            s_chg = float(safety.get("chg_pct") or 0.0)
            s_price = float(safety.get("price") or 0.0)
            s_open = float(safety.get("open") or 0.0)
            s_high = float(safety.get("high") or 0.0)
            s_low = float(safety.get("low") or 0.0)
            s_turn_mc_pct = (s_tval / marcap) * 100.0 if (s_tval > 0 and marcap > 0) else 0.0
            s_turn_ok = (
                cand.get("using_default_tval", True)
                and marcap > 0
                and s_tval >= (settings.turnover_exception_abs_floor_krw * 0.95)
                and s_turn_mc_pct >= (settings.min_turnover_marcap_ratio_pct * 0.95)
            )
            if s_tval > 0 and s_tval < (cand_min_tval * 0.95) and not s_turn_ok:
                return {"outcome": "gate_rejected"}
            if s_chg != 0.0 and (s_chg < (settings.min_chg_pct - 0.15) or s_chg > (settings.max_chg_pct + 0.15)):
                return {"outcome": "gate_rejected"}
            if s_open > 0 and s_price > 0 and s_price <= s_open:
                return {"outcome": "gate_rejected"}
            if s_high > s_low > 0 and s_price > 0:
                max_wick = float(adaptive.get("max_upper_wick_ratio") or settings.max_upper_wick_ratio)
                s_wick = (s_high - s_price) / (s_high - s_low)
                if s_wick > (max_wick + 0.03):
                    return {"outcome": "gate_rejected"}

        df_raw = provider.get_daily_ohlcv(code, bars=settings.ohlcv_bars)
        if session_type == "PREMARKET" and not df_raw.empty:
            # 프리장은 직전 완료 정규장(T-1) 일봉만으로 전략·타점 검증
            df_raw = df_raw[df_raw["date"] < today_kst].reset_index(drop=True)

        if session_type == "REGULAR" and not df_raw.empty:
            live_tval = float(safety.get("trading_val") or u_tval)
            live_price = float(safety.get("price") or cand["u_price"] or 0.0)
            if str(df_raw["date"].iloc[-1]) == signal_date and live_price > 0:
                last_i = df_raw.index[-1]
                df_raw.loc[last_i, "close"] = live_price
                s_open = float(safety.get("open") or 0.0)
                s_high = float(safety.get("high") or 0.0)
                s_low = float(safety.get("low") or 0.0)
                s_vol = float(safety.get("volume") or 0.0)
                if s_open > 0:
                    df_raw.loc[last_i, "open"] = s_open
                df_raw.loc[last_i, "high"] = max(float(df_raw.loc[last_i, "high"]), live_price, s_high)
                low_candidates = [v for v in (float(df_raw.loc[last_i, "low"]), live_price, s_low) if v > 0]
                if low_candidates:
                    df_raw.loc[last_i, "low"] = min(low_candidates)
                if s_vol > 0:
                    df_raw.loc[last_i, "volume"] = max(float(df_raw.loc[last_i, "volume"]), s_vol)
                if live_tval > 0:
                    df_raw.loc[last_i, "amount"] = live_tval
        else:
            live_tval = float(df_raw["amount"].iloc[-1]) if not df_raw.empty else u_tval
            live_price = float(df_raw["close"].iloc[-1]) if not df_raw.empty else float(safety.get("price") or 0.0)

        df_ind = compute_indicators(df_raw)
        if df_ind.empty or len(df_ind) < 25:
            return {"outcome": "gate_rejected"}

        # 프리장/애프터장에서도 entry_price 및 모든 기술 지표는 정규장 일봉 기준 고정
        entry_price = (
            live_price
            if (session_type == "REGULAR" and live_price > 0)
            else float(df_ind["close"].iloc[-1])
        )
        eval_tval = (
            live_tval
            if (session_type == "REGULAR" and live_tval > 0)
            else float(df_ind["amount"].iloc[-1])
        )
        gate_res = evaluate_common_gate(
            df=df_ind,
            index_df=mkt_index_df,
            trading_val=eval_tval,
            marcap_krw=marcap,
            now_kst=eff_now,
            min_trading_val_override=None if cand.get("using_default_tval", True) else cand_min_tval,
            max_upper_wick_override=adaptive.get("max_upper_wick_ratio"),
            max_disparity_override=adaptive.get("max_disparity_20_pct"),
            market=item_market,
        )
        rs_only_failed = bool(gate_res.get("rs_only_failed", False))
        if not gate_res["passed"] and not rs_only_failed:
            return {"outcome": "gate_rejected"}

        supply = provider.get_investor_supply(code, days=settings.supply_days)
        passed_tracks, track_diags = _evaluate_candidate_tracks(
            df_ind,
            supply,
            adaptive_params=adaptive,
            promoted_track_d=promoted_track_d,
            dna_formula=dynamic_dna_formula,
            allow_floor_reversal=rs_only_failed,
            market_regime=gate_res["market_regime"],
            rs_20d=float(gate_res["metrics"].get("rs_20d_diff", 0.0)),
            marcap_krw=marcap,
        )
        if rs_only_failed:
            passed_tracks = [t for t in passed_tracks if t["track"] == "TRACK_E_SFP"]
            if not passed_tracks:
                return {"outcome": "gate_rejected"}
        if not passed_tracks:
            best_diag = max(
                track_diags,
                key=lambda d: (
                    int(d.get("passed_count", 0)) / max(1, int(d.get("total_checks", 1))),
                    int(d.get("passed_count", 0)),
                ),
                default=None,
            )
            near_item = None
            if best_diag and int(best_diag.get("passed_count", 0)) >= max(1, int(best_diag.get("total_checks", 1)) - 2):
                near_item = {
                    "code": code,
                    "name": name,
                    "market": item_market,
                    "price": int(round(entry_price)),
                    "chg_pct": gate_res["metrics"]["chg_pct"],
                    "track": best_diag.get("track_label") or best_diag.get("track"),
                    "passed_count": int(best_diag.get("passed_count", 0)),
                    "total_checks": int(best_diag.get("total_checks", 1)),
                    "reasons": best_diag.get("failed_reasons") or [],
                }
            return {"outcome": "strategy_rejected", "near_miss": near_item}

        # 동시 통과 트랙 전수 검증 (1순위 트랙이 주봉/독성/R:R 탈락 시 차선 유효 트랙 자동 폴백)
        ppo_1d_val = float(df_ind["ppo"].iloc[-1]) if "ppo" in df_ind.columns else 0.0
        turn_mc_pct = float(gate_res["metrics"].get("turn_mc_pct") or 0.0)
        base_min_rr = float(adaptive.get("min_projected_rr", settings.min_projected_rr))

        selected_track: dict[str, Any] | None = None
        selected_weekly_mtf: dict[str, Any] | None = None
        selected_rr: dict[str, Any] | None = None
        last_reject_resp: dict[str, Any] | None = None

        for cand_track in passed_tracks:
            wk_mtf = evaluate_weekly_mtf(df_ind, track=cand_track["track"])
            if not wk_mtf.get("allow", True):
                last_reject_resp = last_reject_resp or {
                    "outcome": "strategy_rejected",
                    "near_miss": {
                        "code": code,
                        "name": name,
                        "market": item_market,
                        "price": int(round(entry_price)),
                        "chg_pct": gate_res["metrics"]["chg_pct"],
                        "track": cand_track.get("track_label") or cand_track["track"],
                        "passed_count": int(cand_track.get("passed_count", 0)),
                        "total_checks": int(cand_track.get("total_checks", 1)),
                        "reasons": [f"주봉 MTF 차단: {wk_mtf.get('block_reason') or '주봉 과열/급락'}"],
                    },
                }
                continue

            ppo_1w_val = float(wk_mtf.get("ppo_1w") or 0.0)
            if bool(getattr(settings, "enable_turnover_or_weekly_ppo_filter", True)) and marcap > 0:
                base_min_turn = float(getattr(settings, "min_momentum_turnover_pct", 1.0))
                turn_scale = (
                    get_intraday_turnover_scale(eff_now)
                    if (session_type == "REGULAR" and str(origin or "LIVE").upper() != "BOOTSTRAP")
                    else 1.0
                )
                eff_min_turn = round(base_min_turn * turn_scale, 3)
                if turn_mc_pct < eff_min_turn and ppo_1w_val <= 0.0:
                    last_reject_resp = last_reject_resp or {
                        "outcome": "strategy_rejected",
                        "near_miss": {
                            "code": code,
                            "name": name,
                            "market": item_market,
                            "price": int(round(entry_price)),
                            "chg_pct": gate_res["metrics"]["chg_pct"],
                            "track": cand_track.get("track_label") or cand_track["track"],
                            "passed_count": int(cand_track.get("passed_count", 0)),
                            "total_checks": int(cand_track.get("total_checks", 1)),
                            "reasons": [
                                f"에너지·주봉추세 미달 (시총회전율 {turn_mc_pct:.2f}% < {eff_min_turn:.2f}% & 1W PPO {ppo_1w_val:+.2f}% <= 0)"
                            ],
                        },
                    }
                    continue

            tr_group = "TRACK_D" if cand_track["track"].startswith("TRACK_D") else cand_track["track"]
            if tr_group == "TRACK_D" and ppo_1d_val < 0.0 and marcap > 0 and turn_mc_pct < 0.8:
                last_reject_resp = last_reject_resp or {
                    "outcome": "strategy_rejected",
                    "near_miss": {
                        "code": code,
                        "name": name,
                        "market": item_market,
                        "price": int(round(entry_price)),
                        "chg_pct": gate_res["metrics"]["chg_pct"],
                        "track": cand_track.get("track_label") or cand_track["track"],
                        "passed_count": int(cand_track.get("passed_count", 0)),
                        "total_checks": int(cand_track.get("total_checks", 1)),
                        "reasons": [
                            f"Track D 이중 약체 제외 (일봉PPO {ppo_1d_val:+.2f}% < 0 & 시총회전율 {turn_mc_pct:.2f}% < 0.8%)"
                        ],
                    },
                }
                continue

            toxic_key = f"{tr_group}|{gate_res['market_regime']}"
            toxic_meta = toxic_patterns.get(toxic_key) or toxic_patterns.get(tr_group)
            if toxic_meta and toxic_meta.get("blocked"):
                last_reject_resp = last_reject_resp or {
                    "outcome": "strategy_rejected",
                    "near_miss": {
                        "code": code,
                        "name": name,
                        "market": item_market,
                        "price": int(round(entry_price)),
                        "chg_pct": gate_res["metrics"]["chg_pct"],
                        "track": cand_track.get("track_label") or cand_track["track"],
                        "passed_count": int(cand_track.get("passed_count", 0)),
                        "total_checks": int(cand_track.get("total_checks", 1)),
                        "reasons": [f"베이지안 독성패턴 차단 ({toxic_meta.get('reason') or toxic_key})"],
                    },
                }
                continue

            guard_blocked, guard_reason = check_learned_guards(
                learned_guards=learned_guards,
                track=cand_track["track"],
                sub_mode=str((cand_track.get("metrics") or {}).get("sub_mode") or "DEFAULT"),
                market=item_market,
                marcap_uk=float(gate_res["metrics"].get("marcap_uk") or 0.0),
                rs_20d=float(gate_res["metrics"].get("rs_20d_diff", 0.0)),
                as_of_date=signal_date,
            )
            if guard_blocked:
                last_reject_resp = last_reject_resp or {
                    "outcome": "strategy_rejected",
                    "near_miss": {
                        "code": code,
                        "name": name,
                        "market": item_market,
                        "price": int(round(entry_price)),
                        "chg_pct": gate_res["metrics"]["chg_pct"],
                        "track": cand_track.get("track_label") or cand_track["track"],
                        "passed_count": int(cand_track.get("passed_count", 0)),
                        "total_checks": int(cand_track.get("total_checks", 1)),
                        "reasons": [f"학습 마이크로가드 차단 ({guard_reason})"],
                    },
                }
                continue

            t_risk_mult = float((adaptive.get("track_risk_mult") or {}).get(tr_group, 1.0))
            if gate_res["market_regime"] == "WEAK":
                eff_min_rr = max(base_min_rr, float(adaptive.get("weak_regime_min_rr", settings.weak_regime_min_rr)))
                eff_risk_mult = t_risk_mult * float(adaptive.get("weak_regime_risk_mult", 1.0))
            else:
                eff_min_rr = base_min_rr
                eff_risk_mult = t_risk_mult

            rr_cand = evaluate_rr_geometry(
                df=df_ind,
                entry_price=entry_price,
                invalidation_raw=float(cand_track["invalidation_raw"]),
                track=cand_track["track"],
                impulse_start_idx=(cand_track.get("metrics") or {}).get("anchor_idx"),
                min_rr_override=eff_min_rr,
                risk_mult=eff_risk_mult,
                market_regime=gate_res["market_regime"],
            )
            if not rr_cand["passed"]:
                last_reject_resp = {
                    "outcome": "rr_rejected",
                    "rr_rejection": {
                        "code": code,
                        "name": name,
                        "market": item_market,
                        "track": cand_track["track"],
                        "reason": rr_cand["reject_reason"],
                        "risk_pct": rr_cand["risk_pct"],
                        "clear_upside_pct": rr_cand["clear_upside_pct"],
                        "projected_rr": rr_cand["projected_rr"],
                    },
                }
                continue

            selected_track = cand_track
            selected_weekly_mtf = wk_mtf
            selected_rr = rr_cand
            break

        if selected_track is None or selected_weekly_mtf is None or selected_rr is None:
            return last_reject_resp or {"outcome": "strategy_rejected", "near_miss": None}

        passed_track = selected_track
        weekly_mtf = selected_weekly_mtf
        rr_res = selected_rr

        session_info: dict[str, Any] = {
            "session": session_type,
            "captured_time_kst": eff_now.strftime("%H:%M KST"),
            "regular_ref_date": str(df_ind["date"].iloc[-1]),
            "regular_entry_price": rr_res["entry_price"],
            "max_entry_price": rr_res["max_entry_price"],
            "ext_ref_price": None,
            "ext_gap_vs_regular_pct": None,
            "ext_market_code": None,
        }
        if session_type in {"PREMARKET", "AFTERMARKET"}:
            ext_q = provider.get_session_quote(code, session=session_type)
            if ext_q and float(ext_q.get("price") or 0) > 0:
                ext_p = float(ext_q["price"])
                reg_p = float(rr_res["entry_price"])
                gap_vs_reg = round(((ext_p - reg_p) / reg_p) * 100.0, 2) if reg_p > 0 else 0.0
                session_info.update(
                    {
                        "ext_ref_price": int(round(ext_p)),
                        "ext_gap_vs_regular_pct": gap_vs_reg,
                        "ext_market_code": ext_q.get("market_code"),
                    }
                )
                max_p = float(rr_res["max_entry_price"])
                # 프리장에서 이미 정규장 1:3 R:R 추격 상한선 이상 과도 갭상승한 경우 사전 배제
                if session_type == "PREMARKET" and ext_p > max_p * (
                    1.0 + settings.premarket_max_gap_over_ceiling_pct / 100.0
                ):
                    return {
                        "outcome": "rr_rejected",
                        "rr_rejection": {
                            "code": code,
                            "name": name,
                            "market": item_market,
                            "track": passed_track["track"],
                            "reason": f"프리장 갭과열 ({int(ext_p):,}원 > 정규장 상한 {int(max_p):,}원)",
                            "risk_pct": rr_res["risk_pct"],
                            "clear_upside_pct": rr_res["clear_upside_pct"],
                            "projected_rr": rr_res["projected_rr"],
                        },
                    }

        # 최종 후보(전략+주봉+R:R 통과)에 한해 1분봉->5분봉 MSS 및 장중 VWAP 하위프레임 검증
        if session_type in {"REGULAR", "AFTERMARKET"}:
            target_hhmmss = eff_now.strftime("%H%M%S") if session_type == "REGULAR" else "153000"
            df_1m = provider.get_intraday_ohlcv(code, target_hhmmss=target_hhmmss, max_pages=3)
            # KIS 실시간 누적 대금/거래량 및 전일 고가가 있으면 90분 슬라이스 대신 전일 실제 VWAP·고점 전달
            s_vol = float(safety.get("volume") or 0.0)
            s_tval = float(safety.get("trading_val") or 0.0)
            full_vwap = (s_tval / s_vol) if (s_vol > 0 and s_tval > 0) else None
            full_high = float(safety.get("high") or 0.0) or None
            intraday_res = evaluate_intraday_confirmation(
                df_1m,
                full_day_vwap=full_vwap,
                full_day_high=full_high,
            )
            if not intraday_res.get("passed", True):
                return {
                    "outcome": "rr_rejected",
                    "rr_rejection": {
                        "code": code,
                        "name": name,
                        "market": item_market,
                        "track": passed_track["track"],
                        "reason": f"하위프레임 이탈 ({intraday_res.get('reason') or '5m MSS/VWAP 미충족'})",
                        "risk_pct": rr_res["risk_pct"],
                        "clear_upside_pct": rr_res["clear_upside_pct"],
                        "projected_rr": rr_res["projected_rr"],
                    },
                }
            # KRX Long-Only 오더플로우 방패 입구 Veto (최종 통과 후보에 한해 FHKST01010300 실제 체결강도 보강 조회)
            of_safety = dict(safety)
            if of_safety.get("exec_strength") is None and hasattr(provider, "get_execution_strength"):
                live_cttr = provider.get_execution_strength(code)
                if live_cttr is not None and live_cttr > 0.0:
                    of_safety["exec_strength"] = live_cttr
            of_res = evaluate_krx_orderflow_shield(
                safety=of_safety,
                intraday=intraday_res,
                supply=supply,
                market_regime=gate_res["market_regime"],
            )
            if of_res.get("veto_entry"):
                return {
                    "outcome": "rr_rejected",
                    "rr_rejection": {
                        "code": code,
                        "name": name,
                        "market": item_market,
                        "track": passed_track["track"],
                        "reason": f"오더플로우 방패 차단 ({of_res.get('reason') or of_res.get('state')})",
                        "risk_pct": rr_res["risk_pct"],
                        "clear_upside_pct": rr_res["clear_upside_pct"],
                        "projected_rr": rr_res["projected_rr"],
                    },
                }
        else:
            intraday_res = {
                "available": False,
                "passed": True,
                "vwap_ok": None,
                "mss_5m_ok": None,
                "vwap_price": 0.0,
                "reason": "프리장(전일 기준)",
                "status_tag": "1W·1D검증(프리장)",
            }
            of_res = {"state": "NEUTRAL", "summary_badge": ""}

        mtf_parts = [p for p in (weekly_mtf.get("weekly_tag"), intraday_res.get("status_tag")) if p]
        mtf_info = {
            "ppo_1w": weekly_mtf.get("ppo_1w", 0.0),
            "weekly_tag": weekly_mtf.get("weekly_tag", ""),
            "mtf_status": " | ".join(mtf_parts),
            "orderflow_state": str(of_res.get("state") or "NEUTRAL"),
            "orderflow_badge": str(of_res.get("summary_badge") or ""),
            "exec_strength": of_res.get("exec_strength"),
            "program_net_qty": of_res.get("program_net_qty"),
            "frgn_intraday_qty": of_res.get("frgn_intraday_qty"),
            "intraday_buy_vol_pct": of_res.get("intraday_buy_vol_pct"),
            "intraday_vwap_ok": intraday_res.get("vwap_ok"),
            "intraday_mss_5m_ok": intraday_res.get("mss_5m_ok"),
        }
        session_info["mtf_status"] = mtf_info["mtf_status"]

        sig = _build_signal_record(
            signal_date=signal_date,
            code=code,
            name=name,
            track_res=passed_track,
            rr_res=rr_res,
            gate_res=gate_res,
            supply=supply,
            df_ind=df_ind,
            origin=origin,
            learning_profile=learning_profile,
            session_info=session_info,
            market=item_market,
            mtf_info=mtf_info,
        )
        return {"outcome": "matched", "signal": sig}

    def _safe_inspect(cand: dict[str, Any]) -> dict[str, Any]:
        try:
            return _inspect_candidate(cand)
        except Exception as exc:
            safe_msg = sanitize_public_log(exc)[:120]
            err_tag = f"{cand.get('name', '?')}({cand.get('code', '?')}): {type(exc).__name__}: {safe_msg}"
            logger.warning("종목 점검 중 예외 발생 [%s] -> 스킵: %s", cand.get("code"), safe_msg)
            return {"outcome": "inspect_error", "error": err_tag}

    max_workers = 1 if (len(candidates) <= 1 or provider.provider_name in {"mock", "bootstrap_slice"}) else min(6, len(candidates))
    if max_workers <= 1:
        results = [_safe_inspect(c) for c in candidates]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_safe_inspect, candidates))

    for out in results:
        kind = out["outcome"]
        if kind == "safety_rejected":
            stats["safety_rejected"] += 1
        elif kind == "gate_rejected":
            stats["gate_rejected"] += 1
        elif kind == "strategy_rejected":
            stats["strategy_rejected"] += 1
            if out.get("near_miss"):
                near_misses.append(out["near_miss"])
        elif kind == "rr_rejected":
            stats["rr_rejected"] += 1
            rr_rejections.append(out["rr_rejection"])
        elif kind == "matched":
            stats["matched_count"] += 1
            sig = out["signal"]
            captured_signals.append(sig)
            is_new = True if dry_run else store.upsert_signal(sig)
            if is_new:
                stats["new_signals_saved"] += 1
                if send_notifications:
                    bot.send_signal_alert(sig)
        elif kind == "inspect_error":
            stats["inspect_errors"] += 1
            if len(error_samples) < 5 and out.get("error"):
                error_samples.append(str(out["error"]))

    captured_signals.sort(key=lambda s: s["rr_geometry"]["projected_rr"], reverse=True)
    near_misses.sort(
        key=lambda m: (m["passed_count"] / max(1, m["total_checks"]), m["passed_count"], m["chg_pct"]),
        reverse=True,
    )
    return {
        "signal_date": signal_date,
        "session": session_type,
        "provider": provider.provider_name,
        "markets": sorted(markets_in_universe),
        "stats": stats,
        "signals": captured_signals,
        "rr_rejections": rr_rejections,
        "near_misses": near_misses[:10],
        "error_samples": error_samples,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
