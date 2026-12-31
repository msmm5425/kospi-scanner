from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import subprocess
import threading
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
from indicators.orderflow_shield import evaluate_krx_orderflow_shield
from indicators.technicals import compute_indicators, evaluate_intraday_confirmation, evaluate_weekly_mtf
from notify.telegram_bot import TelegramNotifier
from providers.base import MarketDataProvider, get_market_index_ohlcv
from risk.krx_tick import round_to_tick
from risk.rr_geometry import evaluate_rr_geometry
from storage.repo import StorageRepo, repo as default_repo
from strategies.common_gate import evaluate_common_gate
from strategies.track_a_vcp import evaluate_track_a
from strategies.track_b_pullback import evaluate_track_b
from strategies.track_c_turnaround import evaluate_track_c
from strategies.track_d_learned import evaluate_track_d
from strategies.track_e_sfp import evaluate_track_e

logger = logging.getLogger(__name__)

_TRACK_SHORT_SUFFIX = {
    "TRACK_A_VCP": "A",
    "TRACK_B_PULLBACK": "B",
    "TRACK_C_TURNAROUND": "C",
    "TRACK_E_SFP": "E",
}


def _evaluate_candidate_tracks(
    df_ind,
    supply: dict[str, Any],
    adaptive_params: dict[str, Any] | None = None,
    promoted_track_d: list[str] | None = None,
    dna_formula: dict[str, Any] | None = None,
    allow_floor_reversal: bool = False,
    market_regime: str = "NORMAL",
    rs_20d: float | None = None,
    marcap_krw: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """우선순위 Track A -> B -> C -> E -> D 전 트랙을 평가해 통과 후보 목록 전체와 진단 목록을 반환."""
    adaptive = adaptive_params or {}
    disabled = {str(t).upper() for t in (adaptive.get("disabled_tracks") or [])}
    if not bool(getattr(settings, "enable_track_c", False)):
        disabled.add("TRACK_C_TURNAROUND")
    dry_max = adaptive.get("track_a_dry_vol_ratio_max")

    passed_list: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    if allow_floor_reversal:
        if "TRACK_E_SFP" not in disabled:
            res_e = evaluate_track_e(df_ind, supply)
            diagnostics.append(res_e)
            if res_e["passed"]:
                passed_list.append(res_e)
        return passed_list, diagnostics

    if "TRACK_A_VCP" not in disabled:
        res_a = evaluate_track_a(df_ind, supply, dry_vol_ratio_max=dry_max)
        diagnostics.append(res_a)
        if res_a["passed"]:
            passed_list.append(res_a)
    if "TRACK_B_PULLBACK" not in disabled:
        res_b = evaluate_track_b(df_ind, supply)
        diagnostics.append(res_b)
        if res_b["passed"]:
            passed_list.append(res_b)
    if "TRACK_C_TURNAROUND" not in disabled:
        res_c = evaluate_track_c(
            df_ind,
            supply,
            market_regime=market_regime,
            rs_20d=float(rs_20d) if rs_20d is not None else 0.0,
        )
        diagnostics.append(res_c)
        if res_c["passed"]:
            passed_list.append(res_c)
    if "TRACK_E_SFP" not in disabled:
        res_e = evaluate_track_e(df_ind, supply)
        diagnostics.append(res_e)
        if res_e["passed"]:
            passed_list.append(res_e)
    if "TRACK_D" not in disabled and (promoted_track_d or (dna_formula and dna_formula.get("enabled"))):
        res_d = evaluate_track_d(
            df_ind,
            supply,
            promoted_patterns=promoted_track_d,
            dna_formula=dna_formula,
            rs_20d=rs_20d,
            marcap_krw=marcap_krw,
        )
        diagnostics.append(res_d)
        if res_d["passed"]:
            passed_list.append(res_d)
    return passed_list, diagnostics


def _evaluate_priority_tracks(
    df_ind,
    supply: dict[str, Any],
    adaptive_params: dict[str, Any] | None = None,
    promoted_track_d: list[str] | None = None,
    dna_formula: dict[str, Any] | None = None,
    allow_floor_reversal: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """우선순위 Track A -> B -> C -> E -> D 순서대로 평가해 첫 통과 트랙 반환."""
    passed_list, diagnostics = _evaluate_candidate_tracks(
        df_ind,
        supply,
        adaptive_params=adaptive_params,
        promoted_track_d=promoted_track_d,
        dna_formula=dna_formula,
        allow_floor_reversal=allow_floor_reversal,
    )
    return (passed_list[0] if passed_list else None), diagnostics


def _build_signal_record(
    signal_date: str,
    code: str,
    name: str,
    track_res: dict[str, Any],
    rr_res: dict[str, Any],
    gate_res: dict[str, Any],
    supply: dict[str, Any],
    df_ind,
    origin: str = "LIVE",
    learning_profile: dict[str, Any] | None = None,
    session_info: dict[str, Any] | None = None,
    market: str = "KOSPI",
    mtf_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    track_code = track_res["track"]
    suffix = "D" if track_code.startswith("TRACK_D") else _TRACK_SHORT_SUFFIX.get(track_code, "X")
    sig_id = f"{signal_date.replace('-', '')}_{code}_{suffix}"

    last_obv = float(df_ind["obv"].iloc[-1])
    last_obv_ma5 = float(df_ind["obv_ma5"].iloc[-1])
    sess = dict(session_info or {"session": "REGULAR"})
    mkt_norm = str(market or "KOSPI").upper()
    mtf = dict(mtf_info or {})

    record: dict[str, Any] = {
        "signal_id": sig_id,
        "signal_date": signal_date,
        "origin": origin,
        "strategy_epoch": str(getattr(settings, "strategy_epoch", "v2_combo_a")),
        "market": mkt_norm,
        "session": str(sess.get("session") or "REGULAR"),
        "code": code,
        "name": name,
        "track": track_code,
        "track_label": track_res.get("track_label", track_code),
        "entry_price": rr_res["entry_price"],
        "max_entry_price": rr_res.get("max_entry_price", rr_res["entry_price"]),
        "session_info": sess,
        "rr_geometry": {
            "invalidation_ref_price": rr_res["invalidation_ref_price"],
            "risk_pct": rr_res["risk_pct"],
            "nearest_resistance_price": rr_res["nearest_resistance_price"],
            "clear_upside_pct": rr_res["clear_upside_pct"],
            "projected_rr": rr_res["projected_rr"],
            "is_blue_sky": bool(rr_res.get("is_blue_sky", False)),
            "max_entry_price": rr_res.get("max_entry_price", rr_res["entry_price"]),
            "structural_tp_levels": list(rr_res.get("structural_tp_levels") or []),
            "tp_regime_mult": float(rr_res.get("tp_regime_mult") or 1.0),
        },
        "snapshot": {
            "market": mkt_norm,
            "sub_mode": str((track_res.get("metrics") or {}).get("sub_mode") or "DEFAULT"),
            "chg_pct": gate_res["metrics"]["chg_pct"],
            "marcap_uk": gate_res["metrics"]["marcap_uk"],
            "trading_val_uk": gate_res["metrics"]["trading_val_uk"],
            "turn_mc_pct": gate_res["metrics"].get("turn_mc_pct", 0.0),
            "turnover_override_used": bool(gate_res["metrics"].get("turnover_override_used", False)),
            "atr14_pct": gate_res["metrics"]["atr14_pct"],
            "rs_20d_diff": gate_res["metrics"]["rs_20d_diff"],
            "rs_60d_diff": gate_res["metrics"]["rs_60d_diff"],
            "vol_ratio_20d": gate_res["metrics"]["vol_ratio_20d"],
            "upper_wick_ratio": gate_res["metrics"]["upper_wick_ratio"],
            "flat_bar_pct": gate_res["metrics"].get("flat_bar_pct", 0.0),
            "weak_elastic_leader": bool(gate_res["metrics"].get("weak_elastic_leader", False)),
            "ppo_1d": round(float(df_ind["ppo"].iloc[-1]), 2) if "ppo" in df_ind.columns else 0.0,
            "ppo_1w": round(float(mtf.get("ppo_1w", 0.0)), 2),
            "weekly_tag": str(mtf.get("weekly_tag") or ""),
            "mtf_status": str(mtf.get("mtf_status") or sess.get("mtf_status") or ""),
            "orderflow_state": str(mtf.get("orderflow_state") or "NEUTRAL"),
            "orderflow_badge": str(mtf.get("orderflow_badge") or ""),
            "exec_strength": mtf.get("exec_strength"),
            "program_net_qty": mtf.get("program_net_qty"),
            "frgn_intraday_qty": mtf.get("frgn_intraday_qty"),
            "intraday_buy_vol_pct": mtf.get("intraday_buy_vol_pct"),
            "box_stealth_tags": [
                tag
                for tag in (
                    str((track_res.get("metrics") or {}).get("true_box_note") or ""),
                    str((track_res.get("metrics") or {}).get("stealth_accum_note") or ""),
                )
                if tag
            ],
            "intraday_vwap_ok": mtf.get("intraday_vwap_ok"),
            "intraday_mss_5m_ok": mtf.get("intraday_mss_5m_ok"),
            "frgn_today": int(supply.get("frgn_today", 0)),
            "orgn_today": int(supply.get("orgn_today", 0)),
            "frgn_3d": int(supply.get("frgn_3d", 0)),
            "orgn_3d": int(supply.get("orgn_3d", 0)),
            "obv_trend": "우상향" if last_obv > last_obv_ma5 else "중립",
            "market_regime": gate_res["market_regime"],
            "regime_reason": gate_res["regime_info"]["reason"],
        },
        "tracking": {
            "status": "ACTIVE",
            "days_elapsed": 0,
            "mfe_pct": 0.0,
            "mae_pct": 0.0,
            "max_r_multiple": 0.0,
            "hit_10pct": False,
            "hit_20pct": False,
            "hit_30pct": False,
            "hit_3r": False,
            "closes": {"d1": None, "d3": None, "d5": None, "d7": None, "d10": None},
        },
        "error_tags": [],
    }
    p4 = (learning_profile or {}).get("phase4_policy") or {}
    if p4.get("phase4_active") and p4.get("default_sl_pct") is not None:
        tr_group = "TRACK_D" if track_code.startswith("TRACK_D") else track_code
        sl_pct = float((p4.get("sl_pct_by_track") or {}).get(tr_group) or p4["default_sl_pct"])
        entry_p = float(rr_res["entry_price"])
        sl_price = max(
            int(rr_res["invalidation_ref_price"]),
            round_to_tick(entry_p * (1.0 + sl_pct / 100.0), mode="down"),
        )
        tps = [float(x) for x in (p4.get("tp_levels_pct") or [10.0, 20.0, 30.0])]
        record["phase4_sl_tp"] = {
            "sl_pct": round(sl_pct, 2),
            "sl_price": sl_price,
            "tp_levels": [
                {"pct": tp_pct, "price": round_to_tick(entry_p * (1.0 + tp_pct / 100.0), mode="nearest")}
                for tp_pct in tps
            ],
            "breakeven_trigger_pct": float(p4.get("breakeven_trigger_pct") or tps[0]),
        }
    return record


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


class _LoopSessionCacheProvider(MarketDataProvider):
    """--loop 연속 스캔 중 과거 150일 일봉·확정수급·지수를 캐시해 API 한도·속도를 최적화하는 래퍼."""

    def __init__(self, inner: MarketDataProvider):
        self._inner = inner
        self.provider_name = inner.provider_name
        self._lock = threading.RLock()
        self._last_session = ""
        self._last_date = ""
        self._universe_cache: dict[tuple[Any, Any], tuple[float, list[dict[str, Any]]]] = {}
        self._index_cache: dict[tuple[Any, ...], tuple[float, Any]] = {}
        self._ohlcv_cache: dict[tuple[Any, ...], tuple[float, Any]] = {}
        self._supply_cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
        self._intraday_cache: dict[tuple[Any, ...], tuple[float, Any]] = {}
        self._exec_strength_cache: dict[str, tuple[float, float | None]] = {}

    def _maybe_reset_on_transition(self, eff_now: datetime) -> None:
        curr_date = eff_now.strftime("%Y-%m-%d")
        curr_sess = classify_market_session(eff_now)
        with self._lock:
            if curr_date != self._last_date or curr_sess != self._last_session:
                self._universe_cache.clear()
                self._index_cache.clear()
                self._ohlcv_cache.clear()
                self._supply_cache.clear()
                self._intraday_cache.clear()
                self._exec_strength_cache.clear()
                if hasattr(self._inner, "clear_runtime_caches"):
                    self._inner.clear_runtime_caches()
                self._last_date = curr_date
                self._last_session = curr_sess

    def _ttl(self) -> float:
        return 900.0 if self._last_session == "REGULAR" else 3600.0

    def get_universe(self, min_cap=None, max_cap=None):
        key = (min_cap, max_cap)
        now_ts = time.time()
        ttl = 90.0 if self._last_session == "REGULAR" else 600.0
        with self._lock:
            cached = self._universe_cache.get(key)
            if cached and (now_ts - cached[0]) < ttl:
                return list(cached[1])
        items = self._inner.get_universe(min_cap=min_cap, max_cap=max_cap)
        if items:
            with self._lock:
                self._universe_cache[key] = (now_ts, list(items))
        return list(items)

    def get_safety_status(self, code: str):
        return self._inner.get_safety_status(code)

    def get_daily_ohlcv(self, code: str, bars: int = 150, end_date: str | None = None):
        key = (str(code).zfill(6), int(bars), end_date)
        now_ts = time.time()
        with self._lock:
            cached = self._ohlcv_cache.get(key)
            if cached and (now_ts - cached[0]) < self._ttl():
                return cached[1].copy()
        df = self._inner.get_daily_ohlcv(code, bars=bars, end_date=end_date)
        if df is not None and not df.empty:
            with self._lock:
                self._ohlcv_cache[key] = (now_ts, df)
        return df.copy()

    def get_investor_supply(self, code: str, days: int = 5, end_date: str | None = None):
        key = (str(code).zfill(6), int(days), end_date)
        now_ts = time.time()
        with self._lock:
            cached = self._supply_cache.get(key)
            if cached:
                sup_ttl = 180.0 if cached[1].get("intraday_pending") else max(self._ttl(), 1800.0)
                if (now_ts - cached[0]) < sup_ttl:
                    return dict(cached[1])
        sup = self._inner.get_investor_supply(code, days=days, end_date=end_date)
        with self._lock:
            self._supply_cache[key] = (now_ts, sup)
        return dict(sup)

    def get_index_ohlcv(self, bars: int = 100, end_date: str | None = None, market: str = "KOSPI"):
        mkt = str(market or "KOSPI").upper()
        key = (mkt, int(bars), end_date)
        now_ts = time.time()
        with self._lock:
            cached = self._index_cache.get(key)
            if cached and (now_ts - cached[0]) < 300.0:
                return cached[1].copy()
        df = get_market_index_ohlcv(self._inner, bars=bars, end_date=end_date, market=mkt)
        if df is not None and not df.empty:
            with self._lock:
                self._index_cache[key] = (now_ts, df)
        return df.copy()

    def get_top_gainers(self, top_n: int = 20, end_date: str | None = None):
        return self._inner.get_top_gainers(top_n=top_n, end_date=end_date)

    def get_sector_map(self):
        return self._inner.get_sector_map()

    def is_trading_day(self, date_str: str | None = None) -> bool:
        return self._inner.is_trading_day(date_str)

    def get_session_quote(self, code: str, session: str = "REGULAR"):
        return self._inner.get_session_quote(code, session=session)

    def get_intraday_ohlcv(self, code: str, target_hhmmss: str | None = None, max_pages: int = 3):
        key = (str(code).zfill(6), target_hhmmss, int(max_pages))
        now_ts = time.time()
        ttl = 120.0 if self._last_session == "REGULAR" else 1800.0
        with self._lock:
            cached = self._intraday_cache.get(key)
            if cached and (now_ts - cached[0]) < ttl:
                return cached[1].copy()
        df = self._inner.get_intraday_ohlcv(code, target_hhmmss=target_hhmmss, max_pages=max_pages)
        if df is not None and not df.empty:
            with self._lock:
                self._intraday_cache[key] = (now_ts, df)
        return df.copy()

    def get_execution_strength(self, code: str) -> float | None:
        norm = str(code).zfill(6)
        now_ts = time.time()
        ttl = 120.0 if self._last_session == "REGULAR" else 1800.0
        with self._lock:
            cached = self._exec_strength_cache.get(norm)
            if cached and (now_ts - cached[0]) < ttl:
                return cached[1]
        val = self._inner.get_execution_strength(norm) if hasattr(self._inner, "get_execution_strength") else None
        with self._lock:
            self._exec_strength_cache[norm] = (now_ts, val)
        return val


def _git_sync_pull(store: StorageRepo | None = None) -> bool:
    try:
        res = subprocess.run(
            ["git", "pull", "--rebase", "--autostash", "origin", "main"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            subprocess.run(["git", "rebase", "--abort"], check=False, capture_output=True, timeout=15)
            logger.warning("git pull rebase conflict -> aborted safely: %s", sanitize_public_log(res.stderr[:200]))
            return False
        if store is not None and hasattr(store, "_read_cache"):
            store._read_cache.clear()
        return True
    except Exception as e:
        logger.debug("git pull rebase skipped: %s", sanitize_public_log(e))
        return False


def _git_sync_commit_signals(
    store: StorageRepo,
    new_signals: list[dict[str, Any]],
    include_analysis_files: bool = False,
) -> bool:
    """신규 포착 시그널 및 브리핑·분석 상태를 Git에 안전 커밋·푸시하고, 경합 시 상태 유실 없이 병합한다."""
    paths = [str(store.signals_path), str(store.learning_path)]
    if include_analysis_files:
        paths.extend([str(store.top20_path), str(store.pattern_path)])

    # 충돌 시 reset --hard 후 유실 방지를 위해 로컬 변경 상태(브리핑 완료일·종가감사·트레일링 추적·신규시그널) 스냅샷
    local_lp = store.load_learning_profile()
    local_brief_dt = str(local_lp.get("last_closing_briefing_date") or "")
    local_today_audits: dict[str, dict[str, Any]] = {}
    local_tracking_snaps: dict[str, dict[str, Any]] = {}
    for s in store.get_signals():
        sid = str(s.get("signal_id") or "")
        if sid and s.get("closing_audit"):
            local_today_audits[sid] = dict(s["closing_audit"])
        tr_s = s.get("tracking") or {}
        if sid and (tr_s.get("trailing_mode") or tr_s.get("tp1_alerted") or tr_s.get("exit_alerted") or tr_s.get("of_alert_date")):
            local_tracking_snaps[sid] = dict(tr_s)

    try:
        subprocess.run(["git", "add", *paths], check=False, timeout=15)
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"], check=False, timeout=15)
        if diff.returncode == 0:
            return True
        msg = (
            "chore(data): loop sync signals & daily analysis [skip ci]"
            if include_analysis_files
            else "chore(data): update signals_log [skip ci]"
        )
        subprocess.run(["git", "commit", "-m", msg], check=False, capture_output=True, timeout=15)
        for _ in range(3):
            pull = subprocess.run(
                ["git", "pull", "--rebase", "origin", "main"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if pull.returncode != 0:
                subprocess.run(["git", "rebase", "--abort"], check=False, capture_output=True, timeout=15)
                subprocess.run(["git", "fetch", "origin", "main"], check=False, capture_output=True, timeout=20)
                subprocess.run(["git", "reset", "--hard", "origin/main"], check=False, capture_output=True, timeout=20)
                if hasattr(store, "_read_cache"):
                    store._read_cache.clear()
                for sig in new_signals:
                    store.upsert_signal(sig)
                if local_today_audits or local_tracking_snaps:
                    doc = store.load_signals_doc()
                    changed_sig = False
                    for item in doc.get("signals", []):
                        sid = str(item.get("signal_id") or "")
                        if sid in local_today_audits and not item.get("closing_audit"):
                            item["closing_audit"] = local_today_audits[sid]
                            changed_sig = True
                        if sid in local_tracking_snaps:
                            loc_tr = local_tracking_snaps[sid]
                            rem_tr = dict(item.get("tracking") or {})
                            for k in (
                                "trailing_mode", "trailing_callback_pct", "tp1_price",
                                "trailing_armed", "tp1_alerted", "exit_alerted",
                                "of_alert_date", "sl_settled", "sl_settled_date",
                                "close_type", "exit_price", "realized_pct", "closed_at_kst",
                                "early_completed",
                            ):
                                if loc_tr.get(k) and not rem_tr.get(k):
                                    rem_tr[k] = loc_tr[k]
                                    changed_sig = True
                            for hi_k in ("trail_confirmed_high", "trail_stop_price", "mfe_pct", "max_r_multiple"):
                                if float(loc_tr.get(hi_k) or 0.0) > float(rem_tr.get(hi_k) or 0.0):
                                    rem_tr[hi_k] = loc_tr[hi_k]
                                    changed_sig = True
                            if loc_tr.get("status") == "COMPLETED" and rem_tr.get("status") != "COMPLETED":
                                rem_tr["status"] = "COMPLETED"
                                changed_sig = True
                            item["tracking"] = rem_tr
                    if changed_sig:
                        store.save_signals_doc(doc)
                if local_brief_dt:
                    rem_lp = store.load_learning_profile()
                    if str(rem_lp.get("last_closing_briefing_date") or "") < local_brief_dt:
                        rem_lp["last_closing_briefing_date"] = local_brief_dt
                        store.save_learning_profile(rem_lp)
                subprocess.run(["git", "add", *paths], check=False, timeout=15)
                if subprocess.run(["git", "diff", "--cached", "--quiet"], check=False, timeout=15).returncode != 0:
                    subprocess.run(
                        ["git", "commit", "-m", "chore(data): merge signals_log [skip ci]"],
                        check=False,
                        capture_output=True,
                        timeout=15,
                    )
            push = subprocess.run(
                ["git", "push", "origin", "HEAD:main"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if push.returncode == 0:
                return True
            time.sleep(2.0)
        return False
    except Exception as e:
        logger.warning("git sync signals failed cleanly: %s", sanitize_public_log(e))
        return False


def run_loop_mode(
    provider: MarketDataProvider,
    storage: StorageRepo | None = None,
    notifier: TelegramNotifier | None = None,
    interval_sec: int = 240,
    max_minutes: int = 260,
    end_kst: str = "21:05",
    dry_run: bool = False,
    send_notifications: bool = True,
    git_sync: bool = False,
    force: bool = False,
    max_iterations: int | None = None,
) -> dict[str, Any]:
    """08:00~21:00 연속 루프 실행 (공휴일 조기 종료, 캐시 재사용, 자동 Git 동기화)."""
    store = storage or default_repo
    bot = notifier or TelegramNotifier(dry_run=dry_run)
    cached_provider = _LoopSessionCacheProvider(provider)

    start_wall = time.time()
    max_budget_sec = max(10.0, float(max_minutes) * 60.0)
    end_h, end_m = [int(x) for x in end_kst.split(":", 1)]

    now_init = datetime.now(tz=KST)
    if not force and not cached_provider.is_trading_day(now_init.strftime("%Y-%m-%d")):
        print(f"[LOOP 종료] {now_init.strftime('%Y-%m-%d')}은(는) KRX 휴장일입니다.")
        return {"cycles": 0, "total_new_signals": 0, "skipped_holiday": True}

    cycles = 0
    total_new = 0
    last_git_pull_ts = 0.0
    last_pull_session = ""
    daily_analyze_attempted_date = ""
    while True:
        now_kst = datetime.now(tz=KST)
        if not force and (now_kst.hour > end_h or (now_kst.hour == end_h and now_kst.minute >= end_m)):
            print(f"[LOOP 종료] 종료 시각({end_kst} KST) 도달.")
            break
        if (time.time() - start_wall) >= max_budget_sec:
            print(f"[LOOP 종료] 세션 실행 예산({max_minutes}분) 도달 — 다음 릴레이에 인계.")
            break
        if max_iterations is not None and cycles >= max_iterations:
            break

        curr_sess = classify_market_session(now_kst)
        now_mono = time.time()
        if git_sync and (cycles == 0 or curr_sess != last_pull_session or (now_mono - last_git_pull_ts) >= 900.0):
            _git_sync_pull(store)
            last_git_pull_ts = now_mono
            last_pull_session = curr_sess

        cached_provider._maybe_reset_on_transition(now_kst)
        res = run_scan(
            provider=cached_provider,
            storage=store,
            notifier=bot,
            now_kst=now_kst,
            dry_run=dry_run,
            send_notifications=send_notifications,
        )
        cycles += 1
        new_cnt = int(res["stats"]["new_signals_saved"])
        total_new += new_cnt
        print(
            f"[LOOP #{cycles}] {now_kst.strftime('%H:%M:%S KST')} ({res['session']}) | "
            f"provider={res['provider']} universe={res['stats']['universe_count']} | "
            f"matched={res['stats']['matched_count']} new={new_cnt} ({res['elapsed_sec']}s)"
        )

        # 매일 정규장(09:00~15:30) 및 장직후(15:31~15:55) ACTIVE 보유 포지션 100% 트레일링·손절 실시간 추적
        pos_updated_now = False
        post_now = datetime.now(tz=KST)
        in_pos_track_win = (
            (post_now.hour > 9 or (post_now.hour == 9 and post_now.minute >= 1))
            and (post_now.hour < 15 or (post_now.hour == 15 and post_now.minute <= 55))
        )
        if in_pos_track_win and bool(getattr(settings, "enable_trailing_100", True)):
            try:
                from engines.position_tracker import track_active_positions

                pos_res = track_active_positions(
                    provider=cached_provider,
                    storage=store,
                    notifier=bot,
                    now_kst=post_now,
                    dry_run=dry_run,
                    send_notifications=send_notifications,
                )
                if int(pos_res.get("updated") or 0) > 0:
                    pos_updated_now = True
                    print(
                        f"[LOOP 포지션추적] checked={pos_res['checked']} updated={pos_res['updated']} "
                        f"events={pos_res['events_sent']}"
                    )
            except Exception as exc:
                logger.warning("루프 내 포지션 추적 실패: %s", sanitize_public_log(exc))

        # 매일 15:00~15:28 KST 도달 시 1회 장 마감 전 최종 매수 픽 브리핑 자동 실행 (스캔 후 최신 시각 기준)
        brief_sent_now = False
        if post_now.hour == 15 and 0 <= post_now.minute <= 28:
            from engines.closing_picker import build_and_send_closing_briefing

            brief = build_and_send_closing_briefing(
                provider=cached_provider,
                storage=store,
                notifier=bot,
                now_kst=post_now,
                dry_run=dry_run,
                send_notifications=send_notifications,
            )
            if not brief.get("already_sent"):
                brief_sent_now = True
                print(
                    f"[15:00 종가 브리핑] qualified={len(brief.get('qualified') or [])} | "
                    f"invalidated={len(brief.get('invalidated') or [])}"
                )

        # GitHub Actions analyze.yml 크론 지연 대비: 16:15 KST 이후 금일 장마감 분석 미완료 시 루프에서 자동 보완 실행
        analysis_ran_now = False
        today_str = post_now.strftime("%Y-%m-%d")
        if (
            max_iterations is None
            and not dry_run
            and not force
            and daily_analyze_attempted_date != today_str
            and (post_now.hour > 16 or (post_now.hour == 16 and post_now.minute >= 15))
        ):
            if git_sync:
                _git_sync_pull(store)
            lp_chk = store.load_learning_profile()
            t20_chk = store.load_top20_doc().get("history") or []
            already_analyzed = any(
                h.get("date") == today_str and int(h.get("top20_count") or 0) > 0 for h in t20_chk
            ) and any(
                d.get("date") == today_str for d in (lp_chk.get("daily_history") or [])
            )
            daily_analyze_attempted_date = today_str
            if not already_analyzed:
                try:
                    from engines.auto_learner import run_auto_learning
                    from engines.error_log import update_error_logs
                    from engines.top20_analyzer import analyze_top20

                    err_res = update_error_logs(provider=provider, storage=store, dry_run=False)
                    top20_res = analyze_top20(provider=provider, storage=store, dry_run=False)
                    learn_res = run_auto_learning(
                        storage=store,
                        as_of_date=top20_res["summary"]["date"],
                        dry_run=False,
                    )
                    if send_notifications:
                        bot.send_daily_analysis(err_res, top20_res, learning_result=learn_res)
                    analysis_ran_now = True
                    print(
                        f"[LOOP 자동보완 장마감분석] date={top20_res['summary']['date']} | "
                        f"updated={err_res['updated']} hit={top20_res['summary']['hit_count']}/{top20_res['summary']['top20_count']}"
                    )
                except Exception as exc:
                    logger.warning("루프 내 장마감 분석 자동보완 실패: %s", sanitize_public_log(exc))

        if git_sync and (new_cnt > 0 or pos_updated_now or brief_sent_now or analysis_ran_now) and not dry_run:
            _git_sync_commit_signals(store, res["signals"], include_analysis_files=analysis_ran_now)

        if max_iterations is not None and cycles >= max_iterations:
            break
        remaining = max_budget_sec - (time.time() - start_wall)
        if remaining <= 0:
            break
        sleep_for = min(float(interval_sec), max(0.0, remaining - 2.0))
        if sleep_for > 0:
            time.sleep(sleep_for)

    return {
        "cycles": cycles,
        "total_new_signals": total_new,
        "skipped_holiday": False,
    }
