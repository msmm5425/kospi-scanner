from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

import pandas as pd

from config.settings import KST, settings
from indicators.technicals import compute_bb_squeeze_percentile, compute_indicators, evaluate_weekly_mtf
from providers.base import MarketDataProvider, get_market_index_ohlcv
from risk.rr_geometry import evaluate_rr_geometry
from storage.repo import StorageRepo, repo as default_repo
from strategies.common_gate import evaluate_common_gate
from strategies.track_a_vcp import evaluate_track_a
from strategies.track_b_pullback import evaluate_track_b
from strategies.track_c_turnaround import evaluate_track_c
from strategies.track_e_sfp import evaluate_track_e

logger = logging.getLogger(__name__)

_SECRET_THRESH_RE = re.compile(
    r"\s*(?:\([^)]*(?:기준|상한|하한|[<>]=?|1:\d)[^)]*\)|[<>]=?\s*(?:\+?[\d.]+%?|1:[\d.]+))"
)


def _redact_public_diagnosis(reason: str) -> str:
    """공개 top20_history.json 진단 문구에서 비공개 전략 임계값 숫자를 가리고 핵심 원인 라벨만 유지한다."""
    cleaned = _SECRET_THRESH_RE.sub("", str(reason or ""))
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ()[]")


def _diagnose_why_missed(
    code: str,
    df_full: pd.DataFrame,
    index_df: pd.DataFrame,
    marcap_krw: float,
    provider: MarketDataProvider,
    market: str = "KOSPI",
    adaptive_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """D-1 ~ D-3 시점 데이터로 실전 유동성(코스피15억·코스닥30억·회전율)·주봉·전략 기준을 적용해 병목 원인 반환."""
    adaptive = adaptive_params or {}
    best_candidate: dict[str, Any] | None = None
    last_close_full = float(df_full["close"].iloc[-1]) if (df_full is not None and not df_full.empty) else 0.0

    for d_offset in (1, 2, 3):
        if len(df_full) <= (d_offset + 25):
            continue
        sub_raw = df_full.iloc[:-d_offset].copy().reset_index(drop=True)
        sub_ind = compute_indicators(sub_raw)
        if sub_ind.empty or len(sub_ind) < 25:
            continue

        snap_date = str(sub_ind.iloc[-1]["date"])
        idx_slice = (
            index_df[index_df["date"] <= snap_date].reset_index(drop=True)
            if not index_df.empty
            else index_df
        )
        tval_hist = float(sub_ind.iloc[-1].get("amount") or 0.0)
        sub_close = float(sub_ind.iloc[-1]["close"])
        hist_marcap = (
            marcap_krw * (sub_close / last_close_full)
            if (marcap_krw > 0 and last_close_full > 0 and sub_close > 0)
            else marcap_krw
        )
        try:
            eval_now_kst = datetime.strptime(snap_date[:10], "%Y-%m-%d").replace(hour=15, minute=35, tzinfo=KST)
        except ValueError:
            eval_now_kst = datetime.now(tz=KST).replace(hour=15, minute=35)

        gate_res = evaluate_common_gate(
            df=sub_ind,
            index_df=idx_slice,
            trading_val=tval_hist,
            marcap_krw=hist_marcap,
            now_kst=eval_now_kst,
            min_trading_val_override=None,
            max_upper_wick_override=adaptive.get("max_upper_wick_ratio"),
            max_disparity_override=adaptive.get("max_disparity_20_pct"),
            market=market,
        )
        supply = provider.get_investor_supply(code, days=settings.supply_days, end_date=snap_date)

        dry_max = adaptive.get("track_a_dry_vol_ratio_max")
        base_min_rr = float(adaptive.get("min_projected_rr", settings.min_projected_rr))
        evaluators = (
            lambda d, s: evaluate_track_a(d, s, dry_vol_ratio_max=dry_max),
            evaluate_track_b,
            evaluate_track_c,
            evaluate_track_e,
        )
        for evaluator in evaluators:
            tr = evaluator(sub_ind, supply)
            failures: list[str] = []
            if not gate_res["passed"]:
                if tr["track"] == "TRACK_E_SFP" and gate_res.get("rs_only_failed"):
                    pass
                else:
                    failures.extend(gate_res["failed_reasons"])
            failures.extend(tr["failed_reasons"])

            if tr["passed"]:
                wk_res = evaluate_weekly_mtf(sub_ind, track=tr["track"])
                if not wk_res["allow"]:
                    failures.append(wk_res["block_reason"])
            if tr["passed"] and tr.get("invalidation_raw") is not None:
                tr_grp = "TRACK_D" if tr["track"].startswith("TRACK_D") else tr["track"]
                t_rm = float((adaptive.get("track_risk_mult") or {}).get(tr_grp, 1.0))
                if gate_res["market_regime"] == "WEAK":
                    eff_rr = max(base_min_rr, float(adaptive.get("weak_regime_min_rr", settings.weak_regime_min_rr)))
                    eff_rm = t_rm * float(adaptive.get("weak_regime_risk_mult", 1.0))
                else:
                    eff_rr = base_min_rr
                    eff_rm = t_rm
                rr = evaluate_rr_geometry(
                    df=sub_ind,
                    entry_price=float(sub_ind.iloc[-1]["close"]),
                    invalidation_raw=float(tr["invalidation_raw"]),
                    track=tr["track"],
                    impulse_start_idx=(tr.get("metrics") or {}).get("anchor_idx"),
                    min_rr_override=eff_rr,
                    risk_mult=eff_rm,
                )
                if not rr["passed"]:
                    failures.extend(rr["failed_reasons"])

            redacted_failures = [_redact_public_diagnosis(r) for r in failures]
            fail_cnt = len(failures)
            score = (-fail_cnt, -d_offset)
            if fail_cnt == 0:
                summary = f"D-{d_offset} {tr['track_label'].split('(')[0].strip()} 정적기준 통과 (쿨다운/안전/분봉 탈락)"
            else:
                summary = (
                    f"D-{d_offset} {tr['track_label'].split('(')[0].strip()} 근접 탈락 "
                    f"[{'; '.join(redacted_failures[:2])}]"
                )

            cand = {
                "score": score,
                "day_offset": f"D-{d_offset}",
                "nearest_track": tr["track"],
                "failure_count": fail_cnt,
                "failed_reasons": failures,
                "summary": summary,
            }
            if best_candidate is None or cand["score"] > best_candidate["score"]:
                best_candidate = cand

    if best_candidate is None:
        return {
            "day_offset": "N/A",
            "nearest_track": "NONE",
            "failure_count": 99,
            "failed_reasons": ["과거 일봉 데이터 부족"],
            "summary": "과거 일봉 부족으로 역추적 불가",
        }
    best_candidate.pop("score", None)
    return best_candidate


def _extract_standard_features(
    code: str,
    df_full: pd.DataFrame,
    supply_d1: dict[str, Any],
    sector_sync_codes: set[str],
) -> tuple[list[str], dict[str, Any]]:
    """Track D 발굴용 6개 표준 전조 피처 태깅 + 급등 전 1:3 R:R 가능성 평가."""
    tags: list[str] = []
    if df_full is None or len(df_full) < 25:
        return tags, {"rr_viable_1to3": False, "pre_entry_rr": 0.0}

    df_ind = compute_indicators(df_full)
    pre_df = df_ind.iloc[:-1].copy().reset_index(drop=True)
    today = df_ind.iloc[-1]
    prev = pre_df.iloc[-1]

    # 1. BB_EXTREME_SQUEEZE (D-1 기준 60일 하위 10%)
    bb_pct = compute_bb_squeeze_percentile(pre_df, window=60)
    if bb_pct is not None and bb_pct <= 10.0:
        tags.append("BB_EXTREME_SQUEEZE")

    # 2. ORG_STEALTH_5D (주가 횡보/소폭 조정 중 기관 5일 연속 순매수)
    orgn_series = supply_d1.get("orgn_series") or []
    if len(pre_df) >= 6:
        base_c = float(pre_df.iloc[-6]["close"])
        end_c = float(prev["close"])
        ret_5d = ((end_c - base_c) / base_c * 100.0) if base_c > 0 else 99.0
        if len(orgn_series) >= 5 and all(x > 0 for x in orgn_series[-5:]) and (-6.0 <= ret_5d <= 6.0):
            tags.append("ORG_STEALTH_5D")

    # 3. MA_CONVERGENCE (D-1 시점 5/20/60일선 3% 이내 밀집 후 당일 발산)
    ma5 = float(prev["ma5"]) if pd.notna(prev.get("ma5")) else 0.0
    ma20 = float(prev["ma20"]) if pd.notna(prev.get("ma20")) else 0.0
    ma60 = float(prev["ma60"]) if pd.notna(prev.get("ma60")) else 0.0
    if ma5 > 0 and ma20 > 0 and ma60 > 0:
        spread = (max(ma5, ma20, ma60) / min(ma5, ma20, ma60)) - 1.0
        t_ma5 = float(today["ma5"]) if pd.notna(today.get("ma5")) else 0.0
        t_ma20 = float(today["ma20"]) if pd.notna(today.get("ma20")) else 0.0
        if spread <= 0.03 and float(today["close"]) > float(today["open"]) and t_ma5 >= t_ma20:
            tags.append("MA_CONVERGENCE")

    # 4. GAP_BREAKAWAY (당일 +3% 이상 갭상승 + 양봉 + 거래량 2배)
    prev_c = float(prev["close"])
    gap_pct = ((float(today["open"]) - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
    v_ma20_p = float(today.get("vol_ma20_prev") or 0.0)
    if gap_pct >= 3.0 and float(today["close"]) >= float(today["open"]) and v_ma20_p > 0 and float(today["volume"]) >= v_ma20_p * 2.0:
        tags.append("GAP_BREAKAWAY")

    # 5. UPPER_SHADOW_ABSORB (직전 10일 내 대량 거래 윗꼬리 매집봉 2회 이상)
    pre_10 = pre_df.tail(10)
    absorb_cnt = 0
    for _, bar in pre_10.iterrows():
        vma = float(bar.get("vol_ma20_prev") or bar.get("vol_ma20") or 0.0)
        if float(bar.get("upper_wick_ratio", 0.0)) >= 0.35 and vma > 0 and float(bar["volume"]) >= vma * 1.5:
            absorb_cnt += 1
    if absorb_cnt >= 2:
        tags.append("UPPER_SHADOW_ABSORB")

    # 6. SECTOR_SYNC (동일 업종 내 3개 이상 동반 강세)
    if code in sector_sync_codes:
        tags.append("SECTOR_SYNC")

    # D-1 시점 + 돌파 종가 + 장중 점화(+5% 구간) 3단 R:R 기하학 검증 (상한가/급등 마감 종가의 손절폭 왜곡 방지)
    pre_low_5 = float(pre_df.tail(5)["low"].min())
    rr_pre = evaluate_rr_geometry(
        df=pre_df,
        entry_price=float(prev["close"]),
        invalidation_raw=pre_low_5,
        track="TRACK_A_VCP",
    )

    today_open = float(today["open"])
    today_close = float(today["close"])
    today_low = float(today["low"])
    today_atr = float(today["atr14"]) if pd.notna(today.get("atr14")) and float(today["atr14"]) > 0 else (today_close * 0.03)
    if "GAP_BREAKAWAY" in tags:
        launch_inval = max(today_low, prev_c * 0.96)
    else:
        raw_launch_inval = min(pre_low_5, today_close - 1.5 * today_atr)
        max_risk_floor = today_close * (1.0 - settings.track_a_max_risk_pct / 100.0)
        launch_inval = (
            max(raw_launch_inval, min(today_low, today_close - today_atr))
            if raw_launch_inval < max_risk_floor
            else raw_launch_inval
        )
    rr_launch = evaluate_rr_geometry(
        df=df_ind,
        entry_price=today_close,
        invalidation_raw=launch_inval,
        track="TRACK_D",
    )

    rr_ign_passed = False
    rr_ign_val = 0.0
    today_chg_pct = ((today_close - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
    if today_chg_pct >= 8.0 and today_close > today_open > 0:
        ign_raw = (
            max(today_open * 1.015, prev_c * 1.05)
            if "GAP_BREAKAWAY" in tags
            else max(today_open * 1.02, prev_c * 1.055)
        )
        ign_price = min(today_close, max(today_low * 1.01, ign_raw))
        max_ign_risk = min(0.052, (settings.track_a_max_risk_pct / 100.0) * 0.88)
        ign_inval = max(ign_price * (1.0 - max_ign_risk), min(today_low, ign_price - today_atr))
        if ign_price > ign_inval > 0:
            rr_ign = evaluate_rr_geometry(
                df=df_ind,
                entry_price=ign_price,
                invalidation_raw=ign_inval,
                track="TRACK_D",
            )
            rr_ign_passed = bool(rr_ign["passed"])
            rr_ign_val = float(rr_ign["projected_rr"])

    rr_viable = bool(rr_pre["passed"] or rr_launch["passed"] or rr_ign_passed)
    best_rr = max(float(rr_pre["projected_rr"]), float(rr_launch["projected_rr"]), rr_ign_val)
    return tags, {
        "rr_viable_1to3": rr_viable,
        "pre_entry_rr": round(best_rr, 2),
    }


def _extract_daily_launchpad_dna(
    df_full: pd.DataFrame,
    is_hit: bool = False,
    index_df: pd.DataFrame | None = None,
    marcap_krw: float = 0.0,
) -> dict[str, Any] | None:
    """TOP 20 급등주의 발사 직전(일봉) 압축·거래량·이격·RS·시총 DNA 피처 추출."""
    if df_full is None or len(df_full) < 35:
        return None
    df_ind = compute_indicators(df_full)
    if df_ind.empty or len(df_ind) < 35:
        return None

    # 최근 5거래일 이내 첫 점화봉(일봉 +4.5% 양봉 & 1.3x 거래량)을 발사대로 식별, 없으면 당일 사용
    start_scan = max(25, len(df_ind) - 5)
    lp_idx = len(df_ind) - 1
    for i in range(start_scan, len(df_ind)):
        prev_c = float(df_ind.iloc[i - 1]["close"])
        cur_c = float(df_ind.iloc[i]["close"])
        cur_o = float(df_ind.iloc[i]["open"])
        chg = ((cur_c - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
        vma_p = float(df_ind.iloc[i].get("vol_ma20_prev") or df_ind.iloc[i].get("vol_ma20") or 0.0)
        v_x = (float(df_ind.iloc[i]["volume"]) / vma_p) if vma_p > 0 else 0.0
        if chg >= 4.5 and cur_c > cur_o and v_x >= 1.3:
            lp_idx = i
            break

    if lp_idx < 25:
        return None
    launch_row = df_ind.iloc[lp_idx]
    prev_row = df_ind.iloc[lp_idx - 1]
    close_lp = float(launch_row["close"])
    open_lp = float(launch_row["open"])
    prev_close_lp = float(prev_row["close"])
    launch_chg_pct = ((close_lp - prev_close_lp) / max(prev_close_lp, 1e-8)) * 100.0
    vma_p = float(launch_row.get("vol_ma20_prev") or launch_row.get("vol_ma20") or 0.0)
    launch_vol_x = (float(launch_row["volume"]) / vma_p) if vma_p > 0 else 0.0
    uwick = float(launch_row.get("upper_wick_ratio") or 0.0)

    if close_lp <= open_lp or launch_vol_x < 1.2 or uwick > 0.50:
        return None

    pre_bb_slice = df_ind["bb_width"].iloc[max(0, lp_idx - 8):lp_idx]
    pre_bb_width = float(pre_bb_slice.min()) if pre_bb_slice.notna().any() else 12.0
    v_rec = float(df_ind["volume"].iloc[max(0, lp_idx - 5):lp_idx].mean())
    v_base = float(df_ind["volume"].iloc[max(0, lp_idx - 23):max(1, lp_idx - 5)].mean())
    pre_dry = (v_rec / max(v_base, 1e-8)) if v_base > 0 else 1.0
    pre_rsi = float(prev_row["rsi6"]) if pd.notna(prev_row.get("rsi6")) else 50.0
    ma20_pre = float(prev_row["ma20"]) if pd.notna(prev_row.get("ma20")) else prev_close_lp
    dist_ma20 = ((prev_close_lp - ma20_pre) / max(ma20_pre, 1e-8)) * 100.0
    atr14_lp = float(launch_row["atr14"]) if pd.notna(launch_row.get("atr14")) else 0.0
    atr14_pct = (atr14_lp / max(close_lp, 1e-8)) * 100.0 if atr14_lp > 0 else 0.0

    launch_date = str(launch_row.get("date") or "")
    rs_20d: float | None = None
    if lp_idx >= 20:
        stock_20_base = float(df_ind.iloc[lp_idx - 20]["close"])
        if stock_20_base > 0:
            stock_ret20 = ((close_lp - stock_20_base) / stock_20_base) * 100.0
            idx_ret20 = 0.0
            if index_df is not None and not index_df.empty:
                idx_sub = index_df[index_df["date"].astype(str) <= launch_date] if launch_date else index_df
                if len(idx_sub) >= 21:
                    ic_now = float(idx_sub.iloc[-1]["close"])
                    ic_20 = float(idx_sub.iloc[-21]["close"])
                    if ic_20 > 0:
                        idx_ret20 = ((ic_now - ic_20) / ic_20) * 100.0
            rs_20d = round(stock_ret20 - idx_ret20, 2)

    dna_out: dict[str, Any] = {
        "launch_date": launch_date,
        "missed": not bool(is_hit),
        "launch_vol_x": round(launch_vol_x, 3),
        "launch_chg_pct": round(launch_chg_pct, 2),
        "pre_bb_width": round(pre_bb_width, 3),
        "pre_dry": round(pre_dry, 3),
        "pre_rsi": round(pre_rsi, 2),
        "dist_ma20": round(dist_ma20, 2),
        "atr14_pct": round(atr14_pct, 2),
    }
    if rs_20d is not None:
        dna_out["rs_20d"] = rs_20d
    if marcap_krw > 0:
        dna_out["marcap_uk"] = round(marcap_krw / 1e8, 1)
    return dna_out


def analyze_top20(
    provider: MarketDataProvider,
    storage: StorageRepo | None = None,
    as_of_date: str | None = None,
    dry_run: bool = False,
    skip_miss_diagnosis: bool = False,
) -> dict[str, Any]:
    """15:50 코스피·코스닥 상승률 TOP 20 역추적(Hit vs Miss) 및 Track D 후보 패턴 큐 누적."""
    store = storage or default_repo
    lp_profile = store.load_learning_profile()
    adaptive_params = dict(lp_profile.get("adaptive_params") or {})
    index_df = get_market_index_ohlcv(provider, bars=100, end_date=as_of_date, market="KOSPI")
    trading_dates = index_df["date"].astype(str).tolist() if not index_df.empty else []
    target_date = (
        trading_dates[-1]
        if trading_dates
        else (as_of_date or datetime.now(tz=KST).strftime("%Y-%m-%d"))
    )

    top20 = provider.get_top_gainers(top_n=20, end_date=as_of_date)
    index_by_market = {"KOSPI": index_df}
    if any(str(g.get("market") or "KOSPI").upper() == "KOSDAQ" for g in top20):
        index_by_market["KOSDAQ"] = get_market_index_ohlcv(provider, bars=100, end_date=as_of_date, market="KOSDAQ")
    recent_signals = store.get_recent_signals_by_trading_days(
        target_date=target_date,
        trading_dates=trading_dates or [target_date],
        lookback_days=settings.top20_lookback_trading_days,
    )
    recent_by_code = {str(s["code"]).zfill(6): s for s in recent_signals}

    # SECTOR_SYNC 탐지: 동일 업종 3종목 이상 TOP 20 동반 포진
    sector_map = provider.get_sector_map()
    sector_counts: dict[str, list[str]] = {}
    for g in top20:
        c = str(g["code"]).zfill(6)
        sec = sector_map.get(c, "")
        if sec:
            sector_counts.setdefault(sec, []).append(c)
    sector_sync_codes: set[str] = set()
    for codes in sector_counts.values():
        if len(codes) >= 3:
            sector_sync_codes.update(codes)

    hits: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    pattern_entries: list[dict[str, Any]] = []

    for g in top20:
        code = str(g["code"]).zfill(6)
        name = str(g["name"]).strip()
        mkt = str(g.get("market") or "KOSPI").upper()
        chg_pct = float(g.get("chg_pct", 0.0))
        marcap_krw = float(g.get("marcap", 0.0))

        if code in recent_by_code:
            sig = recent_by_code[code]
            hits.append(
                {
                    "code": code,
                    "name": name,
                    "market": mkt,
                    "chg_pct": chg_pct,
                    "signal_id": sig["signal_id"],
                    "signal_date": sig["signal_date"],
                    "track": sig["track"],
                }
            )
            try:
                df_hit = provider.get_daily_ohlcv(code, bars=settings.ohlcv_bars + 5, end_date=target_date)
                dna_hit = _extract_daily_launchpad_dna(
                    df_hit,
                    is_hit=True,
                    index_df=index_by_market.get(mkt, index_df),
                    marcap_krw=marcap_krw,
                )
            except Exception:
                dna_hit = None
            if dna_hit:
                pattern_entries.append(
                    {
                        "date": target_date,
                        "code": code,
                        "name": name,
                        "market": mkt,
                        "chg_pct": chg_pct,
                        "nearest_track": sig["track"],
                        "tags": [],
                        "rr_viable_1to3": True,
                        "pre_entry_rr": float((sig.get("rr_geometry") or {}).get("projected_rr") or 3.0),
                        "dna": dna_hit,
                    }
                )
            continue

        mkt_idx_df = index_by_market.get(mkt, index_df)
        try:
            df_full = provider.get_daily_ohlcv(code, bars=settings.ohlcv_bars + 5, end_date=target_date)
            if skip_miss_diagnosis:
                diag = {
                    "day_offset": "N/A",
                    "nearest_track": "SKIPPED",
                    "failure_count": 0,
                    "failed_reasons": [],
                    "summary": "과거 워크포워드 고속집계",
                }
            else:
                diag = _diagnose_why_missed(
                    code,
                    df_full,
                    mkt_idx_df,
                    marcap_krw,
                    provider,
                    market=mkt,
                    adaptive_params=adaptive_params,
                )
            d1_date = str(df_full.iloc[-2]["date"]) if len(df_full) >= 2 else target_date
            supply_d1 = provider.get_investor_supply(code, days=5, end_date=d1_date)
            feat_tags, rr_meta = _extract_standard_features(code, df_full, supply_d1, sector_sync_codes)
            dna_miss = _extract_daily_launchpad_dna(
                df_full,
                is_hit=False,
                index_df=mkt_idx_df,
                marcap_krw=marcap_krw,
            )
        except Exception as e:
            logger.warning("TOP20 역추적 실패 [%s(%s)] -> 스킵: %s", name, code, e)
            continue

        miss_rec = {
            "code": code,
            "name": name,
            "market": mkt,
            "chg_pct": chg_pct,
            "trading_val_uk": round(float(g.get("trading_val", 0.0)) / 1e8, 1),
            "diagnosis": diag["summary"],
            "nearest_track": diag["nearest_track"],
            "feature_tags": feat_tags,
            "rr_viable_1to3": rr_meta["rr_viable_1to3"],
        }
        misses.append(miss_rec)

        if feat_tags or dna_miss:
            p_rec: dict[str, Any] = {
                "date": target_date,
                "code": code,
                "name": name,
                "market": mkt,
                "chg_pct": chg_pct,
                "nearest_track": diag["nearest_track"],
                "tags": feat_tags,
                "rr_viable_1to3": rr_meta["rr_viable_1to3"],
                "pre_entry_rr": rr_meta["pre_entry_rr"],
            }
            if dna_miss:
                p_rec["dna"] = dna_miss
            pattern_entries.append(p_rec)

    hit_rate = round((len(hits) / len(top20)) * 100.0, 1) if top20 else 0.0
    day_summary = {
        "date": target_date,
        "top20_count": len(top20),
        "hit_count": len(hits),
        "miss_count": len(misses),
        "hit_rate_pct": hit_rate,
        "hits": hits,
        "misses": misses,
    }

    if not dry_run:
        store.upsert_top20_day(day_summary)
        store.append_pattern_entries(pattern_entries)

    return {
        "summary": day_summary,
        "pattern_entries_added": len(pattern_entries),
        "pattern_entries": pattern_entries,
    }
