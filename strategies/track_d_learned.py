from __future__ import annotations

from typing import Any

import pandas as pd

from config.settings import settings
from indicators.technicals import (
    compute_bb_squeeze_percentile,
    evaluate_squeeze_and_cvd,
    evaluate_stealth_accumulation,
    evaluate_true_box_breakout,
)

_PATTERN_LABELS = {
    "BB_EXTREME_SQUEEZE": "볼린저 극수축 돌파",
    "ORG_STEALTH_5D": "기관 5일 매집 돌파",
    "MA_CONVERGENCE": "이평선 밀집 정배열 발산",
    "GAP_BREAKAWAY": "갭상승 장대돌파",
    "UPPER_SHADOW_ABSORB": "윗꼬리 매물소화 돌파",
    "DYNAMIC_DNA": "TOP20 발사대 DNA 적응 돌파",
}


def _eval_dynamic_dna_pattern(
    df: pd.DataFrame,
    supply: dict[str, Any],
    dna_formula: dict[str, Any] | None,
    rs_20d: float | None = None,
    marcap_krw: float | None = None,
) -> dict[str, Any] | None:
    """TOP 20 런치패드 DNA 백분위 공식 기반 동적 백업 패턴 평가 (+ 실전 노이즈 품질 컷)."""
    if not dna_formula or not dna_formula.get("enabled"):
        return None
    if df is None or len(df) < 35:
        return None

    row = df.iloc[-1]
    prev = df.iloc[-2]
    close_today = float(row["close"])
    open_today = float(row["open"])
    prev_close = float(prev["close"])
    vol_today = float(row["volume"])
    chg_today_pct = ((close_today - prev_close) / max(prev_close, 1e-8)) * 100.0

    # 실전 오답 분석 + 대조(Contrastive) 자동학습 기반 Track D DNA 품질 컷 (델타 합산으로 Secret 비노출 유지)
    chg_delta = max(-1.0, min(3.0, float(dna_formula.get("chg_min_delta") or 0.0)))
    min_dna_chg = max(1.5, float(getattr(settings, "track_d_dna_min_chg_pct", 3.5)) + chg_delta)
    if chg_today_pct < min_dna_chg:
        return None
    rs_delta = max(-2.0, min(10.0, float(dna_formula.get("rs_20d_min_delta") or 0.0)))
    min_dna_rs = float(getattr(settings, "track_d_dna_min_rs_20d", 6.0)) + rs_delta
    if rs_20d is not None and float(rs_20d) < min_dna_rs:
        return None
    max_dna_mc = int(getattr(settings, "track_d_dna_max_marcap_krw", 3_000_000_000_000))
    if marcap_krw is not None and float(marcap_krw) > 0 and float(marcap_krw) > max_dna_mc:
        return None
    vol_ma20_prev = (
        float(row["vol_ma20_prev"])
        if pd.notna(row.get("vol_ma20_prev")) and float(row["vol_ma20_prev"]) > 0
        else (float(row["vol_ma20"]) if pd.notna(row.get("vol_ma20")) else 0.0)
    )
    atr14 = float(row["atr14"]) if pd.notna(row.get("atr14")) else (close_today * 0.03)
    vol_ratio = (vol_today / vol_ma20_prev) if vol_ma20_prev > 0 else 0.0

    req_vol = max(1.5, float(dna_formula.get("launch_vol_min", 1.8)))
    raw_vol_max = dna_formula.get("launch_vol_max")
    max_vol_cap = max(req_vol + 1.5, float(raw_vol_max)) if raw_vol_max is not None else None
    uwick = float(row.get("upper_wick_ratio", 0.0))
    short_hi_10 = float(df.iloc[-11:-1]["high"].max())
    if close_today <= open_today or uwick > 0.44 or vol_ratio < req_vol or close_today < short_hi_10 * 0.985:
        return None
    if max_vol_cap is not None and vol_ratio > max_vol_cap:
        return None

    pre_bb_width = float(df["bb_width"].iloc[-9:-1].min()) if "bb_width" in df.columns and df["bb_width"].iloc[-9:-1].notna().any() else 12.0
    v_rec = float(df["volume"].iloc[-6:-1].mean())
    v_base = float(df["volume"].iloc[-24:-6].mean()) if len(df) >= 25 else v_rec
    pre_dry = (v_rec / max(v_base, 1e-8))
    pre_rsi = float(df["rsi6"].iloc[-2]) if "rsi6" in df.columns else 50.0
    ma20_pre = float(prev["ma20"]) if pd.notna(prev.get("ma20")) else prev_close
    dist_ma20 = ((prev_close - ma20_pre) / max(ma20_pre, 1e-8)) * 100.0

    rsi_hi = min(72.0, float(dna_formula.get("pre_rsi_max", 70.0)))
    rsi_lo = min(rsi_hi, max(15.0, float(dna_formula.get("pre_rsi_min", 25.0))))
    dist_hi = min(18.0, float(dna_formula.get("ma20_1d_dist_max", 12.0)))
    dist_lo = min(dist_hi, max(-10.0, float(dna_formula.get("ma20_1d_dist_min", -4.0))))
    checks = [
        pre_bb_width <= min(25.0, float(dna_formula.get("bb_width_max", 16.0))),
        pre_dry <= min(0.95, float(dna_formula.get("vol_dry_max", 0.85))),
        rsi_lo <= pre_rsi <= rsi_hi,
        dist_lo <= dist_ma20 <= dist_hi,
    ]
    matched_cnt = sum(1 for c in checks if c)
    if matched_cnt < 3:
        return None

    sq_cvd = evaluate_squeeze_and_cvd(df)
    true_box = (
        evaluate_true_box_breakout(df)
        if bool(getattr(settings, "enable_true_box_bonus", True))
        else {"passed": False, "note": ""}
    )
    stealth = (
        evaluate_stealth_accumulation(df, supply)
        if bool(getattr(settings, "enable_stealth_accum_bonus", True))
        else {"passed": False, "note": ""}
    )
    supply_ok = (int(supply.get("frgn_3d", 0)) + int(supply.get("orgn_3d", 0)) > 0) or (int(supply.get("frgn_today", 0)) + int(supply.get("orgn_today", 0)) > 0) or (int(supply.get("total_5d", 0)) > 0)
    if not (supply_ok or sq_cvd["cvd_absorption"]):
        return None

    low_5d = float(df.iloc[-6:-1]["low"].min())
    raw_inval = min(low_5d, close_today - 1.5 * atr14)
    max_risk_floor = close_today * (1.0 - settings.track_a_max_risk_pct / 100.0)
    if raw_inval < max_risk_floor:
        inval = max(raw_inval, min(float(row["low"]), close_today - atr14))
    else:
        inval = raw_inval
    return {
        "invalidation_raw": round(inval, 2),
        "metrics": {
            "sub_mode": "DYNAMIC_DNA",
            "dna_matched": matched_cnt,
            "pre_bb_width": round(pre_bb_width, 2),
            "pre_vol_dry": round(pre_dry, 2),
            "vol_ratio_x": round(vol_ratio, 2),
            "dominant_tag": dna_formula.get("dominant_tag", "TOP20 DNA"),
            "true_box_ok": bool(true_box["passed"]),
            "true_box_note": str(true_box.get("note") or ""),
            "stealth_accum_ok": bool(stealth["passed"]),
            "stealth_accum_note": str(stealth.get("note") or ""),
        },
    }


def _eval_single_pattern(pat: str, df: pd.DataFrame, supply: dict[str, Any]) -> dict[str, Any] | None:
    row = df.iloc[-1]
    prev = df.iloc[-2]
    close_today = float(row["close"])
    open_today = float(row["open"])
    high_today = float(row["high"])
    low_today = float(row["low"])
    prev_close = float(prev["close"])
    vol_today = float(row["volume"])
    vol_ma20_prev = (
        float(row["vol_ma20_prev"])
        if pd.notna(row.get("vol_ma20_prev")) and float(row["vol_ma20_prev"]) > 0
        else (float(row["vol_ma20"]) if pd.notna(row.get("vol_ma20")) else 0.0)
    )
    atr14 = float(row["atr14"]) if pd.notna(row.get("atr14")) else (close_today * 0.03)
    vol_ratio = (vol_today / vol_ma20_prev) if vol_ma20_prev > 0 else 0.0

    pre_5 = df.iloc[-6:-1]
    low_5d = float(pre_5["low"].min())
    high_5d = float(pre_5["high"].max())

    if pat == "BB_EXTREME_SQUEEZE":
        bb_pct = compute_bb_squeeze_percentile(df.iloc[:-1], window=60)
        bb_upper = float(row["bb_upper"]) if pd.notna(row.get("bb_upper")) else 0.0
        if bb_pct is not None and bb_pct <= 20.0 and bb_upper > 0 and close_today >= (bb_upper * 0.99) and vol_ratio >= 1.30:
            inval = min(low_5d, close_today - (1.5 * atr14))
            return {"invalidation_raw": round(inval, 2), "metrics": {"bb_pct": bb_pct, "vol_ratio_x": round(vol_ratio, 2)}}

    elif pat == "ORG_STEALTH_5D":
        orgn_series = supply.get("orgn_series") or []
        pos_orgn = sum(1 for x in orgn_series[-5:] if x > 0)
        pos_days = int(supply.get("pos_days_5d", 0))
        if (pos_orgn >= 3 or (pos_days >= 2 and int(supply.get("total_5d", 0)) > 0)) and close_today >= (high_5d * 0.985) and vol_ratio >= 1.25:
            return {"invalidation_raw": round(low_5d, 2), "metrics": {"pos_orgn_5d": pos_orgn, "vol_ratio_x": round(vol_ratio, 2)}}

    elif pat == "MA_CONVERGENCE":
        ma5_p = float(prev["ma5"]) if pd.notna(prev.get("ma5")) else 0.0
        ma20_p = float(prev["ma20"]) if pd.notna(prev.get("ma20")) else 0.0
        ma60_p = float(prev["ma60"]) if pd.notna(prev.get("ma60")) else 0.0
        ma5 = float(row["ma5"]) if pd.notna(row.get("ma5")) else 0.0
        ma20 = float(row["ma20"]) if pd.notna(row.get("ma20")) else 0.0
        ma60 = float(row["ma60"]) if pd.notna(row.get("ma60")) else 0.0
        if ma5_p > 0 and ma20_p > 0 and ma60_p > 0:
            spread = (max(ma5_p, ma20_p, ma60_p) / min(ma5_p, ma20_p, ma60_p)) - 1.0
            if spread <= 0.045 and close_today >= max(ma5, ma20, ma60) and vol_ratio >= 1.30:
                inval = min(low_5d, close_today - (1.5 * atr14))
                return {"invalidation_raw": round(inval, 2), "metrics": {"ma_spread_pct": round(spread * 100, 2), "vol_ratio_x": round(vol_ratio, 2)}}

    elif pat == "GAP_BREAKAWAY":
        gap_pct = ((open_today - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
        wick = float(row.get("upper_wick_ratio", 1.0))
        if gap_pct >= 2.0 and close_today > open_today and wick <= 0.35 and vol_ratio >= 1.40:
            inval = max(low_today, prev_close * 0.96)
            return {"invalidation_raw": round(inval, 2), "metrics": {"gap_pct": round(gap_pct, 2), "vol_ratio_x": round(vol_ratio, 2)}}

    elif pat == "UPPER_SHADOW_ABSORB":
        pre_10 = df.iloc[-11:-1]
        absorb_cnt = 0
        for _, bar in pre_10.iterrows():
            vma = float(bar.get("vol_ma20_prev") or bar.get("vol_ma20") or 0.0)
            if float(bar.get("upper_wick_ratio", 0.0)) >= 0.32 and vma > 0 and float(bar["volume"]) >= (vma * 1.3):
                absorb_cnt += 1
        if absorb_cnt >= 2 and close_today >= (high_5d * 0.985) and vol_ratio >= 1.30:
            return {"invalidation_raw": round(low_5d, 2), "metrics": {"absorb_cnt": absorb_cnt, "vol_ratio_x": round(vol_ratio, 2)}}

    return None


def evaluate_track_d(
    df: pd.DataFrame,
    supply: dict[str, Any],
    promoted_patterns: list[str] | None = None,
    dna_formula: dict[str, Any] | None = None,
    rs_20d: float | None = None,
    marcap_krw: float | None = None,
) -> dict[str, Any]:
    """자동 학습(AutoLearner)으로 승격된 Track D 신규 패턴 + 동적 TOP20 DNA 공식을 평가한다."""
    patterns = [str(p).upper() for p in (promoted_patterns or []) if str(p).upper() in _PATTERN_LABELS and str(p).upper() != "DYNAMIC_DNA"]
    dna_enabled = bool(dna_formula and dna_formula.get("enabled"))
    if not patterns and not dna_enabled:
        return {
            "track": "TRACK_D",
            "track_label": "Track D (미승격)",
            "passed": False,
            "passed_count": 0,
            "total_checks": 1,
            "failed_reasons": ["승격된 Track D 패턴 없음"],
            "invalidation_raw": None,
            "metrics": {},
        }

    if df is None or len(df) < 65:
        return {
            "track": "TRACK_D",
            "track_label": "Track D",
            "passed": False,
            "passed_count": 0,
            "total_checks": 1,
            "failed_reasons": ["데이터 부족(65거래일 미만)"],
            "invalidation_raw": None,
            "metrics": {},
        }

    for pat in patterns:
        hit = _eval_single_pattern(pat, df, supply)
        if hit is not None:
            pat_metrics = dict(hit.get("metrics") or {})
            pat_metrics.setdefault("sub_mode", pat)
            return {
                "track": f"TRACK_D_{pat}",
                "track_label": f"Track D ({_PATTERN_LABELS[pat]} · 자동승격)",
                "passed": True,
                "passed_count": 1,
                "total_checks": 1,
                "failed_reasons": [],
                "invalidation_raw": hit["invalidation_raw"],
                "metrics": pat_metrics,
            }

    if dna_enabled:
        hit_dna = _eval_dynamic_dna_pattern(
            df,
            supply,
            dna_formula,
            rs_20d=rs_20d,
            marcap_krw=marcap_krw,
        )
        if hit_dna is not None:
            dom = str((hit_dna.get("metrics") or {}).get("dominant_tag") or "TOP20 DNA")
            return {
                "track": "TRACK_D_DYNAMIC_DNA",
                "track_label": f"Track D ({dom} · 자동DNA)",
                "passed": True,
                "passed_count": 1,
                "total_checks": 1,
                "failed_reasons": [],
                "invalidation_raw": hit_dna["invalidation_raw"],
                "metrics": hit_dna["metrics"],
            }

    active_names = [*patterns, *(("DYNAMIC_DNA",) if dna_enabled else ())]
    return {
        "track": "TRACK_D",
        "track_label": "Track D",
        "passed": False,
        "passed_count": 0,
        "total_checks": max(1, len(active_names)),
        "failed_reasons": [f"Track D 승격 패턴({', '.join(active_names)}) 조건 미충족"],
        "invalidation_raw": None,
        "metrics": {},
    }
