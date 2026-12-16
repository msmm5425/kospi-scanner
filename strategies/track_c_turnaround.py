from __future__ import annotations

from typing import Any

import pandas as pd

from config.settings import settings


def evaluate_track_c(
    df: pd.DataFrame,
    supply: dict[str, Any],
    market_regime: str = "NORMAL",
    rs_20d: float = 0.0,
) -> dict[str, Any]:
    """Track C: 바닥권 장기 횡보 + OBV 선행 돌파 + 연속 수급 + 60/120MA 전환."""
    total_checks = 4
    if df is None or len(df) < 65:
        return {
            "track": "TRACK_C_TURNAROUND",
            "track_label": "Track C (바닥권 수급 매집 전환)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["데이터 부족(65거래일 미만)"],
            "invalidation_raw": None,
            "metrics": {},
        }

    row = df.iloc[-1]
    prev = df.iloc[-2]
    close_today = float(row["close"])
    prev_close = float(prev["close"])
    vol_today = float(row["volume"])
    vol_ma20_prev = float(row["vol_ma20_prev"]) if pd.notna(row.get("vol_ma20_prev")) else 0.0

    pre_hist_120 = df.iloc[:-1].tail(120)
    high_120d = float(pre_hist_120["high"].max())
    pre_20 = df.iloc[-21:-1]
    box_high_20 = float(pre_20["high"].max())
    box_low_20 = float(pre_20["low"].min())
    box_range_20 = ((box_high_20 - box_low_20) / box_low_20) if box_low_20 > 0 else 9.9
    drawdown_ratio = (prev_close / high_120d) if high_120d > 0 else 1.0

    failed: list[str] = []

    # 1. 바닥 박스권 (120일 고점 대비 충분한 조정 + 최근 20일 횡보)
    if drawdown_ratio > settings.track_c_max_ratio_to_120h or box_range_20 > settings.track_c_box_20d_range_max:
        b_fails = []
        if drawdown_ratio > settings.track_c_max_ratio_to_120h:
            b_fails.append(
                f"120일 고점 대비 조정 부족({drawdown_ratio * 100:.0f}% > {settings.track_c_max_ratio_to_120h * 100:.0f}%)"
            )
        if box_range_20 > settings.track_c_box_20d_range_max:
            b_fails.append(
                f"20일 박스권 폭 과다({box_range_20 * 100:.1f}% > {settings.track_c_box_20d_range_max * 100:.0f}%)"
            )
        failed.append(" / ".join(b_fails))

    # 2. OBV 선행 돌파 (주가는 40일 박스 상단+2% 이내이나 OBV가 40일 신고가 선행 돌파)
    pre_40 = df.iloc[-41:-1]
    high_40d = float(pre_40["high"].max())
    obv_40d_max = float(pre_40["obv"].max())
    obv_today = float(row["obv"])
    if not (close_today <= high_40d * 1.02 and obv_today > obv_40d_max):
        obv_fails = []
        if close_today > high_40d * 1.02:
            obv_fails.append("주가 이미 40일 고점 +2% 이상 이격")
        if obv_today <= obv_40d_max:
            obv_fails.append("OBV 40일 신고가 선행 돌파 미달")
        failed.append(" / ".join(obv_fails))

    # 3. 연속 수급 (최근 5거래일 중 외인·기관 합산 순매수일 2일 이상 + 5일 합산 순매수 양수)
    pos_days_5d = int(supply.get("pos_days_5d", 0))
    total_5d = int(supply.get("total_5d", 0))
    if pos_days_5d < settings.track_c_supply_pos_days_min or total_5d <= 0:
        failed.append(
            f"5일 연속 수급 부족 ({pos_days_5d}일 순매수, 합계 {total_5d:+,}주)"
        )

    # 4. 추세 전환 (당일 또는 전일 60MA/120MA 상향 돌파 안착 + 직전 20일 평균 대비 기준 거래량 이상)
    prev2 = df.iloc[-3]
    prev2_close = float(prev2["close"])
    ma60 = float(row["ma60"]) if pd.notna(row["ma60"]) else 0.0
    prev_ma60 = float(prev["ma60"]) if pd.notna(prev["ma60"]) else 0.0
    prev2_ma60 = float(prev2["ma60"]) if pd.notna(prev2["ma60"]) else 0.0
    ma120 = float(row["ma120"]) if pd.notna(row["ma120"]) else 0.0
    prev_ma120 = float(prev["ma120"]) if pd.notna(prev["ma120"]) else 0.0
    prev2_ma120 = float(prev2["ma120"]) if pd.notna(prev2["ma120"]) else 0.0

    cross_60_today = ma60 > 0 and prev_ma60 > 0 and prev_close < prev_ma60 and close_today >= ma60
    cross_120_today = ma120 > 0 and prev_ma120 > 0 and prev_close < prev_ma120 and close_today >= ma120
    cross_60_prev = ma60 > 0 and prev2_ma60 > 0 and prev2_close < prev2_ma60 and prev_close >= prev_ma60 and close_today >= ma60
    cross_120_prev = ma120 > 0 and prev2_ma120 > 0 and prev2_close < prev2_ma120 and prev_close >= prev_ma120 and close_today >= ma120
    cross_60 = cross_60_today or cross_60_prev
    cross_120 = cross_120_today or cross_120_prev
    vol_ratio = (vol_today / vol_ma20_prev) if vol_ma20_prev > 0 else 0.0

    if not ((cross_60 or cross_120) and vol_ratio >= settings.track_c_breakout_vol_ratio_min):
        t_fails = []
        if not (cross_60 or cross_120):
            t_fails.append("60/120일선 상향 돌파 미발생")
        if vol_ratio < settings.track_c_breakout_vol_ratio_min:
            t_fails.append(
                f"돌파 거래량 {vol_ratio * 100:.0f}% < {settings.track_c_breakout_vol_ratio_min * 100:.0f}%"
            )
        failed.append(" / ".join(t_fails))

    box_low_10d = float(df.iloc[-11:-1]["low"].min())
    atr14 = float(row["atr14"]) if pd.notna(row.get("atr14")) else (close_today * 0.03)
    max_risk_floor = close_today * (1.0 - settings.track_c_max_risk_pct / 100.0)
    if box_low_10d < max_risk_floor:
        today_low = float(row["low"]) if float(row.get("low") or 0) > 0 else box_low_10d
        tight_turnaround_stop = min(today_low, close_today - atr14)
        invalidation_raw = max(box_low_10d, tight_turnaround_stop)
    else:
        invalidation_raw = box_low_10d

    mode1 = {
        "track": "TRACK_C_TURNAROUND",
        "track_label": "Track C (바닥권 수급 매집 전환)",
        "passed": len(failed) == 0,
        "passed_count": total_checks - len(failed),
        "total_checks": total_checks,
        "failed_reasons": failed,
        "invalidation_raw": round(invalidation_raw, 2),
        "metrics": {
            "sub_mode": "MA60_120_TURN",
            "drawdown_ratio_to_120h_pct": round(drawdown_ratio * 100.0, 1),
            "box_range_20d_pct": round(box_range_20 * 100.0, 1),
            "box_low_10d": round(box_low_10d, 2),
            "pos_days_5d": pos_days_5d,
            "total_5d": total_5d,
            "breakout_vol_pct": round(vol_ratio * 100.0, 1),
            "crossed_ma": "120MA" if cross_120 else ("60MA" if cross_60 else "NONE"),
        },
    }
    if mode1["passed"]:
        return mode1

    # 보조 패턴 1(대장주 심층 Fib 0.45~0.78 N자 눌림 반등)
    mode2 = _evaluate_fib_pullback_rebound(df, supply)
    if mode2["passed"]:
        return mode2

    # 보조 패턴 2(변동성 정규화 ATR 눌림목 반등: 1파 >= 3*ATR 후 1.0~2.4*ATR 건전 조정)
    best_mode = mode2 if (mode2["passed_count"] / max(1, mode2["total_checks"])) > (mode1["passed_count"] / max(1, mode1["total_checks"])) else mode1
    if bool(getattr(settings, "enable_track_c_atr", True)):
        mode3 = _evaluate_atr_pullback_rebound(df, supply, market_regime=market_regime, rs_20d=rs_20d)
        if mode3["passed"]:
            return mode3
        if (mode3["passed_count"] / max(1, mode3["total_checks"])) > (best_mode["passed_count"] / max(1, best_mode["total_checks"])):
            best_mode = mode3
    return best_mode


def _evaluate_fib_pullback_rebound(df: pd.DataFrame, supply: dict[str, Any]) -> dict[str, Any]:
    """1파(+15%+) 상승 후 Fib 0.45~0.78 심층 눌림 + 거래량 건조 + RSI·KDJ·PPO 반등 전환."""
    total_checks = 4
    if df is None or len(df) < 50:
        return {
            "track": "TRACK_C_TURNAROUND",
            "track_label": "Track C (심층 Fib 눌림 반등)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["데이터 부족"],
            "invalidation_raw": None,
            "metrics": {"sub_mode": "FIB_REBOUND"},
        }

    row = df.iloc[-1]
    prev = df.iloc[-2]
    close_today = float(row["close"])
    open_today = float(row["open"])
    vol_today = float(row["volume"])
    atr14 = float(row["atr14"]) if pd.notna(row.get("atr14")) else (close_today * 0.03)
    ma60 = float(row["ma60"]) if pd.notna(row.get("ma60")) else 0.0
    ma120 = float(row["ma120"]) if pd.notna(row.get("ma120")) else 0.0

    highs = df["high"].astype(float)
    lows = df["low"].astype(float)
    vols = df["volume"].astype(float)

    win_len = min(len(df) - 4, 45)
    win_h = highs.iloc[-win_len - 4 : -4]
    if win_h.empty:
        return {
            "track": "TRACK_C_TURNAROUND",
            "track_label": "Track C (심층 Fib 눌림 반등)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["1파 구간 부족"],
            "invalidation_raw": None,
            "metrics": {"sub_mode": "FIB_REBOUND"},
        }

    peak_rel = int(win_h.values.argmax())
    peak_abs = (len(df) - win_len - 4) + peak_rel
    pre_lows = lows.iloc[max(0, peak_abs - 30) : peak_abs]
    if pre_lows.empty:
        return {
            "track": "TRACK_C_TURNAROUND",
            "track_label": "Track C (심층 Fib 눌림 반등)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["1파 저점 미확인"],
            "invalidation_raw": None,
            "metrics": {"sub_mode": "FIB_REBOUND"},
        }

    swing_high = float(highs.iloc[peak_abs])
    swing_low = float(pre_lows.min())
    wave1_gain_pct = ((swing_high - swing_low) / max(swing_low, 1e-8)) * 100.0
    fib_ret = (swing_high - close_today) / max(swing_high - swing_low, close_today * 0.01)

    failed: list[str] = []
    if not (wave1_gain_pct >= 15.0 and 0.45 <= fib_ret <= 0.78 and close_today >= swing_low * 1.02):
        failed.append(f"1파·Fib 눌림 폭 미달 (1파 +{wave1_gain_pct:.0f}%, Fib {fib_ret:.2f})")

    wave1_vols = vols.iloc[max(0, peak_abs - 6) : peak_abs + 1]
    wave2_vols = vols.iloc[peak_abs + 1 : -1]
    avg_v1 = float(wave1_vols.mean()) if not wave1_vols.empty else 1.0
    avg_v2 = float(wave2_vols.mean()) if not wave2_vols.empty else avg_v1
    dry_ratio = (avg_v2 / max(avg_v1, 1e-8))
    if not (dry_ratio <= 0.55 and vol_today >= avg_v2 * 1.15 and close_today > open_today and float(row.get("upper_wick_ratio", 0.0)) <= 0.42):
        failed.append(f"조정 거래량 건조·반등 양봉 미달 ({dry_ratio * 100:.0f}%)")

    rsi6_s = df["rsi6"].astype(float) if "rsi6" in df.columns else pd.Series([50.0] * len(df), index=df.index)
    kdj_s = df["kdj_j"].astype(float) if "kdj_j" in df.columns else pd.Series([50.0] * len(df), index=df.index)
    ppo_h = df["ppo_hist"].astype(float) if "ppo_hist" in df.columns else pd.Series([0.0] * len(df), index=df.index)
    had_flush = (float(rsi6_s.iloc[-6:].min()) <= 44.0) or (float(kdj_s.iloc[-6:].min()) <= 30.0)
    mom_turn = (
        float(rsi6_s.iloc[-1]) > float(rsi6_s.iloc[-2])
        and float(kdj_s.iloc[-1]) > float(kdj_s.iloc[-2])
        and float(ppo_h.iloc[-1]) >= float(ppo_h.iloc[-2])
    )
    ma_support_ok = (ma60 > 0 and close_today >= ma60 * 0.96) or (ma120 > 0 and close_today >= ma120 * 0.98)
    if not (had_flush and mom_turn and ma_support_ok):
        failed.append("RSI·KDJ·PPO 반등 전환 또는 장기선 지지 미충족")

    frgn_3d = int(supply.get("frgn_3d", 0))
    orgn_3d = int(supply.get("orgn_3d", 0))
    frgn_today = int(supply.get("frgn_today", 0))
    orgn_today = int(supply.get("orgn_today", 0))
    total_5d = int(supply.get("total_5d", 0))
    supply_ok = (frgn_3d + orgn_3d > 0) or (frgn_today + orgn_today > 0) or (total_5d > 0)
    if not supply_ok:
        failed.append("외인·기관 반등 수급 미확인")

    recent_low_4 = float(lows.iloc[-4:].min())
    max_risk_floor = close_today * (1.0 - settings.track_c_max_risk_pct / 100.0)
    if recent_low_4 < max_risk_floor:
        inval = max(recent_low_4, min(float(row["low"]), close_today - atr14))
    else:
        inval = recent_low_4

    return {
        "track": "TRACK_C_TURNAROUND",
        "track_label": "Track C (심층 Fib 눌림 반등)",
        "passed": len(failed) == 0,
        "passed_count": total_checks - len(failed),
        "total_checks": total_checks,
        "failed_reasons": failed,
        "invalidation_raw": round(inval, 2),
        "metrics": {
            "sub_mode": "FIB_REBOUND",
            "wave1_peak_idx": peak_abs,
            "wave1_gain_pct": round(wave1_gain_pct, 1),
            "fib_ret": round(fib_ret, 2),
            "vol_dry_pct": round(dry_ratio * 100.0, 1),
        },
    }


def _evaluate_atr_pullback_rebound(
    df: pd.DataFrame,
    supply: dict[str, Any],
    market_regime: str = "NORMAL",
    rs_20d: float = 0.0,
) -> dict[str, Any]:
    """[Tier 2-2] Track C_ATR: 1파 >= 3*ATR 상승 후 1.0~2.4*ATR 변동성 정규화 건전 눌림 반등."""
    total_checks = 4
    if df is None or len(df) < 40:
        return {
            "track": "TRACK_C_TURNAROUND",
            "track_label": "Track C (ATR 정규화 눌림 반등)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["데이터 부족"],
            "invalidation_raw": None,
            "metrics": {"sub_mode": "ATR_PULLBACK"},
        }

    row = df.iloc[-1]
    close_today = float(row["close"])
    open_today = float(row["open"])
    vol_today = float(row["volume"])
    atr14 = float(row["atr14"]) if pd.notna(row.get("atr14")) else (close_today * 0.03)
    ma20 = float(row["ma20"]) if pd.notna(row.get("ma20")) else 0.0
    ma20_prev5 = float(df["ma20"].iloc[-6]) if pd.notna(df["ma20"].iloc[-6]) else 0.0
    if atr14 <= 0.0:
        atr14 = close_today * 0.03

    highs = df["high"].astype(float)
    lows = df["low"].astype(float)
    vols = df["volume"].astype(float)

    peak_slice = highs.iloc[-30:-3]
    if peak_slice.empty:
        return {
            "track": "TRACK_C_TURNAROUND",
            "track_label": "Track C (ATR 정규화 눌림 반등)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["1파 구간 부족"],
            "invalidation_raw": None,
            "metrics": {"sub_mode": "ATR_PULLBACK"},
        }

    peak_rel = int(peak_slice.values.argmax())
    peak_abs = (len(df) - 30) + peak_rel
    peak_high = float(highs.iloc[peak_abs])
    pre_low_slice = lows.iloc[max(0, peak_abs - 25) : peak_abs]
    if pre_low_slice.empty:
        return {
            "track": "TRACK_C_TURNAROUND",
            "track_label": "Track C (ATR 정규화 눌림 반등)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["1파 저점 미확인"],
            "invalidation_raw": None,
            "metrics": {"sub_mode": "ATR_PULLBACK"},
        }

    pre_low = float(pre_low_slice.min())
    wave1_atr = (peak_high - pre_low) / atr14
    pb_slice = df.iloc[peak_abs + 1 : -1]
    pb_low = float(pb_slice["low"].min()) if not pb_slice.empty else float(row["low"])
    pb_atr = (peak_high - pb_low) / atr14

    failed: list[str] = []
    min_weak_rs = float(getattr(settings, "weak_regime_leader_min_rs_pct", 8.0))
    weak_rs_ok = (str(market_regime).upper() != "WEAK") or (float(rs_20d) >= min_weak_rs)
    if not (weak_rs_ok and ma20 > 0 and close_today >= ma20 * 0.995 and ma20 > ma20_prev5):
        failed.append("20MA 상승 추세 또는 약세장 상대강도 리더 조건 미충족")

    if not (wave1_atr >= 3.0 and 1.0 <= pb_atr <= 2.4 and close_today > pb_low):
        failed.append(f"ATR 파동/조정 폭 미달 (1파 {wave1_atr:.1f}ATR, 조정 {pb_atr:.1f}ATR)")

    w1_vols = vols.iloc[max(0, peak_abs - 5) : peak_abs + 1]
    pb_vols = pb_slice["volume"].astype(float) if not pb_slice.empty else vols.iloc[-4:-1]
    avg_v1 = float(w1_vols.mean()) if not w1_vols.empty else 1.0
    avg_pb = float(pb_vols.mean()) if not pb_vols.empty else avg_v1
    dry_ratio = avg_pb / max(avg_v1, 1e-8)
    ppo_now = float(row.get("ppo") or 0.0)
    ppo_h_now = float(row.get("ppo_hist") or 0.0)
    ppo_h_prev = float(df["ppo_hist"].iloc[-2]) if "ppo_hist" in df.columns else ppo_h_now
    uwick = float(row.get("upper_wick_ratio", 0.0))
    if not (
        dry_ratio <= 0.65
        and vol_today >= avg_pb * 1.15
        and close_today > open_today
        and uwick <= 0.42
        and (ppo_h_now >= ppo_h_prev or (ppo_now > 0.0 and close_today > float(df["close"].iloc[-2])))
    ):
        failed.append(f"ATR 눌림 거래량 건조·반등 양봉 미달 ({dry_ratio * 100:.0f}%)")

    frgn_3d = int(supply.get("frgn_3d", 0))
    orgn_3d = int(supply.get("orgn_3d", 0))
    frgn_today = int(supply.get("frgn_today", 0))
    orgn_today = int(supply.get("orgn_today", 0))
    total_5d = int(supply.get("total_5d", 0))
    if not ((frgn_3d + orgn_3d > 0) or (frgn_today + orgn_today > 0) or (total_5d > 0)):
        failed.append("외인·기관 반등 수급 미확인")

    max_risk_floor = close_today * (1.0 - settings.track_c_max_risk_pct / 100.0)
    inval = max(pb_low, min(float(row["low"]), close_today - atr14)) if pb_low < max_risk_floor else pb_low
    return {
        "track": "TRACK_C_TURNAROUND",
        "track_label": "Track C (ATR 정규화 눌림 반등)",
        "passed": len(failed) == 0,
        "passed_count": total_checks - len(failed),
        "total_checks": total_checks,
        "failed_reasons": failed,
        "invalidation_raw": round(inval, 2),
        "metrics": {
            "sub_mode": "ATR_PULLBACK",
            "wave1_peak_idx": peak_abs,
            "wave1_atr": round(wave1_atr, 2),
            "pb_atr": round(pb_atr, 2),
            "vol_dry_pct": round(dry_ratio * 100.0, 1),
        },
    }
