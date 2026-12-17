from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from indicators.technicals import evaluate_squeeze_and_cvd


def evaluate_track_e(
    df: pd.DataFrame,
    supply: dict[str, Any],
) -> dict[str, Any]:
    """Track E: 전저점 유동성 스윕(SFP · 와이코프 스프링 개미털기) + 외인·기관 수급 바닥 반전."""
    total_checks = 4
    if df is None or len(df) < 35:
        return {
            "track": "TRACK_E_SFP",
            "track_label": "Track E (SFP·스프링 바닥 반전)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["데이터 부족(35거래일 미만)"],
            "invalidation_raw": None,
            "metrics": {},
        }

    row = df.iloc[-1]
    prev = df.iloc[-2]
    close_today = float(row["close"])
    open_today = float(row["open"])
    vol_today = float(row["volume"])
    vol_ma20_prev = (
        float(row["vol_ma20_prev"])
        if pd.notna(row.get("vol_ma20_prev")) and float(row["vol_ma20_prev"]) > 0
        else (float(row["vol_ma20"]) if pd.notna(row.get("vol_ma20")) else 0.0)
    )
    obv_today = float(row.get("obv") or 0.0)
    obv_ma5 = float(row.get("obv_ma5") or 0.0)

    lows = df["low"].astype(float)
    rsi6 = df["rsi6"].astype(float) if "rsi6" in df.columns else pd.Series([50.0] * len(df), index=df.index)
    ppo = df["ppo"].astype(float) if "ppo" in df.columns else pd.Series([0.0] * len(df), index=df.index)
    ppo_hist = df["ppo_hist"].astype(float) if "ppo_hist" in df.columns else pd.Series([0.0] * len(df), index=df.index)
    kdj_j = df["kdj_j"].astype(float) if "kdj_j" in df.columns else pd.Series([50.0] * len(df), index=df.index)

    span = min(len(lows) - 3, 60)
    prior_slice = lows.iloc[-span - 3 : -3]
    prior_floor = float(prior_slice.min()) if not prior_slice.empty else close_today
    sweep_win = df.iloc[-3:]
    sweep_min_low = float(sweep_win["low"].min())
    sweep_depth_pct = ((prior_floor - sweep_min_low) / max(prior_floor, 1e-8)) * 100.0

    max_lwick_3 = 0.0
    for _, rw in sweep_win.iterrows():
        ro, rc, rh, rl = float(rw["open"]), float(rw["close"]), float(rw["high"]), float(rw["low"])
        w_ratio = (min(ro, rc) - rl) / max(rh - rl, 1e-10)
        if w_ratio > max_lwick_3:
            max_lwick_3 = w_ratio

    prior_idx_rel = int(np.argmin(prior_slice.values)) if not prior_slice.empty else 0
    prior_abs_idx = len(lows) - span - 3 + prior_idx_rel
    has_gap = (len(lows) - 1 - prior_abs_idx) >= 6

    failed: list[str] = []

    # 1. 전저점 스윕(-0.2% ~ -5.0%, 최소 6거래일 이상 이격) 후 아래꼬리(>=35%) 및 지지선 재탈환 양봉
    swept_floor = has_gap and (0.2 <= sweep_depth_pct <= 5.0)
    reclaimed = (
        (prior_floor * 1.001 <= close_today <= prior_floor * 1.06)
        and (close_today > open_today)
        and (max_lwick_3 >= 0.35)
    )
    if not (swept_floor and reclaimed):
        s_fails = []
        if not swept_floor:
            s_fails.append(f"전저점 스윕 범위 미달 ({sweep_depth_pct:.1f}%)")
        if not reclaimed:
            s_fails.append(f"바닥 지지선 재탈환·아래꼬리 부족 (아래꼬리 {max_lwick_3 * 100:.0f}%)")
        failed.append(" / ".join(s_fails))

    # 2. 반전 거래량 확인 (20일 평균 대비 1.45배 이상)
    vol_ratio = (vol_today / vol_ma20_prev) if vol_ma20_prev > 0 else 0.0
    if vol_ratio < 1.45:
        failed.append(f"반전 거래량 {vol_ratio * 100:.0f}% < 145%")

    # 3. PPO·RSI(6) 강세 다이버전스 또는 KDJ 바닥 급반전
    min_rsi6_5 = float(rsi6.iloc[-5:].min())
    min_ppo_5 = float(ppo.iloc[-5:].min())
    min_kdj_5 = float(kdj_j.iloc[-5:].min())
    rsi_rising = float(rsi6.iloc[-1]) > float(rsi6.iloc[-2])
    rsi_div = has_gap and rsi_rising and (min_rsi6_5 >= float(rsi6.iloc[prior_abs_idx]) + 2.5)
    ppo_turn = float(ppo_hist.iloc[-1]) > float(ppo_hist.iloc[-2])
    ppo_div = has_gap and (min_ppo_5 >= float(ppo.iloc[prior_abs_idx]) + 0.10) and ppo_turn
    kdj_turn = has_gap and (min_kdj_5 <= 28.0) and (float(kdj_j.iloc[-1]) > float(kdj_j.iloc[-2])) and rsi_rising

    if not (ppo_div or rsi_div or kdj_turn):
        failed.append("PPO/RSI 다이버전스·KDJ 바닥 반전 미확인")

    # 4. 한국 시장 역배열 함정 방지용 외인·기관 수급 + OBV/CVD 매집 필수 확인
    sq_cvd = evaluate_squeeze_and_cvd(df)
    frgn_3d = int(supply.get("frgn_3d", 0))
    orgn_3d = int(supply.get("orgn_3d", 0))
    frgn_today = int(supply.get("frgn_today", 0))
    orgn_today = int(supply.get("orgn_today", 0))
    total_5d = int(supply.get("total_5d", 0))
    supply_ok = (frgn_3d + orgn_3d > 0) or (frgn_today + orgn_today > 0) or (total_5d > 0)
    flow_ok = obv_today >= obv_ma5 or bool(sq_cvd["cvd_absorption"])
    if not (supply_ok and flow_ok):
        f_fails = []
        if not supply_ok:
            f_fails.append("외인·기관 수급 미유입")
        if not flow_ok:
            f_fails.append("OBV·CVD 매집 미확인")
        failed.append(" & ".join(f_fails))

    invalidation_raw = round(sweep_min_low * 0.995, 2)
    div_type = "PPO·RSI 다이버전스" if (ppo_div and rsi_div) else ("PPO/RSI 다이버전스" if (ppo_div or rsi_div) else "KDJ 반전")
    return {
        "track": "TRACK_E_SFP",
        "track_label": "Track E (SFP·스프링 바닥 반전)",
        "passed": len(failed) == 0,
        "passed_count": total_checks - len(failed),
        "total_checks": total_checks,
        "failed_reasons": failed,
        "invalidation_raw": invalidation_raw,
        "metrics": {
            "sub_mode": "SFP_SPRING",
            "prior_floor": round(prior_floor, 2),
            "sweep_depth_pct": round(sweep_depth_pct, 2),
            "lower_wick_max_pct": round(max_lwick_3 * 100.0, 1),
            "rebound_vol_pct": round(vol_ratio * 100.0, 1),
            "divergence_type": div_type,
        },
    }
