from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config.settings import settings


def _evaluate_sr_flip_retest(df: pd.DataFrame, supply: dict[str, Any]) -> dict[str, Any]:
    """보조 패턴(S-R Flip): 전고점 저항 돌파 후 거래량 감소 눌림 리테스트·지지 전환 양봉 재점화."""
    total_checks = 4
    if df is None or len(df) < 35:
        return {
            "track": "TRACK_B_PULLBACK",
            "track_label": "Track B (S-R Flip 저항·지지 전환)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["데이터 부족"],
            "invalidation_raw": None,
            "metrics": {"sub_mode": "SR_FLIP"},
        }

    row = df.iloc[-1]
    close_today = float(row["close"])
    open_today = float(row["open"])
    vol_today = float(row["volume"])
    vol_ma20_prev = (
        float(row["vol_ma20_prev"])
        if pd.notna(row.get("vol_ma20_prev")) and float(row["vol_ma20_prev"]) > 0
        else (float(row["vol_ma20"]) if pd.notna(row.get("vol_ma20")) else 0.0)
    )
    atr14 = float(row["atr14"]) if pd.notna(row.get("atr14")) else (close_today * 0.03)
    obv_today = float(row.get("obv") or 0.0)
    obv_6d_ago = float(df["obv"].iloc[-6]) if len(df) >= 6 else obv_today

    look_start = max(0, len(df) - 45)
    prior_box = df.iloc[look_start:-5]
    if prior_box.empty:
        return {
            "track": "TRACK_B_PULLBACK",
            "track_label": "Track B (S-R Flip 저항·지지 전환)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["박스 구간 부족"],
            "invalidation_raw": None,
            "metrics": {"sub_mode": "SR_FLIP"},
        }

    res_high = float(prior_box["high"].max())
    had_break = False
    breakout_vol = vol_ma20_prev
    breakout_idx = len(df) - 3
    for idx_pos in range(len(df) - 5, len(df) - 2):
        bar = df.iloc[idx_pos]
        if float(bar["close"]) >= res_high * 1.001 and float(bar["close"]) >= float(bar["open"]):
            vma_b = (
                float(bar["vol_ma20_prev"])
                if pd.notna(bar.get("vol_ma20_prev")) and float(bar["vol_ma20_prev"]) > 0
                else (vol_ma20_prev or 1.0)
            )
            if vma_b > 0 and float(bar["volume"]) >= vma_b * 1.35:
                had_break = True
                breakout_vol = max(breakout_vol, float(bar["volume"]))
                breakout_idx = idx_pos

    failed: list[str] = []
    if not had_break:
        failed.append("최근 저항 돌파봉 부재")

    retest_win = df.iloc[breakout_idx + 1 :] if had_break else df.iloc[-3:]
    touch_low = float(retest_win["low"].min())
    retest_zone_ok = (res_high * 0.985 <= touch_low <= res_high * 1.018) and (res_high * 1.000 <= close_today <= res_high * 1.06)
    pb_bars = df.iloc[breakout_idx + 1 : -1] if had_break else df.iloc[-4:-1]
    pb_red = pb_bars[pb_bars["close"].astype(float) < pb_bars["open"].astype(float)]
    max_pb_vol = float(pb_red["volume"].max()) if not pb_red.empty else (float(pb_bars["volume"].max()) if not pb_bars.empty else float(df.iloc[-2]["volume"]))
    dry_ok = breakout_vol > 0 and max_pb_vol <= breakout_vol * 0.80
    if not (retest_zone_ok and dry_ok):
        r_fails = []
        if not retest_zone_ok:
            r_fails.append("전고점 지지 리테스트·안착 미달")
        if not dry_ok:
            r_fails.append("눌림 거래량 건조 부족")
        failed.append(" / ".join(r_fails))

    vol_reignite = (vol_today / vol_ma20_prev) if vol_ma20_prev > 0 else 0.0
    uwick = float(row.get("upper_wick_ratio", 0.0))
    ppo_hist_now = float(row.get("ppo_hist") or 0.0)
    ppo_hist_prev = float(df["ppo_hist"].iloc[-2]) if "ppo_hist" in df.columns else ppo_hist_now
    ma5 = float(row["ma5"]) if pd.notna(row.get("ma5")) else close_today
    ma20 = float(row["ma20"]) if pd.notna(row.get("ma20")) else close_today
    bounce_ok = (
        close_today > open_today
        and uwick <= 0.42
        and vol_reignite >= 1.15
        and (ma5 >= ma20 * 0.99 or ppo_hist_now >= ppo_hist_prev)
    )
    if not bounce_ok:
        failed.append("S-R Flip 반등 양봉·거래량 미달")

    frgn_3d = int(supply.get("frgn_3d", 0))
    orgn_3d = int(supply.get("orgn_3d", 0))
    frgn_today = int(supply.get("frgn_today", 0))
    orgn_today = int(supply.get("orgn_today", 0))
    total_5d = int(supply.get("total_5d", 0))
    supply_ok = (frgn_3d + orgn_3d > 0) or (frgn_today + orgn_today > 0) or (total_5d > 0)
    if not (supply_ok and obv_today >= obv_6d_ago):
        failed.append("수급 또는 OBV 흐름 미흡")

    raw_stop = min(touch_low, res_high * 0.985)
    max_risk_floor = close_today * (1.0 - settings.track_b_max_risk_pct / 100.0)
    if raw_stop < max_risk_floor:
        invalidation_raw = max(raw_stop, min(float(row["low"]), close_today - atr14))
    else:
        invalidation_raw = raw_stop

    return {
        "track": "TRACK_B_PULLBACK",
        "track_label": "Track B (S-R Flip 저항·지지 전환)",
        "passed": len(failed) == 0,
        "passed_count": total_checks - len(failed),
        "total_checks": total_checks,
        "failed_reasons": failed,
        "invalidation_raw": round(invalidation_raw, 2),
        "metrics": {
            "sub_mode": "SR_FLIP",
            "anchor_idx": breakout_idx,
            "res_high": round(res_high, 2),
            "touch_low": round(touch_low, 2),
            "reignite_vol_pct": round(vol_reignite * 100.0, 1),
        },
    }


def _desc_trendline_broken(adj_df: pd.DataFrame, close_today: float) -> bool:
    """조정 구간 고점 하락 추세선 상향 돌파 여부 확인."""
    if len(adj_df) < 2:
        return False
    highs = adj_df["high"].astype(float).tolist()
    n = len(highs)
    # 조정 초반 고점과 최근 조정 고점을 잇는 하향 추세선 외삽
    peak_idx = int(np.argmax(highs[: max(1, n - 1)]))
    last_adj_idx = n - 1
    if last_adj_idx <= peak_idx:
        return close_today > highs[peak_idx]
    slope = max((highs[j] - highs[peak_idx]) / float(j - peak_idx) for j in range(peak_idx + 1, n))
    if slope >= 0:
        return close_today > float(max(highs))
    projected_line = highs[peak_idx] + slope * float(n - peak_idx)
    return close_today > max(projected_line, highs[last_adj_idx])


def evaluate_track_b(
    df: pd.DataFrame,
    supply: dict[str, Any],
) -> dict[str, Any]:
    """Track B: 기준봉(+7.5%, 거래량 180%+) 후 저위험 눌림목 재점화 (Qullamaggie / O'Neil)."""
    total_checks = 5
    if df is None or len(df) < 35:
        return {
            "track": "TRACK_B_PULLBACK",
            "track_label": "Track B (기준봉 눌림목 재점화)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["데이터 부족(35거래일 미만)"],
            "invalidation_raw": None,
            "metrics": {},
        }

    last_idx = len(df) - 1
    row = df.iloc[-1]
    prev_row = df.iloc[-2]
    close_today = float(row["close"])
    vol_today = float(row["volume"])
    prev_vol = float(prev_row["volume"])
    ma5_today = float(row["ma5"]) if pd.notna(row["ma5"]) else 0.0
    ma20_today = float(row["ma20"]) if pd.notna(row["ma20"]) else 0.0
    obv_today = float(row["obv"])

    # 1. 직전 4~15거래일 내 기준봉 탐색
    lo_idx = max(20, last_idx - settings.track_b_lookback_max_days)
    hi_idx = last_idx - settings.track_b_lookback_min_days
    anchor_idx: int | None = None
    best_near_anchor: tuple[float, float] | None = None

    for idx in range(hi_idx, lo_idx - 1, -1):
        cand = df.iloc[idx]
        c_chg = float(cand["chg_pct"])
        c_vol = float(cand["volume"])
        c_vma20 = float(cand["vol_ma20_prev"]) if pd.notna(cand.get("vol_ma20_prev")) else float(cand.get("vol_ma20") or 0.0)
        v_mult = (c_vol / c_vma20) if c_vma20 > 0 else 0.0
        if cand["close"] > cand["open"]:
            if best_near_anchor is None or c_chg > best_near_anchor[0]:
                best_near_anchor = (c_chg, v_mult)
            if c_chg >= settings.track_b_anchor_min_chg_pct and v_mult >= settings.track_b_anchor_min_vol_ratio:
                anchor_idx = idx
                break

    if anchor_idx is None:
        sr_res = _evaluate_sr_flip_retest(df, supply)
        if sr_res["passed"]:
            return sr_res
        htf_res = (
            _evaluate_htf_high_tight_flag(df, supply)
            if bool(getattr(settings, "enable_track_b_htf", True))
            else None
        )
        if htf_res and htf_res["passed"]:
            return htf_res
        hint = (
            f"(최근 최대 양봉 +{best_near_anchor[0]:.1f}%, 거래량 {best_near_anchor[1] * 100:.0f}%)"
            if best_near_anchor
            else "(4~15일 내 기준봉 없음)"
        )
        mode1_fail = {
            "track": "TRACK_B_PULLBACK",
            "track_label": "Track B (기준봉 눌림목 재점화)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": [f"기준봉 조건 미충족 {hint}"],
            "invalidation_raw": None,
            "metrics": {},
        }
        best_alt = sr_res
        if htf_res and htf_res["passed_count"] > best_alt["passed_count"]:
            best_alt = htf_res
        return best_alt if best_alt["passed_count"] >= 3 else mode1_fail

    anchor = df.iloc[anchor_idx]
    anchor_mid = (float(anchor["open"]) + float(anchor["close"])) / 2.0
    anchor_low = float(anchor["low"])
    anchor_vol = float(anchor["volume"])
    anchor_obv = float(anchor["obv"])
    anchor_prev_obv = float(df["obv"].iloc[anchor_idx - 1]) if anchor_idx > 0 else anchor_obv

    adj_df = df.iloc[anchor_idx + 1 : last_idx]
    if adj_df.empty:
        return _evaluate_sr_flip_retest(df, supply)
    failed: list[str] = []

    # 2. 건전한 조정 (일시적 -4% 이내 흔들기는 허용하되 기준봉 저가·중심대 및 20MA 위 재회복 필수)
    min_adj_close = float(adj_df["close"].min())
    adj_low_min = float(adj_df["low"].min())
    support_floor = max(anchor_low * 0.99, anchor_mid * 0.96)
    ma20_adj_ok = bool((adj_df["close"] >= adj_df["ma20"] * 0.975).all())
    ma20_reclaim_ok = ma20_today <= 0 or close_today >= ma20_today
    mid_ok = min_adj_close >= support_floor and close_today >= (anchor_mid * 0.975)
    if not (ma20_adj_ok and ma20_reclaim_ok and mid_ok):
        adj_fails = []
        if not mid_ok:
            prefix = "조정 중" if close_today >= (anchor_mid * 0.975) else "종가"
            adj_fails.append(f"{prefix} 기준봉 중심({anchor_mid:,.0f}) 이탈")
        if not (ma20_adj_ok and ma20_reclaim_ok):
            adj_fails.append("조정 중 20MA 이탈")
        failed.append(" / ".join(adj_fails))

    # 3. 거래량 건조 (조정 기간 평균 거래량 <= 기준봉 거래량의 기준 비율)
    adj_vol_mean = float(adj_df["volume"].mean())
    adj_vol_ratio = (adj_vol_mean / anchor_vol) if anchor_vol > 0 else 9.9
    if adj_vol_ratio > settings.track_b_adj_max_vol_vs_anchor:
        failed.append(
            f"조정 거래량 건조 미흡 ({adj_vol_ratio * 100:.0f}% > {settings.track_b_adj_max_vol_vs_anchor * 100:.0f}%)"
        )

    # 4. 저위험 재점화 (5MA 또는 하락추세선 돌파 + 전일 대비 거래량 확장)
    trend_ok = (ma5_today > 0 and close_today >= ma5_today) or _desc_trendline_broken(adj_df, close_today)
    vol_reignite_ratio = (vol_today / prev_vol) if prev_vol > 0 else 0.0
    if not (trend_ok and vol_reignite_ratio >= settings.track_b_reignite_min_vol_vs_prev):
        re_fails = []
        if not trend_ok:
            re_fails.append("5MA/추세선 재돌파 미완")
        if vol_reignite_ratio < settings.track_b_reignite_min_vol_vs_prev:
            re_fails.append(
                f"전일비 거래량 {vol_reignite_ratio * 100:.0f}% < {settings.track_b_reignite_min_vol_vs_prev * 100:.0f}%"
            )
        failed.append(" / ".join(re_fails))

    # 5. 당일 OBV 회복 유지 + 외인·기관 순매수 전환
    obv_intact = obv_today >= anchor_prev_obv
    frgn_3d = int(supply.get("frgn_3d", 0))
    orgn_3d = int(supply.get("orgn_3d", 0))
    frgn_today = int(supply.get("frgn_today", 0))
    orgn_today = int(supply.get("orgn_today", 0))
    total_5d = int(supply.get("total_5d", 0))
    supply_ok = (frgn_3d + orgn_3d > 0) or (frgn_today + orgn_today > 0) or (total_5d > 0)
    if not (obv_intact and supply_ok):
        s_fails = []
        if not obv_intact:
            s_fails.append("조정 중 OBV 훼손")
        if not supply_ok:
            s_fails.append("3일 수급 순매수 전환 미확인")
        failed.append(" & ".join(s_fails))

    invalidation_raw = min(adj_low_min, float(row["low"]), anchor_mid)
    mode1_res = {
        "track": "TRACK_B_PULLBACK",
        "track_label": "Track B (기준봉 눌림목 재점화)",
        "passed": len(failed) == 0,
        "passed_count": total_checks - len(failed),
        "total_checks": total_checks,
        "failed_reasons": failed,
        "invalidation_raw": round(invalidation_raw, 2),
        "metrics": {
            "sub_mode": "ANCHOR_PULLBACK",
            "anchor_idx": anchor_idx,
            "anchor_date": str(anchor["date"]),
            "anchor_days_ago": last_idx - anchor_idx,
            "anchor_chg_pct": round(float(anchor["chg_pct"]), 2),
            "anchor_mid": round(anchor_mid, 2),
            "adj_vol_vs_anchor_pct": round(adj_vol_ratio * 100.0, 1),
            "reignite_vol_vs_prev_pct": round(vol_reignite_ratio * 100.0, 1),
        },
    }
    if mode1_res["passed"]:
        return mode1_res

    sr_res = _evaluate_sr_flip_retest(df, supply)
    if sr_res["passed"]:
        return sr_res
    if bool(getattr(settings, "enable_track_b_htf", True)):
        htf_res = _evaluate_htf_high_tight_flag(df, supply)
        if htf_res["passed"]:
            return htf_res
    return mode1_res


def _evaluate_htf_high_tight_flag(df: pd.DataFrame, supply: dict[str, Any]) -> dict[str, Any]:
    """[Tier 2-1] Track B_HTF: 선행 강세 랠리(+15%+) 후 전고점 상단(93.5%~100.5%) 초타이트 횡보·저점상향 재점화."""
    total_checks = 4
    if df is None or len(df) < 35:
        return {
            "track": "TRACK_B_PULLBACK",
            "track_label": "Track B (HTF 고점 타이트 플래그)",
            "passed": False,
            "passed_count": 0,
            "total_checks": total_checks,
            "failed_reasons": ["데이터 부족"],
            "invalidation_raw": None,
            "metrics": {"sub_mode": "HTF_PULLBACK"},
        }

    row = df.iloc[-1]
    close_today = float(row["close"])
    open_today = float(row["open"])
    vol_today = float(row["volume"])
    atr14 = float(row["atr14"]) if pd.notna(row.get("atr14")) else (close_today * 0.03)
    ma20 = float(row["ma20"]) if pd.notna(row.get("ma20")) else 0.0
    ma20_prev5 = float(df["ma20"].iloc[-6]) if pd.notna(df["ma20"].iloc[-6]) else 0.0
    vol_ma20_prev = (
        float(row["vol_ma20_prev"])
        if pd.notna(row.get("vol_ma20_prev")) and float(row["vol_ma20_prev"]) > 0
        else (float(row["vol_ma20"]) if pd.notna(row.get("vol_ma20")) else 0.0)
    )

    pre_20 = df.iloc[-21:-1]
    high_20_prev = float(pre_20["high"].max())
    low_20_prev = float(pre_20["low"].min())
    impulse_pct = ((high_20_prev - low_20_prev) / max(low_20_prev, 1e-8)) * 100.0
    impulse_atr = (high_20_prev - low_20_prev) / max(atr14, 1e-12)

    low_8_htf = float(df.iloc[-9:-1]["low"].min())
    low_4_rec = float(df.iloc[-5:-1]["low"].min())
    low_4_prev = float(df.iloc[-9:-5]["low"].min())

    failed: list[str] = []
    # 1. 선행 강세 임펄스 + 20MA 상승 추세
    if not ((impulse_pct >= 15.0 or impulse_atr >= 3.5) and ma20 > 0 and close_today >= ma20 and ma20 >= ma20_prev5):
        failed.append(f"HTF 선행 랠리/추세 미달 (+{impulse_pct:.1f}%)")

    # 2. 전고점 상단 초타이트 횡보 + 저점 상향(Higher Low)
    tight_ok = (
        (high_20_prev * 0.935 <= close_today <= high_20_prev * 1.01)
        and (low_8_htf >= high_20_prev * 0.91)
        and (low_4_rec >= low_4_prev * 0.995)
    )
    if not tight_ok:
        failed.append("고점 상단 타이트 횡보·저점상향 미달")

    # 3. 건전한 재점화 양봉 + 거래량 확장 + PPO 강세/반등(Bybit ppo_turn_up or ppo_bull)
    vol_ratio = (vol_today / vol_ma20_prev) if vol_ma20_prev > 0 else 0.0
    uwick = float(row.get("upper_wick_ratio", 0.0))
    ppo_now = float(row.get("ppo") or 0.0)
    ppo_h_now = float(row.get("ppo_hist") or 0.0)
    ppo_h_prev = float(df["ppo_hist"].iloc[-2]) if "ppo_hist" in df.columns else ppo_h_now
    if not (
        close_today > open_today
        and uwick <= 0.42
        and vol_ratio >= 1.25
        and (ppo_h_now >= ppo_h_prev or ppo_now > 0.0)
    ):
        failed.append("HTF 재점화 양봉·거래량·PPO 미달")

    # 4. 수급 뒷받침
    frgn_3d = int(supply.get("frgn_3d", 0))
    orgn_3d = int(supply.get("orgn_3d", 0))
    frgn_today = int(supply.get("frgn_today", 0))
    orgn_today = int(supply.get("orgn_today", 0))
    total_5d = int(supply.get("total_5d", 0))
    if not ((frgn_3d + orgn_3d > 0) or (frgn_today + orgn_today > 0) or (total_5d > 0)):
        failed.append("외인·기관 수급 미확인")

    raw_stop = min(low_4_rec, float(row["low"]))
    max_risk_floor = close_today * (1.0 - settings.track_b_max_risk_pct / 100.0)
    inval = max(raw_stop, min(float(row["low"]), close_today - atr14)) if raw_stop < max_risk_floor else raw_stop
    return {
        "track": "TRACK_B_PULLBACK",
        "track_label": "Track B (HTF 고점 타이트 플래그)",
        "passed": len(failed) == 0,
        "passed_count": total_checks - len(failed),
        "total_checks": total_checks,
        "failed_reasons": failed,
        "invalidation_raw": round(inval, 2),
        "metrics": {
            "sub_mode": "HTF_PULLBACK",
            "impulse_pct": round(impulse_pct, 1),
            "high_20_prev": round(high_20_prev, 2),
            "low_4_rec": round(low_4_rec, 2),
            "reignite_vol_pct": round(vol_ratio * 100.0, 1),
        },
    }
