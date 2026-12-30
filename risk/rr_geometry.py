from __future__ import annotations

from typing import Any

import pandas as pd

from config.settings import settings
from risk.krx_tick import round_to_tick


def _max_risk_limit_for_track(track: str) -> float:
    t = str(track or "").upper()
    if "TRACK_A" in t:
        return settings.track_a_max_risk_pct
    if "TRACK_B" in t:
        return settings.track_b_max_risk_pct
    if "TRACK_C" in t:
        return settings.track_c_max_risk_pct
    if "TRACK_E" in t:
        return settings.track_b_max_risk_pct
    if "TRACK_D" in t:
        return settings.track_a_max_risk_pct
    return settings.track_c_max_risk_pct


def compute_structural_tp_levels(
    df: pd.DataFrame,
    entry_tick: int,
    inval_tick: int,
    nearest_res: int | None,
    is_blue_sky: bool,
    market_regime: str = "NORMAL",
) -> list[dict[str, Any]]:
    """종목별 차트 구조(40일 파동폭·ATR14·1R배수·상단 매물대) 기반 동적 다단계 TP1~TP3 산출.

    약세장(WEAK)에서는 바이비트 베어-바운스 방어 원칙에 따라 목표 폭을 0.78x로 보수적 축소한다.
    """
    if entry_tick <= 0 or inval_tick <= 0 or entry_tick <= inval_tick:
        return []

    risk_krw = float(entry_tick - inval_tick)
    reg_u = str(market_regime or "NORMAL").upper()
    tp_mult = float(getattr(settings, "weak_regime_tp_mult", 0.78)) if reg_u == "WEAK" else 1.0

    atr14 = (
        float(df["atr14"].iloc[-1])
        if (df is not None and not df.empty and "atr14" in df.columns and pd.notna(df["atr14"].iloc[-1]) and float(df["atr14"].iloc[-1]) > 0)
        else (entry_tick * 0.035)
    )
    if df is not None and len(df) >= 20:
        win40 = df.iloc[:-1].tail(40)
        swing_span = max(float(win40["high"].max()) - float(win40["low"].min()), atr14 * 3.0)
    else:
        swing_span = atr14 * 4.0

    # 종목별 구조적 목표 폭(파동 확장 · ATR · R배수 결합 후 약세장 0.78x 반영)
    raw_up1 = min(max(entry_tick * 0.08, min(risk_krw * 2.5, swing_span * 0.618, atr14 * 3.0)), entry_tick * 0.14) * tp_mult
    raw_up2 = max(raw_up1 * 1.45, min(max(risk_krw * 4.0, swing_span * 1.0, atr14 * 5.0), entry_tick * 0.26) * tp_mult)
    raw_up3 = max(raw_up2 * 1.35, min(max(risk_krw * 6.0, swing_span * 1.618, atr14 * 8.0), entry_tick * 0.45) * tp_mult)

    tp1_p = round_to_tick(entry_tick + raw_up1, mode="nearest")
    tp2_p = round_to_tick(entry_tick + raw_up2, mode="nearest")
    tp3_p = round_to_tick(entry_tick + raw_up3, mode="nearest")

    # 상단 매물대 저항이 존재하는 경우 TP 상한을 저항 구조에 정렬
    if (not is_blue_sky) and nearest_res is not None and int(nearest_res) > entry_tick:
        res_p = int(nearest_res)
        if tp1_p >= res_p:
            tp1_p = res_p
            tp2_p = round_to_tick(res_p + max(risk_krw * 1.5, atr14 * 2.0) * tp_mult, mode="nearest")
            tp3_p = round_to_tick(tp2_p + max(risk_krw * 2.0, atr14 * 2.5) * tp_mult, mode="nearest")
        elif tp2_p >= res_p:
            tp2_p = res_p
            tp3_p = round_to_tick(res_p + max(risk_krw * 2.0, atr14 * 2.5) * tp_mult, mode="nearest")
        elif tp3_p > res_p * 1.25:
            tp3_p = round_to_tick(res_p * 1.20, mode="down")

    # 단조 증가(TP1 < TP2 < TP3) 보장
    if tp2_p <= tp1_p:
        tp2_p = round_to_tick(tp1_p * 1.06, mode="up")
    if tp3_p <= tp2_p:
        tp3_p = round_to_tick(tp2_p * 1.08, mode="up")

    levels: list[dict[str, Any]] = []
    for idx, (label, px) in enumerate((("TP1", tp1_p), ("TP2", tp2_p), ("TP3", tp3_p)), start=1):
        pct = round(((px - entry_tick) / entry_tick) * 100.0, 1)
        r_mult = round((px - entry_tick) / max(risk_krw, 1e-8), 2)
        levels.append({"level": idx, "label": label, "price": int(px), "pct": pct, "r_mult": r_mult})
    return levels


def evaluate_rr_geometry(
    df: pd.DataFrame,
    entry_price: float,
    invalidation_raw: float,
    track: str,
    impulse_start_idx: int | None = None,
    min_rr_override: float | None = None,
    risk_mult: float = 1.0,
    market_regime: str = "NORMAL",
) -> dict[str, Any]:
    """1:3 손익비 성립 여부를 기하학(구조적 리스크 + 상단 매물대 공백)으로 사전 검증한다."""
    max_risk_pct = round(_max_risk_limit_for_track(track) * float(risk_mult), 2)
    eff_min_rr = float(min_rr_override) if min_rr_override is not None else settings.min_projected_rr
    entry_tick = round_to_tick(entry_price, mode="nearest")
    inval_tick = round_to_tick(invalidation_raw, mode="down")

    base_resp: dict[str, Any] = {
        "passed": False,
        "reject_reason": "",
        "failed_reasons": [],
        "entry_price": entry_tick,
        "max_entry_price": entry_tick,
        "invalidation_ref_price": inval_tick,
        "risk_pct": 0.0,
        "max_risk_pct": max_risk_pct,
        "nearest_resistance_price": None,
        "clear_upside_pct": 0.0,
        "projected_rr": 0.0,
        "is_blue_sky": False,
    }

    if df is None or len(df) < 20 or entry_tick <= 0:
        base_resp["reject_reason"] = "기초 일봉 데이터 부족"
        base_resp["failed_reasons"] = ["기초 일봉 데이터 부족"]
        return base_resp

    if inval_tick <= 0 or inval_tick >= entry_tick:
        msg = f"무효화 기준선 오류 ({inval_tick:,}원 >= 진입가 {entry_tick:,}원)"
        base_resp["reject_reason"] = msg
        base_resp["failed_reasons"] = [msg]
        return base_resp

    risk_pct = round(((entry_tick - inval_tick) / entry_tick) * 100.0, 2)
    base_resp["risk_pct"] = risk_pct

    if risk_pct < 1.2:
        msg = f"무효화 폭 극소 ({risk_pct:.2f}% < 1.20% 노이즈 구간)"
        base_resp["reject_reason"] = msg
        base_resp["failed_reasons"] = [msg]
        return base_resp

    # 최근 120거래일(당일 제외) 중 거래량이 직전 20일 평균의 2배 이상 터진 매물대 저항 탐색
    # 단, Track B(기준봉 눌림목)는 기준봉 자체 고점을 과거 매물대로 오인하지 않도록 기준봉 이전 구간에서 탐색
    if impulse_start_idx is not None and 20 <= impulse_start_idx < len(df):
        hist = df.iloc[:impulse_start_idx].tail(settings.resistance_lookback_days).copy()
    elif "TRACK_B" in str(track).upper() and len(df) > (settings.track_b_lookback_max_days + 25):
        hist = df.iloc[: -(settings.track_b_lookback_max_days + 1)].tail(settings.resistance_lookback_days).copy()
    else:
        hist = df.iloc[:-1].tail(settings.resistance_lookback_days).copy()
    if "vol_ma20_prev" in hist.columns:
        vol_base = hist["vol_ma20_prev"].fillna(hist.get("vol_ma20", 0.0))
    elif "vol_ma20" in hist.columns:
        vol_base = hist["vol_ma20"]
    else:
        vol_base = hist["volume"].rolling(20, min_periods=5).mean().shift(1)

    vol_ratio_ok = (vol_base > 0) & (hist["volume"] >= settings.heavy_vol_resistance_mult * vol_base)
    above_entry = hist["high"] > (entry_tick * 1.005)
    heavy_candidates = hist[vol_ratio_ok & above_entry]

    prior_120_high = float(hist["high"].max()) if not hist.empty else 0.0
    is_near_or_new_120h = prior_120_high <= 0 or entry_tick >= (prior_120_high * 0.99)

    nearest_res: int | None = None
    is_blue_sky = False
    if not heavy_candidates.empty:
        raw_nearest = float(heavy_candidates["high"].min())
        nearest_res = round_to_tick(raw_nearest, mode="down")
        clear_upside_pct = round(((nearest_res - entry_tick) / entry_tick) * 100.0, 2)
    elif is_near_or_new_120h:
        is_blue_sky = True
        clear_upside_pct = float(settings.blue_sky_upside_pct)
    else:
        # 120일 신고가 돌파가 아닌데 2배 거래량 매물대만 없는 경우 보수적으로 120일 전고점까지를 공간으로 측정
        nearest_res = round_to_tick(prior_120_high, mode="down")
        clear_upside_pct = round(((nearest_res - entry_tick) / entry_tick) * 100.0, 2)

    # KRX 왕복 마찰비용(세금·수수료·스프레드 약 0.35%) 반영 및 비현실적 R:R 폭주 상한(10.0)
    net_upside_pct = max(0.0, clear_upside_pct - 0.35)
    projected_rr = min(10.0, round(net_upside_pct / risk_pct, 2)) if risk_pct > 0 else 0.0

    # 정규장 기준 1:3 R:R 및 최대 허용 리스크가 유지되는 추격 허용 상한가 계산
    target_ceiling = (
        float(nearest_res)
        if nearest_res is not None
        else float(entry_tick) * (1.0 + clear_upside_pct / 100.0)
    )
    max_by_risk = float(inval_tick) / max(0.01, 1.0 - (max_risk_pct / 100.0))
    max_by_rr = (target_ceiling + (eff_min_rr * float(inval_tick))) / (1.0 + eff_min_rr)
    max_by_upside = target_ceiling / (1.0 + settings.min_clear_upside_pct / 100.0)
    max_by_chase = float(entry_tick) * 1.03
    max_entry_price = max(
        entry_tick,
        round_to_tick(min(max_by_risk, max_by_rr, max_by_upside, max_by_chase), mode="down"),
    )

    failed: list[str] = []
    if risk_pct > max_risk_pct:
        failed.append(f"진입 지연(손익비 불량: 리스크 {risk_pct:.2f}% > 상한 {max_risk_pct:.1f}%)")
    if clear_upside_pct < settings.min_clear_upside_pct:
        failed.append(
            f"상단 매물대 공백 부족 ({clear_upside_pct:.2f}% < {settings.min_clear_upside_pct:.1f}%)"
        )
    if projected_rr < eff_min_rr:
        failed.append(f"예상 손익비 미달 (1:{projected_rr:.2f} < 1:{eff_min_rr:.1f})")

    # 조합 A 손절선 1R 고정 상한 캡(-5.0%): 진입 기하학 검증 통과 시 실전 손절선을 최대 -5%로 고정 캡
    sl_cap_pct = float(getattr(settings, "max_sl_cap_pct", 0.0) or 0.0)
    if not failed and sl_cap_pct > 0.0 and risk_pct > sl_cap_pct:
        cap_inval = round_to_tick(entry_tick * (1.0 - sl_cap_pct / 100.0), mode="up")
        if cap_inval > inval_tick and cap_inval < entry_tick:
            inval_tick = cap_inval
            risk_pct = round(((entry_tick - inval_tick) / entry_tick) * 100.0, 2)
            projected_rr = min(10.0, round(net_upside_pct / risk_pct, 2)) if risk_pct > 0 else projected_rr

    structural_tp_levels = compute_structural_tp_levels(
        df=df,
        entry_tick=entry_tick,
        inval_tick=inval_tick,
        nearest_res=nearest_res,
        is_blue_sky=is_blue_sky,
        market_regime=market_regime,
    )
    tp_regime_mult = (
        float(getattr(settings, "weak_regime_tp_mult", 0.78))
        if str(market_regime or "NORMAL").upper() == "WEAK"
        else 1.0
    )

    base_resp.update(
        {
            "passed": len(failed) == 0,
            "reject_reason": failed[0] if failed else "",
            "failed_reasons": failed,
            "invalidation_ref_price": inval_tick,
            "risk_pct": risk_pct,
            "max_entry_price": max_entry_price,
            "nearest_resistance_price": nearest_res,
            "clear_upside_pct": clear_upside_pct,
            "projected_rr": projected_rr,
            "is_blue_sky": is_blue_sky,
            "structural_tp_levels": structural_tp_levels,
            "tp_regime_mult": tp_regime_mult,
        }
    )
    return base_resp
