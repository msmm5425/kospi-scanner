from __future__ import annotations

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """일봉 OHLCV에 MA, ATR(14), OBV, 볼린저밴드, 변동폭, 이격도 지표를 미래 참조 없이 계산한다."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy().sort_values("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume", "amount"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)

    prev_close = out["close"].shift(1)
    out["chg_pct"] = ((out["close"] - prev_close) / prev_close.replace(0.0, np.nan)) * 100.0
    out["chg_pct"] = out["chg_pct"].fillna(0.0)

    for w in (5, 10, 20, 60, 120):
        out[f"ma{w}"] = out["close"].rolling(window=w, min_periods=w).mean()

    out["vol_ma5"] = out["volume"].rolling(window=5, min_periods=5).mean()
    out["vol_ma20"] = out["volume"].rolling(window=20, min_periods=20).mean()
    # 당일 거래량 급증이 평균을 왜곡하지 않도록 직전 20일 거래량 평균 별도 산출
    out["vol_ma20_prev"] = out["vol_ma20"].shift(1)

    tr1 = out["high"] - out["low"]
    tr2 = (out["high"] - prev_close).abs()
    tr3 = (out["low"] - prev_close).abs()
    out["tr"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    out["atr14"] = out["tr"].rolling(window=14, min_periods=5).mean()
    out["atr14_pct"] = (out["atr14"] / out["close"].replace(0.0, np.nan)) * 100.0

    # OBV
    diff = out["close"].diff().fillna(0.0)
    direction = np.where(diff > 0, 1.0, np.where(diff < 0, -1.0, 0.0))
    out["obv"] = (out["volume"] * direction).cumsum()
    out["obv_ma5"] = out["obv"].rolling(window=5, min_periods=1).mean()

    # Bollinger Bands (20, 2)
    bb_mid = out["ma20"]
    bb_std = out["close"].rolling(window=20, min_periods=20).std(ddof=0)
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + (2.0 * bb_std)
    out["bb_lower"] = bb_mid - (2.0 * bb_std)
    out["bb_width"] = ((out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0.0, np.nan)) * 100.0

    # 일중 변동폭(%), 윗꼬리 비율, 20일선 이격도(%)
    denom_p = prev_close.where(prev_close > 0, out["open"]).replace(0.0, np.nan)
    out["range_pct"] = ((out["high"] - out["low"]).clip(lower=0.0) / denom_p) * 100.0

    hl_span = (out["high"] - out["low"]).replace(0.0, np.nan)
    out["upper_wick_ratio"] = ((out["high"] - np.maximum(out["open"], out["close"])) / hl_span).clip(lower=0.0, upper=1.0).fillna(0.0)
    out["lower_wick_ratio"] = ((np.minimum(out["open"], out["close"]) - out["low"]) / hl_span).clip(lower=0.0, upper=1.0).fillna(0.0)
    out["disparity_20"] = (out["close"] / out["ma20"].replace(0.0, np.nan)) * 100.0

    # 비율 모멘텀 오실레이터 PPO(12, 26, 9) — 주가 단위가 달라도 동일한 모멘텀 비교 가능
    ema12 = out["close"].ewm(span=12, adjust=False, min_periods=4).mean()
    ema26 = out["close"].ewm(span=26, adjust=False, min_periods=6).mean()
    ppo = (((ema12 - ema26) / ema26.replace(0.0, np.nan)) * 100.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ppo_sig = ppo.ewm(span=9, adjust=False, min_periods=3).mean().fillna(0.0)
    out["ppo"] = ppo
    out["ppo_signal"] = ppo_sig
    out["ppo_hist"] = (ppo - ppo_sig).fillna(0.0)

    # 단기 RSI(6) & KDJ(9) J선
    delta_c = out["close"].diff()
    gain6 = delta_c.clip(lower=0.0).ewm(alpha=1.0 / 6.0, adjust=False, min_periods=3).mean()
    loss6 = (-delta_c.clip(upper=0.0)).ewm(alpha=1.0 / 6.0, adjust=False, min_periods=3).mean()
    rs6 = gain6 / loss6.replace(0.0, np.nan)
    rsi6 = (100.0 - (100.0 / (1.0 + rs6))).fillna(50.0)
    rsi6 = np.where(loss6 <= 0.0, np.where(gain6 > 0.0, 100.0, 50.0), rsi6)
    out["rsi6"] = pd.Series(rsi6, index=out.index, dtype=float)

    low9 = out["low"].rolling(9, min_periods=3).min()
    high9 = out["high"].rolling(9, min_periods=3).max()
    rsv9 = (((out["close"] - low9) / (high9 - low9).replace(0.0, np.nan)) * 100.0).fillna(50.0)
    kdj_k = rsv9.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    kdj_d = kdj_k.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    out["kdj_j"] = (3.0 * kdj_k) - (2.0 * kdj_d)

    # TTM Squeeze (BB 20,2 < Keltner Channel 20, 1.5*ATR20) + CLV 매수 압력 누적델타(CVD)
    atr20 = out["tr"].rolling(window=20, min_periods=5).mean().fillna(0.0)
    kc_upper = out["ma20"] + (1.5 * atr20)
    kc_lower = out["ma20"] - (1.5 * atr20)
    squeeze_on = (out["bb_upper"] < kc_upper) & (out["bb_lower"] > kc_lower)
    out["squeeze_on"] = squeeze_on.fillna(False)

    clv = (((out["close"] - out["low"]) - (out["high"] - out["close"])) / hl_span).clip(-1.0, 1.0).fillna(0.0)
    bar_delta = clv * out["volume"]
    out["bar_delta"] = bar_delta
    out["cvd"] = bar_delta.cumsum()
    out["cvd_ma10"] = out["cvd"].rolling(window=10, min_periods=3).mean()

    return out


def _period_return_pct(series: pd.Series, lookback: int) -> float:
    if series is None or len(series) < 2:
        return 0.0
    valid = series.dropna()
    if len(valid) < 2:
        return 0.0
    start_idx = max(0, len(valid) - 1 - lookback)
    base = float(valid.iloc[start_idx])
    last = float(valid.iloc[-1])
    if base <= 0:
        return 0.0
    return ((last - base) / base) * 100.0


def compute_relative_strength(
    stock_df: pd.DataFrame,
    index_df: pd.DataFrame,
) -> dict[str, Any]:
    """KOSPI/KOSDAQ 지수 대비 20일·60일 초과 수익률(RS)을 날짜 정렬 기준으로 산출."""
    result: dict[str, Any] = {
        "rs_available": False,
        "rs_20d": 0.0,
        "rs_60d": 0.0,
        "stock_ret_20d": 0.0,
        "kospi_ret_20d": 0.0,
        "stock_ret_60d": 0.0,
        "kospi_ret_60d": 0.0,
    }
    if stock_df is None or stock_df.empty or index_df is None or index_df.empty:
        return result

    stk = stock_df[["date", "close"]].copy()
    idx = index_df[["date", "close"]].copy()
    stk["date"] = stk["date"].astype(str).str.slice(0, 10)
    idx["date"] = idx["date"].astype(str).str.slice(0, 10)
    s_merged = (
        stk.merge(idx, on="date", how="inner", suffixes=("_stk", "_idx"))
        .sort_values("date")
        .reset_index(drop=True)
    )
    if len(s_merged) < 5:
        return result

    s_20 = _period_return_pct(s_merged["close_stk"], 20)
    k_20 = _period_return_pct(s_merged["close_idx"], 20)
    s_60 = _period_return_pct(s_merged["close_stk"], 60)
    k_60 = _period_return_pct(s_merged["close_idx"], 60)

    result.update(
        {
            "rs_available": True,
            "rs_20d": round(s_20 - k_20, 2),
            "rs_60d": round(s_60 - k_60, 2),
            "stock_ret_20d": round(s_20, 2),
            "kospi_ret_20d": round(k_20, 2),
            "stock_ret_60d": round(s_60, 2),
            "kospi_ret_60d": round(k_60, 2),
        }
    )
    return result


def compute_vcp_contraction_ratio(df: pd.DataFrame) -> tuple[float, float, float]:
    """돌파 당일을 제외한 직전 5일 평균 일중 변동폭 vs 직전 20일 평균 일중 변동폭 비율 계산.

    Returns:
        (recent_5d_avg_pct, prior_20d_avg_pct, ratio)
    """
    if df is None or len(df) < 22 or "range_pct" not in df.columns:
        return (0.0, 0.0, 99.0)

    pre_5 = df["range_pct"].iloc[-6:-1].dropna()
    if len(df) >= 27:
        prior_20 = df["range_pct"].iloc[-26:-6].dropna()
    else:
        prior_20 = df["range_pct"].iloc[:-1].tail(20).dropna()

    if len(pre_5) < 5 or len(prior_20) < 10:
        return (0.0, 0.0, 99.0)

    avg_5 = float(pre_5.mean())
    avg_20 = float(prior_20.mean())
    if avg_20 <= 1e-6:
        return (round(avg_5, 3), 0.0, 99.0)
    return (round(avg_5, 3), round(avg_20, 3), round(avg_5 / avg_20, 3))


def compute_bb_squeeze_percentile(df: pd.DataFrame, window: int = 60) -> float | None:
    """직전(당일 제외) 또는 현재 볼린저밴드 폭의 최근 window일 내 백분위(0~100) 반환."""
    if df is None or "bb_width" not in df.columns:
        return None
    sub = df["bb_width"].dropna().tail(window)
    if len(sub) < 20:
        return None
    curr = float(sub.iloc[-1])
    pct_rank = float((sub <= curr).sum()) / float(len(sub)) * 100.0
    return round(pct_rank, 1)


def evaluate_squeeze_and_cvd(df: pd.DataFrame) -> dict[str, Any]:
    """일봉 TTM Squeeze(BB<KC 응축 후 발사) 및 CLV 매수 압력 누적델타(CVD) 흡수 여부 평가."""
    out = {
        "was_squeezed": False,
        "curr_squeezed": False,
        "ttm_fired": False,
        "cvd_absorption": False,
        "recent_delta_sum": 0.0,
    }
    if df is None or len(df) < 15:
        return out
    work = df if "squeeze_on" in df.columns and "cvd" in df.columns else compute_indicators(df)
    sq = work["squeeze_on"].astype(bool)
    was_sq = bool(sq.iloc[-9:-1].any()) if len(sq) >= 10 else bool(sq.iloc[:-1].any())
    curr_sq = bool(sq.iloc[-1])
    c_now = float(work["close"].iloc[-1])
    ma20 = float(work["ma20"].iloc[-1]) if pd.notna(work["ma20"].iloc[-1]) else 0.0
    c_prev2 = float(work["close"].iloc[-3])
    mom_up = (ma20 > 0 and c_now > ma20) and (c_now > c_prev2)
    ttm_fired = bool(was_sq and (not curr_sq) and mom_up)

    cvd_s = work["cvd"].astype(float)
    cvd_ma10_s = work["cvd_ma10"].astype(float)
    cvd_now = float(cvd_s.iloc[-1])
    cvd_ma10 = float(cvd_ma10_s.iloc[-1]) if pd.notna(cvd_ma10_s.iloc[-1]) else cvd_now
    recent_delta = float(work["bar_delta"].iloc[-3:].sum()) if "bar_delta" in work.columns else 0.0
    prior_cvd_max = float(cvd_s.iloc[-12:-1].max()) if len(cvd_s) >= 12 else float(cvd_s.iloc[:-1].max())
    vol_ref = (
        float(work["vol_ma20"].iloc[-1])
        if "vol_ma20" in work.columns and pd.notna(work["vol_ma20"].iloc[-1])
        else 0.0
    )
    cvd_abs = bool(
        (cvd_now > cvd_ma10)
        and (recent_delta > 0.0)
        and (cvd_now >= prior_cvd_max - (0.05 * vol_ref))
    )

    out.update(
        {
            "was_squeezed": was_sq,
            "curr_squeezed": curr_sq,
            "ttm_fired": ttm_fired,
            "cvd_absorption": cvd_abs,
            "recent_delta_sum": round(recent_delta, 1),
        }
    )
    return out


def compute_flat_bar_pct(df: pd.DataFrame, window: int = 40) -> float:
    """최근 window봉 중 평탄봉(high == low, 일중 변동 < 1e-6, 또는 거래량 0)의 비율(%) 반환."""
    if df is None or df.empty:
        return 0.0
    sub = df.tail(max(1, int(window)))
    h = pd.to_numeric(sub["high"], errors="coerce").fillna(0.0).astype(float)
    l = pd.to_numeric(sub["low"], errors="coerce").fillna(0.0).astype(float)
    c = pd.to_numeric(sub["close"], errors="coerce").replace(0.0, np.nan).astype(float)
    v = pd.to_numeric(sub["volume"], errors="coerce").fillna(0.0).astype(float) if "volume" in sub.columns else pd.Series([1.0] * len(sub), index=sub.index)
    flat_mask = (h <= l) | (((h - l) / c).fillna(0.0) < 1e-6) | (v <= 0.0)
    return round(float(flat_mask.sum()) / float(len(sub)) * 100.0, 2)


def evaluate_true_box_breakout(df: pd.DataFrame) -> dict[str, Any]:
    """[Tier 2-3] 최장 진성 박스 다중 검증 (60/48/36/24일 최장 유효 박스 탐색):

    - 박스 높이 <= 6.0 * ATR(14)
    - 고가가 박스 상단(box_hi - 0.3 * ATR) 터치 >= 3회 (연속봉 1회 병합)
    - 종가가 상단 1/3 <-> 하단 1/3 사이를 >= 3회 왕복(swings >= 3)
    - 최근 BB(20) 폭 하위 15% 이내 OR 돌파봉 거래량 >= 박스 평균 1.5배
    - 당일 종가가 박스 상단 근접/돌파(>= box_hi * 0.985)
    """
    out: dict[str, Any] = {"passed": False, "window": 0, "top_touches": 0, "swings": 0, "note": ""}
    if df is None or len(df) < 26:
        return out
    work = df if ("atr14" in df.columns and "bb_width" in df.columns) else compute_indicators(df)
    row = work.iloc[-1]
    close_today = float(row["close"])
    curr_vol = float(row["volume"])
    atr14 = float(row["atr14"]) if pd.notna(row.get("atr14")) else (close_today * 0.03)
    if close_today <= 0.0 or atr14 <= 0.0:
        return out

    bbw = work["bb_width"].dropna() if "bb_width" in work.columns else pd.Series(dtype=float)
    bbw_squeeze_ok = False
    if len(bbw) >= 15:
        bbw_ref = bbw.tail(min(len(bbw), 120)).astype(float)
        bbw_p15 = float(np.percentile(bbw_ref.values, 15))
        bbw_rec_min = float(bbw.iloc[-5:-1].min()) if len(bbw) >= 6 else float(bbw.iloc[-1])
        bbw_squeeze_ok = bool(bbw_rec_min <= bbw_p15)

    for win in (60, 48, 36, 24):
        if len(work) < win + 1:
            continue
        box_df = work.iloc[-win - 1 : -1]
        b_h = box_df["high"].astype(float).values
        b_l = box_df["low"].astype(float).values
        b_c = box_df["close"].astype(float).values
        b_v = box_df["volume"].astype(float).fillna(0.0).values
        box_hi = float(np.max(b_h))
        box_lo = float(np.min(b_l))
        span = box_hi - box_lo
        if span <= 0.0 or span > 6.0 * atr14 or close_today < box_hi * 0.985:
            continue

        top_thresh = box_hi - 0.3 * atr14
        top_touches = 0
        in_touch = False
        for hv in b_h:
            if hv >= top_thresh:
                if not in_touch:
                    top_touches += 1
                    in_touch = True
            else:
                in_touch = False
        if top_touches < 3:
            continue

        up_third = box_lo + span * (2.0 / 3.0)
        lo_third = box_lo + span * (1.0 / 3.0)
        last_zone = 0
        swings = 0
        for cv in b_c:
            if cv >= up_third:
                if last_zone == -1:
                    swings += 1
                last_zone = 1
            elif cv <= lo_third:
                if last_zone == 1:
                    swings += 1
                last_zone = -1
        if swings < 3:
            continue

        box_avg_vol = float(np.mean(b_v)) if len(b_v) > 0 else 0.0
        vol_break_ok = bool(box_avg_vol > 0.0 and curr_vol >= box_avg_vol * 1.5)
        if bbw_squeeze_ok or vol_break_ok:
            return {
                "passed": True,
                "window": win,
                "top_touches": top_touches,
                "swings": swings,
                "box_hi": round(box_hi, 2),
                "box_lo": round(box_lo, 2),
                "note": f"진성 박스({win}일·{top_touches}터치·{swings}왕복)",
            }
    return out


def evaluate_stealth_accumulation(df: pd.DataFrame, supply: dict[str, Any] | None = None) -> dict[str, Any]:
    """[Tier 2-4] 0-API 사전 초타이트 횡보 스텔스 매집 검증:

    - 돌파 당일 제외 직전 7거래일(iloc[-8:-1]) 초타이트 횡보(순변동 <= 3.0%, 폭 <= 2.4 * ATR14)
    - AND (횡보 구간 내 거래량 2.0배+ 매집봉 OR 5일 중 외인·기관 순매수 3일+ OR CVD 우상향 + 3일 수급 양수)
    """
    out: dict[str, Any] = {"passed": False, "note": ""}
    if df is None or len(df) < 12:
        return out
    work = df if "atr14" in df.columns else compute_indicators(df)
    row = work.iloc[-1]
    atr14 = float(row["atr14"]) if pd.notna(row.get("atr14")) else (float(row["close"]) * 0.03)
    if atr14 <= 0.0:
        return out

    pre_win = work.iloc[-8:-1]
    if len(pre_win) < 5:
        return out
    pre_open0 = float(pre_win["open"].iloc[0])
    pre_close_last = float(pre_win["close"].iloc[-1])
    if pre_open0 <= 0.0:
        return out
    net_chg_pct = abs(pre_close_last - pre_open0) / max(pre_open0, 1e-8) * 100.0
    span_atr = (float(pre_win["high"].max()) - float(pre_win["low"].min())) / max(atr14, 1e-12)
    if net_chg_pct > 3.0 or span_atr > 2.4:
        return out

    vma_col = "vol_ma20_prev" if "vol_ma20_prev" in pre_win.columns else ("vol_ma20" if "vol_ma20" in pre_win.columns else None)
    vol_stealth = False
    if vma_col is not None:
        vma_s = pd.to_numeric(pre_win[vma_col], errors="coerce").replace(0.0, np.nan)
        vr_max = float((pre_win["volume"].astype(float) / vma_s).replace([np.inf, -np.inf], np.nan).fillna(0.0).max())
        vol_stealth = vr_max >= 2.0

    sup = supply if isinstance(supply, dict) else {}
    pos_days = int(sup.get("pos_days_5d", 0))
    net_3d = int(sup.get("frgn_3d", 0)) + int(sup.get("orgn_3d", 0))
    total_5d = int(sup.get("total_5d", 0))
    cvd_rising = bool(
        "cvd" in pre_win.columns
        and float(pre_win["cvd"].iloc[-1]) > float(pre_win["cvd"].iloc[0])
    )
    sup_stealth = (pos_days >= 3 and total_5d > 0) or (net_3d > 0 and cvd_rising)

    if vol_stealth or sup_stealth:
        out = {"passed": True, "note": "횡보 속 스텔스 매집"}
    return out


def resample_daily_to_weekly(df_daily: pd.DataFrame) -> pd.DataFrame:
    """일봉 OHLCV를 미래 참조 없이 주봉(W-FRI)으로 리샘플링한다 (주차별 거래일 수 days 포함)."""
    cols = ["date", "open", "high", "low", "close", "volume", "days"]
    if df_daily is None or df_daily.empty or "date" not in df_daily.columns:
        return pd.DataFrame(columns=cols)
    work = df_daily.copy()
    work["_dt"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["_dt"]).sort_values("_dt")
    if work.empty:
        return pd.DataFrame(columns=cols)
    work = work.set_index("_dt")
    wk = (
        work.resample("W-FRI")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            days=("close", "count"),
        )
        .dropna(subset=["open", "close"])
    )
    if wk.empty:
        return pd.DataFrame(columns=cols)
    wk = wk.reset_index()
    wk["date"] = wk["_dt"].dt.strftime("%Y-%m-%d")
    return wk[cols].reset_index(drop=True)


def evaluate_weekly_mtf(df_daily: pd.DataFrame, track: str = "TRACK_A_VCP") -> dict[str, Any]:
    """주봉(1W) 기반 피뢰침 설거지·수직 폭락 차단 및 PPO·10주선 추세 태그 산출 (추가 API 호출 0회)."""
    df_w = resample_daily_to_weekly(df_daily)
    if len(df_w) < 6:
        return {
            "allow": True,
            "block_reason": "",
            "weekly_tag": "1W데이터축적중",
            "weekly_bull": False,
            "weekly_spring": False,
            "ppo_1w": 0.0,
        }

    o = df_w["open"].astype(float)
    h = df_w["high"].astype(float)
    l = df_w["low"].astype(float)
    c = df_w["close"].astype(float)
    v = df_w["volume"].astype(float).fillna(0.0)
    days_s = df_w["days"].astype(float).clip(lower=1.0) if "days" in df_w.columns else pd.Series([5.0] * len(df_w), index=df_w.index)
    v_daily_rate = v / days_s
    price = float(c.iloc[-1])

    ma10_series = c.rolling(10, min_periods=4).mean()
    ma10_w = float(ma10_series.iloc[-1])

    # 주봉 피뢰침 설거지 감지 (거래일 수 정규화 일평균 거래량 + 직전 구간 전용 기준선 비교)
    weekly_blowoff = False
    n_w = len(df_w)
    for idx in (-1, -2):
        abs_i = n_w + idx
        if abs_i >= 3:
            prior_v = v_daily_rate.iloc[max(0, abs_i - 11) : abs_i]
            v_base = float(prior_v.mean()) if not prior_v.empty else 0.0
            ma10_ref = float(ma10_series.iloc[abs_i]) if pd.notna(ma10_series.iloc[abs_i]) else ma10_w
            if v_base > 0 and ma10_ref > 0:
                bo_o, bo_h, bo_l, bo_c, bo_vd = (
                    float(o.iloc[abs_i]),
                    float(h.iloc[abs_i]),
                    float(l.iloc[abs_i]),
                    float(c.iloc[abs_i]),
                    float(v_daily_rate.iloc[abs_i]),
                )
                uwick = (bo_h - max(bo_o, bo_c)) / max(bo_h - bo_l, 1e-10)
                if uwick >= 0.62 and bo_c < bo_o and bo_vd >= v_base * 2.2 and bo_h >= ma10_ref * 1.15:
                    weekly_blowoff = True
                    break

    if weekly_blowoff:
        return {
            "allow": False,
            "block_reason": "1W 주봉 고점 피뢰침 설거지 차단",
            "weekly_tag": "1W피뢰침경계",
            "weekly_bull": False,
            "weekly_spring": False,
            "ppo_1w": 0.0,
        }

    hi_3w = float(h.iloc[-min(len(h), 3) :].max())
    dd_3w_pct = ((hi_3w - price) / max(hi_3w, 1e-8)) * 100.0
    w_o, w_h, w_l, w_c = float(o.iloc[-1]), float(h.iloc[-1]), float(l.iloc[-1]), float(c.iloc[-1])
    w_days = int(days_s.iloc[-1])
    w_lwick = (min(w_o, w_c) - w_l) / max(w_h - w_l, 1e-10)
    prev_w_low = float(l.iloc[-2])
    making_ll = w_l < prev_w_low * 0.995
    prev_w_red = float(c.iloc[-2]) < float(o.iloc[-2])
    # 월요일 1일 양봉만으로 주봉 하락 붕괴 차단이 우회되지 않도록 완성 주봉(-2,-3,-4) 연쇄 음봉도 함께 검사
    red_body = ((w_c < w_o) and (w_lwick < 0.35)) or (w_days <= 2 and prev_w_red and w_c < float(h.iloc[-2]) * 0.92)
    consec_red_curr = len(df_w) >= 4 and all(float(c.iloc[-i]) < float(o.iloc[-i]) for i in (1, 2, 3))
    consec_red_prev = len(df_w) >= 5 and w_days <= 2 and all(float(c.iloc[-i]) < float(o.iloc[-i]) for i in (2, 3, 4))
    consec_red_3w = consec_red_curr or consec_red_prev

    tk = str(track or "").upper()
    crash_cut = 55.0 if "TRACK_E" in tk else 45.0
    if (dd_3w_pct >= crash_cut and (making_ll or consec_red_prev) and red_body) or (consec_red_3w and dd_3w_pct >= 25.0 and "TRACK_E" not in tk):
        return {
            "allow": False,
            "block_reason": f"1W 주봉 수직 하락 붕괴 차단(-{dd_3w_pct:.0f}%)",
            "weekly_tag": "1W하락붕괴",
            "weekly_bull": False,
            "weekly_spring": False,
            "ppo_1w": 0.0,
        }

    weekly_spring = bool(making_ll and w_lwick >= 0.40 and w_c >= prev_w_low * 1.001 and w_c >= w_o * 0.995)
    weekly_bull = bool(ma10_w > 0 and price >= ma10_w * 0.99 and (w_c >= w_o or w_lwick >= 0.40))

    ppo_1w = 0.0
    ppo_w_bull = False
    if len(df_w) >= 8:
        ema12_w = c.ewm(span=12, adjust=False, min_periods=4).mean()
        ema26_w = c.ewm(span=26, adjust=False, min_periods=6).mean()
        pw = (((ema12_w - ema26_w) / ema26_w.replace(0.0, np.nan)) * 100.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        sw = pw.ewm(span=9, adjust=False, min_periods=3).mean().fillna(0.0)
        ppo_1w = round(float(pw.iloc[-1]), 2)
        ppo_w_bull = ppo_1w > 0.0 and float(pw.iloc[-1]) >= float(sw.iloc[-1])

    if weekly_spring:
        tag = "1W스프링반전"
    elif ppo_w_bull and weekly_bull:
        tag = "1W PPO·10MA강세"
    elif weekly_bull:
        tag = "1W 10MA지지"
    else:
        tag = "1W횡보"

    return {
        "allow": True,
        "block_reason": "",
        "weekly_tag": tag,
        "weekly_bull": weekly_bull,
        "weekly_spring": weekly_spring,
        "ppo_1w": ppo_1w,
    }


def evaluate_intraday_confirmation(
    df_1m: pd.DataFrame,
    full_day_vwap: float | None = None,
    full_day_high: float | None = None,
) -> dict[str, Any]:
    """당일 1분봉을 5분/15분봉으로 집계해 장중 VWAP 지지 및 5m 시장구조(MSS) 붕괴 여부를 검증한다."""
    if df_1m is None or df_1m.empty or len(df_1m) < 15:
        return {
            "available": False,
            "passed": True,
            "vwap_ok": None,
            "mss_5m_ok": None,
            "vwap_price": None,
            "reason": "",
            "status_tag": "1W·1D검증(분봉미해당)",
        }

    work = df_1m.copy().sort_values("time").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0).astype(float)
    work = work[work["close"] > 0]
    if len(work) < 15:
        return {
            "available": False,
            "passed": True,
            "vwap_ok": None,
            "mss_5m_ok": None,
            "vwap_price": None,
            "reason": "",
            "status_tag": "1W·1D검증(분봉부족)",
        }

    # 당일 체결 VWAP 산출 (전일 누적 대금/거래량 VWAP이 제공되면 90분 슬라이스 대신 전일 실제 VWAP 우선 사용)
    typical = (work["high"] + work["low"] + work["close"]) / 3.0
    vol_sum = float(work["volume"].sum())
    local_vwap = float((typical * work["volume"]).sum() / vol_sum) if vol_sum > 0 else float(work["close"].mean())
    vwap = float(full_day_vwap) if (full_day_vwap is not None and float(full_day_vwap) > 0) else local_vwap
    last_close = float(work["close"].iloc[-1])

    # 1분봉 -> 5분봉·15분봉 리샘플링 (KRX 15:30:00 동시호가 단일가 봉이 단독 스텁 버킷이 되지 않도록 15:29:59로 병합)
    t_str = work["time"].astype(str).str.zfill(6).replace({"153000": "152959"})
    work["_ts"] = pd.to_datetime("20260101" + t_str, format="%Y%m%d%H%M%S", errors="coerce")
    work = work.dropna(subset=["_ts"]).set_index("_ts")
    if len(work) < 15:
        return {
            "available": False,
            "passed": True,
            "vwap_ok": None,
            "mss_5m_ok": None,
            "vwap_price": round(vwap, 2),
            "reason": "",
            "status_tag": "1W·1D검증",
        }

    df_5m = work.resample("5min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    df_15m = work.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()

    mss_ok = False
    if len(df_5m) >= 6:
        l5 = df_5m["low"].astype(float)
        h5 = df_5m["high"].astype(float)
        o5 = df_5m["open"].astype(float)
        c5 = df_5m["close"].astype(float)
        recent_low = float(l5.iloc[-min(len(l5), 4) :].min())
        prior_low = float(l5.iloc[-min(len(l5), 12) : -min(len(l5), 4)].min()) if len(l5) >= 8 else recent_low
        higher_low = recent_low >= prior_low * 0.995
        c_last, o_last, h_last, l_last = float(c5.iloc[-1]), float(o5.iloc[-1]), float(h5.iloc[-1]), float(l5.iloc[-1])
        uwick_5m = (h_last - max(o_last, c_last)) / max(h_last - l_last, 1e-12)
        prev_swing_h = float(h5.iloc[-min(len(h5), 7) : -1].max()) if len(h5) >= 4 else h_last
        mss_break = (c_last >= prev_swing_h * 0.997) and (uwick_5m <= 0.55)
        bull_engulf = (c_last >= o_last) and len(c5) >= 2 and (float(c5.iloc[-2]) < float(o5.iloc[-2])) and (c_last >= float(o5.iloc[-2]))
        mss_ok = bool((higher_low and (mss_break or c_last >= o_last * 0.998)) or bull_engulf)

    vwap_ok = last_close >= (vwap * 0.995)

    # 최근 15분봉 3분 미만 진행봉 가드 (15m 버킷 시작 직후 1~2분 미완성 봉의 허위 음봉/고점하락 차단)
    df_15m_cnt = work["close"].resample("15min").count()
    df_15m_cnt = df_15m_cnt[df_15m_cnt > 0]
    live_15m_guard = bool(len(df_15m) >= 2 and not df_15m_cnt.empty and int(df_15m_cnt.iloc[-1]) < 3)

    # 15m 매수체결 비중(CLV 가중) & 단기 가격구조(chg_15m_pct, is_15m_lower_high) 산출
    chg_15m_pct = 0.0
    is_15m_lh = False
    intraday_buy_vol_pct: float | None = None
    if not df_15m.empty:
        if live_15m_guard and len(df_15m) >= 2:
            o_ref = float(df_15m.iloc[-2]["open"])
            c_ref = float(df_15m.iloc[-1]["close"])
            chg_15m_pct = round(((c_ref - o_ref) / o_ref) * 100.0, 2) if o_ref > 0 else 0.0
            if len(df_15m) >= 3:
                h_p, c_p = float(df_15m.iloc[-2]["high"]), float(df_15m.iloc[-2]["close"])
                h_p2, c_p2 = float(df_15m.iloc[-3]["high"]), float(df_15m.iloc[-3]["close"])
                is_15m_lh = bool((h_p < h_p2) and (c_p < c_p2) and (c_ref <= c_p * 1.001))
            buy_win = work.loc[df_15m.index[-2]:]
        else:
            r15_last = df_15m.iloc[-1]
            o_ref = float(r15_last["open"])
            c_ref = float(r15_last["close"])
            chg_15m_pct = round(((c_ref - o_ref) / o_ref) * 100.0, 2) if o_ref > 0 else 0.0
            if len(df_15m) >= 2:
                r15_prev = df_15m.iloc[-2]
                is_15m_lh = bool(
                    float(r15_last["high"]) < float(r15_prev["high"])
                    and c_ref < float(r15_prev["close"])
                )
            buy_win = work.loc[df_15m.index[-1]:]
        bw_vol = float(buy_win["volume"].sum()) if not buy_win.empty else 0.0
        if bw_vol > 0.0:
            bw_h = buy_win["high"].astype(float)
            bw_l = buy_win["low"].astype(float)
            bw_c = buy_win["close"].astype(float)
            bw_o = buy_win["open"].astype(float)
            bw_span = (bw_h - bw_l).replace(0.0, np.nan)
            # CLV [0..1] 기반 매수 압력 비중 (flat봉은 양봉/음봉 방향 보정)
            bw_buy_frac = ((bw_c - bw_l) / bw_span).clip(0.0, 1.0)
            flat_dir = np.where(bw_c > bw_o, 0.7, np.where(bw_c < bw_o, 0.3, 0.5))
            bw_buy_frac = bw_buy_frac.fillna(pd.Series(flat_dir, index=buy_win.index))
            intraday_buy_vol_pct = round(float((bw_buy_frac * buy_win["volume"]).sum() / bw_vol) * 100.0, 1)

    # 최근 확정 15분봉이 음봉 설거지 윗꼬리(0.58+)로 무너지면서 VWAP마저 하회했는지 체크 (3분 진행봉 가드 적용)
    fade_15m = False
    if not df_15m.empty:
        r15 = df_15m.iloc[-2] if (live_15m_guard and len(df_15m) >= 2) else df_15m.iloc[-1]
        o15, h15, l15, c15 = float(r15["open"]), float(r15["high"]), float(r15["low"]), float(r15["close"])
        u15 = (h15 - max(o15, c15)) / max(h15 - l15, 1e-12)
        if c15 < o15 and u15 > 0.58 and not vwap_ok:
            fade_15m = True

    day_high = float(work["high"].max())
    if full_day_high is not None and float(full_day_high) > day_high:
        day_high = float(full_day_high)
    collapse_from_high = day_high > 0 and ((day_high - last_close) / day_high * 100.0) >= 5.0 and not vwap_ok

    passed = True
    reason = ""
    if collapse_from_high or fade_15m or (not vwap_ok and not mss_ok):
        passed = False
        reason = (
            f"장중 분봉 약세 이탈 (현재가 {last_close:,.0f} < VWAP {vwap:,.0f}, 5m MSS 미형성)"
        )

    parts = []
    if vwap_ok:
        parts.append("VWAP지지")
    if mss_ok:
        parts.append("5m MSS")
    status_tag = f"{'·'.join(parts) if parts else '분봉주의'}"
    return {
        "available": True,
        "passed": passed,
        "vwap_ok": vwap_ok,
        "mss_5m_ok": mss_ok,
        "vwap_price": round(vwap, 2),
        "chg_15m_pct": chg_15m_pct,
        "is_15m_lower_high": is_15m_lh,
        "intraday_buy_vol_pct": intraday_buy_vol_pct,
        "live_15m_guard_applied": live_15m_guard,
        "reason": reason,
        "status_tag": status_tag,
    }
