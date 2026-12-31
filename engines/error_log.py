from __future__ import annotations

from datetime import datetime
import logging
from typing import Any

import pandas as pd

from config.settings import KST, settings
from engines.position_tracker import _calc_tp1_price, _calc_trailing_callback_pct
from indicators.technicals import compute_indicators
from providers.base import MarketDataProvider, get_market_index_ohlcv
from risk.krx_tick import round_to_tick
from storage.repo import StorageRepo, repo as default_repo

logger = logging.getLogger(__name__)

_KRX_FRICTION_PCT = 0.35


def simulate_daily_trade_outcome(
    post_df: pd.DataFrame,
    entry_p: float,
    stop_p: float,
    tp1_p: float,
    callback_pct: float,
    risk_pct: float,
    friction_pct: float = _KRX_FRICTION_PCT,
) -> dict[str, Any]:
    """일봉 기반 Zero-Lookahead 100% 전량 트레일링 + 1R 손절 실현손익 시뮬레이터."""
    if post_df is None or post_df.empty or entry_p <= 0:
        return {
            "close_type": "ACTIVE",
            "exit_price": int(round(entry_p)) if entry_p > 0 else 0,
            "exit_day": 0,
            "realized_pct": 0.0,
            "realized_r": 0.0,
            "trailing_armed": False,
        }

    eff_cb = max(4.0, min(20.0, float(callback_pct or getattr(settings, "trailing_100_callback_pct", 6.0))))
    trail_mult = 1.0 - (eff_cb / 100.0)
    armed = False
    conf_high = entry_p
    trail_stop = max(0.0, float(stop_p))
    default_tp1_mult = 1.0 + float(getattr(settings, "trailing_100_tp1_pct", 8.0)) / 100.0
    eff_tp1 = float(tp1_p) if float(tp1_p or 0.0) > entry_p else entry_p * default_tp1_mult
    use_be_floor = bool(getattr(settings, "trailing_100_breakeven_floor", False))

    base_max_days = int(getattr(settings, "error_tracking_max_days", 10))
    close_type = "TIME_EXIT_D20" if len(post_df) > base_max_days else "TIME_EXIT_D10"
    exit_price = float(post_df.iloc[-1]["close"])
    exit_day = len(post_df)

    for day_i, (_, bar) in enumerate(post_df.iterrows(), start=1):
        b_o = float(bar["open"])
        b_h = float(bar["high"])
        b_l = float(bar["low"])
        b_c = float(bar["close"])
        if not armed:
            if stop_p > 0 and (b_o <= stop_p or b_l <= stop_p):
                exit_price = round_to_tick(b_o if b_o <= stop_p else stop_p, mode="nearest")
                close_type = "STOP_LOSS"
                exit_day = day_i
                break
            if b_h > conf_high:
                conf_high = b_h
            if bool(getattr(settings, "enable_trailing_100", True)) and b_h >= eff_tp1:
                armed = True
                raw_ts = round_to_tick(conf_high * trail_mult, mode="down")
                mfe_now = ((conf_high - entry_p) / entry_p) * 100.0
                if use_be_floor and mfe_now >= (eff_cb + 1.5):
                    raw_ts = max(raw_ts, round_to_tick(entry_p * 1.005, mode="up"))
                trail_stop = max(trail_stop, stop_p, raw_ts)
        else:
            # Zero-Lookahead: 기존 방어선 이탈을 당일 고점 갱신보다 우선 판정
            if b_o <= trail_stop or b_l <= trail_stop:
                exit_price = round_to_tick(b_o if b_o <= trail_stop else trail_stop, mode="nearest")
                net_raw = ((exit_price - entry_p) / entry_p) * 100.0 - friction_pct
                close_type = "TRAILING_100_PROFIT" if net_raw > 0.0 else "TRAILING_100_BE"
                exit_day = day_i
                break
            if b_h > conf_high:
                conf_high = b_h
                raw_ts = round_to_tick(conf_high * trail_mult, mode="down")
                mfe_now = ((conf_high - entry_p) / entry_p) * 100.0
                if use_be_floor and mfe_now >= (eff_cb + 1.5):
                    raw_ts = max(raw_ts, round_to_tick(entry_p * 1.005, mode="up"))
                trail_stop = max(trail_stop, raw_ts)
    else:
        if armed:
            close_type = "TIME_EXIT_TRAILING"

    realized_pct = round(((exit_price - entry_p) / entry_p) * 100.0 - friction_pct, 2)
    realized_r = round(realized_pct / risk_pct, 2) if risk_pct > 0 else 0.0
    return {
        "close_type": close_type,
        "exit_price": int(round(exit_price)),
        "exit_day": exit_day,
        "realized_pct": realized_pct,
        "realized_r": realized_r,
        "trailing_armed": armed,
    }


def simulate_from_daily_path(
    daily_path: list[list[float]],
    risk_pct: float,
    sl_pct_override: float | None = None,
    tp1_pct: float = 8.0,
    callback_pct: float = 6.0,
    friction_pct: float = _KRX_FRICTION_PCT,
) -> dict[str, Any]:
    """저장된 상대 수익률 경로([[o%, h%, l%, c%], ...])로 SL/트레일링 콜백 기대값(R)을 무누수 재시뮬레이션한다."""
    if not daily_path or risk_pct <= 0:
        return {"realized_pct": 0.0, "realized_r": 0.0, "close_type": "EMPTY"}

    eff_sl_pct = -abs(float(risk_pct))
    sl_cap = float(getattr(settings, "max_sl_cap_pct", 0.0) or 0.0)
    if sl_cap > 0.0:
        eff_sl_pct = max(eff_sl_pct, -abs(sl_cap))
    if sl_pct_override is not None:
        eff_sl_pct = max(eff_sl_pct, -abs(float(sl_pct_override)))
    eff_tp1_pct = max(5.0, float(tp1_pct))
    eff_cb = max(4.0, min(20.0, float(callback_pct)))
    use_be_floor = bool(getattr(settings, "trailing_100_breakeven_floor", False))
    armed = False
    peak_mult = 1.0
    trail_stop_pct = eff_sl_pct
    exit_pct = float(daily_path[-1][3])
    close_type = "TIME_EXIT_D10"

    for bar in daily_path:
        if len(bar) < 4:
            continue
        o_p, h_p, l_p, _c_p = float(bar[0]), float(bar[1]), float(bar[2]), float(bar[3])
        if not armed:
            if o_p <= eff_sl_pct or l_p <= eff_sl_pct:
                exit_pct = o_p if o_p <= eff_sl_pct else eff_sl_pct
                close_type = "STOP_LOSS"
                break
            if (1.0 + h_p / 100.0) > peak_mult:
                peak_mult = 1.0 + h_p / 100.0
            if h_p >= eff_tp1_pct:
                armed = True
                raw_stop_pct = (peak_mult * (1.0 - eff_cb / 100.0) - 1.0) * 100.0
                if use_be_floor and (peak_mult - 1.0) * 100.0 >= (eff_cb + 1.5):
                    raw_stop_pct = max(raw_stop_pct, 0.5)
                trail_stop_pct = max(trail_stop_pct, eff_sl_pct, raw_stop_pct)
        else:
            if o_p <= trail_stop_pct or l_p <= trail_stop_pct:
                exit_pct = o_p if o_p <= trail_stop_pct else trail_stop_pct
                close_type = "TRAILING_100_PROFIT" if (exit_pct - friction_pct) > 0 else "TRAILING_100_BE"
                break
            if (1.0 + h_p / 100.0) > peak_mult:
                peak_mult = 1.0 + h_p / 100.0
                raw_stop_pct = (peak_mult * (1.0 - eff_cb / 100.0) - 1.0) * 100.0
                if use_be_floor and (peak_mult - 1.0) * 100.0 >= (eff_cb + 1.5):
                    raw_stop_pct = max(raw_stop_pct, 0.5)
                trail_stop_pct = max(trail_stop_pct, raw_stop_pct)

    realized_pct = round(exit_pct - friction_pct, 2)
    eff_r_denom = max(1.0, abs(eff_sl_pct))
    realized_r = round(realized_pct / eff_r_denom, 2)
    return {
        "realized_pct": realized_pct,
        "realized_r": realized_r,
        "close_type": close_type,
    }


def _diagnose_error_tags(
    signal: dict[str, Any],
    post_df,
    index_df,
    provider: MarketDataProvider,
) -> list[str]:
    """D+10 종료 시 목표 미달(+10% 또는 3R 실패) + 손실 마감 종목의 실패 원인 자동 태깅."""
    tags: list[str] = []
    if post_df is None or post_df.empty:
        return tags

    entry_p = float(signal.get("entry_price") or 0.0)
    rr = signal.get("rr_geometry") or {}
    inval_p = float(rr.get("invalidation_ref_price") or 0.0)
    nearest_res = rr.get("nearest_resistance_price")
    snap = signal.get("snapshot") or {}

    early = post_df.iloc[:2]

    # 1. RISK_BREACHED_EARLY: D+1~D+2 내 무효화 기준선 하향 이탈
    if inval_p > 0 and float(early["low"].min()) <= inval_p:
        tags.append("RISK_BREACHED_EARLY")

    # 2. SUPPLY_REVERSAL: D+1~D+2 외인·기관 합산 순매도 반전
    code = str(signal.get("code") or "").zfill(6)
    if len(early) >= 1:
        try:
            d1_d2_net = 0
            any_supply_row = False
            for _, erow in early.iterrows():
                d_early = str(erow["date"])
                sup = provider.get_investor_supply(code, days=1, end_date=d_early)
                if not sup.get("intraday_pending"):
                    d1_d2_net += int(sup.get("frgn_today", 0)) + int(sup.get("orgn_today", 0))
                    any_supply_row = True
            if any_supply_row and d1_d2_net < 0:
                tags.append("SUPPLY_REVERSAL")
        except Exception as e:
            logger.debug("error_log supply lookup failed (%s): %s", code, e)

    # 3. FAKEOUT_WICK: 돌파 당일 윗꼬리 과다(>=0.30) / D1_FAILED_FOLLOWTHROUGH: D+1 종가 진입가 이탈 분리
    d1_close = float(post_df.iloc[0]["close"])
    if float(snap.get("upper_wick_ratio", 0.0)) >= 0.30:
        tags.append("FAKEOUT_WICK")
    if entry_p > 0 and d1_close < entry_p:
        tags.append("D1_FAILED_FOLLOWTHROUGH")

    # 4. INDEX_DRAG: D+1~D+2 KOSPI 지수 -1.5% 이상 동반 급락
    if index_df is not None and not index_df.empty:
        early_dates = set(early["date"].astype(str).tolist())
        idx_early = index_df[index_df["date"].isin(early_dates)]
        if not idx_early.empty and float(idx_early["chg_pct"].min()) <= settings.weak_regime_index_drop_pct:
            tags.append("INDEX_DRAG")

    # 5. RESISTANCE_REJECT: 직전 매물대 부근(2% 이내) 접근 후 거래량 동반 음봉 꺾임
    if nearest_res is not None and float(nearest_res) > 0:
        res_p = float(nearest_res)
        near_bars = post_df[post_df["high"] >= res_p * 0.98]
        if not near_bars.empty:
            for _, bar in near_bars.iterrows():
                vma = float(bar.get("vol_ma20_prev") or bar.get("vol_ma20") or 0.0)
                if float(bar["close"]) < float(bar["open"]) and (vma <= 0 or float(bar["volume"]) >= vma):
                    tags.append("RESISTANCE_REJECT")
                    break

    return list(dict.fromkeys(tags))


def _run_post_sl_autopsy(
    post_sl_df: pd.DataFrame,
    entry_p: float,
    stop_p: float,
) -> dict[str, Any]:
    """[손절 사후 부검 v1 — Bybit postmortem.py v3.2 KRX 이식]

    손절선 이탈 이후의 가격 경로를 시계열 선후 판정으로 부검하여
    진짜 가짜돌파(TOXIC_BREAKOUT) vs 흔들기 후 반등(EARLY_ENTRY) vs 횡보(NEUTRAL_CHOP)로 분류한다.
    """
    if post_sl_df is None or post_sl_df.empty or entry_p <= 0 or stop_p <= 0:
        return {
            "autopsy_done": True,
            "autopsy_type": "TOXIC_BREAKOUT",
            "autopsy_rebound_from_entry_pct": 0.0,
            "autopsy_rebound_from_sl_pct": 0.0,
            "autopsy_drop_from_sl_pct": 0.0,
        }

    sub = post_sl_df.reset_index(drop=True)
    highs = sub["high"].astype(float)
    lows = sub["low"].astype(float)
    post_high = max(float(highs.max()), stop_p)
    post_low = min(float(lows.min()), stop_p)

    rebound_from_entry = round(((post_high - entry_p) / entry_p) * 100.0, 2)
    rebound_from_sl = round(((post_high - stop_p) / stop_p) * 100.0, 2)
    drop_from_sl = round(((post_low - stop_p) / stop_p) * 100.0, 2)

    hi_pos = int(highs.idxmax())
    lo_pos = int(lows.idxmin())
    crash_before_rebound = bool(drop_from_sl <= -8.0 and lo_pos < hi_pos)

    if crash_before_rebound:
        autopsy_type = "TOXIC_BREAKOUT"
    elif rebound_from_entry >= 5.0 or rebound_from_sl >= 10.0:
        autopsy_type = "EARLY_ENTRY"
    elif drop_from_sl <= -8.0 or (len(sub) >= 3 and drop_from_sl <= -4.0 and rebound_from_sl < 3.0):
        autopsy_type = "TOXIC_BREAKOUT"
    else:
        autopsy_type = "NEUTRAL_CHOP"

    return {
        "autopsy_done": True,
        "autopsy_type": autopsy_type,
        "autopsy_rebound_from_entry_pct": rebound_from_entry,
        "autopsy_rebound_from_sl_pct": rebound_from_sl,
        "autopsy_drop_from_sl_pct": drop_from_sl,
    }


def update_error_logs(
    provider: MarketDataProvider,
    storage: StorageRepo | None = None,
    as_of_date: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """진행 중(ACTIVE) 시그널의 D+1~D+10 MFE/MAE·R배수 및 완료 오답 태그를 갱신."""
    store = storage or default_repo
    active_signals = store.get_active_signals()
    if not active_signals:
        return {"active_checked": 0, "updated": 0, "completed": 0, "details": []}

    index_df = get_market_index_ohlcv(provider, bars=60, end_date=as_of_date, market="KOSPI")
    index_by_market = {"KOSPI": index_df}
    if any(str(s.get("market") or (s.get("snapshot") or {}).get("market") or "KOSPI").upper() == "KOSDAQ" for s in active_signals):
        index_by_market["KOSDAQ"] = get_market_index_ohlcv(provider, bars=60, end_date=as_of_date, market="KOSDAQ")
    updated_count = 0
    completed_count = 0
    details: list[dict[str, Any]] = []

    for sig in active_signals:
        sig_mkt = str(sig.get("market") or (sig.get("snapshot") or {}).get("market") or "KOSPI").upper()
        sig_index_df = index_by_market.get(sig_mkt, index_df)
        code = str(sig.get("code") or "").zfill(6)
        signal_date = str(sig.get("signal_date") or "")
        entry_p = float(sig.get("entry_price") or 0.0)
        rr = sig.get("rr_geometry") or {}
        risk_pct = float(rr.get("risk_pct") or 0.0)
        if not code or not signal_date or entry_p <= 0 or risk_pct <= 0:
            continue

        inval_p = float(rr.get("invalidation_ref_price") or 0.0)
        p4_sl = float(((sig.get("phase4_sl_tp") or {}).get("sl_price")) or 0.0)
        stop_p = max(inval_p, p4_sl) if (inval_p > 0 and p4_sl > 0) else (inval_p or p4_sl)
        sl_cap_pct = float(getattr(settings, "max_sl_cap_pct", 0.0) or 0.0)
        if sl_cap_pct > 0.0 and entry_p > 0 and stop_p > 0:
            cap_stop_p = float(round_to_tick(entry_p * (1.0 - sl_cap_pct / 100.0), mode="up"))
            if cap_stop_p > stop_p and cap_stop_p < entry_p:
                stop_p = cap_stop_p
                eff_r_pct = round(((entry_p - stop_p) / entry_p) * 100.0, 2)
                if eff_r_pct > 0:
                    risk_pct = min(risk_pct, eff_r_pct)

        # 시그널 발생일로부터 경과일 기반으로 충분한 bars 동적 확보 (60일 초과 장기 체류 절단 방지)
        need_bars = 60
        try:
            d_sig = datetime.strptime(signal_date[:10], "%Y-%m-%d").date()
            d_ref = (
                datetime.strptime(as_of_date[:10], "%Y-%m-%d").date()
                if as_of_date
                else datetime.now(tz=KST).date()
            )
            need_bars = max(60, min(260, int((d_ref - d_sig).days * 0.8) + 30))
        except Exception:
            pass

        try:
            raw_df = provider.get_daily_ohlcv(code, bars=need_bars, end_date=as_of_date)
        except Exception as e:
            logger.warning("오답노트 일봉 조회 실패 [%s(%s)] -> 스킵: %s", sig.get("name"), code, e)
            continue
        df_ind = compute_indicators(raw_df)
        if df_ind.empty:
            continue

        post_df = df_ind[df_ind["date"] > signal_date].sort_values("date").reset_index(drop=True)
        base_max_days = max(1, int(getattr(settings, "error_tracking_max_days", 10)))
        ext_max_days = max(base_max_days, int(getattr(settings, "error_tracking_extended_max_days", 20)))
        ext_min_gain_pct = float(getattr(settings, "error_tracking_extend_min_gain_pct", 3.0))

        post_base = post_df.head(base_max_days)
        if post_base.empty:
            continue

        prev_tr = dict(sig.get("tracking") or {})
        tp1_p = _calc_tp1_price(sig)
        cb_pct = _calc_trailing_callback_pct(sig)
        has_live_trail_exit = str(prev_tr.get("close_type") or "").startswith("TRAILING_100_")

        sim_base = simulate_daily_trade_outcome(
            post_df=post_base,
            entry_p=entry_p,
            stop_p=stop_p,
            tp1_p=float(tp1_p),
            callback_pct=cb_pct,
            risk_pct=risk_pct,
        )
        base_open_at_d10 = (
            len(post_base) >= base_max_days
            and not has_live_trail_exit
            and sim_base["close_type"] not in {"STOP_LOSS", "TRAILING_100_PROFIT", "TRAILING_100_BE"}
        )
        d10_close_pct = (
            ((float(post_base.iloc[-1]["close"]) - entry_p) / entry_p) * 100.0
            if len(post_base) >= base_max_days and entry_p > 0
            else 0.0
        )
        trailing_armed_by_d10 = bool(
            prev_tr.get("trailing_armed")
            or prev_tr.get("tp1_alerted")
            or sim_base.get("trailing_armed")
        )
        extend_tracking = bool(
            ext_max_days > base_max_days
            and base_open_at_d10
            and (trailing_armed_by_d10 or d10_close_pct >= ext_min_gain_pct)
        )
        eff_max_days = ext_max_days if extend_tracking else base_max_days
        post_10 = post_df.head(eff_max_days)

        days_elapsed = len(post_10)
        # 경로 기반(Path-Aware) 시계열 순회: 손절 이탈 후 반등("좀비 승자") 차단 및 MFE 이전 MAE 분리 산출
        stopped_out = False
        stop_day: int | None = None
        pre_stop_max_high = entry_p
        raw_max_high = float(post_10["high"].max())
        raw_min_low = float(post_10["low"].min())
        pre_mfe_min_low = entry_p
        running_min_low = entry_p

        for day_i, (_, bar) in enumerate(post_10.iterrows(), start=1):
            b_o = float(bar["open"])
            b_h = float(bar["high"])
            b_l = float(bar["low"])
            if b_l < running_min_low:
                running_min_low = b_l
            if not stopped_out:
                # 갭하락 손절(open <= stop_p) 또는 장중 손절선 이탈(low <= stop_p) 보수적 우선 판정
                if stop_p > 0 and (b_o <= stop_p or b_l <= stop_p):
                    stopped_out = True
                    stop_day = day_i
                else:
                    if b_h > pre_stop_max_high:
                        pre_stop_max_high = b_h
                        pre_mfe_min_low = running_min_low

        sim_out = (
            sim_base
            if len(post_10) == len(post_base)
            else simulate_daily_trade_outcome(
                post_df=post_10,
                entry_p=entry_p,
                stop_p=stop_p,
                tp1_p=float(tp1_p),
                callback_pct=cb_pct,
                risk_pct=risk_pct,
            )
        )
        # 이미 TP1 무장·트레일링 청산(또는 무장 유지)된 포지션은 이후 주가가 구 초기손절선을 하회해도 손절(stopped_out)로 오분류하지 않음
        trail_managed_exit = has_live_trail_exit or sim_out["close_type"] in {
            "TRAILING_100_PROFIT",
            "TRAILING_100_BE",
            "TIME_EXIT_TRAILING",
        }
        if trail_managed_exit:
            stopped_out = False
            stop_day = None

        mfe_ref_high = pre_stop_max_high if stopped_out else raw_max_high
        mfe_pct = round(((mfe_ref_high - entry_p) / entry_p) * 100.0, 2)
        mae_pct = round(((raw_min_low - entry_p) / entry_p) * 100.0, 2)
        pre_mfe_mae_pct = round(((pre_mfe_min_low - entry_p) / entry_p) * 100.0, 2)
        max_r = round(max(0.0, mfe_pct) / risk_pct, 2)

        hit_10 = bool(mfe_pct >= 10.0)
        hit_20 = bool(mfe_pct >= 20.0)
        hit_30 = bool(mfe_pct >= 30.0)
        hit_3r = bool(max_r >= 3.0)

        close_days = (1, 3, 5, 7, 10, 15, 20) if extend_tracking else (1, 3, 5, 7, 10)
        closes_map: dict[str, int | None] = {}
        for d_n in close_days:
            key = f"d{d_n}"
            if days_elapsed >= d_n:
                closes_map[key] = int(round(float(post_10.iloc[d_n - 1]["close"])))
            else:
                closes_map[key] = None
        daily_path = [
            [
                round(((float(r["open"]) - entry_p) / entry_p) * 100.0, 2),
                round(((float(r["high"]) - entry_p) / entry_p) * 100.0, 2),
                round(((float(r["low"]) - entry_p) / entry_p) * 100.0, 2),
                round(((float(r["close"]) - entry_p) / entry_p) * 100.0, 2),
            ]
            for _, r in post_10.iterrows()
        ]
        is_completed = days_elapsed >= eff_max_days
        early_completed = False
        autopsy_meta: dict[str, Any] = {}

        # 1) 실시간 100% 트레일링 청산 건은 즉시 완료 유지
        if has_live_trail_exit:
            is_completed = True
            early_completed = bool(days_elapsed < eff_max_days)

        # 1-b) D+11~D+20 연장 구간에서 일봉 트레일링 청산 확정 시 조기 완료 (BOOTSTRAP 즉시, LIVE는 종가 방어선 이탈 시)
        is_bootstrap_sig = str(sig.get("origin") or "LIVE").upper() == "BOOTSTRAP"
        last_close = float(post_10.iloc[-1]["close"])
        if (
            not is_completed
            and extend_tracking
            and days_elapsed > base_max_days
            and sim_out["close_type"] in {"TRAILING_100_PROFIT", "TRAILING_100_BE"}
        ):
            live_stop_ref = float(prev_tr.get("trail_stop_price") or sim_out.get("exit_price") or 0.0)
            if is_bootstrap_sig or (not prev_tr.get("trailing_armed")) or (live_stop_ref > 0 and last_close <= live_stop_ref):
                is_completed = True
                early_completed = True

        # 2) 손절 확정 건은 D+3 사후 부검(또는 -8% 추가 급락 / 만기 도달) 시 즉시 완료해 자동학습 지연(2주->3일) 해소
        if stopped_out and stop_day is not None and stop_p > 0:
            post_sl_df = post_10.iloc[stop_day:]
            post_sl_days = len(post_sl_df)
            post_sl_drop = (
                ((float(post_sl_df["low"].min()) - stop_p) / stop_p) * 100.0
                if not post_sl_df.empty
                else 0.0
            )
            if post_sl_days >= 3 or post_sl_drop <= -8.0 or is_completed:
                autopsy_meta = _run_post_sl_autopsy(post_sl_df, entry_p=entry_p, stop_p=stop_p)
                if not is_completed:
                    early_completed = True
                is_completed = True

        status = "COMPLETED" if is_completed else "ACTIVE"

        error_tags = list(sig.get("error_tags") or [])
        is_loser = (not hit_10 and not hit_3r) and (stopped_out or last_close < entry_p)
        if is_completed and is_loser:
            error_tags = _diagnose_error_tags(sig, post_10, sig_index_df, provider)

        updated_sig = dict(sig)
        next_tracking = dict(prev_tr)
        next_tracking.update(
            {
                "status": status,
                "days_elapsed": days_elapsed,
                "tracking_extended": extend_tracking,
                "tracking_max_days": eff_max_days,
                "mfe_pct": max(mfe_pct, float(prev_tr.get("mfe_pct") or 0.0)) if not stopped_out else mfe_pct,
                "mae_pct": mae_pct,
                "pre_mfe_mae_pct": pre_mfe_mae_pct,
                "stopped_out": stopped_out,
                "stop_day": stop_day,
                "sl_settled": bool(stopped_out or prev_tr.get("sl_settled")),
                "early_completed": bool(early_completed or prev_tr.get("early_completed")),
                "max_r_multiple": max_r,
                "hit_10pct": hit_10,
                "hit_20pct": hit_20,
                "hit_30pct": hit_30,
                "hit_3r": hit_3r,
                "closes": closes_map,
                "daily_path": daily_path,
            }
        )
        if is_completed:
            if has_live_trail_exit and prev_tr.get("realized_pct") is not None:
                if prev_tr.get("realized_r") is None and risk_pct > 0:
                    next_tracking["realized_r"] = round(float(prev_tr["realized_pct"]) / risk_pct, 2)
            elif prev_tr.get("realized_pct") is not None and stopped_out and prev_tr.get("close_type") == "STOP_LOSS":
                if prev_tr.get("realized_r") is None and risk_pct > 0:
                    next_tracking["realized_r"] = round(float(prev_tr["realized_pct"]) / risk_pct, 2)
            else:
                next_tracking["close_type"] = sim_out["close_type"]
                next_tracking["exit_price"] = sim_out["exit_price"]
                next_tracking["realized_pct"] = sim_out["realized_pct"]
                next_tracking["realized_r"] = sim_out["realized_r"]
        if autopsy_meta:
            next_tracking.update(autopsy_meta)
        updated_sig["tracking"] = next_tracking
        updated_sig["error_tags"] = error_tags

        if not dry_run:
            store.upsert_signal(updated_sig)

        updated_count += 1
        if is_completed:
            completed_count += 1
        details.append(
            {
                "signal_id": sig.get("signal_id"),
                "code": code,
                "name": sig.get("name"),
                "status": status,
                "days_elapsed": days_elapsed,
                "mfe_pct": mfe_pct,
                "mae_pct": mae_pct,
                "max_r_multiple": max_r,
                "error_tags": error_tags,
            }
        )

    return {
        "active_checked": len(active_signals),
        "updated": updated_count,
        "completed": completed_count,
        "details": details,
    }
