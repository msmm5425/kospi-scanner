from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
from datetime import datetime
from typing import Any

import pandas as pd

from config.settings import KST, classify_market_session, sanitize_public_log, settings
from indicators.orderflow_shield import evaluate_krx_orderflow_shield
from indicators.technicals import evaluate_intraday_confirmation
from notify.telegram_bot import TelegramNotifier
from providers.base import MarketDataProvider
from risk.krx_tick import round_to_tick
from storage.repo import StorageRepo, repo as default_repo

logger = logging.getLogger(__name__)

_KRX_FRICTION_PCT = 0.35


def _parse_hhmmss(captured_time_kst: str | None) -> str:
    txt = str(captured_time_kst or "").strip()
    digits = "".join(ch for ch in txt if ch.isdigit())
    if len(digits) >= 6:
        return digits[:6]
    if len(digits) >= 4:
        return digits[:4] + "00"
    return "090000"


def _calc_tp1_price(signal: dict[str, Any]) -> int:
    entry_p = int(round(float(signal.get("entry_price") or 0)))
    rr = signal.get("rr_geometry") or {}
    inval_p = int(round(float(rr.get("invalidation_ref_price") or 0)))
    if entry_p <= 0:
        return 0
    regime = str((signal.get("snapshot") or {}).get("market_regime") or "NORMAL").upper()
    tp_mult = float(getattr(settings, "weak_regime_tp_mult", 0.78)) if regime == "WEAK" else 1.0
    tp1_pct = float(getattr(settings, "trailing_100_tp1_pct", 8.0)) * tp_mult
    tp1_by_pct = round_to_tick(entry_p * (1.0 + tp1_pct / 100.0), mode="nearest")

    struct_tps = rr.get("structural_tp_levels") or []
    if struct_tps and isinstance(struct_tps[0], dict) and int(struct_tps[0].get("price") or 0) > entry_p:
        return max(entry_p + 1, min(int(struct_tps[0]["price"]), tp1_by_pct))

    if inval_p > 0 and entry_p > inval_p:
        r_mult = float(getattr(settings, "trailing_100_tp1_r_mult", 2.5)) * tp_mult
        tp1_by_r = round_to_tick(entry_p + (entry_p - inval_p) * r_mult, mode="nearest")
        return max(entry_p + 1, min(tp1_by_pct, tp1_by_r))
    return max(entry_p + 1, tp1_by_pct)


def _calc_trailing_callback_pct(
    signal: dict[str, Any],
    learning_profile: dict[str, Any] | None = None,
) -> float:
    base_cb = float(getattr(settings, "trailing_100_callback_pct", 6.0))
    p4 = (learning_profile or {}).get("phase4_policy") or {}
    if p4.get("phase4_active") and p4.get("optimal_trailing_callback_pct") is not None:
        try:
            base_cb = float(p4["optimal_trailing_callback_pct"])
        except (TypeError, ValueError):
            pass
    lo_cb = float(getattr(settings, "trailing_100_min_callback_pct", 6.0))
    hi_cb = float(getattr(settings, "trailing_100_max_callback_pct", 8.0))
    atr_pct = float((signal.get("snapshot") or {}).get("atr14_pct") or 0.0)
    raw = max(base_cb, atr_pct * 1.5) if atr_pct > 0 else base_cb
    return round(max(lo_cb, min(hi_cb, raw)), 2)


def _resample_confirmed_5m(
    df_1m: pd.DataFrame | None,
    session_type: str,
    min_hhmmss: str | None = None,
) -> pd.DataFrame:
    """1분봉을 5분봉으로 집계하되 장중 미완성 진행 5분봉을 제외해 Zero-Lookahead 확정봉만 반환."""
    cols = ["open", "high", "low", "close", "volume"]
    if df_1m is None or df_1m.empty or "time" not in df_1m.columns:
        return pd.DataFrame(columns=cols)
    work = df_1m.copy()
    work["time"] = work["time"].astype(str).str.zfill(6)
    if min_hhmmss:
        work = work[work["time"] >= str(min_hhmmss).zfill(6)]
    if work.empty:
        return pd.DataFrame(columns=cols)
    for col in cols:
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0).astype(float)
    work = work[work["close"] > 0].sort_values("time")
    if work.empty:
        return pd.DataFrame(columns=cols)

    t_str = work["time"].replace({"153000": "152959"})
    work["_ts"] = pd.to_datetime("20260101" + t_str, format="%Y%m%d%H%M%S", errors="coerce")
    work = work.dropna(subset=["_ts"]).set_index("_ts")
    if work.empty:
        return pd.DataFrame(columns=cols)

    counts = work["close"].resample("5min").count()
    df_5m = (
        work.resample("5min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "close"])
    )
    if df_5m.empty:
        return pd.DataFrame(columns=cols)
    # 정규장 중 마지막 5분 버킷이 5개 1분봉을 다 채우지 못했으면 미완성 봉으로 제외
    if session_type == "REGULAR" and len(df_5m) >= 2:
        last_cnt = int(counts.reindex(df_5m.index).iloc[-1] or 0)
        if last_cnt < 5:
            df_5m = df_5m.iloc[:-1]
    return df_5m


def evaluate_active_position(
    signal: dict[str, Any],
    safety: dict[str, Any] | None,
    df_1m: pd.DataFrame | None = None,
    supply: dict[str, Any] | None = None,
    now_kst: datetime | None = None,
    learning_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """단일 ACTIVE 스윙 포지션에 대해 100% 전량 트레일링 스탑 · 1R 손절 · 고수익 매도압력을 판정한다.

    Zero-Lookahead 확정 5분봉 워터마크와 단조 증가 트레일링 스탑을 보장한다.
    """
    eff_now = now_kst or datetime.now(tz=KST)
    today_str = eff_now.strftime("%Y-%m-%d")
    session_type = classify_market_session(eff_now)

    entry_p = float(signal.get("entry_price") or 0.0)
    rr = signal.get("rr_geometry") or {}
    inval_p = float(rr.get("invalidation_ref_price") or 0.0)
    p4_sl = float(((signal.get("phase4_sl_tp") or {}).get("sl_price")) or 0.0)
    init_stop_p = max(inval_p, p4_sl) if (inval_p > 0 and p4_sl > 0) else (inval_p or p4_sl)
    sl_cap_pct = float(getattr(settings, "max_sl_cap_pct", 0.0) or 0.0)
    if sl_cap_pct > 0.0 and entry_p > 0 and init_stop_p > 0:
        cap_stop_p = float(round_to_tick(entry_p * (1.0 - sl_cap_pct / 100.0), mode="up"))
        if cap_stop_p > init_stop_p and cap_stop_p < entry_p:
            init_stop_p = cap_stop_p
    risk_pct = float(rr.get("risk_pct") or 0.0)
    if entry_p > 0 and init_stop_p > 0 and entry_p > init_stop_p:
        eff_r_pct = round(((entry_p - init_stop_p) / entry_p) * 100.0, 2)
        risk_pct = eff_r_pct if (risk_pct <= 0 or eff_r_pct < risk_pct) else risk_pct

    tr = dict(signal.get("tracking") or {})
    if entry_p <= 0 or init_stop_p <= 0 or tr.get("status") != "ACTIVE":
        return {"changed": False, "signal": signal, "events": []}

    tp1_p = _calc_tp1_price(signal)
    callback_pct = _calc_trailing_callback_pct(signal, learning_profile=learning_profile)
    trail_mult = 1.0 - (callback_pct / 100.0)

    was_armed = bool(tr.get("trailing_armed") or tr.get("tp1_alerted"))
    prev_high = max(
        float(tr.get("trail_confirmed_high") or 0.0),
        entry_p * (1.0 + max(0.0, float(tr.get("mfe_pct") or 0.0)) / 100.0),
        entry_p,
    )
    prev_stop = max(float(tr.get("trail_stop_price") or 0.0), init_stop_p)

    # 당일 신규 포착 시그널은 포착 시각 이후 분봉만 평가 (Zero-Lookahead)
    sig_date = str(signal.get("signal_date") or "")
    min_hhmmss = (
        _parse_hhmmss((signal.get("session_info") or {}).get("captured_time_kst"))
        if sig_date == today_str
        else None
    )
    df_5m = _resample_confirmed_5m(df_1m, session_type=session_type, min_hhmmss=min_hhmmss)

    s_map = safety if isinstance(safety, dict) else {}
    live_price = float(s_map.get("price") or 0.0)
    live_open = float(s_map.get("open") or 0.0)
    live_high = float(s_map.get("high") or 0.0)
    live_low = float(s_map.get("low") or 0.0)

    bars: list[tuple[float, float, float, float]] = []
    if not df_5m.empty:
        for _, row in df_5m.iterrows():
            bars.append((float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])))
    elif live_price > 0:
        b_o = live_open if live_open > 0 else live_price
        b_h = max(live_high, live_price) if live_high > 0 else live_price
        b_l = min(live_low, live_price) if live_low > 0 else live_price
        bars.append((b_o, b_h, b_l, live_price))

    if not bars:
        return {"changed": False, "signal": signal, "events": []}

    events: list[dict[str, Any]] = []
    armed = was_armed
    conf_high = prev_high
    trail_stop = prev_stop
    closed = False
    close_type = ""
    exit_price = 0.0

    # 전일 이전에 이미 TP1을 돌파해 놓은 보유 종목은 당일 시가가 TP1 아래여도 즉시 100% 트레일링 무장
    if (
        (not armed)
        and bool(getattr(settings, "enable_trailing_100", True))
        and tp1_p > entry_p
        and conf_high >= tp1_p
    ):
        armed = True
        raw_ts = round_to_tick(conf_high * trail_mult, mode="down")
        mfe_prev = ((conf_high - entry_p) / entry_p) * 100.0
        if bool(getattr(settings, "trailing_100_breakeven_floor", False)) and mfe_prev >= (callback_pct + 1.5):
            raw_ts = max(raw_ts, round_to_tick(entry_p * 1.005, mode="up"))
        trail_stop = max(trail_stop, init_stop_p, raw_ts)
        if not tr.get("tp1_alerted"):
            ref_px = live_price if live_price > 0 else bars[0][0]
            events.append(
                {
                    "event_type": "TP1_TRAILING_ARMED",
                    "price": int(round(ref_px)),
                    "tp1_price": int(tp1_p),
                    "trail_high": int(round(conf_high)),
                    "trail_stop": int(round(trail_stop)),
                    "callback_pct": callback_pct,
                    "mfe_pct": round(mfe_prev, 2),
                }
            )
            tr["tp1_alerted"] = True

    # 당일 시초 갭하락이 이미 초기 손절선 이하인 경우 보수적 선행 판정 (신규 당일 포착 제외)
    if (not armed) and sig_date != today_str and live_open > 0 and live_open <= init_stop_p:
        closed = True
        close_type = "STOP_LOSS"
        exit_price = round_to_tick(live_open, mode="nearest")

    if not closed:
        for b_o, b_h, b_l, b_c in bars:
            if not armed:
                # 1) 초기 손절선 이탈 검사 (동일 봉에서 음봉이거나 시초 이탈 시 SL 우선)
                hit_sl = (b_o <= init_stop_p) or (b_c <= init_stop_p) or (b_l <= init_stop_p * 0.992)
                hit_tp1 = b_h >= tp1_p
                if hit_sl and (not hit_tp1 or b_o <= init_stop_p or b_c <= b_o):
                    closed = True
                    close_type = "STOP_LOSS"
                    exit_price = round_to_tick(min(b_c, init_stop_p), mode="nearest")
                    break
                if b_h > conf_high:
                    conf_high = b_h
                if hit_tp1 and bool(getattr(settings, "enable_trailing_100", True)):
                    armed = True
                    raw_ts = round_to_tick(conf_high * trail_mult, mode="down")
                    mfe_now = ((conf_high - entry_p) / entry_p) * 100.0
                    if bool(getattr(settings, "trailing_100_breakeven_floor", False)) and mfe_now >= (callback_pct + 1.5):
                        raw_ts = max(raw_ts, round_to_tick(entry_p * 1.005, mode="up"))
                    trail_stop = max(trail_stop, init_stop_p, raw_ts)
                    if not tr.get("tp1_alerted"):
                        events.append(
                            {
                                "event_type": "TP1_TRAILING_ARMED",
                                "price": int(round(b_c)),
                                "tp1_price": int(tp1_p),
                                "trail_high": int(round(conf_high)),
                                "trail_stop": int(round(trail_stop)),
                                "callback_pct": callback_pct,
                                "mfe_pct": round(mfe_now, 2),
                            }
                        )
                        tr["tp1_alerted"] = True
            else:
                # 2) 100% 트레일링 활성 상태: 기존 방어선 이탈을 고점 갱신보다 우선 검사(Zero-Lookahead)
                if b_o <= trail_stop or b_c <= trail_stop or b_l <= trail_stop * 0.985:
                    closed = True
                    exit_price = round_to_tick(min(b_c, trail_stop) if b_o > trail_stop else b_o, mode="nearest")
                    realized_raw = ((exit_price - entry_p) / entry_p) * 100.0 - _KRX_FRICTION_PCT
                    close_type = "TRAILING_100_PROFIT" if realized_raw > 0.0 else "TRAILING_100_BE"
                    break
                if b_h > conf_high:
                    conf_high = b_h
                    raw_ts = round_to_tick(conf_high * trail_mult, mode="down")
                    mfe_now = ((conf_high - entry_p) / entry_p) * 100.0
                    if bool(getattr(settings, "trailing_100_breakeven_floor", False)) and mfe_now >= (callback_pct + 1.5):
                        raw_ts = max(raw_ts, round_to_tick(entry_p * 1.005, mode="up"))
                    trail_stop = max(trail_stop, raw_ts)

    mfe_pct = round(max(float(tr.get("mfe_pct") or 0.0), ((conf_high - entry_p) / entry_p) * 100.0), 2)
    min_seen_low = min(b[2] for b in bars)
    mae_now = round(((min_seen_low - entry_p) / entry_p) * 100.0, 2)
    mae_pct = min(float(tr.get("mae_pct") or 0.0), mae_now)
    max_r = round(max(0.0, mfe_pct) / risk_pct, 2) if risk_pct > 0 else float(tr.get("max_r_multiple") or 0.0)

    tr["trailing_mode"] = "SIMPLE_100"
    tr["trailing_callback_pct"] = callback_pct
    tr["tp1_price"] = int(tp1_p)
    tr["trailing_armed"] = armed
    tr["trail_confirmed_high"] = int(round(conf_high))
    tr["trail_stop_price"] = int(round(trail_stop))
    tr["mfe_pct"] = mfe_pct
    tr["mae_pct"] = round(mae_pct, 2)
    tr["max_r_multiple"] = max(float(tr.get("max_r_multiple") or 0.0), max_r)
    tr["hit_10pct"] = bool(tr.get("hit_10pct") or mfe_pct >= 10.0)
    tr["hit_20pct"] = bool(tr.get("hit_20pct") or mfe_pct >= 20.0)
    tr["hit_30pct"] = bool(tr.get("hit_30pct") or mfe_pct >= 30.0)
    tr["hit_3r"] = bool(tr.get("hit_3r") or max_r >= 3.0)

    if closed:
        realized_pct = round(((exit_price - entry_p) / entry_p) * 100.0 - _KRX_FRICTION_PCT, 2)
        realized_r = round(realized_pct / risk_pct, 2) if risk_pct > 0 else 0.0
        tr["close_type"] = close_type
        tr["exit_price"] = int(exit_price)
        tr["realized_pct"] = realized_pct
        tr["realized_r"] = realized_r
        tr["closed_at_kst"] = eff_now.strftime("%Y-%m-%d %H:%M KST")
        if close_type == "STOP_LOSS":
            tr["stopped_out"] = True
            tr["sl_settled"] = True
            tr["sl_settled_date"] = today_str
            # 손절은 D+3 사후 부검(error_log.py)이 최종 완료 처리하되 실시간 경보는 즉시 1회 발송
            if not tr.get("exit_alerted"):
                events.append(
                    {
                        "event_type": "STOP_LOSS_BREACHED",
                        "price": int(exit_price),
                        "stop_price": int(round(init_stop_p)),
                        "realized_pct": realized_pct,
                        "mfe_pct": mfe_pct,
                    }
                )
                tr["exit_alerted"] = True
        else:
            # 100% 트레일링 수익/본절 마감은 즉시 COMPLETED 처리
            tr["status"] = "COMPLETED"
            tr["early_completed"] = True
            if not tr.get("exit_alerted"):
                events.append(
                    {
                        "event_type": "TRAILING_100_EXIT",
                        "close_type": close_type,
                        "price": int(exit_price),
                        "trail_high": int(round(conf_high)),
                        "trail_stop": int(round(trail_stop)),
                        "realized_pct": realized_pct,
                        "mfe_pct": mfe_pct,
                        "max_r": tr["max_r_multiple"],
                    }
                )
                tr["exit_alerted"] = True
    else:
        # 고수익 보유권(+20%+) 매도압력 참고 경보 (ALERT_ONLY: 트레일링 콜백은 훼손하지 않음)
        min_alert_mfe = float(getattr(settings, "orderflow_profit_alert_min_mfe_pct", 20.0))
        if (
            mfe_pct >= min_alert_mfe
            and str(tr.get("of_alert_date") or "") != today_str
            and bool(getattr(settings, "enable_orderflow_shield", True))
        ):
            s_vol = float(s_map.get("volume") or 0.0)
            s_tval = float(s_map.get("trading_val") or 0.0)
            full_vwap = (s_tval / s_vol) if (s_vol > 0 and s_tval > 0) else None
            full_high = live_high if live_high > 0 else None
            intra = evaluate_intraday_confirmation(df_1m, full_day_vwap=full_vwap, full_day_high=full_high)
            regime = str((signal.get("snapshot") or {}).get("market_regime") or "NORMAL").upper()
            of_res = evaluate_krx_orderflow_shield(
                safety=s_map,
                intraday=intra,
                supply=supply,
                market_regime=regime,
            )
            if of_res.get("alert_sell_pressure"):
                tr["of_alert_date"] = today_str
                events.append(
                    {
                        "event_type": "ORDERFLOW_PROFIT_ALERT",
                        "price": int(round(bars[-1][3])),
                        "mfe_pct": mfe_pct,
                        "trail_stop": int(round(trail_stop)),
                        "badge": of_res.get("summary_badge") or "🔴매도압력",
                        "reason": of_res.get("reason") or "장중 매도압력 감지",
                    }
                )

    updated = dict(signal)
    updated["tracking"] = tr
    changed = (updated["tracking"] != (signal.get("tracking") or {})) or bool(events)
    return {"changed": changed, "signal": updated, "events": events}


def track_active_positions(
    provider: MarketDataProvider,
    storage: StorageRepo | None = None,
    notifier: TelegramNotifier | None = None,
    now_kst: datetime | None = None,
    dry_run: bool = False,
    send_notifications: bool = True,
) -> dict[str, Any]:
    """모든 LIVE ACTIVE 스윙 포지션을 장중 실시간 추적하고 트레일링/손절/오더플로우 알림을 발송한다."""
    store = storage or default_repo
    bot = notifier or TelegramNotifier(dry_run=dry_run)
    eff_now = now_kst or datetime.now(tz=KST)
    session_type = classify_market_session(eff_now)

    active = [
        s
        for s in store.get_active_signals()
        if str(s.get("origin") or "LIVE").upper() != "BOOTSTRAP"
    ]
    if not active:
        return {"checked": 0, "updated": 0, "events_sent": 0, "events": []}

    learning_profile = store.load_learning_profile()
    target_hhmmss = eff_now.strftime("%H%M%S") if session_type == "REGULAR" else "153000"
    min_alert_mfe = float(getattr(settings, "orderflow_profit_alert_min_mfe_pct", 20.0))

    to_check: list[dict[str, Any]] = []
    for sig in active:
        code = str(sig.get("code") or "").zfill(6)
        if not code:
            continue
        # 이미 실시간 손절 경보까지 끝난 종목은 장마감 error_log 부검만 대기 (중복 API 절감)
        tr_curr = sig.get("tracking") or {}
        if tr_curr.get("sl_settled") and tr_curr.get("exit_alerted"):
            continue
        to_check.append(sig)

    def _eval_one(sig: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        code = str(sig.get("code") or "").zfill(6)
        tr_curr = sig.get("tracking") or {}
        try:
            safety = dict(provider.get_safety_status(code) or {})
            # 고수익 보유권(+20%+) 종목은 FHKST01010300 실제 체결강도도 보강 조회해 매도압력 경보 정확도 확보
            if (
                safety.get("exec_strength") is None
                and float(tr_curr.get("mfe_pct") or 0.0) >= (min_alert_mfe - 5.0)
                and hasattr(provider, "get_execution_strength")
            ):
                live_cttr = provider.get_execution_strength(code)
                if live_cttr is not None and live_cttr > 0.0:
                    safety["exec_strength"] = live_cttr
            df_1m = provider.get_intraday_ohlcv(code, target_hhmmss=target_hhmmss, max_pages=2)
            supply = provider.get_investor_supply(code, days=3)
            ev_res = evaluate_active_position(
                signal=sig,
                safety=safety,
                df_1m=df_1m,
                supply=supply,
                now_kst=eff_now,
                learning_profile=learning_profile,
            )
            return sig, ev_res
        except Exception as exc:
            logger.warning(
                "실시간 포지션 추적 실패 [%s(%s)] -> 스킵: %s",
                sig.get("name"),
                code,
                sanitize_public_log(exc),
            )
            return sig, None

    is_mock = str(getattr(provider, "provider_name", "")).lower() in {"mock", "bootstrap_slice"}
    if len(to_check) > 1 and not is_mock:
        with ThreadPoolExecutor(max_workers=min(3, len(to_check))) as pool:
            evaluated = list(pool.map(_eval_one, to_check))
    else:
        evaluated = [_eval_one(s) for s in to_check]

    updated_cnt = 0
    events_sent = 0
    all_events: list[dict[str, Any]] = []

    for sig, ev_res in evaluated:
        if ev_res is None:
            continue
        code = str(sig.get("code") or "").zfill(6)
        if ev_res["changed"]:
            updated_cnt += 1
            if not dry_run:
                store.upsert_signal(ev_res["signal"])
        for ev in ev_res["events"]:
            ev_item = {"code": code, "name": sig.get("name"), **ev}
            all_events.append(ev_item)
            if send_notifications:
                bot.send_position_event(ev_res["signal"], ev)
                events_sent += 1

    return {
        "checked": len(active),
        "updated": updated_cnt,
        "events_sent": events_sent,
        "events": all_events,
    }
