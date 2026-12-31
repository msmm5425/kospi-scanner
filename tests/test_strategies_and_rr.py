from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from config.settings import KST, settings
from engines.error_log import update_error_logs
from engines.scanner import run_scan
from engines.top20_analyzer import analyze_top20
from engines.weekly_report import build_weekly_report
from indicators.technicals import compute_indicators
from notify.telegram_bot import format_signal_message
from providers.base import MarketDataProvider, is_eligible_common_stock
from risk.krx_tick import get_tick_size, next_tick_down, round_to_tick
from risk.rr_geometry import evaluate_rr_geometry
from storage.repo import StorageRepo
from tests.test_helpers import (
    MockProvider,
    _make_index_df,
    _make_track_a_vcp_df,
    _make_track_b_pullback_df,
    _make_track_c_turnaround_df,
    _trading_dates,
)


def test_krx_tick_boundaries() -> None:
    assert get_tick_size(1_999) == 1
    assert get_tick_size(2_000) == 5
    assert get_tick_size(4_995) == 5
    assert get_tick_size(5_000) == 10
    assert get_tick_size(19_990) == 10
    assert get_tick_size(20_000) == 50
    assert get_tick_size(49_950) == 50
    assert get_tick_size(50_000) == 100
    assert get_tick_size(199_900) == 100
    assert get_tick_size(200_000) == 500
    assert get_tick_size(499_500) == 500
    assert get_tick_size(500_000) == 1_000
    assert next_tick_down(50_000, 1) == 49_950
    assert round_to_tick(42_513, "down") == 42_500


def test_common_stock_filter() -> None:
    assert is_eligible_common_stock("005930", "삼성전자") is True
    assert is_eligible_common_stock("047040", "대우건설") is True
    assert is_eligible_common_stock("005935", "삼성전자우") is False
    assert is_eligible_common_stock("451700", "삼성스팩9호") is False
    assert is_eligible_common_stock("330590", "롯데리츠") is False
    assert is_eligible_common_stock("122630", "KODEX 레버리지") is False
    assert is_eligible_common_stock("487240", "KODEX AI전력핵심설비") is False
    assert is_eligible_common_stock("466920", "SOL 조선TOP3플러스") is False
    assert is_eligible_common_stock("360750", "TIGER 미국S&P500") is False


def test_premarket_early_window_classification() -> None:
    from config.settings import classify_market_session

    assert classify_market_session(datetime(2026, 11, 27, 7, 50, tzinfo=KST)) == "PREMARKET"
    assert classify_market_session(datetime(2026, 11, 27, 9, 5, tzinfo=KST)) == "REGULAR"
    assert classify_market_session(datetime(2026, 11, 27, 16, 40, tzinfo=KST)) == "AFTERMARKET"


def test_rr_geometry_blue_sky_and_resistance_rejection() -> None:
    dates = _trading_dates(140)
    vcp_df = compute_indicators(_make_track_a_vcp_df(dates))
    entry = float(vcp_df.iloc[-1]["close"])
    inval_good = entry * 0.955  # -4.5%
    rr_ok = evaluate_rr_geometry(vcp_df, entry, inval_good, "TRACK_A_VCP")
    assert rr_ok["passed"] is True
    assert rr_ok["is_blue_sky"] is True
    assert rr_ok["projected_rr"] >= 3.0

    # 리스크 초과 (-7.0% > 5.5%)
    rr_wide = evaluate_rr_geometry(vcp_df, entry, entry * 0.93, "TRACK_A_VCP")
    assert rr_wide["passed"] is False

    # 근접 저항 존재 시 탈락 (직전 20일 내 2배 거래량 고점이 +6% 위치에 존재)
    blocked_df = _make_track_a_vcp_df(dates)
    blocked_df.loc[len(blocked_df) - 30, "volume"] = 500_000.0
    blocked_df.loc[len(blocked_df) - 30, "high"] = entry * 1.06
    blocked_ind = compute_indicators(blocked_df)
    rr_blocked = evaluate_rr_geometry(blocked_ind, entry, inval_good, "TRACK_A_VCP")
    assert rr_blocked["passed"] is False
    assert rr_blocked["clear_upside_pct"] < 10.0

    # Track B는 최근 기준봉 고점은 무시하되, 기준봉 이전 구간의 2배 거래량 매물대는 차단 확인
    pb_df = _make_track_b_pullback_df(dates)
    anchor_idx = len(pb_df) - 6
    pb_entry = float(pb_df.iloc[-1]["close"])
    pb_inval = pb_entry * 0.965
    pb_rr_ok = evaluate_rr_geometry(compute_indicators(pb_df), pb_entry, pb_inval, "TRACK_B_PULLBACK", impulse_start_idx=anchor_idx)
    assert pb_rr_ok["passed"] is True
    assert pb_rr_ok["is_blue_sky"] is True

    pb_df_res = pb_df.copy()
    pb_df_res.loc[anchor_idx - 25, "volume"] = 500_000.0
    pb_df_res.loc[anchor_idx - 25, "high"] = pb_entry * 1.06
    pb_rr_blocked = evaluate_rr_geometry(compute_indicators(pb_df_res), pb_entry, pb_inval, "TRACK_B_PULLBACK", impulse_start_idx=anchor_idx)
    assert pb_rr_blocked["passed"] is False
    assert pb_rr_blocked["clear_upside_pct"] < 10.0


def test_quant_relaxed_thresholds_capture_real_breakouts() -> None:
    from config.settings import settings
    from strategies.common_gate import evaluate_common_gate
    from strategies.track_a_vcp import evaluate_track_a
    from strategies.track_b_pullback import evaluate_track_b
    from strategies.track_c_turnaround import evaluate_track_c

    dates = _trading_dates(160, end="2026-11-27")
    idx_df = _make_index_df(dates, weak=False)
    sup_2d = {"frgn_today": 10_000, "orgn_today": -2_000, "frgn_3d": 20_000, "orgn_3d": 0, "total_5d": 25_000, "pos_days_5d": 2, "intraday_pending": False}

    # 1. Track A + Common Gate: 설정된 임계값 부근 돌파·거래량·고갈·피벗 근접·윗꼬리 검증
    df_a = _make_track_a_vcp_df(dates)
    dry_vol = float(round(90_000.0 * max(0.35, settings.track_a_dry_vol_ratio_max - 0.08)))
    for k in range(len(df_a) - 6, len(df_a) - 1):
        df_a.loc[k, "volume"] = dry_vol
    prev_c = float(df_a.iloc[-2]["close"])
    target_chg_mult = 1.0 + max(0.018, (settings.min_chg_pct + 0.4) / 100.0)
    o_a = round_to_tick(prev_c * 1.001)
    c_a = round_to_tick(prev_c * target_chg_mult, mode="up")
    target_pivot = round_to_tick(c_a / min(0.995, settings.track_a_pivot_proximity_min + 0.008), mode="down")
    cur_pre15_max = float(df_a.iloc[-16:-1]["high"].max())
    if target_pivot > cur_pre15_max:
        df_a.loc[len(df_a) - 8, "high"] = target_pivot
    target_wick = max(0.15, settings.max_upper_wick_ratio - 0.06)
    h_a = max(c_a, round_to_tick(c_a + (c_a - o_a) * (target_wick / max(0.1, 1.0 - target_wick)), mode="down"))
    l_a = o_a
    vma_a = float(df_a["volume"].iloc[-21:-1].mean())
    vol_a = float(round(vma_a * (settings.track_a_breakout_vol_ratio_min + 0.12)))
    df_a.loc[df_a.index[-1], ["open", "high", "low", "close", "volume", "amount"]] = [o_a, h_a, l_a, c_a, vol_a, c_a * vol_a]
    df_a_ind = compute_indicators(df_a)
    gate_a = evaluate_common_gate(df_a_ind, idx_df, trading_val=float(df_a_ind.iloc[-1]["amount"]), marcap_krw=5e11)
    assert gate_a["passed"] is True, gate_a["failed_reasons"]
    res_a = evaluate_track_a(df_a_ind, sup_2d)
    assert res_a["passed"] is True, res_a["failed_reasons"]

    # 2. Track B: 설정 기준봉 상회, 일시적 중심-2% 흔들기 후 회복, 전일비 거래량 재점화
    df_b = _make_track_b_pullback_df(dates)
    anchor_i = len(df_b) - 6
    anchor_prev_c = float(df_b.iloc[anchor_i - 1]["close"])
    b_o = round_to_tick(anchor_prev_c * 1.005)
    b_c = round_to_tick(anchor_prev_c * (1.0 + max(0.085, (settings.track_b_anchor_min_chg_pct + 0.5) / 100.0)), mode="up")
    b_h = round_to_tick(b_c * 1.006)
    b_l = round_to_tick(b_o * 0.995)
    b_v = float(round(80_000.0 * max(2.10, settings.track_b_anchor_min_vol_ratio + 0.15)))
    df_b.loc[anchor_i, ["open", "high", "low", "close", "volume", "amount"]] = [b_o, b_h, b_l, b_c, b_v, b_c * b_v]
    anchor_mid = (b_o + b_c) / 2.0
    sub_v = float(round(b_v * max(0.30, settings.track_b_adj_max_vol_vs_anchor - 0.05)))
    for k in range(anchor_i + 1, len(df_b) - 1):
        sub_c = round_to_tick(anchor_mid * (0.982 if k == len(df_b) - 3 else 1.002))
        df_b.loc[k, ["open", "high", "low", "close", "volume", "amount"]] = [
            round_to_tick(sub_c * 1.003),
            round_to_tick(sub_c * 1.006),
            round_to_tick(sub_c * 0.996),
            sub_c,
            sub_v,
            sub_c * sub_v,
        ]
    last_b_prev = float(df_b.iloc[-2]["close"])
    last_b_c = round_to_tick(max(anchor_mid * 1.015, last_b_prev * 1.025))
    reig_v = float(round(sub_v * (settings.track_b_reignite_min_vol_vs_prev + 0.08)))
    df_b.loc[df_b.index[-1], ["open", "high", "low", "close", "volume", "amount"]] = [
        round_to_tick(last_b_prev * 1.002),
        round_to_tick(last_b_c * 1.003),
        round_to_tick(last_b_prev * 0.998),
        last_b_c,
        reig_v,
        last_b_c * reig_v,
    ]
    res_b = evaluate_track_b(compute_indicators(df_b), sup_2d)
    assert res_b["passed"] is True, res_b["failed_reasons"]

    # 3. Track C: 5일 중 2일 수급 + 설정 기준 상회 돌파 거래량
    df_c = _make_track_c_turnaround_df(dates)
    df_c_base_ind = compute_indicators(df_c)
    vma_c = float(df_c_base_ind.iloc[-1]["vol_ma20_prev"])
    df_c.loc[df_c.index[-1], "volume"] = round(vma_c * (settings.track_c_breakout_vol_ratio_min + 0.08))
    df_c.loc[df_c.index[-1], "amount"] = float(df_c.loc[df_c.index[-1], "close"]) * float(df_c.loc[df_c.index[-1], "volume"])
    res_c = evaluate_track_c(compute_indicators(df_c), sup_2d)
    assert res_c["passed"] is True, res_c["failed_reasons"]

    # 4. R:R 기하학: 설정된 최소 상단 공백·손익비 경계 통과 vs 미달 검증
    df_rr = _make_track_a_vcp_df(dates)
    entry_rr = float(df_rr.iloc[-1]["close"])
    target_up_pct = max(12.5, settings.min_clear_upside_pct + 2.5)
    df_rr.loc[len(df_rr) - 35, "volume"] = 500_000.0
    df_rr.loc[len(df_rr) - 35, "high"] = round_to_tick(entry_rr * (1.0 + target_up_pct / 100.0), mode="up")
    df_rr_ind = compute_indicators(df_rr)
    pass_risk_pct = min(settings.track_a_max_risk_pct - 0.8, target_up_pct / (settings.min_projected_rr + 0.35))
    fail_risk_pct = min(settings.track_a_max_risk_pct - 0.2, target_up_pct / max(1.0, settings.min_projected_rr - 0.35))
    rr_pass = evaluate_rr_geometry(df_rr_ind, entry_rr, entry_rr * (1.0 - pass_risk_pct / 100.0), "TRACK_A_VCP")
    assert rr_pass["passed"] is True, rr_pass["failed_reasons"]
    rr_fail = evaluate_rr_geometry(df_rr_ind, entry_rr, entry_rr * (1.0 - fail_risk_pct / 100.0), "TRACK_A_VCP")
    assert rr_fail["passed"] is False

    # 5. Track A 계단식 상승 돌파(5일 전 저가 ~9.5% 아래) 시 돌파 봉 저가/1*ATR로 타이트 손절 적용 확인
    df_stair = _make_track_a_vcp_df(dates)
    base_st = float(df_stair.loc[len(df_stair) - 6, "close"])
    for step_idx, k_pos in enumerate(range(len(df_stair) - 5, len(df_stair) - 1), start=1):
        sc = round_to_tick(base_st * (1.0 + 0.02 * step_idx))
        so = round_to_tick(sc * 0.996)
        sh = round_to_tick(sc * 1.003)
        sl = round_to_tick(so * 0.997)
        df_stair.loc[k_pos, ["open", "high", "low", "close", "volume", "amount"]] = [so, sh, sl, sc, 35_000.0, sc * 35_000.0]
    st_prev = float(df_stair.iloc[-2]["close"])
    st_o = round_to_tick(st_prev * 1.002)
    st_c = round_to_tick(st_prev * 1.022)
    st_h = round_to_tick(st_c * 1.004)
    st_l = round_to_tick(st_o * 0.997)
    df_stair.loc[df_stair.index[-1], ["open", "high", "low", "close", "volume", "amount"]] = [st_o, st_h, st_l, st_c, 280_000.0, st_c * 280_000.0]
    st_res = evaluate_track_a(compute_indicators(df_stair), sup_2d)
    assert st_res["passed"] is True, st_res["failed_reasons"]
    assert ((st_c - float(st_res["invalidation_raw"])) / st_c * 100.0) <= settings.track_a_max_risk_pct


def test_turnover_exception_and_top20_live_cutoff_alignment(tmp_path) -> None:
    from strategies.common_gate import evaluate_common_gate

    dates = _trading_dates(160, end="2026-11-27")
    idx_df = _make_index_df(dates, weak=False)
    sup_good = {
        "frgn_today": 10_000,
        "orgn_today": 15_000,
        "frgn_3d": 40_000,
        "orgn_3d": 30_000,
        "total_5d": 90_000,
        "pos_days_5d": 4,
        "intraday_pending": False,
    }
    now_aft = datetime(2026, 11, 27, 15, 45, tzinfo=KST)

    # 1) 시총 800억 · 거래대금 12억 -> 회전율 1.50% >= 1.2% & >= 8억 예외로 코스피 15억/코스닥 30억 미만도 통과
    df_small = _make_track_a_vcp_df(dates).copy()
    df_small.loc[len(df_small) - 1, "amount"] = 1_200_000_000.0
    gate_pass = evaluate_common_gate(
        df=compute_indicators(df_small),
        index_df=idx_df,
        trading_val=1_200_000_000.0,
        marcap_krw=80_000_000_000.0,
        now_kst=now_aft,
        min_trading_val_override=None,
        market="KOSPI",
    )
    assert gate_pass["passed"] is True
    assert gate_pass["metrics"]["turnover_override_used"] is True
    assert gate_pass["metrics"]["turn_mc_pct"] == 1.5

    # 2) 시총 2,000억 · 거래대금 12억 (회전율 0.60% < 1.2%) -> 차단
    gate_low_turn = evaluate_common_gate(
        df=compute_indicators(df_small),
        index_df=idx_df,
        trading_val=1_200_000_000.0,
        marcap_krw=200_000_000_000.0,
        now_kst=now_aft,
        min_trading_val_override=None,
        market="KOSPI",
    )
    assert gate_low_turn["passed"] is False

    # 3) 시총 400억 · 거래대금 6억 (회전율 1.5%여도 8억 하한 미달) -> 차단
    df_micro = df_small.copy()
    df_micro.loc[len(df_micro) - 1, "amount"] = 600_000_000.0
    gate_floor = evaluate_common_gate(
        df=compute_indicators(df_micro),
        index_df=idx_df,
        trading_val=600_000_000.0,
        marcap_krw=40_000_000_000.0,
        now_kst=now_aft,
        min_trading_val_override=None,
        market="KOSPI",
    )
    assert gate_floor["passed"] is False

    # run_scan 통합 검증 (소형주 고회전 통과 vs 대형 저회전 탈락)
    universe = [
        {
            "code": "200010",
            "name": "소형고회전",
            "market": "KOSPI",
            "marcap": 80_000_000_000,
            "trading_val": 1_200_000_000,
            "price": float(df_small.iloc[-1]["close"]),
            "chg_pct": 4.2,
        },
        {
            "code": "200020",
            "name": "중형저회전",
            "market": "KOSPI",
            "marcap": 200_000_000_000,
            "trading_val": 1_200_000_000,
            "price": float(df_small.iloc[-1]["close"]),
            "chg_pct": 4.2,
        },
        {
            "code": "200030",
            "name": "초소형하한미달",
            "market": "KOSPI",
            "marcap": 40_000_000_000,
            "trading_val": 600_000_000,
            "price": float(df_micro.iloc[-1]["close"]),
            "chg_pct": 4.2,
        },
    ]
    prov = MockProvider(
        universe=universe,
        ohlcv_map={"200010": df_small, "200020": df_small, "200030": df_micro},
        supply_map={"200010": sup_good, "200020": sup_good, "200030": sup_good},
        index_df=idx_df,
    )
    store = StorageRepo(data_dir=tmp_path)
    scan_res = run_scan(provider=prov, storage=store, now_kst=now_aft, send_notifications=False)
    captured_codes = {s["code"] for s in scan_res["signals"]}
    assert captured_codes == {"200010"}
    assert scan_res["signals"][0]["snapshot"]["turnover_override_used"] is True
    assert "시총회전율 1.5%" in format_signal_message(scan_res["signals"][0])

    # 4) TOP 20 역산이 실전 기준(KOSPI 15억)을 따라 18.3억 코스피 종목에 '거래대금 부족' 오진을 내지 않음
    df_top20 = df_small.copy()
    df_top20.loc[len(df_top20) - 4 : len(df_top20) - 2, "amount"] = 1_830_000_000.0
    prov_top = MockProvider(
        universe=[],
        ohlcv_map={"200999": df_top20},
        supply_map={"200999": {"frgn_today": -100, "orgn_today": -100, "frgn_3d": -100, "orgn_3d": -100, "total_5d": -200, "pos_days_5d": 0}},
        index_df=idx_df,
        top_gainers=[{"code": "200999", "name": "실전유동성일치", "market": "KOSPI", "chg_pct": 22.0, "trading_val": 1_830_000_000, "marcap": 500_000_000_000}],
    )
    top20_res = analyze_top20(provider=prov_top, storage=StorageRepo(data_dir=tmp_path / "t20"), as_of_date=dates[-1])
    diag_txt = top20_res["summary"]["misses"][0]["diagnosis"]
    assert "거래대금 부족" not in diag_txt


def test_ttm_squeeze_cvd_sr_flip_and_fib_pullback() -> None:
    from indicators.technicals import evaluate_squeeze_and_cvd
    from strategies.track_a_vcp import evaluate_track_a
    from strategies.track_b_pullback import evaluate_track_b
    from strategies.track_c_turnaround import evaluate_track_c

    dates = _trading_dates(160, end="2026-11-27")
    sup_good = {
        "frgn_today": 12_000,
        "orgn_today": 15_000,
        "frgn_3d": 35_000,
        "orgn_3d": 40_000,
        "total_5d": 95_000,
        "pos_days_5d": 4,
    }

    # 1) TTM Squeeze (BB<KC 응축 후 발사) + CVD Accumulation -> Track A 통과
    n = len(dates)
    rows_ttm = []
    for i, dt in enumerate(dates):
        if i < n - 25:
            c = 20_500.0 + (-250.0 if i % 2 == 0 else 250.0)
            o, h, l = c * 0.994, c * 1.018, c * 0.982
            v = 100_000.0
        elif i < n - 6:
            # 19일 종가 평탄(bb_width 극소), 일중 폭은 ~2.0%(KC폭 ~6.0% > BB폭 -> squeeze_on=True) & 고가 마감(CLV +)
            c = 20_720.0 + ((i - (n - 25)) * 2.0)
            o, h, l = 20_520.0, 20_840.0, 20_420.0
            v = 95_000.0
        elif i < n - 1:
            # 직전 5일: 거래량 고갈(40%) & 초타이트 수렴
            c = 20_740.0 + ((i - (n - 6)) * 4.0)
            o, h, l = c * 0.996, c * 1.001, c * 0.994
            v = 40_000.0
        else:
            # 발사 양봉(+10.0%): 2*bb_std가 1.5*atr20을 돌파해 curr_squeezed=False -> ttm_fired=True
            o, c, h, l, v = 20_760.0, 22_850.0, 22_900.0, 20_720.0, 300_000.0
        rows_ttm.append({"date": dt, "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v), "amount": float(c * v)})
    df_ttm = compute_indicators(pd.DataFrame(rows_ttm))
    sq_info = evaluate_squeeze_and_cvd(df_ttm)
    assert sq_info["was_squeezed"] is True
    assert sq_info["ttm_fired"] is True
    assert sq_info["cvd_absorption"] is True
    res_a = evaluate_track_a(df_ttm, sup_good)
    assert res_a["passed"] is True
    assert res_a["metrics"]["ttm_fired"] is True

    # 2) Track B S-R Flip (전고점 저항 돌파 -> 거래량 감소 리테스트 -> 양봉 재점화)
    rows_sr = []
    for i, dt in enumerate(dates):
        if i < n - 6:
            c = 10_000.0 + (20.0 if i % 2 == 0 else -20.0)
            o, h, l = c - 30.0, 10_200.0, 9_800.0
            v = 80_000.0
        elif i == n - 6 or i == n - 5:
            c = 10_120.0
            o, h, l = 10_020.0, 10_180.0, 9_980.0
            v = 75_000.0
        elif i == n - 4:
            # 1차 박스 상단(10,200) 돌파봉 (+3.2%, 대량 거래량 200k)
            o, c, h, l, v = 10_150.0, 10_450.0, 10_550.0, 10_100.0, 200_000.0
        elif i == n - 3:
            o, c, h, l, v = 10_400.0, 10_280.0, 10_420.0, 10_150.0, 60_000.0
        elif i == n - 2:
            o, c, h, l, v = 10_280.0, 10_180.0, 10_300.0, 10_100.0, 50_000.0
        else:
            o, c, h, l, v = 10_200.0, 10_580.0, 10_620.0, 10_180.0, 190_000.0
        rows_sr.append({"date": dt, "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v), "amount": float(c * v)})
    df_sr = compute_indicators(pd.DataFrame(rows_sr))
    res_b = evaluate_track_b(df_sr, sup_good)
    assert res_b["passed"] is True
    assert res_b["metrics"]["sub_mode"] == "SR_FLIP"

    # 3) Track C 심층 Fib (0.45~0.78) N자 눌림 반등
    rows_fib = []
    for i, dt in enumerate(dates):
        if i < n - 25:
            c = 20_000.0
            o, h, l, v = 19_950.0, 20_200.0, 19_800.0, 60_000.0
        elif i <= n - 12:
            # 1파 상승: 20,000 -> 26,000 (+30%, 거래량 폭발)
            step = (i - (n - 25)) / 13.0
            c = 20_000.0 + 6_000.0 * step
            o, h, l, v = c * 0.99, c * 1.01, c * 0.985, 240_000.0
        elif i <= n - 6:
            # 2파 심층 눌림(Fib ~0.64 부근까지 거래량 건조 조정)
            step = (i - (n - 11)) / 5.0
            c = 25_500.0 - 3_500.0 * step
            o, h, l, v = c * 1.008, c * 1.012, c * 0.992, 50_000.0
        elif i < n - 1:
            # 바닥 다지기(EMA12 수렴 -> PPO hist 바닥 반전 준비 & KDJ/RSI 과매도 유지)
            c = [22_050.0, 21_950.0, 22_000.0, 22_050.0][i - (n - 5)]
            o, h, l, v = c * 1.002, c * 1.005, c * 0.994, 45_000.0
        else:
            o, c, h, l, v = 22_050.0, 22_950.0, 23_050.0, 22_000.0, 140_000.0
        rows_fib.append({"date": dt, "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v), "amount": float(c * v)})
    df_fib = compute_indicators(pd.DataFrame(rows_fib))
    res_c = evaluate_track_c(df_fib, sup_good)
    assert res_c["passed"] is True
    assert res_c["metrics"]["sub_mode"] == "FIB_REBOUND"


def test_track_e_sfp_floor_reversal_and_rs_only_bypass(tmp_path) -> None:
    dates = _trading_dates(160, end="2026-11-27")
    n = len(dates)
    # 시장은 최근 30일간 +27% 강세 -> 개별 종목(Track E·A 모두)은 RS20 & RS60 열위(rs_only_failed=True)
    idx_df = _make_index_df(dates, weak=False).copy()
    ramp = np.linspace(2600.0, 3300.0, 30)
    idx_df.loc[n - 30 :, "close"] = ramp
    idx_df["chg_pct"] = (idx_df["close"].pct_change().fillna(0.0) * 100.0).round(2)

    rows_e = []
    for i, dt in enumerate(dates):
        if i == n - 35:
            # 전저점 바닥 29,000 형성
            o, c, h, l, v = 29_400.0, 29_100.0, 29_500.0, 29_000.0, 120_000.0
        elif i < n - 4:
            c = 29_700.0 + (150.0 if i % 3 == 0 else -100.0)
            o, h, l, v = c * 0.992, 30_350.0, 29_150.0, 85_000.0
        elif i in (n - 4, n - 3):
            c = 29_200.0 if i == n - 4 else 29_050.0
            o, h, l, v = c + 150.0, c + 650.0, c - 30.0, 75_000.0
        elif i == n - 2:
            # SFP 스윕: 29,000 전저점을 28,800(-0.69%) 이탈 후 50%+ 아래꼬리로 방어
            o, c, h, l, v = 29_100.0, 29_050.0, 29_200.0, 28_800.0, 110_000.0
        else:
            # 당일 반전: 29,050 -> 30,450 (+4.8%) 전저점·20MA 동시 탈환 & 블루스카이 (1R 5.89% <= 6.0%)
            o, c, h, l, v = 29_100.0, 30_450.0, 30_550.0, 29_050.0, 260_000.0
        rows_e.append({"date": dt, "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v), "amount": float(c * v)})
    df_e = pd.DataFrame(rows_e)

    # 같은 RS 열위 조건의 Track A 종목은 반드시 차단되어야 함(바닥 반전 Track E만 RS 예외 허용)
    df_a_lag = _make_track_a_vcp_df(dates).copy()
    sup_good = {"frgn_today": 15_000, "orgn_today": 20_000, "frgn_3d": 50_000, "orgn_3d": 45_000, "total_5d": 120_000, "pos_days_5d": 4}
    prov = MockProvider(
        universe=[
            {"code": "300010", "name": "스프링반전", "market": "KOSPI", "marcap": 300_000_000_000, "trading_val": float(df_e.iloc[-1]["amount"]), "price": float(df_e.iloc[-1]["close"]), "chg_pct": 4.8},
            {"code": "300020", "name": "상대강도탈락추세주", "market": "KOSPI", "marcap": 300_000_000_000, "trading_val": float(df_a_lag.iloc[-1]["amount"]), "price": float(df_a_lag.iloc[-1]["close"]), "chg_pct": 4.2},
        ],
        ohlcv_map={"300010": df_e, "300020": df_a_lag},
        supply_map={"300010": sup_good, "300020": sup_good},
        index_df=idx_df,
    )
    res = run_scan(provider=prov, storage=StorageRepo(data_dir=tmp_path), now_kst=datetime(2026, 11, 27, 15, 45, tzinfo=KST), send_notifications=False)
    tracks = {s["code"]: s["track"] for s in res["signals"]}
    assert tracks == {"300010": "TRACK_E_SFP"}


def test_weekly_mtf_and_intraday_confirmation_and_kis_pagination(tmp_path) -> None:
    from indicators.technicals import evaluate_weekly_mtf
    from providers.kis_provider import KISProvider

    dates = _trading_dates(160, end="2026-11-27")
    df_good = _make_track_a_vcp_df(dates)
    wk_ok = evaluate_weekly_mtf(compute_indicators(df_good), track="TRACK_A_VCP")
    assert wk_ok["allow"] is True

    # 주봉 피뢰침 설거지(최근 1주 대량 거래 + 윗꼬리 0.62+ 음봉 + 10주선 1.15x+) 차단 검증
    df_blow = df_good.copy()
    n = len(df_blow)
    # 2026-11-23(월) ~ 2026-11-27(금) 마지막 5거래일(1W 단일 주봉)에 대량 거래량 + 고가 피뢰침 후 주간 시가 하회 음봉 구성
    df_blow.loc[n - 5, ["open", "high", "low", "close", "volume"]] = [33_000.0, 34_000.0, 32_800.0, 33_800.0, 400_000.0]
    df_blow.loc[n - 4, ["open", "high", "low", "close", "volume"]] = [33_800.0, 38_000.0, 33_500.0, 37_000.0, 450_000.0]
    df_blow.loc[n - 3, ["open", "high", "low", "close", "volume"]] = [37_000.0, 42_000.0, 35_000.0, 35_500.0, 500_000.0]
    df_blow.loc[n - 2, ["open", "high", "low", "close", "volume"]] = [35_500.0, 35_800.0, 32_000.0, 32_500.0, 400_000.0]
    df_blow.loc[n - 1, ["open", "high", "low", "close", "volume"]] = [32_500.0, 32_600.0, 30_800.0, 31_000.0, 400_000.0]
    wk_block = evaluate_weekly_mtf(compute_indicators(df_blow), track="TRACK_A_VCP")
    assert wk_block["allow"] is False
    assert "주봉" in wk_block["block_reason"]

    # KISProvider FHKST03010200 1분봉 2페이지 커서 페이지네이션 검증
    kis = KISProvider()
    kis.app_key = "TEST_KEY"
    kis.app_secret = "TEST_SEC"
    calls: list[dict[str, Any]] = []

    def _fake_intraday_get(path, tr_id, params):
        calls.append({"path": path, "tr_id": tr_id, "params": dict(params)})
        h1 = params["FID_INPUT_HOUR_1"]
        if h1 == "153000":
            rows = []
            t_cur = datetime.strptime("153000", "%H%M%S")
            for k in range(30):
                rows.append({
                    "stck_cntg_hour": (t_cur - timedelta(minutes=k)).strftime("%H%M%S"),
                    "stck_prpr": str(31000 + (30 - k) * 10),
                    "stck_oprc": str(31000 + (29 - k) * 10),
                    "stck_hgpr": str(31050 + (30 - k) * 10),
                    "stck_lwpr": str(30980 + (29 - k) * 10),
                    "cntg_vol": "1000",
                })
            return {"rt_cd": "0", "output2": rows}
        rows2 = []
        t_cur = datetime.strptime(h1, "%H%M%S")
        for k in range(15):
            rows2.append({
                "stck_cntg_hour": (t_cur - timedelta(minutes=k)).strftime("%H%M%S"),
                "stck_prpr": str(30800 + (15 - k) * 5),
                "stck_oprc": str(30800 + (14 - k) * 5),
                "stck_hgpr": str(30820 + (15 - k) * 5),
                "stck_lwpr": str(30790 + (14 - k) * 5),
                "cntg_vol": "800",
            })
        return {"rt_cd": "0", "output2": rows2}

    kis._request_get = _fake_intraday_get  # type: ignore[method-assign]
    df_1m_kis = kis.get_intraday_ohlcv("005930", target_hhmmss="153000", max_pages=3)
    assert len(df_1m_kis) == 45
    assert calls[0]["tr_id"] == "FHKST03010200"
    assert calls[0]["params"]["FID_COND_MRKT_DIV_CODE"] == "J"
    assert calls[1]["params"]["FID_INPUT_HOUR_1"] == "150000"
    assert df_1m_kis["time"].is_monotonic_increasing

    # 장중 하위프레임 (VWAP+5m MSS 지지 통과 vs 장중 붕괴 차단) 스캔 검증
    class _IntradayMockProvider(MockProvider):
        def __init__(self, intraday_df: pd.DataFrame, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._intraday_df = intraday_df

        def get_intraday_ohlcv(self, code: str, target_hhmmss: str | None = None, max_pages: int = 3) -> pd.DataFrame:
            return self._intraday_df.copy()

    good_1m = pd.DataFrame([
        {
            "time": (datetime(2026, 11, 27, 14, 0) + timedelta(minutes=m)).strftime("%H%M%S"),
            "open": 31_000.0 + m * 15.0,
            "high": 31_040.0 + m * 15.0,
            "low": 30_990.0 + m * 15.0,
            "close": 31_020.0 + m * 15.0,
            "volume": 2000.0,
            "amount": (31_020.0 + m * 15.0) * 2000.0,
        }
        for m in range(45)
    ])
    bad_1m = pd.DataFrame([
        {
            "time": (datetime(2026, 11, 27, 14, 0) + timedelta(minutes=m)).strftime("%H%M%S"),
            "open": 34_000.0 if m < 10 else 33_500.0 - m * 80.0,
            "high": 34_200.0 if m < 10 else 33_600.0 - m * 70.0,
            "low": 33_800.0 if m < 10 else 33_300.0 - m * 85.0,
            "close": 34_100.0 if m < 10 else 33_400.0 - m * 80.0,
            "volume": 2500.0,
            "amount": 80_000_000.0,
        }
        for m in range(45)
    ])

    sup_good = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4}
    uni = [{"code": "400010", "name": "분봉검증주", "market": "KOSPI", "marcap": 500_000_000_000, "trading_val": float(df_good.iloc[-1]["amount"]), "price": float(df_good.iloc[-1]["close"]), "chg_pct": 4.2}]
    idx_df = _make_index_df(dates, weak=False)

    prov_ok_1m = _IntradayMockProvider(good_1m, universe=uni, ohlcv_map={"400010": df_good}, supply_map={"400010": sup_good}, index_df=idx_df)
    res_ok = run_scan(provider=prov_ok_1m, storage=StorageRepo(data_dir=tmp_path / "ok1m"), now_kst=datetime(2026, 11, 27, 14, 45, tzinfo=KST), send_notifications=False)
    assert len(res_ok["signals"]) == 1
    assert "VWAP지지" in res_ok["signals"][0]["snapshot"]["mtf_status"]
    assert "MTF 검증:" in format_signal_message(res_ok["signals"][0])

    prov_bad_1m = _IntradayMockProvider(bad_1m, universe=uni, ohlcv_map={"400010": df_good}, supply_map={"400010": sup_good}, index_df=idx_df)
    res_bad = run_scan(provider=prov_bad_1m, storage=StorageRepo(data_dir=tmp_path / "bad1m"), now_kst=datetime(2026, 11, 27, 14, 45, tzinfo=KST), send_notifications=False)
    assert len(res_bad["signals"]) == 0
    assert res_bad["stats"]["rr_rejected"] == 1
    assert "하위프레임 이탈" in res_bad["rr_rejections"][0]["reason"]
