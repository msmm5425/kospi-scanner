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


def test_scanner_tracks_cooldown_and_weak_regime(tmp_path) -> None:
    # 레거시 약세장 태깅 및 Track C 경로 검증을 위해 해당 테스트 범위에서만 임시 허용
    orig_block_weak = settings.block_weak_regime_entries
    orig_enable_c = settings.enable_track_c
    object.__setattr__(settings, "block_weak_regime_entries", False)
    object.__setattr__(settings, "enable_track_c", True)
    try:
        dates = _trading_dates(160, end="2026-11-20")
        df_a = _make_track_a_vcp_df(dates)
        df_b = _make_track_b_pullback_df(dates)
        df_c = _make_track_c_turnaround_df(dates)

        # Track C는 상단 공간 120일 고점(44,000원 vs ~29,400원 = +49%) 열려 있어 1:3 충분
        universe = [
            {"code": "100010", "name": "알파테스트", "marcap": 600_000_000_000, "trading_val": float(df_a.iloc[-1]["amount"]), "price": float(df_a.iloc[-1]["close"]), "chg_pct": 4.5},
            {"code": "100020", "name": "베타테스트", "marcap": 400_000_000_000, "trading_val": float(df_b.iloc[-1]["amount"]), "price": float(df_b.iloc[-1]["close"]), "chg_pct": 4.5},
            {"code": "100030", "name": "감마테스트", "marcap": 300_000_000_000, "trading_val": float(df_c.iloc[-1]["amount"]), "price": float(df_c.iloc[-1]["close"]), "chg_pct": 4.5},
        ]
        sup_good = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4, "intraday_pending": False}
        provider = MockProvider(
            universe=universe,
            ohlcv_map={"100010": df_a, "100020": df_b, "100030": df_c},
            supply_map={"100010": sup_good, "100020": sup_good, "100030": sup_good},
            index_df=_make_index_df(dates, weak=True),
        )

        store = StorageRepo(data_dir=tmp_path)
        now_intraday = datetime(2026, 11, 20, 14, 0, tzinfo=KST)
        res = run_scan(provider=provider, storage=store, now_kst=now_intraday, send_notifications=False)
        tracks_found = {s["code"]: s["track"] for s in res["signals"]}
        assert tracks_found["100010"] == "TRACK_A_VCP"
        assert tracks_found["100020"] == "TRACK_B_PULLBACK"
        assert tracks_found["100030"] == "TRACK_C_TURNAROUND"

        # 약세장 태깅 및 텔레그램 배너 검증
        sig_a = next(s for s in res["signals"] if s["code"] == "100010")
        assert sig_a["snapshot"]["market_regime"] == "WEAK"
        msg = format_signal_message(sig_a)
        assert "[지수 약세 주의]" in msg

        # 즉시 재스캔 시 5거래일 쿨다운 작동 확인
        res2 = run_scan(provider=provider, storage=store, now_kst=now_intraday, send_notifications=False)
        assert res2["stats"]["cooldown_skipped"] == 3
        assert res2["stats"]["matched_count"] == 0
    finally:
        object.__setattr__(settings, "block_weak_regime_entries", orig_block_weak)
        object.__setattr__(settings, "enable_track_c", orig_enable_c)


def test_premarket_aftermarket_regular_anchor_and_loop(tmp_path) -> None:
    from engines.scanner import run_loop_mode

    dates_t_minus_1 = _trading_dates(160, end="2026-11-26")
    df_a = _make_track_a_vcp_df(dates_t_minus_1)
    reg_close = float(df_a.iloc[-1]["close"])
    sup = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4, "intraday_pending": False}
    uni = [{"code": "100010", "name": "알파테스트", "marcap": 600_000_000_000, "trading_val": float(df_a.iloc[-1]["amount"]), "price": reg_close, "chg_pct": 4.2}]

    # 1. 프리장(08:20 KST): 장외 소폭 +1.0% 상승 시 정규장 종가 기준 타점으로 포착 + 별도 표기 확인
    p_pre = MockProvider(uni, {"100010": df_a}, {"100010": sup}, _make_index_df(dates_t_minus_1))
    p_pre.get_session_quote = lambda code, session="REGULAR": {
        "price": reg_close * 1.01,
        "chg_pct": 1.0,
        "trading_val": 5e8,
        "market_code": "UN",
    }
    store_pre = StorageRepo(data_dir=tmp_path / "pre")
    res_pre = run_scan(
        provider=p_pre,
        storage=store_pre,
        now_kst=datetime(2026, 11, 27, 8, 20, tzinfo=KST),
        send_notifications=False,
    )
    assert len(res_pre["signals"]) == 1
    sig_pre = res_pre["signals"][0]
    assert sig_pre["session"] == "PREMARKET"
    assert sig_pre["signal_date"] == "2026-11-27"
    assert sig_pre["entry_price"] == round_to_tick(reg_close)
    assert sig_pre["max_entry_price"] >= sig_pre["entry_price"]
    assert sig_pre["session_info"]["ext_market_code"] == "UN"
    msg_pre = format_signal_message(sig_pre)
    assert "프리장 포착" in msg_pre
    assert "정규장 유효 진입 구간" in msg_pre
    assert "장외 참고가(UN)" in msg_pre

    # 2. 프리장 과도 갭상승(+9.0% > max_entry_price 초과) 시 추격 차단 확인
    p_gap = MockProvider(uni, {"100010": df_a}, {"100010": sup}, _make_index_df(dates_t_minus_1))
    p_gap.get_session_quote = lambda code, session="REGULAR": {
        "price": reg_close * 1.09,
        "chg_pct": 9.0,
        "trading_val": 8e8,
        "market_code": "UN",
    }
    res_gap = run_scan(
        provider=p_gap,
        storage=StorageRepo(data_dir=tmp_path / "pre_gap"),
        now_kst=datetime(2026, 11, 27, 8, 25, tzinfo=KST),
        send_notifications=False,
    )
    assert len(res_gap["signals"]) == 0
    assert res_gap["stats"]["rr_rejected"] == 1

    # 3. 애프터장(18:10 KST): 당일 정규장 종가 기준 타점 + 애프터장 별도 표기 확인
    dates_today = _trading_dates(160, end="2026-11-27")
    df_today = _make_track_a_vcp_df(dates_today)
    reg_today_close = float(df_today.iloc[-1]["close"])
    uni_today = [{"code": "100010", "name": "알파테스트", "marcap": 600_000_000_000, "trading_val": float(df_today.iloc[-1]["amount"]), "price": reg_today_close, "chg_pct": 4.2}]
    p_aft = MockProvider(uni_today, {"100010": df_today}, {"100010": sup}, _make_index_df(dates_today))
    p_aft.get_session_quote = lambda code, session="REGULAR": {
        "price": reg_today_close * 1.005,
        "chg_pct": 0.5,
        "trading_val": 3e8,
        "market_code": "UN",
    }
    res_aft = run_scan(
        provider=p_aft,
        storage=StorageRepo(data_dir=tmp_path / "aft"),
        now_kst=datetime(2026, 11, 27, 18, 10, tzinfo=KST),
        send_notifications=False,
    )
    assert len(res_aft["signals"]) == 1
    assert res_aft["signals"][0]["session"] == "AFTERMARKET"
    assert res_aft["signals"][0]["entry_price"] == round_to_tick(reg_today_close)
    assert "애프터장 포착" in format_signal_message(res_aft["signals"][0])

    # 4. 연속 루프 모드(중복 방지 & 휴장일 조기 종료) 검증
    loop_store = StorageRepo(data_dir=tmp_path / "loop")
    p_aft.is_trading_day = lambda _d=None: True
    loop_res = run_loop_mode(
        provider=p_aft,
        storage=loop_store,
        interval_sec=0,
        max_minutes=1,
        end_kst="23:59",
        send_notifications=False,
        force=True,
        max_iterations=2,
    )
    assert loop_res["cycles"] == 2
    assert loop_res["total_new_signals"] == 1
    assert loop_res["skipped_holiday"] is False

    p_aft.is_trading_day = lambda _d=None: False
    hol_res = run_loop_mode(
        provider=p_aft,
        storage=loop_store,
        interval_sec=0,
        max_minutes=1,
        send_notifications=False,
        force=False,
    )
    assert hol_res["skipped_holiday"] is True
    assert hol_res["cycles"] == 0


def test_closing_briefing_validation_and_ranking(tmp_path) -> None:
    from engines.closing_picker import build_and_send_closing_briefing
    from notify.telegram_bot import format_closing_briefing_message

    dates = _trading_dates(160, end="2026-11-27")
    df_good = _make_track_a_vcp_df(dates)
    good_close = float(df_good.iloc[-1]["close"])

    # 장중 포착됐지만 15:00에 긴 윗꼬리 음봉으로 꺾인 종목 생성
    df_faded = _make_track_a_vcp_df(dates)
    prev_c = float(df_faded.iloc[-2]["close"])
    df_faded.loc[df_faded.index[-1], "open"] = prev_c * 1.02
    df_faded.loc[df_faded.index[-1], "high"] = prev_c * 1.08
    df_faded.loc[df_faded.index[-1], "close"] = prev_c * 0.995
    df_faded.loc[df_faded.index[-1], "low"] = prev_c * 0.99

    sup = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4, "intraday_pending": False}
    provider = MockProvider(
        universe=[],
        ohlcv_map={"100010": df_good, "100020": df_faded},
        supply_map={"100010": sup, "100020": sup},
        index_df=_make_index_df(dates, weak=False),
    )

    store = StorageRepo(data_dir=tmp_path)
    store.upsert_signal(
        {
            "signal_id": "20261127_100010_A",
            "signal_date": "2026-11-27",
            "origin": "LIVE",
            "code": "100010",
            "name": "종가안착주",
            "track": "TRACK_A_VCP",
            "track_label": "Track A (VCP 타이트 돌파)",
            "entry_price": round_to_tick(good_close),
            "max_entry_price": round_to_tick(good_close * 1.03),
            "rr_geometry": {
                "invalidation_ref_price": round_to_tick(good_close * 0.955, "down"),
                "risk_pct": 4.5,
                "nearest_resistance_price": None,
                "clear_upside_pct": 30.0,
                "projected_rr": 6.67,
                "is_blue_sky": True,
                "max_entry_price": round_to_tick(good_close * 1.03),
            },
            "snapshot": {"marcap_uk": 6000, "upper_wick_ratio": 0.1, "market_regime": "NORMAL"},
            "tracking": {"status": "ACTIVE", "days_elapsed": 0, "mfe_pct": 0.0, "mae_pct": 0.0, "max_r_multiple": 0.0, "hit_10pct": False, "hit_20pct": False, "hit_30pct": False, "hit_3r": False, "closes": {}},
            "error_tags": [],
        }
    )
    store.upsert_signal(
        {
            "signal_id": "20261127_100020_B",
            "signal_date": "2026-11-27",
            "origin": "LIVE",
            "code": "100020",
            "name": "윗꼬리꺾임주",
            "track": "TRACK_B_PULLBACK",
            "track_label": "Track B (기준봉 눌림목 재점화)",
            "entry_price": round_to_tick(prev_c * 1.04),
            "max_entry_price": round_to_tick(prev_c * 1.07),
            "rr_geometry": {
                "invalidation_ref_price": round_to_tick(prev_c * 0.99, "down"),
                "risk_pct": 4.8,
                "nearest_resistance_price": None,
                "clear_upside_pct": 30.0,
                "projected_rr": 6.25,
                "is_blue_sky": True,
                "max_entry_price": round_to_tick(prev_c * 1.07),
            },
            "snapshot": {"marcap_uk": 4000, "upper_wick_ratio": 0.1, "market_regime": "NORMAL"},
            "tracking": {"status": "ACTIVE", "days_elapsed": 0, "mfe_pct": 0.0, "mae_pct": 0.0, "max_r_multiple": 0.0, "hit_10pct": False, "hit_20pct": False, "hit_30pct": False, "hit_3r": False, "closes": {}},
            "error_tags": [],
        }
    )

    brief = build_and_send_closing_briefing(
        provider=provider,
        storage=store,
        now_kst=datetime(2026, 11, 27, 15, 2, tzinfo=KST),
        send_notifications=False,
    )
    assert brief["already_sent"] is False
    assert len(brief["qualified"]) == 1
    assert brief["qualified"][0]["code"] == "100010"
    assert len(brief["invalidated"]) == 1
    assert brief["invalidated"][0]["code"] == "100020"

    msg = format_closing_briefing_message(brief)
    assert "15:00 장 마감 매수 최종 브리핑" in msg
    assert "종가안착주" in msg
    assert "윗꼬리꺾임주" in msg

    # 동일 날짜 재호출 시 중복 발송 방지 확인
    brief2 = build_and_send_closing_briefing(
        provider=provider,
        storage=store,
        now_kst=datetime(2026, 11, 27, 15, 6, tzinfo=KST),
        send_notifications=False,
    )
    assert brief2["already_sent"] is True


def test_parallel_scanner_early_safety_filter_and_kis_thread_safety(monkeypatch) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime
    from types import SimpleNamespace

    import providers.kis_provider as kis_mod
    from config.settings import KST, settings
    from engines.scanner import run_scan
    from providers.kis_provider import KISProvider

    kis = KISProvider(as_of_date="2026-11-27")
    kis.app_key = "k"
    kis.app_secret = "s"
    barrier = threading.Barrier(2)

    def _grab_session(_idx: int) -> int:
        barrier.wait(timeout=5.0)
        return id(kis._session)

    with ThreadPoolExecutor(max_workers=2) as pool:
        sess_ids = list(pool.map(_grab_session, range(2)))
    assert len(set(sess_ids)) == 2

    calls = {"n": 0}

    class _FakeHttp:
        def get(self, *_args, **_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return SimpleNamespace(status_code=200, json=lambda: {"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "rate"})
            return SimpleNamespace(status_code=200, json=lambda: {"rt_cd": "0", "output": {"ok": 1}})

    monkeypatch.setattr(kis_mod.time, "sleep", lambda _s: None)
    kis._ensure_token = lambda force_refresh=False: "dummy"  # type: ignore[method-assign]
    kis._session = _FakeHttp()
    before_iv = kis._min_interval_sec
    res = kis._request_get("/uapi/test", "TESTTR", {})
    assert res["output"]["ok"] == 1
    assert kis._min_interval_sec > before_iv

    dates = _trading_dates(160, end="2026-11-27")
    df_a = _make_track_a_vcp_df(dates)
    close_p = float(df_a.iloc[-1]["close"])
    tval = float(df_a.iloc[-1]["amount"])
    sup_good = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4, "intraday_pending": False}

    provider = MockProvider(
        universe=[
            {"code": "100001", "name": "통과후보", "marcap": 600_000_000_000, "trading_val": tval, "price": close_p, "chg_pct": 4.2},
            {"code": "100002", "name": "안전수치탈락", "marcap": 600_000_000_000, "trading_val": tval, "price": close_p, "chg_pct": 4.2},
            {"code": "100003", "name": "사전탈락등락", "marcap": 600_000_000_000, "trading_val": tval, "price": close_p, "chg_pct": -2.5},
        ],
        ohlcv_map={"100001": df_a, "100002": df_a},
        supply_map={"100001": sup_good, "100002": sup_good},
        index_df=_make_index_df(dates, weak=False),
    )
    provider.provider_name = "kis"
    rec_lock = threading.Lock()
    safety_calls: list[str] = []
    ohlcv_calls: list[str] = []
    orig_ohlcv = provider.get_daily_ohlcv

    def _safety(code: str) -> dict[str, Any]:
        with rec_lock:
            safety_calls.append(code)
        chg = 0.4 if code == "100002" else 4.2
        return {"is_safe": True, "reject_reason": "", "price": close_p, "chg_pct": chg, "trading_val": tval}

    def _ohlcv(code: str, bars: int = 150, end_date: str | None = None):
        with rec_lock:
            ohlcv_calls.append(code)
        return orig_ohlcv(code, bars=bars, end_date=end_date)

    provider.get_safety_status = _safety  # type: ignore[method-assign]
    provider.get_daily_ohlcv = _ohlcv  # type: ignore[method-assign]

    class _FakeStorage:
        def load_learning_profile(self) -> dict[str, Any]:
            return {"adaptive_params": {}, "promoted_track_d_patterns": []}

        def is_in_cooldown(self, **_kwargs) -> tuple[bool, str]:
            return False, ""

    scan_res = run_scan(
        provider=provider,
        storage=_FakeStorage(),  # type: ignore[arg-type]
        now_kst=datetime(2026, 11, 27, 18, 0, tzinfo=KST),
        dry_run=True,
        send_notifications=False,
        session_override="AFTERMARKET",
    )
    assert scan_res["stats"]["pre_filtered_out"] == 1
    assert scan_res["stats"]["gate_rejected"] == 1
    assert scan_res["stats"]["matched_count"] == 1
    assert scan_res["signals"][0]["code"] == "100001"
    assert "100003" not in safety_calls
    assert "100002" in safety_calls
    assert "100002" not in ohlcv_calls
    assert "100001" in ohlcv_calls


def test_kosdaq_dual_market_universe_index_and_liquidity_cutoffs(tmp_path) -> None:
    from notify.telegram_bot import format_scan_diagnostic_summary
    from providers.kis_provider import KISProvider
    from providers.naver_fallback import fetch_naver_index_ohlcv, fetch_naver_market_universe

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any = None, content: bytes = b""):
            self.status_code = status_code
            self._payload = payload
            self.content = content

        def json(self) -> Any:
            return self._payload

    class _FakeSess:
        def get(self, url: str, headers=None, timeout: float = 10.0):
            if "marketValue/KOSDAQ" in url:
                return _FakeResp(
                    200,
                    {
                        "stocks": [
                            {
                                "itemCode": "247540",
                                "stockName": "에코프로비엠",
                                "stockEndType": "stock",
                                "closePriceRaw": "150000",
                                "fluctuationsRatio": "4.2",
                                "accumulatedTradingVolumeRaw": "300000",
                                "accumulatedTradingValueRaw": "45000000000",
                                "marketValueRaw": "2400000000000",  # 2.4조 (KOSDAQ 1,000억~3조 범위)
                            },
                            {
                                "itemCode": "999990",
                                "stockName": "소형코스닥",
                                "stockEndType": "stock",
                                "closePriceRaw": "5000",
                                "fluctuationsRatio": "5.0",
                                "accumulatedTradingVolumeRaw": "400000",
                                "accumulatedTradingValueRaw": "2000000000",
                                "marketValueRaw": "70000000000",  # 700억 < KOSDAQ 하한 1,000억 제외
                            },
                        ]
                    },
                )
            if "sise.nhn?symbol=KOSDAQ" in url:
                xml = """<?xml version="1.0" encoding="EUC-KR"?>
                <protocol><chartdata symbol="KOSDAQ">
                  <item data="20261126|690.0|695.0|685.0|690.0|100000" />
                  <item data="20261127|692.0|710.0|690.0|708.99|120000" />
                </chartdata></protocol>"""
                return _FakeResp(200, content=xml.encode("euc-kr"))
            return _FakeResp(404, {})

    kq_uni = fetch_naver_market_universe(market="KOSDAQ", session=_FakeSess())
    assert len(kq_uni) == 1
    assert kq_uni[0]["code"] == "247540"
    assert kq_uni[0]["market"] == "KOSDAQ"

    kq_idx = fetch_naver_index_ohlcv(bars=5, market="KOSDAQ", session=_FakeSess())
    assert len(kq_idx) == 2
    assert float(kq_idx.iloc[-1]["close"]) == 708.99

    # KISProvider.get_index_ohlcv: KOSPI('0001') vs KOSDAQ('1001') 분기 확인
    seen_iscd: list[str] = []
    kis = KISProvider()
    kis.app_key = "k"
    kis.app_secret = "s"

    def _fake_get(path: str, tr_id: str, params: dict[str, Any]) -> dict[str, Any]:
        iscd = str(params.get("FID_INPUT_ISCD"))
        end_ymd = str(params.get("FID_INPUT_DATE_2") or "99999999")
        seen_iscd.append(iscd)
        rows = [
            {"stck_bsop_date": "20261127", "bstp_nmix_prpr": "708.99" if iscd == "1001" else "4915.00"},
            {"stck_bsop_date": "20261126", "bstp_nmix_prpr": "690.00" if iscd == "1001" else "4711.00"},
        ]
        filtered = [r for r in rows if r["stck_bsop_date"] <= end_ymd]
        return {"rt_cd": "0", "output2": filtered}

    kis._request_get = _fake_get  # type: ignore[method-assign]
    assert float(kis.get_index_ohlcv(bars=5, market="KOSDAQ").iloc[-1]["close"]) == 708.99
    assert float(kis.get_index_ohlcv(bars=5, market="KOSPI").iloc[-1]["close"]) == 4915.0
    assert seen_iscd[0] == "1001" and "0001" in seen_iscd and set(seen_iscd) == {"1001", "0001"}

    # run_scan에서 KOSDAQ 종목은 거래대금 30억 기준(20억 탈락) 및 KOSDAQ 지수 약세 별도 반영 검증
    dates = _trading_dates(160, end="2026-11-27")
    df_pass = _make_track_a_vcp_df(dates)
    df_low_tv = _make_track_a_vcp_df(dates)
    df_low_tv.loc[df_low_tv.index[-1], "amount"] = 2_000_000_000.0  # 20억 (KOSDAQ 30억 미달)
    sup_good = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4, "intraday_pending": False}
    p_dual = MockProvider(
        universe=[
            {"code": "247540", "name": "코스닥주도주", "market": "KOSDAQ", "marcap": 2_000_000_000_000, "trading_val": float(df_pass.iloc[-1]["amount"]), "price": float(df_pass.iloc[-1]["close"]), "chg_pct": 4.2},
            {"code": "247550", "name": "코스닥유동성미달", "market": "KOSDAQ", "marcap": 200_000_000_000, "trading_val": 2_000_000_000.0, "price": float(df_low_tv.iloc[-1]["close"]), "chg_pct": 4.2},
        ],
        ohlcv_map={"247540": df_pass, "247550": df_low_tv},
        supply_map={"247540": sup_good, "247550": sup_good},
        index_df=_make_index_df(dates, weak=False),       # KOSPI 정상
        kosdaq_index_df=_make_index_df(dates, weak=True), # KOSDAQ 약세
    )
    orig_block_weak = settings.block_weak_regime_entries
    object.__setattr__(settings, "block_weak_regime_entries", False)
    try:
        res = run_scan(
            provider=p_dual,
            storage=StorageRepo(data_dir=tmp_path),
            now_kst=datetime(2026, 11, 27, 15, 35, tzinfo=KST),
            dry_run=True,
            send_notifications=False,
        )
    finally:
        object.__setattr__(settings, "block_weak_regime_entries", orig_block_weak)
    assert res["stats"]["pre_filtered_out"] == 1
    assert res["stats"]["matched_count"] == 1
    sig = res["signals"][0]
    assert sig["market"] == "KOSDAQ"
    assert sig["snapshot"]["market_regime"] == "WEAK"  # KOSDAQ 지수 약세 반영 확인
    summary_txt = format_scan_diagnostic_summary(res)
    assert "KOSPI·KOSDAQ 차트 매수픽 점검" in summary_txt
    assert "[KOSDAQ]" in summary_txt


def test_signal_quality_grade_tp_guide_and_track_d_dual_weak_filter(tmp_path) -> None:
    # 1) 텔레그램 메시지 품질 뱃지(A급 vs 경계) 및 1~3단계 참고 분할TP 표기 검증
    sig_a = {
        "name": "한국정보인증",
        "code": "053300",
        "market": "KOSDAQ",
        "session": "REGULAR",
        "track": "TRACK_D_DYNAMIC_DNA",
        "track_label": "Track D (GAP_BREAKAWAY · 자동DNA)",
        "entry_price": 6340,
        "max_entry_price": 6400,
        "rr_geometry": {
            "invalidation_ref_price": 5990,
            "risk_pct": 5.52,
            "nearest_resistance_price": None,
            "clear_upside_pct": 30.0,
            "projected_rr": 5.43,
            "is_blue_sky": True,
            "max_entry_price": 6400,
        },
        "snapshot": {
            "market": "KOSDAQ",
            "chg_pct": 7.64,
            "marcap_uk": 2385.8,
            "turn_mc_pct": 1.85,
            "atr14_pct": 4.84,
            "rs_20d_diff": 17.38,
            "vol_ratio_20d": 186.9,
            "ppo_1d": 4.24,
            "ppo_1w": 1.26,
            "mtf_status": "1W PPO·10MA강세 | VWAP지지·5m MSS",
            "frgn_3d": -82683,
            "orgn_3d": 5011,
            "obv_trend": "우상향",
            "market_regime": "NORMAL",
        },
    }
    msg_a = format_signal_message(sig_a)
    assert "⭐ [품질 A급 · 주도추세]" in msg_a
    assert "참고 분할TP: TP1 6,850원(+8%, 트레일링 -6% 개시) / TP2 7,390원(3R) ~ 7,610원(+20%) / 상단 8,240원(+30%)" in msg_a

    sig_weak = {
        "name": "한전산업",
        "code": "130660",
        "market": "KOSPI",
        "session": "REGULAR",
        "track": "TRACK_D_DYNAMIC_DNA",
        "track_label": "Track D (GAP_BREAKAWAY · 자동DNA)",
        "entry_price": 10130,
        "max_entry_price": 10220,
        "rr_geometry": {
            "invalidation_ref_price": 9560,
            "risk_pct": 5.63,
            "nearest_resistance_price": 12430,
            "clear_upside_pct": 22.7,
            "projected_rr": 4.03,
            "is_blue_sky": False,
            "max_entry_price": 10220,
        },
        "snapshot": {
            "market": "KOSPI",
            "chg_pct": 5.85,
            "marcap_uk": 3260.0,
            "turn_mc_pct": 0.46,
            "atr14_pct": 3.57,
            "rs_20d_diff": 0.55,
            "vol_ratio_20d": 180.6,
            "ppo_1d": -2.23,
            "ppo_1w": -13.03,
            "mtf_status": "1W 10MA지지 | VWAP지지·5m MSS",
            "frgn_3d": 4617,
            "orgn_3d": -5742,
            "obv_trend": "우상향",
            "market_regime": "NORMAL",
        },
    }
    msg_w = format_signal_message(sig_weak)
    assert "⚠️ [경계/관망]" in msg_w
    assert "참고 분할TP: TP1 10,940원(+8%, 트레일링 -6% 개시) / TP2 11,840원(3R, +16.9%) / 저항 12,430원(+22.7%)" in msg_w

    # 2) Track D 이중 약체(일봉 PPO < 0 & 시총회전율 < 0.8%) 실시간 스캔 차단 검증
    dates = _trading_dates(160, end="2026-12-03")
    n = len(dates)
    rows_dw = []
    for i, dt in enumerate(dates):
        if i < n - 40:
            c = 9_600.0
            o, h, l, v = 9_560.0, 9_680.0, 9_500.0, 75_000.0
        elif i < n - 24:
            # 1파 상승(9,600 -> 11,800, 일반 거래량 -> 장기 매물대 비생성 & EMA26 상승 + RS60 양수 확보)
            step = i - (n - 40)
            c = 9_600.0 + (step * 140.0)
            o, h, l, v = c - 40.0, c + 60.0, c - 60.0, 85_000.0
        elif i < n - 12:
            # 하락 조정(11,800 -> 9,800 -> 일봉 PPO 음수 유도)
            step = i - (n - 24)
            c = 11_700.0 - (step * 160.0)
            o, h, l, v = c + 80.0, c + 110.0, c - 60.0, 70_000.0
        elif i < n - 1:
            # 횡보 바닥(이평 역배열 + PPO < 0, ATR14 >= 3.0%)
            c = 9_800.0 + (20.0 if i % 2 == 0 else -20.0)
            o, h, l, v = c - 20.0, c + 170.0, c - 170.0, 65_000.0
        else:
            # GAP_BREAKAWAY 충족 반등이지만 거래대금 16억 / 시총 4,000억(회전율 0.40% < 0.8%) & ppo_1d < 0
            prev_c = rows_dw[-1]["close"]
            o, c, h, l, v = prev_c * 1.03, prev_c * 1.07, prev_c * 1.072, prev_c * 1.028, 160_000.0
        rows_dw.append({"date": dt, "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v), "amount": 1_600_000_000.0 if i == n - 1 else float(c * v)})
    df_dw = pd.DataFrame(rows_dw)
    assert float(compute_indicators(df_dw)["ppo"].iloc[-1]) < 0.0

    # pos_days_5d=1 로 Track C 차단, GAP_BREAKAWAY(Track D)로 라우팅
    sup = {"frgn_today": 10_000, "orgn_today": 12_000, "frgn_3d": 25_000, "orgn_3d": 25_000, "total_5d": 50_000, "pos_days_5d": 1, "orgn_series": [5000] * 5}
    store = StorageRepo(data_dir=tmp_path)
    lp = store.load_learning_profile()
    lp["promoted_track_d_patterns"] = ["GAP_BREAKAWAY"]
    store.save_learning_profile(lp)

    idx_df = _make_index_df(dates, weak=False)
    # 2-a) 회전율 0.40% (<0.8%) + ppo_1d < 0 -> 차단
    prov_block = MockProvider(
        universe=[{"code": "600010", "name": "약체D주", "market": "KOSPI", "marcap": 400_000_000_000, "trading_val": 1_600_000_000.0, "price": float(df_dw.iloc[-1]["close"]), "chg_pct": 7.0}],
        ohlcv_map={"600010": df_dw},
        supply_map={"600010": sup},
        index_df=idx_df,
    )
    res_block = run_scan(provider=prov_block, storage=store, now_kst=datetime(2026, 12, 3, 14, 0, tzinfo=KST), send_notifications=False)
    assert len(res_block["signals"]) == 0
    assert any("이중 약체" in r for nm in res_block["near_misses"] for r in (nm.get("reasons") or []))

    # 2-b) 같은 차트여도 거래대금 40억 / 시총 4,000억 (회전율 1.0% >= 0.8%)이면 통과 (지나친 포착 감소 방지)
    df_dw_hi = df_dw.copy()
    df_dw_hi.loc[n - 1, "amount"] = 4_000_000_000.0
    store2 = StorageRepo(data_dir=tmp_path / "p2")
    store2.save_learning_profile(lp)
    prov_pass = MockProvider(
        universe=[{"code": "600020", "name": "고회전D주", "market": "KOSPI", "marcap": 400_000_000_000, "trading_val": 4_000_000_000.0, "price": float(df_dw_hi.iloc[-1]["close"]), "chg_pct": 7.0}],
        ohlcv_map={"600020": df_dw_hi},
        supply_map={"600020": sup},
        index_df=idx_df,
    )
    res_pass = run_scan(provider=prov_pass, storage=store2, now_kst=datetime(2026, 12, 3, 14, 0, tzinfo=KST), send_notifications=False)
    assert len(res_pass["signals"]) == 1


def test_bybit_grade_7_upgrades_trailing_autopsy_orderflow_and_tier2(tmp_path) -> None:
    """바이비트 최종 업그레이드 이식 7종(#1~#7) 통합 교차검증."""
    from engines.auto_learner import run_auto_learning
    from engines.position_tracker import evaluate_active_position, track_active_positions
    from indicators.orderflow_shield import evaluate_krx_orderflow_shield
    from indicators.technicals import (
        compute_flat_bar_pct,
        evaluate_intraday_confirmation,
        evaluate_stealth_accumulation,
        evaluate_true_box_breakout,
    )
    from notify.telegram_bot import format_position_event_message
    from strategies.common_gate import evaluate_common_gate
    from strategies.track_b_pullback import evaluate_track_b
    from strategies.track_c_turnaround import evaluate_track_c
    from strategies.track_d_learned import evaluate_track_d

    # --- #1) 100% 전량 트레일링 스탑 추적기 (확정 5m 워터마크 · Zero-Lookahead · SL · 고수익 경보) ---
    base_sig = {
        "signal_id": "20261210_053300_D",
        "signal_date": "2026-12-10",
        "origin": "LIVE",
        "market": "KOSDAQ",
        "code": "053300",
        "name": "트레일링테스트",
        "track": "TRACK_D_DYNAMIC_DNA",
        "entry_price": 10_000,
        "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0},
        "snapshot": {"market": "KOSDAQ", "atr14_pct": 4.0, "market_regime": "NORMAL"},
        "tracking": {"status": "ACTIVE", "mfe_pct": 0.0, "mae_pct": 0.0, "max_r_multiple": 0.0},
        "error_tags": [],
    }
    # 1-a) 확정 5분봉 2구간(10개 1분봉): TP1(+10% 이상 -> 11,500) 돌파 -> 100% 트레일링 가동 -> 이후 13,000 고점 갱신 -> 11,600 이탈 청산
    bars_trail = []
    # 09:00~09:04: 11,500 도달(TP1 발동, trail_stop ~ 10,350)
    for m in range(5):
        bars_trail.append({"time": f"09{m:02d}00", "open": 10_200, "high": 11_500, "low": 10_150, "close": 11_400, "volume": 1000})
    # 09:05~09:09: 13,000 고점 갱신(callback 10% -> trail_stop = 11,700)
    for m in range(5, 10):
        bars_trail.append({"time": f"09{m:02d}00", "open": 11_450, "high": 13_000, "low": 11_400, "close": 12_900, "volume": 1200})
    # 09:10~09:14: 11,600 하락 마감 -> trail_stop(11,700) 이탈 청산
    for m in range(10, 15):
        bars_trail.append({"time": f"09{m:02d}00", "open": 12_800, "high": 12_850, "low": 11_550, "close": 11_600, "volume": 1500})
    res_tr = evaluate_active_position(
        signal=base_sig,
        safety={"price": 11_600, "open": 10_200, "high": 13_000, "low": 10_150},
        df_1m=pd.DataFrame(bars_trail),
        now_kst=datetime(2026, 12, 11, 15, 35, tzinfo=KST),
    )
    assert res_tr["changed"] is True
    tr_out = res_tr["signal"]["tracking"]
    assert tr_out["trailing_armed"] is True
    assert tr_out["close_type"] == "TRAILING_100_PROFIT"
    assert tr_out["status"] == "COMPLETED"
    assert tr_out["early_completed"] is True
    assert tr_out["realized_pct"] > 10.0
    ev_types = [e["event_type"] for e in res_tr["events"]]
    assert "TP1_TRAILING_ARMED" in ev_types and "TRAILING_100_EXIT" in ev_types
    msg_exit = format_position_event_message(res_tr["signal"], res_tr["events"][-1])
    assert "100% 트레일링 수익 확정" in msg_exit

    # 1-b) Zero-Lookahead: 이미 10,500 방어선 가동 중 시초 10,400 이탈 후 12,000 스파이크 -> 즉시 10,400 청산(방어선 사후 상향 금지)
    armed_sig = dict(base_sig)
    armed_sig["tracking"] = {
        "status": "ACTIVE",
        "trailing_armed": True,
        "tp1_alerted": True,
        "trail_confirmed_high": 11_700,
        "trail_stop_price": 10_500,
        "mfe_pct": 17.0,
        "mae_pct": 0.0,
        "max_r_multiple": 3.4,
    }
    bars_gap = [{"time": f"09{m:02d}00", "open": 10_400, "high": 12_000, "low": 10_350, "close": 11_900, "volume": 1000} for m in range(5)]
    res_zl = evaluate_active_position(
        signal=armed_sig,
        safety={"price": 11_900, "open": 10_400, "high": 12_000, "low": 10_350},
        df_1m=pd.DataFrame(bars_gap),
        now_kst=datetime(2026, 12, 11, 15, 35, tzinfo=KST),
    )
    assert res_zl["signal"]["tracking"]["status"] == "COMPLETED"
    assert res_zl["signal"]["tracking"]["exit_price"] == 10_400

    # 1-c) 고수익권(+25%) 매도압력 참고 경보 (ALERT_ONLY: 트레일링 방어선 유지 + 1일 1회)
    hi_sig = dict(base_sig)
    hi_sig["tracking"] = {
        "status": "ACTIVE",
        "trailing_armed": True,
        "tp1_alerted": True,
        "trail_confirmed_high": 12_800,
        "trail_stop_price": 11_500,
        "mfe_pct": 28.0,
        "mae_pct": 0.0,
        "max_r_multiple": 5.6,
    }
    bars_sell = []
    for m in range(15):
        bars_sell.append({"time": f"10{m:02d}00", "open": 12_700, "high": 12_800, "low": 12_550, "close": 12_650, "volume": 1000})
    for m in range(15, 30):
        bars_sell.append({"time": f"10{m:02d}00", "open": 12_600, "high": 12_620, "low": 12_300, "close": 12_350, "volume": 1800})
    res_alert = evaluate_active_position(
        signal=hi_sig,
        safety={"price": 12_350, "open": 12_700, "high": 12_800, "low": 12_300, "exec_strength": 76.0, "program_net_qty": -15000},
        df_1m=pd.DataFrame(bars_sell),
        now_kst=datetime(2026, 12, 11, 15, 35, tzinfo=KST),
    )
    assert res_alert["signal"]["tracking"]["status"] == "ACTIVE"
    assert res_alert["signal"]["tracking"]["trail_stop_price"] == 11_500
    assert any(e["event_type"] == "ORDERFLOW_PROFIT_ALERT" for e in res_alert["events"])
    # 같은 날 재실행 시 중복 경보 미발생
    res_alert2 = evaluate_active_position(
        signal=res_alert["signal"],
        safety={"price": 12_350, "open": 12_700, "high": 12_800, "low": 12_300, "exec_strength": 76.0, "program_net_qty": -15000},
        df_1m=pd.DataFrame(bars_sell),
        now_kst=datetime(2026, 12, 11, 15, 40, tzinfo=KST),
    )
    assert not any(e["event_type"] == "ORDERFLOW_PROFIT_ALERT" for e in res_alert2["events"])

    # --- #2) 손절 D+3 사후 부검(TOXIC_BREAKOUT vs EARLY_ENTRY) & 조기 완료 + 부검 가중 베이지안 학습 ---
    dates_au = _trading_dates(30, end="2026-12-16")
    sig_dt_au = dates_au[-5]  # D+4 경과 (기존 D+10 미만이어도 D+1 손절 + D+3 부검으로 즉시 완료!)
    store_au = StorageRepo(data_dir=tmp_path / "autopsy")
    for cid, nm in (("910010", "가짜돌파주"), ("910020", "조기진입주")):
        store_au.upsert_signal(
            {
                "signal_id": f"{sig_dt_au.replace('-', '')}_{cid}_D",
                "signal_date": sig_dt_au,
                "origin": "LIVE",
                "market": "KOSPI",
                "code": cid,
                "name": nm,
                "track": "TRACK_D_DYNAMIC_DNA",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0},
                "snapshot": {"upper_wick_ratio": 0.12, "market_regime": "NORMAL"},
                "tracking": {"status": "ACTIVE"},
                "error_tags": [],
            }
        )
    rows_toxic, rows_early = [], []
    for dt in dates_au:
        if dt <= sig_dt_au:
            rows_toxic.append({"date": dt, "open": 9_900, "high": 10_050, "low": 9_850, "close": 10_000, "volume": 100_000, "amount": 1e9})
            rows_early.append({"date": dt, "open": 9_900, "high": 10_050, "low": 9_850, "close": 10_000, "volume": 100_000, "amount": 1e9})
        elif dt == dates_au[-4]:
            # D+1: 둘 다 9,500 손절선 이탈
            rows_toxic.append({"date": dt, "open": 9_700, "high": 9_800, "low": 9_300, "close": 9_400, "volume": 150_000, "amount": 1.4e9})
            rows_early.append({"date": dt, "open": 9_700, "high": 9_800, "low": 9_300, "close": 9_400, "volume": 150_000, "amount": 1.4e9})
        else:
            # D+2~D+4: 가짜돌파주는 추가 -10% 급락 / 조기진입주는 +12% 급반등
            rows_toxic.append({"date": dt, "open": 9_000, "high": 9_100, "low": 8_400, "close": 8_500, "volume": 160_000, "amount": 1.3e9})
            rows_early.append({"date": dt, "open": 10_200, "high": 11_200, "low": 10_100, "close": 11_000, "volume": 180_000, "amount": 1.9e9})
    prov_au = MockProvider(
        universe=[],
        ohlcv_map={"910010": pd.DataFrame(rows_toxic), "910020": pd.DataFrame(rows_early)},
        supply_map={
            "910010": {"frgn_today": -1000, "orgn_today": -1000, "frgn_3d": -2000, "orgn_3d": -2000, "total_5d": -4000, "pos_days_5d": 0},
            "910020": {"frgn_today": 1000, "orgn_today": 1000, "frgn_3d": 2000, "orgn_3d": 2000, "total_5d": 4000, "pos_days_5d": 3},
        },
        index_df=_make_index_df(dates_au, weak=False),
    )
    au_res = update_error_logs(provider=prov_au, storage=store_au, as_of_date=dates_au[-1])
    assert au_res["completed"] == 2  # D+4에 D+3 부검 조기 완료 확인!
    au_sigs = {s["code"]: s for s in store_au.get_signals()}
    assert au_sigs["910010"]["tracking"]["autopsy_type"] == "TOXIC_BREAKOUT"
    assert au_sigs["910010"]["tracking"]["early_completed"] is True
    assert au_sigs["910020"]["tracking"]["autopsy_type"] == "EARLY_ENTRY"

    # 부검 가중 베이지안 학습: EARLY_ENTRY 10건은 차단되지 않고, TOXIC_BREAKOUT 10건은 차단됨
    store_b1 = StorageRepo(data_dir=tmp_path / "bay_early")
    store_b2 = StorageRepo(data_dir=tmp_path / "bay_toxic")
    for k in range(10):
        common_sig = {
            "signal_id": f"2026121{k % 5}_{920000 + k}_C",
            "signal_date": "2026-12-10",
            "origin": "LIVE",
            "market": "KOSPI",
            "code": f"{920000 + k}",
            "name": f"부검표본{k}",
            "track": "TRACK_C_TURNAROUND",
            "entry_price": 10_000,
            "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.0},
            "snapshot": {"market_regime": "WEAK", "upper_wick_ratio": 0.15},
            "error_tags": ["RISK_BREACHED_EARLY"],
        }
        s_e = dict(common_sig, tracking={"status": "COMPLETED", "early_completed": True, "autopsy_type": "EARLY_ENTRY", "mfe_pct": 1.0, "mae_pct": -6.0, "max_r_multiple": 0.2, "hit_10pct": False, "hit_3r": False})
        s_t = dict(common_sig, tracking={"status": "COMPLETED", "early_completed": True, "autopsy_type": "TOXIC_BREAKOUT", "mfe_pct": 1.0, "mae_pct": -12.0, "max_r_multiple": 0.2, "hit_10pct": False, "hit_3r": False})
        store_b1.upsert_signal(s_e)
        store_b2.upsert_signal(s_t)
    l_early = run_auto_learning(storage=store_b1, as_of_date="2026-12-16")
    l_toxic = run_auto_learning(storage=store_b2, as_of_date="2026-12-16")
    assert l_early["toxic_patterns"]["TRACK_C_TURNAROUND|WEAK"]["blocked"] is False
    assert l_toxic["toxic_patterns"]["TRACK_C_TURNAROUND|WEAK"]["blocked"] is True
    assert l_toxic["autopsy_summary"]["toxic_breakout"] == 10

    # --- #3) KRX 오더플로우 방패 6상태 + 3분 미만 진행봉 가드 ---
    of_sell = evaluate_krx_orderflow_shield(
        safety={"exec_strength": 78.0, "program_net_qty": -12000},
        intraday={"available": True, "chg_15m_pct": -0.9, "is_15m_lower_high": True, "intraday_buy_vol_pct": 36.0},
    )
    assert of_sell["state"] == "STRONG_SELL_PRESSURE" and of_sell["veto_entry"] is True
    of_trap = evaluate_krx_orderflow_shield(
        safety={"exec_strength": 80.0, "program_net_qty": -9000, "frgn_intraday_qty": -5000},
        intraday={"available": True, "chg_15m_pct": 2.1, "is_15m_lower_high": False, "intraday_buy_vol_pct": 38.0},
    )
    assert of_trap["state"] == "RETAIL_CHASE_TRAP" and of_trap["veto_entry"] is True
    of_bull = evaluate_krx_orderflow_shield(
        safety={"exec_strength": 135.0, "program_net_qty": 25000},
        intraday={"available": True, "chg_15m_pct": 1.2, "is_15m_lower_high": False, "intraday_buy_vol_pct": 68.0},
    )
    assert of_bull["state"] == "SMART_MONEY_LED" and of_bull["veto_entry"] is False
    assert evaluate_krx_orderflow_shield()["state"] == "NEUTRAL"

    # 3분 진행봉 가드: 14:00~14:29 정상 상승 2개 15m 봉 + 14:30~14:31(2분 미완성) 급락 윗꼬리 2봉 -> 가드 발동으로 허위 차단 방지
    bars_3m = []
    for m in range(30):
        p = 10_000.0 + m * 10.0
        bars_3m.append({"time": (datetime(2026, 12, 16, 14, 0) + timedelta(minutes=m)).strftime("%H%M%S"), "open": p, "high": p + 20, "low": p - 10, "close": p + 15, "volume": 1000.0})
    bars_3m.append({"time": "143000", "open": 10_310.0, "high": 10_450.0, "low": 10_280.0, "close": 10_290.0, "volume": 500.0})
    bars_3m.append({"time": "143100", "open": 10_290.0, "high": 10_300.0, "low": 10_260.0, "close": 10_270.0, "volume": 400.0})
    intra_g = evaluate_intraday_confirmation(pd.DataFrame(bars_3m))
    assert intra_g["live_15m_guard_applied"] is True
    assert intra_g["passed"] is True

    # --- #4) 평탄봉(좀비 차트) 차단 필터 ---
    dates_40 = _trading_dates(45, end="2026-12-16")
    rows_flat = [
        {"date": d, "open": 10_000.0, "high": 10_000.0 if i < 8 else 10_200.0, "low": 10_000.0 if i < 8 else 9_900.0, "close": 10_000.0 if i < 44 else 10_400.0, "volume": 100_000.0, "amount": 2e9}
        for i, d in enumerate(dates_40)
    ]
    df_flat = compute_indicators(pd.DataFrame(rows_flat))
    # 마지막 40봉 중 3봉만 flat이면 7.5% 통과, 8봉 flat이면 20% 차단
    rows_flat_bad = [
        {"date": d, "open": 10_000.0, "high": 10_000.0 if i >= 35 and i < 43 else 10_200.0, "low": 10_000.0 if i >= 35 and i < 43 else 9_900.0, "close": 10_000.0 if i < 44 else 10_400.0, "volume": 100_000.0, "amount": 2e9}
        for i, d in enumerate(dates_40)
    ]
    df_flat_bad = compute_indicators(pd.DataFrame(rows_flat_bad))
    assert compute_flat_bar_pct(df_flat_bad, window=40) == 20.0
    gate_flat = evaluate_common_gate(df_flat_bad, _make_index_df(dates_40, weak=False), trading_val=3e9, marcap_krw=3e11)
    assert gate_flat["passed"] is False and any("평탄봉" in r for r in gate_flat["failed_reasons"])

    # --- #5) 최장 진성 박스 다중 검증 + 사전 횡보 스텔스 매집 ---
    dates_box = _trading_dates(80, end="2026-12-16")
    rows_box = []
    # 36봉 박스: 상단 10,800 ~ 하단 10,000 사이를 4회 왕복 & 상단 4회 터치 + 당일 2.5x 거래량 돌파
    wave_seq = [10_100, 10_750, 10_080, 10_780, 10_050, 10_790, 10_120, 10_770, 10_100]
    for i, d in enumerate(dates_box):
        if i < len(dates_box) - 37:
            c = 10_000.0 + (i % 5) * 40.0
            rows_box.append({"date": d, "open": c - 40, "high": c + 120, "low": c - 120, "close": c, "volume": 70_000.0, "amount": c * 70_000.0})
        elif i < len(dates_box) - 1:
            k = i - (len(dates_box) - 37)
            c = float(wave_seq[k % len(wave_seq)])
            h = 10_800.0 if c >= 10_700 else c + 80.0
            l = 10_000.0 if c <= 10_150 else c - 80.0
            rows_box.append({"date": d, "open": c - 30, "high": h, "low": l, "close": c, "volume": 65_000.0, "amount": c * 65_000.0})
        else:
            rows_box.append({"date": d, "open": 10_650.0, "high": 11_050.0, "low": 10_600.0, "close": 11_000.0, "volume": 220_000.0, "amount": 11_000.0 * 220_000.0})
    tb_res = evaluate_true_box_breakout(compute_indicators(pd.DataFrame(rows_box)))
    assert tb_res["passed"] is True and "진성 박스" in tb_res["note"]

    rows_st = []
    for i, d in enumerate(dates_40):
        if i < len(dates_40) - 8:
            c = 10_000.0 + (i % 4) * 150.0
            rows_st.append({"date": d, "open": c - 100, "high": c + 250, "low": c - 250, "close": c, "volume": 60_000.0, "amount": c * 60_000.0})
        elif i < len(dates_40) - 1:
            c = 10_200.0 + (i % 2) * 30.0
            rows_st.append({"date": d, "open": 10_180.0, "high": 10_260.0, "low": 10_140.0, "close": c, "volume": 150_000.0 if i == len(dates_40) - 3 else 55_000.0, "amount": c * 60_000.0})
        else:
            rows_st.append({"date": d, "open": 10_220.0, "high": 10_750.0, "low": 10_200.0, "close": 10_700.0, "volume": 210_000.0, "amount": 2.2e9})
    st_res = evaluate_stealth_accumulation(compute_indicators(pd.DataFrame(rows_st)), {"pos_days_5d": 4, "total_5d": 50_000, "frgn_3d": 20_000, "orgn_3d": 15_000})
    assert st_res["passed"] is True

    # --- #6) Track B HTF + Track C ATR 눌림목 + 약세장 RS 리더/0.78x TP ---
    dates_60 = _trading_dates(70, end="2026-12-16")
    sup_ok = {"frgn_today": 10_000, "orgn_today": 12_000, "frgn_3d": 30_000, "orgn_3d": 25_000, "total_5d": 80_000, "pos_days_5d": 4}
    rows_htf = []
    for i, d in enumerate(dates_60):
        if i < 50:
            c = 10_000.0
            rows_htf.append({"date": d, "open": 9_960, "high": 10_100, "low": 9_900, "close": c, "volume": 60_000.0, "amount": c * 60_000.0})
        elif i < 61:
            # 완만한 계단식 11일 +22% 랠리 (기준봉 +8% 단독봉 없이 상승 -> HTF 전용 경로 진입)
            step = i - 49
            c = 10_000.0 + step * 200.0
            rows_htf.append({"date": d, "open": c - 150, "high": c + 80, "low": c - 180, "close": c, "volume": 85_000.0, "amount": c * 85_000.0})
        elif i < 69:
            # 8일 전고점(12,280) 상단 초타이트 횡보 + 저점 상향(최근 4일 저가 > 직전 4일 저가)
            c = 11_950.0 if i < 65 else 12_080.0
            l = 11_750.0 if i < 65 else 11_920.0
            rows_htf.append({"date": d, "open": c - 30, "high": 12_180.0, "low": l, "close": c, "volume": 45_000.0, "amount": c * 45_000.0})
        else:
            rows_htf.append({"date": d, "open": 12_050.0, "high": 12_360.0, "low": 12_000.0, "close": 12_320.0, "volume": 160_000.0, "amount": 12_320.0 * 160_000.0})
    htf_res = evaluate_track_b(compute_indicators(pd.DataFrame(rows_htf)), sup_ok)
    assert htf_res["passed"] is True and htf_res["metrics"]["sub_mode"] == "HTF_PULLBACK"

    rows_atr = []
    for i, d in enumerate(dates_60):
        if i < 42:
            c = 20_000.0
            rows_atr.append({"date": d, "open": 19_900, "high": 20_250, "low": 19_750, "close": c, "volume": 60_000.0, "amount": c * 60_000.0})
        elif i <= 56:
            # 1파 상승: 20,000 -> 22,500 (~6*ATR14, ATR~450)
            step = (i - 41) / 15.0
            c = 20_000.0 + 2_500.0 * step
            rows_atr.append({"date": d, "open": c - 150, "high": c + 250, "low": c - 220, "close": c, "volume": 180_000.0, "amount": c * 180_000.0})
        elif i < 69:
            # ~1.8*ATR 건전 눌림(peak 22,750 -> pb_low ~21,950, 거래량 건조) + 20MA 우상향 유지
            pb_vals = [22_520, 22_400, 22_300, 22_220, 22_170, 22_170, 22_180, 22_200, 22_220, 22_240, 22_260, 22_280]
            c = float(pb_vals[i - 57])
            rows_atr.append({"date": d, "open": c + 60, "high": c + 220, "low": c - 220, "close": c, "volume": 50_000.0, "amount": c * 50_000.0})
        else:
            rows_atr.append({"date": d, "open": 22_280.0, "high": 22_750.0, "low": 22_200.0, "close": 22_680.0, "volume": 130_000.0, "amount": 22_680.0 * 130_000.0})
    df_atr = compute_indicators(pd.DataFrame(rows_atr))
    atr_norm = evaluate_track_c(df_atr, sup_ok, market_regime="NORMAL", rs_20d=2.0)
    assert atr_norm["passed"] is True and atr_norm["metrics"]["sub_mode"] == "ATR_PULLBACK"
    atr_weak_fail = evaluate_track_c(df_atr, sup_ok, market_regime="WEAK", rs_20d=2.0)
    assert atr_weak_fail["passed"] is False
    atr_weak_pass = evaluate_track_c(df_atr, sup_ok, market_regime="WEAK", rs_20d=14.0)
    assert atr_weak_pass["passed"] is True

    # --- #7) 차트 구조 기반 동적 TP(약세장 0.78x) + Track D 자동DNA 품질 컷(저RS·초대형·저탄력 차단) ---
    dates_rr = _trading_dates(160, end="2026-12-16")
    df_rr = compute_indicators(_make_track_a_vcp_df(dates_rr))
    ep_rr = float(df_rr.iloc[-1]["close"])
    rr_norm = evaluate_rr_geometry(df_rr, ep_rr, ep_rr * 0.95, "TRACK_A_VCP", market_regime="NORMAL")
    rr_weak = evaluate_rr_geometry(df_rr, ep_rr, ep_rr * 0.95, "TRACK_A_VCP", market_regime="WEAK")
    tps_n = rr_norm["structural_tp_levels"]
    tps_w = rr_weak["structural_tp_levels"]
    assert len(tps_n) == 3 and tps_n[0]["price"] < tps_n[1]["price"] < tps_n[2]["price"]
    assert rr_weak["tp_regime_mult"] == 0.78 and tps_w[0]["price"] < tps_n[0]["price"]

    dna_f = {
        "enabled": True,
        "launch_vol_min": 1.6,
        "bb_width_max": 24.0,
        "vol_dry_max": 0.95,
        "pre_rsi_min": 20.0,
        "pre_rsi_max": 80.0,
        "ma20_1d_dist_min": -5.0,
        "ma20_1d_dist_max": 18.0,
        "dominant_tag": "UPPER_SHADOW_ABSORB",
    }
    df_dna_ok = _make_track_a_vcp_df(dates_rr).copy()
    prev_d_c = float(df_dna_ok.iloc[-2]["close"])
    df_dna_ok.loc[len(df_dna_ok) - 1, ["open", "high", "low", "close", "volume"]] = [
        prev_d_c * 1.005, prev_d_c * 1.07, prev_d_c * 1.00, prev_d_c * 1.065, 290_000.0,
    ]
    df_dna_ok_ind = compute_indicators(df_dna_ok)
    assert evaluate_track_d(df_dna_ok_ind, sup_ok, dna_formula=dna_f, rs_20d=18.0, marcap_krw=240_000_000_000)["passed"] is True
    assert evaluate_track_d(df_dna_ok_ind, sup_ok, dna_formula=dna_f, rs_20d=2.0, marcap_krw=240_000_000_000)["passed"] is False
    assert evaluate_track_d(df_dna_ok_ind, sup_ok, dna_formula=dna_f, rs_20d=18.0, marcap_krw=12_000_000_000_000)["passed"] is False

    # 2.5% 저탄력 봉 차단 확인
    df_dna_weak_chg = df_dna_ok.copy()
    df_dna_weak_chg.loc[len(df_dna_weak_chg) - 1, ["open", "high", "low", "close", "volume"]] = [
        prev_d_c * 1.002, prev_d_c * 1.028, prev_d_c * 1.00, prev_d_c * 1.025, 290_000.0,
    ]
    assert evaluate_track_d(compute_indicators(df_dna_weak_chg), sup_ok, dna_formula=dna_f, rs_20d=18.0, marcap_krw=240_000_000_000)["passed"] is False

    # track_active_positions 통합 래퍼 스모크 검증 (mock provider + StorageRepo)
    store_pt = StorageRepo(data_dir=tmp_path / "pos_track")
    store_pt.upsert_signal(base_sig)
    class _PosMockProvider(MockProvider):
        def get_safety_status(self, code: str) -> dict[str, Any]:
            return {"is_safe": True, "price": 11_600, "open": 10_200, "high": 13_000, "low": 10_150, "volume": 50_000, "trading_val": 6e8, "chg_pct": 12.0}
        def get_intraday_ohlcv(self, code: str, target_hhmmss: str | None = None, max_pages: int = 3) -> pd.DataFrame:
            return pd.DataFrame(bars_trail)
    prov_pt = _PosMockProvider(universe=[], ohlcv_map={}, supply_map={"053300": sup_ok}, index_df=_make_index_df(dates_40, weak=False))
    pt_res = track_active_positions(provider=prov_pt, storage=store_pt, now_kst=datetime(2026, 12, 11, 15, 35, tzinfo=KST), send_notifications=False)
    assert pt_res["checked"] == 1 and pt_res["updated"] == 1
    assert store_pt.get_signals()[0]["tracking"]["status"] == "COMPLETED"

    # KIS FHKST01010300(inquire-ccnl) 체결강도(tday_rltv) 실조회 파싱 및 과거일 가드 검증
    from providers.kis_provider import KISProvider

    kis_ccnl = KISProvider()
    kis_ccnl.app_key = "k"
    kis_ccnl.app_secret = "s"
    ccnl_calls = []

    def _fake_ccnl(path: str, tr_id: str, params: dict[str, Any]):
        ccnl_calls.append((path, tr_id, params))
        return {"rt_cd": "0", "output": [{"stck_cntg_hour": "143000", "tday_rltv": "132.45"}]}

    kis_ccnl._request_get = _fake_ccnl  # type: ignore[method-assign]
    assert kis_ccnl.get_execution_strength("005930") == 132.45
    assert ccnl_calls[0][1] == "FHKST01010300"
    assert ccnl_calls[0][0].endswith("/inquire-ccnl")
    kis_hist = KISProvider(as_of_date="2025-01-02")
    assert kis_hist.get_execution_strength("005930") is None


def test_combo_a_filters_fixed_sl_cap_no_be_trailing_and_live_inheritance(tmp_path) -> None:
    from engines.auto_learner import run_auto_learning
    from engines.error_log import simulate_from_daily_path
    from engines.position_tracker import _calc_tp1_price, _calc_trailing_callback_pct, evaluate_active_position
    from risk.rr_geometry import evaluate_rr_geometry
    from strategies.common_gate import evaluate_common_gate

    dates = _trading_dates(160, end="2026-12-30")
    df_a = _make_track_a_vcp_df(dates)
    df_c = _make_track_c_turnaround_df(dates)
    sup_good = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4, "intraday_pending": False}

    # 1) 조합 A 기본 필터 검증: WEAK 레짐 차단, 초대형주(3조+) 차단, 저변동성(ATR<3%) 차단, Track C 비활성
    gate_weak = evaluate_common_gate(compute_indicators(df_a), _make_index_df(dates, weak=True), trading_val=5e9, marcap_krw=5e11)
    assert gate_weak["passed"] is False and any("약세장" in r for r in gate_weak["failed_reasons"])

    gate_mega = evaluate_common_gate(compute_indicators(df_a), _make_index_df(dates, weak=False), trading_val=5e9, marcap_krw=5_000_000_000_000)
    assert gate_mega["passed"] is False and any("시총 상한" in r for r in gate_mega["failed_reasons"])

    df_turtle = df_a.copy()
    for idx_t in range(len(df_turtle) - 25, len(df_turtle) - 1):
        cc = float(df_turtle.loc[idx_t, "close"])
        df_turtle.loc[idx_t, ["open", "high", "low"]] = [cc * 0.998, cc * 1.005, cc * 0.995]
    gate_low_atr = evaluate_common_gate(compute_indicators(df_turtle), _make_index_df(dates, weak=False), trading_val=5e9, marcap_krw=5e11)
    assert gate_low_atr["passed"] is False and any("ATR14" in r for r in gate_low_atr["failed_reasons"])

    prov_c = MockProvider(
        universe=[{"code": "100030", "name": "트랙C테스트", "marcap": 300_000_000_000, "trading_val": float(df_c.iloc[-1]["amount"]), "price": float(df_c.iloc[-1]["close"]), "chg_pct": 4.5}],
        ohlcv_map={"100030": df_c},
        supply_map={"100030": sup_good},
        index_df=_make_index_df(dates, weak=False),
    )
    res_c = run_scan(provider=prov_c, storage=StorageRepo(data_dir=tmp_path / "no_c"), now_kst=datetime(2026, 12, 30, 14, 0, tzinfo=KST), send_notifications=False)
    assert len(res_c["signals"]) == 0

    # 2) 손절선 1R 고정 상한 -5.0% 캡 (본절보호 X) + 트레일링 TP1 +8% / CB 6% 검증
    vcp_ind = compute_indicators(df_a)
    ep = float(vcp_ind.iloc[-1]["close"])
    rr_cap = evaluate_rr_geometry(vcp_ind, ep, ep * 0.942, "TRACK_A_VCP")  # 구조 1R -5.8% -> 통과 후 실전 손절 -5.0% 캡
    assert rr_cap["passed"] is True
    assert rr_cap["risk_pct"] <= 5.05

    sig_tr = {
        "signal_id": "20261230_100010_A",
        "signal_date": "2026-12-29",
        "origin": "LIVE",
        "market": "KOSDAQ",
        "code": "100010",
        "name": "조합A트레일링",
        "track": "TRACK_A_VCP",
        "entry_price": 10_000,
        "rr_geometry": {"invalidation_ref_price": 9_400, "risk_pct": 6.0},
        "snapshot": {"market": "KOSDAQ", "atr14_pct": 3.8, "market_regime": "NORMAL"},
        "tracking": {"status": "ACTIVE", "mfe_pct": 0.0, "mae_pct": 0.0, "max_r_multiple": 0.0},
        "error_tags": [],
    }
    assert _calc_tp1_price(sig_tr) == 10_800
    assert _calc_trailing_callback_pct(sig_tr) == 6.0

    # +6.5% 도달 후 눌려도 본절보호(BE) 미작동 -> 9,800에서 살아남아야 함
    bars_no_be = [
        {"time": f"09{m:02d}00", "open": 10_100, "high": 10_650, "low": 10_050, "close": 10_500, "volume": 1000} for m in range(5)
    ] + [
        {"time": f"09{m:02d}00", "open": 10_400, "high": 10_450, "low": 9_800, "close": 9_900, "volume": 1000} for m in range(5, 10)
    ]
    res_no_be = evaluate_active_position(
        signal=sig_tr,
        safety={"price": 9_900, "open": 10_100, "high": 10_650, "low": 9_800},
        df_1m=pd.DataFrame(bars_no_be),
        now_kst=datetime(2026, 12, 30, 15, 35, tzinfo=KST),
    )
    assert res_no_be["signal"]["tracking"]["status"] == "ACTIVE"
    assert res_no_be["signal"]["tracking"]["trailing_armed"] is False
    assert res_no_be["signal"]["tracking"]["trail_stop_price"] == 9_500  # -5.0% 캡 적용

    # daily_path -5.0% 캡 + TP1 +8% / CB 6% 확인
    sim_cap = simulate_from_daily_path([[0.0, 1.0, -5.2, -5.1]], risk_pct=6.0)
    assert sim_cap["close_type"] == "STOP_LOSS" and sim_cap["realized_pct"] == -5.35

    # 3) LIVE_ONLY 전환 시 180일 부진 트랙 유보 계승 + Track D 승격 기준(>=15회 & >=22%) 검증
    st_inh = StorageRepo(data_dir=tmp_path / "inh")
    for k in range(20):
        st_inh.upsert_signal(
            {
                "signal_id": f"202612{(k % 20) + 1:02d}_{710000 + k}_A",
                "signal_date": f"2026-12-{(k % 20) + 1:02d}",
                "origin": "LIVE",
                "market": "KOSDAQ",
                "code": f"{710000 + k}",
                "name": f"실전A{k}",
                "track": "TRACK_A_VCP",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.5},
                "snapshot": {"market": "KOSDAQ", "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "mfe_pct": 14.0, "mae_pct": -1.0, "hit_10pct": True, "hit_3r": True, "realized_pct": 8.0, "realized_r": 1.6},
                "error_tags": [],
            }
        )
    for k in range(13):
        st_inh.upsert_signal(
            {
                "signal_id": f"202609{(k % 20) + 1:02d}_{720000 + k}_C",
                "signal_date": f"2026-09-{(k % 20) + 1:02d}",
                "origin": "BOOTSTRAP",
                "market": "KOSPI",
                "code": f"{720000 + k}",
                "name": f"과거C{k}",
                "track": "TRACK_C_TURNAROUND",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.2},
                "snapshot": {"market": "KOSPI", "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "stopped_out": True, "autopsy_type": "TOXIC_BREAKOUT", "mfe_pct": 1.5, "mae_pct": -6.0, "hit_10pct": False, "hit_3r": False, "realized_pct": -5.35, "realized_r": -1.07},
                "error_tags": ["RISK_BREACHED_EARLY"],
            }
        )
    pat_entries = [
        {"date": "2026-12-20", "code": f"{800000 + i}", "tags": ["GAP_BREAKAWAY"], "rr_viable_1to3": (i < 11)}
        for i in range(44)  # 11/44 = 25.0% (>= 22% & >= 15회 & >= 10회)
    ]
    st_inh.append_pattern_entries(pat_entries)
    inh_res = run_auto_learning(storage=st_inh, as_of_date="2026-12-30")
    assert inh_res["cohort_mode"] == "LIVE_ONLY"
    assert "TRACK_C_TURNAROUND" in inh_res["adaptive_params"]["disabled_tracks"]
    assert "GAP_BREAKAWAY" in inh_res["promoted_track_d_patterns"]

    # 4) v1_legacy / v2_combo_a 세대(Epoch) 분리 + 정직 채점 정렬 검증
    st_ep = StorageRepo(data_dir=tmp_path / "epoch_split")
    for k in range(15):
        st_ep.upsert_signal(
            {
                "signal_id": f"202612{(k % 15) + 1:02d}_{610000 + k}_C",
                "signal_date": f"2026-12-{(k % 15) + 1:02d}",
                "origin": "LIVE",
                "strategy_epoch": "v1_legacy",
                "market": "KOSPI",
                "code": f"{610000 + k}",
                "name": f"구세대C{k}",
                "track": "TRACK_C_TURNAROUND",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.2},
                "snapshot": {"market": "KOSPI", "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "stopped_out": True, "autopsy_type": "TOXIC_BREAKOUT", "mfe_pct": 1.0, "mae_pct": -6.0, "hit_10pct": False, "hit_3r": False, "realized_pct": -5.35, "realized_r": -1.07},
                "error_tags": ["RISK_BREACHED_EARLY"],
            }
        )
    for k in range(10):
        st_ep.upsert_signal(
            {
                "signal_id": f"202701{(k % 10) + 1:02d}_{620000 + k}_A",
                "signal_date": f"2027-01-{(k % 10) + 1:02d}",
                "origin": "LIVE",
                "strategy_epoch": "v2_combo_a",
                "market": "KOSDAQ",
                "code": f"{620000 + k}",
                "name": f"신세대A{k}",
                "track": "TRACK_A_VCP",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.5},
                "snapshot": {"market": "KOSDAQ", "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "mfe_pct": 15.0, "mae_pct": -1.0, "hit_10pct": True, "hit_3r": True, "realized_pct": 6.0, "realized_r": 1.2},
                "error_tags": [],
            }
        )
    lp_ep = st_ep.load_learning_profile()
    lp_ep["walkforward_validation"] = {
        "run_date": "2026-12-30",
        "oos_trades": 3,
        "baseline_oos": {"expectancy_r": 0.93},
        "calibrated_oos": {"expectancy_r": 0.243},
        "oos_improved": False,
        "oos_degraded": False,
        "real_supply_stocks": 529,
    }
    st_ep.save_learning_profile(lp_ep)
    ep_res = run_auto_learning(storage=st_ep, as_of_date="2027-01-15")
    assert ep_res["sample_counts"]["legacy_live_archived"] == 15
    assert ep_res["sample_counts"]["live_completed"] == 10
    assert ep_res["expectancy_metrics"]["live"]["expectancy_r"] == 1.2  # 구세대 -1.07R 오염 차단
    assert "TRACK_C_TURNAROUND" in ep_res["adaptive_params"]["disabled_tracks"]  # 장기 독성 기억은 계승
    assert ep_res["readiness_scorecard"]["breakdown"]["walkforward_oos_20"] == 11.0
    assert ep_res["readiness_scorecard"]["breakdown"]["sample_depth_25"] == 10.0


def test_option_a_turnover_or_ppo1w_and_d20_extension(tmp_path):
    """옵션 A 검증: 시총회전율>=1.0%(장중 스케일) OR 1W PPO>0 필터 + 수익/트레일링 포지션 D+20 연장 추적."""
    from config.settings import get_intraday_turnover_scale

    # 1) 장중 시간대별 회전율 스케일 검증
    assert get_intraday_turnover_scale(datetime(2027, 1, 4, 9, 30, tzinfo=KST)) == 0.35
    assert get_intraday_turnover_scale(datetime(2027, 1, 4, 11, 30, tzinfo=KST)) == 0.65
    assert get_intraday_turnover_scale(datetime(2027, 1, 4, 14, 0, tzinfo=KST)) == 1.0
    assert get_intraday_turnover_scale(datetime(2027, 1, 4, 16, 0, tzinfo=KST)) == 1.0
    assert get_intraday_turnover_scale(datetime(2027, 1, 4, 8, 30, tzinfo=KST)) == 1.0

    # 2) 회전율<1.0% & 1W PPO<=0 차단 vs 장중 09:30 스케일(0.35%) 통과 vs 회전율>=1.0% 통과 vs 1W PPO>0 통과 검증
    dates = _trading_dates(160)
    df_b = _make_track_b_pullback_df(dates)
    # 앞 80일 고가(52,000, 소거래량) -> 이후 하락 후 반등 형태를 만들어 1W PPO <= 0 유도 (상단 공백은 +40% 확보)
    df_low_ppo = df_b.copy()
    for i in range(85):
        df_low_ppo.loc[i, ["open", "high", "low", "close", "volume"]] = [51_500, 52_500, 50_500, 52_000, 50_000]
    from indicators.technicals import evaluate_weekly_mtf
    wk_chk = evaluate_weekly_mtf(compute_indicators(df_low_ppo), track="TRACK_B_PULLBACK")
    assert float(wk_chk["ppo_1w"]) <= 0.0
    wk_pos = evaluate_weekly_mtf(compute_indicators(df_b), track="TRACK_B_PULLBACK")
    assert float(wk_pos["ppo_1w"]) > 0.0

    sup_ok = {"frgn_today": 10_000, "orgn_today": 12_000, "frgn_3d": 30_000, "orgn_3d": 25_000, "total_5d": 80_000, "pos_days_5d": 4, "intraday_pending": False}
    last_amt = float(df_low_ppo.iloc[-1]["amount"])
    last_cls = float(df_low_ppo.iloc[-1]["close"])
    # 시총을 last_amt / 0.005 로 설정 -> 시총회전율 정확히 0.50% (< 1.0%, >= 0.35%)
    mc_low_turn = min(2_800_000_000_000, max(200_000_000_000, int(last_amt / 0.005)))
    df_low_ppo.loc[df_low_ppo.index[-1], "amount"] = mc_low_turn * 0.005

    prov_block = MockProvider(
        universe=[{"code": "200010", "name": "저회전약추세", "marcap": mc_low_turn, "trading_val": mc_low_turn * 0.005, "price": last_cls, "chg_pct": 5.0}],
        ohlcv_map={"200010": df_low_ppo},
        supply_map={"200010": sup_ok},
        index_df=_make_index_df(dates, weak=False),
    )
    # 14:00 (스케일 1.0 -> 1.0% 필요): 0.50% < 1.0% & 1W PPO <= 0 -> 차단!
    res_blk = run_scan(provider=prov_block, storage=StorageRepo(data_dir=tmp_path / "opt_a_blk"), now_kst=datetime(2026, 12, 30, 14, 0, tzinfo=KST), send_notifications=False)
    assert len(res_blk["signals"]) == 0
    assert any("에너지·주봉추세 미달" in r for nm in res_blk["near_misses"] for r in (nm.get("reasons") or []))

    # 09:30 (스케일 0.35 -> 0.35% 필요): 0.50% >= 0.35% -> 통과!
    res_am = run_scan(provider=prov_block, storage=StorageRepo(data_dir=tmp_path / "opt_a_am"), now_kst=datetime(2026, 12, 30, 9, 30, tzinfo=KST), send_notifications=False)
    assert len(res_am["signals"]) == 1

    # 14:00 에 회전율 1.2% (>= 1.0%): 1W PPO <= 0 이어도 통과!
    df_hi_turn = df_low_ppo.copy()
    df_hi_turn.loc[df_hi_turn.index[-1], "amount"] = mc_low_turn * 0.012
    prov_hi = MockProvider(
        universe=[{"code": "200011", "name": "고회전돌파", "marcap": mc_low_turn, "trading_val": mc_low_turn * 0.012, "price": last_cls, "chg_pct": 5.0}],
        ohlcv_map={"200011": df_hi_turn},
        supply_map={"200011": sup_ok},
        index_df=_make_index_df(dates, weak=False),
    )
    res_hi = run_scan(provider=prov_hi, storage=StorageRepo(data_dir=tmp_path / "opt_a_hi"), now_kst=datetime(2026, 12, 30, 14, 0, tzinfo=KST), send_notifications=False)
    assert len(res_hi["signals"]) == 1

    # 14:00 에 회전율 0.50% (< 1.0%) 이지만 1W PPO > 0 인 경우 -> 통과!
    df_pos_ppo = df_b.copy()
    df_pos_ppo.loc[df_pos_ppo.index[-1], "amount"] = mc_low_turn * 0.005
    prov_pos = MockProvider(
        universe=[{"code": "200012", "name": "주봉강세저회전", "marcap": mc_low_turn, "trading_val": mc_low_turn * 0.005, "price": float(df_pos_ppo.iloc[-1]["close"]), "chg_pct": 5.0}],
        ohlcv_map={"200012": df_pos_ppo},
        supply_map={"200012": sup_ok},
        index_df=_make_index_df(dates, weak=False),
    )
    res_pos = run_scan(provider=prov_pos, storage=StorageRepo(data_dir=tmp_path / "opt_a_pos"), now_kst=datetime(2026, 12, 30, 14, 0, tzinfo=KST), send_notifications=False)
    assert len(res_pos["signals"]) == 1

    # 3) D+10 -> D+20 연장 추적 검증 (무장/수익 유지 -> 연장, 횡보/손실 -> D+10 종료)
    ext_dates = _trading_dates(90)
    sig_idx = 65  # 이후 24거래일 확보
    sig_date = ext_dates[sig_idx]

    def _build_post_df(path_closes: list[tuple[float, float, float, float]]) -> pd.DataFrame:
        rows = []
        for idx_d, d in enumerate(ext_dates):
            if idx_d <= sig_idx:
                rows.append({"date": d, "open": 9_900, "high": 10_100, "low": 9_800, "close": 10_000, "volume": 100_000, "amount": 1_000_000_000})
            else:
                k = idx_d - sig_idx - 1
                o, h, l, c = path_closes[min(k, len(path_closes) - 1)]
                rows.append({"date": d, "open": o, "high": h, "low": l, "close": c, "volume": 120_000, "amount": 1_200_000_000})
        return pd.DataFrame(rows)

    # 종목 A (트레일링 무장 상태): D+1~D+10 완만 상승 (+9% 돌파 무장, 미청산), D+11~D+13 +22% 급등, D+14 -7% 콜백 청산
    path_armed = [
        (10_050, 10_300, 9_950, 10_200),  # D1
        (10_200, 10_400, 10_100, 10_300), # D2
        (10_300, 10_500, 10_200, 10_400), # D3
        (10_400, 10_550, 10_300, 10_500), # D4
        (10_500, 10_650, 10_400, 10_600), # D5
        (10_600, 10_700, 10_500, 10_650), # D6
        (10_650, 10_750, 10_550, 10_700), # D7
        (10_700, 10_900, 10_600, 10_850), # D8: TP1(+8%) 무장!
        (10_850, 11_100, 10_750, 11_000), # D9
        (11_000, 11_300, 10_900, 11_200), # D10: 종가 +12%, 무장 유지 -> 연장!
        (11_200, 11_800, 11_100, 11_700), # D11
        (11_700, 12_200, 11_600, 12_100), # D12: +22% 급등!
        (12_100, 12_300, 11_900, 12_000), # D13: 고점 12,300 -> 콜백 6% = 11,562
        (11_800, 11_850, 11_300, 11_400), # D14: 11,562 이탈 -> TRAILING_100_PROFIT 청산!
    ] + [(11_400, 11_500, 11_300, 11_400)] * 10

    # 종목 B (미무장 +4.5% 수익 유지): D+10 종가 +4.5% (>= +3%) -> D+20까지 연장 후 TIME_EXIT_D20 종료
    path_gain = [(10_050, 10_500, 9_900, 10_450)] * 24

    # 종목 C (횡보 +1.0%): D+10 종가 +1.0% (< +3%, 미무장) -> D+10 즉시 종료
    path_flat = [(10_000, 10_200, 9_850, 10_100)] * 24

    # 종목 D (D+8 트레일링 청산 완료): 이미 D+10 이전 청산됨 -> 연장 금지, D+10 즉시 종료
    path_pre_exit = [
        (10_050, 10_950, 10_000, 10_900),  # D1: TP1(+8%) 무장 (고점 10,950 -> 콜백 6% = 10,293)
        (10_900, 11_200, 10_800, 11_100),  # D2: 고점 11,200 -> 콜백 6% = 10,528
        (10_400, 10_450, 10_100, 10_200),  # D3: 10,528 이탈 -> TRAILING_100_PROFIT!
    ] + [(10_200, 10_400, 10_100, 10_350)] * 21

    st_ext = StorageRepo(data_dir=tmp_path / "opt_a_d20")
    for code_i, name_i, origin_i in [
        ("300010", "트레일연장", "BOOTSTRAP"),
        ("300020", "수익연장", "LIVE"),
        ("300030", "횡보D10종료", "LIVE"),
        ("300040", "조기트레일청산", "BOOTSTRAP"),
    ]:
        st_ext.upsert_signal(
            {
                "signal_id": f"{sig_date.replace('-', '')}_{code_i}_B",
                "signal_date": sig_date,
                "origin": origin_i,
                "market": "KOSPI",
                "code": code_i,
                "name": name_i,
                "track": "TRACK_B_PULLBACK",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0},
                "snapshot": {"market": "KOSPI", "atr14_pct": 3.5, "market_regime": "NORMAL"},
                "tracking": {"status": "ACTIVE", "mfe_pct": 0.0, "mae_pct": 0.0, "max_r_multiple": 0.0},
                "error_tags": [],
            }
        )

    prov_ext = MockProvider(
        universe=[],
        ohlcv_map={
            "300010": _build_post_df(path_armed),
            "300020": _build_post_df(path_gain),
            "300030": _build_post_df(path_flat),
            "300040": _build_post_df(path_pre_exit),
        },
        supply_map={},
        index_df=_make_index_df(ext_dates, weak=False),
    )

    # D+10 시점 평가: 300010 & 300020은 ACTIVE 유지(연장), 300030 & 300040은 COMPLETED
    update_error_logs(provider=prov_ext, storage=st_ext, as_of_date=ext_dates[sig_idx + 10], dry_run=False)
    by_code_d10 = {s["code"]: s for s in st_ext.get_signals()}
    assert by_code_d10["300010"]["tracking"]["status"] == "ACTIVE"
    assert by_code_d10["300010"]["tracking"]["tracking_extended"] is True
    assert by_code_d10["300010"]["tracking"]["tracking_max_days"] == 20
    assert by_code_d10["300020"]["tracking"]["status"] == "ACTIVE"
    assert by_code_d10["300020"]["tracking"]["tracking_extended"] is True
    assert by_code_d10["300030"]["tracking"]["status"] == "COMPLETED"
    assert by_code_d10["300030"]["tracking"]["tracking_extended"] is False
    assert by_code_d10["300030"]["tracking"]["close_type"] == "TIME_EXIT_D10"
    assert by_code_d10["300040"]["tracking"]["status"] == "COMPLETED"
    assert by_code_d10["300040"]["tracking"]["tracking_extended"] is False
    assert by_code_d10["300040"]["tracking"]["close_type"] == "TRAILING_100_PROFIT"

    # D+14 시점 평가: 300010(BOOTSTRAP)은 D+12 +22% 고점 포착 후 D+14 트레일링 청산(COMPLETED), 300020은 계속 ACTIVE
    update_error_logs(provider=prov_ext, storage=st_ext, as_of_date=ext_dates[sig_idx + 14], dry_run=False)
    by_code_d14 = {s["code"]: s for s in st_ext.get_signals()}
    assert by_code_d14["300010"]["tracking"]["status"] == "COMPLETED"
    assert by_code_d14["300010"]["tracking"]["close_type"] == "TRAILING_100_PROFIT"
    assert by_code_d14["300010"]["tracking"]["mfe_pct"] >= 22.0
    assert by_code_d14["300010"]["tracking"]["realized_pct"] >= 14.0
    assert by_code_d14["300020"]["tracking"]["status"] == "ACTIVE"

    # D+20 시점 평가: 300020은 D+20 만기 COMPLETED(TIME_EXIT_D20) + d15/d20 종가 기록
    update_error_logs(provider=prov_ext, storage=st_ext, as_of_date=ext_dates[sig_idx + 20], dry_run=False)
    by_code_d20 = {s["code"]: s for s in st_ext.get_signals()}
    assert by_code_d20["300020"]["tracking"]["status"] == "COMPLETED"
    assert by_code_d20["300020"]["tracking"]["close_type"] == "TIME_EXIT_D20"
    assert by_code_d20["300020"]["tracking"]["days_elapsed"] == 20
    assert by_code_d20["300020"]["tracking"]["closes"]["d15"] == 10_450
    assert by_code_d20["300020"]["tracking"]["closes"]["d20"] == 10_450


def test_position_tracker_parallel_execution_and_error_isolation(tmp_path):
    """비-Mock 프로바이더에서 ACTIVE 다건 병렬 추적(max_workers=3) 시 순서 보존·개별 오류 격리 검증."""
    from engines.position_tracker import track_active_positions

    class _ParallelStubProvider(MockProvider):
        provider_name = "kis_stub"

        def get_safety_status(self, code: str) -> dict[str, Any]:
            if code == "400020":
                raise RuntimeError("simulated transient timeout")
            return {"price": 10_900, "open": 10_100, "high": 10_950, "low": 10_050, "volume": 50_000, "trading_val": 500_000_000}

        def get_intraday_ohlcv(self, code: str, target_hhmmss: str = "153000", max_pages: int = 2) -> pd.DataFrame:
            return pd.DataFrame([
                {"time": f"09{m:02d}00", "open": 10_100, "high": 10_950, "low": 10_050, "close": 10_900, "volume": 1_000}
                for m in range(5)
            ])

    st = StorageRepo(data_dir=tmp_path / "par_track")
    for idx_i, code_i in enumerate(("400010", "400020", "400030"), start=1):
        st.upsert_signal(
            {
                "signal_id": f"20261229_{code_i}_A",
                "signal_date": "2026-12-29",
                "origin": "LIVE",
                "market": "KOSPI",
                "code": code_i,
                "name": f"병렬종목{idx_i}",
                "track": "TRACK_A_VCP",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0},
                "snapshot": {"market": "KOSPI", "atr14_pct": 3.5, "market_regime": "NORMAL"},
                "tracking": {"status": "ACTIVE", "mfe_pct": 0.0, "mae_pct": 0.0, "max_r_multiple": 0.0},
                "error_tags": [],
            }
        )

    prov = _ParallelStubProvider(universe=[], ohlcv_map={}, supply_map={}, index_df=_make_index_df(_trading_dates(30)))
    res = track_active_positions(
        provider=prov,
        storage=st,
        now_kst=datetime(2026, 12, 30, 15, 35, tzinfo=KST),
        dry_run=False,
        send_notifications=False,
    )
    assert res["checked"] == 3
    assert res["updated"] == 2  # 400020 오류 격리, 400010 & 400030 정상 업데이트
    ev_codes = [e["code"] for e in res["events"]]
    assert ev_codes == ["400010", "400030"]  # 결정적 순서 보존
    by_code = {s["code"]: s for s in st.get_signals()}
    assert by_code["400010"]["tracking"]["trailing_armed"] is True
    assert by_code["400030"]["tracking"]["trailing_armed"] is True
    assert not by_code["400020"]["tracking"].get("trailing_armed")
