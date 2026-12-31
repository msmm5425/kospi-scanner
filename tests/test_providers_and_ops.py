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


def test_kis_provider_payload_parsing() -> None:
    from providers.kis_provider import KISProvider

    kis = KISProvider()
    kis.app_key = "TEST_KEY_00"
    kis.app_secret = "TEST_SEC"

    # 1. inquire-price 실전 응답 파싱 (temp_stop_yn / iscd_stat_cls_code 포함)
    kis._request_get = lambda path, tr_id, params: {
        "rt_cd": "0",
        "output": {
            "stck_prpr": "179000",
            "prdy_ctrt": "4.50",
            "acml_tr_pbmn": "1480984259100",
            "iscd_stat_cls_code": "55",
            "temp_stop_yn": "N",
            "sltr_yn": "N",
            "mrkt_warn_cls_code": "00",
        },
    }
    ok_safety = kis.get_safety_status("005930")
    assert ok_safety["is_safe"] is True
    assert ok_safety["price"] == 179000.0

    kis._request_get = lambda path, tr_id, params: {
        "rt_cd": "0",
        "output": {
            "stck_prpr": "5000",
            "prdy_ctrt": "0",
            "acml_tr_pbmn": "0",
            "iscd_stat_cls_code": "51",
            "temp_stop_yn": "Y",
            "sltr_yn": "N",
            "mrkt_warn_cls_code": "00",
        },
    }
    bad_safety = kis.get_safety_status("000010")
    assert bad_safety["is_safe"] is False
    assert "거래정지" in bad_safety["reject_reason"]
    assert "관리종목" in bad_safety["reject_reason"]

    # 2. inquire-investor 장중 빈 문자열("") 행 제외 후 3일/5일 합산 확인
    kis._request_get = lambda path, tr_id, params: {
        "rt_cd": "0",
        "output": [
            {"stck_bsop_date": "20261127", "frgn_ntby_qty": "", "orgn_ntby_qty": ""},
            {"stck_bsop_date": "20261126", "frgn_ntby_qty": "100", "orgn_ntby_qty": "200"},
            {"stck_bsop_date": "20261125", "frgn_ntby_qty": "50", "orgn_ntby_qty": "50"},
            {"stck_bsop_date": "20261124", "frgn_ntby_qty": "10", "orgn_ntby_qty": "-5"},
        ],
    }
    sup = kis.get_investor_supply("005930", days=5)
    assert sup["intraday_pending"] is True
    assert sup["frgn_3d"] == 160
    assert sup["orgn_3d"] == 245
    assert sup["pos_days_5d"] == 3

    # 3. inquire-daily-indexchartprice (pct_change 계산) & ranking/fluctuation(acml_tr_pbmn 부재 시 close*vol)
    kis._request_get = lambda path, tr_id, params: {
        "rt_cd": "0",
        "output2": [
            {"stck_bsop_date": "20261127", "bstp_nmix_prpr": "4898.73"},
            {"stck_bsop_date": "20261126", "bstp_nmix_prpr": "4711.21"},
        ],
    }
    idx = kis.get_index_ohlcv(bars=10, end_date="2026-11-27")
    assert list(idx["date"]) == ["2026-11-26", "2026-11-27"]
    assert round(float(idx.iloc[-1]["chg_pct"]), 2) == 3.98

    kis._request_get = lambda path, tr_id, params: {
        "rt_cd": "0",
        "output": [
            {"stck_shrn_iscd": "084670", "hts_kor_isnm": "동양고속", "stck_prpr": "36900", "prdy_ctrt": "10.48", "acml_vol": "2258744"},
            {"stck_shrn_iscd": "181710", "hts_kor_isnm": "NHN", "stck_prpr": "61300", "prdy_ctrt": "17.43", "acml_vol": "433182"},
        ],
    }
    gainers = kis.get_top_gainers(top_n=10)
    assert len(gainers) == 2
    assert gainers[0]["code"] == "181710"
    assert gainers[0]["trading_val"] > 0


def test_kis_daily_token_encryption_and_reuse(tmp_path, monkeypatch) -> None:
    from providers.kis_provider import KISProvider

    cache_file = tmp_path / "kis_token.json"
    monkeypatch.setenv("KIS_TOKEN_CACHE_PATH", str(cache_file))

    issue_calls = 0

    class _FakeResp:
        status_code = 200

        def __init__(self, payload: dict[str, Any]):
            self._payload = payload

        def json(self) -> dict[str, Any]:
            return self._payload

        def raise_for_status(self) -> None:
            return None

    class _FakeSession:
        def post(self, url: str, json: dict[str, Any] | None = None, timeout: float = 10.0):
            nonlocal issue_calls
            issue_calls += 1
            return _FakeResp({"access_token": f"TOK_{issue_calls}", "expires_in": 86400})

    p1 = KISProvider()
    p1.app_key = "APPKEY123456"
    p1.app_secret = "SUPER_SECRET_KEY"
    p1._session = _FakeSession()

    res1 = p1.ensure_daily_token(min_ttl_sec=1800.0)
    assert res1["source"] == "issued"
    assert res1["access_token"] == "TOK_1"
    assert issue_calls == 1
    raw_disk = cache_file.read_text(encoding="utf-8")
    assert "TOK_1" not in raw_disk  # 암호화 저장 확인

    # 새 KISProvider 인스턴스(다음 워크플로/프로세스)에서 1회 발급 토큰 재사용 확인
    p2 = KISProvider()
    p2.app_key = "APPKEY123456"
    p2.app_secret = "SUPER_SECRET_KEY"
    p2._session = _FakeSession()

    res2 = p2.ensure_daily_token(min_ttl_sec=48_600.0)
    assert res2["source"] == "cache"
    assert res2["access_token"] == "TOK_1"
    assert issue_calls == 1


def test_naver_and_kind_fallbacks(monkeypatch) -> None:
    from providers.kis_provider import KISProvider
    from providers.naver_fallback import (
        fetch_naver_kospi_universe,
        parse_kind_sector_html,
        parse_naver_fchart_xml,
    )

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any):
            self.status_code = status_code
            self._payload = payload

        def json(self) -> Any:
            return self._payload

    class _FakeSession:
        def get(self, url: str, headers=None, timeout: float = 10.0):
            if "marketValue/KOSPI" in url:
                if "page=1&" in url:
                    return _FakeResp(
                        200,
                        {
                            "stocks": [
                                {
                                    "itemCode": "005930",
                                    "stockName": "삼성전자",
                                    "closePriceRaw": "178100",
                                    "fluctuationsRatio": "3.97",
                                    "accumulatedTradingVolumeRaw": "13716654",
                                    "accumulatedTradingValueRaw": "2414846000000",
                                    "marketValueRaw": "1041222220084800",
                                },
                                {
                                    "itemCode": "009470",
                                    "stockName": "삼화전기",
                                    "closePriceRaw": "28350",
                                    "fluctuationsRatio": "23.80",
                                    "accumulatedTradingVolumeRaw": "294361",
                                    "accumulatedTradingValueRaw": "8094000000",
                                    "marketValueRaw": "187501797000",
                                },
                                {
                                    "itemCode": "005935",
                                    "stockName": "삼성전자우",
                                    "closePriceRaw": "75000",
                                    "fluctuationsRatio": "1.2",
                                    "accumulatedTradingVolumeRaw": "100000",
                                    "accumulatedTradingValueRaw": "7500000000",
                                    "marketValueRaw": "60000000000000",
                                },
                            ]
                        },
                    )
                return _FakeResp(200, {"stocks": []})
            if "up/KOSPI" in url:
                return _FakeResp(
                    200,
                    {
                        "stocks": [
                            {
                                "itemCode": "009470",
                                "stockName": "삼화전기",
                                "closePriceRaw": "28350",
                                "fluctuationsRatio": "23.80",
                                "accumulatedTradingVolumeRaw": "294361",
                                "accumulatedTradingValueRaw": "8094000000",
                                "marketValueRaw": "187501797000",
                                "tradeStopType": {"name": "TRADING"},
                            }
                        ]
                    },
                )
            return _FakeResp(404, {})

    uni = fetch_naver_kospi_universe(session=_FakeSession())
    assert len(uni) == 1  # 삼성전자는 >20조 제외, 삼성전자우는 우선주 제외, 삼화전기 통과
    assert uni[0]["code"] == "009470"

    # KIS ranking/fluctuation 실패 시 Naver TOP 20 자동 폴백 확인
    kis = KISProvider()
    kis.app_key = "TEST_KEY"
    kis.app_secret = "TEST_SEC"
    kis._session = _FakeSession()
    kis._request_get = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("HTTP 500"))
    top = kis.get_top_gainers(top_n=10)
    assert len(top) == 1
    assert top[0]["code"] == "009470"
    assert top[0]["chg_pct"] == 23.8

    # fchart XML 파싱 (종목 + KOSPI 지수)
    xml_stock = """<?xml version="1.0" encoding="EUC-KR"?>
    <protocol><chartdata symbol="005930">
      <item data="20261126|172900|176700|170700|171500|13966982" />
      <item data="20261127|171200|179900|169000|178000|13717008" />
    </chartdata></protocol>"""
    df_s = parse_naver_fchart_xml(xml_stock, bars=10, is_index=False)
    assert list(df_s["date"]) == ["2026-11-26", "2026-11-27"]
    assert float(df_s.iloc[-1]["close"]) == 178000.0

    # KIND 업종 HTML 파싱
    kind_html = """<table>
      <tr><th>회사명</th><th>시장구분</th><th>종목코드</th><th>업종</th></tr>
      <tr><td>삼성전자</td><td>유가</td><td>005930</td><td>통신 및 방송 장비 제조업</td></tr>
      <tr><td>이상특수</td><td>유가</td><td>0220W0</td><td>기타</td></tr>
    </table>"""
    sec_map = parse_kind_sector_html(kind_html)
    assert sec_map == {"005930": "통신 및 방송 장비 제조업"}


def test_naver_supply_and_scan_diagnostic_summary(tmp_path) -> None:
    from notify.telegram_bot import format_scan_diagnostic_summary
    from providers.naver_fallback import parse_naver_integration_supply

    sup = parse_naver_integration_supply(
        {
            "dealTrendInfos": [
                {"bizdate": "20261127", "foreignerPureBuyQuant": "+1,200", "organPureBuyQuant": "+300"},
                {"bizdate": "20261126", "foreignerPureBuyQuant": "-100", "organPureBuyQuant": "+400"},
                {"bizdate": "20261125", "foreignerPureBuyQuant": "+50", "organPureBuyQuant": "-10"},
            ]
        },
        days=5,
        end_date="2026-11-27",
    )
    assert sup is not None
    assert sup["frgn_today"] == 1200
    assert sup["frgn_3d"] == 1150
    assert sup["orgn_3d"] == 690
    assert sup["pos_days_5d"] == 3

    # 수급만 부족해 근접 탈락한 종목이 near_misses 및 진단 요약에 포함되는지 확인
    dates = _trading_dates(160, end="2026-11-27")
    df_a = _make_track_a_vcp_df(dates)
    sup_bad = {"frgn_today": -5_000, "orgn_today": -2_000, "frgn_3d": -10_000, "orgn_3d": -5_000, "total_5d": -15_000, "pos_days_5d": 0, "intraday_pending": False}
    provider = MockProvider(
        universe=[{"code": "100010", "name": "근접테스트", "marcap": 600_000_000_000, "trading_val": float(df_a.iloc[-1]["amount"]), "price": float(df_a.iloc[-1]["close"]), "chg_pct": 4.2}],
        ohlcv_map={"100010": df_a},
        supply_map={"100010": sup_bad},
        index_df=_make_index_df(dates, weak=False),
    )
    res = run_scan(
        provider=provider,
        storage=StorageRepo(data_dir=tmp_path),
        now_kst=datetime(2026, 11, 27, 15, 35, tzinfo=KST),
        dry_run=True,
        send_notifications=False,
    )
    assert len(res["signals"]) == 0
    assert len(res["near_misses"]) == 1
    assert res["near_misses"][0]["code"] == "100010"

    summary_txt = format_scan_diagnostic_summary(res)
    assert "KOSPI 차트 매수픽 점검" in summary_txt
    assert "근접테스트" in summary_txt


def test_main_scan_latest_trading_day_cli(monkeypatch) -> None:
    import main_scan

    dates = _trading_dates(160, end="2026-11-27")
    df_a = _make_track_a_vcp_df(dates)
    sup_good = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4, "intraday_pending": False}
    provider = MockProvider(
        universe=[{"code": "100010", "name": "주말점검주", "marcap": 600_000_000_000, "trading_val": float(df_a.iloc[-1]["amount"]), "price": float(df_a.iloc[-1]["close"]), "chg_pct": 4.2}],
        ohlcv_map={"100010": df_a},
        supply_map={"100010": sup_good},
        index_df=_make_index_df(dates, weak=False),
    )
    provider.is_trading_day = lambda _d=None: False
    sent_msgs: list[str] = []

    class _FakeNotifier:
        def __init__(self, dry_run: bool = False):
            self.dry_run = dry_run

        def send_signal_alert(self, _sig) -> bool:
            return True

        def send_text(self, text: str) -> bool:
            sent_msgs.append(text)
            return True

    monkeypatch.setattr(main_scan, "create_provider", lambda provider_name=None, as_of_date=None: provider)
    monkeypatch.setattr(main_scan, "TelegramNotifier", _FakeNotifier)
    rc = main_scan.main(["--dry-run", "--notify-summary", "--latest-trading-day"])
    assert rc == 0
    assert provider.as_of_date == "2026-11-27"
    assert len(sent_msgs) == 1
    assert "주말점검주" in sent_msgs[0]


def test_kis_reconnect_empty_date_and_scanner_error_isolation(tmp_path) -> None:
    """KIS 소켓 끊김 재시도, 빈 stck_bsop_date 방어, 수급 Naver 폴백 및 스캐너 종목 예외 격리를 검증한다."""
    import time
    from types import SimpleNamespace
    import requests as req_lib
    import providers.kis_provider as kis_mod
    from notify.telegram_bot import TelegramNotifier, format_scan_diagnostic_summary
    from providers.kis_provider import KISProvider

    orig_sleep = kis_mod.time.sleep
    kis_mod.time.sleep = lambda _s: None
    try:
        # 1. 스레드 로컬 세션에서 Keep-Alive 끊김(ConnectionError) 발생 시 세션 초기화 후 재시도 성공 확인
        kis = KISProvider(as_of_date="2026-11-27")
        kis.app_key = "KEY"
        kis.app_secret = "SEC"
        kis._token = "TOK"
        kis._token_expire_ts = time.time() + 3600.0
        kis._token_issued_date_kst = "2026-11-27"

        sessions_created: list[Any] = []

        class _FlakySession:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.closed = False

            def get(self, url, headers=None, params=None, timeout=12.0):
                if self.idx == 0:
                    raise req_lib.ConnectionError("RemoteDisconnected simulated")
                return SimpleNamespace(status_code=200, json=lambda: {"rt_cd": "0", "output": {"recovered": self.idx}})

            def close(self) -> None:
                self.closed = True

        orig_session_cls = kis_mod.requests.Session

        def _new_session():
            s = _FlakySession(len(sessions_created))
            sessions_created.append(s)
            return s

        kis_mod.requests.Session = _new_session  # type: ignore[misc,assignment]
        try:
            res_net = kis._request_get("/uapi/test", "TR_NET", {})
        finally:
            kis_mod.requests.Session = orig_session_cls  # type: ignore[misc]
        assert res_net["output"]["recovered"] == 1
        assert len(sessions_created) == 2
        assert sessions_created[0].closed is True

        # 2. get_daily_ohlcv / get_index_ohlcv가 빈 날짜 또는 0원 행만 받아도 ValueError/KeyError 없이 동작
        kis_empty = KISProvider(as_of_date="2026-11-27")
        kis_empty.app_key = "KEY"
        kis_empty.app_secret = "SEC"
        kis_empty._request_get = lambda *_a, **_kw: {"rt_cd": "0", "output2": [{"stck_bsop_date": "", "stck_clpr": "0"}]}  # type: ignore[method-assign]
        empty_df = kis_empty.get_daily_ohlcv("005930", bars=60)
        assert empty_df.empty
        assert list(empty_df.columns) == ["date", "open", "high", "low", "close", "volume", "amount"]

        # 3. KIS get_investor_supply 실패 시 Naver integration API 폴백 확인
        def _raise_kis(*_a, **_kw):
            raise RuntimeError("KIS supply outage")

        kis_empty._request_get = _raise_kis  # type: ignore[method-assign]
        kis_empty._session = SimpleNamespace(
            get=lambda url, headers=None, timeout=8.0: SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "dealTrendInfos": [
                        {"bizdate": "20261126", "foreignerPureBuyQuant": "+1000", "organPureBuyQuant": "+500"},
                        {"bizdate": "20261127", "foreignerPureBuyQuant": "+2000", "organPureBuyQuant": "+1500"},
                    ]
                },
            )
        )
        sup_fb = kis_empty.get_investor_supply("005930", days=5, end_date="2026-11-27")
        assert sup_fb["frgn_today"] == 2000
        assert sup_fb["orgn_today"] == 1500
        assert sup_fb["total_5d"] == 5000

        # 4. run_scan 병렬 실행 중 1개 종목 예외가 전체 스캔을 중단시키지 않고 inspect_errors에 격리·집계됨
        dates = _trading_dates(160, end="2026-11-27")
        good_df = _make_track_a_vcp_df(dates)
        sup_good = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4, "intraday_pending": False}
        flaky_prov = MockProvider(
            universe=[
                {"code": "000001", "name": "에러종목", "market": "KOSPI", "marcap": 500_000_000_000, "trading_val": 20_000_000_000, "price": 10_000, "chg_pct": 4.0},
                {"code": "000002", "name": "정상종목", "market": "KOSPI", "marcap": 500_000_000_000, "trading_val": float(good_df["amount"].iloc[-1]), "price": float(good_df["close"].iloc[-1]), "chg_pct": 4.5},
            ],
            ohlcv_map={"000001": good_df.copy(), "000002": good_df},
            supply_map={"000001": sup_good, "000002": sup_good},
            index_df=_make_index_df(dates, weak=False),
        )
        flaky_prov.provider_name = "kis"
        orig_safety = flaky_prov.get_safety_status

        def _flaky_safety(code: str) -> dict[str, Any]:
            if code == "000001":
                raise RuntimeError("broken ticker payload")
            return orig_safety(code)

        flaky_prov.get_safety_status = _flaky_safety  # type: ignore[method-assign]
        res_scan = run_scan(
            provider=flaky_prov,
            storage=StorageRepo(data_dir=tmp_path),
            notifier=TelegramNotifier(dry_run=True),
            now_kst=datetime(2026, 11, 27, 15, 35, tzinfo=KST),
            dry_run=True,
            send_notifications=False,
        )
        assert res_scan["stats"]["inspect_errors"] == 1
        assert res_scan["stats"]["matched_count"] == 1
        assert len(res_scan["error_samples"]) == 1
        assert "에러종목(000001)" in res_scan["error_samples"][0]
        err_summary = format_scan_diagnostic_summary(res_scan)
        assert "오류 1건" in err_summary
        assert "점검 중 예외 종목" in err_summary
    finally:
        kis_mod.time.sleep = orig_sleep


def test_track_c_stop_track_b_msg_kis_ohlcv_fallback_and_monday_bootstrap(tmp_path) -> None:
    """Track C 스윙 손절 보정, Track B 문구, KIS 500 Naver 폴백 및 월요일 자동학습 부트스트랩을 검증한다."""
    from types import SimpleNamespace
    import main_analyze as ma_mod
    from engines.bootstrap_learner import run_bootstrap_learning
    from providers.kis_provider import KISProvider
    from strategies.track_b_pullback import evaluate_track_b
    from strategies.track_c_turnaround import evaluate_track_c

    dates = _trading_dates(160, end="2026-11-27")
    sup_2d = {"frgn_today": 10_000, "orgn_today": 5_000, "frgn_3d": 20_000, "orgn_3d": 10_000, "total_5d": 35_000, "pos_days_5d": 3, "intraday_pending": False}

    # 1. Track C: 10일 박스 최저가가 -15% 이상 깊어도 당일 60MA 돌파 스윙봉이면 손절선을 허용 상한 이내로 타이트 정렬
    from config.settings import settings

    df_c = _make_track_c_turnaround_df(dates)
    vma_c = float(compute_indicators(df_c).iloc[-1]["vol_ma20_prev"])
    df_c.loc[df_c.index[-1], "volume"] = round(vma_c * (settings.track_c_breakout_vol_ratio_min + 0.08))
    df_c.loc[df_c.index[-1], "amount"] = float(df_c.loc[df_c.index[-1], "close"]) * float(df_c.loc[df_c.index[-1], "volume"])
    df_c.loc[len(df_c) - 8, "low"] = 23_000.0  # box_low_10d ~ -21.8% 아래
    res_c = evaluate_track_c(compute_indicators(df_c), sup_2d)
    assert res_c["passed"] is True, res_c["failed_reasons"]
    close_c = float(df_c.iloc[-1]["close"])
    assert ((close_c - float(res_c["invalidation_raw"])) / close_c * 100.0) <= settings.track_c_max_risk_pct

    # 2. Track B: 조정 중 기준봉 중심 이탈 후 종가 회복 시 '조정 중 기준봉 중심(...) 이탈' 표기 확인
    df_b = _make_track_b_pullback_df(dates)
    anchor_i = len(df_b) - 6
    anchor_mid = (float(df_b.loc[anchor_i, "open"]) + float(df_b.loc[anchor_i, "close"])) / 2.0
    dip_idx = len(df_b) - 3
    dip_c = round_to_tick(anchor_mid * 0.90)
    df_b.loc[dip_idx, ["open", "high", "low", "close"]] = [dip_c, dip_c, dip_c, dip_c]
    res_b = evaluate_track_b(compute_indicators(df_b), sup_2d)
    assert res_b["passed"] is False
    assert any("조정 중 기준봉 중심" in r for r in res_b["failed_reasons"]), res_b["failed_reasons"]

    # 3. KISProvider.get_daily_ohlcv 500 예외 시 Naver fchart 자동 폴백
    kis = KISProvider(as_of_date="2026-11-27")
    kis.app_key = "KEY"
    kis.app_secret = "SEC"
    kis._request_get = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("HTTP 500"))  # type: ignore[method-assign]
    xml_body = """<?xml version="1.0" encoding="EUC-KR"?>
    <protocol><chartdata symbol="002310">
      <item data="20261126|10000|10300|9900|10200|50000" />
      <item data="20261127|10200|10500|10100|10400|60000" />
    </chartdata></protocol>"""
    kis._session = SimpleNamespace(
        get=lambda *_a, **_kw: SimpleNamespace(status_code=200, content=xml_body.encode("euc-kr"))
    )
    fb_ohlcv = kis.get_daily_ohlcv("002310", bars=5)
    assert len(fb_ohlcv) == 2
    assert float(fb_ohlcv.iloc[-1]["close"]) == 10400.0

    # 4. update_error_logs / analyze_top20 개별 종목 오류 격리 및 top20_history 보존 부트스트랩 검증
    store = StorageRepo(data_dir=tmp_path)
    store.upsert_top20_day({"date": dates[-1], "top20_count": 20, "hit_count": 3, "miss_count": 17, "hit_rate_pct": 15.0, "hits": [{"code": "PRESERVED"}], "misses": []})
    store.upsert_signal({
        "signal_id": "20261120_000001_A",
        "signal_date": dates[-5],
        "code": "000001",
        "name": "오류시그널",
        "market": "KOSPI",
        "track": "TRACK_A_VCP",
        "entry_price": 10000,
        "rr_geometry": {"invalidation_ref_price": 9500, "risk_pct": 5.0},
        "tracking": {"status": "ACTIVE"},
    })
    df_a = _make_track_a_vcp_df(dates)
    prov = MockProvider(
        universe=[{"code": "100010", "name": "알파테스트", "marcap": 600_000_000_000, "trading_val": float(df_a.iloc[-1]["amount"]), "price": float(df_a.iloc[-1]["close"]), "chg_pct": 4.2}],
        ohlcv_map={"100010": df_a},
        supply_map={"100010": sup_2d},
        index_df=_make_index_df(dates, weak=False),
        top_gainers=[
            {"code": "000001", "name": "실패TOP", "market": "KOSPI", "chg_pct": 12.0, "trading_val": 5e9, "marcap": 5e11},
            {"code": "100010", "name": "알파테스트", "market": "KOSPI", "chg_pct": 4.2, "trading_val": float(df_a.iloc[-1]["amount"]), "marcap": 6e11},
        ],
    )
    orig_daily = prov.get_daily_ohlcv

    def _flaky_daily(code: str, bars: int = 150, end_date: str | None = None):
        if str(code).zfill(6) == "000001":
            raise RuntimeError("broken 500 ticker")
        return orig_daily(code, bars=bars, end_date=end_date)

    prov.get_daily_ohlcv = _flaky_daily  # type: ignore[method-assign]
    err_out = update_error_logs(provider=prov, storage=store, as_of_date=dates[-1])
    assert err_out["updated"] == 0  # 예외 종목 스킵 후 정상 종료
    top_out = analyze_top20(provider=prov, storage=store, as_of_date=dates[-1])
    assert top_out["summary"]["date"] == dates[-1]
    assert len(top_out["summary"]["misses"]) == 1  # 실패TOP 스킵, 알파테스트 정상 처리

    # existing_top20_dates 보존 검증
    preserved_date = dates[-2]
    store.upsert_top20_day({"date": preserved_date, "top20_count": 20, "hit_count": 9, "miss_count": 11, "hit_rate_pct": 45.0, "hits": [{"code": "KEEPME"}], "misses": []})
    run_bootstrap_learning(provider=prov, storage=store, lookback_days=10, max_stocks=10)
    kept_day = next(d for d in store.load_top20_doc()["history"] if d["date"] == preserved_date)
    assert kept_day["hits"][0]["code"] == "KEEPME"

    # main_analyze --bootstrap-if-empty: top20_history가 있어도 BOOTSTRAP/COMPLETED 시그널이 0건이면 자동 부트스트랩 실행
    store2 = StorageRepo(data_dir=tmp_path / "ma")
    store2.upsert_top20_day({"date": dates[-1], "top20_count": 1, "hit_count": 0, "miss_count": 1, "hit_rate_pct": 0.0, "hits": [], "misses": []})
    boot_called = {"n": 0}
    orig_repo = ma_mod.default_repo
    orig_create = ma_mod.create_provider
    orig_boot = ma_mod.run_bootstrap_learning
    orig_err = ma_mod.update_error_logs
    orig_top = ma_mod.analyze_top20
    orig_learn = ma_mod.run_auto_learning
    try:
        ma_mod.default_repo = store2
        ma_mod.create_provider = lambda **_kw: prov
        def _fake_boot(**_kw):
            boot_called["n"] += 1
            return {"signals_created": 2, "error_completed": 1}
        ma_mod.run_bootstrap_learning = _fake_boot
        ma_mod.update_error_logs = lambda **_kw: {"updated": 0, "completed": 0, "details": []}
        ma_mod.analyze_top20 = lambda **_kw: {"summary": {"date": dates[-1], "hit_count": 0, "top20_count": 0, "hit_rate_pct": 0.0, "hits": [], "misses": []}, "pattern_entries_added": 0}
        ma_mod.run_auto_learning = lambda **_kw: {"sample_counts": {"effective_completed": 1}, "phase4_policy": {"phase4_active": False}}
        rc = ma_mod.main(["--bootstrap-if-empty", "--no-notify", "--force"])
        assert rc == 0
        assert boot_called["n"] == 1
    finally:
        ma_mod.default_repo = orig_repo
        ma_mod.create_provider = orig_create
        ma_mod.run_bootstrap_learning = orig_boot
        ma_mod.update_error_logs = orig_err
        ma_mod.analyze_top20 = orig_top
        ma_mod.run_auto_learning = orig_learn


def test_backup_cron_idempotency_and_closing_briefing_isolation(tmp_path) -> None:
    """백업 크론 중복 실행 시 스킵(--skip-if-done-today / --skip-if-sent-today) 및 종가 브리핑 오류 격리를 검증한다."""
    import main_analyze as ma_mod
    import main_weekly as mw_mod
    from engines.closing_picker import build_and_send_closing_briefing

    today_kst = datetime.now(tz=KST).strftime("%Y-%m-%d")

    # 1. main_analyze --skip-if-done-today: 오늘 분석·학습 완료 이력 존재 시 create_provider 호출 없이 스킵
    store_a = StorageRepo(data_dir=tmp_path / "ana")
    store_a.upsert_top20_day({"date": today_kst, "top20_count": 20, "hit_count": 1, "miss_count": 19, "hit_rate_pct": 5.0, "hits": [], "misses": []})
    lp_a = store_a.load_learning_profile()
    lp_a["daily_history"] = [{"date": today_kst, "effective_completed": 10}]
    store_a.save_learning_profile(lp_a)

    orig_a_repo = ma_mod.default_repo
    orig_a_create = ma_mod.create_provider
    called = {"provider": 0}
    try:
        ma_mod.default_repo = store_a
        ma_mod.create_provider = lambda **_kw: called.__setitem__("provider", called["provider"] + 1)
        rc_a = ma_mod.main(["--bootstrap-if-empty", "--skip-if-done-today"])
        assert rc_a == 0
        assert called["provider"] == 0
    finally:
        ma_mod.default_repo = orig_a_repo
        ma_mod.create_provider = orig_a_create

    # 2. main_weekly --skip-if-sent-today: 당일 이미 발송된 경우 중복 리포트/전송 생략
    store_w = StorageRepo(data_dir=tmp_path / "wk")
    lp_w = store_w.load_learning_profile()
    lp_w["last_weekly_report_date"] = today_kst
    store_w.save_learning_profile(lp_w)
    orig_w_repo = mw_mod.default_repo
    orig_w_build = mw_mod.build_weekly_report
    wk_called = {"build": 0}
    try:
        mw_mod.default_repo = store_w
        mw_mod.build_weekly_report = lambda **_kw: wk_called.__setitem__("build", wk_called["build"] + 1) or {}
        rc_w = mw_mod.main(["--skip-if-sent-today"])
        assert rc_w == 0
        assert wk_called["build"] == 0
    finally:
        mw_mod.default_repo = orig_w_repo
        mw_mod.build_weekly_report = orig_w_build

    # 3. build_and_send_closing_briefing: 1종목 예외가 전체 브리핑을 중단시키지 않음
    dates = _trading_dates(160, end="2026-11-27")
    df_a = _make_track_a_vcp_df(dates)
    sup_good = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4, "intraday_pending": False}
    store_c = StorageRepo(data_dir=tmp_path / "close")
    for code, name in (("000001", "실패종목"), ("100010", "정상종목")):
        store_c.upsert_signal({
            "signal_id": f"20261127_{code}_A",
            "signal_date": "2026-11-27",
            "origin": "LIVE",
            "market": "KOSPI",
            "code": code,
            "name": name,
            "track": "TRACK_A_VCP",
            "entry_price": int(round(float(df_a["close"].iloc[-1]))),
            "max_entry_price": int(round(float(df_a["close"].iloc[-1]) * 1.02)),
            "rr_geometry": {"invalidation_ref_price": int(round(float(df_a["close"].iloc[-1]) * 0.95)), "risk_pct": 5.0, "nearest_resistance_price": None, "clear_upside_pct": 25.0, "projected_rr": 5.0, "is_blue_sky": True},
            "snapshot": {"marcap_uk": 5000.0},
            "tracking": {"status": "ACTIVE"},
        })
    prov_c = MockProvider(
        universe=[{"code": "100010", "name": "정상종목", "marcap": 5e11, "trading_val": float(df_a["amount"].iloc[-1]), "price": float(df_a["close"].iloc[-1]), "chg_pct": 4.2}],
        ohlcv_map={"100010": df_a},
        supply_map={"100010": sup_good},
        index_df=_make_index_df(dates, weak=False),
    )
    orig_safe = prov_c.get_safety_status
    prov_c.get_safety_status = lambda code: (_ for _ in ()).throw(RuntimeError("500")) if code == "000001" else orig_safe(code)  # type: ignore[method-assign]
    brief = build_and_send_closing_briefing(
        provider=prov_c,
        storage=store_c,
        now_kst=datetime(2026, 11, 27, 15, 5, tzinfo=KST),
        send_notifications=False,
    )
    assert brief["already_sent"] is False
    assert (len(brief["qualified"]) + len(brief["invalidated"])) == 1


def test_main_analyze_delayed_cron_catchup_and_holiday_skip(tmp_path) -> None:
    """자정 넘어 새벽 실행 시 미완료 직전 거래일은 자동 소급 복구하고, 이미 완료된 공휴일은 정상 스킵함을 검증한다."""
    import main_analyze as ma_mod

    store = StorageRepo(data_dir=tmp_path)
    dates = _trading_dates(40, end="2025-12-08")
    idx_df = _make_index_df(dates, weak=False)
    prev_day = dates[-1]  # 2025-12-08 (always past relative to today_kst)

    class _FakeDelayedProvider(MockProvider):
        def is_trading_day(self, date_str: str | None = None) -> bool:
            return False

    fake_prov = _FakeDelayedProvider(universe=[], ohlcv_map={}, supply_map={}, index_df=idx_df)

    orig_repo = ma_mod.default_repo
    orig_create = ma_mod.create_provider
    orig_err = ma_mod.update_error_logs
    orig_top = ma_mod.analyze_top20
    orig_learn = ma_mod.run_auto_learning
    calls = {"top": 0, "learn": 0}
    try:
        ma_mod.default_repo = store
        ma_mod.create_provider = lambda **_kw: fake_prov
        ma_mod.update_error_logs = lambda **_kw: {"updated": 0, "completed": 0, "details": []}

        def _fake_top(**_kw):
            calls["top"] += 1
            store.upsert_top20_day({"date": prev_day, "top20_count": 20, "hit_count": 0, "miss_count": 20, "hit_rate_pct": 0.0, "hits": [], "misses": []})
            return {"summary": {"date": prev_day, "hit_count": 0, "top20_count": 20, "hit_rate_pct": 0.0, "hits": [], "misses": []}, "pattern_entries_added": 0}

        def _fake_learn(**_kw):
            calls["learn"] += 1
            lp = store.load_learning_profile()
            lp["daily_history"] = [{"date": prev_day, "effective_completed": 1}]
            store.save_learning_profile(lp)
            return {"sample_counts": {"effective_completed": 1}, "phase4_policy": {"phase4_active": False}}

        ma_mod.analyze_top20 = _fake_top
        ma_mod.run_auto_learning = _fake_learn

        # 1) 직전 거래일 분석 미완료 + 비개장/새벽 구간 -> 자동 소급 실행
        rc1 = ma_mod.main(["--no-notify"])
        assert rc1 == 0
        assert calls["top"] == 1
        assert calls["learn"] == 1

        # 2) 직전 거래일 이미 완료된 상태에서 공휴일/새벽 재호출 -> 중복 실행 없이 스킵
        rc2 = ma_mod.main(["--no-notify"])
        assert rc2 == 0
        assert calls["top"] == 1
    finally:
        ma_mod.default_repo = orig_repo
        ma_mod.create_provider = orig_create
        ma_mod.update_error_logs = orig_err
        ma_mod.analyze_top20 = orig_top
        ma_mod.run_auto_learning = orig_learn


def test_security_override_log_masking_storage_compact_and_loop_cache(tmp_path, monkeypatch) -> None:
    """보안(Secret 오버라이드·로그 마스킹), 저장소 경량화·캐싱, 루프 유니버스 캐시 회귀 검증."""
    from config.settings import (
        STRATEGY_EXTRA_PARAMS,
        Settings,
        apply_strategy_params_override,
        export_current_strategy_params_dict,
        get_strategy_param,
        sanitize_public_log,
    )
    from engines.scanner import _LoopSessionCacheProvider

    # 1. Secret 전략 파라미터 오버라이드 & 공개 중립 기본값 확인 (격리된 Settings 인스턴스로 전역 오염 방지)
    iso = Settings()
    assert iso.min_projected_rr == 2.5
    assert iso.min_turnover_marcap_ratio_pct == 1.5
    assert iso.track_a_vcp_ratio_max == 0.80
    exported = export_current_strategy_params_dict(iso)
    assert "min_projected_rr" in exported and "track_a_vcp_ratio_max" in exported
    assert apply_strategy_params_override("{bad-json", target=iso) is False
    orig_extra = dict(STRATEGY_EXTRA_PARAMS)
    try:
        ok = apply_strategy_params_override(
            '{"min_projected_rr": 2.9, "min_turnover_marcap_ratio_pct": 1.8, "track_a_vcp_ratio_max": 0.77, "weak_regime_index_drop_pct": -2.5, "extra_params": {"custom_flag": 42}}',
            target=iso,
        )
        assert ok is True
        assert iso.min_projected_rr == 2.9
        assert iso.min_turnover_marcap_ratio_pct == 1.8
        assert iso.track_a_vcp_ratio_max == 0.77
        assert iso.weak_regime_index_drop_pct == -2.5
        assert get_strategy_param("custom_flag") == 42
    finally:
        STRATEGY_EXTRA_PARAMS.clear()
        STRATEGY_EXTRA_PARAMS.update(orig_extra)

    # 2. 공개 로그 민감정보 마스킹 (텔레그램 봇 토큰 URL, Bearer JWT, KIS 키·환경변수)
    monkeypatch.setenv("KIS_APP_SECRET", "SUPER_SECRET_VALUE_9999")
    raw_err = (
        "HTTPSConnectionPool: https://api.telegram.org/bot123456:ABCdef_XYZ987654/sendMessage "
        "Authorization=Bearer eyJhbGciOiJIUzI1NiJ9.payload123456 "
        "appsecret=inline_secret_123 raw=SUPER_SECRET_VALUE_9999"
    )
    masked = sanitize_public_log(raw_err)
    assert "ABCdef_XYZ987654" not in masked
    assert "eyJhbGciOiJIUzI1NiJ9" not in masked
    assert "inline_secret_123" not in masked
    assert "SUPER_SECRET_VALUE_9999" not in masked
    assert "***REDACTED***" in masked

    # 3. 저장소 경량화 (컴팩트 JSON + 90일/600건/500시그널 정리 + ACTIVE 보존 + mtime 캐시)
    store = StorageRepo(data_dir=tmp_path)
    base_d = date(2025, 1, 1)
    for i in range(95):
        d_str = (base_d + timedelta(days=i)).strftime("%Y-%m-%d")
        store.upsert_top20_day({"date": d_str, "top20_count": 20, "hit_count": 1, "miss_count": 19, "hit_rate_pct": 5.0, "hits": [], "misses": []})
    top_doc = store.load_top20_doc()
    assert len(top_doc["history"]) == 90
    raw_top_txt = store.top20_path.read_text(encoding="utf-8")
    assert "\n  " not in raw_top_txt  # 컴팩트 JSON 확인

    entries = [{"date": "2026-12-01", "code": f"{i:06d}", "name": f"P{i}", "tags": ["GAP_BREAKAWAY"]} for i in range(620)]
    store.append_pattern_entries(entries)
    assert len(store.load_pattern_doc()["patterns"]) == 600
    assert "\n  " not in store.pattern_path.read_text(encoding="utf-8")

    # ACTIVE 1건 + COMPLETED 505건 -> 총 500건 유지하면서 ACTIVE 반드시 보존
    store.upsert_signal({"signal_id": "20250101_000001_A", "signal_date": "2025-01-01", "code": "000001", "tracking": {"status": "ACTIVE"}})
    sigs_bulk = store.load_signals_doc()["signals"]
    for i in range(505):
        sigs_bulk.append({"signal_id": f"20260101_{i + 10:06d}_B", "signal_date": "2026-01-01", "code": f"{i + 10:06d}", "tracking": {"status": "COMPLETED"}})
    doc_sig = store.load_signals_doc()
    doc_sig["signals"] = store._prune_signals(sigs_bulk, max_signals=500)
    store.save_signals_doc(doc_sig)
    saved_sigs = store.get_signals()
    assert len(saved_sigs) == 500
    assert any(s["signal_id"] == "20250101_000001_A" for s in saved_sigs)

    # signals_cache 전달 시 쿨다운 정상 작동 확인
    in_cd, _ = store.is_in_cooldown("000001", "2025-01-01", trading_dates=["2025-01-01"], signals_cache=saved_sigs)
    assert in_cd is True

    # 4. _LoopSessionCacheProvider 유니버스 TTL 캐시 & 세션 전환 초기화 검증
    uni_calls = {"n": 0}
    dates = _trading_dates(30, end="2026-12-09")
    inner_prov = MockProvider(
        universe=[{"code": "005930", "name": "삼성전자", "marcap": 4e14, "trading_val": 5e11, "price": 70000, "chg_pct": 2.0}],
        ohlcv_map={},
        supply_map={},
        index_df=_make_index_df(dates),
    )
    orig_get_u = inner_prov.get_universe

    def _counted_u(min_cap=None, max_cap=None):
        uni_calls["n"] += 1
        return orig_get_u(min_cap=min_cap, max_cap=max_cap)

    inner_prov.get_universe = _counted_u  # type: ignore[method-assign]
    cached_prov = _LoopSessionCacheProvider(inner_prov)
    cached_prov._maybe_reset_on_transition(datetime(2026, 12, 9, 10, 0, tzinfo=KST))
    assert len(cached_prov.get_universe()) == 1
    assert len(cached_prov.get_universe()) == 1
    assert uni_calls["n"] == 1
    # 세션 전환(REGULAR -> AFTERMARKET) 시 유니버스 캐시 + 내부 provider 캐시 자동 초기화
    cleared = {"n": 0}
    inner_prov.clear_runtime_caches = lambda: cleared.__setitem__("n", cleared["n"] + 1)  # type: ignore[attr-defined]
    cached_prov._maybe_reset_on_transition(datetime(2026, 12, 9, 16, 0, tzinfo=KST))
    assert cleared["n"] == 1
    assert len(cached_prov.get_universe()) == 1
    assert uni_calls["n"] == 2

    # 5. KIS HTTP 500 EGW00123 토큰 만료 갱신 + HTTP 500 EGW00201 백오프 + TP 역전 방지 검증
    from types import SimpleNamespace
    import providers.kis_provider as kis_mod
    from providers.kis_provider import KISProvider

    kis500 = KISProvider()
    kis500.app_key = "k"
    kis500.app_secret = "s"
    kis500._token = "OLD_TOK"
    kis500._token_expire_ts = 9_999_999_999.0
    tok_refreshes = {"n": 0}
    req_seq = {"n": 0}

    def _fake_tok(force_refresh: bool = False) -> str:
        if force_refresh:
            tok_refreshes["n"] += 1
            kis500._token = f"NEW_TOK_{tok_refreshes['n']}"
        return kis500._token

    class _Http500Sess:
        def get(self, url, headers=None, params=None, timeout=12.0):
            req_seq["n"] += 1
            if req_seq["n"] == 1:
                return SimpleNamespace(status_code=500, json=lambda: {"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "rate"})
            if req_seq["n"] == 2:
                return SimpleNamespace(status_code=500, json=lambda: {"rt_cd": "1", "msg_cd": "EGW00123", "msg1": "expired"})
            assert headers and headers.get("authorization") == "Bearer NEW_TOK_1"
            return SimpleNamespace(status_code=200, json=lambda: {"rt_cd": "0", "output": {"ok": True}})

    monkeypatch.setattr(kis_mod.time, "sleep", lambda _s: None)
    kis500._ensure_token = _fake_tok  # type: ignore[method-assign]
    kis500._session = _Http500Sess()
    out500 = kis500._request_get("/uapi/test", "TR500", {})
    assert out500["output"]["ok"] is True
    assert tok_refreshes["n"] == 1

    # TP1 < TP2 <= 저항 단조 정렬 확인 (저리스크 블루스카이 & <3R 저항주)
    sig_low_risk = {
        "name": "저리스크주", "code": "000080", "market": "KOSPI", "session": "REGULAR",
        "track": "TRACK_D_DYNAMIC_DNA", "track_label": "Track D", "entry_price": 16920, "max_entry_price": 17420,
        "rr_geometry": {"invalidation_ref_price": 16520, "risk_pct": 2.36, "nearest_resistance_price": None, "clear_upside_pct": 30.0, "projected_rr": 12.71, "is_blue_sky": True},
        "snapshot": {"market": "KOSPI", "chg_pct": 2.1, "marcap_uk": 11000.0, "atr14_pct": 2.3, "rs_20d_diff": 2.0, "vol_ratio_20d": 200.0, "frgn_3d": 10, "orgn_3d": 20, "obv_trend": "우상향", "market_regime": "NORMAL"},
    }
    msg_lr = format_signal_message(sig_low_risk)
    assert "TP1 18,120원(3R" in msg_lr and "TP2 18,270원(+8%)" in msg_lr

    sig_tight_res = {
        "name": "근접저항주", "code": "005810", "market": "KOSPI", "session": "AFTERMARKET",
        "track": "TRACK_D_DYNAMIC_DNA", "track_label": "Track D", "entry_price": 36200, "max_entry_price": 36400,
        "rr_geometry": {"invalidation_ref_price": 34600, "risk_pct": 4.42, "nearest_resistance_price": 40600, "clear_upside_pct": 12.15, "projected_rr": 2.75, "is_blue_sky": False},
        "snapshot": {"market": "KOSPI", "chg_pct": 4.5, "marcap_uk": 5000.0, "atr14_pct": 2.8, "rs_20d_diff": 6.0, "vol_ratio_20d": 500.0, "frgn_3d": 10, "orgn_3d": 20, "obv_trend": "우상향", "market_regime": "NORMAL"},
    }
    msg_tr = format_signal_message(sig_tight_res)
    assert "저항·목표 40,600원" in msg_tr and "41,000원" not in msg_tr


def test_offline_network_guard_and_state_json_validator(tmp_path):
    """오프라인 테스트 네트워크 차단 가드 및 커밋 전 JSON 무결성·LIVE 보존 검증기 테스트."""
    import json
    import pytest
    import requests
    from scripts.validate_state_json import validate_data_dir

    # 1) 오프라인 가드: 외부 실요청 차단 검증
    with pytest.raises(RuntimeError, match="Offline test blocked real HTTP request"):
        requests.get("https://example.com/should-be-blocked", timeout=1)

    # 2) 정상 JSON 검증 통과
    d_ok = tmp_path / "ok_data"
    d_ok.mkdir()
    (d_ok / "signals_log.json").write_text(json.dumps({"signals": [{"origin": "LIVE", "code": "005930"}]}), encoding="utf-8")
    (d_ok / "top20_history.json").write_text(json.dumps({"history": []}), encoding="utf-8")
    (d_ok / "pattern_queue.json").write_text(json.dumps({"patterns": []}), encoding="utf-8")
    (d_ok / "learning_profile.json").write_text(json.dumps({"adaptive_params": {}}), encoding="utf-8")
    ok, errs = validate_data_dir(d_ok, check_git_live_floor=False)
    assert ok is True and errs == []

    # 3) 손상 JSON 차단 검증
    (d_ok / "signals_log.json").write_text("{broken json", encoding="utf-8")
    ok_bad, errs_bad = validate_data_dir(d_ok, check_git_live_floor=False)
    assert ok_bad is False and any("invalid JSON" in e for e in errs_bad)
