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


def _trading_dates(n: int = 160, end: str = "2026-11-20") -> list[str]:
    dates: list[str] = []
    d = datetime.strptime(end, "%Y-%m-%d").date()
    while len(dates) < n:
        if d.weekday() < 5:
            dates.append(d.strftime("%Y-%m-%d"))
        d -= timedelta(days=1)
    dates.reverse()
    return dates


def _make_index_df(dates: list[str], weak: bool = False) -> pd.DataFrame:
    n = len(dates)
    closes = np.linspace(2500.0, 2550.0, n)
    if weak:
        closes[-5:] = [2540.0, 2530.0, 2515.0, 2500.0, 2440.0]
    df = pd.DataFrame({"date": dates, "close": closes})
    df["chg_pct"] = (df["close"].pct_change().fillna(0.0) * 100.0).round(2)
    return df


def _make_track_a_vcp_df(dates: list[str]) -> pd.DataFrame:
    """150일 합성 데이터: 정배열 + 직전 20일 대비 5일 변동폭 극수축 + 거래량 고갈 + 피벗 돌파."""
    n = len(dates)
    rows = []
    base = 20_000.0
    for i, dt in enumerate(dates):
        if i < n - 26:
            c = base + (i * 75.0)
            o = c * 0.990
            h = c * 1.024
            l = c * 0.976
            v = 100_000.0
        elif i < n - 6:
            # 직전 20일: 상대적으로 넓은 변동폭(~4.8%) + 피벗 고점 형성 (ATR14 >= 3.0%)
            c = base + (i * 75.0)
            o = c * 0.988
            h = c * 1.025
            l = c * 0.976
            v = 110_000.0
        elif i < n - 1:
            # 직전 5일: 일중 변동폭 극수축(~1.0%) + 거래량 고갈(40% 이하)
            pivot_ref = base + ((n - 7) * 75.0)
            c = pivot_ref * 1.012
            o = c * 0.997
            h = c * 1.005
            l = c * 0.995
            v = 35_000.0
        else:
            # 당일: 15일 피벗 돌파 + 거래량 250% + 양봉 +4.2% (120일 신고가 블루스카이)
            prev_c = rows[-1]["close"]
            o = prev_c * 1.004
            c = round_to_tick(prev_c * 1.042)
            h = round_to_tick(c * 1.006)
            l = round_to_tick(o * 0.996)
            v = 280_000.0
        rows.append(
            {
                "date": dt,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": float(v),
                "amount": float(c * v),
            }
        )
    return pd.DataFrame(rows)


def _make_track_b_pullback_df(dates: list[str]) -> pd.DataFrame:
    """기준봉(+11%, 3배 거래량) 출현 후 5일간 거래량 건조 눌림목 -> 당일 5MA 재돌파."""
    n = len(dates)
    rows = []
    anchor_idx = n - 6
    anchor_mid = 0.0
    anchor_close = 0.0
    for i, dt in enumerate(dates):
        if i < anchor_idx:
            c = 30_000.0 + i * 20.0
            o, h, l = c * 0.985, c * 1.024, c * 0.976
            v = 80_000.0
        elif i == anchor_idx:
            prev_c = rows[-1]["close"]
            o = round_to_tick(prev_c * 1.005)
            c = round_to_tick(prev_c * 1.11)
            h = round_to_tick(c * 1.01)
            l = round_to_tick(o * 0.995)
            v = 300_000.0
            anchor_mid = (o + c) / 2.0
            anchor_close = c
        elif i < n - 1:
            # 5일간 건전한 조정: 기준봉 중심값 & 20MA 위 밀착 지지, 거래량 30% 수준으로 건조
            c = round_to_tick(anchor_mid * 1.006)
            o = round_to_tick(c * 1.002)
            h = round_to_tick(o * 1.004)
            l = round_to_tick(anchor_mid * 1.001)
            v = 90_000.0
        else:
            prev_c = rows[-1]["close"]
            o = round_to_tick(prev_c * 1.002)
            c = round_to_tick(prev_c * 1.028)
            h = round_to_tick(c * 1.004)
            l = round_to_tick(o * 0.997)
            v = 180_000.0  # 전일 대비 200%
        rows.append(
            {"date": dt, "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v), "amount": float(c * v)}
        )
    return pd.DataFrame(rows)


def _make_track_c_turnaround_df(dates: list[str]) -> pd.DataFrame:
    """120일 고점 대비 깊은 조정 후 바닥 박스권 + OBV 40일 신고가 선행 + 당일 60MA 거래량 돌파."""
    n = len(dates)
    rows = []
    for i, dt in enumerate(dates):
        if i < n - 80:
            # 과거 고점대 (42,000원 ~ 45,000원 -> 현재가 대비 충분히 높은 120일 고점)
            c = 42_000.0
            o, h, l = 41_500.0, 44_000.0, 41_000.0
            v = 60_000.0
        elif i < n - 41:
            # 하락 구간 (거래량 약함)
            c = 28_000.0
            o, h, l = 28_300.0, 28_600.0, 27_800.0
            v = 40_000.0
        elif i < n - 1:
            # 바닥 40일 박스권 (소폭 양봉일 거래량 우위로 OBV 선행 누적, 직전 고점 30,000)
            if i == n - 35:
                o, h, l, c, v = 28_000.0, 30_000.0, 27_900.0, 28_300.0, 50_000.0
            elif i % 2 == 1:
                o, h, l, c, v = 28_100.0, 28_650.0, 27_650.0, 28_400.0, 95_000.0
            else:
                o, h, l, c, v = 28_400.0, 28_650.0, 27_650.0, 28_050.0, 25_000.0
        else:
            # 당일: 40일 고점(30,000)은 아래이나 60MA 돌파 + 거래량 200%+
            prev_c = rows[-1]["close"]
            o = round_to_tick(prev_c * 1.003)
            c = round_to_tick(29_400.0)
            h = round_to_tick(29_600.0)
            l = round_to_tick(o * 0.996)
            v = 240_000.0
        rows.append(
            {"date": dt, "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v), "amount": float(c * v)}
        )
    return pd.DataFrame(rows)


class MockProvider(MarketDataProvider):
    provider_name = "mock"

    def __init__(
        self,
        universe: list[dict[str, Any]],
        ohlcv_map: dict[str, pd.DataFrame],
        supply_map: dict[str, dict[str, Any]],
        index_df: pd.DataFrame,
        top_gainers: list[dict[str, Any]] | None = None,
        safety_overrides: dict[str, dict[str, Any]] | None = None,
        kosdaq_index_df: pd.DataFrame | None = None,
    ):
        self.universe = universe
        self.ohlcv_map = ohlcv_map
        self.supply_map = supply_map
        self.index_df = index_df
        self.kosdaq_index_df = kosdaq_index_df if kosdaq_index_df is not None else index_df
        self.top_gainers = top_gainers or []
        self.safety_overrides = safety_overrides or {}

    def get_universe(self, min_cap: int | None = None, max_cap: int | None = None) -> list[dict[str, Any]]:
        return list(self.universe)

    def get_safety_status(self, code: str) -> dict[str, Any]:
        if code in self.safety_overrides:
            return self.safety_overrides[code]
        df = self.ohlcv_map[code]
        last = df.iloc[-1]
        prev = df.iloc[-2]
        chg = ((float(last["close"]) - float(prev["close"])) / float(prev["close"])) * 100.0
        return {
            "is_safe": True,
            "reject_reason": "",
            "price": float(last["close"]),
            "chg_pct": round(chg, 2),
            "trading_val": float(last["amount"]),
        }

    def get_daily_ohlcv(self, code: str, bars: int = 150, end_date: str | None = None) -> pd.DataFrame:
        df = self.ohlcv_map[code].copy()
        if end_date:
            df = df[df["date"] <= end_date]
        return df.tail(bars).reset_index(drop=True)

    def get_investor_supply(self, code: str, days: int = 5, end_date: str | None = None) -> dict[str, Any]:
        sup = self.supply_map.get(code)
        if callable(sup):
            return sup(end_date)
        return dict(sup or {"frgn_today": 0, "orgn_today": 0, "frgn_3d": 0, "orgn_3d": 0, "total_5d": 0, "pos_days_5d": 0, "intraday_pending": False})

    def get_index_ohlcv(self, bars: int = 100, end_date: str | None = None, market: str = "KOSPI") -> pd.DataFrame:
        src = self.kosdaq_index_df if str(market or "KOSPI").upper() == "KOSDAQ" else self.index_df
        df = src.copy()
        if end_date:
            df = df[df["date"] <= end_date]
        return df.tail(bars).reset_index(drop=True)

    def get_top_gainers(self, top_n: int = 20, end_date: str | None = None) -> list[dict[str, Any]]:
        return list(self.top_gainers[:top_n])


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


def test_error_log_top20_and_weekly_report(tmp_path) -> None:
    base_dates = _trading_dates(165, end="2026-11-27")
    sig_date = base_dates[-11]  # 정확히 10거래일 뒤까지 진행
    store = StorageRepo(data_dir=tmp_path)

    # 1. 승자 시그널 (+25%, 5.2R) + 패자 시그널 (D+1 무효화 이탈 + 지수 급락 + 수급 반전)
    store.upsert_signal(
        {
            "signal_id": f"{sig_date.replace('-', '')}_100010_A",
            "signal_date": sig_date,
            "code": "100010",
            "name": "성공주",
            "track": "TRACK_A_VCP",
            "entry_price": 10_000,
            "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "nearest_resistance_price": None, "clear_upside_pct": 30.0, "projected_rr": 6.0},
            "snapshot": {"upper_wick_ratio": 0.1, "market_regime": "NORMAL"},
            "tracking": {"status": "ACTIVE", "days_elapsed": 0, "mfe_pct": 0.0, "mae_pct": 0.0, "max_r_multiple": 0.0, "hit_10pct": False, "hit_20pct": False, "hit_30pct": False, "hit_3r": False, "closes": {}},
            "error_tags": [],
        }
    )
    store.upsert_signal(
        {
            "signal_id": f"{sig_date.replace('-', '')}_100020_B",
            "signal_date": sig_date,
            "code": "100020",
            "name": "실패주",
            "track": "TRACK_B_PULLBACK",
            "entry_price": 10_000,
            "rr_geometry": {"invalidation_ref_price": 9_600, "risk_pct": 4.0, "nearest_resistance_price": 11_500, "clear_upside_pct": 15.0, "projected_rr": 3.75},
            "snapshot": {"upper_wick_ratio": 0.35, "market_regime": "WEAK"},
            "tracking": {"status": "ACTIVE", "days_elapsed": 0, "mfe_pct": 0.0, "mae_pct": 0.0, "max_r_multiple": 0.0, "hit_10pct": False, "hit_20pct": False, "hit_30pct": False, "hit_3r": False, "closes": {}},
            "error_tags": [],
        }
    )

    win_rows = []
    lose_rows = []
    for i, dt in enumerate(base_dates):
        if dt <= sig_date:
            win_rows.append({"date": dt, "open": 9_800, "high": 10_100, "low": 9_700, "close": 10_000, "volume": 100_000, "amount": 1e9})
            lose_rows.append({"date": dt, "open": 9_900, "high": 10_100, "low": 9_800, "close": 10_000, "volume": 100_000, "amount": 1e9})
        else:
            step = i - (len(base_dates) - 11)
            win_rows.append({"date": dt, "open": 10_200, "high": 12_500 if step == 4 else 11_800, "low": 9_800, "close": 12_000, "volume": 150_000, "amount": 1.8e9})
            # 실패주: D+1부터 9,500원 이탈 + 마지막 날 갭상승 TOP20 시나리오 아닌 하락 마감
            lose_rows.append({"date": dt, "open": 9_900, "high": 10_000, "low": 9_400, "close": 9_500, "volume": 120_000, "amount": 1.1e9})

    # 놓친 급등주 1개(100040): 당일 갭상승 +22% + 거래량 3배
    miss_df = _make_track_a_vcp_df(base_dates[:-1])
    last_miss_c = float(miss_df.iloc[-1]["close"])
    miss_df = pd.concat(
        [
            miss_df,
            pd.DataFrame(
                [
                    {
                        "date": base_dates[-1],
                        "open": round_to_tick(last_miss_c * 1.05),
                        "high": round_to_tick(last_miss_c * 1.24),
                        "low": round_to_tick(last_miss_c * 1.04),
                        "close": round_to_tick(last_miss_c * 1.22),
                        "volume": 350_000.0,
                        "amount": 6e9,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    idx_df = _make_index_df(base_dates, weak=False)
    # D+1 지수 -2.0% 하락 주입 -> INDEX_DRAG 유발
    d1_idx = len(base_dates) - 10
    idx_df.loc[d1_idx, "chg_pct"] = -2.1

    def supply_fn(end_date=None):
        return {"frgn_today": -20_000, "orgn_today": -10_000, "frgn_3d": -30_000, "orgn_3d": -20_000, "total_5d": 10_000, "pos_days_5d": 3, "intraday_pending": False, "orgn_series": [1, 2, 3, 4, 5]}

    provider = MockProvider(
        universe=[],
        ohlcv_map={"100010": pd.DataFrame(win_rows), "100020": pd.DataFrame(lose_rows), "100040": miss_df},
        supply_map={"100010": supply_fn, "100020": supply_fn, "100040": supply_fn},
        index_df=idx_df,
        top_gainers=[
            {"code": "100010", "name": "성공주", "close": 12_000, "chg_pct": 15.0, "trading_val": 5e9, "marcap": 5e11},
            {"code": "100040", "name": "놓친급등주", "close": float(miss_df.iloc[-1]["close"]), "chg_pct": 22.0, "trading_val": 6e9, "marcap": 4e11},
        ],
    )

    err_res = update_error_logs(provider=provider, storage=store, as_of_date=base_dates[-1])
    assert err_res["completed"] == 2
    sigs = {s["code"]: s for s in store.get_signals()}
    assert sigs["100010"]["tracking"]["hit_20pct"] is True
    assert sigs["100010"]["tracking"]["hit_3r"] is True
    assert "RISK_BREACHED_EARLY" in sigs["100020"]["error_tags"]
    assert "FAKEOUT_WICK" in sigs["100020"]["error_tags"]
    assert "INDEX_DRAG" in sigs["100020"]["error_tags"]
    assert "SUPPLY_REVERSAL" in sigs["100020"]["error_tags"]

    top20_res = analyze_top20(provider=provider, storage=store, as_of_date=base_dates[-1])
    assert top20_res["summary"]["hit_count"] >= 0
    assert top20_res["summary"]["miss_count"] >= 1

    weekly = build_weekly_report(storage=store, as_of_date=base_dates[-1])
    assert weekly["total_signal_count"] == 2
    assert weekly["phase4_distribution"]["recommended_sl_mae_85pct"] is not None
    assert len(weekly["top3_errors"]) >= 1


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


def test_auto_learner_adaptation_track_d_and_phase4(tmp_path) -> None:
    from engines.auto_learner import run_auto_learning

    store = StorageRepo(data_dir=tmp_path)
    # 18개 승리 + 14개 실패 = 32개 COMPLETED 표본 구축 (오답 편향 포함)
    for i in range(18):
        dt = f"2026-12-{(i % 20) + 1:02d}"
        store.upsert_signal(
            {
                "signal_id": f"20261201_{100000 + i * 10:06d}_A",
                "signal_date": dt,
                "origin": "LIVE",
                "code": f"{100000 + i * 10:06d}",
                "name": f"승자{i}",
                "track": "TRACK_A_VCP",
                "entry_price": 20_000,
                "rr_geometry": {"invalidation_ref_price": 19_000, "risk_pct": 5.0, "nearest_resistance_price": None, "clear_upside_pct": 30.0, "projected_rr": 6.0},
                "snapshot": {"upper_wick_ratio": 0.12, "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "days_elapsed": 10, "mfe_pct": 18.0 + (i % 10), "mae_pct": -2.5 - (i % 3) * 0.6, "max_r_multiple": 3.6, "hit_10pct": True, "hit_20pct": i % 2 == 0, "hit_30pct": False, "hit_3r": True, "closes": {}},
                "error_tags": [],
            }
        )
    for j in range(14):
        is_weak = j < 7
        tags = ["FAKEOUT_WICK", "RESISTANCE_REJECT", "RISK_BREACHED_EARLY"]
        if is_weak:
            tags.append("INDEX_DRAG")
        store.upsert_signal(
            {
                "signal_id": f"20261202_{200000 + j * 10:06d}_B",
                "signal_date": f"2026-12-{(j % 20) + 1:02d}",
                "origin": "LIVE",
                "code": f"{200000 + j * 10:06d}",
                "name": f"패자{j}",
                "track": "TRACK_B_PULLBACK",
                "entry_price": 30_000,
                "rr_geometry": {"invalidation_ref_price": 28_600, "risk_pct": 4.67, "nearest_resistance_price": 34_000, "clear_upside_pct": 13.3, "projected_rr": 3.1},
                "snapshot": {"upper_wick_ratio": 0.36, "market_regime": "WEAK" if is_weak else "NORMAL"},
                "tracking": {"status": "COMPLETED", "days_elapsed": 10, "mfe_pct": 1.8, "mae_pct": -5.5, "max_r_multiple": 0.39, "hit_10pct": False, "hit_20pct": False, "hit_30pct": False, "hit_3r": False, "closes": {}},
                "error_tags": tags,
            }
        )

    # pattern_queue에 GAP_BREAKAWAY 4회 (1:3 R:R 가능 3회) 적재 + TOP20 Track A 거래량고갈 5회 적재
    store.append_pattern_entries(
        [
            {"date": f"2026-12-0{k}", "code": f"3000{k}0", "name": f"갭{k}", "chg_pct": 14.0, "tags": ["GAP_BREAKAWAY"], "rr_viable_1to3": k <= 3, "pre_entry_rr": 3.8}
            for k in range(1, 5)
        ]
    )
    store.upsert_top20_day(
        {
            "date": "2026-12-20",
            "misses": [
                {"code": f"4000{k}0", "name": f"미스{k}", "diagnosis": "D-1 Track A 근접 탈락 [거래량 고갈 64% (기준 60% 이하)]"}
                for k in range(5)
            ],
        }
    )

    from config.settings import settings

    res = run_auto_learning(storage=store, as_of_date="2026-12-27")
    ap = res["adaptive_params"]
    assert res["cohort_mode"] == "LIVE_ONLY"
    assert ap["max_upper_wick_ratio"] < settings.max_upper_wick_ratio
    assert ap["min_projected_rr"] > settings.min_projected_rr
    assert ap["weak_regime_min_rr"] > settings.weak_regime_min_rr
    assert ap["track_risk_mult"]["TRACK_B_PULLBACK"] < 1.0
    assert ap["track_a_dry_vol_ratio_max"] > settings.track_a_dry_vol_ratio_max
    assert "GAP_BREAKAWAY" in res["promoted_track_d_patterns"]
    assert res["just_activated_phase4"] is True
    assert res["phase4_policy"]["phase4_active"] is True
    assert -6.5 <= res["phase4_policy"]["default_sl_pct"] <= -3.0

    # 승격된 Track D가 실전에서 8건 연속 실패 시 자동 강등 확인
    for d in range(8):
        store.upsert_signal(
            {
                "signal_id": f"20261228_{500000 + d * 10:06d}_D",
                "signal_date": "2026-12-28",
                "origin": "LIVE",
                "code": f"{500000 + d * 10:06d}",
                "name": f"D패자{d}",
                "track": "TRACK_D_GAP_BREAKAWAY",
                "entry_price": 15_000,
                "rr_geometry": {"invalidation_ref_price": 14_300, "risk_pct": 4.67, "nearest_resistance_price": None, "clear_upside_pct": 30.0, "projected_rr": 6.4},
                "snapshot": {"upper_wick_ratio": 0.1, "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "days_elapsed": 10, "mfe_pct": 2.0, "mae_pct": -5.0, "max_r_multiple": 0.43, "hit_10pct": False, "hit_20pct": False, "hit_30pct": False, "hit_3r": False, "closes": {}},
                "error_tags": ["FAKEOUT_WICK"],
            }
        )
    res2 = run_auto_learning(storage=store, as_of_date="2026-12-28")
    assert "GAP_BREAKAWAY" not in res2["promoted_track_d_patterns"]


def test_track_d_execution_and_walkforward_bootstrap(tmp_path) -> None:
    from engines.bootstrap_learner import run_bootstrap_learning

    dates = _trading_dates(190, end="2026-11-27")
    df_a = _make_track_a_vcp_df(dates)

    # GAP_BREAKAWAY 전용 합성 차트 (A/B/C는 미충족, 갭상승 +4% & 강한 양봉)
    gap_rows = []
    for i, dt in enumerate(dates):
        if i < len(dates) - 1:
            c = 20_000.0 + (i * 20.0)
            gap_rows.append({"date": dt, "open": c * 0.992, "high": c * 1.020, "low": c * 0.980, "close": c, "volume": 80_000.0, "amount": c * 80_000.0})
        else:
            prev_c = gap_rows[-1]["close"]
            o = round_to_tick(prev_c * 1.035)
            c = round_to_tick(prev_c * 1.075)
            h = round_to_tick(c * 1.005)
            l = round_to_tick(prev_c * 1.030)
            gap_rows.append({"date": dt, "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": 240_000.0, "amount": float(c * 240_000.0)})
    df_gap = pd.DataFrame(gap_rows)

    sup = {"frgn_today": 10_000, "orgn_today": 12_000, "frgn_3d": 25_000, "orgn_3d": 25_000, "total_5d": 50_000, "pos_days_5d": 4, "intraday_pending": False, "orgn_series": [5000] * 5}
    provider = MockProvider(
        universe=[{"code": "100050", "name": "갭돌파주", "marcap": 500_000_000_000, "trading_val": float(df_gap.iloc[-1]["amount"]), "price": float(df_gap.iloc[-1]["close"]), "chg_pct": 7.5}],
        ohlcv_map={"100050": df_gap},
        supply_map={"100050": sup},
        index_df=_make_index_df(dates, weak=False),
    )

    store = StorageRepo(data_dir=tmp_path)
    lp = store.load_learning_profile()
    lp["promoted_track_d_patterns"] = ["GAP_BREAKAWAY"]
    lp["phase4_policy"] = {
        "phase4_active": True,
        "activated_date": "2026-11-27",
        "default_sl_pct": -4.2,
        "sl_pct_by_track": {},
        "tp_levels_pct": [10.0, 20.0, 30.0],
        "breakeven_trigger_pct": 10.0,
    }
    store.save_learning_profile(lp)

    res = run_scan(provider=provider, storage=store, now_kst=datetime(2026, 11, 27, 14, 0, tzinfo=KST), send_notifications=False)
    assert len(res["signals"]) == 1
    sig = res["signals"][0]
    assert sig["track"] == "TRACK_D_GAP_BREAKAWAY"
    assert sig["phase4_sl_tp"]["sl_pct"] == -4.2
    msg = format_signal_message(sig)
    assert "Phase 4" in msg

    # 워크포워드 부트스트랩 실행 검증
    boot_store = StorageRepo(data_dir=tmp_path / "boot")
    boot_provider = MockProvider(
        universe=[{"code": "100010", "name": "알파테스트", "marcap": 600_000_000_000, "trading_val": float(df_a.iloc[-1]["amount"]), "price": float(df_a.iloc[-1]["close"]), "chg_pct": 4.2}],
        ohlcv_map={"100010": df_a},
        supply_map={"100010": sup},
        index_df=_make_index_df(dates, weak=False),
    )
    boot_res = run_bootstrap_learning(provider=boot_provider, storage=boot_store, lookback_days=15, max_stocks=10)
    assert boot_res["days_replayed"] == 15
    assert boot_res["learning"]["date"] == dates[-1]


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


def test_top20_dynamic_dna_and_bayesian_toxic_learning(tmp_path) -> None:
    from engines.auto_learner import run_auto_learning
    from strategies.track_d_learned import evaluate_track_d

    dates = _trading_dates(160, end="2026-11-27")
    df_base = _make_track_a_vcp_df(dates).copy()
    # 눌림목 소폭 음봉(n-4, n-3) 추가로 pre_rsi를 정상 범위(45~65)로 현실화
    n = len(df_base)
    df_base.loc[n - 4, ["open", "close", "high", "low"]] = [float(df_base.loc[n - 5, "close"]), float(df_base.loc[n - 5, "close"]) * 0.992, float(df_base.loc[n - 5, "close"]) * 1.002, float(df_base.loc[n - 5, "close"]) * 0.99]
    df_base.loc[n - 3, ["open", "close", "high", "low"]] = [float(df_base.loc[n - 4, "close"]), float(df_base.loc[n - 4, "close"]) * 0.994, float(df_base.loc[n - 4, "close"]) * 1.001, float(df_base.loc[n - 4, "close"]) * 0.992]
    df_base.loc[n - 2, ["open", "close", "high", "low"]] = [float(df_base.loc[n - 3, "close"]), float(df_base.loc[n - 3, "close"]) * 1.004, float(df_base.loc[n - 3, "close"]) * 1.006, float(df_base.loc[n - 3, "close"]) * 0.998]

    idx_df = _make_index_df(dates, weak=False)
    store = StorageRepo(data_dir=tmp_path)

    top_gainers = []
    ohlcv_map = {}
    sup_map = {}
    sup_good = {"frgn_today": 10_000, "orgn_today": 15_000, "frgn_3d": 40_000, "orgn_3d": 30_000, "total_5d": 90_000, "pos_days_5d": 4}
    for k in range(5):
        code = f"50001{k}"
        df_k = df_base.copy()
        prev_c = float(df_k.iloc[-2]["close"])
        gain_mult = 1.10 + (k * 0.025)
        df_k.loc[n - 1, ["open", "close", "high", "volume"]] = [
            prev_c * 1.005,
            prev_c * gain_mult,
            prev_c * (gain_mult + 0.008),
            190_000.0 + (k * 20_000.0),
        ]
        ohlcv_map[code] = df_k
        sup_map[code] = sup_good
        top_gainers.append({
            "code": code,
            "name": f"급등주{k}",
            "market": "KOSPI",
            "chg_pct": round((gain_mult - 1.0) * 100.0, 1),
            "trading_val": 30_000_000_000,
            "marcap": 300_000_000_000,
        })

    prov = MockProvider(universe=[], ohlcv_map=ohlcv_map, supply_map=sup_map, index_df=idx_df, top_gainers=top_gainers)
    t20_res = analyze_top20(provider=prov, storage=store, as_of_date=dates[-1])
    assert t20_res["pattern_entries_added"] >= 5

    # 베이지안 독성패턴 학습 검증용 연속 패배 Track C(WEAK) 10건 투입
    for k in range(10):
        store.upsert_signal({
            "signal_id": f"2026112{k}_99900{k}_C",
            "signal_date": dates[-2],
            "origin": "LIVE",
            "market": "KOSPI",
            "code": f"99900{k}",
            "name": f"실패표본{k}",
            "track": "TRACK_C_TURNAROUND",
            "entry_price": 10_000,
            "rr_geometry": {"invalidation_ref_price": 9_400, "risk_pct": 6.0, "projected_rr": 3.0},
            "snapshot": {"market_regime": "WEAK", "upper_wick_ratio": 0.25},
            "tracking": {"status": "COMPLETED", "mfe_pct": 2.0, "mae_pct": -7.0, "max_r_multiple": 0.3, "hit_10pct": False, "hit_3r": False},
            "error_tags": ["RISK_BREACHED_EARLY"],
        })

    learn_res = run_auto_learning(storage=store, as_of_date=dates[-1])
    dna_formula = learn_res["dynamic_dna_formula"]
    assert dna_formula["enabled"] is True
    assert dna_formula["sample_count"] >= 5
    toxic = learn_res["toxic_patterns"].get("TRACK_C_TURNAROUND|WEAK")
    assert toxic is not None and toxic["blocked"] is True

    # 학습된 동적 DNA 공식으로 Track D(DYNAMIC_DNA) 실시간 매칭 검증
    df_dna_probe = df_base.copy()
    prev_p = float(df_dna_probe.iloc[-2]["close"])
    df_dna_probe.loc[n - 1, ["open", "close", "high", "low", "volume"]] = [
        prev_p * 1.005,
        prev_p * 1.06,
        prev_p * 1.064,
        prev_p * 1.001,
        290_000.0,
    ]
    df_dna_hit = evaluate_track_d(compute_indicators(df_dna_probe), sup_good, promoted_patterns=[], dna_formula=dna_formula)
    assert df_dna_hit["passed"] is True
    assert df_dna_hit["track"] == "TRACK_D_DYNAMIC_DNA"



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


def test_public_security_quant_math_path_aware_error_log_and_anti_deadlock(tmp_path) -> None:
    """공개 저장소 델타 보안, 지표/호가/분봉 수학 수정, 경로 기반 오답노트, 자동학습 반-데드락 통합 회귀 검증."""
    import json
    from config.settings import sanitize_public_log, settings
    from engines.auto_learner import run_auto_learning
    from engines.top20_analyzer import _redact_public_diagnosis
    from indicators.technicals import evaluate_intraday_confirmation, evaluate_squeeze_and_cvd
    from providers.base import is_eligible_common_stock
    from providers.kis_provider import _decrypt_token_record, _encrypt_token_record
    from providers.naver_fallback import _parse_korean_krw
    from risk.krx_tick import calc_price_limits

    # 1. 공개 저장소 learning_profile.json 델타 전용 저장 (디스크에 절대 전략 임계값 미노출)
    store_sec = StorageRepo(data_dir=tmp_path / "sec")
    lp = store_sec.load_learning_profile()
    lp["adaptive_params"]["max_upper_wick_ratio"] = round(settings.max_upper_wick_ratio - 0.04, 4)
    lp["adaptive_params"]["min_projected_rr"] = round(settings.min_projected_rr + 0.2, 4)
    store_sec.save_learning_profile(lp)
    raw_disk = json.loads(store_sec.learning_path.read_text(encoding="utf-8"))
    raw_ap = raw_disk["adaptive_params"]
    for forbidden_key in (
        "max_upper_wick_ratio",
        "max_disparity_20_pct",
        "min_projected_rr",
        "weak_regime_min_rr",
        "track_a_dry_vol_ratio_max",
    ):
        assert forbidden_key not in raw_ap, f"secret key leaked to disk: {forbidden_key}"
    assert raw_ap["max_upper_wick_delta"] == -0.04
    assert raw_ap["min_projected_rr_delta"] == 0.2
    reloaded = store_sec.load_learning_profile()["adaptive_params"]
    assert reloaded["max_upper_wick_ratio"] == round(settings.max_upper_wick_ratio - 0.04, 4)
    assert reloaded["min_projected_rr"] == round(settings.min_projected_rr + 0.2, 4)

    # 2. 종목 필터링 (LS ELECTRIC 통과, KRX 영숫자 코드 통과, 코드=종목명·TR ETF·우선주 차단)
    assert is_eligible_common_stock("010120", "LS ELECTRIC") is True
    assert is_eligible_common_stock("0013V0", "삼진식품") is True
    assert is_eligible_common_stock("122630", "122630") is False
    assert is_eligible_common_stock("069500", "KODEX 200TR") is False
    assert is_eligible_common_stock("005935", "삼성전자우") is False

    # 3. 퀀트 수학(음봉 upper_wick_ratio=0, 음수 CVD 이동 불변성, IEEE-754 호가, 15:30 동시호가 병합, 네이버 조/억)
    dates_short = _trading_dates(30, end="2026-12-09")
    rows_bear = [
        {"date": d, "open": 10_000.0, "high": 10_200.0, "low": 9_800.0, "close": 10_000.0, "volume": 100_000.0, "amount": 1e9}
        for d in dates_short[:-1]
    ]
    rows_bear.append(
        {"date": dates_short[-1], "open": 10_500.0, "high": 10_500.0, "low": 9_500.0, "close": 9_500.0, "volume": 150_000.0, "amount": 1.4e9}
    )
    ind_bear = compute_indicators(pd.DataFrame(rows_bear))
    assert float(ind_bear.iloc[-1]["upper_wick_ratio"]) == 0.0

    # 음수 CVD 환경에서도 누적 매집 시 cvd_absorption=True 확인 (비율 버그 제거)
    dates_cvd = _trading_dates(40, end="2026-12-09")
    rows_cvd = []
    for i, d in enumerate(dates_cvd):
        if i < 15:
            # 초반 대량 매도(CLV=-1)로 CVD를 깊은 음수로 이동
            rows_cvd.append({"date": d, "open": 10_500.0, "high": 10_500.0, "low": 9_800.0, "close": 9_800.0, "volume": 120_000.0, "amount": 1.2e9})
        else:
            # 이후 주가는 10,000원 횡보(<=4%)하면서 고가 마감(CLV=+1)으로 매집
            rows_cvd.append({"date": d, "open": 9_900.0, "high": 10_050.0, "low": 9_850.0, "close": 10_040.0, "volume": 60_000.0, "amount": 6e8})
    ind_cvd = compute_indicators(pd.DataFrame(rows_cvd))
    assert float(ind_cvd.iloc[-1]["cvd"]) < 0.0
    assert evaluate_squeeze_and_cvd(ind_cvd)["cvd_absorption"] is True

    assert round_to_tick(100_000 * 1.15, mode="down") == 115_000
    assert calc_price_limits(100_000) == (70_000, 130_000)
    assert _parse_korean_krw("1조 2,345억") == 1_234_500_000_000.0

    # 153000 단일가 봉이 15:25 5분봉에 병합되어 유령 1분봉이 생기지 않는지 확인
    bars_1m = [
        {
            "time": (datetime(2026, 12, 9, 15, 0) + timedelta(minutes=m)).strftime("%H%M%S"),
            "open": 10_000.0 + m * 5.0,
            "high": 10_020.0 + m * 5.0,
            "low": 9_990.0 + m * 5.0,
            "close": 10_010.0 + m * 5.0,
            "volume": 1_000.0,
            "amount": (10_010.0 + m * 5.0) * 1_000.0,
        }
        for m in range(30)
    ]
    bars_1m.append({"time": "153000", "open": 10_160.0, "high": 10_170.0, "low": 10_155.0, "close": 10_165.0, "volume": 5_000.0, "amount": 50_825_000.0})
    intra_res = evaluate_intraday_confirmation(pd.DataFrame(bars_1m))
    assert intra_res["passed"] is True
    assert intra_res["mss_5m_ok"] is True

    # 4. 경로 기반(Path-Aware) 오답노트 좀비 승자 차단 & D1_FAILED_FOLLOWTHROUGH 분리
    dates_el = _trading_dates(45, end="2026-12-09")
    sig_dt = dates_el[-11]
    store_el = StorageRepo(data_dir=tmp_path / "el")
    store_el.upsert_signal(
        {
            "signal_id": f"{sig_dt.replace('-', '')}_700010_A",
            "signal_date": sig_dt,
            "code": "700010",
            "name": "좀비테스트",
            "market": "KOSPI",
            "track": "TRACK_A_VCP",
            "entry_price": 10_000,
            "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "nearest_resistance_price": None, "clear_upside_pct": 30.0, "projected_rr": 6.0},
            "snapshot": {"upper_wick_ratio": 0.05, "market_regime": "NORMAL"},
            "tracking": {"status": "ACTIVE"},
            "error_tags": [],
        }
    )
    z_rows = []
    for dt in dates_el:
        if dt <= sig_dt:
            z_rows.append({"date": dt, "open": 9_900.0, "high": 10_050.0, "low": 9_850.0, "close": 10_000.0, "volume": 100_000.0, "amount": 1e9})
        elif dt == dates_el[-10]:
            # D+1에 손절선(9,500) 이탈
            z_rows.append({"date": dt, "open": 9_800.0, "high": 9_900.0, "low": 9_300.0, "close": 9_400.0, "volume": 150_000.0, "amount": 1.4e9})
        else:
            # D+2~D+10에 +25% 급반등해도 이미 손절된 포지션이므로 승자 처리 불가
            z_rows.append({"date": dt, "open": 10_500.0, "high": 12_500.0, "low": 10_400.0, "close": 12_000.0, "volume": 180_000.0, "amount": 2.1e9})
    prov_el = MockProvider(
        universe=[],
        ohlcv_map={"700010": pd.DataFrame(z_rows)},
        supply_map={"700010": {"frgn_today": 1000, "orgn_today": 1000, "frgn_3d": 2000, "orgn_3d": 2000, "total_5d": 5000, "pos_days_5d": 3}},
        index_df=_make_index_df(dates_el, weak=False),
    )
    update_error_logs(provider=prov_el, storage=store_el, as_of_date=dates_el[-1])
    z_sig = store_el.get_signals()[0]
    assert z_sig["tracking"]["stopped_out"] is True
    assert z_sig["tracking"]["stop_day"] == 1
    assert z_sig["tracking"]["hit_10pct"] is False
    assert z_sig["tracking"]["hit_3r"] is False
    assert "D1_FAILED_FOLLOWTHROUGH" in z_sig["error_tags"]
    assert "FAKEOUT_WICK" not in z_sig["error_tags"]

    # 5. 자동학습 반-데드락: 신규 완료 표본이 없으면 다음 날 재호출해도 파라미터 이중 조임 방지
    store_ad = StorageRepo(data_dir=tmp_path / "ad")
    for j in range(12):
        store_ad.upsert_signal(
            {
                "signal_id": f"20261201_{800000 + j:06d}_B",
                "signal_date": f"2026-12-{(j % 10) + 1:02d}",
                "origin": "LIVE",
                "code": f"{800000 + j:06d}",
                "name": f"데드락패자{j}",
                "track": "TRACK_B_PULLBACK",
                "entry_price": 20_000,
                "rr_geometry": {"invalidation_ref_price": 19_000, "risk_pct": 5.0, "projected_rr": 3.0},
                "snapshot": {"upper_wick_ratio": 0.36, "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "mfe_pct": 1.0, "mae_pct": -6.0, "max_r_multiple": 0.2, "hit_10pct": False, "hit_3r": False},
                "error_tags": ["FAKEOUT_WICK", "RESISTANCE_REJECT"],
            }
        )
    r1 = run_auto_learning(storage=store_ad, as_of_date="2026-12-20")
    r2 = run_auto_learning(storage=store_ad, as_of_date="2026-12-21")
    assert r1["adaptive_params"]["max_upper_wick_ratio"] == r2["adaptive_params"]["max_upper_wick_ratio"]
    assert r1["adaptive_params"]["min_projected_rr"] == r2["adaptive_params"]["min_projected_rr"]

    # 6. KIS 토큰 v2 암호화/평문 다운그레이드 차단 + TOP20 진단 마스킹 + JSON 로그 마스킹
    enc_blob = _encrypt_token_record({"access_token": "tok_v2_abc", "expire_ts": 9_999_999_999}, "k1", "s1")
    assert json.loads(enc_blob)["v"] == 2
    assert _decrypt_token_record(enc_blob, "k1", "s1")["access_token"] == "tok_v2_abc"
    assert _decrypt_token_record('{"access_token": "plain", "expire_ts": 9999999999}', "k1", "s1") is None

    redacted_diag = _redact_public_diagnosis("예상 손익비 미달 (1:1.53 < 1:2.6)")
    assert "예상 손익비 미달" in redacted_diag and "2.6" not in redacted_diag

    masked_json = sanitize_public_log('{"appsecret": "my_sec_123", "chat_id": "99887766"}')
    assert "my_sec_123" not in masked_json and "99887766" not in masked_json

    # 7. main_analyze 장전 오기록 차단 및 top20_count==0 빈 기록 미완료 판정 검증
    import main_analyze as ma_mod

    store_pm = StorageRepo(data_dir=tmp_path / "pm_guard")
    store_pm.upsert_top20_day({"date": "2026-12-11", "top20_count": 0, "hit_count": 0, "miss_count": 0, "hit_rate_pct": 0.0, "hits": [], "misses": []})
    lp_pm = store_pm.load_learning_profile()
    lp_pm["daily_history"] = [{"date": "2026-12-11", "effective_completed": 3}]
    store_pm.save_learning_profile(lp_pm)
    assert ma_mod._is_date_analyzed(store_pm, "2026-12-11") is False

    # 직전 거래일(2026-12-10)이 이미 정상 완료(top20_count=20)된 상태에서 장전 08:38 KST 호출 -> 당일(12/11) 분석 실행 금지
    store_pm.upsert_top20_day({"date": "2026-12-10", "top20_count": 20, "hit_count": 1, "miss_count": 19, "hit_rate_pct": 5.0, "hits": [], "misses": []})
    lp_pm = store_pm.load_learning_profile()
    lp_pm["daily_history"] = [{"date": "2026-12-10", "effective_completed": 3}]
    store_pm.save_learning_profile(lp_pm)
    assert ma_mod._is_date_analyzed(store_pm, "2026-12-10") is True

    class _MorningKstDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 11, 8, 38, tzinfo=tz or KST)

    idx_pm = _make_index_df(_trading_dates(30, end="2026-12-11"), weak=False)
    prov_pm = MockProvider(universe=[], ohlcv_map={}, supply_map={}, index_df=idx_pm)
    pm_calls = {"top": 0}
    orig_dt, orig_repo, orig_create, orig_top = ma_mod.datetime, ma_mod.default_repo, ma_mod.create_provider, ma_mod.analyze_top20
    try:
        ma_mod.datetime = _MorningKstDT  # type: ignore[assignment]
        ma_mod.default_repo = store_pm
        ma_mod.create_provider = lambda **_kw: prov_pm
        ma_mod.analyze_top20 = lambda **_kw: pm_calls.__setitem__("top", pm_calls["top"] + 1) or {"summary": {"date": "2026-12-11", "hit_count": 0, "top20_count": 0, "hit_rate_pct": 0.0, "hits": [], "misses": []}, "pattern_entries_added": 0}
        assert ma_mod.main(["--no-notify", "--skip-if-done-today"]) == 0
        assert pm_calls["top"] == 0
    finally:
        ma_mod.datetime = orig_dt
        ma_mod.default_repo = orig_repo
        ma_mod.create_provider = orig_create
        ma_mod.analyze_top20 = orig_top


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


def test_jan1_precision_auto_learning_walkforward_and_guards(tmp_path) -> None:
    """1월 1일 완성형 정밀 자동학습 6대 축(트레일링 전일무장·실현경로·Track D 발사R:R·대조DNA·마이크로가드·무누수 워크포워드) 통합 검증."""
    import json
    from engines.auto_learner import check_learned_guards, compute_expectancy_metrics, run_auto_learning
    from engines.error_log import simulate_daily_trade_outcome, simulate_from_daily_path
    from engines.position_tracker import evaluate_active_position
    from engines.top20_analyzer import _extract_daily_launchpad_dna, _extract_standard_features
    from engines.walkforward_calibrator import run_walkforward_calibration
    from notify.telegram_bot import (
        format_top20_analysis_message,
        format_walkforward_calibration_message,
        format_weekly_report_message,
    )
    from providers.naver_fallback import build_supply_window_from_history, parse_naver_frgn_html
    from strategies.track_d_learned import evaluate_track_d

    # 1. 전일 이미 TP1을 돌파한 보유 포지션(헥토이노베이션/포스코DX 케이스)은 당일 시가가 TP1 아래여도 즉시 100% 트레일링 무장
    prev_tp1_sig = {
        "signal_id": "20261207_214180_D",
        "signal_date": "2026-12-07",
        "origin": "LIVE",
        "market": "KOSDAQ",
        "code": "214180",
        "name": "전일TP1돌파주",
        "track": "TRACK_D_DYNAMIC_DNA",
        "entry_price": 16_200,
        "rr_geometry": {"invalidation_ref_price": 15_210, "risk_pct": 6.11},
        "snapshot": {"market": "KOSDAQ", "atr14_pct": 4.27, "market_regime": "NORMAL"},
        "tracking": {
            "status": "ACTIVE",
            "mfe_pct": 16.98,
            "mae_pct": -5.0,
            "max_r_multiple": 2.78,
            "trailing_armed": False,
            "trail_confirmed_high": 18_951,
            "trail_stop_price": 15_210,
        },
        "error_tags": [],
    }
    bars_hold = [
        {"time": f"09{m:02d}00", "open": 17_950, "high": 18_100, "low": 17_850, "close": 18_000, "volume": 1000}
        for m in range(5)
    ]
    res_arm = evaluate_active_position(
        signal=prev_tp1_sig,
        safety={"price": 18_000, "open": 17_950, "high": 18_100, "low": 17_850},
        df_1m=pd.DataFrame(bars_hold),
        now_kst=datetime(2026, 12, 17, 15, 35, tzinfo=KST),
    )
    assert res_arm["changed"] is True
    assert res_arm["signal"]["tracking"]["trailing_armed"] is True
    assert res_arm["signal"]["tracking"]["trail_stop_price"] >= 17_700  # 18,951 * (1 - 0.064) = 17,738 -> 17,730
    assert any(e["event_type"] == "TP1_TRAILING_ARMED" for e in res_arm["events"])
    assert res_arm["signal"]["tracking"]["status"] == "ACTIVE"

    # 2. 일봉 경로 실현손익 시뮬레이터 + daily_path 오프라인 재시뮬 정합성
    sim_df = pd.DataFrame(
        [
            {"open": 10_100, "high": 11_400, "low": 10_050, "close": 11_300},  # D+1 TP1(11,000) 돌파 -> arm(stop=10,260)
            {"open": 11_350, "high": 12_600, "low": 11_200, "close": 12_400},  # D+2 고점 갱신 -> stop=11,340
            {"open": 12_200, "high": 12_250, "low": 11_200, "close": 11_300},  # D+3 stop(11,340) 이탈 청산
        ]
    )
    sim_res = simulate_daily_trade_outcome(sim_df, entry_p=10_000, stop_p=9_500, tp1_p=11_000, callback_pct=10.0, risk_pct=5.0)
    assert sim_res["close_type"] == "TRAILING_100_PROFIT"
    assert sim_res["realized_pct"] > 12.0 and sim_res["realized_r"] > 2.4

    rel_path = [
        [1.0, 14.0, 0.5, 13.0],
        [13.5, 26.0, 12.0, 24.0],
        [22.0, 22.5, 12.0, 13.0],
    ]
    sim_rel = simulate_from_daily_path(rel_path, risk_pct=5.0, tp1_pct=10.0, callback_pct=10.0)
    assert sim_rel["close_type"] == "TRAILING_100_PROFIT"
    assert sim_rel["realized_pct"] > 12.0

    # 3. Track D 발사일 R:R 기하학 복구 (D-1 저점 리스크가 과다해도 GAP_BREAKAWAY 발사일 타점이 유효하면 rr_viable_1to3=True) + DNA RS/시총 추출
    dates_g = _trading_dates(80, end="2026-12-16")
    gap_rows = []
    for i, d in enumerate(dates_g):
        if i < len(dates_g) - 4:
            c = 10_000.0 + i * 25.0
            gap_rows.append({"date": d, "open": c * 0.995, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 80_000.0, "amount": c * 80_000.0})
        elif i < len(dates_g) - 1:
            # D-3에 깊은 흔들기 저점(-10%)으로 D-1 기준 5일 저점 손절폭이 6% 초과하도록 유도
            c = 11_800.0
            lo_val = 10_500.0 if i == len(dates_g) - 3 else 11_650.0
            gap_rows.append({"date": d, "open": 11_750.0, "high": 11_900.0, "low": lo_val, "close": c, "volume": 60_000.0, "amount": c * 60_000.0})
        else:
            # 당일 +4% 갭상승 + 양봉 + 3배 거래량(블루스카이 신고가)
            gap_rows.append({"date": d, "open": 12_280.0, "high": 12_750.0, "low": 12_220.0, "close": 12_700.0, "volume": 280_000.0, "amount": 12_700.0 * 280_000.0})
    df_gap_launch = pd.DataFrame(gap_rows)
    tags_g, rr_meta_g = _extract_standard_features(
        code="123450",
        df_full=df_gap_launch,
        supply_d1={"orgn_series": [100, 100, 100, 100, 100]},
        sector_sync_codes=set(),
    )
    assert "GAP_BREAKAWAY" in tags_g
    assert rr_meta_g["rr_viable_1to3"] is True
    dna_g = _extract_daily_launchpad_dna(
        df_gap_launch,
        is_hit=False,
        index_df=_make_index_df(dates_g, weak=False),
        marcap_krw=250_000_000_000,
    )
    assert dna_g is not None
    assert dna_g["marcap_uk"] == 2500.0
    assert "rs_20d" in dna_g and dna_g["launch_chg_pct"] >= 4.5

    # 4. 대조(Contrastive) DNA 학습 + 멀티차원 마이크로가드(자동만료/반-데드락) + 공개저장소 델타 보안 검증
    store_adv = StorageRepo(data_dir=tmp_path / "adv_learn")
    # TOP 20 패턴 8개 적재(동적 DNA 활성화용)
    store_adv.append_pattern_entries(
        [
            {
                "date": f"2026-12-{k + 1:02d}",
                "code": f"6100{k:02d}",
                "name": f"급등주{k}",
                "chg_pct": 14.0,
                "tags": ["GAP_BREAKAWAY"],
                "rr_viable_1to3": True,
                "pre_entry_rr": 4.2,
                "dna": {
                    "launch_date": f"2026-12-{k + 1:02d}",
                    "missed": True,
                    "launch_vol_x": 2.2,
                    "launch_chg_pct": 9.5,
                    "pre_bb_width": 12.0,
                    "pre_dry": 0.65,
                    "pre_rsi": 52.0,
                    "dist_ma20": 3.0,
                    "rs_20d": 22.0,
                },
            }
            for k in range(8)
        ]
    )
    # Track D 완료 표본: 코스닥 중형/고RS 승자 5건 vs 코스피 초대형/저RS/과열거래량 패자 9건
    for i in range(5):
        store_adv.upsert_signal(
            {
                "signal_id": f"20261205_{620000 + i}_D",
                "signal_date": "2026-12-05",
                "origin": "LIVE",
                "market": "KOSDAQ",
                "code": f"{620000 + i}",
                "name": f"D승자{i}",
                "track": "TRACK_D_DYNAMIC_DNA",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 5.0},
                "snapshot": {
                    "market": "KOSDAQ",
                    "sub_mode": "DYNAMIC_DNA",
                    "chg_pct": 8.2,
                    "marcap_uk": 2200.0,
                    "rs_20d_diff": 20.5,
                    "vol_ratio_20d": 240.0,
                    "upper_wick_ratio": 0.10,
                    "market_regime": "NORMAL",
                },
                "tracking": {
                    "status": "COMPLETED",
                    "early_completed": True,
                    "mfe_pct": 24.0,
                    "mae_pct": -1.5,
                    "pre_mfe_mae_pct": -1.5,
                    "max_r_multiple": 4.8,
                    "hit_10pct": True,
                    "hit_3r": True,
                    "realized_pct": 16.5,
                    "realized_r": 3.3,
                },
                "error_tags": [],
            }
        )
    for j in range(9):
        store_adv.upsert_signal(
            {
                "signal_id": f"20261210_{630000 + j}_D",
                "signal_date": "2026-12-10",
                "origin": "LIVE",
                "market": "KOSPI",
                "code": f"{630000 + j}",
                "name": f"D패자{j}",
                "track": "TRACK_D_DYNAMIC_DNA",
                "entry_price": 50_000,
                "rr_geometry": {"invalidation_ref_price": 47_500, "risk_pct": 5.0, "projected_rr": 3.2},
                "snapshot": {
                    "market": "KOSPI",
                    "sub_mode": "DYNAMIC_DNA",
                    "chg_pct": 3.8,
                    "marcap_uk": 45000.0,
                    "rs_20d_diff": 2.0,
                    "vol_ratio_20d": 540.0,
                    "upper_wick_ratio": 0.20,
                    "market_regime": "NORMAL",
                },
                "tracking": {
                    "status": "COMPLETED",
                    "early_completed": True,
                    "stopped_out": True,
                    "autopsy_type": "TOXIC_BREAKOUT",
                    "mfe_pct": 0.5,
                    "mae_pct": -8.0,
                    "max_r_multiple": 0.1,
                    "hit_10pct": False,
                    "hit_3r": False,
                    "realized_pct": -5.35,
                    "realized_r": -1.07,
                },
                "error_tags": ["RISK_BREACHED_EARLY"],
            }
        )
    adv_res = run_auto_learning(storage=store_adv, as_of_date="2026-12-16")
    dna_learned = adv_res["dynamic_dna_formula"]
    assert dna_learned["enabled"] is True
    assert float(dna_learned["rs_20d_min_delta"]) >= 1.0
    assert float(dna_learned["chg_min_delta"]) >= 0.5
    assert dna_learned["launch_vol_max"] is not None and 3.5 <= float(dna_learned["launch_vol_max"]) <= 6.0

    # 디스크에 비밀 절대값 미노출 확인
    raw_adv_disk = json.loads(store_adv.learning_path.read_text(encoding="utf-8"))
    assert "track_d_dna_min_rs_20d" not in raw_adv_disk["dynamic_dna_formula"]
    assert "max_upper_wick_ratio" not in raw_adv_disk["adaptive_params"]

    # 학습 마이크로가드: TRACK_D의 KOSPI/MEGA/RS_LOW 슬라이스는 차단하되 KOSDAQ 승자 슬라이스는 통과(반-데드락)
    guards = adv_res["learned_guards"]
    assert "MARCAP|TRACK_D|MEGA(3조+)" in guards and guards["MARCAP|TRACK_D|MEGA(3조+)"]["blocked"] is True
    blk_bad, _ = check_learned_guards(guards, "TRACK_D_DYNAMIC_DNA", "DYNAMIC_DNA", "KOSPI", 45000.0, 2.0, "2026-12-17")
    blk_good, _ = check_learned_guards(guards, "TRACK_D_DYNAMIC_DNA", "DYNAMIC_DNA", "KOSDAQ", 2200.0, 20.5, "2026-12-17")
    blk_expired, _ = check_learned_guards(guards, "TRACK_D_DYNAMIC_DNA", "DYNAMIC_DNA", "KOSPI", 45000.0, 2.0, "2027-02-01")
    assert blk_bad is True and blk_good is False and blk_expired is False

    # 대조 DNA 거래량 블로오프 상한(launch_vol_max) 실전 적용 확인
    dates_dna = _trading_dates(160, end="2026-12-16")
    df_blow = _make_track_a_vcp_df(dates_dna).copy()
    pc = float(df_blow.iloc[-2]["close"])
    df_blow.loc[len(df_blow) - 1, ["open", "high", "low", "close", "volume"]] = [
        pc * 1.005, pc * 1.08, pc * 1.00, pc * 1.075, 900_000.0,  # ~9x 블로오프 거래량
    ]
    sup_ok = {"frgn_today": 10_000, "orgn_today": 10_000, "frgn_3d": 20_000, "orgn_3d": 20_000, "total_5d": 50_000, "pos_days_5d": 4}
    assert evaluate_track_d(compute_indicators(df_blow), sup_ok, dna_formula=dna_learned, rs_20d=25.0, marcap_krw=200_000_000_000)["passed"] is False

    # 기대값 및 완성도 스코어카드 산출 확인
    assert adv_res["expectancy_metrics"]["effective"]["count"] == 14
    assert 0 <= adv_res["readiness_scorecard"]["score"] <= 100

    # 5. 네이버 과거 일별 수급 HTML 파싱 + 무누수 슬라이싱 검증
    frgn_html = """
    <table class="type2">
      <tr><th>날짜</th><th>종가</th><th>전일비</th><th>등락률</th><th>거래량</th><th>기관</th><th colspan="3">외국인</th></tr>
      <tr><th>순매매량</th><th>순매매량</th><th>보유주수</th><th>보유율</th></tr>
      <tr><td>2026.12.16</td><td>10,500</td><td>200</td><td>+1.9%</td><td>100,000</td><td>+5,000</td><td>+12,000</td><td>100</td><td>1.0%</td></tr>
      <tr><td>2026.12.15</td><td>10,300</td><td>100</td><td>+1.0%</td><td>90,000</td><td>-1,000</td><td>+3,000</td><td>88</td><td>0.9%</td></tr>
      <tr><td>2026.12.14</td><td>10,200</td><td>50</td><td>+0.5%</td><td>80,000</td><td>+2,000</td><td>+1,000</td><td>85</td><td>0.8%</td></tr>
    </table>
    """
    hist_sup = parse_naver_frgn_html(frgn_html)
    assert hist_sup["2026-12-16"] == (12000, 5000)
    # 12/15 기준 슬라이스 시 미래(12/16) 수급은 절대 포함되지 않음(Zero-Lookahead)
    win_15 = build_supply_window_from_history(hist_sup, end_date="2026-12-15", days=5)
    assert win_15 is not None
    assert win_15["frgn_today"] == 3000 and win_15["orgn_today"] == -1000
    assert win_15["frgn_3d"] == 4000 and win_15["supply_source"] == "real_naver"

    # 6. 무누수 Purged Train/OOS 워크포워드 보정 + LIVE 시그널 100% 보존 + 리포트 포맷 검증
    dates_wf = _trading_dates(210, end="2026-12-16")
    df_wf_a = _make_track_a_vcp_df(dates_wf)
    wf_store = StorageRepo(data_dir=tmp_path / "wf_prod")
    # 기존 LIVE 시그널 1건 선삽입 -> 워크포워드 실행 후에도 100% 보존 확인
    wf_store.upsert_signal(
        {
            "signal_id": "20261215_999999_A",
            "signal_date": "2026-12-15",
            "origin": "LIVE",
            "market": "KOSPI",
            "code": "999999",
            "name": "보존대상실전주",
            "track": "TRACK_A_VCP",
            "entry_price": 10_000,
            "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 4.0},
            "snapshot": {"market": "KOSPI", "market_regime": "NORMAL"},
            "tracking": {"status": "ACTIVE"},
            "error_tags": [],
        }
    )
    wf_prov = MockProvider(
        universe=[
            {
                "code": "100010",
                "name": "워크포워드테스트",
                "market": "KOSPI",
                "marcap": 600_000_000_000,
                "trading_val": float(df_wf_a.iloc[-1]["amount"]),
                "price": float(df_wf_a.iloc[-1]["close"]),
                "chg_pct": 4.2,
            }
        ],
        ohlcv_map={"100010": df_wf_a},
        supply_map={"100010": sup_ok},
        index_df=_make_index_df(dates_wf, weak=False),
    )
    wf_res = run_walkforward_calibration(
        provider=wf_prov,
        storage=wf_store,
        lookback_days=40,
        max_stocks=10,
        dry_run=False,
        fetch_historical_supply=False,
    )
    assert wf_res["ok"] is True
    assert wf_res["days_replayed"] == 40
    assert wf_res["walkforward_validation"]["run_date"] == dates_wf[-1]
    assert any(s["signal_id"] == "20261215_999999_A" for s in wf_store.get_signals())

    wf_msg = format_walkforward_calibration_message(wf_res)
    assert "워크포워드 OOS 정밀 검증 완료" in wf_msg
    daily_msg = format_top20_analysis_message(
        {"updated": 1, "completed": 1},
        {"summary": {"date": "2026-12-16", "top20_count": 20, "hit_count": 2, "hit_rate_pct": 10.0, "hits": [], "misses": []}},
        learning_result=adv_res,
    )
    assert "실전 완성도:" in daily_msg and "실현 성과:" in daily_msg
    wk_msg = format_weekly_report_message(build_weekly_report(storage=store_adv, as_of_date="2026-12-16"))
    assert "실현 기대값" in wk_msg and "실전 완성도 스코어" in wk_msg

    # 7. 중소형 계층 균형 샘플링 + 상한가 급등주 장중 점화(+5%) R:R + 기대값 교차 Track D 승격/독성차단 검증
    from engines.walkforward_calibrator import _select_stratified_universe

    fake_uni = []
    for idx_u in range(80):
        mkt_u = "KOSPI" if idx_u < 40 else "KOSDAQ"
        # 각 시장에 소형·중형·대형·초대형 고르게 배치하되 초대형주 거래대금을 압도적으로 크게 설정
        bucket_mod = idx_u % 4
        if bucket_mod == 0:
            mc_u, tv_u = 180_000_000_000, 3_000_000_000.0
        elif bucket_mod == 1:
            mc_u, tv_u = 600_000_000_000, 8_000_000_000.0
        elif bucket_mod == 2:
            mc_u, tv_u = 2_000_000_000_000, 20_000_000_000.0
        else:
            mc_u, tv_u = 10_000_000_000_000, 500_000_000_000.0
        fake_uni.append({"code": f"{700000 + idx_u:06d}", "name": f"종목{idx_u}", "market": mkt_u, "marcap": mc_u, "trading_val": tv_u})
    strat_20 = _select_stratified_universe(fake_uni, max_stocks=20)
    assert len(strat_20) == 20
    assert sum(1 for x in strat_20 if x["market"] == "KOSDAQ") == 10
    assert sum(1 for x in strat_20 if x["marcap"] < 1_000_000_000_000) >= 12  # 중소형주(소형+중형) 60%+ 보장

    # 상한가(+26%) 급등 마감 캔들: 종가 기준은 손절폭 과다(>15%)지만 장중 점화(+5%) 시점 블루스카이 R:R 통과 확인
    surge_rows = list(gap_rows[:-1])
    prev_s_c = float(surge_rows[-1]["close"])
    surge_rows.append(
        {
            "date": dates_g[-1],
            "open": round_to_tick(prev_s_c * 1.04),
            "high": round_to_tick(prev_s_c * 1.28),
            "low": round_to_tick(prev_s_c * 1.02),
            "close": round_to_tick(prev_s_c * 1.26),
            "volume": 450_000.0,
            "amount": float(prev_s_c * 1.26 * 450_000.0),
        }
    )
    tags_s, rr_meta_s = _extract_standard_features(
        code="123451",
        df_full=pd.DataFrame(surge_rows),
        supply_d1={"orgn_series": [100] * 5},
        sector_sync_codes=set(),
    )
    assert "GAP_BREAKAWAY" in tags_s and rr_meta_s["rr_viable_1to3"] is True

    # 상단 저항(+6%)이 막고 있는 상한가 캔들은 점화 R:R도 False로 정직하게 차단 확인
    blocked_surge = pd.DataFrame(surge_rows).copy()
    blocked_surge.loc[len(blocked_surge) - 25, "high"] = round_to_tick(prev_s_c * 1.11)
    blocked_surge.loc[len(blocked_surge) - 25, "volume"] = 500_000.0
    _tags_sb, rr_meta_sb = _extract_standard_features(
        code="123452",
        df_full=blocked_surge,
        supply_d1={"orgn_series": [100] * 5},
        sector_sync_codes=set(),
    )
    assert rr_meta_sb["rr_viable_1to3"] is False

    # 고빈도 Track D 패턴 승격(12회 중 6회 R:R 가능=50% >= 30%) + 과거 독성 기대값(-0.30R 이하) 패턴 차단 확인
    store_td_vol = StorageRepo(data_dir=tmp_path / "td_vol")
    store_td_vol.append_pattern_entries(
        [
            {
                "date": f"2026-12-{(k % 15) + 1:02d}",
                "code": f"7500{k:02d}",
                "name": f"매집{k}",
                "chg_pct": 18.0,
                "tags": ["UPPER_SHADOW_ABSORB", "BB_EXTREME_SQUEEZE"],
                "rr_viable_1to3": k < 6,
                "pre_entry_rr": 3.5 if k < 6 else 1.2,
            }
            for k in range(12)
        ]
    )
    # BB_EXTREME_SQUEEZE에는 과거 워크포워드 손실 9건(E[R] <= -1.0) 주입 -> 승격 차단, UPPER_SHADOW_ABSORB만 승격
    for m in range(9):
        store_td_vol.upsert_signal(
            {
                "signal_id": f"20261110_{760000 + m}_D",
                "signal_date": "2026-11-10",
                "origin": "BOOTSTRAP",
                "market": "KOSPI",
                "code": f"{760000 + m}",
                "name": f"독성BB{m}",
                "track": "TRACK_D_BB_EXTREME_SQUEEZE",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.5},
                "snapshot": {"market": "KOSPI", "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "stopped_out": True, "hit_10pct": False, "hit_3r": False, "realized_pct": -5.35, "realized_r": -1.07},
                "error_tags": ["RISK_BREACHED_EARLY"],
            }
        )
    res_td_vol = run_auto_learning(storage=store_td_vol, as_of_date="2026-12-16")
    assert "UPPER_SHADOW_ABSORB" in res_td_vol["promoted_track_d_patterns"]
    assert "BB_EXTREME_SQUEEZE" not in res_td_vol["promoted_track_d_patterns"]

    # 8. 무충돌 스테이지-병합(--stage-file / apply_walkforward_stage_file): 스테이징 이후 추가된 신규 LIVE 시그널 100% 보존 검증
    from engines.walkforward_calibrator import apply_walkforward_stage_file

    stage_path = tmp_path / "wf_stage.json"
    st_store = StorageRepo(data_dir=tmp_path / "wf_stage_prod")
    staged_res = run_walkforward_calibration(
        provider=wf_prov,
        storage=st_store,
        lookback_days=40,
        max_stocks=10,
        fetch_historical_supply=False,
        stage_file=stage_path,
    )
    assert staged_res["mode"] == "walkforward_staged" and stage_path.exists()
    # 스테이징 실행 도중 실시간 스캐너가 신규 LIVE 시그널을 저장한 상황 시뮬레이션
    st_store.upsert_signal(
        {
            "signal_id": "20261217_888888_A",
            "signal_date": "2026-12-17",
            "origin": "LIVE",
            "market": "KOSDAQ",
            "code": "888888",
            "name": "동시실전포착주",
            "track": "TRACK_A_VCP",
            "entry_price": 12_000,
            "rr_geometry": {"invalidation_ref_price": 11_400, "risk_pct": 5.0, "projected_rr": 4.2},
            "snapshot": {"market": "KOSDAQ", "market_regime": "NORMAL"},
            "tracking": {"status": "ACTIVE", "trailing_armed": True, "trail_stop_price": 12_500},
            "error_tags": [],
        }
    )
    applied_res = apply_walkforward_stage_file(stage_path, storage=st_store)
    assert applied_res["ok"] is True
    merged_by_id = {s["signal_id"]: s for s in st_store.get_signals()}
    assert "20261217_888888_A" in merged_by_id
    assert merged_by_id["20261217_888888_A"]["tracking"]["trailing_armed"] is True

    # 9. 옵션2 회귀 검증: BOOTSTRAP 5일 쿨다운 적용(LIVE는 무시) + 장기 코호트 120일 반감기·E[R]/PF 자동유보 검증
    cd_store = StorageRepo(data_dir=tmp_path / "boot_cd")
    cd_dates = _trading_dates(160, end="2026-12-16")
    df_cd = _make_track_a_vcp_df(cd_dates)
    cd_prov = MockProvider(
        universe=[{"code": "100010", "name": "쿨다운테스트", "market": "KOSPI", "marcap": 600_000_000_000, "trading_val": float(df_cd.iloc[-1]["amount"]), "price": float(df_cd.iloc[-1]["close"]), "chg_pct": 4.2}],
        ohlcv_map={"100010": df_cd},
        supply_map={"100010": sup_ok},
        index_df=_make_index_df(cd_dates, weak=False),
    )
    # 1) BOOTSTRAP 첫 포착 -> 저장 후 즉시 재스캔(BOOTSTRAP) 시 쿨다운 차단 확인
    r_boot1 = run_scan(provider=cd_prov, storage=cd_store, now_kst=datetime(2026, 12, 16, 14, 30, tzinfo=KST), send_notifications=False, origin="BOOTSTRAP")
    assert r_boot1["stats"]["matched_count"] == 1
    r_boot2 = run_scan(provider=cd_prov, storage=cd_store, now_kst=datetime(2026, 12, 16, 14, 30, tzinfo=KST), send_notifications=False, origin="BOOTSTRAP")
    assert r_boot2["stats"]["cooldown_skipped"] == 1 and r_boot2["stats"]["matched_count"] == 0
    # 2) 동일 종목을 LIVE 스캔할 때는 BOOTSTRAP 쿨다운에 막히지 않음 확인
    r_live = run_scan(provider=cd_prov, storage=cd_store, now_kst=datetime(2026, 12, 16, 14, 35, tzinfo=KST), send_notifications=False, origin="LIVE")
    assert r_live["stats"]["cooldown_skipped"] == 0 and r_live["stats"]["matched_count"] == 1

    # 3) 4개월 전(110일 전) BOOTSTRAP Track C 14전 1승 13패(아웃라이어 1건으로 avg_mfe > 4.0%) -> 120일 반감기+PF/E[R] 기준 자동 유보 & 가드 차단 확인
    hl_store = StorageRepo(data_dir=tmp_path / "hl_120")
    # 1건 아웃라이어 승자(+65% MFE -> 전체 avg_mfe > 4.0% 유발, 하지만 실현은 +0.5R 소익) + 13건 완패(-1.07R)
    hl_store.upsert_signal(
        {
            "signal_id": "20260901_770000_C",
            "signal_date": "2026-09-01",
            "origin": "BOOTSTRAP",
            "market": "KOSPI",
            "code": "770000",
            "name": "아웃라이어C",
            "track": "TRACK_C_TURNAROUND",
            "entry_price": 10_000,
            "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.5},
            "snapshot": {"market": "KOSPI", "sub_mode": "MA60_120_TURN", "marcap_uk": 5000.0, "rs_20d_diff": 8.0, "market_regime": "NORMAL"},
            "tracking": {"status": "COMPLETED", "mfe_pct": 65.0, "mae_pct": -1.0, "hit_10pct": True, "hit_3r": True, "realized_pct": 2.5, "realized_r": 0.5},
            "error_tags": [],
        }
    )
    for k in range(1, 14):
        hl_store.upsert_signal(
            {
                "signal_id": f"202609{(k % 20) + 1:02d}_{770000 + k}_C",
                "signal_date": f"2026-09-{(k % 20) + 1:02d}",
                "origin": "BOOTSTRAP",
                "market": "KOSPI",
                "code": f"{770000 + k}",
                "name": f"출혈C{k}",
                "track": "TRACK_C_TURNAROUND",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.2},
                "snapshot": {"market": "KOSPI", "sub_mode": "MA60_120_TURN", "marcap_uk": 5000.0, "rs_20d_diff": 8.0, "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "stopped_out": True, "autopsy_type": "TOXIC_BREAKOUT", "mfe_pct": 1.0, "mae_pct": -8.0, "hit_10pct": False, "hit_3r": False, "realized_pct": -5.35, "realized_r": -1.07},
                "error_tags": ["RISK_BREACHED_EARLY"],
            }
        )
    hl_res = run_auto_learning(storage=hl_store, as_of_date="2026-12-17")
    assert "TRACK_C_TURNAROUND" in hl_res["adaptive_params"]["disabled_tracks"]
    assert hl_res["toxic_patterns"]["TRACK_C_TURNAROUND|NORMAL"]["eff_n"] >= 6.0
    assert hl_res["toxic_patterns"]["TRACK_C_TURNAROUND|NORMAL"]["blocked"] is True


def test_walkforward_intraday_cutoff_and_realistic_autopsy_guards(tmp_path) -> None:
    from engines.auto_learner import run_auto_learning
    from engines.walkforward_calibrator import _filter_closed_replay_dates

    # 1) 장중(15:35 KST 이전)에는 미확정 당일 날짜 제외, 15:35 이후에는 포함
    dates = ["2026-12-15", "2026-12-16", "2026-12-17"]
    pre_close = datetime(2026, 12, 17, 10, 44, tzinfo=KST)
    at_close = datetime(2026, 12, 17, 15, 35, tzinfo=KST)
    assert _filter_closed_replay_dates(dates, now_kst=pre_close) == ["2026-12-15", "2026-12-16"]
    assert _filter_closed_replay_dates(dates, now_kst=at_close) == dates
    assert _filter_closed_replay_dates(dates, now_kst=pre_close, allow_intraday_today=True) == dates

    # 2) 혼합 부검(EARLY_ENTRY/NEUTRAL_CHOP/TOXIC_BREAKOUT) 실손실 구간이 과할인되지 않고 차단되며,
    #    양의 기대값 구간은 정상 통과해야 한다.
    st = StorageRepo(data_dir=tmp_path / "autopsy_realistic")
    aut_seq = ["EARLY_ENTRY", "EARLY_ENTRY", "EARLY_ENTRY", "NEUTRAL_CHOP", "NEUTRAL_CHOP", "TOXIC_BREAKOUT", "TOXIC_BREAKOUT", "TOXIC_BREAKOUT"]
    for idx, aut in enumerate(aut_seq):
        st.upsert_signal(
            {
                "signal_id": f"202610{10 + idx:02d}_{880000 + idx}_C",
                "signal_date": f"2026-10-{10 + idx:02d}",
                "origin": "BOOTSTRAP",
                "market": "KOSPI",
                "code": f"{880000 + idx}",
                "name": f"혼합손절{idx}",
                "track": "TRACK_C_TURNAROUND",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.2},
                "snapshot": {"market": "KOSPI", "sub_mode": "MA60_120_TURN", "marcap_uk": 5000.0, "rs_20d_diff": 8.0, "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "stopped_out": True, "autopsy_type": aut, "mfe_pct": 1.5, "mae_pct": -6.0, "hit_10pct": False, "hit_3r": False, "realized_pct": -5.35, "realized_r": -1.07},
                "error_tags": ["RISK_BREACHED_EARLY"],
            }
        )
    for idx in range(5):
        st.upsert_signal(
            {
                "signal_id": f"202611{10 + idx:02d}_{890000 + idx}_D",
                "signal_date": f"2026-11-{10 + idx:02d}",
                "origin": "LIVE",
                "market": "KOSDAQ",
                "code": f"{890000 + idx}",
                "name": f"정상승자{idx}",
                "track": "TRACK_D_DYNAMIC_DNA",
                "entry_price": 10_000,
                "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0, "projected_rr": 3.5},
                "snapshot": {"market": "KOSDAQ", "sub_mode": "DYNAMIC_DNA", "marcap_uk": 2000.0, "rs_20d_diff": 12.0, "market_regime": "NORMAL"},
                "tracking": {"status": "COMPLETED", "stopped_out": False, "mfe_pct": 22.0, "mae_pct": -1.5, "hit_10pct": True, "hit_3r": True, "realized_pct": 12.0, "realized_r": 2.4},
                "error_tags": [],
            }
        )
    res = run_auto_learning(storage=st, as_of_date="2026-12-17")
    assert res["toxic_patterns"]["TRACK_C_TURNAROUND|NORMAL"]["blocked"] is True
    assert res["toxic_patterns"]["TRACK_D|NORMAL"]["blocked"] is False
    assert res["learned_guards"].get("MARKET|TRACK_C_TURNAROUND|KOSPI", {}).get("blocked") is True
    assert "MARKET|TRACK_D|KOSDAQ" not in res["learned_guards"]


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







