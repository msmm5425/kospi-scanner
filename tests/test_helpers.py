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
