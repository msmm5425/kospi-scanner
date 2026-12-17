from __future__ import annotations

from bisect import bisect_right
import logging
from datetime import datetime
from typing import Any

import pandas as pd

from config.settings import KST, settings
from engines.auto_learner import run_auto_learning
from engines.error_log import update_error_logs
from engines.scanner import run_scan
from engines.top20_analyzer import analyze_top20
from providers.base import MarketDataProvider, get_market_index_ohlcv
from providers.naver_fallback import build_supply_window_from_history
from storage.repo import StorageRepo, repo as default_repo

logger = logging.getLogger(__name__)


class _WalkForwardSliceProvider(MarketDataProvider):
    """선조회한 일봉·지수 캐시를 날짜별 무누수(zero-lookahead) 슬라이스로 제공하는 내부 어댑터."""

    provider_name = "bootstrap_slice"

    def __init__(
        self,
        universe_meta: list[dict[str, Any]],
        ohlcv_cache: dict[str, pd.DataFrame],
        supply_cache: dict[str, dict[str, Any]],
        index_df: pd.DataFrame,
        sector_map: dict[str, str] | None = None,
        kosdaq_index_df: pd.DataFrame | None = None,
        historical_supply_cache: dict[str, dict[str, tuple[int, int]]] | None = None,
    ):
        self._universe_meta = {str(u["code"]).zfill(6): u for u in universe_meta}
        self._ohlcv: dict[str, pd.DataFrame] = {}
        self._dates_by_code: dict[str, list[str]] = {}
        self._latest_close: dict[str, float] = {}
        for c, raw_df in ohlcv_cache.items():
            norm_c = str(c).zfill(6)
            if raw_df is None or raw_df.empty:
                continue
            df_sorted = raw_df.sort_values("date").reset_index(drop=True)
            self._ohlcv[norm_c] = df_sorted
            self._dates_by_code[norm_c] = df_sorted["date"].astype(str).tolist()
            self._latest_close[norm_c] = float(df_sorted["close"].iloc[-1]) if len(df_sorted) else 0.0

        self._supply = supply_cache
        self._historical_supply = historical_supply_cache or {}
        self._index_df = index_df.sort_values("date").reset_index(drop=True) if index_df is not None and not index_df.empty else index_df
        self._index_dates = self._index_df["date"].astype(str).tolist() if self._index_df is not None and not self._index_df.empty else []
        kq_src = kosdaq_index_df if kosdaq_index_df is not None and not kosdaq_index_df.empty else self._index_df
        self._kosdaq_index_df = kq_src.sort_values("date").reset_index(drop=True) if kq_src is not None and not kq_src.empty else kq_src
        self._kosdaq_dates = self._kosdaq_index_df["date"].astype(str).tolist() if self._kosdaq_index_df is not None and not self._kosdaq_index_df.empty else []
        self._sector_map = sector_map or {}
        self.current_date: str = ""

    def _slice_end_pos(self, dates: list[str], eff_date: str) -> int:
        if not eff_date:
            return len(dates)
        return bisect_right(dates, eff_date)

    def set_date(self, target_date: str) -> None:
        self.current_date = target_date

    def get_universe(
        self,
        min_cap: int | None = None,
        max_cap: int | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        eff = self.current_date
        for code, df in self._ohlcv.items():
            pos = self._slice_end_pos(self._dates_by_code[code], eff)
            if pos < 2:
                continue
            last = df.iloc[pos - 1]
            prev = df.iloc[pos - 2]
            prev_c = float(prev["close"])
            close_p = float(last["close"])
            chg = ((close_p - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
            meta = self._universe_meta.get(code) or {}
            base_mc = int(meta.get("marcap", 500_000_000_000))
            lat_c = self._latest_close.get(code, 0.0)
            hist_mc = int(round(base_mc * (close_p / lat_c))) if (base_mc > 0 and lat_c > 0 and close_p > 0) else base_mc
            out.append(
                {
                    "code": code,
                    "name": meta.get("name", code),
                    "market": str(meta.get("market") or "KOSPI").upper(),
                    "marcap": max(1, hist_mc),
                    "trading_val": float(last.get("amount") or (close_p * float(last["volume"]))),
                    "price": close_p,
                    "chg_pct": round(chg, 2),
                }
            )
        out.sort(key=lambda x: x["trading_val"], reverse=True)
        return out

    def get_safety_status(self, code: str) -> dict[str, Any]:
        norm = str(code).zfill(6)
        df = self._ohlcv.get(norm)
        if df is None:
            return {"is_safe": False, "reject_reason": "데이터 없음", "price": 0.0, "chg_pct": 0.0, "trading_val": 0.0}
        pos = self._slice_end_pos(self._dates_by_code[norm], self.current_date)
        if pos < 2:
            return {"is_safe": False, "reject_reason": "데이터 부족", "price": 0.0, "chg_pct": 0.0, "trading_val": 0.0}
        last = df.iloc[pos - 1]
        prev = df.iloc[pos - 2]
        close_p = float(last["close"])
        open_p = float(last["open"])
        vol = float(last["volume"])
        prev_c = float(prev["close"])
        chg = ((close_p - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
        tval = float(last.get("amount") or (close_p * vol))
        is_safe = close_p > 0 and open_p > 0 and vol > 0
        return {
            "is_safe": is_safe,
            "reject_reason": "" if is_safe else "거래정지",
            "price": close_p,
            "open": open_p,
            "high": float(last["high"]),
            "low": float(last["low"]),
            "volume": vol,
            "chg_pct": round(chg, 2),
            "trading_val": tval,
        }

    def get_daily_ohlcv(
        self,
        code: str,
        bars: int = 150,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        norm = str(code).zfill(6)
        df = self._ohlcv.get(norm)
        if df is None or df.empty:
            return pd.DataFrame()
        eff = end_date or self.current_date
        pos = self._slice_end_pos(self._dates_by_code[norm], eff)
        start = max(0, pos - max(1, int(bars)))
        return df.iloc[start:pos].reset_index(drop=True)

    def get_investor_supply(
        self,
        code: str,
        days: int = 5,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        norm = str(code).zfill(6)
        eff = end_date or self.current_date
        # 1) 실측 일별 외인·기관 수급 이력(무누수 슬라이스) 최우선 사용
        hist_map = self._historical_supply.get(norm)
        if hist_map and eff:
            real_sup = build_supply_window_from_history(hist_map, end_date=eff, days=days)
            if real_sup is not None:
                return real_sup
        # 2) 정적 수급 캐시(Mock 테스트 등)
        sup = self._supply.get(norm)
        if sup:
            return dict(sup)
        # 3) 과거 수급 미조회 시 단순 양봉(+1000) 가짜 수급 대신 엄격한 CLV*거래량 매집 프록시 사용
        df = self.get_daily_ohlcv(norm, bars=max(days + 6, 12), end_date=eff)
        if len(df) >= 6:
            tail_w = df.tail(max(days, 5)).reset_index(drop=True)
            vol_avg = float(df["volume"].iloc[:-1].tail(10).mean()) if len(df) > 1 else 0.0
            flows: list[int] = []
            for _, r in tail_w.iterrows():
                hi = float(r["high"])
                lo = float(r["low"])
                cl = float(r["close"])
                op = float(r["open"])
                vol = float(r["volume"])
                span = hi - lo
                clv = (((cl - lo) - (hi - cl)) / span) if span > 0 else (0.5 if cl > op else -0.5)
                # 종가가 상단권(CLV > 0.2)이고 거래량이 평균 이상일 때만 순매수 추정, 반대는 순매도
                if clv >= 0.20 and (vol_avg <= 0 or vol >= vol_avg * 0.90):
                    flows.append(int(round(vol * clv * 0.12)))
                elif clv <= -0.20:
                    flows.append(int(round(vol * clv * 0.12)))
                else:
                    flows.append(0)
            w3 = flows[-3:]
            w5 = flows[-max(1, int(days)) :]
            today_f = flows[-1]
            return {
                "frgn_today": today_f // 2,
                "orgn_today": today_f - (today_f // 2),
                "frgn_3d": sum(w3) // 2,
                "orgn_3d": sum(w3) - (sum(w3) // 2),
                "total_5d": sum(w5),
                "pos_days_5d": sum(1 for x in w5 if x > 0),
                "intraday_pending": False,
                "orgn_series": [x - (x // 2) for x in w5],
                "supply_source": "clv_proxy",
            }
        return {
            "frgn_today": 0,
            "orgn_today": 0,
            "frgn_3d": 0,
            "orgn_3d": 0,
            "total_5d": 0,
            "pos_days_5d": 0,
            "intraday_pending": True,
            "orgn_series": [],
            "supply_source": "empty",
        }

    def get_index_ohlcv(
        self,
        bars: int = 100,
        end_date: str | None = None,
        market: str = "KOSPI",
    ) -> pd.DataFrame:
        eff = end_date or self.current_date
        is_kq = str(market or "KOSPI").upper() == "KOSDAQ"
        base_df = self._kosdaq_index_df if is_kq else self._index_df
        dates = self._kosdaq_dates if is_kq else self._index_dates
        if base_df is None or base_df.empty:
            return pd.DataFrame()
        pos = self._slice_end_pos(dates, eff)
        start = max(0, pos - max(1, int(bars)))
        return base_df.iloc[start:pos].reset_index(drop=True)

    def get_top_gainers(
        self,
        top_n: int = 20,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        eff = end_date or self.current_date
        rows: list[dict[str, Any]] = []
        for code, df in self._ohlcv.items():
            pos = self._slice_end_pos(self._dates_by_code[code], eff)
            if pos < 2:
                continue
            last = df.iloc[pos - 1]
            if eff and str(last["date"]) != eff:
                continue
            prev_c = float(df.iloc[pos - 2]["close"])
            close_p = float(last["close"])
            chg = ((close_p - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0
            tval = float(last.get("amount") or (close_p * float(last["volume"])))
            if close_p <= 0 or tval < settings.top20_min_trading_val_krw or chg < 5.0:
                continue
            meta = self._universe_meta.get(code) or {}
            base_mc = int(meta.get("marcap", 500_000_000_000))
            lat_c = self._latest_close.get(code, 0.0)
            hist_mc = int(round(base_mc * (close_p / lat_c))) if (base_mc > 0 and lat_c > 0 and close_p > 0) else base_mc
            rows.append(
                {
                    "code": code,
                    "name": meta.get("name", code),
                    "market": str(meta.get("market") or "KOSPI").upper(),
                    "close": close_p,
                    "chg_pct": round(chg, 2),
                    "trading_val": tval,
                    "marcap": max(1, hist_mc),
                }
            )
        rows.sort(key=lambda x: x["chg_pct"], reverse=True)
        return rows[: max(1, int(top_n))]

    def get_sector_map(self) -> dict[str, str]:
        return dict(self._sector_map)


def run_bootstrap_learning(
    provider: MarketDataProvider,
    storage: StorageRepo | None = None,
    lookback_days: int = 25,
    max_stocks: int = 60,
    dry_run: bool = False,
) -> dict[str, Any]:
    """최근 lookback_days 거래일을 워크포워드 리플레이해 BOOTSTRAP 학습 표본·패턴 큐·자동보정을 시드한다."""
    store = storage or default_repo
    need_bars = max(185, settings.ohlcv_bars + lookback_days + 15)

    index_df = get_market_index_ohlcv(provider, bars=need_bars, market="KOSPI")
    kosdaq_index_df = (
        get_market_index_ohlcv(provider, bars=need_bars, market="KOSDAQ")
        if settings.include_kosdaq
        else None
    )
    if index_df.empty or len(index_df) < 30:
        return {"days_replayed": 0, "signals_created": 0, "learning": {}}

    all_dates = index_df["date"].astype(str).tolist()
    replay_dates = all_dates[-max(5, int(lookback_days)) :]

    universe = provider.get_universe()[: max(10, int(max_stocks))]
    ohlcv_cache: dict[str, pd.DataFrame] = {}
    supply_cache: dict[str, dict[str, Any]] = {}

    for item in universe:
        code = str(item["code"]).zfill(6)
        try:
            df = provider.get_daily_ohlcv(code, bars=need_bars)
            if df is not None and len(df) >= 70:
                ohlcv_cache[code] = df
        except Exception as e:
            logger.debug("bootstrap prefetch %s skipped: %s", code, e)

    slicer = _WalkForwardSliceProvider(
        universe_meta=universe,
        ohlcv_cache=ohlcv_cache,
        supply_cache=supply_cache,
        index_df=index_df,
        sector_map=provider.get_sector_map(),
        kosdaq_index_df=kosdaq_index_df,
    )

    existing_top20_dates = {
        str(d.get("date") or "") for d in (store.load_top20_doc().get("history") or [])
    }

    total_created = 0
    for dt_str in replay_dates:
        slicer.set_date(dt_str)
        dt_obj = datetime.strptime(dt_str, "%Y-%m-%d").replace(hour=14, minute=30, tzinfo=KST)
        scan_res = run_scan(
            provider=slicer,
            storage=store,
            now_kst=dt_obj,
            dry_run=dry_run,
            min_trading_val_override=None,
            send_notifications=False,
            origin="BOOTSTRAP",
        )
        total_created += int(scan_res["stats"]["new_signals_saved"])

        if not dry_run:
            update_error_logs(provider=slicer, storage=store, as_of_date=dt_str, dry_run=False)
            if dt_str not in existing_top20_dates:
                analyze_top20(provider=slicer, storage=store, as_of_date=dt_str, dry_run=False)

    # 최종 날짜 기준 오답노트 및 AutoLearner 갱신
    final_date = replay_dates[-1]
    slicer.set_date(final_date)
    err_final = update_error_logs(provider=slicer, storage=store, as_of_date=final_date, dry_run=dry_run)
    learn_res = run_auto_learning(storage=store, as_of_date=final_date, dry_run=dry_run)

    return {
        "days_replayed": len(replay_dates),
        "stocks_loaded": len(ohlcv_cache),
        "signals_created": total_created,
        "error_updated": err_final["updated"],
        "error_completed": err_final["completed"],
        "learning": learn_res,
    }
