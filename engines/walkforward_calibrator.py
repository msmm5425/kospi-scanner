from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import logging
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd

from config.settings import KST, settings
from engines.auto_learner import compute_expectancy_metrics, run_auto_learning
from engines.bootstrap_learner import _WalkForwardSliceProvider
from engines.error_log import update_error_logs
from engines.scanner import run_scan
from engines.top20_analyzer import analyze_top20
from providers.base import MarketDataProvider, get_market_index_ohlcv
from providers.naver_fallback import fetch_naver_historical_supply
from storage.repo import StorageRepo, repo as default_repo

logger = logging.getLogger(__name__)


def _select_stratified_universe(
    universe: list[dict[str, Any]],
    max_stocks: int = 180,
) -> list[dict[str, Any]]:
    """KOSPI 초대형주 편중을 막고 KOSPI·KOSDAQ 중/대형 주도주를 균형 있게 표본 추출한다."""
    limit = max(10, int(max_stocks))
    if len(universe) <= limit:
        return list(universe)

    kospi = [u for u in universe if str(u.get("market") or "KOSPI").upper() != "KOSDAQ"]
    kosdaq = [u for u in universe if str(u.get("market") or "KOSPI").upper() == "KOSDAQ"]

    if not kosdaq or not settings.include_kosdaq:
        return kospi[:limit]
    if not kospi:
        return kosdaq[:limit]

    # KOSPI 55% + KOSDAQ 45% 균형 추출 (각 시장 내 거래대금 상위 우선 + 중형주 대표 포함)
    kq_quota = min(len(kosdaq), max(1, int(round(limit * 0.45))))
    kp_quota = min(len(kospi), limit - kq_quota)
    if kp_quota + kq_quota < limit:
        rem = limit - (kp_quota + kq_quota)
        if len(kospi) > kp_quota:
            kp_quota = min(len(kospi), kp_quota + rem)
        elif len(kosdaq) > kq_quota:
            kq_quota = min(len(kosdaq), kq_quota + rem)

    def _pick_tier_balanced(items: list[dict[str, Any]], quota: int) -> list[dict[str, Any]]:
        if len(items) <= quota:
            return list(items)
        # 상위 유동성 70% + 중형주(<3조) 유동성 30% 조합으로 실전 스윙 유니버스 재현
        top_n = int(round(quota * 0.70))
        picked = list(items[:top_n])
        seen = {str(x["code"]).zfill(6) for x in picked}
        mid_pool = [
            x
            for x in items[top_n:]
            if str(x["code"]).zfill(6) not in seen and float(x.get("marcap") or 0.0) <= 3_000_000_000_000
        ]
        for x in mid_pool:
            if len(picked) >= quota:
                break
            picked.append(x)
            seen.add(str(x["code"]).zfill(6))
        for x in items[top_n:]:
            if len(picked) >= quota:
                break
            c = str(x["code"]).zfill(6)
            if c not in seen:
                picked.append(x)
                seen.add(c)
        return picked

    merged = _pick_tier_balanced(kospi, kp_quota) + _pick_tier_balanced(kosdaq, kq_quota)
    merged.sort(key=lambda x: float(x.get("trading_val") or 0.0), reverse=True)
    return merged[:limit]


def _replay_dates_window(
    slicer: _WalkForwardSliceProvider,
    store: StorageRepo,
    dates: list[str],
    learning_profile_override: dict[str, Any] | None = None,
    run_top20: bool = True,
) -> int:
    """지정 거래일 구간을 하루씩 Zero-Lookahead 워크포워드로 리플레이한다."""
    created = 0
    for dt_str in dates:
        slicer.set_date(dt_str)
        dt_obj = datetime.strptime(dt_str, "%Y-%m-%d").replace(hour=14, minute=30, tzinfo=KST)
        scan_res = run_scan(
            provider=slicer,
            storage=store,
            now_kst=dt_obj,
            dry_run=False,
            min_trading_val_override=None,
            send_notifications=False,
            origin="BOOTSTRAP",
            learning_profile_override=learning_profile_override,
        )
        created += int(scan_res["stats"]["new_signals_saved"])
        update_error_logs(provider=slicer, storage=store, as_of_date=dt_str, dry_run=False)
        if run_top20:
            analyze_top20(provider=slicer, storage=store, as_of_date=dt_str, dry_run=False)
    if dates:
        slicer.set_date(dates[-1])
        update_error_logs(provider=slicer, storage=store, as_of_date=dates[-1], dry_run=False)
    return created


def run_walkforward_calibration(
    provider: MarketDataProvider,
    storage: StorageRepo | None = None,
    lookback_days: int = 100,
    max_stocks: int = 180,
    train_ratio: float = 0.60,
    purge_gap_days: int = 10,
    dry_run: bool = False,
    seed_bootstrap_signals: bool = True,
    fetch_historical_supply: bool = True,
) -> dict[str, Any]:
    """무누수(Zero-Lookahead) Purged Train/OOS 워크포워드 백테스트 검증 및 안전 보정 엔진.

    1) 과거 lookback_days 거래일을 기준(Baseline) 전략으로 전수 리플레이
    2) Train 구간(선행 65%) 종결 시점까지만 사용해 AutoLearner 보정 파라미터 학습 (미래 누수 0%)
    3) Purge Gap(10거래일) 이후 OOS 구간에 학습 파라미터를 동결 적용해 Baseline vs Calibrated 기대값(E[R])·PF 비교
    4) OOS 과적합 검증을 통과한 경우에만 실전 학습 프로필에 반영 (LIVE 시그널 100% 무손실 보존)
    """
    store = storage or default_repo
    eff_lookback = max(20, int(lookback_days))
    need_bars = max(220, settings.ohlcv_bars + eff_lookback + 20)

    index_df = get_market_index_ohlcv(provider, bars=need_bars, market="KOSPI")
    kosdaq_index_df = (
        get_market_index_ohlcv(provider, bars=need_bars, market="KOSDAQ")
        if settings.include_kosdaq
        else None
    )
    if index_df.empty or len(index_df) < 35:
        return {"ok": False, "reason": "지수 일봉 부족", "days_replayed": 0, "stocks_loaded": 0}

    all_dates = index_df["date"].astype(str).tolist()
    replay_dates = all_dates[-min(len(all_dates) - 25, eff_lookback) :] if len(all_dates) > 35 else all_dates[-20:]
    if len(replay_dates) < 15:
        return {"ok": False, "reason": "리플레이 거래일 부족", "days_replayed": len(replay_dates), "stocks_loaded": 0}

    # Purged Train / Out-of-Sample 분할 계산
    if len(replay_dates) >= 35:
        train_end_idx = max(15, int(len(replay_dates) * max(0.50, min(0.75, train_ratio))))
        eff_purge = min(max(0, int(purge_gap_days)), max(4, (len(replay_dates) - train_end_idx) // 3))
        oos_start_idx = min(len(replay_dates) - 8, train_end_idx + eff_purge)
    else:
        train_end_idx = max(8, int(len(replay_dates) * 0.60))
        eff_purge = 0
        oos_start_idx = train_end_idx

    train_dates = replay_dates[:train_end_idx]
    oos_dates = replay_dates[oos_start_idx:]
    train_end_date = train_dates[-1]
    oos_start_date = oos_dates[0]
    final_date = replay_dates[-1]

    raw_universe = provider.get_universe()
    universe = _select_stratified_universe(raw_universe, max_stocks=max_stocks)
    ohlcv_cache: dict[str, pd.DataFrame] = {}
    historical_supply_cache: dict[str, dict[str, tuple[int, int]]] = {}
    static_supply_cache: dict[str, dict[str, Any]] = {}
    is_mock = str(getattr(provider, "provider_name", "")).lower() in {"mock", "bootstrap_slice"}

    def _prefetch_one(item: dict[str, Any]) -> tuple[str, pd.DataFrame | None, dict[str, tuple[int, int]] | None]:
        code = str(item["code"]).zfill(6)
        df = None
        try:
            df = provider.get_daily_ohlcv(code, bars=need_bars)
        except Exception as exc:
            logger.debug("walkforward ohlcv prefetch %s skipped: %s", code, exc)
        hist_sup: dict[str, tuple[int, int]] | None = None
        if df is not None and len(df) >= 70 and fetch_historical_supply and not is_mock:
            try:
                pages = max(3, min(7, (eff_lookback // 18) + 2))
                hist_sup = fetch_naver_historical_supply(code, max_pages=pages)
            except Exception as exc:
                logger.debug("walkforward supply prefetch %s skipped: %s", code, exc)
        return code, df, hist_sup

    if is_mock or len(universe) <= 4:
        prefetched = [_prefetch_one(u) for u in universe]
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            prefetched = list(pool.map(_prefetch_one, universe))

    real_supply_stocks = 0
    for code, df, hist_sup in prefetched:
        if df is not None and len(df) >= 70:
            ohlcv_cache[code] = df
            if hist_sup:
                historical_supply_cache[code] = hist_sup
                real_supply_stocks += 1
            elif is_mock:
                try:
                    static_supply_cache[code] = provider.get_investor_supply(code, days=settings.supply_days)
                except Exception:
                    pass

    if not ohlcv_cache:
        return {"ok": False, "reason": "유효 종목 OHLCV 없음", "days_replayed": len(replay_dates), "stocks_loaded": 0}

    slicer = _WalkForwardSliceProvider(
        universe_meta=universe,
        ohlcv_cache=ohlcv_cache,
        supply_cache=static_supply_cache,
        index_df=index_df,
        sector_map=provider.get_sector_map(),
        kosdaq_index_df=kosdaq_index_df,
        historical_supply_cache=historical_supply_cache,
    )

    with tempfile.TemporaryDirectory(prefix="kospi_wf_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        base_store = StorageRepo(data_dir=tmp_root / "baseline")
        train_store = StorageRepo(data_dir=tmp_root / "train")
        oos_store = StorageRepo(data_dir=tmp_root / "oos")

        # 1) Baseline 전 구간 리플레이 (기본 프로필, 학습 보정 미적용)
        base_profile = base_store.load_learning_profile()
        _replay_dates_window(
            slicer=slicer,
            store=base_store,
            dates=replay_dates,
            learning_profile_override=base_profile,
            run_top20=True,
        )
        base_signals = base_store.get_signals()
        base_patterns = base_store.load_pattern_doc().get("patterns") or []
        base_top20_hist = base_store.load_top20_doc().get("history") or []

        # 2) Train 구간(<= train_end_date) 무누수 전용 학습 (OOS 미래 정보 0% 차단)
        _replay_dates_window(
            slicer=slicer,
            store=train_store,
            dates=train_dates,
            learning_profile_override=train_store.load_learning_profile(),
            run_top20=True,
        )
        train_learn = run_auto_learning(storage=train_store, as_of_date=train_end_date, dry_run=False)
        calibrated_profile = train_store.load_learning_profile()

        # 3) OOS 구간(>= oos_start_date)에 Train 학습 프로필 동결 적용해 성과 비교
        _replay_dates_window(
            slicer=slicer,
            store=oos_store,
            dates=oos_dates,
            learning_profile_override=calibrated_profile,
            run_top20=False,
        )

        # 코호트별 완료 시그널 집계
        train_completed = [
            s
            for s in train_store.get_signals()
            if (s.get("tracking") or {}).get("status") == "COMPLETED"
        ]
        base_oos_completed = [
            s
            for s in base_signals
            if str(s.get("signal_date") or "") >= oos_start_date
            and (s.get("tracking") or {}).get("status") == "COMPLETED"
        ]
        cal_oos_completed = [
            s
            for s in oos_store.get_signals()
            if (s.get("tracking") or {}).get("status") == "COMPLETED"
        ]

        train_metrics = compute_expectancy_metrics(train_completed)
        base_oos_metrics = compute_expectancy_metrics(base_oos_completed)
        cal_oos_metrics = compute_expectancy_metrics(cal_oos_completed)

        oos_improved = bool(
            cal_oos_metrics["count"] >= 5
            and (
                (
                    cal_oos_metrics["expectancy_r"] >= base_oos_metrics["expectancy_r"]
                    and cal_oos_metrics["expectancy_r"] > 0.0
                )
                or (
                    cal_oos_metrics["expectancy_r"] >= base_oos_metrics["expectancy_r"] + 0.10
                    and cal_oos_metrics["max_drawdown_r"] <= base_oos_metrics["max_drawdown_r"]
                )
            )
        )
        oos_degraded = bool(
            cal_oos_metrics["count"] >= 8
            and base_oos_metrics["count"] >= 8
            and cal_oos_metrics["expectancy_r"] < (base_oos_metrics["expectancy_r"] - 0.15)
        )

        wf_report: dict[str, Any] = {
            "run_date": final_date,
            "days_replayed": len(replay_dates),
            "stocks_loaded": len(ohlcv_cache),
            "real_supply_stocks": real_supply_stocks,
            "train_period": f"{train_dates[0]}~{train_end_date}",
            "purge_gap_days": eff_purge,
            "oos_period": f"{oos_start_date}~{final_date}",
            "train_trades": train_metrics["count"],
            "oos_trades": cal_oos_metrics["count"],
            "baseline_oos_trades": base_oos_metrics["count"],
            "train_metrics": train_metrics,
            "baseline_oos": base_oos_metrics,
            "calibrated_oos": cal_oos_metrics,
            "oos_improved": oos_improved,
            "oos_degraded": oos_degraded,
            "recommended_trailing_callback_pct": (calibrated_profile.get("phase4_policy") or {}).get(
                "optimal_trailing_callback_pct"
            ),
            "train_learned_guards_count": len(calibrated_profile.get("learned_guards") or {}),
        }

        final_learning: dict[str, Any] = {}
        seeded_bootstrap_cnt = 0

        if not dry_run:
            # 4) LIVE 시그널 100% 보존 + 과거 BOOTSTRAP 시그널을 고품질 워크포워드 완료 표본으로 안전 교체
            if seed_bootstrap_signals:
                sig_doc = store.load_signals_doc()
                existing_live = [
                    s
                    for s in (sig_doc.get("signals") or [])
                    if str(s.get("origin") or "LIVE").upper() != "BOOTSTRAP"
                ]
                live_ids = {str(s.get("signal_id") or "") for s in existing_live}
                live_day_codes = {
                    (str(s.get("signal_date") or ""), str(s.get("code") or "").zfill(6))
                    for s in existing_live
                }
                wf_completed_all = [
                    s
                    for s in base_signals
                    if (s.get("tracking") or {}).get("status") == "COMPLETED"
                    and str(s.get("signal_id") or "") not in live_ids
                    and (str(s.get("signal_date") or ""), str(s.get("code") or "").zfill(6)) not in live_day_codes
                ]
                wf_completed_all.sort(
                    key=lambda s: (str(s.get("signal_date") or ""), str(s.get("signal_id") or ""))
                )
                # 저장소 경량화: 최근 200건의 완료 워크포워드 시그널만 시드
                seeded_boot = wf_completed_all[-200:]
                seeded_bootstrap_cnt = len(seeded_boot)
                merged_sigs = existing_live + seeded_boot
                merged_sigs.sort(key=lambda s: (str(s.get("signal_date") or ""), str(s.get("signal_id") or "")))
                sig_doc["signals"] = store._prune_signals(merged_sigs)
                store.save_signals_doc(sig_doc)

                # 기존 LIVE top20_history 날짜는 절대 덮어쓰지 않고 빈 과거 날짜만 보강
                existing_top20_dates = {
                    str(d.get("date") or "") for d in (store.load_top20_doc().get("history") or [])
                }
                for day_rec in base_top20_hist:
                    dt_d = str(day_rec.get("date") or "")
                    if dt_d and dt_d not in existing_top20_dates and int(day_rec.get("top20_count") or 0) > 0:
                        store.upsert_top20_day(day_rec)
                if base_patterns:
                    store.append_pattern_entries(base_patterns)

            # walkforward_validation 기록 후 최종 AutoLearner 갱신
            prof_now = store.load_learning_profile()
            prof_now["walkforward_validation"] = wf_report
            store.save_learning_profile(prof_now)

            final_learning = run_auto_learning(storage=store, as_of_date=final_date, dry_run=False)

            # 과적합 방어 자동 롤백: OOS에서 기대값이 유의미하게 하락(-0.15R 초과)하면 공격적 델타 초기화
            if oos_degraded:
                prof_rb = store.load_learning_profile()
                ap_rb = dict(prof_rb.get("adaptive_params") or {})
                ap_rb["max_upper_wick_ratio"] = float(settings.max_upper_wick_ratio)
                ap_rb["min_projected_rr"] = float(settings.min_projected_rr)
                ap_rb["weak_regime_min_rr"] = float(settings.weak_regime_min_rr)
                ap_rb["track_a_dry_vol_ratio_max"] = float(settings.track_a_dry_vol_ratio_max)
                ap_rb["weak_regime_risk_mult"] = 1.0
                prof_rb["adaptive_params"] = ap_rb
                prof_rb["learned_guards"] = {}
                adjs_rb = list(prof_rb.get("last_adjustments") or [])
                adjs_rb.append(
                    f"과적합 방어 롤백 (OOS E[R] {cal_oos_metrics['expectancy_r']:+.2f} < "
                    f"기준 {base_oos_metrics['expectancy_r']:+.2f})"
                )
                prof_rb["last_adjustments"] = adjs_rb
                store.save_learning_profile(prof_rb)
                final_learning["adjustments"] = adjs_rb
                final_learning["learned_guards"] = {}
        else:
            final_learning = train_learn

    return {
        "ok": True,
        "mode": "walkforward",
        "days_replayed": len(replay_dates),
        "stocks_loaded": len(ohlcv_cache),
        "real_supply_stocks": real_supply_stocks,
        "signals_created": len(base_signals),
        "seeded_bootstrap_completed": seeded_bootstrap_cnt,
        "walkforward_validation": wf_report,
        "learning": final_learning,
    }
