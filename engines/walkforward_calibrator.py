from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, time as dt_time
import json
import logging
from pathlib import Path
import tempfile
import threading
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from config.settings import KST, settings
from engines.auto_learner import (
    _update_dynamic_dna_formula,
    compute_expectancy_metrics,
    run_auto_learning,
)
from engines.bootstrap_learner import _WalkForwardSliceProvider
from engines.error_log import update_error_logs
from engines.scanner import run_scan
from engines.top20_analyzer import analyze_top20
from providers.base import MarketDataProvider, get_market_index_ohlcv
from providers.naver_fallback import fetch_naver_fchart_ohlcv, fetch_naver_historical_supply
from storage.repo import StorageRepo, repo as default_repo

logger = logging.getLogger(__name__)


def _select_stratified_universe(
    universe: list[dict[str, Any]],
    max_stocks: int = 550,
) -> list[dict[str, Any]]:
    """KOSPI·KOSDAQ × 4개 시총 티어(소형40/중형35/대형20/초대형5)를 회전율·거래대금 기준으로 균형 추출한다."""
    limit = max(10, int(max_stocks))
    if len(universe) <= limit:
        return list(universe)

    kospi = [u for u in universe if str(u.get("market") or "KOSPI").upper() != "KOSDAQ"]
    kosdaq = [u for u in universe if str(u.get("market") or "KOSPI").upper() == "KOSDAQ"]

    if not kosdaq or not settings.include_kosdaq:
        market_groups = [(kospi, limit)]
    elif not kospi:
        market_groups = [(kosdaq, limit)]
    else:
        kq_quota = min(len(kosdaq), max(1, limit // 2))
        kp_quota = min(len(kospi), limit - kq_quota)
        if kp_quota + kq_quota < limit:
            rem = limit - (kp_quota + kq_quota)
            if len(kospi) > kp_quota:
                kp_quota = min(len(kospi), kp_quota + rem)
            elif len(kosdaq) > kq_quota:
                kq_quota = min(len(kosdaq), kq_quota + rem)
        market_groups = [(kospi, kp_quota), (kosdaq, kq_quota)]

    def _activity_score(item: dict[str, Any]) -> float:
        tval = float(item.get("trading_val") or 0.0)
        mc = float(item.get("marcap") or 0.0)
        turn_pct = (tval / mc * 100.0) if (tval > 0 and mc > 0) else 0.0
        return tval * (1.0 + min(3.0, turn_pct))

    def _pick_by_cap_tiers(items: list[dict[str, Any]], quota: int) -> list[dict[str, Any]]:
        if len(items) <= quota:
            return list(items)
        tiers: dict[str, list[dict[str, Any]]] = {
            "SMALL": [],  # < 3,000억
            "MID": [],    # 3,000억 ~ 1조
            "LARGE": [],  # 1조 ~ 3조
            "MEGA": [],   # 3조+
        }
        for x in items:
            mc = float(x.get("marcap") or 0.0)
            if mc < 300_000_000_000:
                tiers["SMALL"].append(x)
            elif mc < 1_000_000_000_000:
                tiers["MID"].append(x)
            elif mc < 3_000_000_000_000:
                tiers["LARGE"].append(x)
            else:
                tiers["MEGA"].append(x)
        for bucket in tiers.values():
            bucket.sort(key=_activity_score, reverse=True)

        weights = (("SMALL", 0.40), ("MID", 0.35), ("LARGE", 0.20), ("MEGA", 0.05))
        picked: list[dict[str, Any]] = []
        seen: set[str] = set()
        for t_name, ratio in weights:
            t_q = max(1, int(round(quota * ratio)))
            for x in tiers[t_name][:t_q]:
                if len(picked) >= quota:
                    break
                c = str(x["code"]).zfill(6)
                if c not in seen:
                    picked.append(x)
                    seen.add(c)
        if len(picked) < quota:
            remainder = sorted(items, key=_activity_score, reverse=True)
            for x in remainder:
                if len(picked) >= quota:
                    break
                c = str(x["code"]).zfill(6)
                if c not in seen:
                    picked.append(x)
                    seen.add(c)
        return picked

    merged: list[dict[str, Any]] = []
    for grp, q in market_groups:
        merged.extend(_pick_by_cap_tiers(grp, q))
    merged.sort(key=_activity_score, reverse=True)
    return merged[:limit]


def _replay_dates_window(
    slicer: _WalkForwardSliceProvider,
    store: StorageRepo,
    dates: list[str],
    learning_profile_override: dict[str, Any] | None = None,
    run_top20: bool = True,
    rolling_dna_only: bool = False,
    full_diag_dates: set[str] | None = None,
) -> dict[str, Any]:
    """지정 거래일 구간을 하루씩 Zero-Lookahead 워크포워드로 리플레이한다.

    장기 구간(180일+)에서도 Train 패턴/TOP20 이력이 디스크 600건 상한으로 조기 절단되지 않도록
    전체 패턴·TOP20 이력을 무손실 리스트로 함께 반환한다.
    """
    created = 0
    all_patterns: list[dict[str, Any]] = []
    all_top20: list[dict[str, Any]] = []
    active_prof = (
        copy.deepcopy(learning_profile_override)
        if learning_profile_override is not None
        else store.load_learning_profile()
    )
    diag_keep = full_diag_dates if full_diag_dates is not None else set(dates)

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
            learning_profile_override=active_prof,
        )
        created += int(scan_res["stats"]["new_signals_saved"])
        update_error_logs(provider=slicer, storage=store, as_of_date=dt_str, dry_run=False)
        if run_top20:
            t20_res = analyze_top20(
                provider=slicer,
                storage=store,
                as_of_date=dt_str,
                dry_run=False,
                skip_miss_diagnosis=(dt_str not in diag_keep),
            )
            sm = t20_res.get("summary")
            if isinstance(sm, dict) and int(sm.get("top20_count") or 0) > 0:
                all_top20.append(sm)
            p_entries = t20_res.get("pattern_entries") or []
            if p_entries:
                all_patterns.extend(p_entries)
            if rolling_dna_only:
                # 다음 거래일부터 적용할 기본 TOP20 양의 DNA 공식만 무누수 갱신 (가드·대조컷·Phase4 없음)
                _update_dynamic_dna_formula(
                    patterns=all_patterns,
                    profile=active_prof,
                    as_of_date=dt_str,
                    adjustments=[],
                    completed_signals=None,
                )
    if dates:
        slicer.set_date(dates[-1])
        update_error_logs(provider=slicer, storage=store, as_of_date=dates[-1], dry_run=False)
    return {
        "created": created,
        "all_patterns": all_patterns,
        "all_top20": all_top20,
    }


def _reset_signal_for_train_cutoff(sig: dict[str, Any]) -> dict[str, Any]:
    """Train 종료일 이후 가격 경로가 절대 누수되지 않도록 시그널 추적 상태를 초기 ACTIVE로 되돌린다."""
    cloned = copy.deepcopy(sig)
    cloned["tracking"] = {
        "status": "ACTIVE",
        "days_elapsed": 0,
        "mfe_pct": 0.0,
        "mae_pct": 0.0,
        "max_r_multiple": 0.0,
        "hit_10pct": False,
        "hit_20pct": False,
        "hit_30pct": False,
        "hit_3r": False,
        "closes": {"d1": None, "d3": None, "d5": None, "d7": None, "d10": None},
    }
    cloned["error_tags"] = []
    return cloned


def apply_walkforward_stage(
    stage_payload: dict[str, Any],
    storage: StorageRepo | None = None,
    seed_bootstrap_signals: bool = True,
) -> dict[str, Any]:
    """스테이징된 워크포워드 결과를 최신 실전 저장소(LIVE 100% 보존)에 원자적 무충돌 병합한다."""
    store = storage or default_repo
    wf_report = dict(stage_payload.get("walkforward_validation") or {})
    final_date = str(stage_payload.get("final_date") or wf_report.get("run_date") or datetime.now(tz=KST).strftime("%Y-%m-%d"))
    wf_completed_all = list(stage_payload.get("wf_completed_signals") or [])
    base_top20_hist = list(stage_payload.get("base_top20_hist") or [])
    base_patterns = list(stage_payload.get("base_patterns") or [])
    oos_degraded = bool(wf_report.get("oos_degraded", False))
    base_oos_metrics = wf_report.get("baseline_oos") or {}
    cal_oos_metrics = wf_report.get("calibrated_oos") or {}

    seeded_bootstrap_cnt = 0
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
        filtered_boot = [
            s
            for s in wf_completed_all
            if (s.get("tracking") or {}).get("status") == "COMPLETED"
            and str(s.get("signal_id") or "") not in live_ids
            and (str(s.get("signal_date") or ""), str(s.get("code") or "").zfill(6)) not in live_day_codes
        ]
        filtered_boot.sort(
            key=lambda s: (str(s.get("signal_date") or ""), str(s.get("signal_id") or ""))
        )
        seeded_boot = filtered_boot[-200:]
        seeded_bootstrap_cnt = len(seeded_boot)
        merged_sigs = existing_live + seeded_boot
        merged_sigs.sort(key=lambda s: (str(s.get("signal_date") or ""), str(s.get("signal_id") or "")))
        sig_doc["signals"] = store._prune_signals(merged_sigs)
        store.save_signals_doc(sig_doc)

        # 기존 LIVE top20_history 날짜는 절대 덮어쓰지 않고 빈 과거 날짜만 보강
        existing_top20_dates = {
            str(d.get("date") or "") for d in (store.load_top20_doc().get("history") or [])
        }
        for day_rec in base_top20_hist[-90:]:
            dt_d = str(day_rec.get("date") or "")
            if dt_d and dt_d not in existing_top20_dates and int(day_rec.get("top20_count") or 0) > 0:
                store.upsert_top20_day(day_rec)
        if base_patterns:
            store.append_pattern_entries(base_patterns[-600:])

    # walkforward_validation 기록 후 최신 LIVE+BOOTSTRAP 합본으로 최종 AutoLearner 갱신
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
            f"과적합 방어 롤백 (OOS E[R] {float(cal_oos_metrics.get('expectancy_r', 0.0)):+.2f} < "
            f"기준 {float(base_oos_metrics.get('expectancy_r', 0.0)):+.2f})"
        )
        prof_rb["last_adjustments"] = adjs_rb
        store.save_learning_profile(prof_rb)
        final_learning["adjustments"] = adjs_rb
        final_learning["learned_guards"] = {}

    return {
        "ok": True,
        "mode": "walkforward",
        "days_replayed": int(wf_report.get("days_replayed") or 0),
        "stocks_loaded": int(wf_report.get("stocks_loaded") or 0),
        "real_supply_stocks": int(wf_report.get("real_supply_stocks") or 0),
        "signals_created": int(stage_payload.get("signals_created") or len(wf_completed_all)),
        "seeded_bootstrap_completed": seeded_bootstrap_cnt,
        "walkforward_validation": wf_report,
        "learning": final_learning,
    }


def apply_walkforward_stage_file(
    stage_file: Path | str,
    storage: StorageRepo | None = None,
    seed_bootstrap_signals: bool = True,
) -> dict[str, Any]:
    path = Path(stage_file)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return apply_walkforward_stage(payload, storage=storage, seed_bootstrap_signals=seed_bootstrap_signals)


def _filter_closed_replay_dates(
    all_dates: list[str],
    now_kst: datetime | None = None,
    allow_intraday_today: bool = False,
) -> list[str]:
    """정규장 마감(15:35 KST) 전 실행 시 미확정 당일 일봉이 리플레이·TOP20 이력을 오염시키지 않도록 제외한다."""
    if allow_intraday_today or not all_dates:
        return list(all_dates)
    ref_now = now_kst or datetime.now(tz=KST)
    if ref_now.time() < dt_time(15, 35):
        today_str = ref_now.strftime("%Y-%m-%d")
        return [d for d in all_dates if str(d)[:10] < today_str]
    return list(all_dates)


def run_walkforward_calibration(
    provider: MarketDataProvider,
    storage: StorageRepo | None = None,
    lookback_days: int = 180,
    max_stocks: int = 550,
    train_ratio: float = 0.62,
    purge_gap_days: int = 10,
    dry_run: bool = False,
    seed_bootstrap_signals: bool = True,
    fetch_historical_supply: bool = True,
    stage_file: Path | str | None = None,
) -> dict[str, Any]:
    """무누수(Zero-Lookahead) Purged Train/OOS 워크포워드 백테스트 검증 및 안전 보정 엔진.

    - stage_file 지정 시 워킹트리 JSON을 직접 수정하지 않고 스테이지 파일에만 결과를 기록해,
      장중 실시간 스캐너와 동시 실행 시에도 git reset --hard origin/main 직후 무충돌 병합을 보장한다.
    """
    store = storage or default_repo
    eff_lookback = max(20, int(lookback_days))
    need_bars = max(240, settings.ohlcv_bars + eff_lookback + 20)

    index_df = get_market_index_ohlcv(provider, bars=need_bars, market="KOSPI")
    kosdaq_index_df = (
        get_market_index_ohlcv(provider, bars=need_bars, market="KOSDAQ")
        if settings.include_kosdaq
        else None
    )
    if index_df.empty or len(index_df) < 35:
        return {"ok": False, "reason": "지수 일봉 부족", "days_replayed": 0, "stocks_loaded": 0}

    is_mock = str(getattr(provider, "provider_name", "")).lower() in {"mock", "bootstrap_slice"}
    all_dates = _filter_closed_replay_dates(
        index_df["date"].astype(str).tolist(),
        allow_intraday_today=is_mock,
    )
    replay_dates = all_dates[-min(len(all_dates) - 25, eff_lookback) :] if len(all_dates) > 35 else all_dates[-20:]
    if len(replay_dates) < 15:
        return {"ok": False, "reason": "리플레이 거래일 부족", "days_replayed": len(replay_dates), "stocks_loaded": 0}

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

    tls = threading.local()

    def _thread_session() -> requests.Session:
        sess = getattr(tls, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=10, pool_maxsize=10)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            tls.session = sess
        return sess

    def _prefetch_one(item: dict[str, Any]) -> tuple[str, pd.DataFrame | None, dict[str, tuple[int, int]] | None]:
        code = str(item["code"]).zfill(6)
        df = None
        if is_mock:
            try:
                df = provider.get_daily_ohlcv(code, bars=need_bars)
            except Exception as exc:
                logger.debug("walkforward mock ohlcv %s skipped: %s", code, exc)
            return code, df, None

        sess = _thread_session()
        try:
            df = fetch_naver_fchart_ohlcv(code, bars=need_bars, session=sess)
        except Exception:
            df = None
        # Naver fchart 응답 자체가 비었을 때만 KIS 폴백 (정상 응답이지만 70봉 미만인 신규상장주는 KIS 타임아웃 방지 위해 즉시 스킵)
        if df is None or df.empty:
            try:
                df = provider.get_daily_ohlcv(code, bars=need_bars)
            except Exception as exc:
                logger.debug("walkforward ohlcv prefetch %s skipped: %s", code, exc)

        hist_sup: dict[str, tuple[int, int]] | None = None
        if df is not None and len(df) >= 70 and fetch_historical_supply:
            try:
                pages = max(4, min(11, (eff_lookback // 18) + 2))
                hist_sup = fetch_naver_historical_supply(code, max_pages=pages, session=sess)
            except Exception as exc:
                logger.debug("walkforward supply prefetch %s skipped: %s", code, exc)
        return code, df, hist_sup

    if is_mock or len(universe) <= 4:
        prefetched = [_prefetch_one(u) for u in universe]
    else:
        with ThreadPoolExecutor(max_workers=8) as pool:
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

    # 최근 14일(Train 마감 직전 + 전체 마감 직전)만 정밀 미스 진단 수행, 오래된 과거 일자는 DNA/태그/R:R 고속 추출
    full_diag_dates = set(train_dates[-14:]) | set(replay_dates[-14:])

    with tempfile.TemporaryDirectory(prefix="kospi_wf_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        base_store = StorageRepo(data_dir=tmp_root / "baseline")
        train_store = StorageRepo(data_dir=tmp_root / "train")
        oos_store = StorageRepo(data_dir=tmp_root / "oos")

        # 1) Baseline 전 구간 리플레이 (무누수 롤링 기본 DNA만 적용, 가드·대조컷·Phase4·보정 파라미터 없음)
        base_profile = base_store.load_learning_profile()
        base_replay = _replay_dates_window(
            slicer=slicer,
            store=base_store,
            dates=replay_dates,
            learning_profile_override=base_profile,
            run_top20=True,
            rolling_dna_only=True,
            full_diag_dates=full_diag_dates,
        )
        base_signals = base_store.get_signals()
        # 무손실 전체 패턴·TOP20 이력 확보 (디스크 600건 상한에 의한 Train 조기 절단 방지!)
        base_patterns = base_replay["all_patterns"] or (base_store.load_pattern_doc().get("patterns") or [])
        base_top20_hist = base_replay["all_top20"] or (base_store.load_top20_doc().get("history") or [])

        # 2) Train 구간(<= train_end_date) 무누수 재구성 및 AutoLearner 학습 (미래 바/TOP20 0% 누수)
        train_sigs_reset = [
            _reset_signal_for_train_cutoff(s)
            for s in base_signals
            if str(s.get("signal_date") or "") <= train_end_date
        ]
        train_sig_doc = train_store.load_signals_doc()
        train_sig_doc["signals"] = train_sigs_reset
        train_store.save_signals_doc(train_sig_doc)

        for day_rec in base_top20_hist:
            if str(day_rec.get("date") or "") <= train_end_date:
                train_store.upsert_top20_day(day_rec)
        train_pats = [p for p in base_patterns if str(p.get("date") or "") <= train_end_date]
        if train_pats:
            train_store.append_pattern_entries(train_pats[-600:])

        slicer.set_date(train_end_date)
        update_error_logs(provider=slicer, storage=train_store, as_of_date=train_end_date, dry_run=False)
        train_learn = run_auto_learning(storage=train_store, as_of_date=train_end_date, dry_run=False)
        calibrated_profile = train_store.load_learning_profile()

        # 3) OOS 구간(>= oos_start_date)에 Train 학습 프로필 동결 적용해 Baseline vs Calibrated 공정 대결
        _replay_dates_window(
            slicer=slicer,
            store=oos_store,
            dates=oos_dates,
            learning_profile_override=calibrated_profile,
            run_top20=False,
            rolling_dna_only=False,
        )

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
            "train_promoted_track_d": list(calibrated_profile.get("promoted_track_d_patterns") or []),
        }

        wf_completed_all = [
            s
            for s in base_signals
            if (s.get("tracking") or {}).get("status") == "COMPLETED"
        ]
        stage_payload: dict[str, Any] = {
            "final_date": final_date,
            "signals_created": len(base_signals),
            "walkforward_validation": wf_report,
            "wf_completed_signals": wf_completed_all[-250:],
            "base_top20_hist": base_top20_hist[-90:],
            "base_patterns": base_patterns[-600:],
        }

        if stage_file is not None:
            st_path = Path(stage_file)
            st_path.parent.mkdir(parents=True, exist_ok=True)
            st_path.write_text(json.dumps(stage_payload, ensure_ascii=False), encoding="utf-8")
            return {
                "ok": True,
                "mode": "walkforward_staged",
                "stage_file": str(st_path),
                "days_replayed": len(replay_dates),
                "stocks_loaded": len(ohlcv_cache),
                "real_supply_stocks": real_supply_stocks,
                "signals_created": len(base_signals),
                "seeded_bootstrap_completed": 0,
                "walkforward_validation": wf_report,
                "learning": train_learn,
            }

        if dry_run:
            return {
                "ok": True,
                "mode": "walkforward",
                "days_replayed": len(replay_dates),
                "stocks_loaded": len(ohlcv_cache),
                "real_supply_stocks": real_supply_stocks,
                "signals_created": len(base_signals),
                "seeded_bootstrap_completed": 0,
                "walkforward_validation": wf_report,
                "learning": train_learn,
            }

        return apply_walkforward_stage(
            stage_payload=stage_payload,
            storage=store,
            seed_bootstrap_signals=seed_bootstrap_signals,
        )
