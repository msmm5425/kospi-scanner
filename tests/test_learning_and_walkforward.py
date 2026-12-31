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


def test_error_log_trailing_profit_exit_not_flagged_stopped_out(tmp_path):
    """트레일링 익절(TRAILING_100_PROFIT) 완료 후 주가가 구 초기손절선을 이탈해도 stopped_out=False 유지 검증."""
    dates = _trading_dates(80)
    sig_idx = 60
    sig_date = dates[sig_idx]
    # D1~D2 +18% 급등(TP1 무장, 고점 11,800 -> 콜백 6% = 11,092), D3 10,900 트레일링 익절, D8 구 초기손절(9,500) 이하 9,100 하락
    post_bars = [
        (10_100, 10_900, 10_050, 10_850),  # D1: TP1(+8%) 무장
        (10_900, 11_800, 10_800, 11_600),  # D2: 고점 11,800 (+18%)
        (11_200, 11_250, 10_900, 10_950),  # D3: 11,092 이탈 -> TRAILING_100_PROFIT 청산!
        (10_900, 11_000, 10_500, 10_600),  # D4
        (10_600, 10_700, 10_200, 10_300),  # D5
        (10_300, 10_400, 9_900, 10_000),   # D6
        (10_000, 10_100, 9_600, 9_700),    # D7
        (9_600, 9_650, 9_100, 9_200),      # D8: 청산 이후 구 초기손절(9,500) 하회
        (9_200, 9_400, 9_000, 9_300),      # D9
        (9_300, 9_500, 9_100, 9_400),      # D10
    ]
    rows = []
    for i, d in enumerate(dates):
        if i <= sig_idx:
            rows.append({"date": d, "open": 9_900, "high": 10_100, "low": 9_800, "close": 10_000, "volume": 100_000, "amount": 1_000_000_000})
        else:
            k = min(i - sig_idx - 1, len(post_bars) - 1)
            o, h, l, c = post_bars[k]
            rows.append({"date": d, "open": o, "high": h, "low": l, "close": c, "volume": 100_000, "amount": 1_000_000_000})

    st = StorageRepo(data_dir=tmp_path / "trail_no_sl")
    st.upsert_signal(
        {
            "signal_id": f"{sig_date.replace('-', '')}_500010_A",
            "signal_date": sig_date,
            "origin": "BOOTSTRAP",
            "market": "KOSPI",
            "code": "500010",
            "name": "익절후하락종목",
            "track": "TRACK_A_VCP",
            "entry_price": 10_000,
            "rr_geometry": {"invalidation_ref_price": 9_500, "risk_pct": 5.0},
            "snapshot": {"market": "KOSPI", "atr14_pct": 3.5, "market_regime": "NORMAL"},
            "tracking": {"status": "ACTIVE", "mfe_pct": 0.0, "mae_pct": 0.0, "max_r_multiple": 0.0},
            "error_tags": [],
        }
    )
    prov = MockProvider(universe=[], ohlcv_map={"500010": pd.DataFrame(rows)}, supply_map={}, index_df=_make_index_df(dates, weak=False))
    update_error_logs(provider=prov, storage=st, as_of_date=dates[sig_idx + 10], dry_run=False)
    sig = st.get_signals()[0]
    tr = sig["tracking"]
    assert tr["status"] == "COMPLETED"
    assert tr["close_type"] == "TRAILING_100_PROFIT"
    assert tr["realized_r"] > 1.5
    assert tr["stopped_out"] is False
    assert tr["stop_day"] is None
    assert tr["mfe_pct"] == 18.0
