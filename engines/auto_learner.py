from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Any

from config.settings import KST, settings
from engines.learner_dna import (
    EXECUTABLE_TRACK_D_PATTERNS,
    _decay_weight,
    _update_dynamic_dna_formula,
    _update_track_d_promotions,
    _weighted_quantile,
)
from engines.learner_guards import (
    _update_feature_matrix_and_guards,
    _update_toxic_patterns_bayesian,
    check_learned_guards,
)
from engines.learner_metrics import (
    PHASE4_MIN_COMPLETED,
    PHASE4_MIN_WINNERS,
    _KRX_FRICTION_PCT,
    _autopsy_loss_weight,
    _clamp,
    _compute_readiness_scorecard,
    _is_winner,
    _optimize_phase4_paths,
    _signal_realized_pct,
    _signal_realized_r,
    _signal_recency_weight,
    _track_group,
    _update_phase4_policy,
    classify_marcap_bucket,
    classify_rs_bucket,
    compute_expectancy_metrics,
    infer_sub_mode,
)
from storage.repo import StorageRepo, repo as default_repo

MIN_EFFECTIVE_SAMPLES = 8


def _adjust_wick_and_rr(
    effective_completed: list[dict[str, Any]],
    recent_top20: list[dict[str, Any]],
    params: dict[str, Any],
    adjustments: list[str],
) -> None:
    losses = [s for s in effective_completed if not _is_winner(s)]
    winners = [s for s in effective_completed if _is_winner(s)]
    if len(effective_completed) < MIN_EFFECTIVE_SAMPLES:
        return

    # 1. FAKEOUT_WICK 승패 대칭 검사 -> max_upper_wick_ratio 보정 [0.30, 0.50]
    curr_wick = float(params.get("max_upper_wick_ratio", settings.max_upper_wick_ratio))
    if losses:
        loss_fake_cnt = sum(1 for s in losses if "FAKEOUT_WICK" in (s.get("error_tags") or []))
        loss_fake_rate = loss_fake_cnt / len(losses)
    else:
        loss_fake_cnt = 0
        loss_fake_rate = 0.0

    win_high_wick_cnt = sum(
        1 for s in winners if float((s.get("snapshot") or {}).get("upper_wick_ratio", 0.0)) >= 0.30
    )
    win_high_wick_rate = (win_high_wick_cnt / len(winners)) if winners else 0.0

    wick_near_misses = sum(
        1
        for d in recent_top20
        for m in (d.get("misses") or [])
        if "윗꼬리 과다" in str(m.get("diagnosis", ""))
    )

    if loss_fake_cnt >= 3 and loss_fake_rate >= 0.40 and win_high_wick_rate < (loss_fake_rate * 0.5):
        new_wick = _clamp(curr_wick - 0.02, 0.30, 0.50)
        if new_wick != curr_wick:
            params["max_upper_wick_ratio"] = new_wick
            adjustments.append(
                f"윗꼬리 상한 하향 ({curr_wick:.2f}->{new_wick:.2f}, FAKEOUT_WICK 손실비중 {loss_fake_rate * 100:.0f}%)"
            )
    elif wick_near_misses >= 4 and loss_fake_rate < 0.15 and curr_wick < settings.max_upper_wick_ratio:
        new_wick = _clamp(curr_wick + 0.02, 0.30, 0.50)
        if new_wick != curr_wick:
            params["max_upper_wick_ratio"] = new_wick
            adjustments.append(
                f"윗꼬리 상한 복원 ({curr_wick:.2f}->{new_wick:.2f}, TOP20 근접탈락 {wick_near_misses}건)"
            )

    # 2. RESISTANCE_REJECT 비율 검사 -> min_projected_rr 보정 [min_projected_rr, 3.2]
    curr_rr = float(params.get("min_projected_rr", settings.min_projected_rr))
    res_reject_cnt = sum(1 for s in losses if "RESISTANCE_REJECT" in (s.get("error_tags") or []))
    res_reject_rate = (res_reject_cnt / len(losses)) if losses else 0.0
    if res_reject_cnt >= 3 and res_reject_rate >= 0.35:
        new_rr = _clamp(curr_rr + 0.1, settings.min_projected_rr, 3.2)
        if new_rr != curr_rr:
            params["min_projected_rr"] = new_rr
            adjustments.append(
                f"최소 손익비 상향 (1:{curr_rr:.1f}->1:{new_rr:.1f}, 매물대저항 손실 {res_reject_rate * 100:.0f}%)"
            )
    elif len(effective_completed) >= 15 and res_reject_rate < 0.10 and curr_rr > settings.min_projected_rr:
        new_rr = _clamp(curr_rr - 0.1, settings.min_projected_rr, 3.2)
        if new_rr != curr_rr:
            params["min_projected_rr"] = new_rr
            adjustments.append(f"최소 손익비 정상화 (1:{curr_rr:.1f}->1:{new_rr:.1f})")


def _adjust_weak_regime(
    effective_completed: list[dict[str, Any]],
    params: dict[str, Any],
    adjustments: list[str],
) -> None:
    weak_comp = [
        s
        for s in effective_completed
        if str((s.get("snapshot") or {}).get("market_regime", "NORMAL")).upper() == "WEAK"
    ]
    if len(weak_comp) < 6:
        return

    weak_3r_rate = sum(1 for s in weak_comp if (s.get("tracking") or {}).get("hit_3r")) / len(weak_comp) * 100.0
    weak_losses = [s for s in weak_comp if not _is_winner(s)]
    index_drag_rate = (
        sum(1 for s in weak_losses if "INDEX_DRAG" in (s.get("error_tags") or [])) / len(weak_losses)
        if weak_losses
        else 0.0
    )

    curr_weak_rr = float(params.get("weak_regime_min_rr", settings.weak_regime_min_rr))
    curr_weak_mult = float(params.get("weak_regime_risk_mult", 1.0))

    if weak_3r_rate < 15.0 or index_drag_rate >= 0.40:
        new_rr = _clamp(curr_weak_rr + 0.2, settings.min_projected_rr, 3.6)
        new_mult = _clamp(curr_weak_mult - 0.05, 0.75, 1.0)
        if new_rr != curr_weak_rr or new_mult != curr_weak_mult:
            params["weak_regime_min_rr"] = new_rr
            params["weak_regime_risk_mult"] = new_mult
            adjustments.append(
                f"약세장 방어 강화 (R:R 1:{new_rr:.1f}, 리스크상한 {new_mult:.2f}x | WEAK 3R {weak_3r_rate:.0f}%)"
            )
    elif weak_3r_rate >= 30.0 and (curr_weak_rr > settings.weak_regime_min_rr or curr_weak_mult < 1.0):
        new_rr = _clamp(curr_weak_rr - 0.1, settings.weak_regime_min_rr, 3.6)
        new_mult = _clamp(curr_weak_mult + 0.05, 0.75, 1.0)
        params["weak_regime_min_rr"] = new_rr
        params["weak_regime_risk_mult"] = new_mult
        adjustments.append(
            f"약세장 정상 완화 (R:R 1:{new_rr:.1f}, 리스크상한 {new_mult:.2f}x | WEAK 3R {weak_3r_rate:.0f}%)"
        )


def _adjust_tracks_and_a_dry(
    effective_completed: list[dict[str, Any]],
    recent_top20: list[dict[str, Any]],
    params: dict[str, Any],
    adjustments: list[str],
    all_completed: list[dict[str, Any]] | None = None,
) -> None:
    if len(effective_completed) < MIN_EFFECTIVE_SAMPLES:
        return

    risk_mults = dict(params.get("track_risk_mult") or {})
    weights = dict(params.get("track_weights") or {})
    disabled: list[str] = []

    main_tracks = ("TRACK_A_VCP", "TRACK_B_PULLBACK", "TRACK_C_TURNAROUND")
    underperforming_main: list[tuple[float, float, str]] = []
    hist_pool = all_completed if all_completed is not None else effective_completed

    for tr in ("TRACK_A_VCP", "TRACK_B_PULLBACK", "TRACK_C_TURNAROUND", "TRACK_E_SFP", "TRACK_D"):
        tr_comp = [s for s in effective_completed if _track_group(s.get("track", "")) == tr]
        # LIVE_ONLY 전환 직후 해당 트랙의 LIVE 표본이 부족(<8건)할 때는 장기(180일+실전) 출혈 기억을 계승해 재진입 폭주를 방지
        eval_comp = tr_comp
        inherited_hist = False
        if len(tr_comp) < 8 and hist_pool is not effective_completed:
            tr_hist = [s for s in hist_pool if _track_group(s.get("track", "")) == tr]
            if len(tr_hist) >= 12:
                eval_comp = tr_hist
                inherited_hist = True
        if len(eval_comp) < 6:
            continue

        tr_exp = compute_expectancy_metrics(eval_comp)
        tr_3r_rate = tr_exp["hit_3r_rate"]
        tr_avg_mfe = tr_exp["avg_mfe"]
        tr_exp_r = tr_exp["expectancy_r"]
        tr_losses = [s for s in eval_comp if not _is_winner(s)]
        early_breach_cnt = sum(
            1 for s in tr_losses if "RISK_BREACHED_EARLY" in (s.get("error_tags") or [])
        )
        early_rate = (early_breach_cnt / len(tr_losses)) if tr_losses else 0.0

        if not inherited_hist:
            curr_rm = float(risk_mults.get(tr, 1.0))
            if early_breach_cnt >= 2 and early_rate >= 0.40:
                new_rm = _clamp(curr_rm - 0.05, 0.80, 1.0)
                if new_rm != curr_rm:
                    risk_mults[tr] = new_rm
                    adjustments.append(
                        f"{tr} 1R 허용폭 축소 ({curr_rm:.2f}x->{new_rm:.2f}x, 조기이탈 {early_rate * 100:.0f}%)"
                    )
            elif (tr_3r_rate >= 35.0 or tr_exp_r >= 0.40) and curr_rm < 1.0:
                new_rm = _clamp(curr_rm + 0.02, 0.80, 1.0)
                risk_mults[tr] = new_rm

            # 실측 3R + 기대값(E[R]) 결합 트랙 가중치 [0.70, 1.25]
            raw_w = 0.78 + (tr_3r_rate / 150.0) + max(-0.20, min(0.30, tr_exp_r * 0.25))
            weights[tr] = _clamp(raw_w, 0.70, 1.25)

        if (
            tr in main_tracks
            and len(eval_comp) >= 12
            and tr_3r_rate < 10.0
            and (
                (tr_avg_mfe < 4.0 and tr_exp_r < -0.15)
                or (tr_exp_r <= -0.35 and tr_exp["profit_factor"] < 0.50)
            )
        ):
            underperforming_main.append((tr_exp_r, tr_avg_mfe, tr))

    # 주력 트랙(A/B/C) 중 최하위부터 일시 유보하되 최소 1개 주력 트랙은 반드시 유지 (Track A 포함 공정 평가)
    underperforming_main.sort(key=lambda x: (x[0], x[1]))
    for tr_exp_r, tr_avg_mfe, tr in underperforming_main:
        if len(disabled) < len(main_tracks) - 1:
            disabled.append(tr)
            adjustments.append(f"{tr} 일시 유보 (E[R] {tr_exp_r:+.2f}, 평균MFE {tr_avg_mfe:.1f}%)")

    params["track_risk_mult"] = risk_mults
    params["track_weights"] = weights
    params["disabled_tracks"] = disabled

    # TOP20 근접 탈락 역산 -> Track A 거래량 고갈 한계 보정 [0.65, 0.85]
    dry_misses = sum(
        1
        for d in recent_top20
        for m in (d.get("misses") or [])
        if "Track A" in str(m.get("diagnosis", "")) and "거래량 고갈" in str(m.get("diagnosis", ""))
    )
    tr_a_comp = [s for s in effective_completed if s.get("track") == "TRACK_A_VCP"]
    tr_a_3r = (
        sum(1 for s in tr_a_comp if (s.get("tracking") or {}).get("hit_3r")) / len(tr_a_comp) * 100.0
        if tr_a_comp
        else 0.0
    )
    curr_dry = float(params.get("track_a_dry_vol_ratio_max", settings.track_a_dry_vol_ratio_max))
    if dry_misses >= 5 and (not tr_a_comp or tr_a_3r >= 30.0):
        new_dry = _clamp(curr_dry + 0.02, 0.65, 0.85)
        if new_dry != curr_dry:
            params["track_a_dry_vol_ratio_max"] = new_dry
            adjustments.append(
                f"Track A 거래량 고갈 완화 ({curr_dry * 100:.0f}%->{new_dry * 100:.0f}%, TOP20 병목 {dry_misses}건)"
            )
    elif tr_a_comp and len(tr_a_comp) >= 6 and tr_a_3r < 20.0 and curr_dry > settings.track_a_dry_vol_ratio_max:
        params["track_a_dry_vol_ratio_max"] = settings.track_a_dry_vol_ratio_max
        adjustments.append(
            f"Track A 거래량 고갈 기본 복원 ({settings.track_a_dry_vol_ratio_max * 100:.0f}%, Track A 3R {tr_a_3r:.0f}%)"
        )


def run_auto_learning(
    storage: StorageRepo | None = None,
    as_of_date: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """매일 장 마감 후 오답노트·TOP 20·실현기대값을 분석해 안전 범위 내 파라미터/가드/Track D/Phase 4를 자동 갱신."""
    store = storage or default_repo
    profile = store.load_learning_profile()
    signals = store.get_signals()
    top20_doc = store.load_top20_doc()
    pattern_doc = store.load_pattern_doc()

    eff_date = as_of_date or datetime.now(tz=KST).strftime("%Y-%m-%d")
    start_date = str(profile.get("learning_started_date") or eff_date)
    try:
        d_start = datetime.strptime(start_date, "%Y-%m-%d").date()
        d_now = datetime.strptime(eff_date, "%Y-%m-%d").date()
        learning_days = max(0, (d_now - d_start).days)
    except ValueError:
        learning_days = int(profile.get("learning_days", 0))

    active_epoch = str(getattr(settings, "strategy_epoch", "v2_combo_a") or "").strip()

    def _is_legacy_epoch(sig: dict[str, Any]) -> bool:
        ep = str(sig.get("strategy_epoch") or "").strip()
        return bool(active_epoch and ep and ep != active_epoch)

    live_signals = [
        s
        for s in signals
        if str(s.get("origin") or "LIVE").upper() != "BOOTSTRAP" and not _is_legacy_epoch(s)
    ]
    legacy_live_completed = [
        s
        for s in signals
        if str(s.get("origin") or "LIVE").upper() != "BOOTSTRAP"
        and _is_legacy_epoch(s)
        and (s.get("tracking") or {}).get("status") == "COMPLETED"
    ]
    bootstrap_signals = [
        s
        for s in signals
        if str(s.get("origin") or "").upper() == "BOOTSTRAP" and not _is_legacy_epoch(s)
    ]

    live_completed = [s for s in live_signals if (s.get("tracking") or {}).get("status") == "COMPLETED"]
    bootstrap_completed = [
        s for s in bootstrap_signals if (s.get("tracking") or {}).get("status") == "COMPLETED"
    ]
    live_winners = [s for s in live_completed if _is_winner(s)]
    historical_all_completed = legacy_live_completed + live_completed + bootstrap_completed

    # 실전 표본이 20건 이상 쌓이면 부트스트랩 표본 의존을 종료하고 100% 실전 표본으로 전환
    if len(live_completed) >= 20:
        effective_completed = live_completed
        cohort_mode = "LIVE_ONLY"
    else:
        effective_completed = live_completed + bootstrap_completed
        cohort_mode = "LIVE_PLUS_BOOTSTRAP"

    effective_winners = [s for s in effective_completed if _is_winner(s)]

    ref_dt = datetime.strptime(eff_date, "%Y-%m-%d").date()
    cutoff_14d = (ref_dt - timedelta(days=14)).strftime("%Y-%m-%d")
    recent_top20 = [
        d for d in (top20_doc.get("history") or []) if str(d.get("date", "")) >= cutoff_14d
    ]

    adjustments: list[str] = []
    params = dict(profile.get("adaptive_params") or {})

    # 신규 완료 표본이 증가했을 때만 파라미터 스텝 보정 실행 (동일 누적 표본 반복 실행 시 극단 데드락 방지)
    last_tuned_cnt = int(profile.get("last_tuned_completed_count") or 0)
    curr_comp_cnt = len(effective_completed)
    if curr_comp_cnt >= MIN_EFFECTIVE_SAMPLES and curr_comp_cnt != last_tuned_cnt:
        _adjust_wick_and_rr(effective_completed, recent_top20, params, adjustments)
        _adjust_weak_regime(effective_completed, params, adjustments)
        _adjust_tracks_and_a_dry(
            effective_completed,
            recent_top20,
            params,
            adjustments,
            all_completed=historical_all_completed,
        )
        profile["last_tuned_completed_count"] = curr_comp_cnt
    elif cohort_mode == "LIVE_ONLY" and (bootstrap_completed or legacy_live_completed):
        # LIVE_ONLY 상태에서 신규 표본 변동 없어도 장기 부진 트랙 유보가 풀리지 않도록 안전 동기화
        _adjust_tracks_and_a_dry(
            effective_completed,
            recent_top20,
            params,
            adjustments,
            all_completed=historical_all_completed,
        )
    profile["adaptive_params"] = params

    _update_track_d_promotions(
        signals=signals,
        patterns=pattern_doc.get("patterns") or [],
        profile=profile,
        as_of_date=eff_date,
        adjustments=adjustments,
    )
    just_activated_phase4 = _update_phase4_policy(
        effective_completed=effective_completed,
        profile=profile,
        as_of_date=eff_date,
        adjustments=adjustments,
    )
    _update_dynamic_dna_formula(
        patterns=pattern_doc.get("patterns") or [],
        profile=profile,
        as_of_date=eff_date,
        adjustments=adjustments,
        completed_signals=effective_completed,
    )
    # 장기 워크포워드 혼합 코호트(180일)에서는 21일 반감기가 3~6개월 표본을 98% 소멸시키므로 120일 적응 반감기 적용
    toxic_hl = 21.0 if cohort_mode == "LIVE_ONLY" else 120.0
    guard_hl = 28.0 if cohort_mode == "LIVE_ONLY" else 120.0
    _update_toxic_patterns_bayesian(
        effective_completed=effective_completed,
        as_of_date=eff_date,
        profile=profile,
        adjustments=adjustments,
        half_life_days=toxic_hl,
    )
    _update_feature_matrix_and_guards(
        effective_completed=effective_completed,
        as_of_date=eff_date,
        profile=profile,
        adjustments=adjustments,
        half_life_days=guard_hl,
    )

    expectancy = compute_expectancy_metrics(effective_completed)
    live_expectancy = compute_expectancy_metrics(live_completed)
    win_3r_rate = expectancy["hit_3r_rate"]
    avg_mfe = expectancy["avg_mfe"]

    autopsy_counts = {"toxic_breakout": 0, "early_entry": 0, "neutral_chop": 0}
    for sig in effective_completed:
        at = str((sig.get("tracking") or {}).get("autopsy_type") or "").upper()
        if at == "TOXIC_BREAKOUT":
            autopsy_counts["toxic_breakout"] += 1
        elif at == "EARLY_ENTRY":
            autopsy_counts["early_entry"] += 1
        elif at == "NEUTRAL_CHOP":
            autopsy_counts["neutral_chop"] += 1
    sl_pending_autopsy = sum(
        1
        for s in live_signals
        if (s.get("tracking") or {}).get("status") == "ACTIVE"
        and bool((s.get("tracking") or {}).get("stopped_out") or (s.get("tracking") or {}).get("sl_settled"))
    )

    sample_counts = {
        "strategy_epoch": active_epoch,
        "legacy_live_archived": len(legacy_live_completed),
        "live_total": len(live_signals),
        "live_completed": len(live_completed),
        "live_winners": len(live_winners),
        "sl_pending_autopsy": sl_pending_autopsy,
        "bootstrap_completed": len(bootstrap_completed),
        "effective_completed": len(effective_completed),
        "effective_winners": len(effective_winners),
        "cohort_mode": cohort_mode,
    }
    profile["learning_days"] = learning_days
    profile["autopsy_summary"] = autopsy_counts
    profile["sample_counts"] = sample_counts
    profile["expectancy_metrics"] = {
        "effective": expectancy,
        "live": live_expectancy,
    }
    readiness = _compute_readiness_scorecard(
        profile=profile,
        expectancy=expectancy,
        live_expectancy=live_expectancy,
        sample_counts=sample_counts,
        learning_days=learning_days,
    )
    profile["readiness_scorecard"] = readiness
    profile["last_adjustments"] = adjustments

    history = list(profile.get("daily_history") or [])
    daily_entry = {
        "date": eff_date,
        "cohort_mode": cohort_mode,
        "effective_completed": len(effective_completed),
        "effective_winners": len(effective_winners),
        "win_3r_rate": win_3r_rate,
        "expectancy_r": expectancy["expectancy_r"],
        "profit_factor": expectancy["profit_factor"],
        "readiness_score": readiness["score"],
        "avg_mfe": avg_mfe,
        "promoted_track_d": list(profile.get("promoted_track_d_patterns") or []),
        "dynamic_dna_enabled": bool((profile.get("dynamic_dna_formula") or {}).get("enabled")),
        "phase4_active": bool((profile.get("phase4_policy") or {}).get("phase4_active")),
        "adjustments": adjustments,
    }
    replaced = False
    for idx, item in enumerate(history):
        if item.get("date") == eff_date:
            history[idx] = daily_entry
            replaced = True
            break
    if not replaced:
        history.append(daily_entry)
    history.sort(key=lambda x: str(x.get("date", "")))
    profile["daily_history"] = history[-90:]

    if not dry_run:
        store.save_learning_profile(profile)

    return {
        "date": eff_date,
        "learning_days": learning_days,
        "cohort_mode": cohort_mode,
        "sample_counts": profile["sample_counts"],
        "win_3r_rate": win_3r_rate,
        "avg_mfe": avg_mfe,
        "expectancy_metrics": profile["expectancy_metrics"],
        "readiness_scorecard": readiness,
        "adjustments": adjustments,
        "promoted_track_d_patterns": profile["promoted_track_d_patterns"],
        "dynamic_dna_formula": profile.get("dynamic_dna_formula") or {},
        "toxic_patterns": profile.get("toxic_patterns") or {},
        "learned_guards": profile.get("learned_guards") or {},
        "feature_leaderboard": profile.get("feature_leaderboard") or {},
        "walkforward_validation": profile.get("walkforward_validation") or {},
        "autopsy_summary": autopsy_counts,
        "phase4_policy": profile["phase4_policy"],
        "just_activated_phase4": just_activated_phase4,
        "adaptive_params": profile["adaptive_params"],
    }
