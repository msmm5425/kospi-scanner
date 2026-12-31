from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from config.settings import KST, settings
from engines.error_log import simulate_from_daily_path

PHASE4_MIN_COMPLETED = 30
PHASE4_MIN_WINNERS = 15
_KRX_FRICTION_PCT = 0.35


def _clamp(val: float, lo: float, hi: float, digits: int = 2) -> float:
    return round(max(lo, min(hi, float(val))), digits)


def _track_group(track_name: str) -> str:
    t = str(track_name or "").upper()
    if t.startswith("TRACK_D"):
        return "TRACK_D"
    return t


def classify_marcap_bucket(marcap_uk: float | None) -> str:
    if marcap_uk is None or float(marcap_uk) <= 0:
        return "UNKNOWN"
    mc = float(marcap_uk)
    if mc < 3000.0:
        return "SMALL(<3천억)"
    if mc < 10000.0:
        return "MID(3천억~1조)"
    if mc < 30000.0:
        return "LARGE(1~3조)"
    return "MEGA(3조+)"


def classify_rs_bucket(rs_20d: float | None) -> str:
    if rs_20d is None:
        return "UNKNOWN"
    rs = float(rs_20d)
    if rs < 6.0:
        return "RS_LOW(<6%)"
    if rs < 15.0:
        return "RS_MID(6~15%)"
    return "RS_STRONG(15%+)"


def infer_sub_mode(sig: dict[str, Any]) -> str:
    snap = sig.get("snapshot") or {}
    explicit = str(snap.get("sub_mode") or "").strip().upper()
    if explicit:
        return explicit
    track = str(sig.get("track") or "").upper()
    label = str(sig.get("track_label") or "")
    if track == "TRACK_A_VCP":
        if "TTM" in label:
            return "TTM_SQUEEZE"
        if "진성박스" in label:
            return "TRUE_BOX"
        if "CVD" in label:
            return "CVD_VCP"
        return "CLASSIC_VCP"
    if track == "TRACK_B_PULLBACK":
        if "HTF" in label:
            return "HTF_PULLBACK"
        if "S-R" in label:
            return "SR_FLIP"
        return "ANCHOR_PULLBACK"
    if track == "TRACK_C_TURNAROUND":
        if "ATR" in label:
            return "ATR_PULLBACK"
        if "Fib" in label or "FIB" in label.upper():
            return "FIB_REBOUND"
        return "MA60_120_TURN"
    if track == "TRACK_E_SFP":
        return "SFP_SPRING"
    if track.startswith("TRACK_D_"):
        return track.replace("TRACK_D_", "", 1)
    return "DEFAULT"


def _signal_realized_pct(sig: dict[str, Any]) -> float:
    """실현 수익률(%) 반환: 실측 청산값 우선, 레거시 표본은 경로 보수 추정치 사용."""
    tr = sig.get("tracking") or {}
    if tr.get("realized_pct") is not None:
        try:
            return round(float(tr["realized_pct"]), 2)
        except (TypeError, ValueError):
            pass

    entry_p = float(sig.get("entry_price") or 0.0)
    rr = sig.get("rr_geometry") or {}
    risk_pct = float(rr.get("risk_pct") or 5.0)
    mae = float(tr.get("mae_pct") or 0.0)
    is_sl_like = bool(
        tr.get("stopped_out")
        or tr.get("sl_settled")
        or str(tr.get("autopsy_type") or "").strip()
        or ((not _is_winner(sig)) and risk_pct > 0 and mae <= -abs(risk_pct))
    )
    if is_sl_like:
        loss_pct = max(mae, -abs(risk_pct)) if mae < 0 else -abs(risk_pct)
        return round(loss_pct - _KRX_FRICTION_PCT, 2)

    mfe = float(tr.get("mfe_pct") or 0.0)
    if tr.get("hit_10pct") or tr.get("hit_3r"):
        return round(max(0.0, mfe * 0.65) - _KRX_FRICTION_PCT, 2)

    closes = tr.get("closes") or {}
    last_close = None
    for k in ("d10", "d7", "d5", "d3", "d1"):
        if closes.get(k) is not None and float(closes[k]) > 0:
            last_close = float(closes[k])
            break
    if last_close is not None and entry_p > 0:
        return round(((last_close - entry_p) / entry_p) * 100.0 - _KRX_FRICTION_PCT, 2)
    return round(min(0.0, mfe) - _KRX_FRICTION_PCT, 2)


def _signal_realized_r(sig: dict[str, Any]) -> float:
    tr = sig.get("tracking") or {}
    if tr.get("realized_r") is not None:
        try:
            return round(float(tr["realized_r"]), 2)
        except (TypeError, ValueError):
            pass
    rr = sig.get("rr_geometry") or {}
    risk_pct = max(1.0, float(rr.get("risk_pct") or 5.0))
    return round(_signal_realized_pct(sig) / risk_pct, 2)


def _is_winner(sig: dict[str, Any]) -> bool:
    tr = sig.get("tracking") or {}
    if tr.get("hit_10pct") or tr.get("hit_3r"):
        return True
    if tr.get("realized_pct") is not None and not tr.get("stopped_out"):
        try:
            return float(tr["realized_pct"]) >= 8.0
        except (TypeError, ValueError):
            return False
    return False


def _signal_recency_weight(sig: dict[str, Any], as_of_date: str, half_life_days: float = 21.0) -> float:
    tr_meta = sig.get("tracking") or {}
    try:
        d_sig = datetime.strptime(str(sig.get("signal_date") or as_of_date)[:10], "%Y-%m-%d").date()
        d_ref = datetime.strptime(str(as_of_date)[:10], "%Y-%m-%d").date()
        settle_pad = 5 if tr_meta.get("early_completed") else 14
        eff_age = max(0, (d_ref - d_sig).days - settle_pad)
        return float(0.5 ** (eff_age / max(1.0, half_life_days)))
    except ValueError:
        return 0.5


def _autopsy_loss_weight(sig: dict[str, Any]) -> float:
    if _is_winner(sig):
        return 0.0
    aut_type = str((sig.get("tracking") or {}).get("autopsy_type") or "").upper()
    if aut_type == "EARLY_ENTRY":
        return 0.70
    if aut_type == "NEUTRAL_CHOP":
        return 0.85
    return 1.0


def compute_expectancy_metrics(signals: list[dict[str, Any]]) -> dict[str, Any]:
    """완료 시그널 코호트의 실현 기대값(E[R]), Profit Factor, 승률, 최대 연속낙폭(MDD_R)을 산출."""
    n = len(signals)
    if n == 0:
        return {
            "count": 0,
            "win_rate_pct": 0.0,
            "hit_10_rate": 0.0,
            "hit_3r_rate": 0.0,
            "expectancy_r": 0.0,
            "profit_factor": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "avg_realized_pct": 0.0,
            "avg_mfe": 0.0,
            "max_drawdown_r": 0.0,
        }

    ordered = sorted(signals, key=lambda s: (str(s.get("signal_date") or ""), str(s.get("signal_id") or "")))
    r_vals = [_signal_realized_r(s) for s in ordered]
    pct_vals = [_signal_realized_pct(s) for s in ordered]
    mfes = [float((s.get("tracking") or {}).get("mfe_pct", 0.0)) for s in ordered]

    pos_r = [r for r in r_vals if r > 0.0]
    neg_r = [r for r in r_vals if r < 0.0]
    hit10 = sum(1 for s in ordered if (s.get("tracking") or {}).get("hit_10pct"))
    hit3r = sum(1 for s in ordered if (s.get("tracking") or {}).get("hit_3r"))

    gross_win = sum(pos_r)
    gross_loss = abs(sum(neg_r))
    if gross_loss > 1e-6:
        pf = min(9.99, gross_win / gross_loss)
    else:
        pf = 9.99 if gross_win > 0 else 0.0

    # 순차 누적 R 곡선 기준 최대 낙폭(Max Drawdown in R)
    cum_r = 0.0
    peak_r = 0.0
    max_dd = 0.0
    for r in r_vals:
        cum_r += r
        if cum_r > peak_r:
            peak_r = cum_r
        dd = peak_r - cum_r
        if dd > max_dd:
            max_dd = dd

    return {
        "count": n,
        "win_rate_pct": round(len(pos_r) / n * 100.0, 1),
        "hit_10_rate": round(hit10 / n * 100.0, 1),
        "hit_3r_rate": round(hit3r / n * 100.0, 1),
        "expectancy_r": round(float(np.mean(r_vals)), 3),
        "profit_factor": round(pf, 2),
        "avg_win_r": round(float(np.mean(pos_r)), 2) if pos_r else 0.0,
        "avg_loss_r": round(abs(float(np.mean(neg_r))), 2) if neg_r else 0.0,
        "avg_realized_pct": round(float(np.mean(pct_vals)), 2),
        "avg_mfe": round(float(np.mean(mfes)), 2),
        "max_drawdown_r": round(max_dd, 2),
    }


def _optimize_phase4_paths(
    effective_completed: list[dict[str, Any]],
    default_sl: float,
    sl_by_track: dict[str, float],
    tp1_pct: float,
) -> tuple[float | None, dict[str, Any]]:
    """daily_path 보유 완료 표본으로 최적 트레일링 콜백 탐색 + Phase 4 과적합 방어 게이트 검증."""
    path_sigs = [
        s
        for s in effective_completed
        if isinstance((s.get("tracking") or {}).get("daily_path"), list)
        and len((s.get("tracking") or {}).get("daily_path") or []) >= 2
    ]
    if len(path_sigs) < 10:
        return None, {"checked_paths": len(path_sigs), "passed": True, "note": "경로표본 축적중"}

    base_cb = float(getattr(settings, "trailing_100_callback_pct", 10.0))
    base_tp1 = float(getattr(settings, "trailing_100_tp1_pct", 10.0))

    def _eval_cohort(use_p4_sl: bool, cb_val: float, tp1_val: float) -> float:
        rs: list[float] = []
        for s in path_sigs:
            d_path = (s.get("tracking") or {}).get("daily_path") or []
            risk_p = max(1.0, float((s.get("rr_geometry") or {}).get("risk_pct") or 5.0))
            tr_g = _track_group(str(s.get("track") or ""))
            sl_ov = float(sl_by_track.get(tr_g, default_sl)) if use_p4_sl else None
            sim = simulate_from_daily_path(
                daily_path=d_path,
                risk_pct=risk_p,
                sl_pct_override=sl_ov,
                tp1_pct=tp1_val,
                callback_pct=cb_val,
            )
            rs.append(float(sim["realized_r"]))
        return round(float(np.mean(rs)), 3) if rs else 0.0

    baseline_exp_r = _eval_cohort(use_p4_sl=False, cb_val=base_cb, tp1_val=base_tp1)

    best_cb = base_cb
    best_exp_r = -999.0
    for cand_cb in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
        cand_r = _eval_cohort(use_p4_sl=True, cb_val=cand_cb, tp1_val=tp1_pct)
        if cand_r > best_exp_r:
            best_exp_r = cand_r
            best_cb = cand_cb

    # Empirical Bayes 축소(Shrinkage): 표본이 적을수록 기본 콜백(6%) 쪽으로 안정 수축
    shrink_w = len(path_sigs) / (len(path_sigs) + 20.0)
    shrunk_cb = _clamp(
        shrink_w * best_cb + (1.0 - shrink_w) * base_cb,
        float(getattr(settings, "trailing_100_min_callback_pct", 6.0)),
        float(getattr(settings, "trailing_100_max_callback_pct", 8.0)),
        digits=1,
    )
    final_exp_r = _eval_cohort(use_p4_sl=True, cb_val=shrunk_cb, tp1_val=tp1_pct)
    passed = bool(final_exp_r >= baseline_exp_r - 0.05)
    return shrunk_cb, {
        "checked_paths": len(path_sigs),
        "baseline_expectancy_r": baseline_exp_r,
        "calibrated_expectancy_r": final_exp_r,
        "optimal_callback_pct": shrunk_cb,
        "passed": passed,
    }


def _update_phase4_policy(
    effective_completed: list[dict[str, Any]],
    profile: dict[str, Any],
    as_of_date: str,
    adjustments: list[str],
) -> bool:
    winners = [s for s in effective_completed if _is_winner(s)]
    phase4 = dict(profile.get("phase4_policy") or {})
    was_active = bool(phase4.get("phase4_active", False))

    if len(effective_completed) < PHASE4_MIN_COMPLETED or len(winners) < PHASE4_MIN_WINNERS:
        phase4["phase4_active"] = False
        profile["phase4_policy"] = phase4
        return False

    winner_maes = [
        float((s.get("tracking") or {}).get("pre_mfe_mae_pct", (s.get("tracking") or {}).get("mae_pct", 0.0)))
        for s in winners
    ]
    winner_mfes = [float((s.get("tracking") or {}).get("mfe_pct", 0.0)) for s in winners]

    raw_sl = float(np.percentile(winner_maes, 15))
    # Empirical Bayes Shrinkage: 승자 표본이 적을 때 극단 손절 폭 과적합 방지
    w_global = len(winners) / (len(winners) + 8.0)
    default_sl = _clamp(w_global * raw_sl + (1.0 - w_global) * (-5.0), -6.5, -3.0)

    sl_by_track: dict[str, float] = {}
    for tr in ("TRACK_A_VCP", "TRACK_B_PULLBACK", "TRACK_C_TURNAROUND", "TRACK_E_SFP", "TRACK_D"):
        tr_win_maes = [
            float((s.get("tracking") or {}).get("pre_mfe_mae_pct", (s.get("tracking") or {}).get("mae_pct", 0.0)))
            for s in winners
            if _track_group(s.get("track", "")) == tr
        ]
        if len(tr_win_maes) >= 6:
            tr_raw = float(np.percentile(tr_win_maes, 15))
            w_tr = len(tr_win_maes) / (len(tr_win_maes) + 6.0)
            sl_by_track[tr] = _clamp(w_tr * tr_raw + (1.0 - w_tr) * default_sl, -6.5, -3.0)

    tp1 = _clamp(max(8.0, float(np.percentile(winner_mfes, 25))), 8.0, 14.0, digits=1)
    tp2 = _clamp(max(tp1 + 5.0, float(np.percentile(winner_mfes, 50))), 16.0, 25.0, digits=1)
    tp3 = _clamp(max(tp2 + 8.0, float(np.percentile(winner_mfes, 75))), 25.0, 40.0, digits=1)

    opt_cb, overfit_check = _optimize_phase4_paths(
        effective_completed=effective_completed,
        default_sl=default_sl,
        sl_by_track=sl_by_track,
        tp1_pct=tp1,
    )
    if not overfit_check.get("passed", True):
        phase4["phase4_active"] = False
        phase4["anti_overfit_check"] = overfit_check
        profile["phase4_policy"] = phase4
        adjustments.append(
            f"Phase 4 과적합 방어 보류 (경로 E[R] {overfit_check.get('calibrated_expectancy_r', 0):+.2f} < "
            f"기준 {overfit_check.get('baseline_expectancy_r', 0):+.2f})"
        )
        return False

    phase4.update(
        {
            "phase4_active": True,
            "activated_date": phase4.get("activated_date") or as_of_date,
            "default_sl_pct": default_sl,
            "sl_pct_by_track": sl_by_track,
            "tp_levels_pct": [tp1, tp2, tp3],
            "breakeven_trigger_pct": tp1,
            "optimal_trailing_callback_pct": opt_cb,
            "anti_overfit_check": overfit_check,
        }
    )
    profile["phase4_policy"] = phase4

    just_activated = not was_active
    if just_activated:
        cb_note = f", 콜백 {opt_cb:.1f}%" if opt_cb is not None else ""
        adjustments.append(
            f"Phase 4 자동 전환 (SL {default_sl:+.2f}%, 분할TP +{tp1:.1f}%/+{tp2:.1f}%/+{tp3:.1f}%{cb_note})"
        )
    return just_activated


def _compute_readiness_scorecard(
    profile: dict[str, Any],
    expectancy: dict[str, Any],
    live_expectancy: dict[str, Any],
    sample_counts: dict[str, Any],
    learning_days: int,
) -> dict[str, Any]:
    """1월 1일 실전 완성도(0~100점) 및 미충족 마일스톤을 정직하게 산출한다 (부풀림 금지)."""
    live_comp = int(sample_counts.get("live_completed") or 0)
    boot_comp = int(sample_counts.get("bootstrap_completed") or 0)
    eff_comp = int(sample_counts.get("effective_completed") or 0)

    # 1) 표본 깊이 (25점: 정예 필터 전략에 맞춰 과도한 부트스트랩 50건 페널티 해소, 부풀림 없음)
    cohort_mode_s = str(sample_counts.get("cohort_mode") or "LIVE_PLUS_BOOTSTRAP")
    if cohort_mode_s == "LIVE_ONLY":
        s_samples = min(20.0, live_comp * 1.0) + min(5.0, boot_comp * 0.50)
    else:
        s_samples = min(15.0, live_comp * 1.0) + min(10.0, boot_comp * 0.50)

    # 2) TOP20 DNA & 정형 패턴 커버리지 (20점)
    dna = profile.get("dynamic_dna_formula") or {}
    dna_n = int(dna.get("sample_count") or 0)
    promo_d = profile.get("promoted_track_d_patterns") or []
    s_dna = min(10.0, dna_n / 15.0) + (5.0 if dna.get("enabled") else 0.0) + (5.0 if promo_d else 0.0)

    # 3) 실현 기대값 품질 (20점: 유효 코호트 + 실전 5건 이상 양의 기대값 균형 반영)
    def _score_exp(exp_val: float, n_cnt: int) -> float:
        if n_cnt < 5:
            return 0.0
        if exp_val >= 0.50:
            return 20.0
        if exp_val >= 0.20:
            return 14.0 + ((exp_val - 0.20) / 0.30) * 6.0
        if exp_val >= 0.0:
            return 8.0 + (exp_val / 0.20) * 6.0
        return max(0.0, 6.0 + exp_val * 10.0)

    s_exp_eff = _score_exp(float(expectancy.get("expectancy_r") or 0.0), eff_comp)
    s_exp_live = _score_exp(float(live_expectancy.get("expectancy_r") or 0.0), live_comp)
    s_exp = max(s_exp_eff, round((s_exp_eff + s_exp_live) / 2.0, 1)) if live_comp >= 5 else s_exp_eff

    # 4) Walk-Forward Out-of-Sample 검증 (20점: 표본 충분 + OOS 양의 기대값/비열화·개선 통과)
    wf = profile.get("walkforward_validation") or {}
    oos_trades = int(wf.get("oos_trades") or 0)
    oos_exp = float(((wf.get("calibrated_oos") or {}).get("expectancy_r")) or 0.0)
    base_oos_exp = float(((wf.get("baseline_oos") or {}).get("expectancy_r")) or 0.0)
    not_degraded = not bool(wf.get("oos_degraded", False))
    both_strong_pos = not_degraded and oos_exp >= 0.20 and base_oos_exp >= 0.20
    if (wf.get("oos_improved") and oos_trades >= 10 and oos_exp > 0.0) or (both_strong_pos and oos_trades >= 10):
        s_wf = 20.0
    elif (wf.get("oos_improved") and oos_trades >= 5 and oos_exp > 0.0) or (both_strong_pos and oos_trades >= 5):
        s_wf = 16.0
    elif wf.get("run_date") and oos_trades >= 8 and oos_exp > 0.15:
        s_wf = 15.0
    elif wf.get("run_date") and (
        (both_strong_pos and oos_trades >= 3)
        or (oos_trades >= 5 and oos_exp >= base_oos_exp and oos_exp >= 0.0)
    ):
        s_wf = 11.0
    elif wf.get("run_date"):
        s_wf = 5.0
    else:
        s_wf = 0.0

    # 5) 실행·보정 무결성 (15점)
    p4 = profile.get("phase4_policy") or {}
    aut = profile.get("autopsy_summary") or {}
    aut_tot = sum(int(aut.get(k) or 0) for k in ("toxic_breakout", "early_entry", "neutral_chop"))
    real_sup_n = int(wf.get("real_supply_stocks") or 0)
    s_exec = (
        (5.0 if (aut_tot > 0 or live_comp >= 5) and real_sup_n >= 100 else (3.5 if aut_tot > 0 or live_comp >= 5 else 2.0))
        + (5.0 if p4.get("phase4_active") else (3.0 if wf.get("oos_improved") else 0.0))
        + (5.0 if learning_days >= 14 else round(learning_days / 14.0 * 5.0, 1))
    )

    total_score = int(round(max(0.0, min(100.0, s_samples + s_dna + s_exp + s_wf + s_exec))))
    if total_score >= 85:
        grade = "S (실전 투입 완벽)"
    elif total_score >= 70:
        grade = "A (실전 우수)"
    elif total_score >= 55:
        grade = "B (보정 고도화 중)"
    else:
        grade = "C (초기 학습 중)"

    milestones: list[str] = []
    if not wf.get("run_date"):
        milestones.append("100일 Walk-Forward OOS 검증 실행")
    elif not (wf.get("oos_improved") and oos_trades >= 10):
        milestones.append(f"Walk-Forward OOS 검증 표본·개선 확보(현재 {oos_trades}건)")
    if live_comp < 15:
        milestones.append(f"실전 완료 표본 {live_comp}/15건 추가 축적")
    if not p4.get("phase4_active"):
        milestones.append(f"Phase 4 실측 SL/TP 전환({eff_comp}/30건)")
    if not promo_d:
        milestones.append("Track D 정형 패턴 1개 이상 실전 승격")

    return {
        "score": total_score,
        "grade": grade,
        "breakdown": {
            "sample_depth_25": round(s_samples, 1),
            "dna_coverage_20": round(s_dna, 1),
            "expectancy_20": round(s_exp, 1),
            "walkforward_oos_20": round(s_wf, 1),
            "execution_integrity_15": round(s_exec, 1),
        },
        "next_milestones": milestones[:3],
    }
