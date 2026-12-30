from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from config.settings import KST, settings
from engines.error_log import simulate_from_daily_path
from storage.repo import StorageRepo, repo as default_repo

EXECUTABLE_TRACK_D_PATTERNS: tuple[str, ...] = (
    "BB_EXTREME_SQUEEZE",
    "ORG_STEALTH_5D",
    "MA_CONVERGENCE",
    "GAP_BREAKAWAY",
    "UPPER_SHADOW_ABSORB",
)

MIN_EFFECTIVE_SAMPLES = 8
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


def check_learned_guards(
    learned_guards: dict[str, Any] | None,
    track: str,
    sub_mode: str,
    market: str,
    marcap_uk: float,
    rs_20d: float | None,
    as_of_date: str,
) -> tuple[bool, str]:
    """학습된 멀티차원 마이크로 가드(서브모드·시장·시총·RS) 차단 여부를 검사한다."""
    if not learned_guards or not isinstance(learned_guards, dict):
        return False, ""
    tr_grp = _track_group(track)
    mkt = str(market or "KOSPI").upper()
    sm = str(sub_mode or "DEFAULT").upper()
    mc_bkt = classify_marcap_bucket(marcap_uk)
    rs_bkt = classify_rs_bucket(rs_20d)

    keys = (
        f"SUBMODE|{tr_grp}|{sm}",
        f"MARKET|{tr_grp}|{mkt}",
        f"MARCAP|{tr_grp}|{mc_bkt}",
        f"RS|{tr_grp}|{rs_bkt}",
    )
    for k in keys:
        meta = learned_guards.get(k)
        if not isinstance(meta, dict) or not meta.get("blocked"):
            continue
        exp = str(meta.get("expires_date") or "")
        if exp and as_of_date and as_of_date > exp:
            continue
        reason = str(meta.get("reason") or k)
        return True, f"{k} ({reason})"
    return False, ""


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


def _update_track_d_promotions(
    signals: list[dict[str, Any]],
    patterns: list[dict[str, Any]],
    profile: dict[str, Any],
    as_of_date: str,
    adjustments: list[str],
) -> None:
    ref_dt = datetime.strptime(as_of_date, "%Y-%m-%d").date()
    cutoff_28d = (ref_dt - timedelta(days=28)).strftime("%Y-%m-%d")
    recent_patterns = [p for p in patterns if str(p.get("date", "")) >= cutoff_28d]

    counts: dict[str, dict[str, int]] = {}
    for p in recent_patterns:
        viable = 1 if p.get("rr_viable_1to3") else 0
        for t in p.get("tags") or []:
            tag = str(t).upper()
            if tag not in EXECUTABLE_TRACK_D_PATTERNS:
                continue
            slot = counts.setdefault(tag, {"count": 0, "rr_viable": 0})
            slot["count"] += 1
            slot["rr_viable"] += viable

    demoted_until = dict(profile.get("demoted_track_d_until") or {})
    demoted_since = dict(profile.get("demoted_track_d_since") or {})
    prev_promoted = {str(x).upper() for x in (profile.get("promoted_track_d_patterns") or [])}
    next_promoted: list[str] = []

    for pat in EXECUTABLE_TRACK_D_PATTERNS:
        cooldown_until = str(demoted_until.get(pat) or "")
        if cooldown_until and as_of_date < cooldown_until:
            continue

        last_demote_dt = str(demoted_since.get(pat) or "")
        # 이미 실전 승격된 Track D 성적 평가 (직전 강등 이후 LIVE 신규 >= 8건 완료 후 3R < 20% & E[R] < 0.15면 자동 강등)
        td_comp = [
            s
            for s in signals
            if str(s.get("origin") or "LIVE").upper() != "BOOTSTRAP"
            and str(s.get("track", "")).upper() == f"TRACK_D_{pat}"
            and (s.get("tracking") or {}).get("status") == "COMPLETED"
            and (not last_demote_dt or str(s.get("signal_date") or "") > last_demote_dt)
        ]
        if len(td_comp) >= 8:
            td_exp = compute_expectancy_metrics(td_comp)
            td_3r = td_exp["hit_3r_rate"]
            if td_3r < 20.0 and td_exp["expectancy_r"] < 0.15:
                demoted_until[pat] = (ref_dt + timedelta(days=14)).strftime("%Y-%m-%d")
                demoted_since[pat] = as_of_date
                if pat in prev_promoted:
                    adjustments.append(
                        f"Track D [{pat}] 자동 강등 (실전 3R {td_3r:.1f}%, E[R] {td_exp['expectancy_r']:+.2f})"
                    )
                continue
            next_promoted.append(pat)
            continue

        meta = counts.get(pat) or {"count": 0, "rr_viable": 0}
        viable_rate = (meta["rr_viable"] / meta["count"]) if meta["count"] > 0 else 0.0

        # 과거(워크포워드+실전) 완료 표본으로 독성 정형 패턴의 맹목 승격을 사전 차단
        all_pat_comp = [
            s
            for s in signals
            if str(s.get("track", "")).upper() == f"TRACK_D_{pat}"
            and (s.get("tracking") or {}).get("status") == "COMPLETED"
        ]
        pat_hist_exp = compute_expectancy_metrics(all_pat_comp) if all_pat_comp else None
        hist_toxic = bool(
            pat_hist_exp is not None
            and pat_hist_exp["count"] >= 8
            and pat_hist_exp["expectancy_r"] <= -0.30
            and pat_hist_exp["hit_3r_rate"] < 15.0
        )
        strict_promo = meta["count"] >= 4 and meta["rr_viable"] >= 3 and viable_rate >= 0.60
        volume_promo = (
            (
                (meta["count"] >= 10 and meta["rr_viable"] >= 6 and viable_rate >= 0.30)
                or (meta["count"] >= 15 and meta["rr_viable"] >= 10 and viable_rate >= 0.22)
            )
            and (pat_hist_exp is None or pat_hist_exp["count"] < 4 or pat_hist_exp["expectancy_r"] >= 0.0)
        )
        if (strict_promo or volume_promo) and not hist_toxic:
            next_promoted.append(pat)
            if pat not in prev_promoted:
                adjustments.append(
                    f"Track D [{pat}] 자동 실전 승격 ({meta['count']}회 포착, 1:3 R:R 비율 {viable_rate * 100:.0f}%)"
                )
        elif pat in prev_promoted and meta["count"] >= 2 and not hist_toxic:
            next_promoted.append(pat)

    profile["promoted_track_d_patterns"] = next_promoted
    profile["demoted_track_d_until"] = demoted_until
    profile["demoted_track_d_since"] = demoted_since


def _decay_weight(date_str: str, as_of_date: str, half_life_days: float = 14.0) -> float:
    try:
        d_item = datetime.strptime(str(date_str), "%Y-%m-%d").date()
        d_ref = datetime.strptime(str(as_of_date), "%Y-%m-%d").date()
        age_days = max(0, (d_ref - d_item).days)
        return float(0.5 ** (age_days / max(1.0, half_life_days)))
    except ValueError:
        return 0.5


def _weighted_quantile(values: list[float], weights: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total_w = sum(max(1e-6, w) for _, w in pairs)
    target = max(0.0, min(1.0, q)) * total_w
    cum = 0.0
    for i, (val, w) in enumerate(pairs):
        eff_w = max(1e-6, w)
        mid = cum + eff_w * 0.5
        if i == 0 and target <= mid:
            return float(val)
        cum += eff_w
        if i + 1 < len(pairs):
            next_val, next_w = pairs[i + 1]
            next_mid = cum + max(1e-6, next_w) * 0.5
            if target <= next_mid:
                span = max(1e-9, next_mid - mid)
                alpha = (target - mid) / span
                return float(val + alpha * (next_val - val))
    return float(pairs[-1][0])


def _update_dynamic_dna_formula(
    patterns: list[dict[str, Any]],
    profile: dict[str, Any],
    as_of_date: str,
    adjustments: list[str],
    completed_signals: list[dict[str, Any]] | None = None,
) -> None:
    """TOP 20 급등주 런치패드 DNA + 자체 Track D 패자 대조(Contrastive) 보정으로 동적 공식을 산출한다."""
    ref_dt = datetime.strptime(as_of_date, "%Y-%m-%d").date()
    cutoff_30d = (ref_dt - timedelta(days=30)).strftime("%Y-%m-%d")
    prev_dna = dict(profile.get("dynamic_dna_formula") or {})
    was_enabled = bool(prev_dna.get("enabled", False))

    vols: list[float] = []
    bbws: list[float] = []
    drys: list[float] = []
    rsis: list[float] = []
    dists: list[float] = []
    top20_rs: list[float] = []
    top20_chgs: list[float] = []
    ws: list[float] = []
    tag_counts: Counter[str] = Counter()
    missed_cnt = 0

    seen_launch_keys: set[tuple[str, str]] = set()
    for entry in patterns:
        dt = str(entry.get("date") or "")
        if dt < cutoff_30d or dt > as_of_date:
            continue
        dna = entry.get("dna")
        if not isinstance(dna, dict):
            continue
        l_key = (str(entry.get("code") or "").zfill(6), str(dna.get("launch_date") or dt))
        if l_key in seen_launch_keys:
            continue
        seen_launch_keys.add(l_key)
        try:
            lv = float(dna["launch_vol_x"])
            bbw = float(dna["pre_bb_width"])
            dry = float(dna["pre_dry"])
            rsi = float(dna["pre_rsi"])
            dist = float(dna["dist_ma20"])
        except (KeyError, TypeError, ValueError):
            continue
        is_missed = bool(dna.get("missed", False))
        if is_missed:
            missed_cnt += 1
        w = _decay_weight(dt, as_of_date, half_life_days=14.0) * (2.0 if is_missed else 1.0)
        vols.append(lv)
        bbws.append(bbw)
        drys.append(dry)
        rsis.append(rsi)
        dists.append(dist)
        if dna.get("rs_20d") is not None:
            try:
                top20_rs.append(float(dna["rs_20d"]))
            except (TypeError, ValueError):
                pass
        if dna.get("launch_chg_pct") is not None:
            try:
                top20_chgs.append(float(dna["launch_chg_pct"]))
            except (TypeError, ValueError):
                pass
        ws.append(w)
        for t in entry.get("tags") or []:
            tag_counts[str(t)] += 1

    if len(ws) < 5:
        profile["dynamic_dna_formula"] = {
            "enabled": False,
            "sample_count": len(ws),
            "missed_count": missed_cnt,
            "updated_date": as_of_date,
        }
        return

    launch_vol_min = _clamp(_weighted_quantile(vols, ws, 0.25), 1.5, 3.0)
    bb_width_max = _clamp(_weighted_quantile(bbws, ws, 0.80), 8.0, 24.0)
    vol_dry_max = _clamp(_weighted_quantile(drys, ws, 0.80), 0.55, 0.95)
    pre_rsi_min = _clamp(_weighted_quantile(rsis, ws, 0.15), 25.0, 55.0, digits=1)
    pre_rsi_max = _clamp(_weighted_quantile(rsis, ws, 0.85), max(pre_rsi_min + 10.0, 55.0), 72.0, digits=1)
    ma20_min = _clamp(_weighted_quantile(dists, ws, 0.15), -4.0, 4.0, digits=1)
    ma20_max = _clamp(_weighted_quantile(dists, ws, 0.85), max(ma20_min + 4.0, 6.0), 18.0, digits=1)
    dom_tag = tag_counts.most_common(1)[0][0] if tag_counts else "TOP20 DNA"

    # 대조(Contrastive) 네거티브 학습: 자체 완료 Track D 시그널 승자 vs 진짜 패자(EARLY_ENTRY 제외) 분리
    dna_sigs = [
        s for s in (completed_signals or [])
        if str(s.get("track") or "").upper().startswith("TRACK_D")
    ]
    dna_wins = [s for s in dna_sigs if _is_winner(s) or _signal_realized_pct(s) >= 5.0]
    dna_true_losses = [
        s
        for s in dna_sigs
        if (not _is_winner(s))
        and _signal_realized_pct(s) < 0.0
        and str((s.get("tracking") or {}).get("autopsy_type") or "").upper() != "EARLY_ENTRY"
    ]

    rs_20d_min_delta = float(prev_dna.get("rs_20d_min_delta") or 0.0)
    chg_min_delta = float(prev_dna.get("chg_min_delta") or 0.0)
    launch_vol_max: float | None = prev_dna.get("launch_vol_max")
    contrast_notes: list[str] = []

    if len(dna_true_losses) >= 3:
        base_rs = float(getattr(settings, "track_d_dna_min_rs_20d", 6.0))
        base_chg = float(getattr(settings, "track_d_dna_min_chg_pct", 3.5))

        loss_rs = [
            float((s.get("snapshot") or {}).get("rs_20d_diff"))
            for s in dna_true_losses
            if (s.get("snapshot") or {}).get("rs_20d_diff") is not None
        ]
        win_rs = [
            float((s.get("snapshot") or {}).get("rs_20d_diff"))
            for s in dna_wins
            if (s.get("snapshot") or {}).get("rs_20d_diff") is not None
        ] or top20_rs
        if len(loss_rs) >= 3 and win_rs:
            low_rs_loss_ratio = sum(1 for r in loss_rs if r < (base_rs + 4.0)) / len(loss_rs)
            win_rs_med = float(np.median(win_rs))
            if low_rs_loss_ratio >= 0.60 and win_rs_med >= (base_rs + 8.0):
                target_delta = _clamp(min(6.0, (win_rs_med - base_rs) * 0.35), 1.0, 8.0, digits=1)
                rs_20d_min_delta = _clamp(max(rs_20d_min_delta, target_delta), -2.0, 8.0, digits=1)
                contrast_notes.append(f"RS하한 델타 {rs_20d_min_delta:+.1f}%p")

        loss_chgs = [
            float((s.get("snapshot") or {}).get("chg_pct"))
            for s in dna_true_losses
            if (s.get("snapshot") or {}).get("chg_pct") is not None
        ]
        win_chgs = [
            float((s.get("snapshot") or {}).get("chg_pct"))
            for s in dna_wins
            if (s.get("snapshot") or {}).get("chg_pct") is not None
        ] or top20_chgs
        if len(loss_chgs) >= 3 and win_chgs:
            low_chg_loss_ratio = sum(1 for c in loss_chgs if c < (base_chg + 1.5)) / len(loss_chgs)
            if low_chg_loss_ratio >= 0.60 and float(np.median(win_chgs)) >= (base_chg + 2.5):
                chg_min_delta = _clamp(max(chg_min_delta, 1.0), -1.0, 2.5, digits=1)
                contrast_notes.append(f"탄력하한 델타 {chg_min_delta:+.1f}%p")

        # 거래량 과열(블로오프) 상한 학습: 패자 거래량 배수가 승자 상위권보다 극단적으로 높을 때만 캡 적용
        loss_vols = [
            float((s.get("snapshot") or {}).get("vol_ratio_20d", 0.0)) / 100.0
            for s in dna_true_losses
            if float((s.get("snapshot") or {}).get("vol_ratio_20d", 0.0)) > 0
        ]
        win_vols = [
            float((s.get("snapshot") or {}).get("vol_ratio_20d", 0.0)) / 100.0
            for s in dna_wins
            if float((s.get("snapshot") or {}).get("vol_ratio_20d", 0.0)) > 0
        ]
        if len(loss_vols) >= 3:
            blowoff_loss_ratio = sum(1 for v in loss_vols if v >= 4.2) / len(loss_vols)
            win_v_p80 = float(np.percentile(win_vols, 80)) if win_vols else 3.2
            if blowoff_loss_ratio >= 0.50 and win_v_p80 <= 3.6:
                launch_vol_max = _clamp(max(launch_vol_min + 2.0, min(5.5, win_v_p80 + 0.8)), 3.5, 6.0, digits=2)
                contrast_notes.append(f"거래량과열상한 {launch_vol_max:.1f}x")
    elif len(dna_wins) >= 4 and len(dna_true_losses) == 0:
        # 패자 없이 안정 승리 누적 시 과도한 델타가 있다면 완만 완화
        rs_20d_min_delta = _clamp(rs_20d_min_delta * 0.8, -2.0, 8.0, digits=1)

    new_dna: dict[str, Any] = {
        "enabled": True,
        "sample_count": len(ws),
        "missed_count": missed_cnt,
        "launch_vol_min": launch_vol_min,
        "launch_vol_max": launch_vol_max,
        "bb_width_max": bb_width_max,
        "vol_dry_max": vol_dry_max,
        "pre_rsi_min": pre_rsi_min,
        "pre_rsi_max": pre_rsi_max,
        "ma20_1d_dist_min": ma20_min,
        "ma20_1d_dist_max": ma20_max,
        "rs_20d_min_delta": round(rs_20d_min_delta, 1),
        "chg_min_delta": round(chg_min_delta, 1),
        "contrast_wins_n": len(dna_wins),
        "contrast_losses_n": len(dna_true_losses),
        "dominant_tag": dom_tag,
        "updated_date": as_of_date,
    }
    profile["dynamic_dna_formula"] = new_dna
    if not was_enabled:
        adjustments.append(
            f"TOP20 동적 DNA 공식 가동 ({len(ws)}표본/미스{missed_cnt}, BB폭<={bb_width_max:.1f}%·거래량>={launch_vol_min:.1f}x)"
        )
    elif contrast_notes and (
        new_dna["rs_20d_min_delta"] != prev_dna.get("rs_20d_min_delta")
        or new_dna["chg_min_delta"] != prev_dna.get("chg_min_delta")
        or new_dna["launch_vol_max"] != prev_dna.get("launch_vol_max")
    ):
        adjustments.append(f"Track D 대조 DNA 정밀 보정 ({', '.join(contrast_notes)})")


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


def _update_toxic_patterns_bayesian(
    effective_completed: list[dict[str, Any]],
    as_of_date: str,
    profile: dict[str, Any],
    adjustments: list[str],
    half_life_days: float = 21.0,
) -> None:
    """코호트 적응 반감기 + 베이지안 스무딩(사전손실 50%) + 사후부검 가중치로 독성 트랙/국면을 탐지한다."""
    prev_toxic = dict(profile.get("toxic_patterns") or {})
    groups: dict[str, dict[str, Any]] = {}

    for sig in effective_completed:
        tr_group = _track_group(str(sig.get("track") or ""))
        regime = str((sig.get("snapshot") or {}).get("market_regime") or "NORMAL").upper()
        key = f"{tr_group}|{regime}"
        w = _signal_recency_weight(sig, as_of_date, half_life_days=half_life_days)
        lost = _autopsy_loss_weight(sig)
        bucket = groups.setdefault(key, {"count": 0, "eff_n": 0.0, "eff_losses": 0.0, "sigs": []})
        bucket["count"] += 1
        bucket["eff_n"] += w
        bucket["eff_losses"] += w * lost
        bucket["sigs"].append(sig)

    prior_strength = 3.0
    prior_loss = 1.5
    next_toxic: dict[str, Any] = {}
    for key, g in groups.items():
        eff_n = g["eff_n"]
        smoothed_loss_rate = (g["eff_losses"] + prior_loss) / (eff_n + prior_strength)
        exp_m = compute_expectancy_metrics(g["sigs"])
        blocked = bool(
            (eff_n >= 8.0 and smoothed_loss_rate >= 0.72 and exp_m["expectancy_r"] <= 0.0)
            or (eff_n >= 5.0 and smoothed_loss_rate >= 0.68 and exp_m["expectancy_r"] <= -0.50)
        )
        reason = (
            f"손실률 {smoothed_loss_rate * 100:.0f}% · E[R] {exp_m['expectancy_r']:+.2f} "
            f"(유효표본 {eff_n:.1f})"
        )
        next_toxic[key] = {
            "count": int(g["count"]),
            "eff_n": round(eff_n, 2),
            "smoothed_loss_rate": round(smoothed_loss_rate, 3),
            "expectancy_r": exp_m["expectancy_r"],
            "blocked": blocked,
            "reason": reason,
        }
        if blocked and not (prev_toxic.get(key) or {}).get("blocked"):
            adjustments.append(f"베이지안 독성패턴 차단 [{key}] ({reason})")

    profile["toxic_patterns"] = next_toxic


def _update_feature_matrix_and_guards(
    effective_completed: list[dict[str, Any]],
    as_of_date: str,
    profile: dict[str, Any],
    adjustments: list[str],
    half_life_days: float = 28.0,
) -> None:
    """트랙·서브모드·시장(KOSPI/KOSDAQ)·시총·RS·오더플로우 멀티차원 성과 매트릭스 및 자동만료 마이크로 가드 학습."""
    prev_guards = dict(profile.get("learned_guards") or {})
    ref_dt = datetime.strptime(as_of_date, "%Y-%m-%d").date()
    expires_str = (ref_dt + timedelta(days=21)).strftime("%Y-%m-%d")

    slices: dict[str, dict[str, Any]] = {}
    by_track_sigs: dict[str, list[dict[str, Any]]] = {}
    by_market_sigs: dict[str, list[dict[str, Any]]] = {}
    by_orderflow_sigs: dict[str, list[dict[str, Any]]] = {}

    for sig in effective_completed:
        tr_grp = _track_group(str(sig.get("track") or ""))
        snap = sig.get("snapshot") or {}
        mkt = str(sig.get("market") or snap.get("market") or "KOSPI").upper()
        sm = infer_sub_mode(sig)
        mc_bkt = classify_marcap_bucket(snap.get("marcap_uk"))
        rs_bkt = classify_rs_bucket(snap.get("rs_20d_diff"))
        of_st = str(snap.get("orderflow_state") or "NEUTRAL").upper()

        by_track_sigs.setdefault(tr_grp, []).append(sig)
        by_market_sigs.setdefault(mkt, []).append(sig)
        by_orderflow_sigs.setdefault(of_st, []).append(sig)

        w = _signal_recency_weight(sig, as_of_date, half_life_days=half_life_days)
        lost = _autopsy_loss_weight(sig)

        candidate_keys = [
            f"SUBMODE|{tr_grp}|{sm}",
            f"MARKET|{tr_grp}|{mkt}",
        ]
        if mc_bkt != "UNKNOWN":
            candidate_keys.append(f"MARCAP|{tr_grp}|{mc_bkt}")
        if rs_bkt != "UNKNOWN":
            candidate_keys.append(f"RS|{tr_grp}|{rs_bkt}")

        for k in candidate_keys:
            slot = slices.setdefault(k, {"count": 0, "eff_n": 0.0, "eff_losses": 0.0, "sigs": []})
            slot["count"] += 1
            slot["eff_n"] += w
            slot["eff_losses"] += w * lost
            slot["sigs"].append(sig)

    prior_n = 3.0
    prior_l = 1.5
    raw_guards: dict[str, dict[str, Any]] = {}
    scored_slices: list[dict[str, Any]] = []

    for k, g in slices.items():
        eff_n = float(g["eff_n"])
        smoothed_loss = (float(g["eff_losses"]) + prior_l) / (eff_n + prior_n)
        exp_m = compute_expectancy_metrics(g["sigs"])
        blocked = bool(
            (eff_n >= 6.0 and smoothed_loss >= 0.74 and exp_m["expectancy_r"] <= -0.20)
            or (eff_n >= 4.5 and smoothed_loss >= 0.70 and exp_m["expectancy_r"] <= -0.40)
        )
        item = {
            "key": k,
            "count": int(g["count"]),
            "eff_n": round(eff_n, 2),
            "win_rate_pct": exp_m["win_rate_pct"],
            "hit_3r_rate": exp_m["hit_3r_rate"],
            "expectancy_r": exp_m["expectancy_r"],
            "profit_factor": exp_m["profit_factor"],
            "smoothed_loss_rate": round(smoothed_loss, 3),
            "blocked": blocked,
            "expires_date": expires_str if blocked else "",
            "reason": (
                f"손실률 {smoothed_loss * 100:.0f}% · E[R] {exp_m['expectancy_r']:+.2f} "
                f"(유효표본 {eff_n:.1f})"
            ),
        }
        if g["count"] >= 3:
            scored_slices.append(item)
        if blocked or eff_n >= 4.0:
            raw_guards[k] = {pk: pv for pk, pv in item.items() if pk != "key"}

    # 반-데드락 보호: 동일 트랙의 양 시장(KOSPI+KOSDAQ) 동시 차단 금지, 동일 트랙 전 서브모드 차단 금지
    mkt_blocks_by_track: dict[str, list[str]] = {}
    sub_blocks_by_track: dict[str, list[str]] = {}
    all_subs_by_track: dict[str, set[str]] = {}
    for k, meta in raw_guards.items():
        parts = k.split("|")
        if len(parts) != 3:
            continue
        dim, tr_grp, val = parts
        if dim == "SUBMODE":
            all_subs_by_track.setdefault(tr_grp, set()).add(k)
            if meta.get("blocked"):
                sub_blocks_by_track.setdefault(tr_grp, []).append(k)
        elif dim == "MARKET" and meta.get("blocked"):
            mkt_blocks_by_track.setdefault(tr_grp, []).append(k)

    for tr_grp, keys in mkt_blocks_by_track.items():
        if len(keys) >= 2:
            # 기대값이 상대적으로 덜 나쁜 시장은 유지
            keys.sort(key=lambda kk: raw_guards[kk]["expectancy_r"], reverse=True)
            raw_guards[keys[0]]["blocked"] = False
            raw_guards[keys[0]]["expires_date"] = ""

    for tr_grp, keys in sub_blocks_by_track.items():
        if len(all_subs_by_track.get(tr_grp, set())) >= 1 and len(keys) >= len(all_subs_by_track.get(tr_grp, set())):
            keys.sort(key=lambda kk: raw_guards[kk]["expectancy_r"], reverse=True)
            raw_guards[keys[0]]["blocked"] = False
            raw_guards[keys[0]]["expires_date"] = ""

    final_guards: dict[str, Any] = {}
    for k, meta in raw_guards.items():
        if meta.get("blocked"):
            final_guards[k] = meta
            if not (prev_guards.get(k) or {}).get("blocked"):
                adjustments.append(f"멀티차원 가드 차단 [{k}] ({meta['reason']})")

    scored_slices.sort(key=lambda x: (x["expectancy_r"], x["profit_factor"], x["count"]), reverse=True)
    top_edges = [
        {
            "key": x["key"],
            "count": x["count"],
            "win_rate_pct": x["win_rate_pct"],
            "expectancy_r": x["expectancy_r"],
            "profit_factor": x["profit_factor"],
        }
        for x in scored_slices[:4]
        if x["expectancy_r"] > 0
    ]
    weak_pockets = [
        {
            "key": x["key"],
            "count": x["count"],
            "win_rate_pct": x["win_rate_pct"],
            "expectancy_r": x["expectancy_r"],
            "blocked": bool((final_guards.get(x["key"]) or {}).get("blocked")),
        }
        for x in reversed(scored_slices)
        if x["expectancy_r"] < 0
    ][:4]

    profile["learned_guards"] = final_guards
    profile["feature_leaderboard"] = {
        "top_edges": top_edges,
        "weak_pockets": weak_pockets,
        "by_market": {m: compute_expectancy_metrics(sigs) for m, sigs in sorted(by_market_sigs.items())},
        "by_track": {t: compute_expectancy_metrics(sigs) for t, sigs in sorted(by_track_sigs.items())},
        "by_orderflow": {
            st: compute_expectancy_metrics(sigs)
            for st, sigs in sorted(by_orderflow_sigs.items())
            if len(sigs) >= 2
        },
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
