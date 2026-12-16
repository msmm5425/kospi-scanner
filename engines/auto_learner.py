from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from config.settings import KST, settings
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


def _clamp(val: float, lo: float, hi: float, digits: int = 2) -> float:
    return round(max(lo, min(hi, float(val))), digits)


def _is_winner(sig: dict[str, Any]) -> bool:
    tr = sig.get("tracking") or {}
    return bool(tr.get("hit_10pct") or tr.get("hit_3r"))


def _track_group(track_name: str) -> str:
    t = str(track_name or "").upper()
    if t.startswith("TRACK_D"):
        return "TRACK_D"
    return t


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
) -> None:
    if len(effective_completed) < MIN_EFFECTIVE_SAMPLES:
        return

    risk_mults = dict(params.get("track_risk_mult") or {})
    weights = dict(params.get("track_weights") or {})
    disabled: list[str] = []

    main_tracks = ("TRACK_A_VCP", "TRACK_B_PULLBACK", "TRACK_C_TURNAROUND")
    underperforming_main: list[tuple[float, float, str]] = []

    for tr in ("TRACK_A_VCP", "TRACK_B_PULLBACK", "TRACK_C_TURNAROUND", "TRACK_E_SFP", "TRACK_D"):
        tr_comp = [s for s in effective_completed if _track_group(s.get("track", "")) == tr]
        if len(tr_comp) < 6:
            continue

        tr_3r_rate = sum(1 for s in tr_comp if (s.get("tracking") or {}).get("hit_3r")) / len(tr_comp) * 100.0
        tr_avg_mfe = float(np.mean([float((s.get("tracking") or {}).get("mfe_pct", 0.0)) for s in tr_comp]))
        tr_losses = [s for s in tr_comp if not _is_winner(s)]
        early_breach_cnt = sum(
            1 for s in tr_losses if "RISK_BREACHED_EARLY" in (s.get("error_tags") or [])
        )
        early_rate = (early_breach_cnt / len(tr_losses)) if tr_losses else 0.0

        curr_rm = float(risk_mults.get(tr, 1.0))
        if early_breach_cnt >= 2 and early_rate >= 0.40:
            new_rm = _clamp(curr_rm - 0.05, 0.80, 1.0)
            if new_rm != curr_rm:
                risk_mults[tr] = new_rm
                adjustments.append(
                    f"{tr} 1R 허용폭 축소 ({curr_rm:.2f}x->{new_rm:.2f}x, 조기이탈 {early_rate * 100:.0f}%)"
                )
        elif tr_3r_rate >= 35.0 and curr_rm < 1.0:
            new_rm = _clamp(curr_rm + 0.02, 0.80, 1.0)
            risk_mults[tr] = new_rm

        # 실측 3R 달성률 기반 트랙 가중치 [0.70, 1.25]
        weights[tr] = _clamp(0.75 + (tr_3r_rate / 100.0), 0.70, 1.25)

        if tr in main_tracks and len(tr_comp) >= 12 and tr_3r_rate < 10.0 and tr_avg_mfe < 4.0:
            underperforming_main.append((tr_3r_rate, tr_avg_mfe, tr))

    # 주력 트랙(A/B/C) 중 최하위부터 일시 유보하되 최소 1개 주력 트랙은 반드시 유지 (Track A 포함 공정 평가)
    underperforming_main.sort(key=lambda x: (x[0], x[1]))
    for tr_3r_rate, tr_avg_mfe, tr in underperforming_main:
        if len(disabled) < len(main_tracks) - 1:
            disabled.append(tr)
            adjustments.append(f"{tr} 일시 유보 (3R {tr_3r_rate:.1f}%, 평균MFE {tr_avg_mfe:.1f}%)")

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
        # 이미 실전 승격된 Track D 성적 평가 (직전 강등 이후 LIVE 신규 >= 8건 완료 후 3R < 20%면 자동 강등)
        td_comp = [
            s
            for s in signals
            if str(s.get("origin") or "LIVE").upper() != "BOOTSTRAP"
            and str(s.get("track", "")).upper() == f"TRACK_D_{pat}"
            and (s.get("tracking") or {}).get("status") == "COMPLETED"
            and (not last_demote_dt or str(s.get("signal_date") or "") > last_demote_dt)
        ]
        if len(td_comp) >= 8:
            td_3r = sum(1 for s in td_comp if (s.get("tracking") or {}).get("hit_3r")) / len(td_comp) * 100.0
            if td_3r < 20.0:
                demoted_until[pat] = (ref_dt + timedelta(days=14)).strftime("%Y-%m-%d")
                demoted_since[pat] = as_of_date
                if pat in prev_promoted:
                    adjustments.append(f"Track D [{pat}] 자동 강등 (실전 3R {td_3r:.1f}% < 20%)")
                continue
            next_promoted.append(pat)
            continue

        meta = counts.get(pat) or {"count": 0, "rr_viable": 0}
        viable_rate = (meta["rr_viable"] / meta["count"]) if meta["count"] > 0 else 0.0
        if meta["count"] >= 4 and meta["rr_viable"] >= 3 and viable_rate >= 0.60:
            next_promoted.append(pat)
            if pat not in prev_promoted:
                adjustments.append(
                    f"Track D [{pat}] 자동 실전 승격 ({meta['count']}회 포착, 1:3 R:R 비율 {viable_rate * 100:.0f}%)"
                )
        elif pat in prev_promoted and meta["count"] >= 2:
            # 최근 표본이 급감하지 않은 한 유지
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
) -> None:
    """TOP 20 급등주 런치패드 DNA(미스 2x 가중 + 14일 반감기)로 Track D 동적 공식을 산출한다."""
    ref_dt = datetime.strptime(as_of_date, "%Y-%m-%d").date()
    cutoff_30d = (ref_dt - timedelta(days=30)).strftime("%Y-%m-%d")
    prev_dna = dict(profile.get("dynamic_dna_formula") or {})
    was_enabled = bool(prev_dna.get("enabled", False))

    vols: list[float] = []
    bbws: list[float] = []
    drys: list[float] = []
    rsis: list[float] = []
    dists: list[float] = []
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
        # 다일 연속 TOP20 급등주의 동일 발사대(code, launch_date) 중복 과가중 방지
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

    new_dna = {
        "enabled": True,
        "sample_count": len(ws),
        "missed_count": missed_cnt,
        "launch_vol_min": launch_vol_min,
        "bb_width_max": bb_width_max,
        "vol_dry_max": vol_dry_max,
        "pre_rsi_min": pre_rsi_min,
        "pre_rsi_max": pre_rsi_max,
        "ma20_1d_dist_min": ma20_min,
        "ma20_1d_dist_max": ma20_max,
        "dominant_tag": dom_tag,
        "updated_date": as_of_date,
    }
    profile["dynamic_dna_formula"] = new_dna
    if not was_enabled:
        adjustments.append(
            f"TOP20 동적 DNA 공식 가동 ({len(ws)}표본/미스{missed_cnt}, BB폭<={bb_width_max:.1f}%·거래량>={launch_vol_min:.1f}x)"
        )


def _update_toxic_patterns_bayesian(
    effective_completed: list[dict[str, Any]],
    as_of_date: str,
    profile: dict[str, Any],
    adjustments: list[str],
) -> None:
    """14일 반감기 + 베이지안 스무딩(사전손실 50%)으로 저성과 트랙/국면 독성패턴을 탐지한다."""
    prev_toxic = dict(profile.get("toxic_patterns") or {})
    groups: dict[str, dict[str, float]] = {}

    for sig in effective_completed:
        tr_group = _track_group(str(sig.get("track") or ""))
        regime = str((sig.get("snapshot") or {}).get("market_regime") or "NORMAL").upper()
        key = f"{tr_group}|{regime}"
        # 완료 시점(조기 부검 완료 시 실제 경과일, 일반 D+10은 14달력일) 보정
        tr_meta = sig.get("tracking") or {}
        try:
            d_sig = datetime.strptime(str(sig.get("signal_date") or as_of_date)[:10], "%Y-%m-%d").date()
            d_ref = datetime.strptime(str(as_of_date)[:10], "%Y-%m-%d").date()
            settle_pad = 5 if tr_meta.get("early_completed") else 14
            eff_age = max(0, (d_ref - d_sig).days - settle_pad)
            w = float(0.5 ** (eff_age / 21.0))
        except ValueError:
            w = 0.5
        if _is_winner(sig):
            lost = 0.0
        else:
            # 사후 부검 가중치: 진짜 가짜돌파(1.0) vs 횡보(0.6) vs 흔들기 후 급반등 조기진입(0.25)
            aut_type = str(tr_meta.get("autopsy_type") or "").upper()
            if aut_type == "EARLY_ENTRY":
                lost = 0.25
            elif aut_type == "NEUTRAL_CHOP":
                lost = 0.60
            else:
                lost = 1.0
        bucket = groups.setdefault(key, {"count": 0.0, "eff_n": 0.0, "eff_losses": 0.0})
        bucket["count"] += 1.0
        bucket["eff_n"] += w
        bucket["eff_losses"] += w * lost

    prior_strength = 5.0
    prior_loss = 2.5
    next_toxic: dict[str, Any] = {}
    for key, g in groups.items():
        eff_n = g["eff_n"]
        smoothed_loss_rate = (g["eff_losses"] + prior_loss) / (eff_n + prior_strength)
        blocked = bool(eff_n >= 8.0 and smoothed_loss_rate >= 0.72)
        reason = f"손실률 {smoothed_loss_rate * 100:.0f}% (유효표본 {eff_n:.1f})"
        next_toxic[key] = {
            "count": int(g["count"]),
            "eff_n": round(eff_n, 2),
            "smoothed_loss_rate": round(smoothed_loss_rate, 3),
            "blocked": blocked,
            "reason": reason,
        }
        if blocked and not (prev_toxic.get(key) or {}).get("blocked"):
            adjustments.append(f"베이지안 독성패턴 차단 [{key}] ({reason})")

    profile["toxic_patterns"] = next_toxic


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
    default_sl = _clamp(raw_sl, -6.5, -3.0)

    sl_by_track: dict[str, float] = {}
    for tr in ("TRACK_A_VCP", "TRACK_B_PULLBACK", "TRACK_C_TURNAROUND", "TRACK_E_SFP", "TRACK_D"):
        tr_win_maes = [
            float((s.get("tracking") or {}).get("pre_mfe_mae_pct", (s.get("tracking") or {}).get("mae_pct", 0.0)))
            for s in winners
            if _track_group(s.get("track", "")) == tr
        ]
        if len(tr_win_maes) >= 6:
            sl_by_track[tr] = _clamp(float(np.percentile(tr_win_maes, 15)), -6.5, -3.0)

    tp1 = _clamp(max(10.0, float(np.percentile(winner_mfes, 25))), 10.0, 15.0, digits=1)
    tp2 = _clamp(max(tp1 + 5.0, float(np.percentile(winner_mfes, 50))), 16.0, 25.0, digits=1)
    tp3 = _clamp(max(tp2 + 8.0, float(np.percentile(winner_mfes, 75))), 25.0, 40.0, digits=1)

    phase4.update(
        {
            "phase4_active": True,
            "activated_date": phase4.get("activated_date") or as_of_date,
            "default_sl_pct": default_sl,
            "sl_pct_by_track": sl_by_track,
            "tp_levels_pct": [tp1, tp2, tp3],
            "breakeven_trigger_pct": tp1,
        }
    )
    profile["phase4_policy"] = phase4

    just_activated = not was_active
    if just_activated:
        adjustments.append(
            f"Phase 4 자동 전환 (SL {default_sl:+.2f}%, 분할TP +{tp1:.1f}%/+{tp2:.1f}%/+{tp3:.1f}%)"
        )
    return just_activated


def run_auto_learning(
    storage: StorageRepo | None = None,
    as_of_date: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """매일 장 마감 후 오답노트·TOP 20 데이터를 분석해 안전 범위 내 파라미터/Track D/Phase 4 자동 갱신."""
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

    live_signals = [s for s in signals if str(s.get("origin") or "LIVE").upper() != "BOOTSTRAP"]
    bootstrap_signals = [s for s in signals if str(s.get("origin") or "").upper() == "BOOTSTRAP"]

    live_completed = [s for s in live_signals if (s.get("tracking") or {}).get("status") == "COMPLETED"]
    bootstrap_completed = [
        s for s in bootstrap_signals if (s.get("tracking") or {}).get("status") == "COMPLETED"
    ]
    live_winners = [s for s in live_completed if _is_winner(s)]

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
        _adjust_tracks_and_a_dry(effective_completed, recent_top20, params, adjustments)
        profile["last_tuned_completed_count"] = curr_comp_cnt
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
    )
    _update_toxic_patterns_bayesian(
        effective_completed=effective_completed,
        as_of_date=eff_date,
        profile=profile,
        adjustments=adjustments,
    )

    win_3r_rate = (
        round(
            sum(1 for s in effective_completed if (s.get("tracking") or {}).get("hit_3r"))
            / len(effective_completed)
            * 100.0,
            1,
        )
        if effective_completed
        else 0.0
    )
    avg_mfe = (
        round(
            float(
                np.mean([float((s.get("tracking") or {}).get("mfe_pct", 0.0)) for s in effective_completed])
            ),
            2,
        )
        if effective_completed
        else 0.0
    )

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

    profile["learning_days"] = learning_days
    profile["autopsy_summary"] = autopsy_counts
    profile["sample_counts"] = {
        "live_total": len(live_signals),
        "live_completed": len(live_completed),
        "live_winners": len(live_winners),
        "sl_pending_autopsy": sl_pending_autopsy,
        "bootstrap_completed": len(bootstrap_completed),
        "effective_completed": len(effective_completed),
        "effective_winners": len(effective_winners),
        "cohort_mode": cohort_mode,
    }
    profile["last_adjustments"] = adjustments

    history = list(profile.get("daily_history") or [])
    daily_entry = {
        "date": eff_date,
        "cohort_mode": cohort_mode,
        "effective_completed": len(effective_completed),
        "effective_winners": len(effective_winners),
        "win_3r_rate": win_3r_rate,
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
        "adjustments": adjustments,
        "promoted_track_d_patterns": profile["promoted_track_d_patterns"],
        "dynamic_dna_formula": profile.get("dynamic_dna_formula") or {},
        "toxic_patterns": profile.get("toxic_patterns") or {},
        "autopsy_summary": autopsy_counts,
        "phase4_policy": profile["phase4_policy"],
        "just_activated_phase4": just_activated_phase4,
        "adaptive_params": profile["adaptive_params"],
    }
