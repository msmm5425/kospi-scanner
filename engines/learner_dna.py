from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from config.settings import settings
from engines.learner_metrics import (
    _clamp,
    _is_winner,
    _signal_realized_pct,
    _signal_realized_r,
    compute_expectancy_metrics,
)

EXECUTABLE_TRACK_D_PATTERNS: tuple[str, ...] = (
    "BB_EXTREME_SQUEEZE",
    "ORG_STEALTH_5D",
    "MA_CONVERGENCE",
    "GAP_BREAKAWAY",
    "UPPER_SHADOW_ABSORB",
)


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
