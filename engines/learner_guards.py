from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np

from engines.learner_metrics import (
    _autopsy_loss_weight,
    _is_winner,
    _signal_realized_r,
    _signal_recency_weight,
    _track_group,
    classify_marcap_bucket,
    classify_rs_bucket,
    compute_expectancy_metrics,
    infer_sub_mode,
)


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
