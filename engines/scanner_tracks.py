from __future__ import annotations

from datetime import datetime
from typing import Any

from config.settings import settings
from risk.krx_tick import round_to_tick
from strategies.track_a_vcp import evaluate_track_a
from strategies.track_b_pullback import evaluate_track_b
from strategies.track_c_turnaround import evaluate_track_c
from strategies.track_d_learned import evaluate_track_d
from strategies.track_e_sfp import evaluate_track_e

_TRACK_SHORT_SUFFIX = {
    "TRACK_A_VCP": "A",
    "TRACK_B_PULLBACK": "B",
    "TRACK_C_TURNAROUND": "C",
    "TRACK_E_SFP": "E",
}


def _evaluate_candidate_tracks(
    df_ind,
    supply: dict[str, Any],
    adaptive_params: dict[str, Any] | None = None,
    promoted_track_d: list[str] | None = None,
    dna_formula: dict[str, Any] | None = None,
    allow_floor_reversal: bool = False,
    market_regime: str = "NORMAL",
    rs_20d: float | None = None,
    marcap_krw: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """우선순위 Track A -> B -> C -> E -> D 전 트랙을 평가해 통과 후보 목록 전체와 진단 목록을 반환."""
    adaptive = adaptive_params or {}
    disabled = {str(t).upper() for t in (adaptive.get("disabled_tracks") or [])}
    if not bool(getattr(settings, "enable_track_c", False)):
        disabled.add("TRACK_C_TURNAROUND")
    dry_max = adaptive.get("track_a_dry_vol_ratio_max")

    passed_list: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    if allow_floor_reversal:
        if "TRACK_E_SFP" not in disabled:
            res_e = evaluate_track_e(df_ind, supply)
            diagnostics.append(res_e)
            if res_e["passed"]:
                passed_list.append(res_e)
        return passed_list, diagnostics

    if "TRACK_A_VCP" not in disabled:
        res_a = evaluate_track_a(df_ind, supply, dry_vol_ratio_max=dry_max)
        diagnostics.append(res_a)
        if res_a["passed"]:
            passed_list.append(res_a)
    if "TRACK_B_PULLBACK" not in disabled:
        res_b = evaluate_track_b(df_ind, supply)
        diagnostics.append(res_b)
        if res_b["passed"]:
            passed_list.append(res_b)
    if "TRACK_C_TURNAROUND" not in disabled:
        res_c = evaluate_track_c(
            df_ind,
            supply,
            market_regime=market_regime,
            rs_20d=float(rs_20d) if rs_20d is not None else 0.0,
        )
        diagnostics.append(res_c)
        if res_c["passed"]:
            passed_list.append(res_c)
    if "TRACK_E_SFP" not in disabled:
        res_e = evaluate_track_e(df_ind, supply)
        diagnostics.append(res_e)
        if res_e["passed"]:
            passed_list.append(res_e)
    if "TRACK_D" not in disabled and (promoted_track_d or (dna_formula and dna_formula.get("enabled"))):
        res_d = evaluate_track_d(
            df_ind,
            supply,
            promoted_patterns=promoted_track_d,
            dna_formula=dna_formula,
            rs_20d=rs_20d,
            marcap_krw=marcap_krw,
        )
        diagnostics.append(res_d)
        if res_d["passed"]:
            passed_list.append(res_d)
    return passed_list, diagnostics


def _evaluate_priority_tracks(
    df_ind,
    supply: dict[str, Any],
    adaptive_params: dict[str, Any] | None = None,
    promoted_track_d: list[str] | None = None,
    dna_formula: dict[str, Any] | None = None,
    allow_floor_reversal: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """우선순위 Track A -> B -> C -> E -> D 순서대로 평가해 첫 통과 트랙 반환."""
    passed_list, diagnostics = _evaluate_candidate_tracks(
        df_ind,
        supply,
        adaptive_params=adaptive_params,
        promoted_track_d=promoted_track_d,
        dna_formula=dna_formula,
        allow_floor_reversal=allow_floor_reversal,
    )
    return (passed_list[0] if passed_list else None), diagnostics


def _build_signal_record(
    signal_date: str,
    code: str,
    name: str,
    track_res: dict[str, Any],
    rr_res: dict[str, Any],
    gate_res: dict[str, Any],
    supply: dict[str, Any],
    df_ind,
    origin: str = "LIVE",
    learning_profile: dict[str, Any] | None = None,
    session_info: dict[str, Any] | None = None,
    market: str = "KOSPI",
    mtf_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    track_code = track_res["track"]
    suffix = "D" if track_code.startswith("TRACK_D") else _TRACK_SHORT_SUFFIX.get(track_code, "X")
    sig_id = f"{signal_date.replace('-', '')}_{code}_{suffix}"

    last_obv = float(df_ind["obv"].iloc[-1])
    last_obv_ma5 = float(df_ind["obv_ma5"].iloc[-1])
    sess = dict(session_info or {"session": "REGULAR"})
    mkt_norm = str(market or "KOSPI").upper()
    mtf = dict(mtf_info or {})

    record: dict[str, Any] = {
        "signal_id": sig_id,
        "signal_date": signal_date,
        "origin": origin,
        "strategy_epoch": str(getattr(settings, "strategy_epoch", "v2_combo_a")),
        "market": mkt_norm,
        "session": str(sess.get("session") or "REGULAR"),
        "code": code,
        "name": name,
        "track": track_code,
        "track_label": track_res.get("track_label", track_code),
        "entry_price": rr_res["entry_price"],
        "max_entry_price": rr_res.get("max_entry_price", rr_res["entry_price"]),
        "session_info": sess,
        "rr_geometry": {
            "invalidation_ref_price": rr_res["invalidation_ref_price"],
            "risk_pct": rr_res["risk_pct"],
            "nearest_resistance_price": rr_res["nearest_resistance_price"],
            "clear_upside_pct": rr_res["clear_upside_pct"],
            "projected_rr": rr_res["projected_rr"],
            "is_blue_sky": bool(rr_res.get("is_blue_sky", False)),
            "max_entry_price": rr_res.get("max_entry_price", rr_res["entry_price"]),
            "structural_tp_levels": list(rr_res.get("structural_tp_levels") or []),
            "tp_regime_mult": float(rr_res.get("tp_regime_mult") or 1.0),
        },
        "snapshot": {
            "market": mkt_norm,
            "sub_mode": str((track_res.get("metrics") or {}).get("sub_mode") or "DEFAULT"),
            "chg_pct": gate_res["metrics"]["chg_pct"],
            "marcap_uk": gate_res["metrics"]["marcap_uk"],
            "trading_val_uk": gate_res["metrics"]["trading_val_uk"],
            "turn_mc_pct": gate_res["metrics"].get("turn_mc_pct", 0.0),
            "turnover_override_used": bool(gate_res["metrics"].get("turnover_override_used", False)),
            "atr14_pct": gate_res["metrics"]["atr14_pct"],
            "rs_20d_diff": gate_res["metrics"]["rs_20d_diff"],
            "rs_60d_diff": gate_res["metrics"]["rs_60d_diff"],
            "vol_ratio_20d": gate_res["metrics"]["vol_ratio_20d"],
            "upper_wick_ratio": gate_res["metrics"]["upper_wick_ratio"],
            "flat_bar_pct": gate_res["metrics"].get("flat_bar_pct", 0.0),
            "weak_elastic_leader": bool(gate_res["metrics"].get("weak_elastic_leader", False)),
            "ppo_1d": round(float(df_ind["ppo"].iloc[-1]), 2) if "ppo" in df_ind.columns else 0.0,
            "ppo_1w": round(float(mtf.get("ppo_1w", 0.0)), 2),
            "weekly_tag": str(mtf.get("weekly_tag") or ""),
            "mtf_status": str(mtf.get("mtf_status") or sess.get("mtf_status") or ""),
            "orderflow_state": str(mtf.get("orderflow_state") or "NEUTRAL"),
            "orderflow_badge": str(mtf.get("orderflow_badge") or ""),
            "exec_strength": mtf.get("exec_strength"),
            "program_net_qty": mtf.get("program_net_qty"),
            "frgn_intraday_qty": mtf.get("frgn_intraday_qty"),
            "intraday_buy_vol_pct": mtf.get("intraday_buy_vol_pct"),
            "box_stealth_tags": [
                tag
                for tag in (
                    str((track_res.get("metrics") or {}).get("true_box_note") or ""),
                    str((track_res.get("metrics") or {}).get("stealth_accum_note") or ""),
                )
                if tag
            ],
            "intraday_vwap_ok": mtf.get("intraday_vwap_ok"),
            "intraday_mss_5m_ok": mtf.get("intraday_mss_5m_ok"),
            "frgn_today": int(supply.get("frgn_today", 0)),
            "orgn_today": int(supply.get("orgn_today", 0)),
            "frgn_3d": int(supply.get("frgn_3d", 0)),
            "orgn_3d": int(supply.get("orgn_3d", 0)),
            "obv_trend": "우상향" if last_obv > last_obv_ma5 else "중립",
            "market_regime": gate_res["market_regime"],
            "regime_reason": gate_res["regime_info"]["reason"],
        },
        "tracking": {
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
        },
        "error_tags": [],
    }
    p4 = (learning_profile or {}).get("phase4_policy") or {}
    if p4.get("phase4_active") and p4.get("default_sl_pct") is not None:
        tr_group = "TRACK_D" if track_code.startswith("TRACK_D") else track_code
        sl_pct = float((p4.get("sl_pct_by_track") or {}).get(tr_group) or p4["default_sl_pct"])
        entry_p = float(rr_res["entry_price"])
        sl_price = max(
            int(rr_res["invalidation_ref_price"]),
            round_to_tick(entry_p * (1.0 + sl_pct / 100.0), mode="down"),
        )
        tps = [float(x) for x in (p4.get("tp_levels_pct") or [10.0, 20.0, 30.0])]
        record["phase4_sl_tp"] = {
            "sl_pct": round(sl_pct, 2),
            "sl_price": sl_price,
            "tp_levels": [
                {"pct": tp_pct, "price": round_to_tick(entry_p * (1.0 + tp_pct / 100.0), mode="nearest")}
                for tp_pct in tps
            ],
            "breakeven_trigger_pct": float(p4.get("breakeven_trigger_pct") or tps[0]),
        }
    return record
