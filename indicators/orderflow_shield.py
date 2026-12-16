from __future__ import annotations

from typing import Any

from config.settings import settings


def _to_opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def _to_opt_int(val: Any) -> int | None:
    f = _to_opt_float(val)
    return int(round(f)) if f is not None else None


def evaluate_krx_orderflow_shield(
    safety: dict[str, Any] | None = None,
    intraday: dict[str, Any] | None = None,
    supply: dict[str, Any] | None = None,
    market_regime: str = "NORMAL",
) -> dict[str, Any]:
    """KRX 현물 Long-Only 오더플로우 방패 (바이비트 orderflow_shield.py KRX 현지화).

    KIS 현재가 조회(FHKST01010100)의 체결강도(tday_rltv)·프로그램/외인 장중 순매수와
    1분봉->15분봉(3분 진행봉 가드 적용) 매수체결 비중·가격구조를 결합해 6상태로 판정한다.

    States:
      1) STRONG_SELL_PRESSURE     -> veto_entry=True,  alert_sell_pressure=True,  quality_adj=-2
      2) RETAIL_CHASE_TRAP        -> veto_entry=True,  alert_sell_pressure=False, quality_adj=-2
      3) SMART_MONEY_DISTRIBUTION -> veto_entry=(WEAK), alert_sell_pressure=True, quality_adj=-1
      4) SHAKEOUT_ABSORB          -> veto_entry=False, alert_sell_pressure=False, quality_adj=0
      5) SMART_MONEY_LED          -> veto_entry=False, alert_sell_pressure=False, quality_adj=+2
      6) NEUTRAL                  -> veto_entry=False, alert_sell_pressure=False, quality_adj=0 (fail-open)
    """
    base_res: dict[str, Any] = {
        "data_ok": False,
        "state": "NEUTRAL",
        "veto_entry": False,
        "alert_sell_pressure": False,
        "quality_adj": 0,
        "exec_strength": None,
        "intraday_buy_vol_pct": None,
        "program_net_qty": None,
        "frgn_intraday_qty": None,
        "chg_15m_pct": 0.0,
        "is_15m_lower_high": False,
        "summary_badge": "⚪중립",
        "reason": "",
    }
    if not bool(getattr(settings, "enable_orderflow_shield", True)):
        return base_res

    s_map = safety if isinstance(safety, dict) else {}
    i_map = intraday if isinstance(intraday, dict) else {}
    sup_map = supply if isinstance(supply, dict) else {}

    exec_strength = _to_opt_float(s_map.get("exec_strength"))
    if exec_strength is not None and exec_strength <= 0.0:
        exec_strength = None
    prog_qty = _to_opt_int(s_map.get("program_net_qty"))
    frgn_live_qty = _to_opt_int(s_map.get("frgn_intraday_qty"))

    intra_avail = bool(i_map.get("available"))
    buy_pct = _to_opt_float(i_map.get("intraday_buy_vol_pct")) if intra_avail else None
    chg_15m = float(_to_opt_float(i_map.get("chg_15m_pct")) or 0.0) if intra_avail else 0.0
    is_lh = bool(i_map.get("is_15m_lower_high", False)) if intra_avail else False

    frgn_today = _to_opt_int(sup_map.get("frgn_today"))
    orgn_today = _to_opt_int(sup_map.get("orgn_today"))
    sup_pending = bool(sup_map.get("intraday_pending", False))

    data_ok = any(x is not None for x in (exec_strength, buy_pct, prog_qty, frgn_live_qty))
    base_res.update(
        {
            "data_ok": data_ok,
            "exec_strength": round(exec_strength, 1) if exec_strength is not None else None,
            "intraday_buy_vol_pct": round(buy_pct, 1) if buy_pct is not None else None,
            "program_net_qty": prog_qty,
            "frgn_intraday_qty": frgn_live_qty,
            "chg_15m_pct": round(chg_15m, 2),
            "is_15m_lower_high": is_lh,
        }
    )
    if not data_ok:
        return base_res

    reg_u = str(market_regime or "NORMAL").upper()
    weak_exec = (exec_strength is not None and exec_strength <= 85.0) or (buy_pct is not None and buy_pct <= 41.0)
    strong_exec = (exec_strength is not None and exec_strength >= 115.0) or (buy_pct is not None and buy_pct >= 60.0)

    # 당일/장중 메이저 수급 매도·매수 신호 통합
    has_live_major = (prog_qty is not None) or (frgn_live_qty is not None)
    major_sell = False
    major_buy = False
    if has_live_major:
        p_neg = prog_qty is not None and prog_qty < 0
        f_neg = frgn_live_qty is not None and frgn_live_qty < 0
        p_pos = prog_qty is not None and prog_qty > 0
        f_pos = frgn_live_qty is not None and frgn_live_qty > 0
        major_sell = (p_neg and f_neg) or (p_neg and frgn_live_qty is None) or (f_neg and prog_qty is None)
        major_buy = p_pos or f_pos
    if (not sup_pending) and frgn_today is not None and orgn_today is not None:
        if frgn_today < 0 and orgn_today < 0:
            major_sell = True
        elif (frgn_today + orgn_today) > 0:
            major_buy = True

    # 1) STRONG_SELL_PRESSURE: 15m 하락·Lower High + 체결강도/매수비중 약세 + 프로그램/외인 매도
    if chg_15m <= -0.5 and is_lh and weak_exec and (major_sell or not major_buy):
        detail_bits = []
        if exec_strength is not None:
            detail_bits.append(f"체결강도 {exec_strength:.0f}%")
        if buy_pct is not None:
            detail_bits.append(f"15m매수 {buy_pct:.0f}%")
        if prog_qty is not None and prog_qty < 0:
            detail_bits.append(f"프로그램 {prog_qty:+,}주")
        base_res.update(
            {
                "state": "STRONG_SELL_PRESSURE",
                "veto_entry": True,
                "alert_sell_pressure": True,
                "quality_adj": -2,
                "summary_badge": "🔴강한 매도압력",
                "reason": f"장중 매도압력 이탈 ({' · '.join(detail_bits) or '15m 고점하락'})",
            }
        )
        return base_res

    # 2) RETAIL_CHASE_TRAP: 15m 단기 급등(+1.5%+)인데 체결강도/매수비중 부진 + 메이저 동반 이탈(개인 추격 함정)
    if (
        chg_15m >= 1.5
        and weak_exec
        and major_sell
        and not major_buy
    ):
        base_res.update(
            {
                "state": "RETAIL_CHASE_TRAP",
                "veto_entry": True,
                "alert_sell_pressure": False,
                "quality_adj": -2,
                "summary_badge": "🔴개인추격 함정",
                "reason": f"단기급등({chg_15m:+.1f}%) 속 체결강도·메이저 수급 이탈",
            }
        )
        return base_res

    # 3) SMART_MONEY_DISTRIBUTION: 외인·프로그램 동반 순매도 + 체결강도 약세(92% 미만)
    if (
        major_sell
        and not major_buy
        and (
            (exec_strength is not None and exec_strength < 92.0)
            or (buy_pct is not None and buy_pct <= 44.0)
        )
    ):
        base_res.update(
            {
                "state": "SMART_MONEY_DISTRIBUTION",
                "veto_entry": (reg_u == "WEAK"),
                "alert_sell_pressure": True,
                "quality_adj": -1,
                "summary_badge": "🟠메이저 이탈",
                "reason": "외인·프로그램 순매도 동반 체결강도 약화",
            }
        )
        return base_res

    # 4) SHAKEOUT_ABSORB: 단기 눌림(-0.5% 이하)인데 체결강도 강세 또는 메이저 순매수 유입(흔들기 흡수)
    if chg_15m <= -0.5 and (strong_exec or (major_buy and not major_sell)):
        base_res.update(
            {
                "state": "SHAKEOUT_ABSORB",
                "veto_entry": False,
                "alert_sell_pressure": False,
                "quality_adj": 0,
                "summary_badge": "🟡눌림 흡수",
                "reason": "",
            }
        )
        return base_res

    # 5) SMART_MONEY_LED: 체결강도 115%+(또는 15m 매수 60%+) & 프로그램/외인·기관 순매수 주도
    if strong_exec and major_buy and not major_sell:
        lead_bits = []
        if exec_strength is not None:
            lead_bits.append(f"체결강도 {exec_strength:.0f}%")
        if buy_pct is not None:
            lead_bits.append(f"15m매수 {buy_pct:.0f}%")
        base_res.update(
            {
                "state": "SMART_MONEY_LED",
                "veto_entry": False,
                "alert_sell_pressure": False,
                "quality_adj": 2,
                "summary_badge": "🟢수급주도",
                "reason": f"메이저 수급·체결 주도 ({' · '.join(lead_bits)})",
            }
        )
        return base_res

    return base_res
