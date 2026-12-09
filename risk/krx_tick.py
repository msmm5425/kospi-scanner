from __future__ import annotations

import math


# 2023년 KRX 호가 단위 개편 통합 기준 (코스피/코스닥 공통)
_KRX_TICK_TIERS: tuple[tuple[int, int], ...] = (
    (2_000, 1),
    (5_000, 5),
    (20_000, 10),
    (50_000, 50),
    (200_000, 100),
    (500_000, 500),
)
_TOP_TIER_TICK = 1_000


def get_tick_size(price: float) -> int:
    """가격대별 KRX 호가 단위 반환."""
    p = float(price)
    if not math.isfinite(p) or p <= 0:
        return 1
    for upper, tick in _KRX_TICK_TIERS:
        if p < upper:
            return tick
    return _TOP_TIER_TICK


def _get_down_tick_size(price: float) -> int:
    """호가 경계(예: 50,000원 -> 49,950원)에서 한 호가 아래로 이동할 때의 호가 단위."""
    p = float(price)
    if not math.isfinite(p) or p <= 1:
        return 1
    for upper, tick in _KRX_TICK_TIERS:
        if p <= upper:
            return tick
    return _TOP_TIER_TICK


def round_to_tick(price: float, mode: str = "nearest") -> int:
    """가격을 KRX 유효 호가로 보정한다.

    Args:
        price: 원본 가격.
        mode: 'nearest' (반올림), 'down' (내림/보수적 무효화선), 'up' (올림/저항선).
    """
    p = float(price)
    if not math.isfinite(p) or p <= 0:
        return 0

    tick = get_tick_size(p)
    ratio = p / tick
    if mode == "down":
        snapped = int(math.floor(ratio + 1e-9) * tick)
    elif mode == "up":
        snapped = int(math.ceil(ratio - 1e-9) * tick)
    else:
        snapped = int(round(ratio) * tick)

    if snapped <= 0:
        return 1

    # 올림/반올림으로 상위 호가 구간 경계를 넘은 경우 상위 구간 호가 단위로 재정렬
    upper_tick = get_tick_size(snapped)
    if upper_tick != tick:
        u_ratio = snapped / upper_tick
        if mode == "up":
            snapped = int(math.ceil(u_ratio - 1e-9) * upper_tick)
        elif mode == "down":
            snapped = int(math.floor(u_ratio + 1e-9) * upper_tick)
        else:
            snapped = int(round(u_ratio) * upper_tick)
    return max(1, snapped)


def next_tick_up(price: float, steps: int = 1) -> int:
    """유효 호가 기준 steps만큼 상위 호가 반환."""
    curr = round_to_tick(price, mode="nearest")
    for _ in range(max(0, int(steps))):
        curr += get_tick_size(curr)
    return curr


def next_tick_down(price: float, steps: int = 1) -> int:
    """유효 호가 기준 steps만큼 하위 호가 반환 (구간 경계 포함)."""
    curr = round_to_tick(price, mode="nearest")
    for _ in range(max(0, int(steps))):
        tick = _get_down_tick_size(curr)
        curr = max(1, curr - tick)
    return curr


def ticks_between(low_price: float, high_price: float) -> int:
    """두 가격 사이의 KRX 유효 호가 수 근사(경계 횡단 반영)."""
    lo = round_to_tick(low_price, mode="nearest")
    hi = round_to_tick(high_price, mode="nearest")
    if hi <= lo:
        return 0
    count = 0
    curr = lo
    while curr < hi and count < 100_000:
        curr = next_tick_up(curr, 1)
        count += 1
    return count


def calc_price_limits(prev_close: float) -> tuple[int, int]:
    """KRX ±30% 상한가/하한가 계산 (기준가 ± floor_tick(기준가*0.30) 후 유효 호가 보정)."""
    base = round_to_tick(prev_close, mode="nearest")
    if base <= 0:
        return (0, 0)
    delta = round_to_tick(base * 0.30, mode="down")
    upper = round_to_tick(base + delta, mode="down")
    lower = max(1, round_to_tick(base - delta, mode="up"))
    return (lower, upper)
