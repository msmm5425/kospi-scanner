from __future__ import annotations

import json
import logging
import math
import os
import re
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback in stripped envs
    def load_dotenv(*_args, **_kwargs):
        return False


KST = timezone(timedelta(hours=9))
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "storage" / "data"
SIGNALS_LOG_FILE = DATA_DIR / "signals_log.json"
TOP20_HISTORY_FILE = DATA_DIR / "top20_history.json"
PATTERN_QUEUE_FILE = DATA_DIR / "pattern_queue.json"
LEARNING_PROFILE_FILE = DATA_DIR / "learning_profile.json"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_dynamic_min_trading_val_krw(now_kst: datetime | None = None, market: str = "KOSPI") -> int:
    """장중 시간대·시장(KOSPI/KOSDAQ)별 탄력 최소 거래대금 하한(원) 반환.

    - KOSPI: 09:00~10:30 5억 / 10:30~13:00 10억 / 그 외 15억
    - KOSDAQ: 09:00~10:30 10억 / 10:30~13:00 20억 / 그 외 30억 (변동성·노이즈 필터)
    """
    is_kosdaq = str(market or "KOSPI").upper() == "KOSDAQ"
    scale = 2 if is_kosdaq else 1
    if now_kst is None:
        return 1_500_000_000 * scale
    t = (now_kst.astimezone(KST) if now_kst.tzinfo is not None else now_kst).time()
    if dt_time(9, 0) <= t < dt_time(10, 30):
        return 500_000_000 * scale
    if dt_time(10, 30) <= t < dt_time(13, 0):
        return 1_000_000_000 * scale
    return 1_500_000_000 * scale


def get_intraday_turnover_scale(now_kst: datetime | None = None) -> float:
    """장중 시간대별 누적 시총 회전율 스케일 계수 반환 (09:00~10:30 0.35x / 10:30~13:00 0.65x / 그 외 1.0x)."""
    if now_kst is None:
        return 1.0
    t = (now_kst.astimezone(KST) if now_kst.tzinfo is not None else now_kst).time()
    if dt_time(9, 0) <= t < dt_time(10, 30):
        return 0.35
    if dt_time(10, 30) <= t < dt_time(13, 0):
        return 0.65
    return 1.0


def classify_market_session(now_kst: datetime | None = None) -> str:
    """KST 시각 기준으로 PREMARKET / REGULAR / AFTERMARKET 장 세션을 판별한다."""
    if now_kst is None:
        return "REGULAR"
    t = (now_kst.astimezone(KST) if now_kst.tzinfo is not None else now_kst).time()
    if t < dt_time(9, 0):
        return "PREMARKET"
    if dt_time(9, 0) <= t <= dt_time(15, 30):
        return "REGULAR"
    return "AFTERMARKET"


def _default_data_provider() -> str:
    explicit = os.getenv("DATA_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    if os.getenv("KIS_APP_KEY", "").strip() and os.getenv("KIS_APP_SECRET", "").strip():
        return "kis"
    return "pykrx"


@dataclass(frozen=True)
class Settings:
    """코스피 1:3 스윙 스캐너 전역 설정."""

    # 프로바이더 및 인증 (DATA_PROVIDER 미지정 시 KIS 키 존재하면 자동 'kis')
    data_provider: str = field(default_factory=_default_data_provider)
    kis_app_key: str = field(default_factory=lambda: os.getenv("KIS_APP_KEY", "").strip())
    kis_app_secret: str = field(default_factory=lambda: os.getenv("KIS_APP_SECRET", "").strip())
    kis_api_base_url: str = field(
        default_factory=lambda: os.getenv(
            "KIS_API_BASE_URL", "https://openapi.koreainvestment.com:9443"
        ).strip()
    )
    kis_is_paper: bool = field(default_factory=lambda: _env_bool("KIS_IS_PAPER", False))

    kb_app_key: str = field(default_factory=lambda: os.getenv("KB_APP_KEY", "").strip())
    kb_app_secret: str = field(default_factory=lambda: os.getenv("KB_APP_SECRET", "").strip())
    kb_api_base_url: str = field(default_factory=lambda: os.getenv("KB_API_BASE_URL", "").strip())

    # 주식 전용 텔레그램 봇
    telegram_token: str = field(
        default_factory=lambda: os.getenv("KOSPI_TELEGRAM_TOKEN", "").strip()
    )
    telegram_chat_id: str = field(
        default_factory=lambda: os.getenv("KOSPI_TELEGRAM_CHAT_ID", "").strip()
    )
    dry_run: bool = field(default_factory=lambda: _env_bool("DRY_RUN", False))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper())

    # 유니버스 필터 (KOSPI 500억~3조 / KOSDAQ 1,000억~3조 — 초대형주 3조+ 저탄력 제외)
    include_kosdaq: bool = field(default_factory=lambda: _env_bool("INCLUDE_KOSDAQ", True))
    min_marcap_krw: int = 50_000_000_000         # KOSPI 500억 원
    max_marcap_krw: int = 3_000_000_000_000      # KOSPI 3조 원 (초대형주 0% 승률 구간 제외)
    kosdaq_min_marcap_krw: int = 100_000_000_000 # KOSDAQ 1,000억 원
    kosdaq_max_marcap_krw: int = 3_000_000_000_000  # KOSDAQ 3조 원
    top20_min_trading_val_krw: int = 3_000_000_000  # TOP 20 상승률 랭킹 조회 하한(30억 원)
    min_turnover_marcap_ratio_pct: float = 1.5      # 공개 중립 기본값 (실전 수치는 KOSPI_STRATEGY_PARAMS_JSON 주입)
    turnover_exception_abs_floor_krw: int = 1_000_000_000  # 공개 중립 기본값 (실전 수치는 Secret 주입)
    excluded_name_keywords: tuple[str, ...] = (
        "스팩", "SPAC", "기업인수목적", "리츠", "REIT", "인프라", "ETF", "ETN",
        "인버스", "레버리지", "우B", "우C", "우(", "우선주", "선물", "채권", "합성",
    )

    # 공통 관문 임계값 (공개 중립 기본값 — 실전 수치는 GitHub Secret KOSPI_STRATEGY_PARAMS_JSON으로 주입)
    min_chg_pct: float = 1.5
    max_chg_pct: float = 15.0
    max_upper_wick_ratio: float = 0.40
    max_disparity_20_pct: float = 115.0
    min_atr14_pct: float = 3.0                   # 최소 14일 ATR(%) — 저변동성(<3%) 거북이 종목 차단
    block_weak_regime_entries: bool = True       # 약세장(WEAK) 레짐 신규 진입 차단
    enable_track_c: bool = False                 # Track C 기본 비활성 (구조적 출혈 구간 차단)
    enable_turnover_or_weekly_ppo_filter: bool = True  # 시총회전율>=1.0%(장중스케일) 또는 1W PPO>0 모멘텀 필터
    min_momentum_turnover_pct: float = 1.0       # 실데이터 최적 시총회전율 하한(%)
    strategy_epoch: str = "v2_combo_a"           # 현재 전략 세대 태그 (구 전략 v1_legacy와 학습 코호트 분리)
    weak_regime_index_drop_pct: float = -2.0
    index_bars: int = 100
    ohlcv_bars: int = 150
    supply_days: int = 5

    # Track A (VCP 타이트 돌파 — 공개 중립 기본값)
    track_a_vcp_ratio_max: float = 0.80
    track_a_dry_vol_ratio_max: float = 0.70
    track_a_breakout_vol_ratio_min: float = 1.50
    track_a_pivot_proximity_min: float = 0.980
    track_a_atr_mult: float = 1.5
    track_a_max_risk_pct: float = 6.0

    # Track B (기준봉 눌림목 재점화 — 공개 중립 기본값)
    track_b_anchor_min_chg_pct: float = 8.0
    track_b_anchor_min_vol_ratio: float = 2.00
    track_b_lookback_min_days: int = 4
    track_b_lookback_max_days: int = 20
    track_b_adj_max_vol_vs_anchor: float = 0.50
    track_b_reignite_min_vol_vs_prev: float = 1.20
    track_b_max_risk_pct: float = 6.0

    # Track C (바닥권 수급 매집 전환 — 공개 중립 기본값)
    track_c_max_ratio_to_120h: float = 0.85
    track_c_box_20d_range_max: float = 0.25
    track_c_supply_pos_days_min: int = 2
    track_c_breakout_vol_ratio_min: float = 1.50
    track_c_max_risk_pct: float = 7.0

    # 손익비(R:R) 기하학 기준 (공개 중립 기본값)
    min_clear_upside_pct: float = 10.0
    min_projected_rr: float = 2.5
    weak_regime_min_rr: float = 3.0
    blue_sky_upside_pct: float = 30.0
    heavy_vol_resistance_mult: float = 2.0
    resistance_lookback_days: int = 120

    # 쿨다운 · 오답노트 · 분석 · 연속 스캔 스케줄 (08:00~21:00)
    cooldown_trading_days: int = 5
    error_tracking_max_days: int = 10
    error_tracking_extended_max_days: int = 20        # 트레일링 무장 또는 수익 유지 시 D+20 연장 추적 상한
    error_tracking_extend_min_gain_pct: float = 3.0   # 미무장 상태에서 D+10 -> D+20 연장 최소 종가 수익률(%)
    top20_lookback_trading_days: int = 7
    scan_schedule_kst: tuple[str, ...] = ("07:38-11:15", "11:10-14:45", "14:40-18:10", "18:05-21:05")
    loop_interval_sec: int = 120
    premarket_max_gap_over_ceiling_pct: float = 2.0
    analyze_time_kst: str = "15:53"
    weekly_report_time_kst: str = "금 16:30"

    # 고도화 Tier 1/2 전략·오더플로우·트레일링 스탑 설정 (공개 중립 기본값 — Secret 오버라이드 지원)
    max_flat_bar_pct: float = 10.0                  # 최근 40봉 중 평탄봉(high==low/거래0) 상한(%)
    enable_orderflow_shield: bool = True            # KRX 장중 체결강도·프로그램 오더플로우 방패
    orderflow_profit_alert_min_mfe_pct: float = 20.0  # 고수익권 매도압력 참고 경보 최소 수익률(%)
    enable_true_box_bonus: bool = True              # 최장 진성 박스 다중 검증 가점
    enable_stealth_accum_bonus: bool = True         # 사전 초타이트 횡보 스텔스 매집 가점
    enable_track_b_htf: bool = True                 # Track B 고점 근접 타이트 플래그(HTF)
    enable_track_c_atr: bool = True                 # Track C 변동성 정규화 ATR 눌림목
    weak_regime_leader_min_rs_pct: float = 8.0      # 약세장 탄력 리더 최소 RS20(%)
    weak_regime_tp_mult: float = 0.78               # 약세장 보수적 TP 배수(0.78x)
    track_d_dna_min_rs_20d: float = 6.0             # Track D 자동DNA 최소 RS20(%)
    track_d_dna_min_chg_pct: float = 3.5            # Track D 자동DNA 최소 당일 상승률(%)
    track_d_dna_max_marcap_krw: int = 3_000_000_000_000  # Track D 자동DNA 최대 시총(3조 원)
    enable_trailing_100: bool = True                # TP1 발동 후 100% 전량 트레일링 스탑 추적
    max_sl_cap_pct: float = 5.0                     # 실전 손절선 1R 고정 상한 캡(%) — 본절보호 X
    trailing_100_breakeven_floor: bool = False      # 본절보호(BE) 비활성: 손절선 1R 고정 후 트레일링만 적용
    trailing_100_callback_pct: float = 6.0          # 기본 트레일링 콜백(%)
    trailing_100_min_callback_pct: float = 6.0      # ATR 연동 최소 콜백(%)
    trailing_100_max_callback_pct: float = 8.0      # ATR 연동 최대 콜백(%)
    trailing_100_tp1_pct: float = 8.0               # TP1 발동 수익률(%)
    trailing_100_tp1_r_mult: float = 2.5            # TP1 발동 R배수(min(8%, 2.5R))


settings = Settings()

# 공개 저장소 보안: 핵심 전략 임계값 오버라이드용 GitHub Secret (KOSPI_STRATEGY_PARAMS_JSON)
STRATEGY_EXTRA_PARAMS: dict[str, Any] = {}

_STRATEGY_PARAM_CASTERS: dict[str, type] = {
    "min_marcap_krw": int,
    "max_marcap_krw": int,
    "kosdaq_min_marcap_krw": int,
    "kosdaq_max_marcap_krw": int,
    "top20_min_trading_val_krw": int,
    "min_turnover_marcap_ratio_pct": float,
    "turnover_exception_abs_floor_krw": int,
    "min_chg_pct": float,
    "max_chg_pct": float,
    "max_upper_wick_ratio": float,
    "max_disparity_20_pct": float,
    "min_atr14_pct": float,
    "block_weak_regime_entries": bool,
    "enable_track_c": bool,
    "enable_turnover_or_weekly_ppo_filter": bool,
    "min_momentum_turnover_pct": float,
    "error_tracking_extended_max_days": int,
    "error_tracking_extend_min_gain_pct": float,
    "weak_regime_index_drop_pct": float,
    "track_a_vcp_ratio_max": float,
    "track_a_dry_vol_ratio_max": float,
    "track_a_breakout_vol_ratio_min": float,
    "track_a_pivot_proximity_min": float,
    "track_a_atr_mult": float,
    "track_a_max_risk_pct": float,
    "track_b_anchor_min_chg_pct": float,
    "track_b_anchor_min_vol_ratio": float,
    "track_b_lookback_min_days": int,
    "track_b_lookback_max_days": int,
    "track_b_adj_max_vol_vs_anchor": float,
    "track_b_reignite_min_vol_vs_prev": float,
    "track_b_max_risk_pct": float,
    "track_c_max_ratio_to_120h": float,
    "track_c_box_20d_range_max": float,
    "track_c_supply_pos_days_min": int,
    "track_c_breakout_vol_ratio_min": float,
    "track_c_max_risk_pct": float,
    "min_clear_upside_pct": float,
    "min_projected_rr": float,
    "weak_regime_min_rr": float,
    "blue_sky_upside_pct": float,
    "heavy_vol_resistance_mult": float,
    "resistance_lookback_days": int,
    "cooldown_trading_days": int,
    "premarket_max_gap_over_ceiling_pct": float,
    "max_flat_bar_pct": float,
    "weak_regime_leader_min_rs_pct": float,
    "weak_regime_tp_mult": float,
    "track_d_dna_min_rs_20d": float,
    "track_d_dna_min_chg_pct": float,
    "track_d_dna_max_marcap_krw": int,
    "max_sl_cap_pct": float,
    "trailing_100_breakeven_floor": bool,
    "trailing_100_callback_pct": float,
    "trailing_100_min_callback_pct": float,
    "trailing_100_max_callback_pct": float,
    "trailing_100_tp1_pct": float,
    "trailing_100_tp1_r_mult": float,
    "orderflow_profit_alert_min_mfe_pct": float,
}


def apply_strategy_params_override(
    raw_json_or_dict: str | dict[str, Any] | None,
    target: Settings | None = None,
) -> bool:
    """GitHub Secret(KOSPI_STRATEGY_PARAMS_JSON)에서 핵심 전략 임계값·추가 파라미터를 안전 주입한다."""
    if not raw_json_or_dict:
        return False
    try:
        data = (
            json.loads(raw_json_or_dict)
            if isinstance(raw_json_or_dict, str)
            else dict(raw_json_or_dict)
        )
    except Exception:
        return False
    if not isinstance(data, dict) or not data:
        return False

    dst = target or settings
    applied = False
    _bounds: dict[str, tuple[float, float]] = {
        "min_turnover_marcap_ratio_pct": (0.1, 20.0),
        "turnover_exception_abs_floor_krw": (100_000_000, 100_000_000_000),
        "min_chg_pct": (-5.0, 20.0),
        "max_chg_pct": (3.0, 29.5),
        "max_upper_wick_ratio": (0.10, 0.85),
        "max_disparity_20_pct": (102.0, 160.0),
        "min_atr14_pct": (0.0, 10.0),
        "min_momentum_turnover_pct": (0.2, 10.0),
        "error_tracking_extended_max_days": (10, 40),
        "error_tracking_extend_min_gain_pct": (0.0, 15.0),
        "weak_regime_index_drop_pct": (-10.0, 0.0),
        "track_a_vcp_ratio_max": (0.20, 1.20),
        "track_a_dry_vol_ratio_max": (0.20, 1.20),
        "track_a_breakout_vol_ratio_min": (0.80, 10.0),
        "track_a_pivot_proximity_min": (0.80, 1.05),
        "track_a_atr_mult": (0.5, 5.0),
        "track_a_max_risk_pct": (1.5, 15.0),
        "track_b_anchor_min_chg_pct": (3.0, 25.0),
        "track_b_anchor_min_vol_ratio": (1.0, 10.0),
        "track_b_lookback_min_days": (2, 15),
        "track_b_lookback_max_days": (5, 45),
        "track_b_adj_max_vol_vs_anchor": (0.15, 1.0),
        "track_b_reignite_min_vol_vs_prev": (0.8, 5.0),
        "track_b_max_risk_pct": (1.5, 15.0),
        "track_c_max_ratio_to_120h": (0.40, 1.0),
        "track_c_box_20d_range_max": (0.05, 0.60),
        "track_c_supply_pos_days_min": (1, 5),
        "track_c_breakout_vol_ratio_min": (0.80, 10.0),
        "track_c_max_risk_pct": (1.5, 15.0),
        "min_clear_upside_pct": (3.0, 30.0),
        "min_projected_rr": (1.2, 8.0),
        "weak_regime_min_rr": (1.5, 10.0),
        "blue_sky_upside_pct": (10.0, 50.0),
        "heavy_vol_resistance_mult": (1.2, 6.0),
        "resistance_lookback_days": (30, 300),
        "cooldown_trading_days": (1, 30),
        "premarket_max_gap_over_ceiling_pct": (0.0, 10.0),
        "max_flat_bar_pct": (2.0, 40.0),
        "weak_regime_leader_min_rs_pct": (0.0, 40.0),
        "weak_regime_tp_mult": (0.50, 1.00),
        "track_d_dna_min_rs_20d": (-5.0, 30.0),
        "track_d_dna_min_chg_pct": (1.0, 15.0),
        "track_d_dna_max_marcap_krw": (200_000_000_000, 20_000_000_000_000),
        "max_sl_cap_pct": (2.0, 15.0),
        "trailing_100_callback_pct": (4.0, 20.0),
        "trailing_100_min_callback_pct": (4.0, 15.0),
        "trailing_100_max_callback_pct": (5.0, 20.0),
        "trailing_100_tp1_pct": (5.0, 25.0),
        "trailing_100_tp1_r_mult": (1.5, 5.0),
        "orderflow_profit_alert_min_mfe_pct": (10.0, 60.0),
    }
    for key, caster in _STRATEGY_PARAM_CASTERS.items():
        if key in data and data[key] is not None:
            try:
                raw_v = data[key]
                if caster is bool:
                    val = (
                        raw_v
                        if isinstance(raw_v, bool)
                        else str(raw_v).strip().lower() in {"1", "true", "yes", "y", "on"}
                    )
                else:
                    val = caster(raw_v)
                if isinstance(val, float) and not math.isfinite(val):
                    continue
                if key in _bounds and not isinstance(val, bool):
                    lo, hi = _bounds[key]
                    if not (lo <= float(val) <= hi):
                        continue
                object.__setattr__(dst, key, val)
                applied = True
            except Exception:
                pass

    extra = data.get("extra_params") or data.get("EXTRA_PARAMS")
    if isinstance(extra, dict):
        STRATEGY_EXTRA_PARAMS.update(extra)
        applied = True
    return applied


def get_strategy_param(name: str, default: Any = None) -> Any:
    """전략 파라미터 조회 (EXTRA_PARAMS -> settings 필드 -> default)."""
    if name in STRATEGY_EXTRA_PARAMS:
        return STRATEGY_EXTRA_PARAMS[name]
    return getattr(settings, name, default)


def export_current_strategy_params_dict(target: Settings | None = None) -> dict[str, Any]:
    """현재 활성 전략 핵심 수치를 GitHub Secret(KOSPI_STRATEGY_PARAMS_JSON) 등록용 dict로 직렬화."""
    src = target or settings
    out: dict[str, Any] = {k: getattr(src, k) for k in _STRATEGY_PARAM_CASTERS if hasattr(src, k)}
    if STRATEGY_EXTRA_PARAMS:
        out["extra_params"] = dict(STRATEGY_EXTRA_PARAMS)
    return out


_LOG_TG_BOT_RE = re.compile(r"(?:bot)?\d{6,12}:[A-Za-z0-9_-]{20,}")
_LOG_TG_BOT_SHORT_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{10,}")
_LOG_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{12,}", re.IGNORECASE)
_LOG_JSON_PARAM_RE = re.compile(
    r"((?:KOSPI_)?STRATEGY_PARAMS_JSON\s*[=:]\s*)\{[^}]*\}",
    re.IGNORECASE,
)
_LOG_GH_PAT_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")
_LOG_SECRET_KV_RE = re.compile(
    r"""(["']?(?:KOSPI_STRATEGY_PARAMS_JSON|STRATEGY_PARAMS_JSON|KOSPI_TELEGRAM_TOKEN|KOSPI_TELEGRAM_CHAT_ID|"""
    r"""KIS_APP_KEY|KIS_APP_SECRET|KIS_ACCESS_TOKEN|KB_APP_KEY|KB_APP_SECRET|"""
    r"""appkey|appsecret|access_token|refresh_token|chat_id|authorization|GH_TOKEN|GITHUB_TOKEN)["']?\s*[=:]\s*)"""
    r"""(?:["'][^"'\r\n]*["']|\S+)""",
    re.IGNORECASE,
)


def sanitize_public_log(text: Any) -> str:
    """공개 Actions 로그·예외 메시지에 토큰·API 키·전략 JSON이 노출되지 않도록 마스킹한다."""
    s = str(text or "")
    if not s:
        return ""
    s = _LOG_JSON_PARAM_RE.sub(r"\1***REDACTED***", s)
    s = _LOG_TG_BOT_SHORT_RE.sub("bot***REDACTED***", s)
    s = _LOG_TG_BOT_RE.sub("***REDACTED***", s)
    s = _LOG_BEARER_RE.sub(r"\1***REDACTED***", s)
    s = _LOG_GH_PAT_RE.sub("***REDACTED***", s)
    s = _LOG_SECRET_KV_RE.sub(r"\1***REDACTED***", s)
    for env_k in (
        "KOSPI_TELEGRAM_TOKEN",
        "KOSPI_TELEGRAM_CHAT_ID",
        "KIS_APP_KEY",
        "KIS_APP_SECRET",
        "KIS_ACCESS_TOKEN",
        "KB_APP_KEY",
        "KB_APP_SECRET",
        "KOSPI_STRATEGY_PARAMS_JSON",
        "STRATEGY_PARAMS_JSON",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    ):
        v = (os.getenv(env_k) or "").strip()
        if len(v) >= 6:
            if v in s:
                s = s.replace(v, "***REDACTED***")
            enc_v = urllib.parse.quote(v, safe="")
            if enc_v != v and enc_v in s:
                s = s.replace(enc_v, "***REDACTED***")
    return s


class _LogRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = sanitize_public_log(rendered)
            if redacted != rendered:
                record.msg = redacted
                record.args = ()
        except Exception:
            pass
        return True


def install_log_redaction_filter() -> None:
    """루트 로거 핸들러에 민감정보 마스킹 필터를 중복 없이 부착한다."""
    root = logging.getLogger()
    for h in root.handlers:
        if not any(isinstance(f, _LogRedactingFilter) for f in h.filters):
            h.addFilter(_LogRedactingFilter())


apply_strategy_params_override(
    os.getenv("KOSPI_STRATEGY_PARAMS_JSON", "") or os.getenv("STRATEGY_PARAMS_JSON", "")
)
