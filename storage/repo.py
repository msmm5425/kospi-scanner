from __future__ import annotations

import copy
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import (
    DATA_DIR,
    KST,
    LEARNING_PROFILE_FILE,
    PATTERN_QUEUE_FILE,
    SIGNALS_LOG_FILE,
    TOP20_HISTORY_FILE,
    settings,
)

logger = logging.getLogger(__name__)

# 공개 저장소 보안: learning_profile.json 디스크에는 절대 임계값 대신 델타만 저장해 Secret 노출 및 섀도잉 차단
_ADAPTIVE_DELTA_SPEC: dict[str, tuple[str, str, float, float]] = {
    "max_upper_wick_ratio": ("max_upper_wick_delta", "max_upper_wick_ratio", 0.30, 0.50),
    "min_projected_rr": ("min_projected_rr_delta", "min_projected_rr", 1.50, 3.20),
    "weak_regime_min_rr": ("weak_regime_min_rr_delta", "weak_regime_min_rr", 1.80, 3.60),
    "track_a_dry_vol_ratio_max": ("track_a_dry_vol_ratio_delta", "track_a_dry_vol_ratio_max", 0.65, 0.85),
}
_SECRET_ABSOLUTE_ADAPTIVE_KEYS: tuple[str, ...] = (
    "max_upper_wick_ratio",
    "max_disparity_20_pct",
    "min_projected_rr",
    "weak_regime_min_rr",
    "track_a_dry_vol_ratio_max",
)


def _clamp_val(val: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, float(val))), 4)


def resolve_adaptive_params(raw_adaptive: dict[str, Any] | None) -> dict[str, Any]:
    """디스크에 저장된 델타(offset)와 현재 런타임 settings.*를 합성해 실전 적응 파라미터를 복원한다."""
    ap = dict(raw_adaptive or {})
    for abs_key, (delta_key, setting_attr, lo, hi) in _ADAPTIVE_DELTA_SPEC.items():
        base_val = float(getattr(settings, setting_attr))
        eff_lo = max(lo, base_val) if abs_key in ("min_projected_rr", "weak_regime_min_rr") else lo
        if delta_key in ap and ap[delta_key] is not None:
            delta = float(ap[delta_key])
            ap[abs_key] = _clamp_val(base_val + delta, eff_lo, hi)
        else:
            ap[delta_key] = 0.0
            ap[abs_key] = base_val
    ap["max_disparity_20_pct"] = float(settings.max_disparity_20_pct)
    return ap


def strip_secret_adaptive_params_for_disk(profile: dict[str, Any]) -> dict[str, Any]:
    """공개 Git 저장용 learning_profile에서 절대 전략 수치를 제거하고 델타만 보존한다."""
    out = copy.deepcopy(profile)
    ap = dict(out.get("adaptive_params") or {})
    for abs_key, (delta_key, setting_attr, _lo, _hi) in _ADAPTIVE_DELTA_SPEC.items():
        base_val = float(getattr(settings, setting_attr))
        if abs_key in ap and ap[abs_key] is not None:
            ap[delta_key] = round(float(ap[abs_key]) - base_val, 4)
        else:
            ap.setdefault(delta_key, 0.0)
    for secret_k in _SECRET_ABSOLUTE_ADAPTIVE_KEYS:
        ap.pop(secret_k, None)
    out["adaptive_params"] = ap
    # dynamic_dna_formula에도 비공개 기준 절대값(min_rs_20d / min_chg_pct / max_marcap)이 절대 저장되지 않도록 방어
    dna = out.get("dynamic_dna_formula")
    if isinstance(dna, dict):
        for forbidden_dna_k in (
            "track_d_dna_min_rs_20d",
            "track_d_dna_min_chg_pct",
            "track_d_dna_max_marcap_krw",
            "min_rs_20d_abs",
            "min_chg_pct_abs",
        ):
            dna.pop(forbidden_dna_k, None)
    return out


def _default_signals_doc() -> dict[str, Any]:
    return {"schema_version": 1, "updated_at": "", "signals": []}


def _default_top20_doc() -> dict[str, Any]:
    return {"schema_version": 1, "updated_at": "", "history": []}


def _default_pattern_doc() -> dict[str, Any]:
    return {"schema_version": 1, "updated_at": "", "patterns": []}


def _default_learning_profile() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "updated_at": "",
        "learning_started_date": datetime.now(tz=KST).strftime("%Y-%m-%d"),
        "learning_days": 0,
        "sample_counts": {
            "live_total": 0,
            "live_completed": 0,
            "live_winners": 0,
            "bootstrap_completed": 0,
            "effective_completed": 0,
            "effective_winners": 0,
        },
        "adaptive_params": {
            "max_upper_wick_delta": 0.0,
            "min_projected_rr_delta": 0.0,
            "weak_regime_min_rr_delta": 0.0,
            "track_a_dry_vol_ratio_delta": 0.0,
            "weak_regime_risk_mult": 1.0,
            "track_risk_mult": {
                "TRACK_A_VCP": 1.0,
                "TRACK_B_PULLBACK": 1.0,
                "TRACK_C_TURNAROUND": 1.0,
                "TRACK_E_SFP": 1.0,
                "TRACK_D": 1.0,
            },
            "track_weights": {
                "TRACK_A_VCP": 1.0,
                "TRACK_B_PULLBACK": 1.0,
                "TRACK_C_TURNAROUND": 1.0,
                "TRACK_E_SFP": 1.0,
                "TRACK_D": 0.9,
            },
            "disabled_tracks": [],
        },
        "last_tuned_completed_count": 0,
        "promoted_track_d_patterns": [],
        "demoted_track_d_until": {},
        "demoted_track_d_since": {},
        "dynamic_dna_formula": {"enabled": False, "sample_count": 0, "missed_count": 0},
        "toxic_patterns": {},
        "learned_guards": {},
        "feature_leaderboard": {},
        "expectancy_metrics": {},
        "walkforward_validation": {},
        "readiness_scorecard": {},
        "autopsy_summary": {"toxic_breakout": 0, "early_entry": 0, "neutral_chop": 0},
        "phase4_policy": {
            "phase4_active": False,
            "activated_date": None,
            "sl_pct_by_track": {},
            "default_sl_pct": None,
            "tp_levels_pct": [10.0, 20.0, 30.0],
            "breakeven_trigger_pct": 10.0,
            "optimal_trailing_callback_pct": None,
            "anti_overfit_check": {},
        },
        "daily_history": [],
        "last_adjustments": [],
        "last_closing_briefing_date": "",
        "last_weekly_report_date": "",
    }


def _deep_merge_defaults(default_obj: dict[str, Any], loaded: dict[str, Any]) -> dict[str, Any]:
    merged = dict(default_obj)
    for k, v in loaded.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_defaults(merged[k], v)
        else:
            merged[k] = v
    return merged


class StorageRepo:
    """스레드 안전한 원자적 JSON 저장소 및 오답노트/쿨다운 조회기."""

    def __init__(self, data_dir: Path | str | None = None):
        self.data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
        self.signals_path = (
            self.data_dir / SIGNALS_LOG_FILE.name if data_dir is not None else SIGNALS_LOG_FILE
        )
        self.top20_path = (
            self.data_dir / TOP20_HISTORY_FILE.name if data_dir is not None else TOP20_HISTORY_FILE
        )
        self.pattern_path = (
            self.data_dir / PATTERN_QUEUE_FILE.name if data_dir is not None else PATTERN_QUEUE_FILE
        )
        self.learning_path = (
            self.data_dir / LEARNING_PROFILE_FILE.name
            if data_dir is not None
            else LEARNING_PROFILE_FILE
        )
        self._lock = threading.RLock()
        self._read_cache: dict[Path, tuple[tuple[int, int, int], dict[str, Any]]] = {}
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _now_kst_str() -> str:
        return datetime.now(tz=KST).strftime("%Y-%m-%d %H:%M:%S KST")

    @staticmethod
    def _file_sig(path: Path) -> tuple[int, int, int] | None:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size, getattr(st, "st_ino", 0))
        except OSError:
            return None

    def _read_json(self, path: Path, default_factory) -> dict[str, Any]:
        with self._lock:
            sig = self._file_sig(path)
            if sig is None:
                self._read_cache.pop(path, None)
                return default_factory()
            cached = self._read_cache.get(path)
            if cached and cached[0] == sig:
                return copy.deepcopy(cached[1])
            try:
                with path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self._read_cache[path] = (sig, data)
                    return copy.deepcopy(data)
            except Exception as exc:
                self._read_cache.pop(path, None)
                logger.error("JSON 손상 감지 (%s): %s", path.name, exc)
                try:
                    if path.exists() and path.stat().st_size > 0:
                        corrupt_path = path.with_suffix(f"{path.suffix}.corrupt.{int(time.time())}")
                        shutil.copy2(path, corrupt_path)
                except Exception:
                    pass
                bak_path = path.with_suffix(path.suffix + ".bak")
                if bak_path.exists():
                    try:
                        with bak_path.open("r", encoding="utf-8") as fb:
                            data = json.load(fb)
                        if isinstance(data, dict):
                            return data
                    except Exception:
                        pass
            return default_factory()

    def _write_json_atomic(
        self,
        path: Path,
        payload: dict[str, Any],
        compact: bool = False,
    ) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(payload)
            payload["updated_at"] = self._now_kst_str()
            self._read_cache.pop(path, None)

            is_ci = os.getenv("GITHUB_ACTIONS", "").lower() == "true"
            if path.exists() and not is_ci:
                bak_path = path.with_suffix(path.suffix + ".bak")
                try:
                    shutil.copy2(path, bak_path)
                except Exception:
                    pass

            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    if compact:
                        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
                    else:
                        json.dump(payload, f, ensure_ascii=False, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                for attempt in range(4):
                    try:
                        os.replace(tmp_path, path)
                        break
                    except PermissionError:
                        if attempt >= 3:
                            raise
                        time.sleep(0.05 * (attempt + 1))
                new_sig = self._file_sig(path)
                if new_sig is not None:
                    self._read_cache[path] = (new_sig, copy.deepcopy(payload))
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except Exception:
                        pass
                raise

    # ── signals_log.json ─────────────────────────────────────────────────
    def load_signals_doc(self) -> dict[str, Any]:
        doc = self._read_json(self.signals_path, _default_signals_doc)
        if not isinstance(doc.get("signals"), list):
            doc["signals"] = []
        return doc

    def save_signals_doc(self, doc: dict[str, Any]) -> None:
        self._write_json_atomic(self.signals_path, doc)

    def get_signals(self) -> list[dict[str, Any]]:
        return list(self.load_signals_doc().get("signals", []))

    def get_active_signals(self) -> list[dict[str, Any]]:
        return [
            s
            for s in self.get_signals()
            if str((s.get("tracking") or {}).get("status", "ACTIVE")).upper() == "ACTIVE"
        ]

    @staticmethod
    def _prune_signals(signals: list[dict[str, Any]], max_signals: int = 1500) -> list[dict[str, Any]]:
        """ACTIVE 시그널은 전량 보존하고, 완료 시그널이 상한을 초과할 때만 오래된 순으로 경량 정리한다."""
        if len(signals) <= max_signals:
            return signals
        active = [
            s for s in signals if str((s.get("tracking") or {}).get("status", "ACTIVE")).upper() == "ACTIVE"
        ]
        completed = [
            s for s in signals if str((s.get("tracking") or {}).get("status", "ACTIVE")).upper() != "ACTIVE"
        ]
        completed.sort(key=lambda s: (str(s.get("signal_date", "")), str(s.get("signal_id", ""))))
        keep_completed = max(0, max_signals - len(active))
        if keep_completed == 0 and completed:
            keep_completed = min(len(completed), 100)
        kept = completed[-keep_completed:] if keep_completed > 0 else []
        merged = kept + active
        merged.sort(key=lambda s: (str(s.get("signal_date", "")), str(s.get("signal_id", ""))))
        return merged

    def upsert_signal(self, signal_record: dict[str, Any]) -> bool:
        """동일 signal_id 존재 시 갱신, 신규면 추가. 신규 추가 시 True 반환."""
        sig_id = str(signal_record.get("signal_id") or "").strip()
        if not sig_id:
            raise ValueError("signal_record requires non-empty signal_id")

        with self._lock:
            doc = self.load_signals_doc()
            signals = doc["signals"]
            for idx, item in enumerate(signals):
                if item.get("signal_id") == sig_id:
                    signals[idx] = signal_record
                    doc["signals"] = self._prune_signals(signals)
                    self.save_signals_doc(doc)
                    return False
            signals.append(signal_record)
            doc["signals"] = self._prune_signals(signals)
            self.save_signals_doc(doc)
            return True

    def is_in_cooldown(
        self,
        code: str,
        target_date: str,
        trading_dates: list[str] | None = None,
        cooldown_days: int = 5,
        signals_cache: list[dict[str, Any]] | None = None,
        exclude_bootstrap: bool = True,
    ) -> tuple[bool, str]:
        """동일 종목이 최근 cooldown_days 거래일 이내 이미 포착되었는지 확인."""
        norm_code = str(code).zfill(6)
        signals = signals_cache if signals_cache is not None else self.get_signals()
        same_code = [
            s
            for s in signals
            if str(s.get("code", "")).zfill(6) == norm_code
            and (not exclude_bootstrap or str(s.get("origin") or "LIVE").upper() != "BOOTSTRAP")
        ]
        if not same_code:
            return False, ""

        latest = max(same_code, key=lambda s: str(s.get("signal_date", "")))
        prev_date = str(latest.get("signal_date", ""))
        if not prev_date:
            return False, ""

        if prev_date == target_date:
            return True, f"당일 이미 포착({latest.get('signal_id')})"

        if trading_dates and prev_date in trading_dates and target_date in trading_dates:
            diff_bars = trading_dates.index(target_date) - trading_dates.index(prev_date)
            if 0 <= diff_bars < cooldown_days:
                return (
                    True,
                    f"{cooldown_days}거래일 쿨다운 ({prev_date} 포착, {diff_bars}거래일 경과)",
                )
            return False, ""

        # 거래일 캘린더에 이전 날짜가 없거나 5거래일 이상 이전인 경우 달력 기준 보수 확인
        try:
            d_prev = datetime.strptime(prev_date, "%Y-%m-%d").date()
            d_curr = datetime.strptime(target_date, "%Y-%m-%d").date()
            if d_curr >= d_prev and trading_dates:
                between = [d for d in trading_dates if prev_date < d <= target_date]
                if len(between) < cooldown_days:
                    return (
                        True,
                        f"{cooldown_days}거래일 쿨다운 ({prev_date} 포착, {len(between)}거래일 경과)",
                    )
                return False, ""
            cal_diff = (d_curr - d_prev).days
            if 0 <= cal_diff < cooldown_days:
                return True, f"쿨다운 ({prev_date} 포착, {cal_diff}일 경과)"
        except ValueError:
            pass

        return False, ""

    def get_recent_signals_by_trading_days(
        self,
        target_date: str,
        trading_dates: list[str],
        lookback_days: int = 7,
    ) -> list[dict[str, Any]]:
        """target_date 포함 직전 lookback_days 거래일 내 포착된 시그널 목록 반환."""
        valid_dates = [d for d in trading_dates if d <= target_date]
        window = set(valid_dates[-lookback_days:]) if valid_dates else {target_date}
        return [s for s in self.get_signals() if str(s.get("signal_date", "")) in window]

    # ── top20_history.json ───────────────────────────────────────────────
    def load_top20_doc(self) -> dict[str, Any]:
        doc = self._read_json(self.top20_path, _default_top20_doc)
        if not isinstance(doc.get("history"), list):
            doc["history"] = []
        return doc

    def upsert_top20_day(self, day_record: dict[str, Any]) -> None:
        target_date = str(day_record.get("date") or "").strip()
        if not target_date:
            raise ValueError("top20 day_record requires non-empty date")
        with self._lock:
            doc = self.load_top20_doc()
            hist = doc["history"]
            for idx, item in enumerate(hist):
                if item.get("date") == target_date:
                    hist[idx] = day_record
                    self._write_json_atomic(self.top20_path, doc, compact=True)
                    return
            hist.append(day_record)
            hist.sort(key=lambda x: str(x.get("date", "")))
            # 최근 90거래일 보관 (컴팩트 JSON 저장으로 저장소 용량 절감)
            if len(hist) > 90:
                doc["history"] = hist[-90:]
            self._write_json_atomic(self.top20_path, doc, compact=True)

    # ── pattern_queue.json ───────────────────────────────────────────────
    def load_pattern_doc(self) -> dict[str, Any]:
        doc = self._read_json(self.pattern_path, _default_pattern_doc)
        if not isinstance(doc.get("patterns"), list):
            doc["patterns"] = []
        return doc

    def append_pattern_entries(self, entries: list[dict[str, Any]]) -> int:
        """(date, code) 중복 없이 신규 패턴 후보 누적. 추가 건수 반환."""
        if not entries:
            return 0
        added = 0
        with self._lock:
            doc = self.load_pattern_doc()
            patterns = doc["patterns"]
            existing = {(p.get("date"), p.get("code")): idx for idx, p in enumerate(patterns)}
            for entry in entries:
                key = (entry.get("date"), entry.get("code"))
                if key in existing:
                    patterns[existing[key]] = entry
                else:
                    patterns.append(entry)
                    existing[key] = len(patterns) - 1
                    added += 1
            patterns.sort(key=lambda x: (str(x.get("date", "")), str(x.get("code", ""))))
            if len(patterns) > 600:
                doc["patterns"] = patterns[-600:]
            self._write_json_atomic(self.pattern_path, doc, compact=True)
        return added

    # ── learning_profile.json ────────────────────────────────────────────
    def load_learning_profile(self) -> dict[str, Any]:
        loaded = self._read_json(self.learning_path, _default_learning_profile)
        merged = _deep_merge_defaults(_default_learning_profile(), loaded)
        merged["adaptive_params"] = resolve_adaptive_params(merged.get("adaptive_params"))
        return merged

    def save_learning_profile(self, profile: dict[str, Any]) -> None:
        sanitized = strip_secret_adaptive_params_for_disk(profile)
        self._write_json_atomic(self.learning_path, sanitized)


repo = StorageRepo()
