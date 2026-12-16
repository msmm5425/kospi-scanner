from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from config.settings import KST, sanitize_public_log, settings
from .base import MarketDataProvider, is_eligible_common_stock
from .naver_fallback import (
    fetch_kind_sector_map,
    fetch_naver_fchart_ohlcv,
    fetch_naver_index_ohlcv,
    fetch_naver_investor_supply,
    fetch_naver_kospi_universe,
    fetch_naver_market_universe,
    fetch_naver_top_gainers,
)

try:
    import FinanceDataReader as fdr
except ImportError:  # pragma: no cover
    fdr = None

logger = logging.getLogger(__name__)


def _safe_num(val: Any, default: float = 0.0) -> float:
    """문자열·공백·결측값이 섞인 KIS 수치 필드를 안전하게 float로 변환한다."""
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val) if pd.notna(val) else default
    txt = str(val).replace(",", "").strip()
    if not txt or txt in {"-", "N/A", "nan", "NaN", "None"}:
        return default
    try:
        return float(txt)
    except ValueError:
        return default


def _default_token_cache_file() -> Path:
    override = os.getenv("KIS_TOKEN_CACHE_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    try:
        return Path.home() / ".cache" / "kospi_scanner" / "kis_token.json"
    except Exception:
        return Path(tempfile.gettempdir()) / "kospi_scanner_kis_token.json"


def _derive_cache_keys(app_key: str, app_secret: str) -> tuple[bytes, bytes]:
    master = hashlib.sha256(f"kis-tok-v2:{app_key}:{app_secret}".encode("utf-8")).digest()
    enc_key = hashlib.sha256(b"enc:" + master).digest()
    mac_key = hashlib.sha256(b"mac:" + master).digest()
    return enc_key, mac_key


def _derive_legacy_v1_key(app_key: str, app_secret: str) -> bytes:
    seed = f"kis-tok-v1:{app_key}:{app_secret}".encode("utf-8")
    return hashlib.sha256(seed).digest()


def _keystream(key: bytes, salt: bytes, length: int) -> bytes:
    blocks: list[bytes] = []
    counter = 0
    total = 0
    while total < length:
        blocks.append(hashlib.sha256(key + salt + counter.to_bytes(4, "big")).digest())
        counter += 1
        total += 32
    return b"".join(blocks)[:length]


def _encrypt_token_record(record: dict[str, Any], app_key: str, app_secret: str) -> str:
    raw = json.dumps(record, ensure_ascii=False).encode("utf-8")
    if not app_secret:
        return raw.decode("utf-8")
    enc_key, mac_key = _derive_cache_keys(app_key, app_secret)
    salt = os.urandom(16)
    stream = _keystream(enc_key, salt, len(raw))
    ct = bytes(a ^ b for a, b in zip(raw, stream))
    mac = hmac.new(mac_key, b"v2:" + salt + ct, hashlib.sha256).hexdigest()
    return json.dumps(
        {
            "v": 2,
            "enc": True,
            "salt": salt.hex(),
            "ct": base64.b64encode(ct).decode("ascii"),
            "mac": mac,
        }
    )


def _decrypt_token_record(text: str, app_key: str, app_secret: str) -> dict[str, Any] | None:
    try:
        data = json.loads(text)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if not data.get("enc"):
        # 시크릿이 설정된 환경에서는 평문 다운그레이드 캐시 거부
        return None if app_secret else data
    if not app_secret:
        return None
    try:
        ver = int(data.get("v") or 1)
        salt = bytes.fromhex(str(data["salt"]))
        ct = base64.b64decode(str(data["ct"]))
        if ver >= 2:
            enc_key, mac_key = _derive_cache_keys(app_key, app_secret)
            expected_mac = hmac.new(mac_key, b"v2:" + salt + ct, hashlib.sha256).hexdigest()
        else:
            enc_key = _derive_legacy_v1_key(app_key, app_secret)
            expected_mac = hmac.new(enc_key, salt + ct, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_mac, str(data.get("mac") or "")):
            return None
        stream = _keystream(enc_key, salt, len(ct))
        plain = bytes(a ^ b for a, b in zip(ct, stream))
        parsed = json.loads(plain.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


class KISProvider(MarketDataProvider):
    """[연동 완료] 한국투자증권 KIS Developers REST API 어댑터 (GitHub Actions 호환)."""

    provider_name = "kis"

    def __init__(self, as_of_date: str | None = None):
        self.as_of_date = as_of_date
        self.app_key = settings.kis_app_key
        self.app_secret = settings.kis_app_secret
        default_base = (
            "https://openapivts.koreainvestment.com:29443"
            if settings.kis_is_paper
            else "https://openapi.koreainvestment.com:9443"
        )
        self.base_url = (settings.kis_api_base_url or default_base).rstrip("/")
        if settings.kis_is_paper and "openapi.koreainvestment.com" in self.base_url:
            self.base_url = "https://openapivts.koreainvestment.com:29443"
        self._lock = threading.RLock()
        self._local = threading.local()
        self._override_session: Any = None
        self._last_req_ts = 0.0
        self._min_interval_sec = 0.13  # KIS 실전 앱키 EGW00201 방지 균형 간격 (~7.5 req/s)
        self._token: str = ""
        self._token_expire_ts: float = 0.0
        self._token_issued_date_kst: str = ""
        self._invalid_env_tokens: set[str] = set()
        self._token_cache_file = _default_token_cache_file()
        self._legacy_token_cache_file = Path(tempfile.gettempdir()) / "kospi_scanner_kis_token.json"
        self._universe_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._marcap_map_cache: dict[str, int] = {}
        self._market_map_cache: dict[str, str] = {}
        self._holiday_cache: dict[str, bool] = {}
        self._sector_map_cache: dict[str, str] | None = None

    def clear_runtime_caches(self) -> None:
        """세션 전환 또는 장기 루프 갱신 시 시세 스냅샷 캐시를 초기화한다."""
        with self._lock:
            self._universe_cache.clear()

    @property
    def _session(self) -> requests.Session:
        if self._override_session is not None:
            return self._override_session
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            if hasattr(sess, "mount"):
                adapter = HTTPAdapter(pool_connections=10, pool_maxsize=10)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
            self._local.session = sess
        return sess

    @_session.setter
    def _session(self, val: Any) -> None:
        self._override_session = val

    def _reset_thread_session(self) -> None:
        """Keep-Alive 끊김 등 네트워크 예외 발생 시 스레드 로컬 HTTP 세션을 닫고 초기화한다."""
        if self._override_session is not None:
            return
        sess = getattr(self._local, "session", None)
        if sess is not None:
            try:
                sess.close()
            except Exception:
                pass
            self._local.session = None

    def _require_credentials(self) -> None:
        if not self.app_key or not self.app_secret:
            raise RuntimeError(
                "KIS API 키(KIS_APP_KEY / KIS_APP_SECRET)가 설정되지 않았습니다. "
                ".env 또는 GitHub Secrets를 확인하세요."
            )

    def _throttle(self) -> None:
        with self._lock:
            elapsed = time.time() - self._last_req_ts
            if elapsed < self._min_interval_sec:
                time.sleep(self._min_interval_sec - elapsed)
            self._last_req_ts = time.time()

    def _load_cached_token_record(self) -> dict[str, Any] | None:
        candidates = [self._token_cache_file]
        if self._legacy_token_cache_file != self._token_cache_file:
            candidates.append(self._legacy_token_cache_file)
        for path in candidates:
            if not path.exists():
                continue
            try:
                cached = _decrypt_token_record(
                    path.read_text(encoding="utf-8"),
                    self.app_key,
                    self.app_secret,
                )
                if not cached:
                    continue
                if (
                    cached.get("base_url") == self.base_url
                    and cached.get("app_key_prefix") == self.app_key[:8]
                    and cached.get("access_token")
                ):
                    return cached
            except Exception:
                continue
        return None

    def _save_cached_token_record(self, record: dict[str, Any]) -> None:
        serialized = _encrypt_token_record(record, self.app_key, self.app_secret)
        path = self._token_cache_file
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".kis_tok.", suffix=".tmp", dir=str(path.parent))
            tmp_path = Path(tmp_name)
            try:
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(serialized)
                    f.flush()
                os.replace(tmp_path, path)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except Exception:
                        pass
        except Exception:
            pass

    def ensure_daily_token(
        self,
        min_ttl_sec: float = 120.0,
        force_refresh: bool = False,
        retry_delay_sec: float = 0.0,
    ) -> dict[str, Any]:
        """1일 1회 발급 원칙에 따라 기존 유효 토큰을 최대한 재사용하고 필요 시에만 발급한다."""
        self._require_credentials()
        now = time.time()
        today_kst = datetime.now(tz=KST).strftime("%Y-%m-%d")

        with self._lock:
            if not force_refresh and self._token:
                rem = self._token_expire_ts - now
                if rem > min_ttl_sec:
                    return {
                        "access_token": self._token,
                        "source": "memory",
                        "remaining_sec": rem,
                        "issued_date_kst": self._token_issued_date_kst,
                    }

            env_tok = os.getenv("KIS_ACCESS_TOKEN", "").strip()
            if env_tok and not force_refresh and env_tok not in self._invalid_env_tokens:
                return {
                    "access_token": env_tok,
                    "source": "env",
                    "remaining_sec": 86400.0,
                    "issued_date_kst": today_kst,
                }
            if force_refresh and env_tok:
                self._invalid_env_tokens.add(env_tok)

            if not force_refresh:
                cached = self._load_cached_token_record()
                if cached:
                    exp_ts = float(cached.get("expire_ts", 0.0))
                    rem = exp_ts - now
                    issued_dt = str(cached.get("issued_date_kst") or "")
                    if rem > min_ttl_sec:
                        self._token = str(cached["access_token"])
                        self._token_expire_ts = exp_ts
                        self._token_issued_date_kst = issued_dt or today_kst
                        return {
                            "access_token": self._token,
                            "source": "cache",
                            "remaining_sec": rem,
                            "issued_date_kst": self._token_issued_date_kst,
                        }

            # 토큰 재발급 (1분당 1회 제한 EGW00133 방어 포함)
            data: dict[str, Any] = {}
            for attempt in range(2):
                resp = self._session.post(
                    f"{self.base_url}/oauth2/tokenP",
                    json={
                        "grant_type": "client_credentials",
                        "appkey": self.app_key,
                        "appsecret": self.app_secret,
                    },
                    timeout=10.0,
                )
                if resp.status_code == 200:
                    data = resp.json() or {}
                    break
                err_payload: dict[str, Any] = {}
                try:
                    err_payload = resp.json() or {}
                except Exception:
                    pass
                err_cd = str(err_payload.get("error_code") or "")
                if err_cd == "EGW00133" and retry_delay_sec > 0 and attempt == 0:
                    logger.warning("KIS 토큰 발급 1분 제한(EGW00133) 감지 — %.0f초 대기 후 1회 재시도", retry_delay_sec)
                    time.sleep(retry_delay_sec)
                    continue
                if err_payload:
                    raise RuntimeError(
                        f"KIS 토큰 발급 실패 (HTTP {resp.status_code}): "
                        f"{err_cd} {err_payload.get('error_description', '')}"
                    )
                resp.raise_for_status()

            token = str(data.get("access_token") or "")
            expires_in = float(data.get("expires_in") or 86400)
            if not token:
                raise RuntimeError(f"KIS 토큰 발급 실패: {sanitize_public_log(data)}")

            now_done = time.time()
            self._token = token
            self._token_expire_ts = now_done + expires_in
            self._token_issued_date_kst = datetime.now(tz=KST).strftime("%Y-%m-%d")
            record = {
                "base_url": self.base_url,
                "app_key_prefix": self.app_key[:8],
                "access_token": self._token,
                "expire_ts": self._token_expire_ts,
                "issued_at_ts": now_done,
                "issued_date_kst": self._token_issued_date_kst,
            }
            self._save_cached_token_record(record)
            return {
                "access_token": self._token,
                "source": "issued",
                "remaining_sec": expires_in,
                "issued_date_kst": self._token_issued_date_kst,
            }

    def _ensure_token(self, force_refresh: bool = False) -> str:
        return str(self.ensure_daily_token(min_ttl_sec=120.0, force_refresh=force_refresh)["access_token"])

    def _request_get(
        self,
        path: str,
        tr_id: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        token = self._ensure_token()
        headers = {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {token}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": tr_id,
            "custtype": "P",
        }
        url = f"{self.base_url}{path}"
        refreshed_once = False
        max_attempts = 6
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            self._throttle()
            try:
                resp = self._session.get(url, headers=headers, params=params, timeout=12.0)
            except requests.RequestException as exc:
                last_exc = exc
                self._reset_thread_session()
                if attempt < max_attempts - 1:
                    time.sleep(0.45 * (attempt + 1))
                    continue
                raise RuntimeError(f"KIS API 네트워크 오류 ({path}, {tr_id}): {sanitize_public_log(exc)}") from exc

            payload: dict[str, Any] | None = None
            if resp.status_code in {200, 401, 403, 429, 500}:
                try:
                    parsed = resp.json()
                    if isinstance(parsed, dict):
                        payload = parsed
                except ValueError as exc:
                    if resp.status_code == 200:
                        last_exc = exc
                        if attempt < max_attempts - 1:
                            time.sleep(0.45 * (attempt + 1))
                            continue
                        raise RuntimeError(f"KIS API JSON 파싱 실패 ({path}, {tr_id})") from exc

            if resp.status_code == 200 and payload is not None and str(payload.get("rt_cd")) == "0":
                return payload

            msg_cd = str((payload or {}).get("msg_cd") or (payload or {}).get("error_code") or "")
            # 초당 거래건수 초과 재시도 + 전체 워커 동조 백오프 (HTTP 200/429/500 모두 대응)
            if msg_cd == "EGW00201" and attempt < max_attempts - 1:
                backoff = 0.55 * (attempt + 1)
                with self._lock:
                    self._min_interval_sec = min(0.28, self._min_interval_sec + 0.03)
                    self._last_req_ts = max(self._last_req_ts, time.time() + min(0.6, backoff * 0.4))
                time.sleep(backoff)
                continue
            # 토큰 만료 코드 재시도 (HTTP 200/401/500 모두 대응, 이중 잠금 검사로 스탬피드 방지)
            if msg_cd in {"EGW00123", "EGW00121"} and not refreshed_once and attempt < max_attempts - 1:
                refreshed_once = True
                failed_tok = str(headers.get("authorization") or "").replace("Bearer ", "").strip()
                with self._lock:
                    if not self._token or self._token == failed_tok:
                        self._token = ""
                        self._token_expire_ts = 0.0
                        new_tok = self._ensure_token(force_refresh=True)
                    else:
                        new_tok = self._token
                headers["authorization"] = f"Bearer {new_tok}"
                continue

            if resp.status_code == 200 and payload is not None:
                raise RuntimeError(
                    f"KIS API 오류 ({tr_id}): {payload.get('msg_cd')} {payload.get('msg1')}"
                )
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts - 1:
                if resp.status_code == 429:
                    with self._lock:
                        self._min_interval_sec = min(0.28, self._min_interval_sec + 0.03)
                        self._last_req_ts = max(self._last_req_ts, time.time() + 0.35)
                else:
                    self._reset_thread_session()
                time.sleep(0.45 * (attempt + 1))
                continue
            resp.raise_for_status()
        raise RuntimeError(f"KIS API 요청 실패 ({path}, {tr_id}): {last_exc or 'max retries exceeded'}")

    def get_universe(
        self,
        min_cap: int | None = None,
        max_cap: int | None = None,
    ) -> list[dict[str, Any]]:
        self._require_credentials()
        include_kq = settings.include_kosdaq
        cache_key = f"{min_cap}_{max_cap}_{int(include_kq)}"
        now_mono = time.monotonic()
        with self._lock:
            cached = self._universe_cache.get(cache_key)
            if cached and (now_mono - cached[0]) < 90.0:
                return list(cached[1])

        markets = ("KOSPI", "KOSDAQ") if include_kq else ("KOSPI",)
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()

        for mkt in markets:
            lo_cap = (
                (settings.kosdaq_min_marcap_krw if mkt == "KOSDAQ" else settings.min_marcap_krw)
                if min_cap is None
                else int(min_cap)
            )
            hi_cap = (
                (settings.kosdaq_max_marcap_krw if mkt == "KOSDAQ" else settings.max_marcap_krw)
                if max_cap is None
                else int(max_cap)
            )
            rows = fetch_naver_market_universe(
                market=mkt,
                min_cap=lo_cap,
                max_cap=hi_cap,
                session=self._session,
            )
            if not rows and fdr is not None:
                try:
                    listing = fdr.StockListing(mkt)
                    if listing is not None and not listing.empty:
                        for _, row in listing.iterrows():
                            code = str(row.get("Code") or row.get("Symbol") or "").zfill(6)
                            name = str(row.get("Name") or "").strip()
                            if not is_eligible_common_stock(code, name):
                                continue
                            marcap = float(pd.to_numeric(row.get("Marcap", 0), errors="coerce") or 0)
                            if not (lo_cap <= marcap <= hi_cap):
                                continue
                            close_p = float(pd.to_numeric(row.get("Close", 0), errors="coerce") or 0)
                            vol = float(pd.to_numeric(row.get("Volume", 0), errors="coerce") or 0)
                            tval = float(pd.to_numeric(row.get("Amount", 0), errors="coerce") or 0)
                            if tval <= 0 and close_p > 0 and vol > 0:
                                tval = close_p * vol
                            chg = float(pd.to_numeric(row.get("ChagesRatio", 0), errors="coerce") or 0)
                            rows.append(
                                {
                                    "code": code,
                                    "name": name,
                                    "market": mkt,
                                    "marcap": int(marcap),
                                    "trading_val": tval,
                                    "price": close_p,
                                    "chg_pct": chg,
                                }
                            )
                except Exception as e:
                    logger.warning("FDR StockListing(%s) fallback failed: %s", mkt, e)

            for item in rows:
                c = str(item["code"]).zfill(6)
                if c in seen:
                    continue
                seen.add(c)
                item_copy = dict(item)
                item_copy.setdefault("market", mkt)
                merged.append(item_copy)

        merged.sort(key=lambda x: x["trading_val"], reverse=True)
        with self._lock:
            if merged:
                self._universe_cache[cache_key] = (time.monotonic(), merged)
            for item in merged:
                self._marcap_map_cache[item["code"]] = item["marcap"]
                self._market_map_cache[item["code"]] = str(item.get("market") or "KOSPI")
        return list(merged)

    def get_safety_status(self, code: str) -> dict[str, Any]:
        norm_code = str(code).zfill(6)
        payload = self._request_get(
            "/uapi/domestic-stock/v1/quotations/inquire-price",
            "FHKST01010100",
            {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": norm_code},
        )
        out = payload.get("output") or {}
        price = _safe_num(out.get("stck_prpr"))
        open_p = _safe_num(out.get("stck_oprc"))
        high_p = _safe_num(out.get("stck_hgpr"))
        low_p = _safe_num(out.get("stck_lwpr"))
        chg_pct = _safe_num(out.get("prdy_ctrt"))
        vol = _safe_num(out.get("acml_vol"))
        trading_val = _safe_num(out.get("acml_tr_pbmn"))
        raw_cttr = out.get("tday_rltv") if out.get("tday_rltv") not in (None, "") else out.get("cttr")
        exec_strength = _safe_num(raw_cttr, default=0.0) if raw_cttr not in (None, "") else None
        if exec_strength is not None and exec_strength <= 0.0:
            exec_strength = None
        raw_pgtr = out.get("pgtr_ntby_qty")
        program_net_qty = int(round(_safe_num(raw_pgtr))) if raw_pgtr not in (None, "") else None
        raw_frgn = out.get("frgn_ntby_qty")
        frgn_intraday_qty = int(round(_safe_num(raw_frgn))) if raw_frgn not in (None, "") else None

        reasons: list[str] = []
        if str(out.get("mang_issu_cls_code", "N")).upper() == "Y" or str(out.get("mang_issu_yn", "N")).upper() == "Y":
            reasons.append("관리종목")
        if str(out.get("temp_stop_yn", "N")).upper() == "Y" or str(out.get("trht_yn", "N")).upper() == "Y":
            reasons.append("거래정지")
        if str(out.get("sltr_yn", "N")).upper() == "Y":
            reasons.append("정리매매")
        if str(out.get("short_over_yn", "N")).upper() == "Y":
            reasons.append("단기과열")
        if str(out.get("invt_caful_yn", "N")).upper() == "Y":
            reasons.append("투자유의환기")
        warn_cd = str(out.get("mrkt_warn_cls_code") or "00")
        warn_map = {"01": "투자주의", "02": "투자경고", "03": "투자위험"}
        if warn_cd in warn_map:
            reasons.append(warn_map[warn_cd])
        stat_cd = str(out.get("iscd_stat_cls_code") or "").strip()
        stat_map = {
            "51": "관리종목",
            "52": "투자위험",
            "53": "투자경고",
            "54": "투자주의",
            "58": "거래정지",
            "59": "단기과열",
        }
        if stat_cd in stat_map and stat_map[stat_cd] not in reasons:
            reasons.append(stat_map[stat_cd])

        return {
            "is_safe": len(reasons) == 0 and price > 0,
            "reject_reason": ", ".join(reasons) if reasons else ("" if price > 0 else "시세 없음"),
            "price": price,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "volume": vol,
            "chg_pct": chg_pct,
            "trading_val": trading_val,
            "exec_strength": exec_strength,
            "program_net_qty": program_net_qty,
            "frgn_intraday_qty": frgn_intraday_qty,
        }

    def get_execution_strength(self, code: str) -> float | None:
        """KIS 주식현재가 체결(FHKST01010300, inquire-ccnl)에서 최신 당일 체결강도(tday_rltv, %) 조회."""
        today_kst = datetime.now(tz=KST).strftime("%Y-%m-%d")
        if self.as_of_date and str(self.as_of_date)[:10] != today_kst:
            return None
        norm_code = str(code).zfill(6)
        try:
            payload = self._request_get(
                "/uapi/domestic-stock/v1/quotations/inquire-ccnl",
                "FHKST01010300",
                {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": norm_code},
            )
        except Exception as exc:
            logger.debug("KIS %s 체결강도(FHKST01010300) 조회 실패: %s", norm_code, sanitize_public_log(exc))
            return None
        out = payload.get("output")
        first: dict[str, Any] = {}
        if isinstance(out, list) and out and isinstance(out[0], dict):
            first = out[0]
        elif isinstance(out, dict):
            first = out
        raw = first.get("tday_rltv") if first.get("tday_rltv") not in (None, "") else first.get("cttr")
        if raw in (None, ""):
            return None
        val = _safe_num(raw, default=0.0)
        return round(val, 2) if val > 0.0 else None

    def get_daily_ohlcv(
        self,
        code: str,
        bars: int = 150,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        norm_code = str(code).zfill(6)
        eff_end = (end_date or self.as_of_date or datetime.now(tz=KST).strftime("%Y-%m-%d")).replace("-", "")
        end_dt = datetime.strptime(eff_end, "%Y%m%d").date()

        all_rows: list[dict[str, Any]] = []
        cursor_end = end_dt
        prev_oldest = ""
        # KIS inquire-daily-itemchartprice는 1회 최대 100건 반환 -> 분할 역추적
        try:
            for _ in range(4):
                cursor_start = cursor_end - timedelta(days=195)
                payload = self._request_get(
                    "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice",
                    "FHKST03010100",
                    {
                        "FID_COND_MRKT_DIV_CODE": "J",
                        "FID_INPUT_ISCD": norm_code,
                        "FID_INPUT_DATE_1": cursor_start.strftime("%Y%m%d"),
                        "FID_INPUT_DATE_2": cursor_end.strftime("%Y%m%d"),
                        "FID_PERIOD_DIV_CODE": "D",
                        "FID_ORG_ADJ_PRC": "0",  # 수정주가
                    },
                )
                chunk = payload.get("output2") or []
                if not chunk:
                    break
                all_rows.extend(chunk)
                oldest = min(
                    (
                        str(r.get("stck_bsop_date") or "").strip()
                        for r in chunk
                        if str(r.get("stck_bsop_date") or "").strip()
                    ),
                    default="",
                )
                if not oldest or oldest == prev_oldest or len(oldest) != 8 or not oldest.isdigit() or len(all_rows) >= bars:
                    break
                prev_oldest = oldest
                cursor_end = datetime.strptime(oldest, "%Y%m%d").date() - timedelta(days=1)
        except Exception as e:
            logger.warning("KIS %s 일봉(FHKST03010100) 조회 실패 — Naver fchart 폴백 시도: %s", norm_code, sanitize_public_log(e))
            fb_df = fetch_naver_fchart_ohlcv(
                norm_code,
                bars=bars,
                end_date=end_date or self.as_of_date,
                session=self._session,
            )
            if not fb_df.empty or not all_rows:
                return fb_df

        cols = ["date", "open", "high", "low", "close", "volume", "amount"]
        if not all_rows:
            return pd.DataFrame(columns=cols)

        records = []
        for r in all_rows:
            dt = str(r.get("stck_bsop_date") or "").strip()
            if len(dt) != 8 or not dt.isdigit():
                continue
            close_p = _safe_num(r.get("stck_clpr"))
            if close_p <= 0:
                continue
            records.append(
                {
                    "date": f"{dt[:4]}-{dt[4:6]}-{dt[6:8]}",
                    "open": _safe_num(r.get("stck_oprc")) or close_p,
                    "high": _safe_num(r.get("stck_hgpr")) or close_p,
                    "low": _safe_num(r.get("stck_lwpr")) or close_p,
                    "close": close_p,
                    "volume": _safe_num(r.get("acml_vol")),
                    "amount": _safe_num(r.get("acml_tr_pbmn")),
                }
            )
        if not records:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(records)
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        return df.tail(bars).reset_index(drop=True)

    def get_investor_supply(
        self,
        code: str,
        days: int = 5,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        norm_code = str(code).zfill(6)
        try:
            payload = self._request_get(
                "/uapi/domestic-stock/v1/quotations/inquire-investor",
                "FHKST01010900",
                {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": norm_code},
            )
        except Exception as e:
            logger.warning("KIS %s 수급(FHKST01010900) 조회 실패 — Naver 폴백 시도: %s", norm_code, sanitize_public_log(e))
            fb = fetch_naver_investor_supply(
                norm_code,
                days=days,
                end_date=end_date or self.as_of_date,
                session=self._session,
            )
            if fb is not None:
                return fb
            return {
                "frgn_today": 0,
                "orgn_today": 0,
                "frgn_3d": 0,
                "orgn_3d": 0,
                "total_5d": 0,
                "pos_days_5d": 0,
                "intraday_pending": True,
                "orgn_series": [],
            }
        rows = payload.get("output") or []
        eff_end = (end_date or self.as_of_date or "")[:10].replace("-", "")
        filtered = []
        intraday_pending = False
        latest_row_dt = max((str(r.get("stck_bsop_date") or "").strip() for r in rows if str(r.get("stck_bsop_date") or "").strip()), default="")
        for r in rows:
            dt = str(r.get("stck_bsop_date") or "").strip()
            if len(dt) != 8 or not dt.isdigit():
                continue
            if eff_end and dt > eff_end:
                continue
            raw_f = str(r.get("frgn_ntby_qty") or "").strip()
            raw_o = str(r.get("orgn_ntby_qty") or "").strip()
            # 장중 당일(최신/대상일) 행만 intraday_pending으로 표기 (과거 휴장/공백 행 오염 방지)
            if raw_f == "" and raw_o == "":
                if (eff_end and dt == eff_end) or (not eff_end and dt == latest_row_dt):
                    intraday_pending = True
                continue
            filtered.append(
                {
                    "date": dt,
                    "frgn": int(round(_safe_num(raw_f))),
                    "orgn": int(round(_safe_num(raw_o))),
                }
            )
        filtered.sort(key=lambda x: x["date"])
        recent = filtered[-max(days, 5) :]
        if not recent:
            if eff_end:
                fb = fetch_naver_investor_supply(norm_code, days=days, end_date=end_date or self.as_of_date, session=self._session)
                if fb is not None:
                    return fb
            return {
                "frgn_today": 0,
                "orgn_today": 0,
                "frgn_3d": 0,
                "orgn_3d": 0,
                "total_5d": 0,
                "pos_days_5d": 0,
                "intraday_pending": True,
                "orgn_series": [],
            }

        w3 = recent[-3:]
        return {
            "frgn_today": 0 if intraday_pending else recent[-1]["frgn"],
            "orgn_today": 0 if intraday_pending else recent[-1]["orgn"],
            "frgn_3d": sum(r["frgn"] for r in w3),
            "orgn_3d": sum(r["orgn"] for r in w3),
            "total_5d": sum(r["frgn"] + r["orgn"] for r in recent),
            "pos_days_5d": sum(1 for r in recent if (r["frgn"] + r["orgn"]) > 0),
            "intraday_pending": intraday_pending,
            "orgn_series": [r["orgn"] for r in recent],
        }

    def get_index_ohlcv(
        self,
        bars: int = 100,
        end_date: str | None = None,
        market: str = "KOSPI",
    ) -> pd.DataFrame:
        self._require_credentials()
        mkt = str(market or "KOSPI").upper()
        index_iscd = "1001" if mkt == "KOSDAQ" else "0001"
        eff_end = (end_date or self.as_of_date or datetime.now(tz=KST).strftime("%Y-%m-%d")).replace("-", "")
        end_dt = datetime.strptime(eff_end, "%Y%m%d").date()

        all_rows: list[dict[str, Any]] = []
        cursor_end = end_dt
        prev_oldest = ""
        try:
            for _ in range(4):
                cursor_start = cursor_end - timedelta(days=140)
                payload = self._request_get(
                    "/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice",
                    "FHKUP03500100",
                    {
                        "FID_COND_MRKT_DIV_CODE": "U",
                        "FID_INPUT_ISCD": index_iscd,
                        "FID_INPUT_DATE_1": cursor_start.strftime("%Y%m%d"),
                        "FID_INPUT_DATE_2": cursor_end.strftime("%Y%m%d"),
                        "FID_PERIOD_DIV_CODE": "D",
                    },
                )
                chunk = payload.get("output2") or []
                if not chunk:
                    break
                all_rows.extend(chunk)
                oldest = min(
                    (
                        str(r.get("stck_bsop_date") or "").strip()
                        for r in chunk
                        if str(r.get("stck_bsop_date") or "").strip()
                    ),
                    default="",
                )
                if not oldest or oldest == prev_oldest or len(oldest) != 8 or not oldest.isdigit() or len(all_rows) >= (bars + 5):
                    break
                prev_oldest = oldest
                cursor_end = datetime.strptime(oldest, "%Y%m%d").date() - timedelta(days=1)
        except Exception as e:
            logger.warning("KIS %s 지수 일봉 조회 실패 — Naver fchart 폴백 시도: %s", mkt, e)

        records = []
        for r in all_rows:
            dt = str(r.get("stck_bsop_date") or "").strip()
            cl = _safe_num(r.get("bstp_nmix_prpr"))
            if len(dt) != 8 or not dt.isdigit() or cl <= 0:
                continue
            records.append(
                {
                    "date": f"{dt[:4]}-{dt[4:6]}-{dt[6:8]}",
                    "close": cl,
                }
            )
        if not records:
            return fetch_naver_index_ohlcv(
                bars=bars,
                end_date=end_date or self.as_of_date,
                session=self._session,
                market=mkt,
            )
        df = pd.DataFrame(records).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        df["chg_pct"] = (df["close"].pct_change().fillna(0.0) * 100.0).round(2)
        return df.tail(bars).reset_index(drop=True)

    def get_top_gainers(
        self,
        top_n: int = 20,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        if end_date or self.as_of_date:
            raise NotImplementedError("KIS 실시간 등락률 랭킹은 과거 날짜 역조회를 지원하지 않습니다. --provider pykrx를 사용하세요.")

        targets = (("0001", "KOSPI"), ("1001", "KOSDAQ")) if settings.include_kosdaq else (("0001", "KOSPI"),)
        out: list[dict[str, Any]] = []
        seen: set[str] = set()

        for iscd, mkt in targets:
            mkt_raw_ok = False
            try:
                payload = self._request_get(
                    "/uapi/domestic-stock/v1/ranking/fluctuation",
                    "FHPST01700000",
                    {
                        "fid_cond_mrkt_div_code": "J",
                        "fid_cond_scr_div_code": "20170",
                        "fid_input_iscd": iscd,
                        "fid_rank_sort_cls_code": "0",
                        "fid_input_cnt_1": "0",
                        "fid_prc_cls_code": "1",
                        "fid_input_price_1": "",
                        "fid_input_price_2": "",
                        "fid_vol_cnt": "",
                        "fid_trgt_cls_code": "0",
                        "fid_trgt_exls_cls_code": "1111111111",
                        "fid_div_cls_code": "1",
                        "fid_rsfl_rate1": "",
                        "fid_rsfl_rate2": "",
                    },
                )
                rows = payload.get("output") or []
                if rows:
                    mkt_raw_ok = True
                for r in rows:
                    code = str(r.get("stck_shrn_iscd") or "").zfill(6)
                    name = str(r.get("hts_kor_isnm") or "").strip()
                    if code in seen or not is_eligible_common_stock(code, name):
                        continue
                    close_p = _safe_num(r.get("stck_prpr"))
                    chg = _safe_num(r.get("prdy_ctrt"))
                    vol = _safe_num(r.get("acml_vol"))
                    tval = _safe_num(r.get("acml_tr_pbmn")) or (close_p * vol)
                    if close_p <= 0 or tval < settings.top20_min_trading_val_krw:
                        continue
                    seen.add(code)
                    out.append(
                        {
                            "code": code,
                            "name": name,
                            "market": self._market_map_cache.get(code, mkt),
                            "close": close_p,
                            "chg_pct": round(chg, 2),
                            "trading_val": tval,
                            "marcap": self._marcap_map_cache.get(code, 0),
                        }
                    )
            except Exception as e:
                logger.warning("KIS %s 등락률 랭킹(FHPST01700000) 오류 — Naver 폴백 사용: %s", mkt, sanitize_public_log(e))

            if not mkt_raw_ok:
                for g in fetch_naver_top_gainers(
                    top_n=top_n,
                    min_trading_val=settings.top20_min_trading_val_krw,
                    marcap_map=self._marcap_map_cache,
                    session=self._session,
                    market=mkt,
                ):
                    if g["code"] not in seen:
                        seen.add(g["code"])
                        out.append(g)

        out.sort(key=lambda x: x["chg_pct"], reverse=True)
        return out[: max(1, int(top_n))]

    def get_sector_map(self) -> dict[str, str]:
        with self._lock:
            if self._sector_map_cache is not None:
                return dict(self._sector_map_cache)
        mapping = fetch_kind_sector_map(session=self._session)
        with self._lock:
            self._sector_map_cache = mapping
        return dict(mapping)

    def is_trading_day(self, date_str: str | None = None) -> bool:
        """KIS CTCA0903R 국내휴일여부조회를 사용해 KRX 공휴일/개장일 여부를 판별한다."""
        eff_iso = (date_str or datetime.now(tz=KST).strftime("%Y-%m-%d"))[:10]
        eff_ymd = eff_iso.replace("-", "")
        try:
            if datetime.strptime(eff_ymd, "%Y%m%d").weekday() >= 5:
                return False
        except ValueError:
            return True

        with self._lock:
            if eff_ymd in self._holiday_cache:
                return self._holiday_cache[eff_ymd]

        try:
            payload = self._request_get(
                "/uapi/domestic-stock/v1/quotations/chk-holiday",
                "CTCA0903R",
                {"BASS_DT": eff_ymd, "CTX_AREA_NK": "", "CTX_AREA_FK": ""},
            )
            rows = payload.get("output") or []
            with self._lock:
                for r in rows:
                    dt_val = str(r.get("bass_dt") or "").strip()
                    opnd = str(r.get("opnd_yn") or "").upper() == "Y"
                    if len(dt_val) == 8:
                        self._holiday_cache[dt_val] = opnd
                if eff_ymd in self._holiday_cache:
                    return self._holiday_cache[eff_ymd]
        except Exception as e:
            logger.warning("KIS chk-holiday 조회 실패(%s): %s", eff_ymd, sanitize_public_log(e))

        return True

    def get_session_quote(self, code: str, session: str = "REGULAR") -> dict[str, Any] | None:
        """프리/애프터장(통합시세 UN -> KRX J 폴백) 또는 정규장(J) 참고 시세를 조회한다."""
        norm_code = str(code).zfill(6)
        sess = str(session or "REGULAR").upper()
        codes_to_try = ("UN", "J") if sess in {"PREMARKET", "AFTERMARKET"} else ("J",)

        for mkt_cd in codes_to_try:
            try:
                payload = self._request_get(
                    "/uapi/domestic-stock/v1/quotations/inquire-price",
                    "FHKST01010100",
                    {"FID_COND_MRKT_DIV_CODE": mkt_cd, "FID_INPUT_ISCD": norm_code},
                )
                out = payload.get("output") or {}
                price = _safe_num(out.get("stck_prpr"))
                if price > 0:
                    return {
                        "price": price,
                        "chg_pct": _safe_num(out.get("prdy_ctrt")),
                        "trading_val": _safe_num(out.get("acml_tr_pbmn")),
                        "market_code": mkt_cd,
                    }
            except Exception as e:
                logger.debug("KIS get_session_quote (%s, %s) failed: %s", norm_code, mkt_cd, e)
        return None

    def get_intraday_ohlcv(
        self,
        code: str,
        target_hhmmss: str | None = None,
        max_pages: int = 3,
    ) -> pd.DataFrame:
        """KIS 주식당일분봉조회(FHKST03010200)로 당일 1분봉 OHLCV를 조회한다."""
        cols = ["time", "open", "high", "low", "close", "volume", "amount"]
        today_iso = datetime.now(tz=KST).strftime("%Y-%m-%d")
        if self.as_of_date and str(self.as_of_date)[:10] < today_iso:
            return pd.DataFrame(columns=cols)
        norm_code = str(code).zfill(6)
        cursor_hhmmss = (target_hhmmss or datetime.now(tz=KST).strftime("%H%M%S")).strip()
        if len(cursor_hhmmss) != 6 or not cursor_hhmmss.isdigit():
            cursor_hhmmss = "153000"

        all_rows: list[dict[str, Any]] = []
        seen_times: set[str] = set()
        prev_cursor = ""
        try:
            for _ in range(max(1, int(max_pages))):
                if cursor_hhmmss == prev_cursor:
                    break
                prev_cursor = cursor_hhmmss
                payload = self._request_get(
                    "/uapi/domestic-stock/v1/quotations/inquire-time-itemchartprice",
                    "FHKST03010200",
                    {
                        "FID_COND_MRKT_DIV_CODE": "J",
                        "FID_INPUT_ISCD": norm_code,
                        "FID_INPUT_HOUR_1": cursor_hhmmss,
                        "FID_PW_DATA_INCU_YN": "N",
                        "FID_ETC_CLS_CODE": "",
                    },
                )
                chunk = payload.get("output2") or []
                if not chunk:
                    break
                times_in_chunk: list[str] = []
                for r in chunk:
                    t_str = str(r.get("stck_cntg_hour") or "").strip()
                    if len(t_str) == 6 and t_str.isdigit():
                        times_in_chunk.append(t_str)
                        if t_str not in seen_times:
                            seen_times.add(t_str)
                            all_rows.append(r)
                if not times_in_chunk or len(chunk) < 25:
                    break
                oldest_t = min(times_in_chunk)
                if oldest_t <= "090000":
                    break
                try:
                    t_dt = datetime.strptime(oldest_t, "%H%M%S") - timedelta(minutes=1)
                    if t_dt.hour < 9:
                        break
                    cursor_hhmmss = t_dt.strftime("%H%M%S")
                except ValueError:
                    break
        except Exception as e:
            logger.debug("KIS get_intraday_ohlcv (%s) failed: %s", norm_code, sanitize_public_log(e))
            if not all_rows:
                return pd.DataFrame(columns=cols)

        records: list[dict[str, Any]] = []
        for r in all_rows:
            t_str = str(r.get("stck_cntg_hour") or "").strip()
            close_p = _safe_num(r.get("stck_prpr"))
            if len(t_str) != 6 or not t_str.isdigit() or close_p <= 0:
                continue
            open_p = _safe_num(r.get("stck_oprc")) or close_p
            high_p = max(_safe_num(r.get("stck_hgpr")) or close_p, open_p, close_p)
            low_raw = _safe_num(r.get("stck_lwpr")) or close_p
            low_p = min(low_raw, open_p, close_p) if low_raw > 0 else min(open_p, close_p)
            vol = _safe_num(r.get("cntg_vol"))
            records.append(
                {
                    "time": t_str,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close_p,
                    "volume": vol,
                    "amount": round(close_p * vol, 2),
                }
            )
        if not records:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(records).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        return df
