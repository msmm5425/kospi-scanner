from __future__ import annotations

import logging
import subprocess
import threading
import time
from datetime import datetime
from typing import Any

from config.settings import KST, classify_market_session, sanitize_public_log, settings
from notify.telegram_bot import TelegramNotifier
from providers.base import MarketDataProvider, get_market_index_ohlcv
from storage.repo import StorageRepo, repo as default_repo

logger = logging.getLogger(__name__)


class _LoopSessionCacheProvider(MarketDataProvider):
    """--loop 연속 스캔 중 과거 150일 일봉·확정수급·지수를 캐시해 API 한도·속도를 최적화하는 래퍼."""

    def __init__(self, inner: MarketDataProvider):
        self._inner = inner
        self.provider_name = inner.provider_name
        self._lock = threading.RLock()
        self._last_session = ""
        self._last_date = ""
        self._universe_cache: dict[tuple[Any, Any], tuple[float, list[dict[str, Any]]]] = {}
        self._index_cache: dict[tuple[Any, ...], tuple[float, Any]] = {}
        self._ohlcv_cache: dict[tuple[Any, ...], tuple[float, Any]] = {}
        self._supply_cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
        self._intraday_cache: dict[tuple[Any, ...], tuple[float, Any]] = {}
        self._exec_strength_cache: dict[str, tuple[float, float | None]] = {}

    def _maybe_reset_on_transition(self, eff_now: datetime) -> None:
        curr_date = eff_now.strftime("%Y-%m-%d")
        curr_sess = classify_market_session(eff_now)
        with self._lock:
            if curr_date != self._last_date or curr_sess != self._last_session:
                self._universe_cache.clear()
                self._index_cache.clear()
                self._ohlcv_cache.clear()
                self._supply_cache.clear()
                self._intraday_cache.clear()
                self._exec_strength_cache.clear()
                if hasattr(self._inner, "clear_runtime_caches"):
                    self._inner.clear_runtime_caches()
                self._last_date = curr_date
                self._last_session = curr_sess

    def _ttl(self) -> float:
        return 900.0 if self._last_session == "REGULAR" else 3600.0

    def get_universe(self, min_cap=None, max_cap=None):
        key = (min_cap, max_cap)
        now_ts = time.time()
        ttl = 90.0 if self._last_session == "REGULAR" else 600.0
        with self._lock:
            cached = self._universe_cache.get(key)
            if cached and (now_ts - cached[0]) < ttl:
                return list(cached[1])
        items = self._inner.get_universe(min_cap=min_cap, max_cap=max_cap)
        if items:
            with self._lock:
                self._universe_cache[key] = (now_ts, list(items))
        return list(items)

    def get_safety_status(self, code: str):
        return self._inner.get_safety_status(code)

    def get_daily_ohlcv(self, code: str, bars: int = 150, end_date: str | None = None):
        key = (str(code).zfill(6), int(bars), end_date)
        now_ts = time.time()
        with self._lock:
            cached = self._ohlcv_cache.get(key)
            if cached and (now_ts - cached[0]) < self._ttl():
                return cached[1].copy()
        df = self._inner.get_daily_ohlcv(code, bars=bars, end_date=end_date)
        if df is not None and not df.empty:
            with self._lock:
                self._ohlcv_cache[key] = (now_ts, df)
        return df.copy()

    def get_investor_supply(self, code: str, days: int = 5, end_date: str | None = None):
        key = (str(code).zfill(6), int(days), end_date)
        now_ts = time.time()
        with self._lock:
            cached = self._supply_cache.get(key)
            if cached:
                sup_ttl = 180.0 if cached[1].get("intraday_pending") else max(self._ttl(), 1800.0)
                if (now_ts - cached[0]) < sup_ttl:
                    return dict(cached[1])
        sup = self._inner.get_investor_supply(code, days=days, end_date=end_date)
        with self._lock:
            self._supply_cache[key] = (now_ts, sup)
        return dict(sup)

    def get_index_ohlcv(self, bars: int = 100, end_date: str | None = None, market: str = "KOSPI"):
        mkt = str(market or "KOSPI").upper()
        key = (mkt, int(bars), end_date)
        now_ts = time.time()
        with self._lock:
            cached = self._index_cache.get(key)
            if cached and (now_ts - cached[0]) < 300.0:
                return cached[1].copy()
        df = get_market_index_ohlcv(self._inner, bars=bars, end_date=end_date, market=mkt)
        if df is not None and not df.empty:
            with self._lock:
                self._index_cache[key] = (now_ts, df)
        return df.copy()

    def get_top_gainers(self, top_n: int = 20, end_date: str | None = None):
        return self._inner.get_top_gainers(top_n=top_n, end_date=end_date)

    def get_sector_map(self):
        return self._inner.get_sector_map()

    def is_trading_day(self, date_str: str | None = None) -> bool:
        return self._inner.is_trading_day(date_str)

    def get_session_quote(self, code: str, session: str = "REGULAR"):
        return self._inner.get_session_quote(code, session=session)

    def get_intraday_ohlcv(self, code: str, target_hhmmss: str | None = None, max_pages: int = 3):
        key = (str(code).zfill(6), target_hhmmss, int(max_pages))
        now_ts = time.time()
        ttl = 120.0 if self._last_session == "REGULAR" else 1800.0
        with self._lock:
            cached = self._intraday_cache.get(key)
            if cached and (now_ts - cached[0]) < ttl:
                return cached[1].copy()
        df = self._inner.get_intraday_ohlcv(code, target_hhmmss=target_hhmmss, max_pages=max_pages)
        if df is not None and not df.empty:
            with self._lock:
                self._intraday_cache[key] = (now_ts, df)
        return df.copy()

    def get_execution_strength(self, code: str) -> float | None:
        norm = str(code).zfill(6)
        now_ts = time.time()
        ttl = 120.0 if self._last_session == "REGULAR" else 1800.0
        with self._lock:
            cached = self._exec_strength_cache.get(norm)
            if cached and (now_ts - cached[0]) < ttl:
                return cached[1]
        val = self._inner.get_execution_strength(norm) if hasattr(self._inner, "get_execution_strength") else None
        with self._lock:
            self._exec_strength_cache[norm] = (now_ts, val)
        return val


def _git_sync_pull(store: StorageRepo | None = None) -> bool:
    try:
        res = subprocess.run(
            ["git", "pull", "--rebase", "--autostash", "origin", "main"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            subprocess.run(["git", "rebase", "--abort"], check=False, capture_output=True, timeout=15)
            logger.warning("git pull rebase conflict -> aborted safely: %s", sanitize_public_log(res.stderr[:200]))
            return False
        if store is not None and hasattr(store, "_read_cache"):
            store._read_cache.clear()
        return True
    except Exception as e:
        logger.debug("git pull rebase skipped: %s", sanitize_public_log(e))
        return False


def _git_sync_commit_signals(
    store: StorageRepo,
    new_signals: list[dict[str, Any]],
    include_analysis_files: bool = False,
) -> bool:
    """신규 포착 시그널 및 브리핑·분석 상태를 Git에 안전 커밋·푸시하고, 경합 시 상태 유실 없이 병합한다."""
    paths = [str(store.signals_path), str(store.learning_path)]
    if include_analysis_files:
        paths.extend([str(store.top20_path), str(store.pattern_path)])

    # 충돌 시 reset --hard 후 유실 방지를 위해 로컬 변경 상태(브리핑 완료일·종가감사·트레일링 추적·신규시그널) 스냅샷
    local_lp = store.load_learning_profile()
    local_brief_dt = str(local_lp.get("last_closing_briefing_date") or "")
    local_today_audits: dict[str, dict[str, Any]] = {}
    local_tracking_snaps: dict[str, dict[str, Any]] = {}
    for s in store.get_signals():
        sid = str(s.get("signal_id") or "")
        if sid and s.get("closing_audit"):
            local_today_audits[sid] = dict(s["closing_audit"])
        tr_s = s.get("tracking") or {}
        if sid and (tr_s.get("trailing_mode") or tr_s.get("tp1_alerted") or tr_s.get("exit_alerted") or tr_s.get("of_alert_date")):
            local_tracking_snaps[sid] = dict(tr_s)

    try:
        subprocess.run(["git", "add", *paths], check=False, timeout=15)
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"], check=False, timeout=15)
        if diff.returncode == 0:
            return True
        msg = (
            "chore(data): loop sync signals & daily analysis [skip ci]"
            if include_analysis_files
            else "chore(data): update signals_log [skip ci]"
        )
        subprocess.run(["git", "commit", "-m", msg], check=False, capture_output=True, timeout=15)
        for _ in range(3):
            pull = subprocess.run(
                ["git", "pull", "--rebase", "origin", "main"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if pull.returncode != 0:
                subprocess.run(["git", "rebase", "--abort"], check=False, capture_output=True, timeout=15)
                subprocess.run(["git", "fetch", "origin", "main"], check=False, capture_output=True, timeout=20)
                subprocess.run(["git", "reset", "--hard", "origin/main"], check=False, capture_output=True, timeout=20)
                if hasattr(store, "_read_cache"):
                    store._read_cache.clear()
                for sig in new_signals:
                    store.upsert_signal(sig)
                if local_today_audits or local_tracking_snaps:
                    doc = store.load_signals_doc()
                    changed_sig = False
                    for item in doc.get("signals", []):
                        sid = str(item.get("signal_id") or "")
                        if sid in local_today_audits and not item.get("closing_audit"):
                            item["closing_audit"] = local_today_audits[sid]
                            changed_sig = True
                        if sid in local_tracking_snaps:
                            loc_tr = local_tracking_snaps[sid]
                            rem_tr = dict(item.get("tracking") or {})
                            for k in (
                                "trailing_mode", "trailing_callback_pct", "tp1_price",
                                "trailing_armed", "tp1_alerted", "exit_alerted",
                                "of_alert_date", "sl_settled", "sl_settled_date",
                                "close_type", "exit_price", "realized_pct", "closed_at_kst",
                                "early_completed",
                            ):
                                if loc_tr.get(k) and not rem_tr.get(k):
                                    rem_tr[k] = loc_tr[k]
                                    changed_sig = True
                            for hi_k in ("trail_confirmed_high", "trail_stop_price", "mfe_pct", "max_r_multiple"):
                                if float(loc_tr.get(hi_k) or 0.0) > float(rem_tr.get(hi_k) or 0.0):
                                    rem_tr[hi_k] = loc_tr[hi_k]
                                    changed_sig = True
                            if loc_tr.get("status") == "COMPLETED" and rem_tr.get("status") != "COMPLETED":
                                rem_tr["status"] = "COMPLETED"
                                changed_sig = True
                            item["tracking"] = rem_tr
                    if changed_sig:
                        store.save_signals_doc(doc)
                if local_brief_dt:
                    rem_lp = store.load_learning_profile()
                    if str(rem_lp.get("last_closing_briefing_date") or "") < local_brief_dt:
                        rem_lp["last_closing_briefing_date"] = local_brief_dt
                        store.save_learning_profile(rem_lp)
                subprocess.run(["git", "add", *paths], check=False, timeout=15)
                if subprocess.run(["git", "diff", "--cached", "--quiet"], check=False, timeout=15).returncode != 0:
                    subprocess.run(
                        ["git", "commit", "-m", "chore(data): merge signals_log [skip ci]"],
                        check=False,
                        capture_output=True,
                        timeout=15,
                    )
            push = subprocess.run(
                ["git", "push", "origin", "HEAD:main"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if push.returncode == 0:
                return True
            time.sleep(2.0)
        return False
    except Exception as e:
        logger.warning("git sync signals failed cleanly: %s", sanitize_public_log(e))
        return False


def run_loop_mode(
    provider: MarketDataProvider,
    storage: StorageRepo | None = None,
    notifier: TelegramNotifier | None = None,
    interval_sec: int = 240,
    max_minutes: int = 260,
    end_kst: str = "21:05",
    dry_run: bool = False,
    send_notifications: bool = True,
    git_sync: bool = False,
    force: bool = False,
    max_iterations: int | None = None,
) -> dict[str, Any]:
    """08:00~21:00 연속 루프 실행 (공휴일 조기 종료, 캐시 재사용, 자동 Git 동기화)."""
    store = storage or default_repo
    bot = notifier or TelegramNotifier(dry_run=dry_run)
    cached_provider = _LoopSessionCacheProvider(provider)

    start_wall = time.time()
    max_budget_sec = max(10.0, float(max_minutes) * 60.0)
    end_h, end_m = [int(x) for x in end_kst.split(":", 1)]

    now_init = datetime.now(tz=KST)
    if not force and not cached_provider.is_trading_day(now_init.strftime("%Y-%m-%d")):
        print(f"[LOOP 종료] {now_init.strftime('%Y-%m-%d')}은(는) KRX 휴장일입니다.")
        return {"cycles": 0, "total_new_signals": 0, "skipped_holiday": True}

    cycles = 0
    total_new = 0
    last_git_pull_ts = 0.0
    last_pull_session = ""
    daily_analyze_attempted_date = ""
    while True:
        now_kst = datetime.now(tz=KST)
        if not force and (now_kst.hour > end_h or (now_kst.hour == end_h and now_kst.minute >= end_m)):
            print(f"[LOOP 종료] 종료 시각({end_kst} KST) 도달.")
            break
        if (time.time() - start_wall) >= max_budget_sec:
            print(f"[LOOP 종료] 세션 실행 예산({max_minutes}분) 도달 — 다음 릴레이에 인계.")
            break
        if max_iterations is not None and cycles >= max_iterations:
            break

        curr_sess = classify_market_session(now_kst)
        now_mono = time.time()
        if git_sync and (cycles == 0 or curr_sess != last_pull_session or (now_mono - last_git_pull_ts) >= 900.0):
            _git_sync_pull(store)
            last_git_pull_ts = now_mono
            last_pull_session = curr_sess

        from engines.scanner import run_scan

        cached_provider._maybe_reset_on_transition(now_kst)
        res = run_scan(
            provider=cached_provider,
            storage=store,
            notifier=bot,
            now_kst=now_kst,
            dry_run=dry_run,
            send_notifications=send_notifications,
        )
        cycles += 1
        new_cnt = int(res["stats"]["new_signals_saved"])
        total_new += new_cnt
        print(
            f"[LOOP #{cycles}] {now_kst.strftime('%H:%M:%S KST')} ({res['session']}) | "
            f"provider={res['provider']} universe={res['stats']['universe_count']} | "
            f"matched={res['stats']['matched_count']} new={new_cnt} ({res['elapsed_sec']}s)"
        )

        # 매일 정규장(09:00~15:30) 및 장직후(15:31~15:55) ACTIVE 보유 포지션 100% 트레일링·손절 실시간 추적
        pos_updated_now = False
        post_now = datetime.now(tz=KST)
        in_pos_track_win = (
            (post_now.hour > 9 or (post_now.hour == 9 and post_now.minute >= 1))
            and (post_now.hour < 15 or (post_now.hour == 15 and post_now.minute <= 55))
        )
        if in_pos_track_win and bool(getattr(settings, "enable_trailing_100", True)):
            try:
                from engines.position_tracker import track_active_positions

                pos_res = track_active_positions(
                    provider=cached_provider,
                    storage=store,
                    notifier=bot,
                    now_kst=post_now,
                    dry_run=dry_run,
                    send_notifications=send_notifications,
                )
                if int(pos_res.get("updated") or 0) > 0:
                    pos_updated_now = True
                    print(
                        f"[LOOP 포지션추적] checked={pos_res['checked']} updated={pos_res['updated']} "
                        f"events={pos_res['events_sent']}"
                    )
            except Exception as exc:
                logger.warning("루프 내 포지션 추적 실패: %s", sanitize_public_log(exc))

        # 매일 15:00~15:28 KST 도달 시 1회 장 마감 전 최종 매수 픽 브리핑 자동 실행 (스캔 후 최신 시각 기준)
        brief_sent_now = False
        if post_now.hour == 15 and 0 <= post_now.minute <= 28:
            from engines.closing_picker import build_and_send_closing_briefing

            brief = build_and_send_closing_briefing(
                provider=cached_provider,
                storage=store,
                notifier=bot,
                now_kst=post_now,
                dry_run=dry_run,
                send_notifications=send_notifications,
            )
            if not brief.get("already_sent"):
                brief_sent_now = True
                print(
                    f"[15:00 종가 브리핑] qualified={len(brief.get('qualified') or [])} | "
                    f"invalidated={len(brief.get('invalidated') or [])}"
                )

        # GitHub Actions analyze.yml 크론 지연 대비: 16:15 KST 이후 금일 장마감 분석 미완료 시 루프에서 자동 보완 실행
        analysis_ran_now = False
        today_str = post_now.strftime("%Y-%m-%d")
        if (
            max_iterations is None
            and not dry_run
            and not force
            and daily_analyze_attempted_date != today_str
            and (post_now.hour > 16 or (post_now.hour == 16 and post_now.minute >= 15))
        ):
            if git_sync:
                _git_sync_pull(store)
            lp_chk = store.load_learning_profile()
            t20_chk = store.load_top20_doc().get("history") or []
            already_analyzed = any(
                h.get("date") == today_str and int(h.get("top20_count") or 0) > 0 for h in t20_chk
            ) and any(
                d.get("date") == today_str for d in (lp_chk.get("daily_history") or [])
            )
            daily_analyze_attempted_date = today_str
            if not already_analyzed:
                try:
                    from engines.auto_learner import run_auto_learning
                    from engines.error_log import update_error_logs
                    from engines.top20_analyzer import analyze_top20

                    err_res = update_error_logs(provider=provider, storage=store, dry_run=False)
                    top20_res = analyze_top20(provider=provider, storage=store, dry_run=False)
                    learn_res = run_auto_learning(
                        storage=store,
                        as_of_date=top20_res["summary"]["date"],
                        dry_run=False,
                    )
                    if send_notifications:
                        bot.send_daily_analysis(err_res, top20_res, learning_result=learn_res)
                    analysis_ran_now = True
                    print(
                        f"[LOOP 자동보완 장마감분석] date={top20_res['summary']['date']} | "
                        f"updated={err_res['updated']} hit={top20_res['summary']['hit_count']}/{top20_res['summary']['top20_count']}"
                    )
                except Exception as exc:
                    logger.warning("루프 내 장마감 분석 자동보완 실패: %s", sanitize_public_log(exc))

        if git_sync and (new_cnt > 0 or pos_updated_now or brief_sent_now or analysis_ran_now) and not dry_run:
            _git_sync_commit_signals(store, res["signals"], include_analysis_files=analysis_ran_now)

        if max_iterations is not None and cycles >= max_iterations:
            break
        remaining = max_budget_sec - (time.time() - start_wall)
        if remaining <= 0:
            break
        sleep_for = min(float(interval_sec), max(0.0, remaining - 2.0))
        if sleep_for > 0:
            time.sleep(sleep_for)

    return {
        "cycles": cycles,
        "total_new_signals": total_new,
        "skipped_holiday": False,
    }
