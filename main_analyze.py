from __future__ import annotations

import argparse
import logging
import sys

from datetime import datetime, time as dt_time
from typing import Any

from config.settings import KST, install_log_redaction_filter, settings
from engines.auto_learner import run_auto_learning
from engines.bootstrap_learner import run_bootstrap_learning
from engines.error_log import update_error_logs
from engines.top20_analyzer import analyze_top20
from notify.telegram_bot import TelegramNotifier
from providers.factory import create_provider
from storage.repo import repo as default_repo


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else getattr(logging, settings.log_level, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    install_log_redaction_filter()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="15:50 오답노트 갱신 + 코스피 TOP 20 역추적 + 자동학습")
    parser.add_argument("--provider", choices=["pykrx", "kis", "kb"], default=None)
    parser.add_argument("--date", default=None, help="분석 기준 날짜 YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true", help="저장/실제 텔레그램 발송 없이 실행")
    parser.add_argument("--no-notify", action="store_true", help="텔레그램 발송 생략")
    parser.add_argument("--force", action="store_true", help="공휴일/비개장일 가드 무시 강제 실행")
    parser.add_argument("--bootstrap-if-empty", action="store_true", help="누적 표본이 0건일 때 최근 20일 자동 부트스트랩")
    parser.add_argument("--skip-if-done-today", action="store_true", help="금일 분석·자동학습이 이미 완료된 경우 중복 실행 스킵")
    parser.add_argument("--verbose", action="store_true", help="상세 로그 출력")
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)
    try:
        return _run_main(args)
    except Exception:
        logging.getLogger(__name__).exception("장마감 분석/자동학습 워크플로 치명적 예외 발생")
        raise


def _is_date_analyzed(store_obj: Any, date_str: str) -> bool:
    if not date_str:
        return False
    lp_now = store_obj.load_learning_profile()
    top20_hist = store_obj.load_top20_doc().get("history") or []
    return any(
        h.get("date") == date_str and int(h.get("top20_count") or 0) > 0
        for h in top20_hist
    ) and any(
        d.get("date") == date_str for d in (lp_now.get("daily_history") or [])
    )


def _run_main(args: argparse.Namespace) -> int:
    # 백업 크론 중복 실행 시 금일 완료 이력이 이미 저장되어 있으면 API 호출·중복 알림 없이 즉시 스킵
    now_kst = datetime.now(tz=KST)
    today_kst = now_kst.strftime("%Y-%m-%d")
    if args.skip_if_done_today and args.date is None and not args.force and not args.dry_run:
        if _is_date_analyzed(default_repo, today_kst):
            print(f"[ANALYZE 스킵] {today_kst} 장마감 분석·자동학습이 이미 완료되었습니다.")
            return 0

    provider = create_provider(provider_name=args.provider, as_of_date=args.date)
    notifier = TelegramNotifier(dry_run=args.dry_run or settings.dry_run)
    effective_as_of_date: str | None = args.date

    # 평일 한국 공휴일 등 KRX 비개장일 및 정규장 마감(15:35 KST) 전 당일 빈 기록 오염 방지
    # 단, 자정 넘어 새벽/비개장 구간에 실행됐고 직전 거래일 분석이 아직 누락된 경우 직전 거래일 기준으로 명시 소급 복구
    if args.date is None and not args.force:
        idx_df = provider.get_index_ohlcv(bars=5)
        idx_dates = idx_df["date"].astype(str).tolist() if not idx_df.empty else []
        latest_idx_date = idx_dates[-1] if idx_dates else ""
        past_idx_dates = [d for d in idx_dates if d < today_kst]
        prev_trading_date = past_idx_dates[-1] if past_idx_dates else ""

        if now_kst.time() < dt_time(15, 35):
            # 정규장 마감 전에는 당일 분석 절대 금지 — 미완료 직전 거래일 소급 복구만 허용
            done_prev = _is_date_analyzed(default_repo, prev_trading_date)
            can_catchup = (
                bool(prev_trading_date)
                and (not done_prev)
                and (
                    now_kst.hour < 9
                    or now_kst.weekday() >= 5
                    or not provider.is_trading_day(today_kst)
                )
            )
            if not can_catchup:
                print(
                    f"[ANALYZE 스킵] 정규장 마감(15:35 KST) 전이므로 당일 장마감 분석을 건너뜁니다 "
                    f"(현재={today_kst} {now_kst.strftime('%H:%M')} KST, 직전거래일={prev_trading_date})."
                )
                return 0
            effective_as_of_date = prev_trading_date
            print(
                f"[ANALYZE 지연복구] 직전 거래일({prev_trading_date}) 장마감 분석 미완료 -> 자동 소급 실행 "
                f"(실행시각 {today_kst} {now_kst.strftime('%H:%M')} KST)"
            )
        elif latest_idx_date != today_kst:
            done_latest = _is_date_analyzed(default_repo, latest_idx_date)
            can_catchup = (
                bool(latest_idx_date)
                and (not done_latest)
                and (
                    now_kst.weekday() >= 5
                    or not provider.is_trading_day(today_kst)
                )
            )
            if not can_catchup:
                print(
                    f"[ANALYZE 스킵] 오늘은 KRX 휴장일/비개장일입니다 (오늘={today_kst}, 최근 거래일={latest_idx_date})."
                )
                return 0
            effective_as_of_date = latest_idx_date
            print(
                f"[ANALYZE 지연복구] 직전 거래일({latest_idx_date}) 장마감 분석 미완료 -> 자동 소급 실행 "
                f"(실행시각 {today_kst} {now_kst.strftime('%H:%M')} KST)"
            )

    existing_signals = default_repo.get_signals()
    has_bootstrapped = any(
        str(s.get("origin") or "").upper() == "BOOTSTRAP"
        or (s.get("tracking") or {}).get("status") == "COMPLETED"
        for s in existing_signals
    )
    if args.bootstrap_if_empty and not has_bootstrapped:
        boot_res = run_bootstrap_learning(
            provider=provider,
            storage=default_repo,
            lookback_days=25,
            max_stocks=100,
            dry_run=args.dry_run,
        )
        print(
            f"[AUTO BOOTSTRAP] 초기 표본 자동 적재: signals={boot_res.get('signals_created', 0)}, "
            f"completed={boot_res.get('error_completed', 0)}"
        )

    err_res = update_error_logs(provider=provider, as_of_date=effective_as_of_date, dry_run=args.dry_run)
    top20_res = analyze_top20(provider=provider, as_of_date=effective_as_of_date, dry_run=args.dry_run)
    learn_res = run_auto_learning(
        as_of_date=top20_res["summary"]["date"],
        dry_run=args.dry_run,
    )

    if not args.no_notify:
        notifier.send_daily_analysis(err_res, top20_res, learning_result=learn_res)

    sm = top20_res["summary"]
    sc = learn_res["sample_counts"]
    print(
        f"[ANALYZE 완료] date={sm['date']} | error_updated={err_res['updated']} "
        f"(completed={err_res['completed']}) | TOP20 Hit={sm['hit_count']}/{sm['top20_count']} "
        f"({sm['hit_rate_pct']:.1f}%) | pattern_added={top20_res['pattern_entries_added']} | "
        f"learned_completed={sc['effective_completed']} phase4={learn_res['phase4_policy']['phase4_active']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
