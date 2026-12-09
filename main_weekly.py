from __future__ import annotations

import argparse
import logging
import sys

from datetime import datetime

from config.settings import KST, install_log_redaction_filter, settings
from engines.weekly_report import build_weekly_report
from notify.telegram_bot import TelegramNotifier, format_weekly_report_message
from storage.repo import repo as default_repo


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else getattr(logging, settings.log_level, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    install_log_redaction_filter()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="금요일 16:30 코스피 주간 스윙 성과 리포트")
    parser.add_argument("--date", default=None, help="기준 날짜 YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true", help="텔레그램 발송 없이 콘솔 출력")
    parser.add_argument("--no-notify", action="store_true", help="텔레그램 발송 생략")
    parser.add_argument("--skip-if-sent-today", action="store_true", help="금일 이미 주간 리포트를 발송한 경우 중복 실행 스킵")
    parser.add_argument("--verbose", action="store_true", help="상세 로그 출력")
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)
    today_kst = (args.date or datetime.now(tz=KST).strftime("%Y-%m-%d"))[:10]
    if args.skip_if_sent_today and not args.dry_run:
        lp = default_repo.load_learning_profile()
        if str(lp.get("last_weekly_report_date") or "") == today_kst:
            print(f"[WEEKLY 스킵] {today_kst} 주간 성과 리포트가 이미 발송되었습니다.")
            return 0

    report = build_weekly_report(as_of_date=args.date)
    msg = format_weekly_report_message(report)
    print(msg)

    if not args.no_notify:
        notifier = TelegramNotifier(dry_run=args.dry_run or settings.dry_run)
        sent_ok = notifier.send_text(msg)
        if sent_ok and not args.dry_run and not settings.dry_run:
            lp = default_repo.load_learning_profile()
            lp["last_weekly_report_date"] = today_kst
            default_repo.save_learning_profile(lp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
