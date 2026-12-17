from __future__ import annotations

import argparse
import logging
import sys

from config.settings import install_log_redaction_filter, settings
from engines.bootstrap_learner import run_bootstrap_learning
from engines.walkforward_calibrator import apply_walkforward_stage_file, run_walkforward_calibration
from notify.telegram_bot import TelegramNotifier
from providers.factory import create_provider


def _print_wf_summary(res: dict) -> None:
    wf = res.get("walkforward_validation") or {}
    learn = res.get("learning") or {}
    sc = learn.get("sample_counts") or {}
    rd = learn.get("readiness_scorecard") or {}
    b_oos = wf.get("baseline_oos") or {}
    c_oos = wf.get("calibrated_oos") or {}
    print(
        f"[WALKFORWARD 완료] ok={res.get('ok')} | mode={res.get('mode', 'walkforward')} | "
        f"days={res.get('days_replayed', 0)} | stocks={res.get('stocks_loaded', 0)} "
        f"(실수급 {res.get('real_supply_stocks', 0)}) | train={wf.get('train_trades', 0)}건 | "
        f"oos={wf.get('oos_trades', 0)}건 | OOS E[R] {float(b_oos.get('expectancy_r', 0)):+.2f}->"
        f"{float(c_oos.get('expectancy_r', 0)):+.2f} (개선={wf.get('oos_improved')}) | "
        f"completed={sc.get('effective_completed', 0)} | readiness={rd.get('score', 0)}/100 ({rd.get('grade', '')})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="과거 거래일 무누수 워크포워드 OOS 검증 · 자동 보정 실행")
    parser.add_argument("--provider", choices=["pykrx", "kis", "kb"], default=None)
    parser.add_argument(
        "--mode",
        choices=["walkforward", "legacy"],
        default="walkforward",
        help="walkforward(Purged Train/OOS 검증+보정, 기본) 또는 legacy(단순 부트스트랩)",
    )
    parser.add_argument("--days", type=int, default=180, help="워크포워드 리플레이 거래일 수 (기본 180일)")
    parser.add_argument("--max-stocks", type=int, default=550, help="KOSPI·KOSDAQ 계층 균형 조회 상한 (기본 550종목)")
    parser.add_argument("--no-hist-supply", action="store_true", help="과거 일별 네이버 수급 선조회 생략")
    parser.add_argument("--stage-file", default=None, help="워킹트리 무수정 스테이징 파일 경로 (무충돌 병합용)")
    parser.add_argument("--apply-stage", default=None, help="스테이징 파일을 최신 LIVE 저장소에 무충돌 병합 적용")
    parser.add_argument("--result-out", default=None, help="병합 완료 결과 요약 JSON 저장 경로")
    parser.add_argument("--notify-from", default=None, help="저장된 결과 요약 JSON으로 텔레그램 1회 발송")
    parser.add_argument("--notify", action="store_true", help="완료 후 텔레그램 검증 리포트 발송")
    parser.add_argument("--dry-run", action="store_true", help="저장/알림 없이 드라이런")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    level = logging.DEBUG if args.verbose else getattr(logging, settings.log_level, logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    install_log_redaction_filter()

    if args.notify_from:
        import json
        from pathlib import Path

        res_saved = json.loads(Path(args.notify_from).read_text(encoding="utf-8"))
        if res_saved.get("ok") and not args.dry_run:
            bot = TelegramNotifier(dry_run=settings.dry_run)
            bot.send_walkforward_report(res_saved)
        return 0

    if args.apply_stage:
        import json
        from pathlib import Path

        res = apply_walkforward_stage_file(args.apply_stage)
        _print_wf_summary(res)
        if args.result_out:
            Path(args.result_out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        if args.notify and not args.dry_run and res.get("ok"):
            bot = TelegramNotifier(dry_run=settings.dry_run)
            bot.send_walkforward_report(res)
        return 0

    provider = create_provider(provider_name=args.provider)
    if args.mode == "legacy":
        res = run_bootstrap_learning(
            provider=provider,
            lookback_days=args.days,
            max_stocks=args.max_stocks,
            dry_run=args.dry_run,
        )
        learn = res.get("learning") or {}
        sc = learn.get("sample_counts") or {}
        print(
            f"[BOOTSTRAP 완료] days={res.get('days_replayed', 0)} | stocks={res.get('stocks_loaded', 0)} | "
            f"signals_created={res.get('signals_created', 0)} | completed={sc.get('effective_completed', 0)} | "
            f"phase4={((learn.get('phase4_policy') or {}).get('phase4_active'))}"
        )
        return 0

    res = run_walkforward_calibration(
        provider=provider,
        lookback_days=args.days,
        max_stocks=args.max_stocks,
        dry_run=args.dry_run,
        fetch_historical_supply=not args.no_hist_supply,
        stage_file=args.stage_file,
    )
    _print_wf_summary(res)
    if args.notify and not args.dry_run and not args.stage_file and res.get("ok"):
        bot = TelegramNotifier(dry_run=settings.dry_run)
        bot.send_walkforward_report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
