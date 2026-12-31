#!/usr/bin/env python3
"""Pre-commit JSON schema & LIVE signal preservation guard for GitHub Actions workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


REQUIRED_SCHEMA: dict[str, tuple[str, type]] = {
    "signals_log.json": ("signals", list),
    "top20_history.json": ("history", list),
    "pattern_queue.json": ("patterns", list),
    "learning_profile.json": ("adaptive_params", dict),
}


def _count_live_signals(doc: dict[str, Any]) -> int:
    sigs = doc.get("signals")
    if not isinstance(sigs, list):
        return 0
    return sum(
        1
        for s in sigs
        if isinstance(s, dict) and str(s.get("origin") or "LIVE").upper() != "BOOTSTRAP"
    )


def validate_data_dir(
    data_dir: Path,
    *,
    check_git_live_floor: bool = True,
    repo_root: Path | None = None,
) -> tuple[bool, list[str]]:
    """Validate state JSON files and guard against accidental LIVE signal drops."""
    errors: list[str] = []
    loaded: dict[str, dict[str, Any]] = {}

    for fname, (req_key, req_type) in REQUIRED_SCHEMA.items():
        fpath = data_dir / fname
        if not fpath.exists():
            continue
        try:
            raw = fpath.read_text(encoding="utf-8")
            doc = json.loads(raw)
        except Exception as exc:
            errors.append(f"{fname}: invalid JSON ({exc})")
            continue
        if not isinstance(doc, dict):
            errors.append(f"{fname}: root must be JSON object")
            continue
        val = doc.get(req_key)
        if not isinstance(val, req_type):
            errors.append(f"{fname}: key '{req_key}' missing or wrong type ({type(val).__name__})")
            continue
        loaded[fname] = doc

    if check_git_live_floor and "signals_log.json" in loaded:
        curr_live = _count_live_signals(loaded["signals_log.json"])
        root = repo_root or data_dir.parent.parent
        try:
            rel_path = (data_dir / "signals_log.json").resolve().relative_to(root.resolve()).as_posix()
            proc = subprocess.run(
                ["git", "-C", str(root), "show", f"HEAD:{rel_path}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                prev_doc = json.loads(proc.stdout)
                prev_total = len(prev_doc.get("signals") or [])
                prev_live = _count_live_signals(prev_doc)
                if prev_live > 0 and prev_total < 1400 and curr_live < prev_live:
                    errors.append(
                        f"signals_log.json: LIVE signal count dropped unexpectedly ({curr_live} < HEAD {prev_live})"
                    )
        except Exception:
            # Non-git directory or no HEAD commit yet: skip git comparison
            pass

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate storage/data JSON state before commit.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "storage" / "data",
    )
    parser.add_argument("--no-git-floor", action="store_true")
    args = parser.parse_args()

    ok, errors = validate_data_dir(
        args.data_dir,
        check_git_live_floor=not args.no_git_floor,
    )
    if not ok:
        for err in errors:
            print(f"[validate_state_json] ERROR: {err}", file=sys.stderr)
        return 1
    print(f"[validate_state_json] OK ({args.data_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
