#!/usr/bin/env python3
"""Terminal progress view for DeepSeek manifest runs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _pid_running(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _tail(path: Path, lines: int) -> list[str]:
    if not path.is_file():
        return [f"log not found yet: {path}"]
    data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return data[-lines:]


def _bar(done: int, total: int, width: int = 36) -> str:
    if total <= 0:
        return "[" + "." * width + "]"
    filled = int(width * done / total)
    return "[" + "#" * filled + "." * (width - filled) + "]"


def _render(progress: dict[str, Any], workspace: Path, tail_lines: int) -> str:
    total = int(progress.get("total", 0))
    completed = int(progress.get("completed", 0))
    failed = int(progress.get("failed", 0))
    status = progress.get("status", "unknown")
    pid = progress.get("runner_pid")
    current_log = progress.get("current_log") or ""
    log_path = workspace / current_log if current_log else None
    pct = int((completed / total) * 100) if total else 0
    pid_state = "running" if _pid_running(pid) else "not running"

    task_line = "none"
    if progress.get("current_task"):
        task_line = f"{progress.get('current_task')} - {progress.get('current_title', '')}"

    task_rows = []
    for task in progress.get("tasks", []):
        marker = {
            "completed": "OK",
            "running": ">>",
            "repairing": "RP",
            "rescuing": "RS",
            "failed": "!!",
            "pending": "..",
        }.get(task.get("status"), "??")
        task_rows.append(f"{marker} {task.get('id')} {task.get('status')} {task.get('title', '')}")

    log_lines = []
    if log_path is not None:
        log_lines = _tail(log_path, tail_lines)

    parts = [
        "DeepSeek AI-Native Progress",
        f"updated: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"wave: {progress.get('wave', 'unknown')}",
        f"status: {status} | pid: {pid or ''} ({pid_state})",
        f"progress: {completed}/{total} complete, {failed} failed {pct}% {_bar(completed, total)}",
        f"current: {task_line}",
        f"log: {current_log}",
        "",
        "Tasks",
        *task_rows,
        "",
        f"Last {tail_lines} Log Lines",
        *log_lines,
    ]
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--progress-file", type=Path, default=Path("logs/deepseek_progress.json"))
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--tail-lines", type=int, default=28)
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    progress_path = (workspace / args.progress_file).resolve() if not args.progress_file.is_absolute() else args.progress_file.resolve()

    while True:
        if progress_path.is_file():
            try:
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                progress = {"status": "unreadable", "error": str(exc), "tasks": []}
            output = _render(progress, workspace, args.tail_lines)
            sys.stdout.write("\033[2J\033[H" + output + "\n")
            sys.stdout.flush()
            if progress.get("status") in {"completed", "failed"}:
                return 0 if progress.get("status") == "completed" else 1
        else:
            sys.stdout.write(
                "\033[2J\033[H"
                f"Waiting for progress file: {progress_path}\n"
                "Start a wave with tools/start_deepseek_wave.sh or tools/start_deepseek_autopilot.sh\n"
            )
            sys.stdout.flush()
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
