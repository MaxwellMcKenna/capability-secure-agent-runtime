#!/usr/bin/env python3
"""Run a manifest of DeepSeek tasks with progress reporting.

This wraps tools/deepseek_runner.py so a wave can run unattended while still
leaving a simple progress file for a terminal watcher.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _task_number(task_id: str) -> int:
    try:
        return int(task_id.split("-", 1)[1])
    except Exception:
        return -1


def _load_dotenv(workspace: Path) -> None:
    env_path = workspace / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _select_tasks(tasks: list[dict[str, Any]], start: str | None, end: str | None) -> list[dict[str, Any]]:
    start_num = _task_number(start) if start else None
    end_num = _task_number(end) if end else None
    selected: list[dict[str, Any]] = []
    for task in tasks:
        task_num = _task_number(task["id"])
        if start_num is not None and task_num < start_num:
            continue
        if end_num is not None and task_num > end_num:
            continue
        selected.append(task)
    return selected


def _initial_progress(manifest: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "wave": manifest.get("wave", "unknown"),
        "status": "starting",
        "started_at": _now(),
        "updated_at": _now(),
        "runner_pid": os.getpid(),
        "total": len(tasks),
        "completed": 0,
        "failed": 0,
        "current_task": "",
        "current_title": "",
        "current_log": "",
        "current_response": "",
        "tasks": [
            {
                "id": task["id"],
                "title": task.get("title", ""),
                "status": "pending",
                "returncode": None,
                "log": "",
                "response": "",
            }
            for task in tasks
        ],
    }


def _update_task(progress: dict[str, Any], task_id: str, **fields: Any) -> None:
    for task in progress["tasks"]:
        if task["id"] == task_id:
            task.update(fields)
            return


def _append_tsv(path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\t".join(fields) + "\n")


_WROTE_RE = re.compile(r"^(?:WROTE|DRY)\s+(.+?)\s+\(\d+\s+bytes\)")


def _written_files_from_log(log_path: Path) -> list[str]:
    if not log_path.is_file():
        return []
    written: list[str] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _WROTE_RE.match(line.strip())
        if match:
            written.append(match.group(1))
    return written


def _tail_text(path: Path, lines: int = 220) -> str:
    if not path.is_file():
        return ""
    data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(data[-lines:])


def _test_modules_for(files: list[str]) -> list[str]:
    modules: list[str] = []
    for rel in files:
        if not rel.startswith("tests/") or not rel.endswith(".py"):
            continue
        module = rel[:-3].replace("/", ".")
        if module not in modules:
            modules.append(module)
    return modules


def _run_diagnostics(workspace: Path, files: list[str]) -> str:
    py = os.environ.get("PY") or shutil.which("python3.13") or sys.executable
    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    modules = _test_modules_for(files)
    commands: list[list[str]] = []
    if modules:
        commands.append([py, "-m", "unittest", *modules])
    commands.append([str(workspace / "verify.sh")])

    parts: list[str] = []
    for cmd in commands:
        parts.append("$ " + " ".join(cmd))
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workspace),
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            parts.append(f"returncode={proc.returncode}")
            parts.append(proc.stdout)
            parts.append(proc.stderr)
        except Exception as exc:
            parts.append(f"diagnostic command failed: {type(exc).__name__}: {exc}")
    return "\n".join(parts)


def _repair_task_text(original_task: str, diagnostics: str, allowed_files: list[str], attempt: int) -> str:
    return f"""Repair attempt {attempt}.

You are repairing the previous implementation of this narrow task.

Rules:
- Modify ONLY the allowed files listed below.
- Do not modify strategy, roadmap, Ralph review, or architecture vision docs.
- Do not weaken or delete tests to make them pass.
- Prefer the smallest code change that satisfies the original task and existing tests.
- Preserve public APIs unless the original task explicitly required changing them.
- Reply only with full file blocks and === DONE ===, exactly as instructed by the runner.

ALLOWED FILES:
{chr(10).join(f"- {path}" for path in allowed_files)}

ORIGINAL TASK:
{original_task}

FAILURE OUTPUT:
{diagnostics[-12000:]}
"""


def _rescue_task_text(
    original_task: str,
    diagnostics: str,
    allowed_files: list[str],
    wave_tasks: list[dict[str, Any]],
    failed_task_id: str,
    attempt: int,
) -> str:
    wave_plan = "\n".join(f"- {task['id']}: {task.get('title', '')}" for task in wave_tasks)
    return f"""Wave rescue attempt {attempt}.

The normal implementation and narrow repairs for {failed_task_id} still failed.
You are allowed to repair the current task and the wave outputs that feed it.

Rules:
- Modify ONLY the allowed files listed below.
- Do not modify strategy, roadmap, Ralph review, or architecture vision docs.
- Do not weaken or delete tests to make them pass.
- Prefer the smallest integrated fix across the current wave outputs.
- Preserve public APIs unless the failure shows they are inconsistent.
- If the failure is caused by a prior wave output, fix it only if that file is in ALLOWED FILES.
- Reply only with full file blocks and === DONE ===, exactly as instructed by the runner.

WAVE TASKS THROUGH THE FAILURE:
{wave_plan}

ALLOWED FILES:
{chr(10).join(f"- {path}" for path in allowed_files)}

ORIGINAL FAILED TASK:
{original_task}

FAILURE OUTPUT:
{diagnostics[-16000:]}
"""


def _run_task(
    workspace: Path,
    task: dict[str, Any],
    model: str,
    default_max_tokens: int,
    dry_run: bool,
    stream: bool,
    log_path: Path,
    response_path: Path,
    allowed_output_files: list[str] | None = None,
) -> int:
    cmd = [
        sys.executable,
        "tools/deepseek_runner.py",
        "--workspace",
        str(workspace),
        "--task-file",
        task["task_file"],
        "--model",
        model,
        "--max-output-tokens",
        str(task.get("max_output_tokens", default_max_tokens)),
        "--save-response",
        str(response_path),
    ]
    files = task.get("files", [])
    globs = task.get("globs", [])
    if files:
        cmd.append("--files")
        cmd.extend(files)
    if globs:
        cmd.append("--globs")
        cmd.extend(globs)
    if dry_run:
        cmd.append("--dry-run")
    if stream:
        cmd.append("--stream")
    if allowed_output_files:
        cmd.append("--allowed-output-files")
        cmd.extend(allowed_output_files)

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"=== {task['id']} START {_now()} ===\n")
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(workspace),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        returncode = proc.wait()
        log.write(f"=== {task['id']} END {_now()} code={returncode} ===\n")
        log.flush()
        return returncode


def _wave_output_files_through(tasks: list[dict[str, Any]], index: int) -> list[str]:
    files: list[str] = []
    for task in tasks[: index + 1]:
        files.extend(task.get("output_files", []))
    return files


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro"))
    parser.add_argument("--max-output-tokens", type=int, default=32000)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--progress-file", type=Path, default=Path("logs/deepseek_progress.json"))
    parser.add_argument("--summary-file", type=Path, default=Path("logs/deepseek_progress.tsv"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--repair-attempts", type=int, default=0)
    parser.add_argument("--rescue-attempts", type=int, default=0)
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    manifest_path = (workspace / args.manifest).resolve() if not args.manifest.is_absolute() else args.manifest.resolve()
    progress_path = (workspace / args.progress_file).resolve() if not args.progress_file.is_absolute() else args.progress_file.resolve()
    summary_path = (workspace / args.summary_file).resolve() if not args.summary_file.is_absolute() else args.summary_file.resolve()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tasks = _select_tasks(manifest["tasks"], args.start, args.end)
    if not tasks:
        print("No tasks selected.", file=sys.stderr)
        return 2

    if args.plan_only:
        print(f"wave: {manifest.get('wave', 'unknown')}")
        for task in tasks:
            print(f"{task['id']}\t{task.get('title', '')}\t{task['task_file']}")
        return 0

    _load_dotenv(workspace)
    if not os.environ.get("DEEPSEEK_API") and not os.environ.get("DEEPSEEK_API_KEY"):
        print("DEEPSEEK_API or DEEPSEEK_API_KEY must be set.", file=sys.stderr)
        return 2

    progress = _initial_progress(manifest, tasks)
    progress["status"] = "running"
    _write_json(progress_path, progress)
    _append_tsv(summary_path, ["time", "wave", "task", "status", "returncode", "log"])

    for index, task in enumerate(tasks):
        task_id = task["id"]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_path = workspace / "logs" / f"deepseek_{manifest.get('wave', 'wave')}_{task_id}_{stamp}.log"
        response_path = workspace / "logs" / f"{task_id}_response.txt"
        progress.update(
            {
                "updated_at": _now(),
                "current_task": task_id,
                "current_title": task.get("title", ""),
                "current_log": str(log_path.relative_to(workspace)),
                "current_response": str(response_path.relative_to(workspace)),
            }
        )
        _update_task(
            progress,
            task_id,
            status="running",
            log=str(log_path.relative_to(workspace)),
            response=str(response_path.relative_to(workspace)),
            started_at=_now(),
        )
        _write_json(progress_path, progress)

        started_at = _now()
        code = _run_task(
            workspace=workspace,
            task=task,
            model=args.model,
            default_max_tokens=args.max_output_tokens,
            dry_run=args.dry_run,
            stream=args.stream or os.environ.get("DEEPSEEK_STREAM", "").lower() in {"1", "true", "yes", "on"},
            log_path=log_path,
            response_path=response_path,
            allowed_output_files=task.get("output_files"),
        )
        ended_at = _now()

        repair_logs: list[str] = []
        repair_attempts_used = 0
        all_context_files = sorted(set(task.get("files", []) + task.get("globs", []) + task.get("output_files", [])))
        all_written_files = _written_files_from_log(log_path)

        while code != 0 and repair_attempts_used < args.repair_attempts:
            repair_attempts_used += 1
            touched = sorted(set(all_context_files + all_written_files))
            diagnostics = _run_diagnostics(workspace, touched)
            repair_task_path = workspace / "logs" / f"{task_id}_repair_attempt_{repair_attempts_used}.md"
            repair_task_path.write_text(
                _repair_task_text(
                    original_task=(workspace / task["task_file"]).read_text(encoding="utf-8"),
                    diagnostics=diagnostics + "\n\nPREVIOUS TASK LOG TAIL:\n" + _tail_text(log_path),
                    allowed_files=touched,
                    attempt=repair_attempts_used,
                ),
                encoding="utf-8",
            )
            repair_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            repair_log_path = workspace / "logs" / f"deepseek_{manifest.get('wave', 'wave')}_{task_id}_repair{repair_attempts_used}_{repair_stamp}.log"
            repair_response_path = workspace / "logs" / f"{task_id}_repair{repair_attempts_used}_response.txt"
            repair_logs.append(str(repair_log_path.relative_to(workspace)))
            progress.update(
                {
                    "updated_at": _now(),
                    "current_task": task_id,
                    "current_title": f"{task.get('title', '')} repair {repair_attempts_used}/{args.repair_attempts}",
                    "current_log": str(repair_log_path.relative_to(workspace)),
                    "current_response": str(repair_response_path.relative_to(workspace)),
                }
            )
            _update_task(
                progress,
                task_id,
                status="repairing",
                repair_attempt=repair_attempts_used,
                repair_logs=repair_logs,
            )
            _write_json(progress_path, progress)
            repair_task = dict(task)
            repair_task["task_file"] = str(repair_task_path.relative_to(workspace))
            repair_task["files"] = touched
            repair_task["globs"] = []
            repair_task["output_files"] = touched
            code = _run_task(
                workspace=workspace,
                task=repair_task,
                model=args.model,
                default_max_tokens=args.max_output_tokens,
                dry_run=args.dry_run,
                stream=args.stream or os.environ.get("DEEPSEEK_STREAM", "").lower() in {"1", "true", "yes", "on"},
                log_path=repair_log_path,
                response_path=repair_response_path,
                allowed_output_files=touched,
            )
            all_written_files.extend(_written_files_from_log(repair_log_path))

        rescue_logs: list[str] = []
        rescue_attempts_used = 0
        while code != 0 and rescue_attempts_used < args.rescue_attempts:
            rescue_attempts_used += 1
            rescue_allowed = sorted(
                set(
                    task.get("files", [])
                    + _wave_output_files_through(tasks, index)
                    + all_written_files
                )
            )
            diagnostics = _run_diagnostics(workspace, rescue_allowed)
            rescue_task_path = workspace / "logs" / f"{task_id}_wave_rescue_attempt_{rescue_attempts_used}.md"
            rescue_task_path.write_text(
                _rescue_task_text(
                    original_task=(workspace / task["task_file"]).read_text(encoding="utf-8"),
                    diagnostics=diagnostics + "\n\nPREVIOUS TASK LOG TAIL:\n" + _tail_text(log_path),
                    allowed_files=rescue_allowed,
                    wave_tasks=tasks[: index + 1],
                    failed_task_id=task_id,
                    attempt=rescue_attempts_used,
                ),
                encoding="utf-8",
            )
            rescue_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            rescue_log_path = workspace / "logs" / f"deepseek_{manifest.get('wave', 'wave')}_{task_id}_rescue{rescue_attempts_used}_{rescue_stamp}.log"
            rescue_response_path = workspace / "logs" / f"{task_id}_rescue{rescue_attempts_used}_response.txt"
            rescue_logs.append(str(rescue_log_path.relative_to(workspace)))
            progress.update(
                {
                    "updated_at": _now(),
                    "current_task": task_id,
                    "current_title": f"{task.get('title', '')} wave rescue {rescue_attempts_used}/{args.rescue_attempts}",
                    "current_log": str(rescue_log_path.relative_to(workspace)),
                    "current_response": str(rescue_response_path.relative_to(workspace)),
                }
            )
            _update_task(
                progress,
                task_id,
                status="rescuing",
                rescue_attempt=rescue_attempts_used,
                rescue_logs=rescue_logs,
            )
            _write_json(progress_path, progress)
            rescue_task = dict(task)
            rescue_task["task_file"] = str(rescue_task_path.relative_to(workspace))
            rescue_task["files"] = rescue_allowed
            rescue_task["globs"] = []
            rescue_task["output_files"] = rescue_allowed
            code = _run_task(
                workspace=workspace,
                task=rescue_task,
                model=args.model,
                default_max_tokens=args.max_output_tokens,
                dry_run=args.dry_run,
                stream=args.stream or os.environ.get("DEEPSEEK_STREAM", "").lower() in {"1", "true", "yes", "on"},
                log_path=rescue_log_path,
                response_path=rescue_response_path,
                allowed_output_files=rescue_allowed,
            )
            all_written_files.extend(_written_files_from_log(rescue_log_path))

        ended_at = _now()
        status = "completed" if code == 0 else "failed"
        _update_task(
            progress,
            task_id,
            status=status,
            returncode=code,
            started_at=started_at,
            ended_at=ended_at,
            repair_attempts_used=repair_attempts_used,
            repair_logs=repair_logs,
            rescue_attempts_used=rescue_attempts_used,
            rescue_logs=rescue_logs,
        )
        if code == 0:
            progress["completed"] = index + 1
        else:
            progress["failed"] = progress.get("failed", 0) + 1
            progress["status"] = "failed"
        progress["updated_at"] = _now()
        _write_json(progress_path, progress)
        _append_tsv(
            summary_path,
            [_now(), manifest.get("wave", "unknown"), task_id, status, str(code), str(log_path.relative_to(workspace))],
        )
        if code != 0:
            print(f"{task_id} failed; stopping wave.", file=sys.stderr)
            return code

    progress["status"] = "completed"
    progress["updated_at"] = _now()
    progress["current_task"] = ""
    progress["current_title"] = ""
    _write_json(progress_path, progress)
    return 0


if __name__ == "__main__":
    sys.exit(main())
