#!/usr/bin/env python3
"""Run multiple DeepSeek wave manifests back to back.

This is intentionally a thin orchestrator over run_deepseek_manifest.py. The
single-wave runner keeps the tight task/file allowlist and repair behavior; this
script adds only cross-wave progress and stop conditions.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_dotenv(workspace: Path) -> None:
    env_path = workspace / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def _run_streamed(cmd: list[str], workspace: Path) -> int:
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
    return proc.wait()


def _run_verify(workspace: Path) -> tuple[int, str]:
    script = workspace / "verify.sh"
    if not script.exists():
        return 1, "verify.sh not found"
    try:
        proc = subprocess.run(
            [str(script)],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=900,
        )
    except Exception as exc:
        return 1, f"verify failed to run: {type(exc).__name__}: {exc}"
    return proc.returncode, proc.stdout + "\n" + proc.stderr


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--start-wave", type=int, default=11)
    parser.add_argument("--end-wave", type=int, default=19)
    parser.add_argument(
        "--start-task",
        default=None,
        help="Optional DS-### task id to resume from in the first wave only.",
    )
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro"))
    parser.add_argument("--max-output-tokens", type=int, default=32000)
    parser.add_argument("--repair-attempts", type=int, default=int(os.environ.get("DEEPSEEK_REPAIR_ATTEMPTS", "5")))
    parser.add_argument("--rescue-attempts", type=int, default=int(os.environ.get("DEEPSEEK_RESCUE_ATTEMPTS", "2")))
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--continue-on-failure", action="store_true")
    parser.add_argument("--progress-file", type=Path, default=Path("logs/deepseek_autopilot_progress.json"))
    parser.add_argument("--wave-progress-file", type=Path, default=Path("logs/deepseek_progress.json"))
    parser.add_argument("--summary-file", type=Path, default=Path("logs/deepseek_progress.tsv"))
    parser.add_argument("--no-final-verify", action="store_true")
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    progress_path = (workspace / args.progress_file).resolve() if not args.progress_file.is_absolute() else args.progress_file
    wave_progress = (workspace / args.wave_progress_file).resolve() if not args.wave_progress_file.is_absolute() else args.wave_progress_file
    summary_file = (workspace / args.summary_file).resolve() if not args.summary_file.is_absolute() else args.summary_file

    _load_dotenv(workspace)
    if not os.environ.get("DEEPSEEK_API") and not os.environ.get("DEEPSEEK_API_KEY"):
        print("DEEPSEEK_API or DEEPSEEK_API_KEY must be set.", file=sys.stderr)
        return 2

    py = shutil.which("python3") or sys.executable
    waves = list(range(args.start_wave, args.end_wave + 1))
    progress: dict[str, Any] = {
        "status": "running",
        "started_at": _now(),
        "updated_at": _now(),
        "runner_pid": os.getpid(),
        "start_wave": args.start_wave,
        "end_wave": args.end_wave,
        "start_task": args.start_task,
        "completed_waves": 0,
        "failed_waves": 0,
        "current_wave": None,
        "current_manifest": "",
        "wave_progress_file": str(wave_progress.relative_to(workspace)),
        "waves": [
            {"wave": wave, "status": "pending", "returncode": None, "manifest": f"deepseek_tasks/AI_NATIVE_WAVE{wave}_MANIFEST.json"}
            for wave in waves
        ],
    }
    _write_json(progress_path, progress)

    exit_code = 0
    for wave in waves:
        manifest = workspace / "deepseek_tasks" / f"AI_NATIVE_WAVE{wave}_MANIFEST.json"
        wave_record = next(item for item in progress["waves"] if item["wave"] == wave)
        if not manifest.is_file():
            wave_record.update({"status": "missing", "returncode": 2})
            progress.update({"updated_at": _now(), "current_wave": wave, "current_manifest": str(manifest.relative_to(workspace))})
            _write_json(progress_path, progress)
            message = f"missing manifest for wave {wave}: {manifest.relative_to(workspace)}"
            if args.skip_missing:
                print(message)
                continue
            print(message, file=sys.stderr)
            progress["status"] = "failed"
            progress["failed_waves"] = progress.get("failed_waves", 0) + 1
            _write_json(progress_path, progress)
            return 2

        progress.update({"updated_at": _now(), "current_wave": wave, "current_manifest": str(manifest.relative_to(workspace))})
        wave_record.update({"status": "running", "started_at": _now()})
        _write_json(progress_path, progress)

        cmd = [
            py,
            "tools/run_deepseek_manifest.py",
            "--workspace",
            str(workspace),
            "--manifest",
            str(manifest.relative_to(workspace)),
            "--model",
            args.model,
            "--max-output-tokens",
            str(args.max_output_tokens),
            "--repair-attempts",
            str(args.repair_attempts),
            "--rescue-attempts",
            str(args.rescue_attempts),
            "--progress-file",
            str(wave_progress.relative_to(workspace)),
            "--summary-file",
            str(summary_file.relative_to(workspace)),
        ]
        if args.start_task and wave == args.start_wave:
            cmd.extend(["--start", args.start_task])
        if args.stream or os.environ.get("DEEPSEEK_STREAM", "").lower() in {"1", "true", "yes", "on"}:
            cmd.append("--stream")

        code = _run_streamed(cmd, workspace)
        wave_record.update({"status": "completed" if code == 0 else "failed", "returncode": code, "ended_at": _now()})
        progress["updated_at"] = _now()
        if code == 0:
            progress["completed_waves"] = progress.get("completed_waves", 0) + 1
        else:
            progress["failed_waves"] = progress.get("failed_waves", 0) + 1
            exit_code = code
        _write_json(progress_path, progress)

        if code != 0 and not args.continue_on_failure:
            print(f"wave {wave} failed; stopping autopilot for Codex review.", file=sys.stderr)
            progress["status"] = "failed"
            _write_json(progress_path, progress)
            return code

    if not args.no_final_verify:
        progress.update({"status": "final_verify", "updated_at": _now(), "current_wave": None})
        _write_json(progress_path, progress)
        code, output = _run_verify(workspace)
        verify_log = workspace / "logs" / f"deepseek_autopilot_final_verify_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.log"
        verify_log.write_text(output, encoding="utf-8")
        progress["final_verify"] = {
            "returncode": code,
            "log": str(verify_log.relative_to(workspace)),
        }
        if code != 0:
            exit_code = code
            progress["status"] = "failed"
        else:
            progress["status"] = "completed" if exit_code == 0 else "completed_with_wave_failures"
        progress["updated_at"] = _now()
        _write_json(progress_path, progress)
        print(output)
    else:
        progress["status"] = "completed" if exit_code == 0 else "completed_with_wave_failures"
        progress["updated_at"] = _now()
        progress["current_wave"] = None
        _write_json(progress_path, progress)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
