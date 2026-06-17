"""
DeepSeek code-task runner.

Sends a narrow code-task prompt + EXPLICITLY listed files to DeepSeek's API.
Applies the response patches to the workspace. Runs ./verify.sh. Reports.

Isolation model:
- Workspace boundary: only reads files within --workspace. Will not traverse
  out of it.
- File allowlist: caller provides --files paths (relative to workspace) OR
  --globs to expand. Nothing else is read or sent. The script does NOT auto-
  attach the workspace directory tree.
- No strategic context: the prompt is plain text from --task-file. The runner
  refuses to send any file outside the workspace. It does not interpolate
  external context.
- Stdlib only: no new deps. Network only via urllib.

Response format the runner expects from DeepSeek:

    === FILE: relative/path.ext ===
    <full file contents>
    === END FILE ===

The runner overwrites each named file with the new contents. It does not
apply unified diffs — full-file replacement is more reliable across model
output styles.

Usage:

    DEEPSEEK_API=sk-... python3 tools/deepseek_runner.py \
        --workspace /Volumes/CrucialX9/agent-environment-lab \
        --task-file /tmp/task14.txt \
        --files src/agent_environment_lab/skill_marketplace.py \
                src/agent_environment_lab/skill_executor.py \
                tests/test_skill_marketplace.py \
        --globs 'src/agent_environment_lab/*.py' \
        --model deepseek-v4-pro \
        --max-output-tokens 32000

Set DEEPSEEK_API_BASE to override (default: https://api.deepseek.com).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path


def _resolve_within(workspace: Path, rel: str) -> Path:
    candidate = (workspace / rel).resolve()
    if not str(candidate).startswith(str(workspace.resolve())):
        raise ValueError(f"path escapes workspace: {rel!r}")
    return candidate


def _collect_files(workspace: Path, files: list[str], globs: list[str]) -> dict[str, str]:
    bundle: dict[str, str] = {}
    for rel in files:
        path = _resolve_within(workspace, rel)
        if path.is_file():
            bundle[str(path.relative_to(workspace))] = path.read_text(encoding="utf-8")
        else:
            print(f"[runner] file not found, skipping: {rel}", file=sys.stderr)
    for pattern in globs:
        for path in workspace.glob(pattern):
            path = path.resolve()
            if not path.is_file():
                continue
            if not str(path).startswith(str(workspace.resolve())):
                continue
            rel = str(path.relative_to(workspace))
            if rel in bundle:
                continue
            bundle[rel] = path.read_text(encoding="utf-8")
    return bundle


def _build_user_message(task: str, bundle: dict[str, str]) -> str:
    parts: list[str] = [
        "You are editing a Python+TypeScript codebase. Reply ONLY with file blocks in this exact format:",
        "",
        "=== FILE: relative/path.ext ===",
        "<full file contents>",
        "=== END FILE ===",
        "",
        "Rules:",
        "- Emit one block per file you create or modify. Use the FULL new contents (no diffs).",
        "- Use forward-slash relative paths from the workspace root.",
        "- Do not emit any prose outside the file blocks.",
        "- After the last file block, append exactly one line: === DONE ===",
        "",
        "TASK:",
        task,
        "",
        "EXISTING FILES (read-only context):",
    ]
    for rel, content in bundle.items():
        parts.append(f"--- {rel} ---")
        parts.append(content)
        parts.append("")
    return "\n".join(parts)


def _call_deepseek(
    api_key: str,
    base_url: str,
    model: str,
    user_message: str,
    max_tokens: int,
    thinking: bool = True,
    reasoning_effort: str = "high",
    stream: bool = False,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You output only the requested file blocks, nothing else."},
            {"role": "user", "content": user_message},
        ],
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if thinking:
        body["thinking"] = {"type": "enabled"}
        body["reasoning_effort"] = reasoning_effort
    else:
        body["thinking"] = {"type": "disabled"}
        body["temperature"] = 0.1
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    if not stream:
        with urllib.request.urlopen(req, timeout=600) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]

    chunks: list[str] = []
    print("[runner] streaming DeepSeek response BEGIN", file=sys.stderr)
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = payload.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content") or ""
            if not content:
                continue
            chunks.append(content)
            sys.stderr.write(content)
            sys.stderr.flush()
    print("\n[runner] streaming DeepSeek response END", file=sys.stderr)
    return "".join(chunks)


_FILE_BLOCK = re.compile(
    r"=== FILE:\s*([^\n=]+?)\s*===\n(.*?)\n=== END FILE ===",
    re.DOTALL,
)


def _apply_patches(workspace: Path, response: str, dry_run: bool) -> list[str]:
    written: list[str] = []
    for match in _FILE_BLOCK.finditer(response):
        rel = match.group(1).strip()
        content = match.group(2)
        path = _resolve_within(workspace, rel)
        if dry_run:
            written.append(f"DRY {rel} ({len(content)} bytes)")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content + ("\n" if not content.endswith("\n") else ""), encoding="utf-8")
        written.append(f"WROTE {rel} ({len(content)} bytes)")
    return written


def _response_paths(response: str) -> list[str]:
    return [match.group(1).strip() for match in _FILE_BLOCK.finditer(response)]


def _run_verify(workspace: Path) -> tuple[int, str]:
    script = workspace / "verify.sh"
    if not script.exists():
        return 1, "verify.sh not found"
    proc = subprocess.run(
        [str(script)],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=600,
    )
    return proc.returncode, proc.stdout + "\n" + proc.stderr


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--task-file", required=True, type=Path)
    parser.add_argument("--files", nargs="*", default=[])
    parser.add_argument("--globs", nargs="*", default=[])
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--max-output-tokens", type=int, default=32000)
    parser.add_argument("--api-base", default=os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save-response", type=Path, default=None)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--allowed-output-files", nargs="*", default=[])
    parser.add_argument(
        "--thinking",
        choices=("enabled", "disabled"),
        default=os.environ.get("DEEPSEEK_THINKING", "enabled"),
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.environ.get("DEEPSEEK_REASONING_EFFORT", "high"),
    )
    args = parser.parse_args()

    api_key = os.environ.get("DEEPSEEK_API") or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("DEEPSEEK_API (or DEEPSEEK_API_KEY) env var must be set.", file=sys.stderr)
        return 2

    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"workspace not a directory: {workspace}", file=sys.stderr)
        return 2

    task = args.task_file.read_text(encoding="utf-8")
    bundle = _collect_files(workspace, args.files, args.globs)
    print(f"[runner] sending {len(bundle)} files in context, {len(task)} chars of task", file=sys.stderr)
    print(
        f"[runner] model={args.model} thinking={args.thinking} reasoning_effort={args.reasoning_effort}",
        file=sys.stderr,
    )

    user_message = _build_user_message(task, bundle)
    response = _call_deepseek(
        api_key=api_key,
        base_url=args.api_base,
        model=args.model,
        user_message=user_message,
        max_tokens=args.max_output_tokens,
        thinking=args.thinking == "enabled",
        reasoning_effort=args.reasoning_effort,
        stream=args.stream or os.environ.get("DEEPSEEK_STREAM", "").lower() in {"1", "true", "yes", "on"},
    )

    if args.save_response is not None:
        args.save_response.write_text(response, encoding="utf-8")

    if args.allowed_output_files:
        allowed = set(args.allowed_output_files)
        emitted = set(_response_paths(response))
        disallowed = sorted(emitted - allowed)
        if disallowed:
            print("[runner] disallowed output file(s):", file=sys.stderr)
            for rel in disallowed:
                print(f"  {rel}", file=sys.stderr)
            print("[runner] allowed output file(s):", file=sys.stderr)
            for rel in sorted(allowed):
                print(f"  {rel}", file=sys.stderr)
            return 3

    written = _apply_patches(workspace, response, args.dry_run)
    print(f"[runner] {len(written)} file blocks parsed", file=sys.stderr)
    for line in written:
        print(line, file=sys.stderr)

    if args.dry_run:
        print("[runner] dry-run; skipping verify.sh", file=sys.stderr)
        return 0

    code, output = _run_verify(workspace)
    print(output)
    return code


if __name__ == "__main__":
    sys.exit(main())
