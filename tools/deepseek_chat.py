#!/usr/bin/env python3
"""Small interactive DeepSeek chat client for the VM.

This is intentionally separate from the code-task runner. It does not read repo
files, apply patches, or run shell commands; it is just a terminal chat loop.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def _request(
    *,
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    thinking: bool,
    reasoning_effort: str,
    max_tokens: int,
    stream: bool,
) -> str:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if thinking:
        body["thinking"] = {"type": "enabled"}
        body["reasoning_effort"] = reasoning_effort
    else:
        body["thinking"] = {"type": "disabled"}
        body["temperature"] = 0.2

    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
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
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = payload.get("choices") or []
            if not choices:
                continue
            content = (choices[0].get("delta") or {}).get("content") or ""
            if not content:
                continue
            chunks.append(content)
            print(content, end="", flush=True)
    print()
    return "".join(chunks)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="*", help="Optional one-shot prompt.")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro"))
    parser.add_argument("--api-base", default=os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com"))
    parser.add_argument("--thinking", choices=("enabled", "disabled"), default=os.environ.get("DEEPSEEK_THINKING", "enabled"))
    parser.add_argument("--reasoning-effort", default=os.environ.get("DEEPSEEK_REASONING_EFFORT", "high"))
    parser.add_argument("--max-tokens", type=int, default=int(os.environ.get("DEEPSEEK_CHAT_MAX_TOKENS", "4096")))
    parser.add_argument("--no-stream", action="store_true")
    args = parser.parse_args()

    _load_dotenv(args.workspace / ".env")
    api_key = os.environ.get("DEEPSEEK_API") or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("DEEPSEEK_API or DEEPSEEK_API_KEY must be set in env or .env", file=sys.stderr)
        return 2

    messages = [
        {
            "role": "system",
            "content": (
                "You are DeepSeek V4 Pro in a terminal chat. Answer directly. "
                "Do not claim file access or tool access unless the user pasted content."
            ),
        }
    ]
    print(f"DeepSeek chat: model={args.model} thinking={args.thinking} reasoning_effort={args.reasoning_effort}")
    print("Type /exit to quit. This chat does not edit files or run commands.\n")

    if args.prompt:
        user_text = " ".join(args.prompt)
        messages.append({"role": "user", "content": user_text})
        assistant_text = _request(
            api_key=api_key,
            base_url=args.api_base,
            model=args.model,
            messages=messages,
            thinking=args.thinking == "enabled",
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
            stream=not args.no_stream,
        )
        if args.no_stream:
            print(assistant_text)
        return 0

    while True:
        try:
            user_text = input("ds> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            return 0
        messages.append({"role": "user", "content": user_text})
        assistant_text = _request(
            api_key=api_key,
            base_url=args.api_base,
            model=args.model,
            messages=messages,
            thinking=args.thinking == "enabled",
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
            stream=not args.no_stream,
        )
        if args.no_stream:
            print(assistant_text)
        messages.append({"role": "assistant", "content": assistant_text})


if __name__ == "__main__":
    raise SystemExit(main())
