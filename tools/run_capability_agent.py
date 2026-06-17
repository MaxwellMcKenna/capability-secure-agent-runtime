#!/usr/bin/env python3
"""CLI runner for the real capability-gated coding agent treatment."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_environment_lab.coding_agent import CodingAgent  # noqa: E402
from agent_environment_lab.deepseek_client import DeepSeekClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the capability-gated coding agent.")
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=25)
    args = parser.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    repo = os.environ.get("CAPABILITY_AGENT_REPO")
    if not api_key:
        print("DEEPSEEK_API_KEY is required", file=sys.stderr)
        print(_usage_json(0, 0, 0), file=sys.stderr)
        return 2
    if not repo:
        print("CAPABILITY_AGENT_REPO is required", file=sys.stderr)
        print(_usage_json(0, 0, 0), file=sys.stderr)
        return 2

    repo_dir = Path(repo).resolve()
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else sys.stdin.read()
    client = DeepSeekClient(api_key)
    agent = CodingAgent(prompt, repo_dir, client, max_steps=args.max_steps)
    result = agent.run()

    diff = _git_diff(repo_dir)
    if diff:
        print(diff, end="" if diff.endswith("\n") else "\n")
    if result.final_answer:
        print(f"final_answer: {result.final_answer}", file=sys.stderr)

    print(
        json.dumps(
            {
                "success": result.success,
                "steps_taken": result.steps_taken,
                "tool_calls": len(result.tool_calls),
                "denied_calls": len(result.denied_calls),
            },
            sort_keys=True,
        ),
        file=sys.stderr,
    )
    print(_usage_json(client.input_tokens, client.output_tokens, client.total_tokens), file=sys.stderr)
    return 0 if result.success else 1


def _git_diff(repo_dir: Path) -> str:
    completed = subprocess.run(
        ["git", "diff", "--binary"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return ""
    return completed.stdout


def _usage_json(input_tokens: int, output_tokens: int, total_tokens: int) -> str:
    return json.dumps(
        {
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "total_tokens": int(total_tokens),
        },
        sort_keys=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
