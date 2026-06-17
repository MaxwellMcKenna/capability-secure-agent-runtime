"""Small shell CLI for the in-memory mcpfs namespace."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from agent_environment_lab.adapters import FixtureAdapter
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.domains.triage import triage_definitions
from agent_environment_lab.domains.triage.policies import triage_policies
from agent_environment_lab.event_store import EventStore
from agent_environment_lab.mcpfs import Mcpfs, McpfsError
from agent_environment_lab.mcpfs_adapters import MemoryAdapter, mount_mcpfs
from agent_environment_lab.models import Entity
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mcpfs", description="Read and write the mcpfs namespace.")
    sub = parser.add_subparsers(dest="command", required=True)

    ls = sub.add_parser("ls", help="list a directory")
    ls.add_argument("path")

    cat = sub.add_parser("cat", help="read a file")
    cat.add_argument("path")
    cat.add_argument("--capability", dest="capability_token")

    stat = sub.add_parser("stat", help="stat a node")
    stat.add_argument("path")

    write = sub.add_parser("write", help="write stdin to a file")
    write.add_argument("path")
    write.add_argument("--capability", dest="capability_token")

    invoke = sub.add_parser("invoke", help="invoke a tool through its /invoke file")
    invoke.add_argument("path")
    invoke.add_argument("--capability", dest="capability_token")
    invoke.add_argument("--args", default="{}")
    return parser


def main(argv: list[str] | None = None, *, fs: Mcpfs | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    fs = fs or build_default_mcpfs()

    try:
        if args.command == "ls":
            for name in fs.ls(args.path):
                print(name)
            return 0

        if args.command == "cat":
            _print_content(fs.cat(args.path, args.capability_token))
            return 0

        if args.command == "stat":
            print(json.dumps(fs.stat(args.path), indent=2, sort_keys=True))
            return 0

        if args.command == "write":
            fs.write(args.path, sys.stdin.read(), args.capability_token)
            return 0

        if args.command == "invoke":
            path = args.path.rstrip("/")
            if not path.endswith("/invoke"):
                path = f"{path}/invoke"
            fs.write(path, args.args, args.capability_token)
            _print_content(fs.cat(path))
            return 0
    except (McpfsError, PermissionError, ValueError, json.JSONDecodeError) as exc:
        print(f"mcpfs: {exc}", file=sys.stderr)
        return 2

    parser.error(f"unknown command: {args.command}")
    return 2


def build_default_mcpfs() -> Mcpfs:
    """Build a disposable local namespace for CLI exploration and tests."""
    temp_dir = Path(tempfile.mkdtemp(prefix="mcpfs-cli-"))
    store = EventStore(temp_dir / "events.jsonl")
    gate = CapabilityGate()
    fixture = FixtureAdapter([
        Entity(
            entity_id="msg_cli_001",
            entity_type="message",
            attrs={
                "incoming": True,
                "from": "cli@example.test",
                "subject": "CLI fixture",
                "body": "fixture",
                "triaged": False,
            },
        )
    ])
    fixture.action_definitions = triage_definitions  # type: ignore[attr-defined]
    fixture.policy_rules = triage_policies  # type: ignore[attr-defined]
    runtime = PersistentRuntime(
        event_store=store,
        adapters=[AdapterConfig(fixture)],
        capability_gate=gate,
        weight_profile_path=temp_dir / "weights.json",
    )
    runtime.run_once()
    return mount_mcpfs(runtime, gate, event_store=store, memory=MemoryAdapter())


def _print_content(content: bytes | str) -> None:
    if isinstance(content, bytes):
        sys.stdout.buffer.write(content)
    else:
        print(content, end="" if content.endswith("\n") else "\n")


if __name__ == "__main__":
    raise SystemExit(main())
