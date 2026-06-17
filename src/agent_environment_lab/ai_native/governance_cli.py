"""
Governance CLI for the AI-native daemon.

Provides a command-line interface for managing the AI-native daemon.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent_environment_lab.ai_native.daemon import AIDaemon


def _get_daemon(root: str) -> AIDaemon:
    """Create and start an AIDaemon for the given root."""
    daemon = AIDaemon(root)
    daemon.start()
    return daemon


def cmd_init(args: argparse.Namespace) -> dict[str, Any]:
    """Initialize a new daemon data directory."""
    root = Path(args.root).resolve()
    daemon = AIDaemon(str(root))
    daemon.start()
    daemon.stop()
    return {"status": "ok", "root": str(root)}


def cmd_status(args: argparse.Namespace) -> dict[str, Any]:
    """Return daemon status."""
    daemon = _get_daemon(args.root)
    try:
        return daemon.status()
    finally:
        daemon.stop()


def cmd_intent_create(args: argparse.Namespace) -> dict[str, Any]:
    """Create a new intent."""
    daemon = _get_daemon(args.root)
    try:
        return daemon.create_intent(
            owner=args.owner,
            goal=args.goal,
            budget=args.budget,
        )
    finally:
        daemon.stop()


def cmd_intent_list(args: argparse.Namespace) -> dict[str, Any]:
    """List all intents."""
    daemon = _get_daemon(args.root)
    try:
        intents = daemon.intents.list()
        return {
            "intents": [
                {
                    "intent_id": c.intent_id,
                    "owner": c.owner,
                    "goal": c.goal,
                    "status": c.status,
                    "budget": c.budget,
                    "created_at": c.created_at,
                }
                for c in intents
            ],
            "count": len(intents),
        }
    finally:
        daemon.stop()


def cmd_capsule_create(args: argparse.Namespace) -> dict[str, Any]:
    """Create a new state capsule."""
    daemon = _get_daemon(args.root)
    try:
        return daemon.create_capsule(
            owner=args.owner,
            title=args.title,
            intent_id=args.intent_id,
        )
    finally:
        daemon.stop()


def cmd_grant_issue(args: argparse.Namespace) -> dict[str, Any]:
    """Issue a capability grant."""
    daemon = _get_daemon(args.root)
    try:
        return daemon.grant(
            intent_id=args.intent_id,
            subject=args.subject,
            adapter=args.adapter,
            allowed_actions=(args.action,),
        )
    finally:
        daemon.stop()


def cmd_affordances_discover(args: argparse.Namespace) -> dict[str, Any]:
    """Discover affordances."""
    daemon = _get_daemon(args.root)
    try:
        affordances = daemon.discover_affordances(root=args.scan_root)
        return {"affordances": affordances, "count": len(affordances)}
    finally:
        daemon.stop()


def cmd_tick(args: argparse.Namespace) -> dict[str, Any]:
    """Perform a daemon tick."""
    daemon = _get_daemon(args.root)
    try:
        return daemon.tick(intent_id=args.intent_id)
    finally:
        daemon.stop()


def main(argv: list[str] | None = None) -> int:
    """Main entry point for the governance CLI."""
    parser = argparse.ArgumentParser(
        description="AI-native daemon governance CLI",
    )
    parser.add_argument(
        "--root",
        default="./aid_data",
        help="Root directory for daemon data (default: ./aid_data)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # init
    init_parser = subparsers.add_parser("init", help="Initialize daemon data directory")
    init_parser.add_argument("--root", required=True, help="Root directory for daemon data")

    # status
    status_parser = subparsers.add_parser("status", help="Show daemon status")
    status_parser.add_argument("--root", required=True, help="Root directory for daemon data")

    # intent
    intent_parser = subparsers.add_parser("intent", help="Manage intents")
    intent_sub = intent_parser.add_subparsers(dest="intent_command", required=True)

    intent_create_parser = intent_sub.add_parser("create", help="Create a new intent")
    intent_create_parser.add_argument("--root", required=True, help="Root directory for daemon data")
    intent_create_parser.add_argument("--owner", required=True, help="Owner of the intent")
    intent_create_parser.add_argument("--goal", required=True, help="Goal of the intent")
    intent_create_parser.add_argument("--budget", type=float, default=None, help="Budget for the intent")

    intent_list_parser = intent_sub.add_parser("list", help="List all intents")
    intent_list_parser.add_argument("--root", required=True, help="Root directory for daemon data")

    # capsule
    capsule_parser = subparsers.add_parser("capsule", help="Manage state capsules")
    capsule_sub = capsule_parser.add_subparsers(dest="capsule_command", required=True)

    capsule_create_parser = capsule_sub.add_parser("create", help="Create a new state capsule")
    capsule_create_parser.add_argument("--root", required=True, help="Root directory for daemon data")
    capsule_create_parser.add_argument("--owner", required=True, help="Owner of the capsule")
    capsule_create_parser.add_argument("--title", required=True, help="Title of the capsule")
    capsule_create_parser.add_argument("--intent-id", default=None, help="Intent ID to associate")

    # grant
    grant_parser = subparsers.add_parser("grant", help="Manage capability grants")
    grant_sub = grant_parser.add_subparsers(dest="grant_command", required=True)

    grant_issue_parser = grant_sub.add_parser("issue", help="Issue a capability grant")
    grant_issue_parser.add_argument("--root", required=True, help="Root directory for daemon data")
    grant_issue_parser.add_argument("--intent-id", required=True, help="Intent ID to bind the grant")
    grant_issue_parser.add_argument("--subject", required=True, help="Subject of the grant")
    grant_issue_parser.add_argument("--adapter", default="*", help="Adapter name (default: *)")
    grant_issue_parser.add_argument("--action", default="*", help="Allowed action (default: *)")

    # affordances
    affordances_parser = subparsers.add_parser("affordances", help="Discover affordances")
    affordances_sub = affordances_parser.add_subparsers(dest="affordances_command", required=True)

    affordances_discover_parser = affordances_sub.add_parser("discover", help="Discover affordances")
    affordances_discover_parser.add_argument("--root", required=True, help="Root directory for daemon data")
    affordances_discover_parser.add_argument("--scan-root", default=None, help="Root path to scan for affordances")

    # tick
    tick_parser = subparsers.add_parser("tick", help="Perform a daemon tick")
    tick_parser.add_argument("--root", required=True, help="Root directory for daemon data")
    tick_parser.add_argument("--intent-id", default=None, help="Intent ID to report on")

    args = parser.parse_args(argv)

    try:
        if args.command == "init":
            result = cmd_init(args)
        elif args.command == "status":
            result = cmd_status(args)
        elif args.command == "intent":
            if args.intent_command == "create":
                result = cmd_intent_create(args)
            elif args.intent_command == "list":
                result = cmd_intent_list(args)
            else:
                result = {"error": f"Unknown intent command: {args.intent_command}"}
        elif args.command == "capsule":
            if args.capsule_command == "create":
                result = cmd_capsule_create(args)
            else:
                result = {"error": f"Unknown capsule command: {args.capsule_command}"}
        elif args.command == "grant":
            if args.grant_command == "issue":
                result = cmd_grant_issue(args)
            else:
                result = {"error": f"Unknown grant command: {args.grant_command}"}
        elif args.command == "affordances":
            if args.affordances_command == "discover":
                result = cmd_affordances_discover(args)
            else:
                result = {"error": f"Unknown affordances command: {args.affordances_command}"}
        elif args.command == "tick":
            result = cmd_tick(args)
        else:
            result = {"error": f"Unknown command: {args.command}"}

        print(json.dumps(result, indent=2, default=str))
        return 0 if "error" not in result else 1

    except Exception as e:
        print(json.dumps({"error": str(e)}, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
