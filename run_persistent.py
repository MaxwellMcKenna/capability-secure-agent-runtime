#!/usr/bin/env python3
"""
Persistent runtime entry point.

Starts the always-on environment: polls adapters, plans continuously,
stages or auto-commits decisions. State is persisted to an event log
and rebuilt on restart.

Usage:
    # Run with CRM adapter (default)
    python run_persistent.py

    # Single tick (poll once, plan once, exit)
    python run_persistent.py --once

    # Custom poll interval and auto-commit threshold
    python run_persistent.py --poll-interval 30 --auto-commit-threshold 20

    # With GitHub adapter (read-only)
    python run_persistent.py --github anthropics/claude-code

    # Custom event log path
    python run_persistent.py --event-log /tmp/env-events.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from agent_environment_lab.adapters import (
    CRMAdapter, GitHubAdapter, GmailPollingAdapter, CalendarPollingAdapter,
)
from agent_environment_lab.event_store import EventStore
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime


DEFAULT_EVENT_LOG = Path(__file__).resolve().parent / "data" / "events.jsonl"


def build_runtime(args: argparse.Namespace) -> PersistentRuntime:
    event_store = EventStore(Path(args.event_log))

    adapter_configs: list[AdapterConfig] = []

    if not args.no_crm:
        crm = CRMAdapter(args.crm_db)
        adapter_configs.append(AdapterConfig(
            adapter=crm,
            poll_interval=args.poll_interval,
        ))

    if args.github:
        gh = GitHubAdapter(args.github, limit=args.github_limit)
        adapter_configs.append(AdapterConfig(
            adapter=gh,
            poll_interval=max(args.poll_interval, 30.0),  # respect rate limits
        ))

    if args.gmail:
        gmail = GmailPollingAdapter(token_path=args.google_tokens)
        adapter_configs.append(AdapterConfig(
            adapter=gmail,
            poll_interval=max(args.poll_interval, 15.0),  # don't hammer Gmail
        ))

    if args.calendar:
        cal = CalendarPollingAdapter(token_path=args.google_tokens)
        adapter_configs.append(AdapterConfig(
            adapter=cal,
            poll_interval=max(args.poll_interval, 30.0),
        ))

    if not adapter_configs:
        print("Error: no adapters configured. Use --github or remove --no-crm.", file=sys.stderr)
        sys.exit(1)

    return PersistentRuntime(
        event_store=event_store,
        adapters=adapter_configs,
        auto_commit_threshold=args.auto_commit_threshold,
    )


def run_once(runtime: PersistentRuntime) -> None:
    """Single tick: poll, plan, print results."""
    runtime.rebuild_from_log()
    result = runtime.run_once()

    print(f"Entities in state: {len(runtime.entities)}")
    print(f"Changed this tick: {result['changed_ids']}")
    print(f"Pending:           {result['pending']}")
    print()

    decisions = result["decisions"]
    if decisions:
        for decision in decisions:
            print(f"Planning cycle:    {decision.cycle_id}")
            print(f"Trigger items:     {decision.trigger_ids}")
            print(f"Winner:            {decision.winner.name}")
            print(f"Score:             {decision.result.total_score:.1f}")
            print(f"Committed:         {decision.committed}")
            print()
            print("Actions:")
            for action in decision.winner.actions:
                print(f"  - {action.kind} → {action.target_id}")
                if action.params:
                    for k, v in action.params.items():
                        print(f"      {k}: {v}")
            print()
            print("Verifiers:")
            for v in decision.result.verifier_results:
                if not v.applicable:
                    status = "N/A"
                else:
                    status = "PASS" if v.passed else "FAIL"
                print(f"  [{status}] {v.name}: {v.message} ({v.score_delta:+.1f})")
            print("-" * 40)
    else:
        print("No pending items — nothing to plan.")

    staged = result["staged"]
    if staged:
        print(f"\nStaged for review: {len(staged)} decision(s)")
        for s in staged:
            print(f"  {s.cycle_id}: {s.winner.name} (score {s.result.total_score:.1f})")

    persons = result["persons"]
    if persons:
        print(f"\nResolved identities: {len(persons)} person(s)")
        for p in persons:
            name = p.get("canonical_name") or "(unnamed)"
            emails = ", ".join(p.get("emails", []))
            usernames = ", ".join(p.get("usernames", []))
            companies = ", ".join(p.get("companies", []))
            entities = ", ".join(p.get("entity_ids", []))
            print(f"  {p['person_id']}: {name}")
            if emails:
                print(f"    emails: {emails}")
            if usernames:
                print(f"    usernames: {usernames}")
            if companies:
                print(f"    companies: {companies}")
            print(f"    entities: {entities}")

    stats = result["stats"]
    print(f"\nStats: {stats.polls} polls, {stats.entities_seen} entities seen, "
          f"{stats.cycles_run} cycles, {stats.plans_committed} committed")


def run_continuous(runtime: PersistentRuntime) -> None:
    """Start the persistent event loop."""
    print("Starting persistent runtime...")
    print(f"  Adapters: {', '.join(c.adapter.name for c in runtime._adapters)}")
    print(f"  Event log: {runtime._store.path}")
    print(f"  Auto-commit threshold: {runtime._auto_commit_threshold}")
    print(f"  Press Ctrl+C to stop.\n")
    asyncio.run(runtime.run())
    print("\nRuntime stopped.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Persistent agent environment runtime",
    )
    parser.add_argument("--once", action="store_true",
                        help="Single tick: poll, plan, print results, exit")
    parser.add_argument("--poll-interval", type=float, default=10.0,
                        help="Seconds between adapter polls (default: 10)")
    parser.add_argument("--auto-commit-threshold", type=float, default=15.0,
                        help="Minimum score to auto-commit (default: 15.0)")
    parser.add_argument("--event-log", type=str, default=str(DEFAULT_EVENT_LOG),
                        help="Path to event log JSONL file")
    parser.add_argument("--crm-db", type=str, default=None,
                        help="Path to CRM SQLite database")
    parser.add_argument("--no-crm", action="store_true",
                        help="Disable CRM adapter")
    parser.add_argument("--github", type=str, default=None,
                        help="GitHub repo (e.g. anthropics/claude-code)")
    parser.add_argument("--github-limit", type=int, default=10,
                        help="Max GitHub issues to fetch per poll")
    parser.add_argument("--gmail", action="store_true",
                        help="Enable Gmail adapter (requires google_tokens.json)")
    parser.add_argument("--calendar", action="store_true",
                        help="Enable Google Calendar adapter (requires google_tokens.json)")
    parser.add_argument("--google-tokens", type=str, default=None,
                        help="Path to Google OAuth tokens file (default: data/google_tokens.json)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    runtime = build_runtime(args)

    if args.once:
        run_once(runtime)
    else:
        run_continuous(runtime)

    return 0


if __name__ == "__main__":
    sys.exit(main())
