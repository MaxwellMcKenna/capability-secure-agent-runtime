"""
Unified AI-native CLI entrypoint.

Dispatches governance, demos, and diagnostics commands.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from agent_environment_lab.ai_native import governance_cli_main


def _cmd_doctor(args: argparse.Namespace) -> dict[str, Any]:
    """Run diagnostics on the environment."""
    root = Path(args.root).resolve()
    results: dict[str, Any] = {"root": str(root), "checks": {}}

    # Check data directory
    data_dir = root / "aid_data"
    results["checks"]["data_dir"] = {
        "exists": data_dir.exists(),
        "path": str(data_dir),
    }

    # Check Python version
    results["checks"]["python"] = {
        "version": sys.version,
        "executable": sys.executable,
    }

    # Check namespace catalog
    try:
        from agent_environment_lab.ai_native.namespace import NamespaceCatalog

        catalog = NamespaceCatalog(str(root))
        ns_entries = catalog.list()
        results["checks"]["namespace"] = {
            "ok": True,
            "count": len(ns_entries),
        }
    except Exception as e:
        results["checks"]["namespace"] = {
            "ok": False,
            "error": str(e),
        }

    # Check causal ledger
    try:
        from agent_environment_lab.ai_native.causal_ledger import CausalLedger

        ledger = CausalLedger(str(root))
        events = ledger.list()
        results["checks"]["ledger"] = {
            "ok": True,
            "event_count": len(events),
        }
    except Exception as e:
        results["checks"]["ledger"] = {
            "ok": False,
            "error": str(e),
        }

    return results


def _cmd_demo_list(args: argparse.Namespace) -> dict[str, Any]:
    """List available demos."""
    demos = [
        {
            "name": "intent_cell",
            "description": "IntentCell: persistent goal actor",
        },
        {
            "name": "state_capsule",
            "description": "StateCapsule: transferable live work state",
        },
        {
            "name": "capability_wallet",
            "description": "CapabilityWallet: intent-bound capability wallet bridge",
        },
        {
            "name": "agent_port",
            "description": "AgentPort: machine-to-machine agent communication",
        },
        {
            "name": "contract",
            "description": "Contract Runtime: work between agents as a first-class state machine",
        },
        {
            "name": "shadow_world",
            "description": "ShadowWorld: branch-before-commit execution environment",
        },
        {
            "name": "affordance_miner",
            "description": "AffordanceMiner: VM-facing capability discovery",
        },
        {
            "name": "causal_ledger",
            "description": "CausalLedger: causal event log",
        },
        {
            "name": "namespace",
            "description": "NamespaceCatalog: namespace catalog for logical paths",
        },
        {
            "name": "daemon",
            "description": "AIDaemon: local AI-native daemon facade",
        },
        {
            "name": "instrument_forge",
            "description": "InstrumentForge: synthesize, test, and register instruments",
        },
        {
            "name": "market",
            "description": "AgentMarket: local fake-credit market for AI-native capabilities",
        },
        {
            "name": "reputation",
            "description": "ReputationLedger: agent reputation score tracking",
        },
        {
            "name": "verifier_mesh",
            "description": "VerifierMesh: registry and runner for test/proof/check units",
        },
        {
            "name": "constraint_field",
            "description": "ConstraintField: AI-native constraint field for commit policies",
        },
        {
            "name": "commit_protocol",
            "description": "CommitProtocol: branch commit protocol with verifier gating",
        },
        {
            "name": "authority_audit",
            "description": "AuthorityAudit: lightweight authority auditor and secret scanner",
        },
        {
            "name": "supervisor",
            "description": "Supervisor: actor-style supervisor for local AI-native workers",
        },
        {
            "name": "peer_discovery",
            "description": "PeerDiscovery: peer discovery and agent cards",
        },
        {
            "name": "mesh_router",
            "description": "MeshRouter: mesh router for peer selection by capability/reputation/cost",
        },
        {
            "name": "attention_scheduler",
            "description": "AttentionScheduler: attention scheduler for human and model work queues",
        },
        {
            "name": "escrow",
            "description": "EscrowLedger: fake-credit escrow ledger for agent contracts and market bids",
        },
        {
            "name": "dispute",
            "description": "DisputeResolver: dispute records and simple verifier-backed resolution",
        },
        {
            "name": "market_clearing",
            "description": "MarketClearingEngine: market matching over listings and bids",
        },
        {
            "name": "cost_model",
            "description": "CostModel: cost and risk estimation for affordances, instruments, and routes",
        },
        {
            "name": "oldworld_filesystem",
            "description": "OldworldFilesystem: read-only filesystem affordance adapter",
        },
        {
            "name": "oldworld_git",
            "description": "OldworldGit: read-only git repository affordance adapter",
        },
        {
            "name": "device_bus",
            "description": "DeviceBus: local device/resource affordance bus",
        },
        {
            "name": "command_sandbox",
            "description": "CommandSandbox: capability-gated command sandbox wrapper",
        },
        {
            "name": "eval_harness",
            "description": "EvalHarness: lightweight eval harness for AI-native tasks",
        },
        {
            "name": "instrument_evolution",
            "description": "InstrumentEvolution: evolution engine for instrument variants",
        },
        {
            "name": "capability_graph",
            "description": "CapabilityGraph: graph of capabilities, instruments, agents, and outcomes",
        },
        {
            "name": "causal_memory_miner",
            "description": "CausalMemoryMiner: mine summaries from causal ledger traces",
        },
    ]
    return {"demos": demos, "count": len(demos)}


def _cmd_scorecard(args: argparse.Namespace) -> dict[str, Any]:
    """Generate a scorecard for the AI-native environment."""
    scorecard: dict[str, Any] = {
        "modules": {},
        "summary": {},
    }

    # Check each module
    module_names = [
        "intent_cell",
        "state_capsule",
        "capability_wallet",
        "agent_port",
        "contract",
        "instrument",
        "shadow_world",
        "affordance_miner",
        "causal_ledger",
        "namespace",
        "daemon",
        "instrument_forge",
        "capsule_transfer",
        "market",
        "reputation",
        "verifier_mesh",
        "constraint_field",
        "commit_protocol",
        "authority_audit",
        "supervisor",
        "peer_discovery",
        "mesh_router",
        "capsule_sync",
        "attention_scheduler",
        "escrow",
        "dispute",
        "market_clearing",
        "cost_model",
        "oldworld_filesystem",
        "oldworld_git",
        "device_bus",
        "command_sandbox",
        "eval_harness",
        "instrument_evolution",
        "capability_graph",
        "causal_memory_miner",
    ]

    for mod_name in module_names:
        try:
            import importlib

            module = importlib.import_module(
                f"agent_environment_lab.ai_native.{mod_name}"
            )
            scorecard["modules"][mod_name] = {
                "available": True,
                "doc": module.__doc__[:100] if module.__doc__ else None,
            }
        except ImportError:
            scorecard["modules"][mod_name] = {
                "available": False,
                "doc": None,
            }

    available = sum(
        1 for v in scorecard["modules"].values() if v["available"]
    )
    total = len(scorecard["modules"])
    scorecard["summary"] = {
        "available": available,
        "total": total,
        "percentage": round(available / total * 100, 1) if total > 0 else 0.0,
    }

    return scorecard


def main(argv: list[str] | None = None) -> int:
    """Unified AI-native CLI entrypoint.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Exit code (0 for success, 1 for error).
    """
    parser = argparse.ArgumentParser(
        description="AI-native CLI - unified entrypoint for governance, demos, and diagnostics",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # governance - forwards to governance_cli.main
    governance_parser = subparsers.add_parser(
        "governance", help="Governance commands (forwards to governance CLI)"
    )
    governance_parser.add_argument(
        "governance_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to governance CLI",
    )

    # doctor
    doctor_parser = subparsers.add_parser("doctor", help="Run diagnostics")
    doctor_parser.add_argument(
        "--root",
        default="./aid_data",
        help="Root directory for diagnostics (default: ./aid_data)",
    )

    # demo
    demo_parser = subparsers.add_parser("demo", help="Demo commands")
    demo_sub = demo_parser.add_subparsers(dest="demo_command", required=True)
    demo_list_parser = demo_sub.add_parser("list", help="List available demos")

    # scorecard
    scorecard_parser = subparsers.add_parser(
        "scorecard", help="Generate scorecard"
    )
    scorecard_parser.add_argument(
        "--json",
        action="store_true",
        default=True,
        help="Output as JSON (default: true)",
    )

    args = parser.parse_args(argv)

    try:
        if args.command == "governance":
            # Forward remaining args to governance_cli.main
            gov_args = args.governance_args if args.governance_args else []
            return governance_cli_main(gov_args)

        elif args.command == "doctor":
            result = _cmd_doctor(args)

        elif args.command == "demo":
            if args.demo_command == "list":
                result = _cmd_demo_list(args)
            else:
                result = {"error": f"Unknown demo command: {args.demo_command}"}

        elif args.command == "scorecard":
            result = _cmd_scorecard(args)

        else:
            result = {"error": f"Unknown command: {args.command}"}

        print(json.dumps(result, indent=2, default=str))
        return 0 if "error" not in result else 1

    except Exception as e:
        print(json.dumps({"error": str(e)}, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
