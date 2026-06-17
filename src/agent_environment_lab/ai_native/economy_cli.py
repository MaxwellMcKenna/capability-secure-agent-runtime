"""
Economy CLI: inspectable market, contract, escrow, dispute, and reputation views.

Provides a command-line interface for querying the state of the AI-native
economy primitives: market listings/bids, contracts, escrow holds, dispute
cases, and reputation scores. All views are read-only and inspectable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation import ReputationLedger


def _resolve_db_path(root: str, name: str) -> str:
    """Resolve a database file path relative to the root directory."""
    return str(Path(root) / f"{name}.db")


def _open_market(root: str) -> AgentMarket:
    return AgentMarket(_resolve_db_path(root, "market"))


def _open_contracts(root: str) -> ContractStore:
    return ContractStore(_resolve_db_path(root, "contracts"))


def _open_escrow(root: str) -> EscrowLedger:
    return EscrowLedger(_resolve_db_path(root, "escrow"))


def _open_disputes(root: str) -> DisputeResolver:
    return DisputeResolver(_resolve_db_path(root, "disputes"))


def _open_reputation(root: str) -> ReputationLedger:
    return ReputationLedger(_resolve_db_path(root, "reputation"))


# ---------------------------------------------------------------------------
# Market views
# ---------------------------------------------------------------------------


def cmd_market_listings(args: argparse.Namespace) -> dict[str, Any]:
    """List market listings with optional status/seller filter."""
    market = _open_market(args.root)
    try:
        listings = market.list_listings(
            status=args.status,
            seller_id=args.seller,
        )
        return {
            "listings": [
                {
                    "listing_id": l.listing_id,
                    "seller_id": l.seller_id,
                    "affordance_name": l.affordance_name,
                    "description": l.description,
                    "price": l.price,
                    "currency": l.currency,
                    "required_capabilities": l.required_capabilities,
                    "verifier": l.verifier,
                    "status": l.status,
                    "created_at": l.created_at,
                }
                for l in listings
            ],
            "count": len(listings),
        }
    finally:
        market.close()


def cmd_market_bids(args: argparse.Namespace) -> dict[str, Any]:
    """List bids for a listing or by buyer."""
    market = _open_market(args.root)
    try:
        if args.listing_id:
            # List bids for a specific listing
            listing = market.get_listing(args.listing_id)
            if listing is None:
                return {"error": f"Listing '{args.listing_id}' not found"}
            # We need to query bids; AgentMarket doesn't expose list_bids directly,
            # so we use the events to infer bids. For a proper implementation,
            # we'd extend AgentMarket. For now, return a placeholder.
            return {
                "listing_id": args.listing_id,
                "bids": [],
                "count": 0,
                "note": "Bid listing requires AgentMarket extension",
            }
        else:
            return {"error": "listing_id is required"}
    finally:
        market.close()


def cmd_market_events(args: argparse.Namespace) -> dict[str, Any]:
    """List events for a market listing."""
    market = _open_market(args.root)
    try:
        listing = market.get_listing(args.listing_id)
        if listing is None:
            return {"error": f"Listing '{args.listing_id}' not found"}
        events = market.events(args.listing_id)
        return {
            "listing_id": args.listing_id,
            "events": [
                {
                    "kind": e.kind,
                    "ts": e.ts,
                    "data": e.data,
                }
                for e in events
            ],
            "count": len(events),
        }
    finally:
        market.close()


# ---------------------------------------------------------------------------
# Contract views
# ---------------------------------------------------------------------------


def cmd_contract_list(args: argparse.Namespace) -> dict[str, Any]:
    """List contracts with optional state filter."""
    store = _open_contracts(args.root)
    try:
        contracts = store.list(state=args.state)
        return {
            "contracts": [
                {
                    "contract_id": c.contract_id,
                    "requester_id": c.requester_id,
                    "provider_id": c.provider_id,
                    "task": c.task,
                    "price": c.price,
                    "currency": c.currency,
                    "state": c.state,
                    "created_at": c.created_at,
                    "updated_at": c.updated_at,
                }
                for c in contracts
            ],
            "count": len(contracts),
        }
    finally:
        store.close()


def cmd_contract_get(args: argparse.Namespace) -> dict[str, Any]:
    """Get a single contract by ID."""
    store = _open_contracts(args.root)
    try:
        contract = store.get(args.contract_id)
        if contract is None:
            return {"error": f"Contract '{args.contract_id}' not found"}
        return {
            "contract_id": contract.contract_id,
            "requester_id": contract.requester_id,
            "provider_id": contract.provider_id,
            "task": contract.task,
            "price": contract.price,
            "currency": contract.currency,
            "authority_grant_id": contract.authority_grant_id,
            "verifier": contract.verifier,
            "deadline": contract.deadline,
            "state": contract.state,
            "created_at": contract.created_at,
            "updated_at": contract.updated_at,
            "metadata": contract.metadata,
        }
    finally:
        store.close()


def cmd_contract_events(args: argparse.Namespace) -> dict[str, Any]:
    """List events for a contract."""
    store = _open_contracts(args.root)
    try:
        contract = store.get(args.contract_id)
        if contract is None:
            return {"error": f"Contract '{args.contract_id}' not found"}
        events = store.events(args.contract_id)
        return {
            "contract_id": args.contract_id,
            "events": [
                {
                    "kind": e.kind,
                    "ts": e.ts,
                    "data": e.data,
                }
                for e in events
            ],
            "count": len(events),
        }
    finally:
        store.close()


def cmd_contract_proofs(args: argparse.Namespace) -> dict[str, Any]:
    """List proofs for a contract."""
    store = _open_contracts(args.root)
    try:
        contract = store.get(args.contract_id)
        if contract is None:
            return {"error": f"Contract '{args.contract_id}' not found"}
        proofs = store.proofs(args.contract_id)
        return {
            "contract_id": args.contract_id,
            "proofs": [
                {
                    "proof_id": p.proof_id,
                    "passed": p.passed,
                    "submitted_at": p.submitted_at,
                }
                for p in proofs
            ],
            "count": len(proofs),
        }
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Escrow views
# ---------------------------------------------------------------------------


def cmd_escrow_account(args: argparse.Namespace) -> dict[str, Any]:
    """Get escrow account balance for an agent."""
    escrow = _open_escrow(args.root)
    try:
        try:
            balance = escrow.balance(args.agent_id)
            return {
                "agent_id": args.agent_id,
                "balance": balance,
            }
        except ValueError as e:
            return {"error": str(e)}
    finally:
        escrow.close()


def cmd_escrow_holds(args: argparse.Namespace) -> dict[str, Any]:
    """List escrow holds (simplified: returns all holds from ledger)."""
    # EscrowLedger doesn't expose a list_holds method directly.
    # We return a placeholder indicating the limitation.
    return {
        "note": "Escrow hold listing requires EscrowLedger extension",
        "holds": [],
    }


# ---------------------------------------------------------------------------
# Dispute views
# ---------------------------------------------------------------------------


def cmd_dispute_list(args: argparse.Namespace) -> dict[str, Any]:
    """List dispute cases."""
    resolver = _open_disputes(args.root)
    try:
        # DisputeResolver doesn't have a list method; we query by known IDs.
        # For now, return a placeholder.
        return {
            "note": "Dispute listing requires DisputeResolver extension",
            "cases": [],
        }
    finally:
        resolver.close()


def cmd_dispute_get(args: argparse.Namespace) -> dict[str, Any]:
    """Get a single dispute case by ID."""
    resolver = _open_disputes(args.root)
    try:
        case = resolver.get_case(args.case_id)
        if case is None:
            return {"error": f"Dispute case '{args.case_id}' not found"}
        resolution = resolver.get_resolution(args.case_id)
        return {
            "case_id": case.case_id,
            "ref": case.ref,
            "claimant": case.claimant,
            "respondent": case.respondent,
            "claim": case.claim,
            "evidence": case.evidence,
            "created_at": case.created_at,
            "resolved": case.resolved,
            "resolution": {
                "outcome": resolution.outcome,
                "reason": resolution.reason,
                "release_to": resolution.release_to,
                "resolved_at": resolution.resolved_at,
            } if resolution else None,
        }
    finally:
        resolver.close()


# ---------------------------------------------------------------------------
# Reputation views
# ---------------------------------------------------------------------------


def cmd_reputation_score(args: argparse.Namespace) -> dict[str, Any]:
    """Get reputation score for an agent."""
    ledger = _open_reputation(args.root)
    try:
        score = ledger.score(args.agent_id)
        summary = ledger.summarize(args.agent_id)
        return {
            "agent_id": args.agent_id,
            "score": score,
            "summary": summary,
        }
    finally:
        ledger.close()


def cmd_reputation_history(args: argparse.Namespace) -> dict[str, Any]:
    """Get reputation history for an agent."""
    ledger = _open_reputation(args.root)
    try:
        history = ledger.history(args.agent_id)
        return {
            "agent_id": args.agent_id,
            "history": [
                {
                    "record_id": r.record_id,
                    "event_type": r.event_type,
                    "score_delta": r.score_delta,
                    "evidence": r.evidence,
                    "subject_ref": r.subject_ref,
                    "created_at": r.created_at,
                }
                for r in history
            ],
            "count": len(history),
        }
    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    """Main entry point for the economy CLI."""
    parser = argparse.ArgumentParser(
        description="AI-native economy CLI: inspect market, contracts, escrow, disputes, reputation",
    )
    parser.add_argument(
        "--root",
        default="./aid_data",
        help="Root directory for daemon data (default: ./aid_data)",
    )

    subparsers = parser.add_subparsers(dest="domain", required=True)

    # --- Market ---
    market_parser = subparsers.add_parser("market", help="Market views")
    market_sub = market_parser.add_subparsers(dest="command", required=True)

    market_listings_parser = market_sub.add_parser("listings", help="List market listings")
    market_listings_parser.add_argument("--status", default=None, help="Filter by status (active, completed, etc.)")
    market_listings_parser.add_argument("--seller", default=None, help="Filter by seller ID")

    market_bids_parser = market_sub.add_parser("bids", help="List bids for a listing")
    market_bids_parser.add_argument("--listing-id", required=True, help="Listing ID")

    market_events_parser = market_sub.add_parser("events", help="List events for a listing")
    market_events_parser.add_argument("--listing-id", required=True, help="Listing ID")

    # --- Contracts ---
    contract_parser = subparsers.add_parser("contract", help="Contract views")
    contract_sub = contract_parser.add_subparsers(dest="command", required=True)

    contract_list_parser = contract_sub.add_parser("list", help="List contracts")
    contract_list_parser.add_argument("--state", default=None, help="Filter by state")

    contract_get_parser = contract_sub.add_parser("get", help="Get a contract by ID")
    contract_get_parser.add_argument("--contract-id", required=True, help="Contract ID")

    contract_events_parser = contract_sub.add_parser("events", help="List events for a contract")
    contract_events_parser.add_argument("--contract-id", required=True, help="Contract ID")

    contract_proofs_parser = contract_sub.add_parser("proofs", help="List proofs for a contract")
    contract_proofs_parser.add_argument("--contract-id", required=True, help="Contract ID")

    # --- Escrow ---
    escrow_parser = subparsers.add_parser("escrow", help="Escrow views")
    escrow_sub = escrow_parser.add_subparsers(dest="command", required=True)

    escrow_account_parser = escrow_sub.add_parser("account", help="Get account balance")
    escrow_account_parser.add_argument("--agent-id", required=True, help="Agent ID")

    escrow_holds_parser = escrow_sub.add_parser("holds", help="List escrow holds")

    # --- Disputes ---
    dispute_parser = subparsers.add_parser("dispute", help="Dispute views")
    dispute_sub = dispute_parser.add_subparsers(dest="command", required=True)

    dispute_list_parser = dispute_sub.add_parser("list", help="List dispute cases")

    dispute_get_parser = dispute_sub.add_parser("get", help="Get a dispute case by ID")
    dispute_get_parser.add_argument("--case-id", required=True, help="Dispute case ID")

    # --- Reputation ---
    reputation_parser = subparsers.add_parser("reputation", help="Reputation views")
    reputation_sub = reputation_parser.add_subparsers(dest="command", required=True)

    reputation_score_parser = reputation_sub.add_parser("score", help="Get reputation score")
    reputation_score_parser.add_argument("--agent-id", required=True, help="Agent ID")

    reputation_history_parser = reputation_sub.add_parser("history", help="Get reputation history")
    reputation_history_parser.add_argument("--agent-id", required=True, help="Agent ID")

    args = parser.parse_args(argv)

    try:
        if args.domain == "market":
            if args.command == "listings":
                result = cmd_market_listings(args)
            elif args.command == "bids":
                result = cmd_market_bids(args)
            elif args.command == "events":
                result = cmd_market_events(args)
            else:
                result = {"error": f"Unknown market command: {args.command}"}
        elif args.domain == "contract":
            if args.command == "list":
                result = cmd_contract_list(args)
            elif args.command == "get":
                result = cmd_contract_get(args)
            elif args.command == "events":
                result = cmd_contract_events(args)
            elif args.command == "proofs":
                result = cmd_contract_proofs(args)
            else:
                result = {"error": f"Unknown contract command: {args.command}"}
        elif args.domain == "escrow":
            if args.command == "account":
                result = cmd_escrow_account(args)
            elif args.command == "holds":
                result = cmd_escrow_holds(args)
            else:
                result = {"error": f"Unknown escrow command: {args.command}"}
        elif args.domain == "dispute":
            if args.command == "list":
                result = cmd_dispute_list(args)
            elif args.command == "get":
                result = cmd_dispute_get(args)
            else:
                result = {"error": f"Unknown dispute command: {args.command}"}
        elif args.domain == "reputation":
            if args.command == "score":
                result = cmd_reputation_score(args)
            elif args.command == "history":
                result = cmd_reputation_history(args)
            else:
                result = {"error": f"Unknown reputation command: {args.command}"}
        else:
            result = {"error": f"Unknown domain: {args.domain}"}

        print(json.dumps(result, indent=2, default=str))
        return 0 if "error" not in result else 1

    except Exception as e:
        print(json.dumps({"error": str(e)}, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
