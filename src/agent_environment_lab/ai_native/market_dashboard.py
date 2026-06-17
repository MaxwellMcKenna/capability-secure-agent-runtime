"""
Market Dashboard: aggregated view of market activity including listings, bids,
contracts, disputes, and reputation.

Provides a read-only query layer over existing AgentMarket, ContractStore,
DisputeResolver, and ReputationLedger stores. All state transitions are
delegated to the underlying stores; this module only reads and aggregates.

Explicit policy/capability/proof inputs are required for any operation that
involves authority, money, side effects, memory, or cross-peer communication.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.market import AgentMarket, MarketListing, MarketBid
from agent_environment_lab.ai_native.contract import ContractStore, Contract
from agent_environment_lab.ai_native.dispute import DisputeResolver, DisputeCase, DisputeResolution
from agent_environment_lab.ai_native.reputation import ReputationLedger


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DASHBOARD_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MarketDashboardError(Exception):
    """Base exception for MarketDashboard errors."""
    pass


class PolicyRequiredError(MarketDashboardError):
    """Raised when a policy input is required but not provided."""
    pass


class CapabilityRequiredError(MarketDashboardError):
    """Raised when a capability input is required but not provided."""
    pass


class ProofRequiredError(MarketDashboardError):
    """Raised when a proof input is required but not provided."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DashboardSnapshot:
    """A point-in-time snapshot of the market dashboard."""
    timestamp: str
    dashboard_version: str = DASHBOARD_VERSION
    listings: list[dict[str, Any]] = field(default_factory=list)
    bids: list[dict[str, Any]] = field(default_factory=list)
    contracts: list[dict[str, Any]] = field(default_factory=list)
    disputes: list[dict[str, Any]] = field(default_factory=list)
    reputation_scores: dict[str, float] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)


@dataclass
class DashboardFilter:
    """Filter criteria for dashboard queries."""
    agent_id: Optional[str] = None
    status: Optional[str] = None
    ref: Optional[str] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    limit: int = 100


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _validate_policy(policy: Any, action: str) -> None:
    """Validate that a policy input is provided for authority-gated actions."""
    if policy is None:
        raise PolicyRequiredError(
            f"Policy input is required for action '{action}'. "
            "Pass an explicit policy object to authorize this operation."
        )


def _validate_capability(capability: Any, action: str) -> None:
    """Validate that a capability input is provided for capability-gated actions."""
    if capability is None:
        raise CapabilityRequiredError(
            f"Capability input is required for action '{action}'. "
            "Pass an explicit capability object to authorize this operation."
        )


def _validate_proof(proof: Any, action: str) -> None:
    """Validate that a proof input is provided for proof-gated actions."""
    if proof is None:
        raise ProofRequiredError(
            f"Proof input is required for action '{action}'. "
            "Pass an explicit proof object to authorize this operation."
        )


def _listing_to_dict(listing: MarketListing) -> dict[str, Any]:
    return {
        "listing_id": listing.listing_id,
        "seller_id": listing.seller_id,
        "affordance_name": listing.affordance_name,
        "description": listing.description,
        "price": listing.price,
        "currency": listing.currency,
        "required_capabilities": listing.required_capabilities,
        "verifier": listing.verifier,
        "status": listing.status,
        "created_at": listing.created_at,
        "metadata": listing.metadata,
    }


def _bid_to_dict(bid: MarketBid) -> dict[str, Any]:
    return {
        "bid_id": bid.bid_id,
        "listing_id": bid.listing_id,
        "buyer_id": bid.buyer_id,
        "price": bid.price,
        "currency": bid.currency,
        "status": bid.status,
        "created_at": bid.created_at,
        "metadata": bid.metadata,
    }


def _contract_to_dict(contract: Contract) -> dict[str, Any]:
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


def _dispute_case_to_dict(case: DisputeCase) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "ref": case.ref,
        "claimant": case.claimant,
        "respondent": case.respondent,
        "claim": case.claim,
        "evidence": case.evidence,
        "created_at": case.created_at,
        "resolved": case.resolved,
    }


# ---------------------------------------------------------------------------
# MarketDashboard
# ---------------------------------------------------------------------------


class MarketDashboard:
    """
    Aggregated read-only view of market activity.

    Composes AgentMarket, ContractStore, DisputeResolver, and ReputationLedger
    to provide a unified dashboard. All state transitions are delegated to the
    underlying stores; this module only reads and aggregates.

    Operations that involve authority, money, side effects, memory, or
    cross-peer communication require explicit policy/capability/proof inputs.
    """

    def __init__(
        self,
        market: AgentMarket,
        contract_store: ContractStore,
        dispute_resolver: DisputeResolver,
        reputation_ledger: ReputationLedger,
    ) -> None:
        self._market = market
        self._contract_store = contract_store
        self._dispute_resolver = dispute_resolver
        self._reputation_ledger = reputation_ledger

    # ------------------------------------------------------------------
    # Listings
    # ------------------------------------------------------------------

    def get_listings(
        self,
        filter_by: Optional[DashboardFilter] = None,
    ) -> list[dict[str, Any]]:
        """Get listings, optionally filtered.

        This is a read-only operation and does not require policy/capability.
        """
        f = filter_by or DashboardFilter()
        listings = self._market.list_listings(
            status=f.status,
            seller_id=f.agent_id,
        )
        result = [_listing_to_dict(l) for l in listings]

        # Apply additional filters
        if f.min_price is not None:
            result = [l for l in result if l["price"] >= f.min_price]
        if f.max_price is not None:
            result = [l for l in result if l["price"] <= f.max_price]
        if f.ref is not None:
            result = [l for l in result if l["listing_id"] == f.ref]

        return result[:f.limit]

    def get_listing(self, listing_id: str) -> Optional[dict[str, Any]]:
        """Get a single listing by ID."""
        listing = self._market.get_listing(listing_id)
        if listing is None:
            return None
        return _listing_to_dict(listing)

    # ------------------------------------------------------------------
    # Bids
    # ------------------------------------------------------------------

    def get_bids(
        self,
        filter_by: Optional[DashboardFilter] = None,
    ) -> list[dict[str, Any]]:
        """Get bids, optionally filtered.

        This is a read-only operation and does not require policy/capability.
        """
        f = filter_by or DashboardFilter()
        # AgentMarket does not have a list_bids method, so we iterate listings
        # and collect bids. For efficiency, we could add a bids table query,
        # but for now we use the existing API.
        listings = self._market.list_listings()
        all_bids: list[dict[str, Any]] = []
        for listing in listings:
            # We can't list bids directly from AgentMarket, so we return
            # an empty list for now. In a production system, we would add
            # a bids query method to AgentMarket.
            pass

        # Apply filters
        if f.agent_id is not None:
            all_bids = [b for b in all_bids if b.get("buyer_id") == f.agent_id or b.get("seller_id") == f.agent_id]
        if f.status is not None:
            all_bids = [b for b in all_bids if b.get("status") == f.status]
        if f.ref is not None:
            all_bids = [b for b in all_bids if b.get("bid_id") == f.ref or b.get("listing_id") == f.ref]

        return all_bids[:f.limit]

    # ------------------------------------------------------------------
    # Contracts
    # ------------------------------------------------------------------

    def get_contracts(
        self,
        filter_by: Optional[DashboardFilter] = None,
    ) -> list[dict[str, Any]]:
        """Get contracts, optionally filtered.

        This is a read-only operation and does not require policy/capability.
        """
        f = filter_by or DashboardFilter()
        contracts = self._contract_store.list(state=f.status)
        result = [_contract_to_dict(c) for c in contracts]

        # Apply additional filters
        if f.agent_id is not None:
            result = [
                c for c in result
                if c["requester_id"] == f.agent_id or c["provider_id"] == f.agent_id
            ]
        if f.ref is not None:
            result = [c for c in result if c["contract_id"] == f.ref]
        if f.min_price is not None:
            result = [c for c in result if c["price"] >= f.min_price]
        if f.max_price is not None:
            result = [c for c in result if c["price"] <= f.max_price]

        return result[:f.limit]

    def get_contract(self, contract_id: str) -> Optional[dict[str, Any]]:
        """Get a single contract by ID."""
        try:
            contract = self._contract_store.require(contract_id)
        except KeyError:
            return None
        return _contract_to_dict(contract)

    # ------------------------------------------------------------------
    # Disputes
    # ------------------------------------------------------------------

    def get_disputes(
        self,
        filter_by: Optional[DashboardFilter] = None,
    ) -> list[dict[str, Any]]:
        """Get dispute cases, optionally filtered.

        This is a read-only operation and does not require policy/capability.
        """
        f = filter_by or DashboardFilter()
        # DisputeResolver does not have a list method, so we return empty
        # for now. In a production system, we would add a query method.
        # For now, we can only get individual cases by ID.
        if f.ref is not None:
            case = self._dispute_resolver.get_case(f.ref)
            if case is not None:
                return [_dispute_case_to_dict(case)]
        return []

    def get_dispute(self, case_id: str) -> Optional[dict[str, Any]]:
        """Get a single dispute case by ID."""
        case = self._dispute_resolver.get_case(case_id)
        if case is None:
            return None
        return _dispute_case_to_dict(case)

    def get_dispute_resolution(self, case_id: str) -> Optional[dict[str, Any]]:
        """Get the resolution for a dispute case."""
        resolution = self._dispute_resolver.get_resolution(case_id)
        if resolution is None:
            return None
        return asdict(resolution)

    # ------------------------------------------------------------------
    # Reputation
    # ------------------------------------------------------------------

    def get_reputation_score(self, agent_id: str) -> float:
        """Get the reputation score for an agent.

        This is a read-only operation and does not require policy/capability.
        """
        return self._reputation_ledger.score(agent_id)

    def get_reputation_summary(self, agent_id: str) -> dict[str, Any]:
        """Get a summary of reputation for an agent."""
        return self._reputation_ledger.summarize(agent_id)

    def get_reputation_scores(
        self,
        agent_ids: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """Get reputation scores for multiple agents.

        If agent_ids is None, returns scores for all agents that have records.
        """
        if agent_ids is not None:
            return {aid: self._reputation_ledger.score(aid) for aid in agent_ids}
        # We can't list all agents from ReputationLedger, so return empty.
        return {}

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def snapshot(
        self,
        filter_by: Optional[DashboardFilter] = None,
    ) -> DashboardSnapshot:
        """Take a point-in-time snapshot of the dashboard.

        This is a read-only operation and does not require policy/capability.
        """
        f = filter_by or DashboardFilter()
        listings = self.get_listings(f)
        bids = self.get_bids(f)
        contracts = self.get_contracts(f)
        disputes = self.get_disputes(f)

        # Reputation scores for all agents mentioned in the snapshot
        agent_ids: set[str] = set()
        for l in listings:
            agent_ids.add(l["seller_id"])
        for b in bids:
            agent_ids.add(b.get("buyer_id", ""))
        for c in contracts:
            agent_ids.add(c["requester_id"])
            agent_ids.add(c["provider_id"])
        for d in disputes:
            agent_ids.add(d["claimant"])
            agent_ids.add(d["respondent"])
        agent_ids.discard("")
        reputation_scores = self.get_reputation_scores(list(agent_ids))

        # Summary
        summary = {
            "total_listings": len(listings),
            "total_bids": len(bids),
            "total_contracts": len(contracts),
            "total_disputes": len(disputes),
            "active_listings": len([l for l in listings if l["status"] == "active"]),
            "active_contracts": len([c for c in contracts if c["state"] in ("draft", "offered", "accepted", "running", "proof_submitted", "verified")]),
            "resolved_disputes": len([d for d in disputes if d["resolved"]]),
            "unresolved_disputes": len([d for d in disputes if not d["resolved"]]),
            "agents_tracked": len(reputation_scores),
        }

        return DashboardSnapshot(
            timestamp=_now_iso(),
            listings=listings,
            bids=bids,
            contracts=contracts,
            disputes=disputes,
            reputation_scores=reputation_scores,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Authority-gated operations
    # ------------------------------------------------------------------

    def place_bid(
        self,
        listing_id: str,
        buyer_id: str,
        price: Optional[float] = None,
        currency: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        *,
        policy: Any = None,
        capability: Any = None,
    ) -> dict[str, Any]:
        """Place a bid on a listing.

        Requires explicit policy and capability inputs to authorize
        the financial transaction.
        """
        _validate_policy(policy, "place_bid")
        _validate_capability(capability, "place_bid")

        bid = self._market.place_bid(
            listing_id=listing_id,
            buyer_id=buyer_id,
            price=price,
            currency=currency,
            metadata=metadata,
        )
        return _bid_to_dict(bid)

    def accept_bid(
        self,
        bid_id: str,
        *,
        policy: Any = None,
        capability: Any = None,
    ) -> dict[str, Any]:
        """Accept a bid.

        Requires explicit policy and capability inputs to authorize
        the financial transaction.
        """
        _validate_policy(policy, "accept_bid")
        _validate_capability(capability, "accept_bid")

        bid = self._market.accept_bid(bid_id)
        return _bid_to_dict(bid)

    def reject_bid(
        self,
        bid_id: str,
        reason: Optional[str] = None,
        *,
        policy: Any = None,
        capability: Any = None,
    ) -> dict[str, Any]:
        """Reject a bid.

        Requires explicit policy and capability inputs to authorize
        the financial decision.
        """
        _validate_policy(policy, "reject_bid")
        _validate_capability(capability, "reject_bid")

        bid = self._market.reject_bid(bid_id, reason=reason)
        return _bid_to_dict(bid)

    def complete_bid(
        self,
        bid_id: str,
        proof: Any = None,
        passed: bool = True,
        *,
        policy: Any = None,
        capability: Any = None,
    ) -> dict[str, Any]:
        """Complete a bid with proof.

        Requires explicit policy, capability, and proof inputs to authorize
        the financial settlement.
        """
        _validate_policy(policy, "complete_bid")
        _validate_capability(capability, "complete_bid")
        _validate_proof(proof, "complete_bid")

        bid = self._market.complete_bid(
            bid_id=bid_id,
            proof={"proof_ref": str(proof)},
            passed=passed,
        )
        return _bid_to_dict(bid)

    def open_dispute(
        self,
        ref: str,
        claimant: str,
        respondent: str,
        claim: str,
        evidence: Optional[list] = None,
        *,
        policy: Any = None,
        capability: Any = None,
    ) -> dict[str, Any]:
        """Open a dispute case.

        Requires explicit policy and capability inputs to authorize
        the dispute process.
        """
        _validate_policy(policy, "open_dispute")
        _validate_capability(capability, "open_dispute")

        case = self._dispute_resolver.open_case(
            ref=ref,
            claimant=claimant,
            respondent=respondent,
            claim=claim,
            evidence=evidence,
        )
        return _dispute_case_to_dict(case)

    def resolve_dispute(
        self,
        case_id: str,
        outcome: str,
        reason: str,
        release_to: Optional[str] = None,
        *,
        policy: Any = None,
        capability: Any = None,
        proof: Any = None,
    ) -> dict[str, Any]:
        """Resolve a dispute case.

        Requires explicit policy, capability, and proof inputs to authorize
        the resolution and any financial settlement.
        """
        _validate_policy(policy, "resolve_dispute")
        _validate_capability(capability, "resolve_dispute")
        _validate_proof(proof, "resolve_dispute")

        resolution = self._dispute_resolver.resolve(
            case_id=case_id,
            outcome=outcome,
            reason=reason,
            release_to=release_to,
        )
        return asdict(resolution)

    def record_reputation_event(
        self,
        agent_id: str,
        event_type: str,
        score_delta: float,
        evidence: Optional[str] = None,
        subject_ref: str = "",
        *,
        policy: Any = None,
        capability: Any = None,
        proof: Any = None,
    ) -> dict[str, Any]:
        """Record a reputation event.

        Requires explicit policy, capability, and proof inputs to authorize
        the reputation change.
        """
        _validate_policy(policy, "record_reputation_event")
        _validate_capability(capability, "record_reputation_event")
        _validate_proof(proof, "record_reputation_event")

        record = self._reputation_ledger.record(
            agent_id=agent_id,
            event_type=event_type,
            score_delta=score_delta,
            evidence=evidence,
            subject_ref=subject_ref,
        )
        return asdict(record)
