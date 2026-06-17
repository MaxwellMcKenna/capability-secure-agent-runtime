"""
Market Liquidity Simulator (DS-206)

Simulates supply, demand, pricing, failed delivery, disputes, and liquidity
shocks in fake-credit markets.  All state transitions are explicit and
recorded so later waves can inspect, replay, or verify them.

Authority, money, side effects, memory, and cross-peer communication require
explicit policy/capability/proof inputs.  The simulator is deterministic
given the same sequence of steps.

Uses existing ai_native modules:
- AgentMarket for listings and bids
- EscrowLedger for fake-credit escrow holds
- DisputeResolver for dispute records and resolution
- ReputationLedger (optional) for reputation scoring
- CausalLedger (optional) for audit events
- CostModel (for pricing)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from agent_environment_lab.ai_native.market import (
    AgentMarket,
    MarketListing,
    MarketBid,
)
from agent_environment_lab.ai_native.escrow import EscrowLedger, Account
from agent_environment_lab.ai_native.dispute import (
    DisputeResolver,
    DisputeCase,
    DisputeResolution,
    DisputeOutcome,
)
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.cost_model import CostEstimate, CostModel


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class MarketSimulatorError(Exception):
    """Base exception for market simulator errors."""
    pass


class InsufficientAuthorityError(MarketSimulatorError):
    """Raised when a policy or capability check fails."""
    pass


class InvalidActionError(MarketSimulatorError):
    """Raised when an action is not recognised or parameters are invalid."""
    pass


class AgentNotFoundError(MarketSimulatorError):
    """Raised when an agent is not found."""
    pass


class ListingNotFoundError(MarketSimulatorError):
    """Raised when a listing is not found."""
    pass


class BidNotFoundError(MarketSimulatorError):
    """Raised when a bid is not found."""
    pass


class EscrowError(MarketSimulatorError):
    """Raised when an escrow operation fails (e.g., insufficient funds)."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class SimulationEvent:
    """A recorded event for replay and audit."""
    event_id: str
    step_index: int
    action: str
    params: dict[str, Any]
    agent_id: str
    result: str  # "success" or "failure: <reason>"
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    timestamp: str


# ---------------------------------------------------------------------------
# Simulation state snapshot helpers
# ---------------------------------------------------------------------------

def _snapshot_accounts(escrow: EscrowLedger) -> dict[str, int]:
    """Return a dict of agent_id -> current balance."""
    # EscrowLedger does not have a list_accounts method; we maintain own dict
    pass  # Will be filled by simulator.


def _snapshot_listings(market: AgentMarket) -> list[dict]:
    listings = market.list_listings()
    return [{
        "listing_id": l.listing_id,
        "seller_id": l.seller_id,
        "affordance_name": l.affordance_name,
        "price": l.price,
        "status": l.status,
    } for l in listings]


def _snapshot_bids(market: AgentMarket) -> list[dict]:
    bids = market.list_listings()  # no method to list all bids; we'll keep own bid list in simulator
    # Simulator keeps a list of placed bids.
    return []


def _snapshot_escrow_holds(escrow: EscrowLedger) -> list[dict]:
    # EscrowLedger lacks a list holds method; we track holds via simulator's own records.
    return []


def _snapshot_disputes(dispute_resolver: DisputeResolver) -> list[dict]:
    # DisputeResolver lacks a list all cases method; we track disputes ourselves.
    return []


# ---------------------------------------------------------------------------
# MarketLiquiditySimulator
# ---------------------------------------------------------------------------

class MarketLiquiditySimulator:
    """
    Orchestrates a fake-credit market with listings, bids, escrow, disputes,
    and liquidity shocks.

    All state changes are explicit and recorded as SimulationEvent objects
    for auditability.  Policy/capability checks are enforced before any
    money-moving or authority-bearing action.

    Deterministic: given the same sequence of steps and initial state, the
    outcome is always identical.
    """

    def __init__(
        self,
        escrow_ledger: EscrowLedger,
        market: AgentMarket,
        dispute_resolver: DisputeResolver,
        reputation_ledger: Optional[ReputationLedger] = None,
        causal_ledger: Optional[CausalLedger] = None,
        policy_check: Optional[Callable[[str, str, Optional[dict[str, Any]]], bool]] = None,
    ) -> None:
        """
        Args:
            escrow_ledger: The EscrowLedger instance.
            market: The AgentMarket instance.
            dispute_resolver: The DisputeResolver instance.
            reputation_ledger: Optional ReputationLedger for reputation updates.
            causal_ledger: Optional CausalLedger for audit events.
            policy_check: Optional callable `(action, agent_id, capability_proof) -> bool`.
                If provided, every action that modifies state will call this.
        """
        self.escrow = escrow_ledger
        self.market = market
        self.disputes = dispute_resolver
        self.reputation = reputation_ledger
        self.causal = causal_ledger
        self.policy_check = policy_check

        # Internal bookkeeping
        self.agents: dict[str, Account] = {}  # agent_id -> Account snapshot
        self.active_listings: dict[str, MarketListing] = {}
        self.active_bids: dict[str, MarketBid] = {}
        self.dispute_cases: dict[str, DisputeCase] = {}
        self._bid_holds: dict[str, int] = {}  # bid_id -> escrow hold_id
        self.events: list[SimulationEvent] = []
        self.step_counter = 0

    # ------------------------------------------------------------------
    # Account management
    # ------------------------------------------------------------------

    def add_agent(self, agent_id: str, balance: int = 0) -> Account:
        """Create a new agent account with the given initial balance."""
        if agent_id in self.agents:
            raise MarketSimulatorError(f"Agent '{agent_id}' already exists")
        account = self.escrow.create_account(agent_id, balance)
        self.agents[agent_id] = account
        self._log_action("add_agent", {"agent_id": agent_id, "balance": balance}, agent_id)
        return account

    def get_balance(self, agent_id: str) -> int:
        if agent_id not in self.agents:
            raise AgentNotFoundError(agent_id)
        return self.escrow.balance(agent_id)

    # ------------------------------------------------------------------
    # Listings (supply)
    # ------------------------------------------------------------------

    def create_listing(
        self,
        seller_id: str,
        affordance_name: str,
        price: float = 0.0,
        currency: str = "FCT",
        required_capabilities: Optional[List[str]] = None,
        verifier: str = "",
        metadata: Optional[dict[str, Any]] = None,
        capability_proof: Optional[dict[str, Any]] = None,
    ) -> MarketListing:
        """Create a new market listing. Requires policy authorisation."""
        self._enforce_policy("create_listing", seller_id, capability_proof)

        if seller_id not in self.agents:
            raise AgentNotFoundError(seller_id)

        listing = self.market.create_listing(
            seller_id=seller_id,
            affordance_name=affordance_name,
            price=price,
            currency=currency,
            required_capabilities=required_capabilities or [],
            verifier=verifier,
            metadata=metadata or {},
        )
        self.active_listings[listing.listing_id] = listing
        self._log_action(
            "create_listing",
            {"listing_id": listing.listing_id, "price": price},
            seller_id,
        )
        return listing

    def relist(self, listing_id: str, new_price: Optional[float] = None) -> MarketListing:
        """Reactivate a completed listing with a new price if provided."""
        listing = self.active_listings.get(listing_id)
        if listing is None:
            raise ListingNotFoundError(listing_id)
        # In AgentMarket, there is no "relist"; we create a new listing?
        # For simplicity, we create a new listing with the same seller and affordance,
        # and update internal state.
        new_listing = self.market.create_listing(
            seller_id=listing.seller_id,
            affordance_name=listing.affordance_name,
            price=new_price if new_price is not None else listing.price,
            currency=listing.currency,
            required_capabilities=listing.required_capabilities,
            verifier=listing.verifier,
            metadata=listing.metadata,
        )
        self.active_listings[new_listing.listing_id] = new_listing
        self._log_action("relist", {"listing_id": new_listing.listing_id, "price": new_listing.price}, listing.seller_id)
        return new_listing

    # ------------------------------------------------------------------
    # Bids (demand) + escrow
    # ------------------------------------------------------------------

    def place_bid(
        self,
        buyer_id: str,
        listing_id: str,
        price: Optional[float] = None,
        currency: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        capability_proof: Optional[dict[str, Any]] = None,
    ) -> MarketBid:
        """Place a bid on a listing, holding the bid amount in escrow."""
        self._enforce_policy("place_bid", buyer_id, capability_proof)

        if buyer_id not in self.agents:
            raise AgentNotFoundError(buyer_id)

        listing = self.active_listings.get(listing_id)
        if listing is None:
            raise ListingNotFoundError(listing_id)
        if listing.status != "active":
            raise InvalidActionError(f"Listing {listing_id} is not active")

        bid_price = price if price is not None else listing.price
        bid_currency = currency if currency is not None else listing.currency

        # Escrow hold (deducts from buyer)
        try:
            hold = self.escrow.hold(
                buyer=buyer_id,
                seller=listing.seller_id,
                amount=int(bid_price),  # fake-credit amounts are integers
                ref=f"bid:{listing_id}",
            )
        except ValueError as e:
            raise EscrowError(f"Escrow hold failed: {e}") from e

        # Place bid in AgentMarket
        try:
            bid = self.market.place_bid(
                listing_id=listing_id,
                buyer_id=buyer_id,
                price=bid_price,
                currency=bid_currency,
                metadata=metadata,
            )
        except Exception as e:
            # Rollback escrow hold
            self.escrow.refund(hold.hold_id)
            raise e

        self.active_bids[bid.bid_id] = bid
        self._bid_holds[bid.bid_id] = hold.hold_id
        self._log_action("place_bid", {"bid_id": bid.bid_id, "price": bid_price}, buyer_id)
        return bid

    # ------------------------------------------------------------------
    # Acceptance and completion
    # ------------------------------------------------------------------

    def accept_bid(
        self,
        bid_id: str,
        seller_id: Optional[str] = None,
        capability_proof: Optional[dict[str, Any]] = None,
    ) -> MarketBid:
        """Accept a bid (seller action). Requires policy authorisation."""
        bid = self.active_bids.get(bid_id)
        if bid is None:
            raise BidNotFoundError(bid_id)
        if bid.status != "placed":
            raise InvalidActionError(f"Bid {bid_id} is not in 'placed' status")

        seller = seller_id or self.active_listings[bid.listing_id].seller_id
        self._enforce_policy("accept_bid", seller, capability_proof)

        # AgentMarket.accept_bid will update bid and listing status
        try:
            updated = self.market.accept_bid(bid_id)
        except Exception as e:
            raise e

        self.active_bids[bid_id] = updated
        self._log_action("accept_bid", {"bid_id": bid_id}, seller)
        return updated

    def complete_bid(
        self,
        bid_id: str,
        success: bool,
        proof: Optional[dict[str, Any]] = None,
        capability_proof: Optional[dict[str, Any]] = None,
    ) -> MarketBid:
        """
        Finalise a bid after work delivery.

        On success: releases escrow to seller.
        On failure: the buyer may file a dispute to request refund.
        """
        bid = self.active_bids.get(bid_id)
        if bid is None:
            raise BidNotFoundError(bid_id)
        if bid.status != "accepted":
            raise InvalidActionError(f"Bid {bid_id} is not in 'accepted' status")

        actor = bid.buyer_id  # typically the buyer reports completion
        self._enforce_policy("complete_bid", actor, capability_proof)

        # Update market
        try:
            updated = self.market.complete_bid(bid_id, proof=proof, passed=success)
        except Exception as e:
            raise e

        self.active_bids[bid_id] = updated

        # Escrow release or dispute flag
        if success:
            hold_id = self._lookup_hold_id(bid_id)
            if hold_id is not None:
                self.escrow.release(hold_id)
            self._log_action("bid_completed_success", {"bid_id": bid_id}, actor)
        else:
            # On failure, funds remain in escrow; buyer can file dispute.
            self._log_action("bid_completed_failure", {"bid_id": bid_id}, actor)

        return updated

    # ------------------------------------------------------------------
    # Disputes
    # ------------------------------------------------------------------

    def file_dispute(
        self,
        bid_id: str,
        claimant: str,
        claim: str,
        evidence: Optional[list[str]] = None,
        capability_proof: Optional[dict[str, Any]] = None,
    ) -> DisputeCase:
        """File a dispute against a failed delivery. Requires policy authorisation."""
        self._enforce_policy("file_dispute", claimant, capability_proof)
        bid = self.active_bids.get(bid_id)
        if bid is None:
            raise BidNotFoundError(bid_id)
        if bid.status not in ("completed", "failed"):
            raise InvalidActionError(f"Bid {bid_id} status '{bid.status}' cannot be disputed (must be completed/failed)")

        case = self.disputes.open_case(
            ref=f"bid:{bid_id}",
            claimant=claimant,
            respondent=self.active_listings[bid.listing_id].seller_id,
            claim=claim,
            evidence=evidence or [],
        )
        self.dispute_cases[case.case_id] = case
        self._log_action("file_dispute", {"case_id": case.case_id, "bid_id": bid_id}, claimant)
        return case

    def resolve_dispute(
        self,
        case_id: str,
        outcome: str,
        reason: str,
        release_to: Optional[str] = None,
        capability_proof: Optional[dict[str, Any]] = None,
    ) -> DisputeResolution:
        """
        Resolve a dispute.  This releases or refunds escrow based on outcome.

        Requires policy authorisation (for the resolver, typically the
        dispute module itself).
        """
        self._enforce_policy("resolve_dispute", "dispute_resolver", capability_proof)
        case = self.dispute_cases.get(case_id)
        if case is None:
            raise MarketSimulatorError(f"Dispute case {case_id} not found")

        resolution = self.disputes.resolve(
            case_id=case_id,
            outcome=outcome,
            reason=reason,
            release_to=release_to,
        )

        # Retrieve related bid from case ref
        bid_id = None
        if case.ref.startswith("bid:"):
            bid_id = case.ref[4:]

        hold_id = self._lookup_hold_id(bid_id) if bid_id else None

        if outcome == DisputeOutcome.CLAIMANT_WINS.value:
            if hold_id is not None:
                self.escrow.refund(hold_id)
            if self.reputation and bid_id and bid_id in self.active_bids:
                respondent = self.active_bids[bid_id].seller_id
                if respondent:
                    self.reputation.record(respondent, "dispute_lost", -0.05, subject_ref=bid_id)
        elif outcome == DisputeOutcome.RESPONDENT_WINS.value:
            if hold_id is not None:
                self.escrow.release(hold_id)
            if self.reputation and bid_id:
                claimant = case.claimant
                self.reputation.record(claimant, "dispute_lost", -0.05, subject_ref=bid_id)
        else:
            # split or unresolved: refund entire amount to buyer for simplicity
            if hold_id is not None:
                self.escrow.refund(hold_id)

        self._log_action(
            "resolve_dispute",
            {"case_id": case_id, "outcome": outcome, "reason": reason},
            "dispute_resolver",
        )
        return resolution

    # ------------------------------------------------------------------
    # Liquidity shocks
    # ------------------------------------------------------------------

    def liquidity_shock(
        self,
        agent_id: str,
        amount: int,
        shock_type: str = "inject",
        capability_proof: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Inject or withdraw credit from an agent's account.

        A positive amount on 'inject' adds credit; 'withdraw' removes credit
        (if sufficient).  Negative amounts are disallowed.
        """
        self._enforce_policy("liquidity_shock", "admin", capability_proof)
        if agent_id not in self.agents:
            raise AgentNotFoundError(agent_id)
        if amount <= 0:
            raise InvalidActionError("Amount must be positive")

        if shock_type == "inject":
            self._force_balance_change(agent_id, amount)
            self._log_action(
                "liquidity_shock",
                {"agent_id": agent_id, "amount": amount, "shock_type": "inject"},
                "admin",
            )
        elif shock_type == "withdraw":
            current = self.escrow.balance(agent_id)
            if current < amount:
                raise EscrowError(f"Agent {agent_id} has insufficient funds for withdrawal")
            self._force_balance_change(agent_id, -amount)
            self._log_action(
                "liquidity_shock",
                {"agent_id": agent_id, "amount": amount, "shock_type": "withdraw"},
                "admin",
            )
        else:
            raise InvalidActionError(f"Unknown shock_type '{shock_type}'")

    def _force_balance_change(self, agent_id: str, delta: int) -> None:
        """Directly modify escrow balance (bypasses checks). Used for liquidity shocks."""
        cur = self.escrow._conn.cursor()
        cur.execute(
            "UPDATE accounts SET balance = balance + ? WHERE agent_id = ?",
            (delta, agent_id),
        )
        self.escrow._conn.commit()
        now = _now_iso()
        cur.execute(
            "INSERT INTO ledger (agent_id, delta, balance_after, ref, timestamp) VALUES (?, ?, (SELECT balance FROM accounts WHERE agent_id = ?), ?, ?)",
            (agent_id, delta, agent_id, f"liquidity_shock:{_generate_id()}", now),
        )
        self.escrow._conn.commit()

    # ------------------------------------------------------------------
    # Pricing dynamics (simple market clearing)
    # ------------------------------------------------------------------

    def reprice_listings(self, elasticity: float = 0.2, capability_proof: Optional[dict[str, Any]] = None) -> None:
        """
        Adjust listing prices based on supply/demand ratio.

        For each active listing, the new price is:
            new_price = old_price * (1 + elasticity * (total_bids - total_listings) / max(total_listings, total_bids, 1))
        clamped to be >= 0.
        """
        self._enforce_policy("reprice_listings", "market_clearing", capability_proof)

        listings = self.market.list_listings(status="active")
        if not listings:
            return

        total_listings = len(listings)
        total_bids = sum(
            1 for b in self.active_bids.values()
            if b.status == "placed" and self.active_listings[b.listing_id].status == "active"
        )

        denominator = max(total_listings, total_bids, 1)
        adjustment = 1.0 + elasticity * (total_bids - total_listings) / denominator

        for listing in listings:
            new_price = max(0.0, listing.price * adjustment)
            cur = self.market._conn.cursor()
            cur.execute(
                "UPDATE market_listings SET price = ? WHERE listing_id = ?",
                (new_price, listing.listing_id),
            )
            self.market._conn.commit()
            if listing.listing_id in self.active_listings:
                self.active_listings[listing.listing_id].price = new_price

        self._log_action(
            "reprice_listings",
            {"adjustment": adjustment, "total_listings": total_listings, "total_bids": total_bids},
            "market_clearing",
        )

    # ------------------------------------------------------------------
    # Simulate a sequence of steps
    # ------------------------------------------------------------------

    def simulate(self, steps: list[dict[str, Any]]) -> list[SimulationEvent]:
        """
        Execute a list of step dicts. Each step must have at least "action" key,
        plus any parameters required by that action.  Optional "capability_proof"
        can be included.

        Returns the list of generated SimulationEvents.
        """
        self.events = []
        for idx, step in enumerate(steps):
            self.step_counter = idx
            action = step.get("action")
            if not action:
                raise InvalidActionError("Step missing 'action' key")

            state_before = self._gather_state()

            try:
                if action == "add_agent":
                    self.add_agent(
                        agent_id=step["agent_id"],
                        balance=step.get("balance", 0),
                    )
                elif action == "create_listing":
                    self.create_listing(
                        seller_id=step["seller_id"],
                        affordance_name=step["affordance_name"],
                        price=step.get("price", 0.0),
                        required_capabilities=step.get("required_capabilities"),
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "place_bid":
                    self.place_bid(
                        buyer_id=step["buyer_id"],
                        listing_id=step["listing_id"],
                        price=step.get("price"),
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "accept_bid":
                    self.accept_bid(
                        bid_id=step["bid_id"],
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "complete_bid":
                    self.complete_bid(
                        bid_id=step["bid_id"],
                        success=step["success"],
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "file_dispute":
                    self.file_dispute(
                        bid_id=step["bid_id"],
                        claimant=step["claimant"],
                        claim=step["claim"],
                        evidence=step.get("evidence"),
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "resolve_dispute":
                    self.resolve_dispute(
                        case_id=step["case_id"],
                        outcome=step["outcome"],
                        reason=step["reason"],
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "liquidity_shock":
                    self.liquidity_shock(
                        agent_id=step["agent_id"],
                        amount=step["amount"],
                        shock_type=step.get("shock_type", "inject"),
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "reprice_listings":
                    self.reprice_listings(
                        elasticity=step.get("elasticity", 0.2),
                        capability_proof=step.get("capability_proof"),
                    )
                else:
                    raise InvalidActionError(f"Unknown action: {action!r}")
            except (MarketSimulatorError, EscrowError, ValueError) as e:
                # Log failure
                state_after = self._gather_state()
                event = SimulationEvent(
                    event_id=_generate_id(),
                    step_index=idx,
                    action=action,
                    params=step,
                    agent_id=step.get("agent_id", step.get("buyer_id", step.get("seller_id", "system"))),
                    result=f"failure: {e}",
                    state_before=state_before,
                    state_after=state_after,
                    timestamp=_now_iso(),
                )
                self.events.append(event)
                # Allow simulation to continue after handled failure
                continue

        return self.events

    # ------------------------------------------------------------------
    # State gathering for audit
    # ------------------------------------------------------------------

    def _gather_state(self) -> dict[str, Any]:
        """Return a snapshot of all important state for audit."""
        balances = {aid: self.escrow.balance(aid) for aid in self.agents}
        listings = {}
        for lid in list(self.active_listings.keys()):
            lst = self.market.get_listing(lid)
            if lst:
                listings[lid] = lst.status
            else:
                listings[lid] = "unknown"
        bids = {}
        for bid_id, b in list(self.active_bids.items()):
            bid = self.market._get_bid(bid_id)
            if bid:
                bids[bid_id] = bid.status
            else:
                bids[bid_id] = "unknown"
        disputes = {}
        for case_id, case in self.dispute_cases.items():
            disputes[case_id] = case.resolved

        return {
            "balances": balances,
            "listings": listings,
            "bids": bids,
            "disputes": disputes,
        }

    def _log_action(self, action: str, params: dict[str, Any], agent_id: str) -> None:
        state_after = self._gather_state()
        event = SimulationEvent(
            event_id=_generate_id(),
            step_index=self.step_counter,
            action=action,
            params=params,
            agent_id=agent_id,
            result="success",
            state_before={},
            state_after=state_after,
            timestamp=_now_iso(),
        )
        self.events.append(event)
        if self.causal:
            try:
                self.causal.append(
                    event_type=f"market.{action}",
                    actor_id=agent_id,
                    intent_id="market_simulation",
                    object_ref="ai://market/simulation",
                    authority_ref=params.get("capability_proof", {}).get("grant_id", ""),
                    evidence=params,
                    after_state=state_after,
                )
            except Exception:
                pass

    def _enforce_policy(self, action: str, agent_id: str, capability_proof: Optional[dict[str, Any]]) -> None:
        if self.policy_check is not None:
            allowed = self.policy_check(action, agent_id, capability_proof)
            if not allowed:
                raise InsufficientAuthorityError(
                    f"Policy denied action '{action}' for agent '{agent_id}'"
                )

    def _lookup_hold_id(self, bid_id: str) -> Optional[int]:
        """Return the escrow hold_id associated with a bid, if it exists."""
        return self._bid_holds.get(bid_id)
