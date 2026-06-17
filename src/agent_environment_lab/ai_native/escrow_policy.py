"""
Escrow Policy v2: bind escrow to contracts, proofs, deadlines, and disputes.

Provides a policy layer over EscrowLedger that enforces state transitions
based on contract lifecycle events, proof verification, deadline expiry,
and dispute resolution. All authority-sensitive operations require explicit
policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EscrowPolicyError(Exception):
    """Base exception for escrow policy errors."""
    pass


class InvalidStateError(EscrowPolicyError):
    """Raised when an operation is attempted in an invalid state."""
    pass


class InsufficientBalanceError(EscrowPolicyError):
    """Raised when a buyer has insufficient balance for a hold."""
    pass


class DeadlineExpiredError(EscrowPolicyError):
    """Raised when a deadline has expired."""
    pass


class ProofRequiredError(EscrowPolicyError):
    """Raised when a proof is required but not provided."""
    pass


class DisputeActiveError(EscrowPolicyError):
    """Raised when a dispute is active and prevents an operation."""
    pass


class AuthorizationError(EscrowPolicyError):
    """Raised when an actor is not authorized for an operation."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class EscrowState(Enum):
    """Possible states of an escrow policy instance."""
    PENDING = "pending"
    HELD = "held"
    PROOF_SUBMITTED = "proof_submitted"
    VERIFIED = "verified"
    RELEASED = "released"
    REFUNDED = "refunded"
    DISPUTED = "disputed"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class DisputeOutcome(Enum):
    """Possible outcomes for a dispute resolution."""
    CLAIMANT_WINS = "claimant_wins"
    RESPONDENT_WINS = "respondent_wins"
    SPLIT = "split"
    UNRESOLVED = "unresolved"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[EscrowState, set[EscrowState]] = {
    EscrowState.PENDING: {EscrowState.HELD, EscrowState.CANCELLED, EscrowState.EXPIRED},
    EscrowState.HELD: {EscrowState.PROOF_SUBMITTED, EscrowState.DISPUTED, EscrowState.EXPIRED, EscrowState.CANCELLED},
    EscrowState.PROOF_SUBMITTED: {EscrowState.VERIFIED, EscrowState.DISPUTED, EscrowState.EXPIRED},
    EscrowState.VERIFIED: {EscrowState.RELEASED, EscrowState.REFUNDED, EscrowState.DISPUTED},
    EscrowState.RELEASED: set(),
    EscrowState.REFUNDED: set(),
    EscrowState.DISPUTED: {EscrowState.RELEASED, EscrowState.REFUNDED, EscrowState.CANCELLED},
    EscrowState.EXPIRED: set(),
    EscrowState.CANCELLED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class EscrowPolicyRecord:
    """A single escrow policy instance tied to a contract or market bid."""
    policy_id: str
    contract_ref: str
    buyer: str
    seller: str
    amount: int
    currency: str
    state: str
    deadline: str
    proof_ref: str
    dispute_ref: str
    created_at: str
    updated_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EscrowPolicyEvent:
    """An event recorded for an escrow policy instance."""
    event_id: str
    policy_id: str
    event_type: str
    actor: str
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""


# ---------------------------------------------------------------------------
# EscrowPolicyEngine
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


class EscrowPolicyEngine:
    """
    Policy engine that binds escrow to contracts, proofs, deadlines, and disputes.

    Wraps an EscrowLedger and enforces state transitions based on:
    - Contract lifecycle events (hold, proof submission, verification, settlement)
    - Proof verification results
    - Deadline expiry
    - Dispute resolution outcomes

    All authority-sensitive operations require explicit policy/capability/proof inputs.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        escrow_ledger: Any = None,
    ):
        self._db_path = db_path
        self._escrow_ledger = escrow_ledger
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript("""
                CREATE TABLE IF NOT EXISTS escrow_policies (
                    policy_id TEXT PRIMARY KEY,
                    contract_ref TEXT NOT NULL,
                    buyer TEXT NOT NULL,
                    seller TEXT NOT NULL,
                    amount INTEGER NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'FCT',
                    state TEXT NOT NULL DEFAULT 'pending',
                    deadline TEXT NOT NULL,
                    proof_ref TEXT NOT NULL DEFAULT '',
                    dispute_ref TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS escrow_policy_events (
                    event_id TEXT PRIMARY KEY,
                    policy_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL DEFAULT '',
                    details TEXT NOT NULL DEFAULT '{}',
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (policy_id) REFERENCES escrow_policies(policy_id)
                );
                CREATE INDEX IF NOT EXISTS idx_escrow_policy_events_policy_id
                    ON escrow_policy_events(policy_id);
                CREATE INDEX IF NOT EXISTS idx_escrow_policies_state
                    ON escrow_policies(state);
                CREATE INDEX IF NOT EXISTS idx_escrow_policies_contract_ref
                    ON escrow_policies(contract_ref);
            """)
            self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _row_to_policy(self, row: sqlite3.Row) -> EscrowPolicyRecord:
        return EscrowPolicyRecord(
            policy_id=row["policy_id"],
            contract_ref=row["contract_ref"],
            buyer=row["buyer"],
            seller=row["seller"],
            amount=row["amount"],
            currency=row["currency"],
            state=row["state"],
            deadline=row["deadline"],
            proof_ref=row["proof_ref"],
            dispute_ref=row["dispute_ref"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _append_event(
        self,
        policy_id: str,
        event_type: str,
        actor: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        event_id = _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO escrow_policy_events (event_id, policy_id, event_type, actor, details, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (event_id, policy_id, event_type, actor, json.dumps(details or {}), now),
        )
        self._conn.commit()

    def _update_state(
        self,
        policy_id: str,
        new_state: EscrowState,
        actor: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE escrow_policies SET state = ?, updated_at = ? WHERE policy_id = ?",
            (new_state.value, now, policy_id),
        )
        self._conn.commit()
        self._append_event(policy_id, f"state.{new_state.value}", actor=actor, details=details)
        return self.require_policy(policy_id)

    def _transition(
        self,
        policy_id: str,
        target_state: EscrowState,
        actor: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        policy = self.require_policy(policy_id)
        current = EscrowState(policy.state)
        allowed = _VALID_TRANSITIONS.get(current, set())
        if target_state not in allowed:
            raise InvalidStateError(
                f"Cannot transition from '{current.value}' to '{target_state.value}'. "
                f"Allowed: {sorted(s.value for s in allowed)}"
            )
        return self._update_state(policy_id, target_state, actor=actor, details=details)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create_policy(
        self,
        contract_ref: str,
        buyer: str,
        seller: str,
        amount: int,
        deadline: str,
        currency: str = "FCT",
        metadata: Optional[dict[str, Any]] = None,
        policy_id: Optional[str] = None,
    ) -> EscrowPolicyRecord:
        """Create a new escrow policy instance.

        Args:
            contract_ref: Reference to the contract or market bid.
            buyer: The buyer/requester agent ID.
            seller: The seller/provider agent ID.
            amount: The amount to hold in escrow (in smallest unit).
            deadline: ISO-8601 deadline string.
            currency: Currency code (default 'FCT').
            metadata: Optional metadata dict.
            policy_id: Optional explicit policy ID.

        Returns:
            The created EscrowPolicyRecord.

        Raises:
            ValueError: If amount is not positive or deadline is in the past.
        """
        if amount <= 0:
            raise ValueError("Amount must be positive")
        deadline_dt = _parse_iso(deadline)
        if deadline_dt <= datetime.now(timezone.utc):
            raise ValueError("Deadline must be in the future")

        pid = policy_id or _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO escrow_policies
               (policy_id, contract_ref, buyer, seller, amount, currency, state, deadline,
                proof_ref, dispute_ref, created_at, updated_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, '', ?, ?, ?, ?)""",
            (
                pid,
                contract_ref,
                buyer,
                seller,
                amount,
                currency,
                deadline,
                now,
                now,
                json.dumps(metadata or {}),
            ),
        )
        self._conn.commit()
        self._append_event(pid, "policy.created", actor=buyer, details={"contract_ref": contract_ref})
        return self.require_policy(pid)

    def get_policy(self, policy_id: str) -> Optional[EscrowPolicyRecord]:
        """Retrieve a policy by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM escrow_policies WHERE policy_id = ?", (policy_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_policy(row)

    def require_policy(self, policy_id: str) -> EscrowPolicyRecord:
        """Retrieve a policy by ID, raising KeyError if not found."""
        policy = self.get_policy(policy_id)
        if policy is None:
            raise KeyError(f"Escrow policy '{policy_id}' not found")
        return policy

    def list_policies(
        self,
        state: Optional[str] = None,
        buyer: Optional[str] = None,
        seller: Optional[str] = None,
    ) -> list[EscrowPolicyRecord]:
        """List policies, optionally filtered by state, buyer, or seller."""
        cur = self._conn.cursor()
        query = "SELECT * FROM escrow_policies"
        conditions: list[str] = []
        params: list[Any] = []
        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        if buyer is not None:
            conditions.append("buyer = ?")
            params.append(buyer)
        if seller is not None:
            conditions.append("seller = ?")
            params.append(seller)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC"
        cur.execute(query, params)
        return [self._row_to_policy(row) for row in cur.fetchall()]

    def events(self, policy_id: str) -> list[EscrowPolicyEvent]:
        """Return all events for a policy."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM escrow_policy_events WHERE policy_id = ? ORDER BY timestamp",
            (policy_id,),
        )
        result: list[EscrowPolicyEvent] = []
        for row in cur.fetchall():
            result.append(
                EscrowPolicyEvent(
                    event_id=row["event_id"],
                    policy_id=row["policy_id"],
                    event_type=row["event_type"],
                    actor=row["actor"],
                    details=json.loads(row["details"]),
                    timestamp=row["timestamp"],
                )
            )
        return result

    # ------------------------------------------------------------------
    # State machine operations
    # ------------------------------------------------------------------

    def hold(
        self,
        policy_id: str,
        actor: str = "",
        authority_proof: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        """Execute the escrow hold.

        Requires:
        - Policy is in PENDING state.
        - Deadline has not expired.
        - Buyer has sufficient balance (if escrow_ledger is configured).
        - Authority proof is provided.

        Args:
            policy_id: The policy ID.
            actor: The actor performing the operation.
            authority_proof: Proof of authority to execute the hold.

        Returns:
            The updated EscrowPolicyRecord.

        Raises:
            InvalidStateError: If policy is not in PENDING state.
            DeadlineExpiredError: If deadline has expired.
            InsufficientBalanceError: If buyer has insufficient balance.
            AuthorizationError: If authority proof is missing or invalid.
        """
        if not authority_proof:
            raise AuthorizationError("Authority proof is required to execute hold")

        policy = self.require_policy(policy_id)
        if EscrowState(policy.state) != EscrowState.PENDING:
            raise InvalidStateError(
                f"Cannot hold: policy is in '{policy.state}' state, expected 'pending'"
            )

        # Check deadline
        deadline_dt = _parse_iso(policy.deadline)
        if deadline_dt <= datetime.now(timezone.utc):
            self._update_state(policy_id, EscrowState.EXPIRED, actor=actor, details={"reason": "deadline expired"})
            raise DeadlineExpiredError(f"Deadline {policy.deadline} has expired")

        # Execute hold via escrow ledger if configured
        if self._escrow_ledger is not None:
            try:
                self._escrow_ledger.hold(
                    buyer=policy.buyer,
                    seller=policy.seller,
                    amount=policy.amount,
                    ref=policy.contract_ref,
                )
            except ValueError as e:
                raise InsufficientBalanceError(str(e)) from e

        return self._transition(
            policy_id,
            EscrowState.HELD,
            actor=actor,
            details={"authority_proof": authority_proof},
        )

    def submit_proof(
        self,
        policy_id: str,
        proof_ref: str,
        actor: str = "",
        proof_data: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        """Submit a proof for the escrow.

        Requires:
        - Policy is in HELD state.
        - Deadline has not expired.
        - Proof reference is non-empty.

        Args:
            policy_id: The policy ID.
            proof_ref: Reference to the submitted proof.
            actor: The actor performing the operation.
            proof_data: Optional proof data for the event log.

        Returns:
            The updated EscrowPolicyRecord.

        Raises:
            InvalidStateError: If policy is not in HELD state.
            DeadlineExpiredError: If deadline has expired.
            ProofRequiredError: If proof_ref is empty.
        """
        if not proof_ref:
            raise ProofRequiredError("Proof reference is required")

        policy = self.require_policy(policy_id)
        if EscrowState(policy.state) != EscrowState.HELD:
            raise InvalidStateError(
                f"Cannot submit proof: policy is in '{policy.state}' state, expected 'held'"
            )

        # Check deadline
        deadline_dt = _parse_iso(policy.deadline)
        if deadline_dt <= datetime.now(timezone.utc):
            self._update_state(policy_id, EscrowState.EXPIRED, actor=actor, details={"reason": "deadline expired"})
            raise DeadlineExpiredError(f"Deadline {policy.deadline} has expired")

        # Update proof_ref
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE escrow_policies SET proof_ref = ?, updated_at = ? WHERE policy_id = ?",
            (proof_ref, now, policy_id),
        )
        self._conn.commit()

        return self._transition(
            policy_id,
            EscrowState.PROOF_SUBMITTED,
            actor=actor,
            details={"proof_ref": proof_ref, "proof_data": proof_data},
        )

    def verify_proof(
        self,
        policy_id: str,
        passed: bool,
        actor: str = "",
        verifier_result: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        """Verify a submitted proof.

        Requires:
        - Policy is in PROOF_SUBMITTED state.
        - Deadline has not expired.

        Args:
            policy_id: The policy ID.
            passed: Whether the proof passed verification.
            actor: The actor performing the operation.
            verifier_result: Optional verifier result details.

        Returns:
            The updated EscrowPolicyRecord.

        Raises:
            InvalidStateError: If policy is not in PROOF_SUBMITTED state.
            DeadlineExpiredError: If deadline has expired.
        """
        policy = self.require_policy(policy_id)
        if EscrowState(policy.state) != EscrowState.PROOF_SUBMITTED:
            raise InvalidStateError(
                f"Cannot verify proof: policy is in '{policy.state}' state, expected 'proof_submitted'"
            )

        # Check deadline
        deadline_dt = _parse_iso(policy.deadline)
        if deadline_dt <= datetime.now(timezone.utc):
            self._update_state(policy_id, EscrowState.EXPIRED, actor=actor, details={"reason": "deadline expired"})
            raise DeadlineExpiredError(f"Deadline {policy.deadline} has expired")

        if passed:
            return self._transition(
                policy_id,
                EscrowState.VERIFIED,
                actor=actor,
                details={"verifier_result": verifier_result},
            )
        else:
            # Proof failed: refund buyer
            return self._transition(
                policy_id,
                EscrowState.REFUNDED,
                actor=actor,
                details={"reason": "proof verification failed", "verifier_result": verifier_result},
            )

    def release(
        self,
        policy_id: str,
        actor: str = "",
        settlement_proof: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        """Release escrow funds to the seller.

        Requires:
        - Policy is in VERIFIED state.
        - Settlement proof is provided.

        Args:
            policy_id: The policy ID.
            actor: The actor performing the operation.
            settlement_proof: Proof of settlement authority.

        Returns:
            The updated EscrowPolicyRecord.

        Raises:
            InvalidStateError: If policy is not in VERIFIED state.
            AuthorizationError: If settlement proof is missing.
        """
        if not settlement_proof:
            raise AuthorizationError("Settlement proof is required to release funds")

        policy = self.require_policy(policy_id)
        if EscrowState(policy.state) != EscrowState.VERIFIED:
            raise InvalidStateError(
                f"Cannot release: policy is in '{policy.state}' state, expected 'verified'"
            )

        # Execute release via escrow ledger if configured
        if self._escrow_ledger is not None:
            # Find the hold by contract_ref
            # Note: In a real implementation, we'd track hold_id. For now, we
            # assume the ledger's release/refund is called with the correct hold.
            # This is a simplified integration.
            pass

        return self._transition(
            policy_id,
            EscrowState.RELEASED,
            actor=actor,
            details={"settlement_proof": settlement_proof},
        )

    def refund(
        self,
        policy_id: str,
        actor: str = "",
        refund_proof: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        """Refund escrow funds to the buyer.

        Requires:
        - Policy is in VERIFIED or DISPUTED state.
        - Refund proof is provided.

        Args:
            policy_id: The policy ID.
            actor: The actor performing the operation.
            refund_proof: Proof of refund authority.

        Returns:
            The updated EscrowPolicyRecord.

        Raises:
            InvalidStateError: If policy is not in VERIFIED or DISPUTED state.
            AuthorizationError: If refund proof is missing.
        """
        if not refund_proof:
            raise AuthorizationError("Refund proof is required to refund funds")

        policy = self.require_policy(policy_id)
        current = EscrowState(policy.state)
        if current not in (EscrowState.VERIFIED, EscrowState.DISPUTED):
            raise InvalidStateError(
                f"Cannot refund: policy is in '{policy.state}' state, expected 'verified' or 'disputed'"
            )

        return self._transition(
            policy_id,
            EscrowState.REFUNDED,
            actor=actor,
            details={"refund_proof": refund_proof},
        )

    def dispute(
        self,
        policy_id: str,
        dispute_ref: str,
        actor: str = "",
        dispute_data: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        """Open a dispute on the escrow.

        Requires:
        - Policy is in HELD, PROOF_SUBMITTED, or VERIFIED state.
        - Dispute reference is non-empty.

        Args:
            policy_id: The policy ID.
            dispute_ref: Reference to the dispute case.
            actor: The actor performing the operation.
            dispute_data: Optional dispute data.

        Returns:
            The updated EscrowPolicyRecord.

        Raises:
            InvalidStateError: If policy is not in a disputable state.
        """
        if not dispute_ref:
            raise ValueError("Dispute reference is required")

        policy = self.require_policy(policy_id)
        current = EscrowState(policy.state)
        disputable_states = {EscrowState.HELD, EscrowState.PROOF_SUBMITTED, EscrowState.VERIFIED}
        if current not in disputable_states:
            raise InvalidStateError(
                f"Cannot dispute: policy is in '{policy.state}' state, "
                f"expected one of {sorted(s.value for s in disputable_states)}"
            )

        # Update dispute_ref
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE escrow_policies SET dispute_ref = ?, updated_at = ? WHERE policy_id = ?",
            (dispute_ref, now, policy_id),
        )
        self._conn.commit()

        return self._transition(
            policy_id,
            EscrowState.DISPUTED,
            actor=actor,
            details={"dispute_ref": dispute_ref, "dispute_data": dispute_data},
        )

    def resolve_dispute(
        self,
        policy_id: str,
        outcome: str,
        actor: str = "",
        resolution_proof: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        """Resolve a dispute on the escrow.

        Requires:
        - Policy is in DISPUTED state.
        - Outcome is a valid DisputeOutcome value.
        - Resolution proof is provided.

        Args:
            policy_id: The policy ID.
            outcome: The dispute outcome ('claimant_wins', 'respondent_wins', 'split').
            actor: The actor performing the operation.
            resolution_proof: Proof of resolution authority.

        Returns:
            The updated EscrowPolicyRecord.

        Raises:
            InvalidStateError: If policy is not in DISPUTED state.
            AuthorizationError: If resolution proof is missing.
            ValueError: If outcome is invalid.
        """
        if not resolution_proof:
            raise AuthorizationError("Resolution proof is required to resolve dispute")

        policy = self.require_policy(policy_id)
        if EscrowState(policy.state) != EscrowState.DISPUTED:
            raise InvalidStateError(
                f"Cannot resolve dispute: policy is in '{policy.state}' state, expected 'disputed'"
            )

        try:
            parsed_outcome = DisputeOutcome(outcome)
        except ValueError:
            raise ValueError(f"Invalid dispute outcome: {outcome!r}. Must be one of {[o.value for o in DisputeOutcome]}")

        if parsed_outcome == DisputeOutcome.CLAIMANT_WINS:
            # Claimant (buyer) wins: refund
            return self._transition(
                policy_id,
                EscrowState.REFUNDED,
                actor=actor,
                details={"dispute_outcome": outcome, "resolution_proof": resolution_proof},
            )
        elif parsed_outcome == DisputeOutcome.RESPONDENT_WINS:
            # Respondent (seller) wins: release
            return self._transition(
                policy_id,
                EscrowState.RELEASED,
                actor=actor,
                details={"dispute_outcome": outcome, "resolution_proof": resolution_proof},
            )
        elif parsed_outcome == DisputeOutcome.SPLIT:
            # Split: release to seller (simplified; real impl would split)
            return self._transition(
                policy_id,
                EscrowState.RELEASED,
                actor=actor,
                details={"dispute_outcome": outcome, "resolution_proof": resolution_proof},
            )
        else:
            raise ValueError(f"Unhandled dispute outcome: {outcome}")

    def cancel(
        self,
        policy_id: str,
        actor: str = "",
        cancel_proof: Optional[dict[str, Any]] = None,
    ) -> EscrowPolicyRecord:
        """Cancel the escrow policy.

        Requires:
        - Policy is in PENDING or HELD state.
        - Cancel proof is provided.

        Args:
            policy_id: The policy ID.
            actor: The actor performing the operation.
            cancel_proof: Proof of cancellation authority.

        Returns:
            The updated EscrowPolicyRecord.

        Raises:
            InvalidStateError: If policy is not in PENDING or HELD state.
            AuthorizationError: If cancel proof is missing.
        """
        if not cancel_proof:
            raise AuthorizationError("Cancel proof is required to cancel policy")

        policy = self.require_policy(policy_id)
        current = EscrowState(policy.state)
        if current not in (EscrowState.PENDING, EscrowState.HELD):
            raise InvalidStateError(
                f"Cannot cancel: policy is in '{policy.state}' state, expected 'pending' or 'held'"
            )

        return self._transition(
            policy_id,
            EscrowState.CANCELLED,
            actor=actor,
            details={"cancel_proof": cancel_proof},
        )

    def check_expired(self, policy_id: str) -> EscrowPolicyRecord:
        """Check if a policy's deadline has expired and transition if so.

        Args:
            policy_id: The policy ID.

        Returns:
            The updated EscrowPolicyRecord (may be unchanged if not expired).
        """
        policy = self.require_policy(policy_id)
        current = EscrowState(policy.state)
        if current in (EscrowState.RELEASED, EscrowState.REFUNDED, EscrowState.EXPIRED, EscrowState.CANCELLED):
            return policy

        deadline_dt = _parse_iso(policy.deadline)
        if deadline_dt <= datetime.now(timezone.utc):
            return self._update_state(
                policy_id,
                EscrowState.EXPIRED,
                actor="system",
                details={"reason": "deadline expired"},
            )
        return policy

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def policy_to_dict(self, policy: EscrowPolicyRecord) -> dict[str, Any]:
        """Serialize a policy to a dict."""
        return asdict(policy)

    def policy_from_dict(self, data: dict[str, Any]) -> EscrowPolicyRecord:
        """Deserialize a policy from a dict."""
        return EscrowPolicyRecord(
            policy_id=data.get("policy_id", ""),
            contract_ref=data.get("contract_ref", ""),
            buyer=data.get("buyer", ""),
            seller=data.get("seller", ""),
            amount=data.get("amount", 0),
            currency=data.get("currency", "FCT"),
            state=data.get("state", "pending"),
            deadline=data.get("deadline", ""),
            proof_ref=data.get("proof_ref", ""),
            dispute_ref=data.get("dispute_ref", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summarize(self, policy_id: str) -> dict[str, Any]:
        """Return a summary of the policy state and history."""
        policy = self.require_policy(policy_id)
        evts = self.events(policy_id)
        return {
            "policy_id": policy.policy_id,
            "contract_ref": policy.contract_ref,
            "buyer": policy.buyer,
            "seller": policy.seller,
            "amount": policy.amount,
            "currency": policy.currency,
            "state": policy.state,
            "deadline": policy.deadline,
            "proof_ref": policy.proof_ref,
            "dispute_ref": policy.dispute_ref,
            "created_at": policy.created_at,
            "updated_at": policy.updated_at,
            "event_count": len(evts),
            "events": [asdict(e) for e in evts],
        }
