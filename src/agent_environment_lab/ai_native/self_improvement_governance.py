"""
Self-improvement governance: policies for what the system may change without human approval.

Provides a governance layer that defines policies for autonomous changes,
including allowed change types, risk thresholds, authority requirements,
and audit logging. Enables later waves to inspect, replay, or verify
governance decisions.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GovernanceError(Exception):
    """Base exception for governance errors."""
    pass


class ChangeDeniedError(GovernanceError):
    """Raised when a proposed change is denied by governance policy."""
    def __init__(self, change_type: str, reason: str) -> None:
        self.change_type = change_type
        self.reason = reason
        super().__init__(f"Change '{change_type}' denied: {reason}")


class InvalidChangeTypeError(GovernanceError):
    """Raised when an invalid change type is specified."""
    pass


class InvalidRiskLevelError(GovernanceError):
    """Raised when an invalid risk level is specified."""
    pass


class AuthorityRequiredError(GovernanceError):
    """Raised when an operation requires explicit authority."""
    pass


# ---------------------------------------------------------------------------
# Enums / Constants
# ---------------------------------------------------------------------------


class ChangeType(str, Enum):
    """Types of changes that can be governed."""
    INSTRUMENT_VARIANT = "instrument_variant"
    POLICY_CHANGE = "policy_change"
    MEMORY_WRITE = "memory_write"
    MEMORY_DELETE = "memory_delete"
    MEMORY_REDACT = "memory_redact"
    INSTRUMENT_PROMOTION = "instrument_promotion"
    INSTRUMENT_ROLLBACK = "instrument_rollback"
    EVOLUTION_RUN = "evolution_run"
    BENCHMARK_RUN = "benchmark_run"
    SANDBOX_PROPOSAL = "sandbox_proposal"


class RiskLevel(str, Enum):
    """Risk levels for changes."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ApprovalRequirement(str, Enum):
    """Approval requirements for changes."""
    NONE = "none"  # No approval needed
    SELF_APPROVED = "self_approved"  # System can approve itself
    HUMAN_REVIEW = "human_review"  # Requires human review
    HUMAN_APPROVAL = "human_approval"  # Requires explicit human approval


# ---------------------------------------------------------------------------
# Default governance policies
# ---------------------------------------------------------------------------

# Default risk levels for each change type
DEFAULT_RISK_LEVELS: dict[str, RiskLevel] = {
    ChangeType.INSTRUMENT_VARIANT.value: RiskLevel.LOW,
    ChangeType.POLICY_CHANGE.value: RiskLevel.CRITICAL,
    ChangeType.MEMORY_WRITE.value: RiskLevel.LOW,
    ChangeType.MEMORY_DELETE.value: RiskLevel.HIGH,
    ChangeType.MEMORY_REDACT.value: RiskLevel.MEDIUM,
    ChangeType.INSTRUMENT_PROMOTION.value: RiskLevel.MEDIUM,
    ChangeType.INSTRUMENT_ROLLBACK.value: RiskLevel.MEDIUM,
    ChangeType.EVOLUTION_RUN.value: RiskLevel.LOW,
    ChangeType.BENCHMARK_RUN.value: RiskLevel.LOW,
    ChangeType.SANDBOX_PROPOSAL.value: RiskLevel.LOW,
}

# Default approval requirements for each risk level
DEFAULT_RISK_APPROVAL: dict[str, ApprovalRequirement] = {
    RiskLevel.LOW.value: ApprovalRequirement.NONE,
    RiskLevel.MEDIUM.value: ApprovalRequirement.SELF_APPROVED,
    RiskLevel.HIGH.value: ApprovalRequirement.HUMAN_REVIEW,
    RiskLevel.CRITICAL.value: ApprovalRequirement.HUMAN_APPROVAL,
}

# Change types that are never allowed without human approval
NEVER_AUTO_APPROVED: frozenset[str] = frozenset({
    ChangeType.POLICY_CHANGE.value,
})


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ChangeProposal:
    """A proposed change to be evaluated by governance."""
    proposal_id: str
    change_type: str
    description: str
    risk_level: str
    proposed_by: str
    authority_ref: str
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.proposal_id:
            self.proposal_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class GovernanceDecision:
    """Result of evaluating a change proposal against governance policies."""
    decision_id: str
    proposal_id: str
    change_type: str
    allowed: bool
    reason: str
    approval_requirement: str
    requires_human_approval: bool
    evaluated_by: str = "governance_engine"
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.decision_id:
            self.decision_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class GovernancePolicy:
    """A governance policy rule."""
    policy_id: str
    change_type: str
    risk_level: str
    approval_requirement: str
    enabled: bool = True
    description: str = ""
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.policy_id:
            self.policy_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()


# ---------------------------------------------------------------------------
# SelfImprovementGovernance
# ---------------------------------------------------------------------------


class SelfImprovementGovernance:
    """
    Governance layer for self-improvement changes.

    Defines policies for what the system may change without human approval.
    Maintains a SQLite-backed ledger of governance decisions for later
    inspection, replay, or verification.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        self._initialize_default_policies()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS governance_policies (
                policy_id TEXT PRIMARY KEY,
                change_type TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                approval_requirement TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_gov_policy_change_type
            ON governance_policies(change_type)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS governance_decisions (
                decision_id TEXT PRIMARY KEY,
                proposal_id TEXT NOT NULL,
                change_type TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                reason TEXT NOT NULL,
                approval_requirement TEXT NOT NULL,
                requires_human_approval INTEGER NOT NULL,
                evaluated_by TEXT NOT NULL DEFAULT 'governance_engine',
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_gov_decision_proposal
            ON governance_decisions(proposal_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_gov_decision_change_type
            ON governance_decisions(change_type)
        """)
        self._conn.commit()

    def _initialize_default_policies(self) -> None:
        """Initialize default governance policies if none exist."""
        cur = self._conn.cursor()
        cur.execute("SELECT COUNT(*) FROM governance_policies")
        count = cur.fetchone()[0]
        if count > 0:
            return

        for change_type_str, risk_level in DEFAULT_RISK_LEVELS.items():
            approval = DEFAULT_RISK_APPROVAL.get(risk_level.value, ApprovalRequirement.NONE)
            policy = GovernancePolicy(
                change_type=change_type_str,
                risk_level=risk_level.value,
                approval_requirement=approval.value,
                description=f"Default policy for {change_type_str}",
            )
            self._insert_policy(policy)

    def _insert_policy(self, policy: GovernancePolicy) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO governance_policies
               (policy_id, change_type, risk_level, approval_requirement,
                enabled, description, created_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                policy.policy_id,
                policy.change_type,
                policy.risk_level,
                policy.approval_requirement,
                1 if policy.enabled else 0,
                policy.description,
                policy.created_at,
                json.dumps(policy.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Policy management
    # ------------------------------------------------------------------

    def get_policy(self, change_type: str) -> Optional[GovernancePolicy]:
        """Get the governance policy for a change type.

        Returns None if no policy is defined for the change type.
        """
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM governance_policies WHERE change_type = ? AND enabled = 1",
            (change_type,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return GovernancePolicy(
            policy_id=row["policy_id"],
            change_type=row["change_type"],
            risk_level=row["risk_level"],
            approval_requirement=row["approval_requirement"],
            enabled=bool(row["enabled"]),
            description=row["description"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata"]),
        )

    def set_policy(
        self,
        change_type: str,
        risk_level: str,
        approval_requirement: str,
        description: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> GovernancePolicy:
        """Set or update the governance policy for a change type.

        Args:
            change_type: One of ChangeType values.
            risk_level: One of RiskLevel values.
            approval_requirement: One of ApprovalRequirement values.
            description: Optional description.
            metadata: Optional metadata dict.

        Returns:
            The updated GovernancePolicy.

        Raises:
            InvalidChangeTypeError: If change_type is invalid.
            InvalidRiskLevelError: If risk_level is invalid.
        """
        # Validate
        try:
            ChangeType(change_type)
        except ValueError:
            raise InvalidChangeTypeError(f"Invalid change type: {change_type!r}")

        try:
            RiskLevel(risk_level)
        except ValueError:
            raise InvalidRiskLevelError(f"Invalid risk level: {risk_level!r}")

        try:
            ApprovalRequirement(approval_requirement)
        except ValueError:
            raise InvalidRiskLevelError(f"Invalid approval requirement: {approval_requirement!r}")

        # Check if policy already exists
        existing = self.get_policy(change_type)
        now = _now_iso()

        if existing is not None:
            # Update existing
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE governance_policies
                   SET risk_level = ?, approval_requirement = ?, description = ?,
                       metadata = ?, created_at = ?
                   WHERE change_type = ?""",
                (
                    risk_level,
                    approval_requirement,
                    description,
                    json.dumps(metadata or {}, sort_keys=True),
                    now,
                    change_type,
                ),
            )
            self._conn.commit()
            policy_id = existing.policy_id
        else:
            # Create new
            policy = GovernancePolicy(
                change_type=change_type,
                risk_level=risk_level,
                approval_requirement=approval_requirement,
                description=description,
                metadata=metadata or {},
            )
            self._insert_policy(policy)
            policy_id = policy.policy_id

        return self._get_policy_by_id(policy_id)

    def _get_policy_by_id(self, policy_id: str) -> GovernancePolicy:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM governance_policies WHERE policy_id = ?",
            (policy_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise KeyError(f"Policy '{policy_id}' not found")
        return GovernancePolicy(
            policy_id=row["policy_id"],
            change_type=row["change_type"],
            risk_level=row["risk_level"],
            approval_requirement=row["approval_requirement"],
            enabled=bool(row["enabled"]),
            description=row["description"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata"]),
        )

    def list_policies(self) -> list[GovernancePolicy]:
        """List all governance policies."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM governance_policies ORDER BY change_type")
        return [
            GovernancePolicy(
                policy_id=row["policy_id"],
                change_type=row["change_type"],
                risk_level=row["risk_level"],
                approval_requirement=row["approval_requirement"],
                enabled=bool(row["enabled"]),
                description=row["description"],
                created_at=row["created_at"],
                metadata=json.loads(row["metadata"]),
            )
            for row in cur.fetchall()
        ]

    # ------------------------------------------------------------------
    # Change evaluation
    # ------------------------------------------------------------------

    def evaluate_change(
        self,
        change_type: str,
        description: str,
        proposed_by: str,
        authority_ref: str,
        payload: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> GovernanceDecision:
        """Evaluate a proposed change against governance policies.

        Args:
            change_type: One of ChangeType values.
            description: Human-readable description of the change.
            proposed_by: Who/what is proposing the change.
            authority_ref: Authority reference for the proposal.
            payload: Optional change payload.
            metadata: Optional metadata dict.

        Returns:
            A GovernanceDecision indicating whether the change is allowed.

        Raises:
            InvalidChangeTypeError: If change_type is invalid.
            AuthorityRequiredError: If authority_ref is empty.
        """
        # Validate
        try:
            ChangeType(change_type)
        except ValueError:
            raise InvalidChangeTypeError(f"Invalid change type: {change_type!r}")

        if not authority_ref:
            raise AuthorityRequiredError("authority_ref is required for change evaluation")

        # Get policy for this change type
        policy = self.get_policy(change_type)

        if policy is None:
            # No policy defined: deny by default (fail closed)
            decision = GovernanceDecision(
                proposal_id=_generate_id(),
                change_type=change_type,
                allowed=False,
                reason=f"No governance policy defined for change type '{change_type}'",
                approval_requirement=ApprovalRequirement.HUMAN_APPROVAL.value,
                requires_human_approval=True,
                metadata={"description": description, "proposed_by": proposed_by},
            )
            self._save_decision(decision)
            return decision

        # Check if this change type is never auto-approved
        if change_type in NEVER_AUTO_APPROVED:
            decision = GovernanceDecision(
                proposal_id=_generate_id(),
                change_type=change_type,
                allowed=False,
                reason=f"Change type '{change_type}' requires human approval and cannot be auto-approved",
                approval_requirement=ApprovalRequirement.HUMAN_APPROVAL.value,
                requires_human_approval=True,
                metadata={"description": description, "proposed_by": proposed_by},
            )
            self._save_decision(decision)
            return decision

        # Determine approval requirement
        approval_req = ApprovalRequirement(policy.approval_requirement)
        requires_human = approval_req in (
            ApprovalRequirement.HUMAN_REVIEW,
            ApprovalRequirement.HUMAN_APPROVAL,
        )

        # Determine if allowed
        if approval_req == ApprovalRequirement.NONE:
            allowed = True
            reason = f"Change type '{change_type}' with risk '{policy.risk_level}' requires no approval"
        elif approval_req == ApprovalRequirement.SELF_APPROVED:
            allowed = True
            reason = f"Change type '{change_type}' with risk '{policy.risk_level}' is self-approved"
        elif approval_req == ApprovalRequirement.HUMAN_REVIEW:
            allowed = True
            reason = f"Change type '{change_type}' with risk '{policy.risk_level}' requires human review (allowed pending review)"
        elif approval_req == ApprovalRequirement.HUMAN_APPROVAL:
            allowed = False
            reason = f"Change type '{change_type}' with risk '{policy.risk_level}' requires explicit human approval"
        else:
            allowed = False
            reason = f"Unknown approval requirement '{policy.approval_requirement}'"

        decision = GovernanceDecision(
            proposal_id=_generate_id(),
            change_type=change_type,
            allowed=allowed,
            reason=reason,
            approval_requirement=policy.approval_requirement,
            requires_human_approval=requires_human,
            metadata={
                "description": description,
                "proposed_by": proposed_by,
                "authority_ref": authority_ref,
                "risk_level": policy.risk_level,
                "payload": payload or {},
                **(metadata or {}),
            },
        )
        self._save_decision(decision)
        return decision

    def _save_decision(self, decision: GovernanceDecision) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO governance_decisions
               (decision_id, proposal_id, change_type, allowed, reason,
                approval_requirement, requires_human_approval, evaluated_by,
                created_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                decision.decision_id,
                decision.proposal_id,
                decision.change_type,
                1 if decision.allowed else 0,
                decision.reason,
                decision.approval_requirement,
                1 if decision.requires_human_approval else 0,
                decision.evaluated_by,
                decision.created_at,
                json.dumps(decision.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def get_decision(self, decision_id: str) -> Optional[GovernanceDecision]:
        """Retrieve a governance decision by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM governance_decisions WHERE decision_id = ?",
            (decision_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return GovernanceDecision(
            decision_id=row["decision_id"],
            proposal_id=row["proposal_id"],
            change_type=row["change_type"],
            allowed=bool(row["allowed"]),
            reason=row["reason"],
            approval_requirement=row["approval_requirement"],
            requires_human_approval=bool(row["requires_human_approval"]),
            evaluated_by=row["evaluated_by"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata"]),
        )

    def list_decisions(
        self,
        change_type: Optional[str] = None,
        allowed: Optional[bool] = None,
        limit: int = 100,
    ) -> list[GovernanceDecision]:
        """List governance decisions with optional filters."""
        query = "SELECT * FROM governance_decisions WHERE 1=1"
        params: list[Any] = []
        if change_type is not None:
            query += " AND change_type = ?"
            params.append(change_type)
        if allowed is not None:
            query += " AND allowed = ?"
            params.append(1 if allowed else 0)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        cur = self._conn.cursor()
        cur.execute(query, params)
        return [
            GovernanceDecision(
                decision_id=row["decision_id"],
                proposal_id=row["proposal_id"],
                change_type=row["change_type"],
                allowed=bool(row["allowed"]),
                reason=row["reason"],
                approval_requirement=row["approval_requirement"],
                requires_human_approval=bool(row["requires_human_approval"]),
                evaluated_by=row["evaluated_by"],
                created_at=row["created_at"],
                metadata=json.loads(row["metadata"]),
            )
            for row in cur.fetchall()
        ]

    def count_decisions(
        self,
        change_type: Optional[str] = None,
        allowed: Optional[bool] = None,
    ) -> int:
        """Count governance decisions with optional filters."""
        query = "SELECT COUNT(*) as cnt FROM governance_decisions WHERE 1=1"
        params: list[Any] = []
        if change_type is not None:
            query += " AND change_type = ?"
            params.append(change_type)
        if allowed is not None:
            query += " AND allowed = ?"
            params.append(1 if allowed else 0)

        cur = self._conn.cursor()
        cur.execute(query, params)
        row = cur.fetchone()
        return row["cnt"] if row else 0

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def can_change_without_approval(
        self,
        change_type: str,
        proposed_by: str,
        authority_ref: str,
        payload: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Quick check if a change type can be made without human approval.

        This is a convenience method that evaluates the change and returns
        True only if the change is allowed and does not require human approval.
        """
        decision = self.evaluate_change(
            change_type=change_type,
            description=f"Quick check for {change_type}",
            proposed_by=proposed_by,
            authority_ref=authority_ref,
            payload=payload,
        )
        return decision.allowed and not decision.requires_human_approval

    def require_change_approval(
        self,
        change_type: str,
        description: str,
        proposed_by: str,
        authority_ref: str,
        payload: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> GovernanceDecision:
        """Evaluate a change and raise ChangeDeniedError if denied.

        Returns the decision if allowed.
        Raises ChangeDeniedError if the change is denied.
        """
        decision = self.evaluate_change(
            change_type=change_type,
            description=description,
            proposed_by=proposed_by,
            authority_ref=authority_ref,
            payload=payload,
            metadata=metadata,
        )
        if not decision.allowed:
            raise ChangeDeniedError(change_type, decision.reason)
        return decision

    # ------------------------------------------------------------------
    # Inspection / summary
    # ------------------------------------------------------------------

    def inspect(self) -> dict[str, Any]:
        """Return a summary of the governance state for inspection."""
        policies = self.list_policies()
        decisions = self.list_decisions(limit=1000)

        policy_by_type: dict[str, dict[str, Any]] = {}
        for p in policies:
            policy_by_type[p.change_type] = {
                "risk_level": p.risk_level,
                "approval_requirement": p.approval_requirement,
                "enabled": p.enabled,
            }

        decision_counts: dict[str, int] = {}
        for d in decisions:
            decision_counts[d.change_type] = decision_counts.get(d.change_type, 0) + 1

        return {
            "total_policies": len(policies),
            "total_decisions": len(decisions),
            "policies": policy_by_type,
            "decision_counts": decision_counts,
            "never_auto_approved": sorted(NEVER_AUTO_APPROVED),
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

