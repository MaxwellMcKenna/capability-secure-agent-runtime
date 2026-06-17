"""
Enterprise policy pack: org policy templates for data, approvals, routing, and audit.

Provides a set of composable policy templates that can be used to define
organizational policies for data handling, approval workflows, routing
decisions, and audit requirements. Each template models state transitions
explicitly for later inspection, replay, or verification.

All authority-sensitive operations require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.schemas import validate_object


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_DATA_CLASSIFICATIONS = frozenset({
    "public",
    "internal",
    "confidential",
    "restricted",
    "critical",
})

VALID_APPROVAL_TYPES = frozenset({
    "single",
    "dual",
    "escalation",
    "committee",
    "auto",
})

VALID_ROUTING_STRATEGIES = frozenset({
    "round_robin",
    "least_busy",
    "capability_match",
    "reputation_weighted",
    "cost_optimized",
    "random",
    "manual",
})

VALID_AUDIT_LEVELS = frozenset({
    "none",
    "metadata",
    "full",
    "realtime",
})

VALID_POLICY_STATES = frozenset({
    "draft",
    "active",
    "paused",
    "archived",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EnterprisePolicyError(Exception):
    """Base exception for enterprise policy errors."""
    pass


class UnknownClassificationError(EnterprisePolicyError):
    """Raised when an unknown data classification is used."""

    def __init__(self, classification: str) -> None:
        self.classification = classification
        super().__init__(f"Unknown data classification: {classification!r}")


class UnknownApprovalTypeError(EnterprisePolicyError):
    """Raised when an unknown approval type is used."""

    def __init__(self, approval_type: str) -> None:
        self.approval_type = approval_type
        super().__init__(f"Unknown approval type: {approval_type!r}")


class UnknownRoutingStrategyError(EnterprisePolicyError):
    """Raised when an unknown routing strategy is used."""

    def __init__(self, strategy: str) -> None:
        self.strategy = strategy
        super().__init__(f"Unknown routing strategy: {strategy!r}")


class UnknownAuditLevelError(EnterprisePolicyError):
    """Raised when an unknown audit level is used."""

    def __init__(self, level: str) -> None:
        self.level = level
        super().__init__(f"Unknown audit level: {level!r}")


class UnknownPolicyStateError(EnterprisePolicyError):
    """Raised when an unknown policy state is used."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(f"Unknown policy state: {state!r}")


class PolicyViolationError(EnterprisePolicyError):
    """Raised when a policy check fails."""

    def __init__(self, policy_name: str, reason: str) -> None:
        self.policy_name = policy_name
        self.reason = reason
        super().__init__(f"Policy '{policy_name}' violation: {reason}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DataPolicyTemplate:
    """Template for data handling policies."""
    policy_id: str
    name: str
    description: str
    classification: str
    allowed_actions: frozenset[str] = field(default_factory=lambda: frozenset({"read", "write"}))
    denied_actions: frozenset[str] = field(default_factory=frozenset)
    require_encryption: bool = True
    require_audit: bool = True
    require_approval_for_export: bool = False
    max_retention_days: int = 365
    allowed_destinations: frozenset[str] = field(default_factory=frozenset)
    blocked_destinations: frozenset[str] = field(default_factory=frozenset)
    require_masking: bool = False
    masking_patterns: frozenset[str] = field(default_factory=frozenset)
    notify_on_access: bool = False
    notify_on_export: bool = True
    state: str = "active"

    def __post_init__(self) -> None:
        if self.classification not in VALID_DATA_CLASSIFICATIONS:
            raise UnknownClassificationError(self.classification)
        if self.state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(self.state)


@dataclass(frozen=True)
class ApprovalPolicyTemplate:
    """Template for approval workflow policies."""
    policy_id: str
    name: str
    description: str
    approval_type: str
    required_approvers: int = 1
    approver_roles: frozenset[str] = field(default_factory=frozenset)
    escalation_roles: frozenset[str] = field(default_factory=frozenset)
    escalation_timeout_minutes: int = 0
    auto_approve_conditions: dict[str, Any] = field(default_factory=dict)
    require_justification: bool = True
    require_evidence: bool = False
    max_pending_duration_minutes: int = 10080  # 7 days
    notify_on_approval: bool = True
    notify_on_rejection: bool = True
    notify_on_escalation: bool = True
    state: str = "active"

    def __post_init__(self) -> None:
        if self.approval_type not in VALID_APPROVAL_TYPES:
            raise UnknownApprovalTypeError(self.approval_type)
        if self.state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(self.state)


@dataclass(frozen=True)
class RoutingPolicyTemplate:
    """Template for routing decision policies."""
    policy_id: str
    name: str
    description: str
    strategy: str
    source_domains: frozenset[str] = field(default_factory=frozenset)
    target_pools: frozenset[str] = field(default_factory=frozenset)
    capability_requirements: frozenset[str] = field(default_factory=frozenset)
    min_reputation: float = 0.0
    max_cost: float = 0.0
    require_human_approval: bool = False
    require_audit: bool = True
    max_queue_depth: int = 100
    timeout_seconds: int = 300
    fallback_strategy: str = "random"
    state: str = "active"

    def __post_init__(self) -> None:
        if self.strategy not in VALID_ROUTING_STRATEGIES:
            raise UnknownRoutingStrategyError(self.strategy)
        if self.fallback_strategy not in VALID_ROUTING_STRATEGIES:
            raise UnknownRoutingStrategyError(self.fallback_strategy)
        if self.state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(self.state)


@dataclass(frozen=True)
class AuditPolicyTemplate:
    """Template for audit requirement policies."""
    policy_id: str
    name: str
    description: str
    audit_level: str
    tracked_actions: frozenset[str] = field(default_factory=lambda: frozenset({"create", "read", "update", "delete", "export", "grant", "revoke"}))
    tracked_domains: frozenset[str] = field(default_factory=frozenset)
    retention_days: int = 365
    require_checksum: bool = True
    require_actor_identity: bool = True
    require_timestamp: bool = True
    require_evidence: bool = False
    alert_on_anomaly: bool = False
    anomaly_threshold: float = 0.0
    notify_on_violation: bool = True
    notify_roles: frozenset[str] = field(default_factory=frozenset)
    state: str = "active"

    def __post_init__(self) -> None:
        if self.audit_level not in VALID_AUDIT_LEVELS:
            raise UnknownAuditLevelError(self.audit_level)
        if self.state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(self.state)


@dataclass(frozen=True)
class EnterprisePolicyPack:
    """A complete pack of enterprise policies."""
    pack_id: str
    name: str
    description: str
    version: str = "1.0.0"
    data_policies: tuple[DataPolicyTemplate, ...] = field(default_factory=tuple)
    approval_policies: tuple[ApprovalPolicyTemplate, ...] = field(default_factory=tuple)
    routing_policies: tuple[RoutingPolicyTemplate, ...] = field(default_factory=tuple)
    audit_policies: tuple[AuditPolicyTemplate, ...] = field(default_factory=tuple)
    created_at: str = ""
    updated_at: str = ""
    state: str = "active"

    def __post_init__(self) -> None:
        if self.state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(self.state)


# ---------------------------------------------------------------------------
# Policy state transitions
# ---------------------------------------------------------------------------


@dataclass
class PolicyStateTransition:
    """A recorded state transition for a policy decision."""
    transition_id: str
    policy_type: str
    policy_id: str
    action: str
    actor: str
    target: str
    before_state: dict[str, Any]
    after_state: dict[str, Any]
    allowed: bool
    reason: str
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Evaluation results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DataPolicyEvaluation:
    """Result of evaluating a data policy against an action."""
    allowed: bool
    reason: str
    policy_id: str
    policy_name: str
    classification: str
    violations: list[str] = field(default_factory=list)
    requires_approval: bool = False
    requires_encryption: bool = False
    requires_audit: bool = False
    requires_masking: bool = False
    notify: bool = False


@dataclass(frozen=True)
class ApprovalPolicyEvaluation:
    """Result of evaluating an approval policy against a request."""
    allowed: bool
    reason: str
    policy_id: str
    policy_name: str
    approval_type: str
    required_approvers: int = 0
    approver_roles: frozenset[str] = field(default_factory=frozenset)
    requires_escalation: bool = False
    escalation_roles: frozenset[str] = field(default_factory=frozenset)
    auto_approved: bool = False
    violations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RoutingPolicyEvaluation:
    """Result of evaluating a routing policy against a request."""
    allowed: bool
    reason: str
    policy_id: str
    policy_name: str
    strategy: str
    target_pool: str = ""
    requires_human_approval: bool = False
    violations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AuditPolicyEvaluation:
    """Result of evaluating an audit policy against an action."""
    allowed: bool
    reason: str
    policy_id: str
    policy_name: str
    audit_level: str
    requires_logging: bool = False
    requires_alert: bool = False
    violations: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# EnterprisePolicyEngine
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class EnterprisePolicyEngine:
    """
    Enterprise policy engine for managing and evaluating org policy templates
    for data, approvals, routing, and audit.

    All state transitions are recorded for later inspection, replay, or
    verification.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
    ) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()

        # Data policies
        cur.execute("""
            CREATE TABLE IF NOT EXISTS data_policies (
                policy_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                classification TEXT NOT NULL,
                allowed_actions TEXT NOT NULL DEFAULT '[]',
                denied_actions TEXT NOT NULL DEFAULT '[]',
                require_encryption INTEGER NOT NULL DEFAULT 1,
                require_audit INTEGER NOT NULL DEFAULT 1,
                require_approval_for_export INTEGER NOT NULL DEFAULT 0,
                max_retention_days INTEGER NOT NULL DEFAULT 365,
                allowed_destinations TEXT NOT NULL DEFAULT '[]',
                blocked_destinations TEXT NOT NULL DEFAULT '[]',
                require_masking INTEGER NOT NULL DEFAULT 0,
                masking_patterns TEXT NOT NULL DEFAULT '[]',
                notify_on_access INTEGER NOT NULL DEFAULT 0,
                notify_on_export INTEGER NOT NULL DEFAULT 1,
                state TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # Approval policies
        cur.execute("""
            CREATE TABLE IF NOT EXISTS approval_policies (
                policy_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                approval_type TEXT NOT NULL,
                required_approvers INTEGER NOT NULL DEFAULT 1,
                approver_roles TEXT NOT NULL DEFAULT '[]',
                escalation_roles TEXT NOT NULL DEFAULT '[]',
                escalation_timeout_minutes INTEGER NOT NULL DEFAULT 0,
                auto_approve_conditions TEXT NOT NULL DEFAULT '{}',
                require_justification INTEGER NOT NULL DEFAULT 1,
                require_evidence INTEGER NOT NULL DEFAULT 0,
                max_pending_duration_minutes INTEGER NOT NULL DEFAULT 10080,
                notify_on_approval INTEGER NOT NULL DEFAULT 1,
                notify_on_rejection INTEGER NOT NULL DEFAULT 1,
                notify_on_escalation INTEGER NOT NULL DEFAULT 1,
                state TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # Routing policies
        cur.execute("""
            CREATE TABLE IF NOT EXISTS routing_policies (
                policy_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                strategy TEXT NOT NULL,
                source_domains TEXT NOT NULL DEFAULT '[]',
                target_pools TEXT NOT NULL DEFAULT '[]',
                capability_requirements TEXT NOT NULL DEFAULT '[]',
                min_reputation REAL NOT NULL DEFAULT 0.0,
                max_cost REAL NOT NULL DEFAULT 0.0,
                require_human_approval INTEGER NOT NULL DEFAULT 0,
                require_audit INTEGER NOT NULL DEFAULT 1,
                max_queue_depth INTEGER NOT NULL DEFAULT 100,
                timeout_seconds INTEGER NOT NULL DEFAULT 300,
                fallback_strategy TEXT NOT NULL DEFAULT 'random',
                state TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # Audit policies
        cur.execute("""
            CREATE TABLE IF NOT EXISTS audit_policies (
                policy_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                audit_level TEXT NOT NULL,
                tracked_actions TEXT NOT NULL DEFAULT '[]',
                tracked_domains TEXT NOT NULL DEFAULT '[]',
                retention_days INTEGER NOT NULL DEFAULT 365,
                require_checksum INTEGER NOT NULL DEFAULT 1,
                require_actor_identity INTEGER NOT NULL DEFAULT 1,
                require_timestamp INTEGER NOT NULL DEFAULT 1,
                require_evidence INTEGER NOT NULL DEFAULT 0,
                alert_on_anomaly INTEGER NOT NULL DEFAULT 0,
                anomaly_threshold REAL NOT NULL DEFAULT 0.0,
                notify_on_violation INTEGER NOT NULL DEFAULT 1,
                notify_roles TEXT NOT NULL DEFAULT '[]',
                state TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # Policy packs
        cur.execute("""
            CREATE TABLE IF NOT EXISTS policy_packs (
                pack_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                version TEXT NOT NULL DEFAULT '1.0.0',
                data_policy_ids TEXT NOT NULL DEFAULT '[]',
                approval_policy_ids TEXT NOT NULL DEFAULT '[]',
                routing_policy_ids TEXT NOT NULL DEFAULT '[]',
                audit_policy_ids TEXT NOT NULL DEFAULT '[]',
                state TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # State transitions
        cur.execute("""
            CREATE TABLE IF NOT EXISTS policy_state_transitions (
                transition_id TEXT PRIMARY KEY,
                policy_type TEXT NOT NULL,
                policy_id TEXT NOT NULL,
                action TEXT NOT NULL,
                actor TEXT NOT NULL,
                target TEXT NOT NULL,
                before_state TEXT NOT NULL,
                after_state TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)

        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_transitions_policy_type
            ON policy_state_transitions(policy_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_transitions_policy_id
            ON policy_state_transitions(policy_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_transitions_timestamp
            ON policy_state_transitions(timestamp)
        """)

        self._conn.commit()

    # ------------------------------------------------------------------
    # Data policy management
    # ------------------------------------------------------------------

    def add_data_policy(
        self,
        name: str,
        classification: str,
        *,
        description: str = "",
        allowed_actions: Optional[frozenset[str]] = None,
        denied_actions: Optional[frozenset[str]] = None,
        require_encryption: bool = True,
        require_audit: bool = True,
        require_approval_for_export: bool = False,
        max_retention_days: int = 365,
        allowed_destinations: Optional[frozenset[str]] = None,
        blocked_destinations: Optional[frozenset[str]] = None,
        require_masking: bool = False,
        masking_patterns: Optional[frozenset[str]] = None,
        notify_on_access: bool = False,
        notify_on_export: bool = True,
        state: str = "active",
        policy_id: Optional[str] = None,
    ) -> DataPolicyTemplate:
        """Add a new data policy."""
        if classification not in VALID_DATA_CLASSIFICATIONS:
            raise UnknownClassificationError(classification)
        if state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(state)

        pid = policy_id or _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO data_policies
               (policy_id, name, description, classification, allowed_actions, denied_actions,
                require_encryption, require_audit, require_approval_for_export, max_retention_days,
                allowed_destinations, blocked_destinations, require_masking, masking_patterns,
                notify_on_access, notify_on_export, state, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                pid, name, description, classification,
                json.dumps(sorted(allowed_actions or ["read", "write"])),
                json.dumps(sorted(denied_actions or [])),
                int(require_encryption), int(require_audit), int(require_approval_for_export),
                max_retention_days,
                json.dumps(sorted(allowed_destinations or [])),
                json.dumps(sorted(blocked_destinations or [])),
                int(require_masking),
                json.dumps(sorted(masking_patterns or [])),
                int(notify_on_access), int(notify_on_export),
                state, now, now,
            ),
        )
        self._conn.commit()
        return DataPolicyTemplate(
            policy_id=pid,
            name=name,
            description=description,
            classification=classification,
            allowed_actions=frozenset(allowed_actions or ["read", "write"]),
            denied_actions=frozenset(denied_actions or []),
            require_encryption=require_encryption,
            require_audit=require_audit,
            require_approval_for_export=require_approval_for_export,
            max_retention_days=max_retention_days,
            allowed_destinations=frozenset(allowed_destinations or []),
            blocked_destinations=frozenset(blocked_destinations or []),
            require_masking=require_masking,
            masking_patterns=frozenset(masking_patterns or []),
            notify_on_access=notify_on_access,
            notify_on_export=notify_on_export,
            state=state,
        )

    def get_data_policy(self, policy_id: str) -> Optional[DataPolicyTemplate]:
        """Retrieve a data policy by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM data_policies WHERE policy_id = ?", (policy_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_data_policy(row)

    def list_data_policies(self, state: Optional[str] = None) -> list[DataPolicyTemplate]:
        """List all data policies, optionally filtered by state."""
        cur = self._conn.cursor()
        if state is not None:
            cur.execute(
                "SELECT * FROM data_policies WHERE state = ? ORDER BY created_at",
                (state,),
            )
        else:
            cur.execute("SELECT * FROM data_policies ORDER BY created_at")
        return [self._row_to_data_policy(row) for row in cur.fetchall()]

    def remove_data_policy(self, policy_id: str) -> bool:
        """Remove a data policy by ID. Returns True if removed."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM data_policies WHERE policy_id = ?", (policy_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def _row_to_data_policy(self, row: sqlite3.Row) -> DataPolicyTemplate:
        return DataPolicyTemplate(
            policy_id=row["policy_id"],
            name=row["name"],
            description=row["description"],
            classification=row["classification"],
            allowed_actions=frozenset(json.loads(row["allowed_actions"])),
            denied_actions=frozenset(json.loads(row["denied_actions"])),
            require_encryption=bool(row["require_encryption"]),
            require_audit=bool(row["require_audit"]),
            require_approval_for_export=bool(row["require_approval_for_export"]),
            max_retention_days=row["max_retention_days"],
            allowed_destinations=frozenset(json.loads(row["allowed_destinations"])),
            blocked_destinations=frozenset(json.loads(row["blocked_destinations"])),
            require_masking=bool(row["require_masking"]),
            masking_patterns=frozenset(json.loads(row["masking_patterns"])),
            notify_on_access=bool(row["notify_on_access"]),
            notify_on_export=bool(row["notify_on_export"]),
            state=row["state"],
        )

    # ------------------------------------------------------------------
    # Approval policy management
    # ------------------------------------------------------------------

    def add_approval_policy(
        self,
        name: str,
        approval_type: str,
        *,
        description: str = "",
        required_approvers: int = 1,
        approver_roles: Optional[frozenset[str]] = None,
        escalation_roles: Optional[frozenset[str]] = None,
        escalation_timeout_minutes: int = 0,
        auto_approve_conditions: Optional[dict[str, Any]] = None,
        require_justification: bool = True,
        require_evidence: bool = False,
        max_pending_duration_minutes: int = 10080,
        notify_on_approval: bool = True,
        notify_on_rejection: bool = True,
        notify_on_escalation: bool = True,
        state: str = "active",
        policy_id: Optional[str] = None,
    ) -> ApprovalPolicyTemplate:
        """Add a new approval policy."""
        if approval_type not in VALID_APPROVAL_TYPES:
            raise UnknownApprovalTypeError(approval_type)
        if state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(state)

        pid = policy_id or _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO approval_policies
               (policy_id, name, description, approval_type, required_approvers,
                approver_roles, escalation_roles, escalation_timeout_minutes,
                auto_approve_conditions, require_justification, require_evidence,
                max_pending_duration_minutes, notify_on_approval, notify_on_rejection,
                notify_on_escalation, state, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                pid, name, description, approval_type, required_approvers,
                json.dumps(sorted(approver_roles or [])),
                json.dumps(sorted(escalation_roles or [])),
                escalation_timeout_minutes,
                json.dumps(auto_approve_conditions or {}, sort_keys=True),
                int(require_justification), int(require_evidence),
                max_pending_duration_minutes,
                int(notify_on_approval), int(notify_on_rejection),
                int(notify_on_escalation),
                state, now, now,
            ),
        )
        self._conn.commit()
        return ApprovalPolicyTemplate(
            policy_id=pid,
            name=name,
            description=description,
            approval_type=approval_type,
            required_approvers=required_approvers,
            approver_roles=frozenset(approver_roles or []),
            escalation_roles=frozenset(escalation_roles or []),
            escalation_timeout_minutes=escalation_timeout_minutes,
            auto_approve_conditions=auto_approve_conditions or {},
            require_justification=require_justification,
            require_evidence=require_evidence,
            max_pending_duration_minutes=max_pending_duration_minutes,
            notify_on_approval=notify_on_approval,
            notify_on_rejection=notify_on_rejection,
            notify_on_escalation=notify_on_escalation,
            state=state,
        )

    def get_approval_policy(self, policy_id: str) -> Optional[ApprovalPolicyTemplate]:
        """Retrieve an approval policy by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM approval_policies WHERE policy_id = ?", (policy_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_approval_policy(row)

    def list_approval_policies(self, state: Optional[str] = None) -> list[ApprovalPolicyTemplate]:
        """List all approval policies, optionally filtered by state."""
        cur = self._conn.cursor()
        if state is not None:
            cur.execute(
                "SELECT * FROM approval_policies WHERE state = ? ORDER BY created_at",
                (state,),
            )
        else:
            cur.execute("SELECT * FROM approval_policies ORDER BY created_at")
        return [self._row_to_approval_policy(row) for row in cur.fetchall()]

    def remove_approval_policy(self, policy_id: str) -> bool:
        """Remove an approval policy by ID. Returns True if removed."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM approval_policies WHERE policy_id = ?", (policy_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def _row_to_approval_policy(self, row: sqlite3.Row) -> ApprovalPolicyTemplate:
        return ApprovalPolicyTemplate(
            policy_id=row["policy_id"],
            name=row["name"],
            description=row["description"],
            approval_type=row["approval_type"],
            required_approvers=row["required_approvers"],
            approver_roles=frozenset(json.loads(row["approver_roles"])),
            escalation_roles=frozenset(json.loads(row["escalation_roles"])),
            escalation_timeout_minutes=row["escalation_timeout_minutes"],
            auto_approve_conditions=json.loads(row["auto_approve_conditions"]),
            require_justification=bool(row["require_justification"]),
            require_evidence=bool(row["require_evidence"]),
            max_pending_duration_minutes=row["max_pending_duration_minutes"],
            notify_on_approval=bool(row["notify_on_approval"]),
            notify_on_rejection=bool(row["notify_on_rejection"]),
            notify_on_escalation=bool(row["notify_on_escalation"]),
            state=row["state"],
        )

    # ------------------------------------------------------------------
    # Routing policy management
    # ------------------------------------------------------------------

    def add_routing_policy(
        self,
        name: str,
        strategy: str,
        *,
        description: str = "",
        source_domains: Optional[frozenset[str]] = None,
        target_pools: Optional[frozenset[str]] = None,
        capability_requirements: Optional[frozenset[str]] = None,
        min_reputation: float = 0.0,
        max_cost: float = 0.0,
        require_human_approval: bool = False,
        require_audit: bool = True,
        max_queue_depth: int = 100,
        timeout_seconds: int = 300,
        fallback_strategy: str = "random",
        state: str = "active",
        policy_id: Optional[str] = None,
    ) -> RoutingPolicyTemplate:
        """Add a new routing policy."""
        if strategy not in VALID_ROUTING_STRATEGIES:
            raise UnknownRoutingStrategyError(strategy)
        if fallback_strategy not in VALID_ROUTING_STRATEGIES:
            raise UnknownRoutingStrategyError(fallback_strategy)
        if state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(state)

        pid = policy_id or _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO routing_policies
               (policy_id, name, description, strategy, source_domains, target_pools,
                capability_requirements, min_reputation, max_cost, require_human_approval,
                require_audit, max_queue_depth, timeout_seconds, fallback_strategy,
                state, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                pid, name, description, strategy,
                json.dumps(sorted(source_domains or [])),
                json.dumps(sorted(target_pools or [])),
                json.dumps(sorted(capability_requirements or [])),
                min_reputation, max_cost,
                int(require_human_approval), int(require_audit),
                max_queue_depth, timeout_seconds, fallback_strategy,
                state, now, now,
            ),
        )
        self._conn.commit()
        return RoutingPolicyTemplate(
            policy_id=pid,
            name=name,
            description=description,
            strategy=strategy,
            source_domains=frozenset(source_domains or []),
            target_pools=frozenset(target_pools or []),
            capability_requirements=frozenset(capability_requirements or []),
            min_reputation=min_reputation,
            max_cost=max_cost,
            require_human_approval=require_human_approval,
            require_audit=require_audit,
            max_queue_depth=max_queue_depth,
            timeout_seconds=timeout_seconds,
            fallback_strategy=fallback_strategy,
            state=state,
        )

    def get_routing_policy(self, policy_id: str) -> Optional[RoutingPolicyTemplate]:
        """Retrieve a routing policy by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM routing_policies WHERE policy_id = ?", (policy_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_routing_policy(row)

    def list_routing_policies(self, state: Optional[str] = None) -> list[RoutingPolicyTemplate]:
        """List all routing policies, optionally filtered by state."""
        cur = self._conn.cursor()
        if state is not None:
            cur.execute(
                "SELECT * FROM routing_policies WHERE state = ? ORDER BY created_at",
                (state,),
            )
        else:
            cur.execute("SELECT * FROM routing_policies ORDER BY created_at")
        return [self._row_to_routing_policy(row) for row in cur.fetchall()]

    def remove_routing_policy(self, policy_id: str) -> bool:
        """Remove a routing policy by ID. Returns True if removed."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM routing_policies WHERE policy_id = ?", (policy_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def _row_to_routing_policy(self, row: sqlite3.Row) -> RoutingPolicyTemplate:
        return RoutingPolicyTemplate(
            policy_id=row["policy_id"],
            name=row["name"],
            description=row["description"],
            strategy=row["strategy"],
            source_domains=frozenset(json.loads(row["source_domains"])),
            target_pools=frozenset(json.loads(row["target_pools"])),
            capability_requirements=frozenset(json.loads(row["capability_requirements"])),
            min_reputation=row["min_reputation"],
            max_cost=row["max_cost"],
            require_human_approval=bool(row["require_human_approval"]),
            require_audit=bool(row["require_audit"]),
            max_queue_depth=row["max_queue_depth"],
            timeout_seconds=row["timeout_seconds"],
            fallback_strategy=row["fallback_strategy"],
            state=row["state"],
        )

    # ------------------------------------------------------------------
    # Audit policy management
    # ------------------------------------------------------------------

    def add_audit_policy(
        self,
        name: str,
        audit_level: str,
        *,
        description: str = "",
        tracked_actions: Optional[frozenset[str]] = None,
        tracked_domains: Optional[frozenset[str]] = None,
        retention_days: int = 365,
        require_checksum: bool = True,
        require_actor_identity: bool = True,
        require_timestamp: bool = True,
        require_evidence: bool = False,
        alert_on_anomaly: bool = False,
        anomaly_threshold: float = 0.0,
        notify_on_violation: bool = True,
        notify_roles: Optional[frozenset[str]] = None,
        state: str = "active",
        policy_id: Optional[str] = None,
    ) -> AuditPolicyTemplate:
        """Add a new audit policy."""
        if audit_level not in VALID_AUDIT_LEVELS:
            raise UnknownAuditLevelError(audit_level)
        if state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(state)

        pid = policy_id or _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO audit_policies
               (policy_id, name, description, audit_level, tracked_actions, tracked_domains,
                retention_days, require_checksum, require_actor_identity, require_timestamp,
                require_evidence, alert_on_anomaly, anomaly_threshold, notify_on_violation,
                notify_roles, state, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                pid, name, description, audit_level,
                json.dumps(sorted(tracked_actions or ["create", "read", "update", "delete", "export", "grant", "revoke"])),
                json.dumps(sorted(tracked_domains or [])),
                retention_days,
                int(require_checksum), int(require_actor_identity), int(require_timestamp),
                int(require_evidence),
                int(alert_on_anomaly), anomaly_threshold,
                int(notify_on_violation),
                json.dumps(sorted(notify_roles or [])),
                state, now, now,
            ),
        )
        self._conn.commit()
        return AuditPolicyTemplate(
            policy_id=pid,
            name=name,
            description=description,
            audit_level=audit_level,
            tracked_actions=frozenset(tracked_actions or ["create", "read", "update", "delete", "export", "grant", "revoke"]),
            tracked_domains=frozenset(tracked_domains or []),
            retention_days=retention_days,
            require_checksum=require_checksum,
            require_actor_identity=require_actor_identity,
            require_timestamp=require_timestamp,
            require_evidence=require_evidence,
            alert_on_anomaly=alert_on_anomaly,
            anomaly_threshold=anomaly_threshold,
            notify_on_violation=notify_on_violation,
            notify_roles=frozenset(notify_roles or []),
            state=state,
        )

    def get_audit_policy(self, policy_id: str) -> Optional[AuditPolicyTemplate]:
        """Retrieve an audit policy by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM audit_policies WHERE policy_id = ?", (policy_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_audit_policy(row)

    def list_audit_policies(self, state: Optional[str] = None) -> list[AuditPolicyTemplate]:
        """List all audit policies, optionally filtered by state."""
        cur = self._conn.cursor()
        if state is not None:
            cur.execute(
                "SELECT * FROM audit_policies WHERE state = ? ORDER BY created_at",
                (state,),
            )
        else:
            cur.execute("SELECT * FROM audit_policies ORDER BY created_at")
        return [self._row_to_audit_policy(row) for row in cur.fetchall()]

    def remove_audit_policy(self, policy_id: str) -> bool:
        """Remove an audit policy by ID. Returns True if removed."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM audit_policies WHERE policy_id = ?", (policy_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def _row_to_audit_policy(self, row: sqlite3.Row) -> AuditPolicyTemplate:
        return AuditPolicyTemplate(
            policy_id=row["policy_id"],
            name=row["name"],
            description=row["description"],
            audit_level=row["audit_level"],
            tracked_actions=frozenset(json.loads(row["tracked_actions"])),
            tracked_domains=frozenset(json.loads(row["tracked_domains"])),
            retention_days=row["retention_days"],
            require_checksum=bool(row["require_checksum"]),
            require_actor_identity=bool(row["require_actor_identity"]),
            require_timestamp=bool(row["require_timestamp"]),
            require_evidence=bool(row["require_evidence"]),
            alert_on_anomaly=bool(row["alert_on_anomaly"]),
            anomaly_threshold=row["anomaly_threshold"],
            notify_on_violation=bool(row["notify_on_violation"]),
            notify_roles=frozenset(json.loads(row["notify_roles"])),
            state=row["state"],
        )

    # ------------------------------------------------------------------
    # Policy pack management
    # ------------------------------------------------------------------

    def create_pack(
        self,
        name: str,
        description: str = "",
        version: str = "1.0.0",
        data_policy_ids: Optional[list[str]] = None,
        approval_policy_ids: Optional[list[str]] = None,
        routing_policy_ids: Optional[list[str]] = None,
        audit_policy_ids: Optional[list[str]] = None,
        state: str = "active",
        pack_id: Optional[str] = None,
    ) -> EnterprisePolicyPack:
        """Create a new enterprise policy pack."""
        if state not in VALID_POLICY_STATES:
            raise UnknownPolicyStateError(state)

        pid = pack_id or _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO policy_packs
               (pack_id, name, description, version, data_policy_ids, approval_policy_ids,
                routing_policy_ids, audit_policy_ids, state, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                pid, name, description, version,
                json.dumps(data_policy_ids or []),
                json.dumps(approval_policy_ids or []),
                json.dumps(routing_policy_ids or []),
                json.dumps(audit_policy_ids or []),
                state, now, now,
            ),
        )
        self._conn.commit()

        # Resolve policies
        data_policies = tuple(
            self.get_data_policy(dpid) for dpid in (data_policy_ids or [])
            if self.get_data_policy(dpid) is not None
        )
        approval_policies = tuple(
            self.get_approval_policy(apid) for apid in (approval_policy_ids or [])
            if self.get_approval_policy(apid) is not None
        )
        routing_policies = tuple(
            self.get_routing_policy(rpid) for rpid in (routing_policy_ids or [])
            if self.get_routing_policy(rpid) is not None
        )
        audit_policies = tuple(
            self.get_audit_policy(auid) for auid in (audit_policy_ids or [])
            if self.get_audit_policy(auid) is not None
        )

        return EnterprisePolicyPack(
            pack_id=pid,
            name=name,
            description=description,
            version=version,
            data_policies=data_policies,
            approval_policies=approval_policies,
            routing_policies=routing_policies,
            audit_policies=audit_policies,
            created_at=now,
            updated_at=now,
            state=state,
        )

    def get_pack(self, pack_id: str) -> Optional[EnterprisePolicyPack]:
        """Retrieve a policy pack by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM policy_packs WHERE pack_id = ?", (pack_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_pack(row)

    def list_packs(self, state: Optional[str] = None) -> list[EnterprisePolicyPack]:
        """List all policy packs, optionally filtered by state."""
        cur = self._conn.cursor()
        if state is not None:
            cur.execute(
                "SELECT * FROM policy_packs WHERE state = ? ORDER BY created_at",
                (state,),
            )
        else:
            cur.execute("SELECT * FROM policy_packs ORDER BY created_at")
        return [self._row_to_pack(row) for row in cur.fetchall()]

    def remove_pack(self, pack_id: str) -> bool:
        """Remove a policy pack by ID. Returns True if removed."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM policy_packs WHERE pack_id = ?", (pack_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def _row_to_pack(self, row: sqlite3.Row) -> EnterprisePolicyPack:
        data_policy_ids = json.loads(row["data_policy_ids"])
        approval_policy_ids = json.loads(row["approval_policy_ids"])
        routing_policy_ids = json.loads(row["routing_policy_ids"])
        audit_policy_ids = json.loads(row["audit_policy_ids"])

        data_policies = tuple(
            self.get_data_policy(dpid) for dpid in data_policy_ids
            if self.get_data_policy(dpid) is not None
        )
        approval_policies = tuple(
            self.get_approval_policy(apid) for apid in approval_policy_ids
            if self.get_approval_policy(apid) is not None
        )
        routing_policies = tuple(
            self.get_routing_policy(rpid) for rpid in routing_policy_ids
            if self.get_routing_policy(rpid) is not None
        )
        audit_policies = tuple(
            self.get_audit_policy(auid) for auid in audit_policy_ids
            if self.get_audit_policy(auid) is not None
        )

        return EnterprisePolicyPack(
            pack_id=row["pack_id"],
            name=row["name"],
            description=row["description"],
            version=row["version"],
            data_policies=data_policies,
            approval_policies=approval_policies,
            routing_policies=routing_policies,
            audit_policies=audit_policies,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            state=row["state"],
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_data_policy(
        self,
        policy_id: str,
        action: str,
        destination: str = "",
        has_encryption: bool = True,
        actor: str = "",
        target: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> DataPolicyEvaluation:
        """Evaluate a data policy against an action."""
        policy = self.get_data_policy(policy_id)
        if policy is None:
            return DataPolicyEvaluation(
                allowed=False,
                reason=f"Data policy '{policy_id}' not found",
                policy_id=policy_id,
                policy_name="",
                classification="",
                violations=["Policy not found"],
            )

        violations: list[str] = []

        # Check state
        if policy.state != "active":
            violations.append(f"Policy is in state '{policy.state}', not 'active'")

        # Check denied actions
        if action in policy.denied_actions:
            violations.append(f"Action '{action}' is denied by policy")

        # Check allowed actions
        if policy.allowed_actions and action not in policy.allowed_actions:
            violations.append(f"Action '{action}' is not in allowed actions: {sorted(policy.allowed_actions)}")

        # Check encryption
        if policy.require_encryption and not has_encryption:
            violations.append("Encryption is required but not provided")

        # Check destination
        if destination:
            if policy.blocked_destinations and destination in policy.blocked_destinations:
                violations.append(f"Destination '{destination}' is blocked by policy")
            if policy.allowed_destinations and destination not in policy.allowed_destinations:
                violations.append(f"Destination '{destination}' is not in allowed destinations: {sorted(policy.allowed_destinations)}")

        allowed = len(violations) == 0
        reason = "; ".join(violations) if violations else "All data policy checks passed"

        # Record transition
        self._record_transition(
            policy_type="data",
            policy_id=policy_id,
            action=action,
            actor=actor,
            target=target,
            before_state={"classification": policy.classification, "action": action, "destination": destination},
            after_state={"allowed": allowed, "violations": violations},
            allowed=allowed,
            reason=reason,
            metadata=metadata or {},
        )

        return DataPolicyEvaluation(
            allowed=allowed,
            reason=reason,
            policy_id=policy_id,
            policy_name=policy.name,
            classification=policy.classification,
            violations=violations,
            requires_approval=policy.require_approval_for_export and action == "export",
            requires_encryption=policy.require_encryption,
            requires_audit=policy.require_audit,
            requires_masking=policy.require_masking,
            notify=policy.notify_on_access or (policy.notify_on_export and action == "export"),
        )

    def evaluate_approval_policy(
        self,
        policy_id: str,
        requester_role: str = "",
        request_value: Optional[dict[str, Any]] = None,
        actor: str = "",
        target: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ApprovalPolicyEvaluation:
        """Evaluate an approval policy against a request."""
        policy = self.get_approval_policy(policy_id)
        if policy is None:
            return ApprovalPolicyEvaluation(
                allowed=False,
                reason=f"Approval policy '{policy_id}' not found",
                policy_id=policy_id,
                policy_name="",
                approval_type="",
                violations=["Policy not found"],
            )

        violations: list[str] = []

        # Check state
        if policy.state != "active":
            violations.append(f"Policy is in state '{policy.state}', not 'active'")

        # Check auto-approve conditions
        auto_approved = False
        if policy.auto_approve_conditions and request_value:
            all_match = True
            for key, expected in policy.auto_approve_conditions.items():
                actual = request_value.get(key)
                if actual != expected:
                    all_match = False
                    break
            auto_approved = all_match

        # Check role
        if policy.approver_roles and requester_role not in policy.approver_roles:
            violations.append(f"Role '{requester_role}' is not in approver roles: {sorted(policy.approver_roles)}")

        allowed = len(violations) == 0 or auto_approved
        reason = "; ".join(violations) if violations else ("Auto-approved" if auto_approved else "All approval policy checks passed")

        # Record transition
        self._record_transition(
            policy_type="approval",
            policy_id=policy_id,
            action="request_approval",
            actor=actor,
            target=target,
            before_state={"approval_type": policy.approval_type, "requester_role": requester_role},
            after_state={"allowed": allowed, "auto_approved": auto_approved, "violations": violations},
            allowed=allowed,
            reason=reason,
            metadata=metadata or {},
        )

        return ApprovalPolicyEvaluation(
            allowed=allowed,
            reason=reason,
            policy_id=policy_id,
            policy_name=policy.name,
            approval_type=policy.approval_type,
            required_approvers=policy.required_approvers,
            approver_roles=policy.approver_roles,
            requires_escalation=bool(policy.escalation_roles),
            escalation_roles=policy.escalation_roles,
            auto_approved=auto_approved,
            violations=violations,
        )

    def evaluate_routing_policy(
        self,
        policy_id: str,
        source_domain: str = "",
        required_capabilities: Optional[frozenset[str]] = None,
        actor: str = "",
        target: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> RoutingPolicyEvaluation:
        """Evaluate a routing policy against a request."""
        policy = self.get_routing_policy(policy_id)
        if policy is None:
            return RoutingPolicyEvaluation(
                allowed=False,
                reason=f"Routing policy '{policy_id}' not found",
                policy_id=policy_id,
                policy_name="",
                strategy="",
                violations=["Policy not found"],
            )

        violations: list[str] = []

        # Check state
        if policy.state != "active":
            violations.append(f"Policy is in state '{policy.state}', not 'active'")

        # Check source domain
        if policy.source_domains and source_domain not in policy.source_domains:
            violations.append(f"Source domain '{source_domain}' is not in allowed domains: {sorted(policy.source_domains)}")

        # Check capability requirements
        if policy.capability_requirements and required_capabilities:
            missing = policy.capability_requirements - required_capabilities
            if missing:
                violations.append(f"Missing required capabilities: {sorted(missing)}")

        allowed = len(violations) == 0
        reason = "; ".join(violations) if violations else "All routing policy checks passed"

        # Pick target pool (first matching)
        target_pool = ""
        if policy.target_pools:
            target_pool = sorted(policy.target_pools)[0]

        # Record transition
        self._record_transition(
            policy_type="routing",
            policy_id=policy_id,
            action="route",
            actor=actor,
            target=target,
            before_state={"strategy": policy.strategy, "source_domain": source_domain},
            after_state={"allowed": allowed, "target_pool": target_pool, "violations": violations},
            allowed=allowed,
            reason=reason,
            metadata=metadata or {},
        )

        return RoutingPolicyEvaluation(
            allowed=allowed,
            reason=reason,
            policy_id=policy_id,
            policy_name=policy.name,
            strategy=policy.strategy,
            target_pool=target_pool,
            requires_human_approval=policy.require_human_approval,
            violations=violations,
        )

    def evaluate_audit_policy(
        self,
        policy_id: str,
        action: str,
        domain: str = "",
        actor: str = "",
        target: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AuditPolicyEvaluation:
        """Evaluate an audit policy against an action."""
        policy = self.get_audit_policy(policy_id)
        if policy is None:
            return AuditPolicyEvaluation(
                allowed=False,
                reason=f"Audit policy '{policy_id}' not found",
                policy_id=policy_id,
                policy_name="",
                audit_level="",
                violations=["Policy not found"],
            )

        violations: list[str] = []

        # Check state
        if policy.state != "active":
            violations.append(f"Policy is in state '{policy.state}', not 'active'")

        # Check tracked actions
        if policy.tracked_actions and action not in policy.tracked_actions:
            violations.append(f"Action '{action}' is not in tracked actions: {sorted(policy.tracked_actions)}")

        # Check tracked domains
        if policy.tracked_domains and domain not in policy.tracked_domains:
            violations.append(f"Domain '{domain}' is not in tracked domains: {sorted(policy.tracked_domains)}")

        allowed = len(violations) == 0
        reason = "; ".join(violations) if violations else "All audit policy checks passed"

        requires_logging = policy.audit_level in ("metadata", "full", "realtime")
        requires_alert = policy.alert_on_anomaly

        # Record transition
        self._record_transition(
            policy_type="audit",
            policy_id=policy_id,
            action=action,
            actor=actor,
            target=target,
            before_state={"audit_level": policy.audit_level, "action": action, "domain": domain},
            after_state={"allowed": allowed, "requires_logging": requires_logging, "requires_alert": requires_alert, "violations": violations},
            allowed=allowed,
            reason=reason,
            metadata=metadata or {},
        )

        return AuditPolicyEvaluation(
            allowed=allowed,
            reason=reason,
            policy_id=policy_id,
            policy_name=policy.name,
            audit_level=policy.audit_level,
            requires_logging=requires_logging,
            requires_alert=requires_alert,
            violations=violations,
        )

    # ------------------------------------------------------------------
    # State transition recording
    # ------------------------------------------------------------------

    def _record_transition(
        self,
        policy_type: str,
        policy_id: str,
        action: str,
        actor: str,
        target: str,
        before_state: dict[str, Any],
        after_state: dict[str, Any],
        allowed: bool,
        reason: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Record a policy state transition for later inspection/replay."""
        transition_id = _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO policy_state_transitions
               (transition_id, policy_type, policy_id, action, actor, target,
                before_state, after_state, allowed, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                transition_id,
                policy_type,
                policy_id,
                action,
                actor,
                target,
                json.dumps(before_state, default=str, sort_keys=True),
                json.dumps(after_state, default=str, sort_keys=True),
                1 if allowed else 0,
                reason,
                now,
                json.dumps(metadata or {}, default=str, sort_keys=True),
            ),
        )
        self._conn.commit()
        return transition_id

    # ------------------------------------------------------------------
    # History / replay
    # ------------------------------------------------------------------

    def get_transitions(
        self,
        policy_type: Optional[str] = None,
        policy_id: Optional[str] = None,
        actor: Optional[str] = None,
        limit: int = 100,
    ) -> list[PolicyStateTransition]:
        """Retrieve recorded policy state transitions."""
        cur = self._conn.cursor()
        query = "SELECT * FROM policy_state_transitions"
        conditions: list[str] = []
        params: list[Any] = []
        if policy_type is not None:
            conditions.append("policy_type = ?")
            params.append(policy_type)
        if policy_id is not None:
            conditions.append("policy_id = ?")
            params.append(policy_id)
        if actor is not None:
            conditions.append("actor = ?")
            params.append(actor)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [self._row_to_transition(row) for row in cur.fetchall()]

    def _row_to_transition(self, row: sqlite3.Row) -> PolicyStateTransition:
        return PolicyStateTransition(
            transition_id=row["transition_id"],
            policy_type=row["policy_type"],
            policy_id=row["policy_id"],
            action=row["action"],
            actor=row["actor"],
            target=row["target"],
            before_state=json.loads(row["before_state"]),
            after_state=json.loads(row["after_state"]),
            allowed=bool(row["allowed"]),
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Default policy pack factory
# ---------------------------------------------------------------------------


def create_default_enterprise_policy_pack(
    engine: EnterprisePolicyEngine,
    name: str = "Default Enterprise Policy Pack",
    description: str = "Default set of enterprise policies for data, approvals, routing, and audit.",
) -> EnterprisePolicyPack:
    """Create and register a default enterprise policy pack."""
    # Data policies
    public_data = engine.add_data_policy(
        name="Public Data",
        classification="public",
        description="Public data with minimal restrictions",
        allowed_actions=frozenset({"read", "write", "export"}),
        require_encryption=False,
        require_audit=False,
        require_approval_for_export=False,
        max_retention_days=30,
        notify_on_access=False,
        notify_on_export=False,
    )

    internal_data = engine.add_data_policy(
        name="Internal Data",
        classification="internal",
        description="Internal data with standard controls",
        allowed_actions=frozenset({"read", "write"}),
        denied_actions=frozenset({"export"}),
        require_encryption=True,
        require_audit=True,
        require_approval_for_export=True,
        max_retention_days=365,
        notify_on_access=False,
        notify_on_export=True,
    )

    confidential_data = engine.add_data_policy(
        name="Confidential Data",
        classification="confidential",
        description="Confidential data with strict controls",
        allowed_actions=frozenset({"read"}),
        denied_actions=frozenset({"write", "export", "delete"}),
        require_encryption=True,
        require_audit=True,
        require_approval_for_export=True,
        max_retention_days=90,
        require_masking=True,
        masking_patterns=frozenset({"email", "phone", "ssn"}),
        notify_on_access=True,
        notify_on_export=True,
    )

    restricted_data = engine.add_data_policy(
        name="Restricted Data",
        classification="restricted",
        description="Restricted data with maximum controls",
        allowed_actions=frozenset({"read"}),
        denied_actions=frozenset({"write", "export", "delete", "copy"}),
        require_encryption=True,
        require_audit=True,
        require_approval_for_export=True,
        max_retention_days=30,
        require_masking=True,
        masking_patterns=frozenset({"email", "phone", "ssn", "credit_card", "bank_account"}),
        notify_on_access=True,
        notify_on_export=True,
    )

    critical_data = engine.add_data_policy(
        name="Critical Data",
        classification="critical",
        description="Critical data with highest controls",
        allowed_actions=frozenset({"read"}),
        denied_actions=frozenset({"write", "export", "delete", "copy", "print"}),
        require_encryption=True,
        require_audit=True,
        require_approval_for_export=True,
        max_retention_days=7,
        require_masking=True,
        masking_patterns=frozenset({"email", "phone", "ssn", "credit_card", "bank_account", "passport", "health_info"}),
        notify_on_access=True,
        notify_on_export=True,
    )

    # Approval policies
    single_approval = engine.add_approval_policy(
        name="Single Approval",
        approval_type="single",
        description="Requires a single approver",
        required_approvers=1,
        approver_roles=frozenset({"manager", "lead"}),
        require_justification=True,
        max_pending_duration_minutes=4320,  # 3 days
    )

    dual_approval = engine.add_approval_policy(
        name="Dual Approval",
        approval_type="dual",
        description="Requires two approvers",
        required_approvers=2,
        approver_roles=frozenset({"manager", "director"}),
        escalation_roles=frozenset({"vp", "c-level"}),
        escalation_timeout_minutes=1440,  # 1 day
        require_justification=True,
        require_evidence=True,
        max_pending_duration_minutes=10080,  # 7 days
    )

    escalation_approval = engine.add_approval_policy(
        name="Escalation Approval",
        approval_type="escalation",
        description="Requires approval with escalation path",
        required_approvers=1,
        approver_roles=frozenset({"manager"}),
        escalation_roles=frozenset({"director", "vp"}),
        escalation_timeout_minutes=480,  # 8 hours
        require_justification=True,
        require_evidence=True,
        max_pending_duration_minutes=4320,  # 3 days
    )

    committee_approval = engine.add_approval_policy(
        name="Committee Approval",
        approval_type="committee",
        description="Requires committee approval",
        required_approvers=3,
        approver_roles=frozenset({"director", "vp", "c-level"}),
        require_justification=True,
        require_evidence=True,
        max_pending_duration_minutes=20160,  # 14 days
    )

    auto_approval = engine.add_approval_policy(
        name="Auto Approval",
        approval_type="auto",
        description="Auto-approves low-risk requests",
        required_approvers=0,
        auto_approve_conditions={"risk_level": "low", "amount": 1000},
        require_justification=False,
        max_pending_duration_minutes=60,
    )

    # Routing policies
    round_robin_routing = engine.add_routing_policy(
        name="Round Robin Routing",
        strategy="round_robin",
        description="Distributes work evenly across team",
        source_domains=frozenset({"support", "general"}),
        target_pools=frozenset({"team-a", "team-b"}),
        capability_requirements=frozenset({"respond", "triage"}),
        min_reputation=0.5,
        max_queue_depth=50,
        timeout_seconds=120,
    )

    capability_routing = engine.add_routing_policy(
        name="Capability Match Routing",
        strategy="capability_match",
        description="Routes to best-capable agent",
        source_domains=frozenset({"technical", "security"}),
        target_pools=frozenset({"senior-team", "expert-pool"}),
        capability_requirements=frozenset({"analyze", "resolve", "escalate"}),
        min_reputation=0.8,
        max_queue_depth=20,
        timeout_seconds=300,
    )

    reputation_routing = engine.add_routing_policy(
        name="Reputation Weighted Routing",
        strategy="reputation_weighted",
        description="Routes to highest-reputation agent",
        source_domains=frozenset({"critical", "executive"}),
        target_pools=frozenset({"lead-team", "vip-pool"}),
        capability_requirements=frozenset({"respond", "resolve", "escalate", "report"}),
        min_reputation=0.9,
        max_cost=1000.0,
        require_human_approval=True,
        max_queue_depth=10,
        timeout_seconds=600,
    )

    cost_optimized_routing = engine.add_routing_policy(
        name="Cost Optimized Routing",
        strategy="cost_optimized",
        description="Routes to lowest-cost capable agent",
        source_domains=frozenset({"batch", "background"}),
        target_pools=frozenset({"automation-pool", "batch-workers"}),
        capability_requirements=frozenset({"process", "transform"}),
        min_reputation=0.3,
        max_cost=500.0,
        max_queue_depth=200,
        timeout_seconds=60,
    )

    # Audit policies
    full_audit = engine.add_audit_policy(
        name="Full Audit",
        audit_level="full",
        description="Full audit logging for all actions",
        tracked_actions=frozenset({"create", "read", "update", "delete", "export", "grant", "revoke"}),
        tracked_domains=frozenset({"data", "approval", "routing", "security"}),
        retention_days=365,
        require_checksum=True,
        require_actor_identity=True,
        require_timestamp=True,
        require_evidence=True,
        alert_on_anomaly=True,
        anomaly_threshold=0.8,
        notify_on_violation=True,
        notify_roles=frozenset({"security-team", "compliance"}),
    )

    metadata_audit = engine.add_audit_policy(
        name="Metadata Audit",
        audit_level="metadata",
        description="Audit metadata only (no payload)",
        tracked_actions=frozenset({"create", "update", "delete", "export"}),
        tracked_domains=frozenset({"data", "approval"}),
        retention_days=90,
        require_checksum=False,
        require_actor_identity=True,
        require_timestamp=True,
        require_evidence=False,
        alert_on_anomaly=False,
        notify_on_violation=False,
    )

    realtime_audit = engine.add_audit_policy(
        name="Realtime Audit",
        audit_level="realtime",
        description="Realtime audit with anomaly detection",
        tracked_actions=frozenset({"create", "read", "update", "delete", "export", "grant", "revoke", "escalate"}),
        tracked_domains=frozenset({"security", "critical", "executive"}),
        retention_days=730,
        require_checksum=True,
        require_actor_identity=True,
        require_timestamp=True,
        require_evidence=True,
        alert_on_anomaly=True,
        anomaly_threshold=0.5,
        notify_on_violation=True,
        notify_roles=frozenset({"security-team", "compliance", "c-level"}),
    )

    # Create pack
    pack = engine.create_pack(
        name=name,
        description=description,
        version="1.0.0",
        data_policy_ids=[
            public_data.policy_id,
            internal_data.policy_id,
            confidential_data.policy_id,
            restricted_data.policy_id,
            critical_data.policy_id,
        ],
        approval_policy_ids=[
            single_approval.policy_id,
            dual_approval.policy_id,
            escalation_approval.policy_id,
            committee_approval.policy_id,
            auto_approval.policy_id,
        ],
        routing_policy_ids=[
            round_robin_routing.policy_id,
            capability_routing.policy_id,
            reputation_routing.policy_id,
            cost_optimized_routing.policy_id,
        ],
        audit_policy_ids=[
            full_audit.policy_id,
            metadata_audit.policy_id,
            realtime_audit.policy_id,
        ],
        state="active",
    )

    return pack
