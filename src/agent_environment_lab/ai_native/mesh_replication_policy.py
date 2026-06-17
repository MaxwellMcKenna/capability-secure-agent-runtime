"""
Mesh Replication Policy: narrow policy for cross-trust-zone replication
of events, capsules, proofs, memory, and indexes.

Deterministic evaluation of replication requests against stored rules.
Requires explicit capability/proof inputs for authority‑sensitive decisions.
Records state transitions for later inspection, replay, or verification.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.trust_domain_topology import DomainType

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_ITEM_TYPES = frozenset({"event", "capsule", "proof", "memory", "index"})
DEFAULT_DB_PATH = ":memory:"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MeshReplicationPolicyError(Exception):
    """Base exception for mesh replication policy errors."""
    pass


class InvalidRequestError(MeshReplicationPolicyError):
    """Raised when a replication request is malformed."""
    pass


class MissingAuthorizationError(MeshReplicationPolicyError):
    """Raised when required capability/proof is missing."""
    pass


class RuleNotFoundError(MeshReplicationPolicyError):
    """Raised when a rule cannot be found."""
    pass


class DisabledRuleError(MeshReplicationPolicyError):
    """Raised when attempting to evaluate a disabled rule."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return f"repl_{uuid.uuid4().hex[:16]}"


def _assert_valid_domain(domain: str) -> None:
    """Validate that domain string is a known DomainType, if provided."""
    if domain and domain != "*":
        # Check if it's a valid DomainType enum value
        valid_values = {d.value for d in DomainType}
        if domain not in valid_values:
            raise InvalidRequestError(f"Unknown trust domain: {domain!r}")


def _validate_object_ref(ref: str) -> None:
    """Light-weight reference validation (must be non-empty and start with ai://)."""
    if not ref or not isinstance(ref, str) or not ref.startswith("ai://"):
        raise InvalidRequestError(f"Invalid object reference: {ref!r}")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplicationItem:
    """A single item to be replicated."""
    item_type: str          # one of VALID_ITEM_TYPES
    item_ref: str           # ai://<kind>/<id> object reference

    def __post_init__(self) -> None:
        if self.item_type not in VALID_ITEM_TYPES:
            raise InvalidRequestError(f"Invalid item_type: {self.item_type!r}")
        _validate_object_ref(self.item_ref)


@dataclass(frozen=True)
class ReplicationRequest:
    """A request to replicate items from one trust domain to another."""
    request_id: str
    source_domain: str      # trust domain string (or "*")
    target_domain: str      # trust domain string (or "*")
    purpose: str            # e.g., "backup", "sync", "audit"
    items: Tuple[ReplicationItem, ...]
    authorization: Dict[str, Any] = field(default_factory=dict)  # capability_id, proof_id, signature etc.
    metadata: Dict[str, Any] = field(default_factory=dict)
    state: str = "pending"          # pending, allowed, denied
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.request_id:
            object.__setattr__(self, "request_id", _generate_id())
        if not self.created_at:
            object.__setattr__(self, "created_at", _now_iso())
        if not self.updated_at:
            object.__setattr__(self, "updated_at", self.created_at)
        _assert_valid_domain(self.source_domain)
        _assert_valid_domain(self.target_domain)
        if not self.purpose:
            raise InvalidRequestError("purpose must be non-empty")
        if not self.items:
            raise InvalidRequestError("items list must not be empty")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "source_domain": self.source_domain,
            "target_domain": self.target_domain,
            "purpose": self.purpose,
            "items": [
                {"item_type": i.item_type, "item_ref": i.item_ref}
                for i in self.items
            ],
            "authorization": self.authorization,
            "metadata": self.metadata,
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ReplicationRequest:
        items = tuple(
            ReplicationItem(item_type=it["item_type"], item_ref=it["item_ref"])
            for it in data.get("items", [])
        )
        return cls(
            request_id=data.get("request_id", ""),
            source_domain=data.get("source_domain", ""),
            target_domain=data.get("target_domain", ""),
            purpose=data.get("purpose", ""),
            items=items,
            authorization=data.get("authorization", {}),
            metadata=data.get("metadata", {}),
            state=data.get("state", "pending"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


@dataclass(frozen=True)
class ReplicationPolicyRule:
    """A rule governing which replication operations are allowed."""
    rule_id: str
    source_domain: str          # trust domain, "*" for any
    target_domain: str          # trust domain, "*" for any
    purpose: str                # exact purpose match
    allowed: bool               # True if this rule permits replication
    required_capability_id: Optional[str] = None   # ai://capability/<id> required in authorization
    required_proof_id: Optional[str] = None        # ai://proof/<id> required in authorization
    priority: int = 0           # lower value == higher priority
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.rule_id:
            raise ValueError("rule_id must be non-empty")
        if not self.created_at:
            object.__setattr__(self, "created_at", _now_iso())
        _assert_valid_domain(self.source_domain)
        _assert_valid_domain(self.target_domain)
        if not self.purpose:
            raise ValueError("purpose must be non-empty")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "source_domain": self.source_domain,
            "target_domain": self.target_domain,
            "purpose": self.purpose,
            "allowed": self.allowed,
            "required_capability_id": self.required_capability_id,
            "required_proof_id": self.required_proof_id,
            "priority": self.priority,
            "enabled": self.enabled,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ReplicationPolicyRule:
        return cls(
            rule_id=data["rule_id"],
            source_domain=data.get("source_domain", "*"),
            target_domain=data.get("target_domain", ""),
            purpose=data.get("purpose", ""),
            allowed=data.get("allowed", False),
            required_capability_id=data.get("required_capability_id"),
            required_proof_id=data.get("required_proof_id"),
            priority=data.get("priority", 0),
            enabled=data.get("enabled", True),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
        )


@dataclass(frozen=True)
class ReplicationDecision:
    """Outcome of a replication request evaluation."""
    request_id: str
    allowed: bool
    reason: str
    matched_rule_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    evaluated_at: str = ""

    def __post_init__(self) -> None:
        if not self.evaluated_at:
            object.__setattr__(self, "evaluated_at", _now_iso())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "allowed": self.allowed,
            "reason": self.reason,
            "matched_rule_id": self.matched_rule_id,
            "details": self.details,
            "evaluated_at": self.evaluated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ReplicationDecision:
        return cls(
            request_id=data["request_id"],
            allowed=data["allowed"],
            reason=data["reason"],
            matched_rule_id=data.get("matched_rule_id"),
            details=data.get("details", {}),
            evaluated_at=data.get("evaluated_at", ""),
        )


@dataclass(frozen=True)
class ReplicationAuditRecord:
    """Persistent record of a replication decision for inspection/replay."""
    audit_id: str
    request_id: str
    decision: ReplicationDecision
    matched_rule_id: Optional[str] = None
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.audit_id:
            object.__setattr__(self, "audit_id", _generate_id())
        if not self.created_at:
            object.__setattr__(self, "created_at", _now_iso())


# ---------------------------------------------------------------------------
# MeshReplicationPolicy
# ---------------------------------------------------------------------------


class MeshReplicationPolicy:
    """
    Deterministic policy engine for mesh replication.

    Stores replication rules in SQLite, evaluates requests, and records
    audit trails for later inspection, replay, or verification.
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS replication_rules (
                rule_id TEXT PRIMARY KEY,
                source_domain TEXT NOT NULL,
                target_domain TEXT NOT NULL,
                purpose TEXT NOT NULL,
                allowed INTEGER NOT NULL DEFAULT 1,
                required_capability_id TEXT,
                required_proof_id TEXT,
                priority INTEGER NOT NULL DEFAULT 0,
                enabled INTEGER NOT NULL DEFAULT 1,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_rules_lookup
            ON replication_rules(enabled, source_domain, target_domain, purpose)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS replication_audit (
                audit_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                reason TEXT NOT NULL,
                matched_rule_id TEXT,
                details TEXT NOT NULL DEFAULT '{}',
                evaluated_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_request_id
            ON replication_audit(request_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Rule management
    # ------------------------------------------------------------------

    def add_rule(self, rule: ReplicationPolicyRule) -> ReplicationPolicyRule:
        """Insert a new replication rule. Returns the rule with its generated id."""
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO replication_rules
               (rule_id, source_domain, target_domain, purpose, allowed,
                required_capability_id, required_proof_id, priority, enabled,
                metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                rule.rule_id,
                rule.source_domain,
                rule.target_domain,
                rule.purpose,
                1 if rule.allowed else 0,
                rule.required_capability_id,
                rule.required_proof_id,
                rule.priority,
                1 if rule.enabled else 0,
                json.dumps(rule.metadata, sort_keys=True),
                rule.created_at,
            ),
        )
        self._conn.commit()
        return rule

    def remove_rule(self, rule_id: str) -> bool:
        """Remove a rule by ID. Returns True if found and removed."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM replication_rules WHERE rule_id = ?", (rule_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def get_rule(self, rule_id: str) -> Optional[ReplicationPolicyRule]:
        """Retrieve a rule by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM replication_rules WHERE rule_id = ?", (rule_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_rule(row)

    def list_rules(
        self,
        enabled: Optional[bool] = None,
    ) -> List[ReplicationPolicyRule]:
        """List rules, optionally filtered by enabled status."""
        cur = self._conn.cursor()
        if enabled is None:
            cur.execute("SELECT * FROM replication_rules ORDER BY priority ASC, created_at ASC")
        else:
            cur.execute(
                "SELECT * FROM replication_rules WHERE enabled = ? ORDER BY priority ASC, created_at ASC",
                (1 if enabled else 0,),
            )
        return [self._row_to_rule(row) for row in cur.fetchall()]

    def _row_to_rule(self, row: sqlite3.Row) -> ReplicationPolicyRule:
        return ReplicationPolicyRule(
            rule_id=row["rule_id"],
            source_domain=row["source_domain"],
            target_domain=row["target_domain"],
            purpose=row["purpose"],
            allowed=bool(row["allowed"]),
            required_capability_id=row["required_capability_id"],
            required_proof_id=row["required_proof_id"],
            priority=row["priority"],
            enabled=bool(row["enabled"]),
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, request: ReplicationRequest) -> ReplicationDecision:
        """
        Evaluate a replication request against stored rules.

        Matching logic:
        1. Find all enabled rules where:
           - source_domain matches request.source_domain (or rule.source_domain == "*")
           - target_domain matches request.target_domain (or rule.target_domain == "*")
           - purpose matches exactly.
        2. Sort by priority (ascending). The first (highest priority) rule determines the decision.
        3. If the rule.allowed is True, check authorization:
           - If rule.required_capability_id is set, request.authorization must contain that capability_id.
           - If rule.required_proof_id is set, request.authorization must contain that proof_id.
        4. If authorization fails, deny with reason.
        5. If no matching rule found, deny by default.
        """
        cur = self._conn.cursor()
        cur.execute(
            """SELECT * FROM replication_rules
               WHERE enabled = 1
                 AND (source_domain = ? OR source_domain = '*')
                 AND (target_domain = ? OR target_domain = '*')
                 AND purpose = ?
               ORDER BY priority ASC, created_at ASC
               LIMIT 1""",
            (request.source_domain, request.target_domain, request.purpose),
        )
        row = cur.fetchone()
        if row is None:
            reason = (
                f"No replication rule matched for source={request.source_domain!r}, "
                f"target={request.target_domain!r}, purpose={request.purpose!r}"
            )
            decision = ReplicationDecision(
                request_id=request.request_id,
                allowed=False,
                reason=reason,
            )
            self._record_audit(request, decision, None)
            return decision

        rule = self._row_to_rule(row)
        if not rule.allowed:
            decision = ReplicationDecision(
                request_id=request.request_id,
                allowed=False,
                reason=f"Matched rule {rule.rule_id!r} explicitly denies replication",
                matched_rule_id=rule.rule_id,
            )
            self._record_audit(request, decision, rule.rule_id)
            return decision

        # Authorization check
        if rule.required_capability_id:
            provided_cap = request.authorization.get("capability_id")
            if provided_cap != rule.required_capability_id:
                decision = ReplicationDecision(
                    request_id=request.request_id,
                    allowed=False,
                    reason=(
                        f"Rule {rule.rule_id!r} requires capability "
                        f"{rule.required_capability_id!r} but was not provided"
                    ),
                    matched_rule_id=rule.rule_id,
                )
                self._record_audit(request, decision, rule.rule_id)
                return decision

        if rule.required_proof_id:
            provided_proof = request.authorization.get("proof_id")
            if provided_proof != rule.required_proof_id:
                decision = ReplicationDecision(
                    request_id=request.request_id,
                    allowed=False,
                    reason=(
                        f"Rule {rule.rule_id!r} requires proof "
                        f"{rule.required_proof_id!r} but was not provided"
                    ),
                    matched_rule_id=rule.rule_id,
                )
                self._record_audit(request, decision, rule.rule_id)
                return decision

        decision = ReplicationDecision(
            request_id=request.request_id,
            allowed=True,
            reason=f"Replication allowed by rule {rule.rule_id!r}",
            matched_rule_id=rule.rule_id,
        )
        self._record_audit(request, decision, rule.rule_id)
        return decision

    def _record_audit(
        self,
        request: ReplicationRequest,
        decision: ReplicationDecision,
        matched_rule_id: Optional[str],
    ) -> None:
        """Persist an audit record for later inspection."""
        audit_id = _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO replication_audit
               (audit_id, request_id, allowed, reason, matched_rule_id,
                details, evaluated_at, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                audit_id,
                request.request_id,
                1 if decision.allowed else 0,
                decision.reason,
                matched_rule_id,
                json.dumps(decision.details, default=str, sort_keys=True),
                decision.evaluated_at,
                now,
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Audit history
    # ------------------------------------------------------------------

    def get_audit_history(
        self,
        request_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Retrieve audit records, optionally filtered by request_id."""
        cur = self._conn.cursor()
        query = "SELECT * FROM replication_audit"
        params: List[Any] = []
        if request_id is not None:
            query += " WHERE request_id = ?"
            params.append(request_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [dict(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
