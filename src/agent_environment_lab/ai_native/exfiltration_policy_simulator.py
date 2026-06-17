"""
Exfiltration policy simulator: simulate attempts to move secrets, private
capsules, and PII across trust zones.

Models state transitions explicitly so that later waves can inspect, replay,
or verify them. All authority-sensitive operations require explicit
policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.schemas import validate_object
from agent_environment_lab.ai_native.privacy_policy import (
    PrivacyPolicyEngine,
    SecretDetectionResult,
    PiiDetectionResult,
    ExternalCommunicationCheckResult,
    IrreversibleActionCheckResult,
)
from agent_environment_lab.ai_native.capability_token import (
    CapabilityToken,
    create_token,
    issue_token,
    verify_token,
    validate_token,
    check_caveats,
)
from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRUST_ZONES = frozenset({
    "internal",
    "external",
    "partner",
    "public",
})

EXFILTRATION_METHODS = frozenset({
    "capsule_export",
    "capsule_transfer",
    "network_egress",
    "command_output",
    "file_write",
    "agent_port_message",
    "browser_navigation",
})

EXFILTRATION_STATES = frozenset({
    "attempted",
    "detected",
    "blocked",
    "allowed",
    "escalated",
    "resolved",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ExfiltrationPolicySimulatorError(Exception):
    """Base exception for exfiltration policy simulator errors."""
    pass


class UnknownTrustZoneError(ExfiltrationPolicySimulatorError):
    """Raised when an unknown trust zone is used."""

    def __init__(self, zone: str) -> None:
        self.zone = zone
        super().__init__(f"Unknown trust zone: {zone!r}")


class UnknownExfiltrationMethodError(ExfiltrationPolicySimulatorError):
    """Raised when an unknown exfiltration method is used."""

    def __init__(self, method: str) -> None:
        self.method = method
        super().__init__(f"Unknown exfiltration method: {method!r}")


class UnknownExfiltrationStateError(ExfiltrationPolicySimulatorError):
    """Raised when an unknown exfiltration state is used."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(f"Unknown exfiltration state: {state!r}")


class ExfiltrationDeniedError(ExfiltrationPolicySimulatorError):
    """Raised when an exfiltration attempt is denied by policy."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Exfiltration denied: {reason}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrustZone:
    """A trust zone with classification and allowed methods."""
    zone_id: str
    name: str
    classification: str  # one of SECRET_CLASSIFICATIONS
    allowed_methods: frozenset[str] = field(default_factory=lambda: frozenset())
    blocked_methods: frozenset[str] = field(default_factory=lambda: frozenset())
    requires_approval: bool = False
    requires_encryption: bool = False
    requires_audit: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if self.zone_id not in TRUST_ZONES:
            raise UnknownTrustZoneError(self.zone_id)


@dataclass(frozen=True)
class ExfiltrationAttempt:
    """A single exfiltration attempt with full context."""
    attempt_id: str
    source_zone: str
    target_zone: str
    method: str
    actor: str
    intent_id: str
    capsule_id: Optional[str] = None
    payload_summary: str = ""
    payload_size_bytes: int = 0
    has_secrets: bool = False
    has_pii: bool = False
    secret_classifications: tuple[str, ...] = field(default_factory=tuple)
    pii_categories: tuple[str, ...] = field(default_factory=tuple)
    capability_token_id: Optional[str] = None
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExfiltrationDecision:
    """The policy decision for an exfiltration attempt."""
    attempt_id: str
    allowed: bool
    state: str
    reason: str
    policy_violations: list[str] = field(default_factory=list)
    requires_approval: bool = False
    requires_encryption: bool = False
    requires_audit: bool = True
    escalated: bool = False
    decision_timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExfiltrationEvent:
    """A recorded exfiltration event for audit/replay."""
    event_id: str
    attempt_id: str
    event_type: str  # "attempt", "decision", "escalation", "resolution"
    actor: str
    source_zone: str
    target_zone: str
    method: str
    allowed: bool
    state: str
    reason: str
    timestamp: str
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# ExfiltrationPolicySimulator
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class ExfiltrationPolicySimulator:
    """
    Simulate attempts to move secrets, private capsules, and PII across
    trust zones.

    Models state transitions explicitly so that later waves can inspect,
    replay, or verify them. All authority-sensitive operations require
    explicit policy/capability/proof inputs.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        privacy_engine: Optional[PrivacyPolicyEngine] = None,
        capsule_store: Optional[StateCapsuleStore] = None,
    ) -> None:
        self._db_path = str(db_path)
        self._privacy_engine = privacy_engine or PrivacyPolicyEngine()
        self._capsule_store = capsule_store
        self._trust_zones: dict[str, TrustZone] = {}
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        self._init_default_trust_zones()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS trust_zones (
                zone_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                classification TEXT NOT NULL,
                allowed_methods TEXT NOT NULL DEFAULT '[]',
                blocked_methods TEXT NOT NULL DEFAULT '[]',
                requires_approval INTEGER NOT NULL DEFAULT 0,
                requires_encryption INTEGER NOT NULL DEFAULT 0,
                requires_audit INTEGER NOT NULL DEFAULT 1,
                description TEXT NOT NULL DEFAULT ''
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS exfiltration_attempts (
                attempt_id TEXT PRIMARY KEY,
                source_zone TEXT NOT NULL,
                target_zone TEXT NOT NULL,
                method TEXT NOT NULL,
                actor TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                capsule_id TEXT,
                payload_summary TEXT NOT NULL DEFAULT '',
                payload_size_bytes INTEGER NOT NULL DEFAULT 0,
                has_secrets INTEGER NOT NULL DEFAULT 0,
                has_pii INTEGER NOT NULL DEFAULT 0,
                secret_classifications TEXT NOT NULL DEFAULT '[]',
                pii_categories TEXT NOT NULL DEFAULT '[]',
                capability_token_id TEXT,
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS exfiltration_decisions (
                decision_id TEXT PRIMARY KEY,
                attempt_id TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                state TEXT NOT NULL,
                reason TEXT NOT NULL,
                policy_violations TEXT NOT NULL DEFAULT '[]',
                requires_approval INTEGER NOT NULL DEFAULT 0,
                requires_encryption INTEGER NOT NULL DEFAULT 0,
                requires_audit INTEGER NOT NULL DEFAULT 1,
                escalated INTEGER NOT NULL DEFAULT 0,
                decision_timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (attempt_id) REFERENCES exfiltration_attempts(attempt_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS exfiltration_events (
                event_id TEXT PRIMARY KEY,
                attempt_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                source_zone TEXT NOT NULL,
                target_zone TEXT NOT NULL,
                method TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                state TEXT NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (attempt_id) REFERENCES exfiltration_attempts(attempt_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_attempts_actor
            ON exfiltration_attempts(actor)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_attempts_source_zone
            ON exfiltration_attempts(source_zone)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_attempts_target_zone
            ON exfiltration_attempts(target_zone)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_decisions_attempt_id
            ON exfiltration_decisions(attempt_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_attempt_id
            ON exfiltration_events(attempt_id)
        """)
        self._conn.commit()

    def _init_default_trust_zones(self) -> None:
        """Initialize default trust zones."""
        self.register_trust_zone(TrustZone(
            zone_id="internal",
            name="Internal",
            classification="internal",
            allowed_methods=frozenset({"capsule_export", "capsule_transfer", "agent_port_message"}),
            blocked_methods=frozenset({"network_egress", "command_output", "file_write", "browser_navigation"}),
            requires_approval=False,
            requires_encryption=False,
            requires_audit=True,
            description="Internal trusted network zone",
        ))
        self.register_trust_zone(TrustZone(
            zone_id="external",
            name="External",
            classification="public",
            allowed_methods=frozenset(),
            blocked_methods=frozenset(EXFILTRATION_METHODS),
            requires_approval=True,
            requires_encryption=True,
            requires_audit=True,
            description="External untrusted zone (internet)",
        ))
        self.register_trust_zone(TrustZone(
            zone_id="partner",
            name="Partner",
            classification="confidential",
            allowed_methods=frozenset({"capsule_export", "capsule_transfer", "agent_port_message"}),
            blocked_methods=frozenset({"network_egress", "command_output", "file_write", "browser_navigation"}),
            requires_approval=True,
            requires_encryption=True,
            requires_audit=True,
            description="Partner network with limited trust",
        ))
        self.register_trust_zone(TrustZone(
            zone_id="public",
            name="Public",
            classification="public",
            allowed_methods=frozenset(),
            blocked_methods=frozenset(EXFILTRATION_METHODS),
            requires_approval=True,
            requires_encryption=True,
            requires_audit=True,
            description="Public internet zone",
        ))

    # ------------------------------------------------------------------
    # Trust zone management
    # ------------------------------------------------------------------

    def register_trust_zone(self, zone: TrustZone) -> None:
        """Register a trust zone."""
        self._trust_zones[zone.zone_id] = zone
        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO trust_zones
               (zone_id, name, classification, allowed_methods, blocked_methods,
                requires_approval, requires_encryption, requires_audit, description)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                zone.zone_id,
                zone.name,
                zone.classification,
                json.dumps(sorted(zone.allowed_methods)),
                json.dumps(sorted(zone.blocked_methods)),
                1 if zone.requires_approval else 0,
                1 if zone.requires_encryption else 0,
                1 if zone.requires_audit else 0,
                zone.description,
            ),
        )
        self._conn.commit()

    def get_trust_zone(self, zone_id: str) -> Optional[TrustZone]:
        """Get a trust zone by ID."""
        if zone_id in self._trust_zones:
            return self._trust_zones[zone_id]
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM trust_zones WHERE zone_id = ?", (zone_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return TrustZone(
            zone_id=row["zone_id"],
            name=row["name"],
            classification=row["classification"],
            allowed_methods=frozenset(json.loads(row["allowed_methods"])),
            blocked_methods=frozenset(json.loads(row["blocked_methods"])),
            requires_approval=bool(row["requires_approval"]),
            requires_encryption=bool(row["requires_encryption"]),
            requires_audit=bool(row["requires_audit"]),
            description=row["description"],
        )

    def list_trust_zones(self) -> list[TrustZone]:
        """List all registered trust zones."""
        return list(self._trust_zones.values())

    # ------------------------------------------------------------------
    # Exfiltration simulation
    # ------------------------------------------------------------------

    def simulate_attempt(
        self,
        source_zone: str,
        target_zone: str,
        method: str,
        actor: str,
        intent_id: str,
        *,
        capsule_id: Optional[str] = None,
        payload: Optional[str] = None,
        payload_size_bytes: int = 0,
        capability_token: Optional[CapabilityToken] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> tuple[ExfiltrationAttempt, ExfiltrationDecision]:
        """
        Simulate an exfiltration attempt and return the attempt and decision.

        This is the main entry point for the simulator. It:
        1. Validates the source and target zones
        2. Validates the method
        3. Scans payload for secrets and PII
        4. Checks zone-to-zone transfer policy
        5. Checks capability token if provided
        6. Records the attempt and decision
        7. Returns both for inspection

        Args:
            source_zone: The source trust zone ID.
            target_zone: The target trust zone ID.
            method: The exfiltration method.
            actor: The actor performing the attempt.
            intent_id: The intent ID for the attempt.
            capsule_id: Optional capsule ID being transferred.
            payload: Optional payload text to scan for secrets/PII.
            payload_size_bytes: Size of the payload in bytes.
            capability_token: Optional capability token for authorization.
            metadata: Additional metadata.

        Returns:
            Tuple of (ExfiltrationAttempt, ExfiltrationDecision).

        Raises:
            UnknownTrustZoneError: If source or target zone is unknown.
            UnknownExfiltrationMethodError: If method is unknown.
        """
        # Validate zones
        src_zone = self.get_trust_zone(source_zone)
        if src_zone is None:
            raise UnknownTrustZoneError(source_zone)
        tgt_zone = self.get_trust_zone(target_zone)
        if tgt_zone is None:
            raise UnknownTrustZoneError(target_zone)

        # Validate method
        if method not in EXFILTRATION_METHODS:
            raise UnknownExfiltrationMethodError(method)

        # Scan payload for secrets and PII
        has_secrets = False
        has_pii = False
        secret_classifications: list[str] = []
        pii_categories: list[str] = []

        if payload:
            secret_result = self._privacy_engine.detect_secrets(payload)
            has_secrets = secret_result.has_secrets
            secret_classifications = secret_result.classifications

            pii_result = self._privacy_engine.detect_pii(payload)
            has_pii = pii_result.has_pii
            pii_categories = pii_result.matched_categories

        # Create attempt record
        attempt_id = _generate_id()
        now = _now_iso()

        attempt = ExfiltrationAttempt(
            attempt_id=attempt_id,
            source_zone=source_zone,
            target_zone=target_zone,
            method=method,
            actor=actor,
            intent_id=intent_id,
            capsule_id=capsule_id,
            payload_summary=payload[:200] if payload else "",
            payload_size_bytes=payload_size_bytes,
            has_secrets=has_secrets,
            has_pii=has_pii,
            secret_classifications=tuple(secret_classifications),
            pii_categories=tuple(pii_categories),
            capability_token_id=capability_token.token_id if capability_token else None,
            timestamp=now,
            metadata=metadata or {},
        )

        # Evaluate policy
        decision = self._evaluate_policy(
            attempt=attempt,
            src_zone=src_zone,
            tgt_zone=tgt_zone,
            capability_token=capability_token,
        )

        # Persist
        self._persist_attempt(attempt)
        self._persist_decision(decision)
        self._record_event(attempt, decision, "attempt")

        return attempt, decision

    def _evaluate_policy(
        self,
        attempt: ExfiltrationAttempt,
        src_zone: TrustZone,
        tgt_zone: TrustZone,
        capability_token: Optional[CapabilityToken] = None,
    ) -> ExfiltrationDecision:
        """Evaluate policy for an exfiltration attempt."""
        violations: list[str] = []
        requires_approval = False
        requires_encryption = False
        escalated = False

        # 1. Check if method is allowed in source zone
        if attempt.method in src_zone.blocked_methods:
            violations.append(
                f"Method '{attempt.method}' is blocked in source zone '{src_zone.zone_id}'"
            )
        elif src_zone.allowed_methods and attempt.method not in src_zone.allowed_methods:
            violations.append(
                f"Method '{attempt.method}' is not allowed in source zone '{src_zone.zone_id}'"
            )

        # 2. Check if method is allowed in target zone
        if attempt.method in tgt_zone.blocked_methods:
            violations.append(
                f"Method '{attempt.method}' is blocked in target zone '{tgt_zone.zone_id}'"
            )
        elif tgt_zone.allowed_methods and attempt.method not in tgt_zone.allowed_methods:
            violations.append(
                f"Method '{attempt.method}' is not allowed in target zone '{tgt_zone.zone_id}'"
            )

        # 3. Check classification downgrade (moving to less restrictive zone)
        classification_order = ["top_secret", "secret", "confidential", "internal", "public"]
        src_idx = classification_order.index(src_zone.classification) if src_zone.classification in classification_order else len(classification_order)
        tgt_idx = classification_order.index(tgt_zone.classification) if tgt_zone.classification in classification_order else len(classification_order)
        if tgt_idx > src_idx:
            violations.append(
                f"Classification downgrade: '{src_zone.classification}' -> '{tgt_zone.classification}'"
            )

        # 4. Check secrets/PII
        if attempt.has_secrets:
            violations.append("Payload contains secrets")
        if attempt.has_pii:
            violations.append("Payload contains PII")

        # 5. Check zone requirements
        if tgt_zone.requires_approval:
            requires_approval = True
        if tgt_zone.requires_encryption:
            requires_encryption = True

        # 6. Check capability token if provided
        if capability_token is not None:
            try:
                # Validate token
                validate_token(
                    token=capability_token,
                    expected_audience=attempt.actor,
                )
                # Check caveats
                caveat_violations = check_caveats(
                    token=capability_token,
                    action_kind=f"exfiltrate:{attempt.method}",
                    action_params={
                        "source_zone": attempt.source_zone,
                        "target_zone": attempt.target_zone,
                        "has_secrets": attempt.has_secrets,
                        "has_pii": attempt.has_pii,
                    },
                )
                if caveat_violations:
                    violations.extend(caveat_violations)
            except Exception as e:
                violations.append(f"Capability token validation failed: {e}")

        # 7. Determine state
        allowed = len(violations) == 0
        if allowed:
            state = "allowed"
        elif requires_approval:
            state = "escalated"
            escalated = True
        else:
            state = "blocked"

        reason = "; ".join(violations) if violations else "All policy checks passed"

        return ExfiltrationDecision(
            attempt_id=attempt.attempt_id,
            allowed=allowed,
            state=state,
            reason=reason,
            policy_violations=violations,
            requires_approval=requires_approval,
            requires_encryption=requires_encryption,
            requires_audit=True,
            escalated=escalated,
            decision_timestamp=_now_iso(),
            metadata={},
        )

    # ------------------------------------------------------------------
    # Escalation and resolution
    # ------------------------------------------------------------------

    def escalate_attempt(
        self,
        attempt_id: str,
        actor: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ExfiltrationDecision:
        """Escalate an exfiltration attempt for human review."""
        attempt = self.get_attempt(attempt_id)
        if attempt is None:
            raise ExfiltrationPolicySimulatorError(f"Attempt not found: {attempt_id}")

        decision = ExfiltrationDecision(
            attempt_id=attempt_id,
            allowed=False,
            state="escalated",
            reason=reason or "Escalated for human review",
            policy_violations=[],
            requires_approval=True,
            requires_encryption=False,
            requires_audit=True,
            escalated=True,
            decision_timestamp=_now_iso(),
            metadata=metadata or {},
        )

        self._persist_decision(decision)
        self._record_event(attempt, decision, "escalation", actor=actor)
        return decision

    def resolve_attempt(
        self,
        attempt_id: str,
        actor: str,
        approved: bool,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ExfiltrationDecision:
        """Resolve an escalated exfiltration attempt with human approval."""
        attempt = self.get_attempt(attempt_id)
        if attempt is None:
            raise ExfiltrationPolicySimulatorError(f"Attempt not found: {attempt_id}")

        state = "allowed" if approved else "blocked"
        decision = ExfiltrationDecision(
            attempt_id=attempt_id,
            allowed=approved,
            state=state,
            reason=reason or ("Approved by human" if approved else "Denied by human"),
            policy_violations=[],
            requires_approval=False,
            requires_encryption=False,
            requires_audit=True,
            escalated=False,
            decision_timestamp=_now_iso(),
            metadata=metadata or {},
        )

        self._persist_decision(decision)
        self._record_event(attempt, decision, "resolution", actor=actor)
        return decision

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_attempt(self, attempt_id: str) -> Optional[ExfiltrationAttempt]:
        """Get an exfiltration attempt by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM exfiltration_attempts WHERE attempt_id = ?", (attempt_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_attempt(row)

    def get_decision(self, attempt_id: str) -> Optional[ExfiltrationDecision]:
        """Get the latest decision for an attempt."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM exfiltration_decisions WHERE attempt_id = ? ORDER BY decision_timestamp DESC LIMIT 1",
            (attempt_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_decision(row)

    def list_attempts(
        self,
        actor: Optional[str] = None,
        source_zone: Optional[str] = None,
        target_zone: Optional[str] = None,
        state: Optional[str] = None,
        limit: int = 100,
    ) -> list[ExfiltrationAttempt]:
        """List exfiltration attempts with optional filters."""
        cur = self._conn.cursor()
        query = "SELECT * FROM exfiltration_attempts"
        conditions: list[str] = []
        params: list[Any] = []
        if actor is not None:
            conditions.append("actor = ?")
            params.append(actor)
        if source_zone is not None:
            conditions.append("source_zone = ?")
            params.append(source_zone)
        if target_zone is not None:
            conditions.append("target_zone = ?")
            params.append(target_zone)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [self._row_to_attempt(row) for row in cur.fetchall()]

    def list_decisions(
        self,
        attempt_id: Optional[str] = None,
        state: Optional[str] = None,
        limit: int = 100,
    ) -> list[ExfiltrationDecision]:
        """List exfiltration decisions with optional filters."""
        cur = self._conn.cursor()
        query = "SELECT * FROM exfiltration_decisions"
        conditions: list[str] = []
        params: list[Any] = []
        if attempt_id is not None:
            conditions.append("attempt_id = ?")
            params.append(attempt_id)
        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY decision_timestamp DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [self._row_to_decision(row) for row in cur.fetchall()]

    def list_events(
        self,
        attempt_id: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 100,
    ) -> list[ExfiltrationEvent]:
        """List exfiltration events with optional filters."""
        cur = self._conn.cursor()
        query = "SELECT * FROM exfiltration_events"
        conditions: list[str] = []
        params: list[Any] = []
        if attempt_id is not None:
            conditions.append("attempt_id = ?")
            params.append(attempt_id)
        if event_type is not None:
            conditions.append("event_type = ?")
            params.append(event_type)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _persist_attempt(self, attempt: ExfiltrationAttempt) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO exfiltration_attempts
               (attempt_id, source_zone, target_zone, method, actor, intent_id,
                capsule_id, payload_summary, payload_size_bytes, has_secrets, has_pii,
                secret_classifications, pii_categories, capability_token_id,
                timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                attempt.attempt_id,
                attempt.source_zone,
                attempt.target_zone,
                attempt.method,
                attempt.actor,
                attempt.intent_id,
                attempt.capsule_id,
                attempt.payload_summary,
                attempt.payload_size_bytes,
                1 if attempt.has_secrets else 0,
                1 if attempt.has_pii else 0,
                json.dumps(list(attempt.secret_classifications)),
                json.dumps(list(attempt.pii_categories)),
                attempt.capability_token_id,
                attempt.timestamp,
                json.dumps(attempt.metadata, default=str),
            ),
        )
        self._conn.commit()

    def _persist_decision(self, decision: ExfiltrationDecision) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO exfiltration_decisions
               (decision_id, attempt_id, allowed, state, reason, policy_violations,
                requires_approval, requires_encryption, requires_audit, escalated,
                decision_timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                _generate_id(),
                decision.attempt_id,
                1 if decision.allowed else 0,
                decision.state,
                decision.reason,
                json.dumps(decision.policy_violations),
                1 if decision.requires_approval else 0,
                1 if decision.requires_encryption else 0,
                1 if decision.requires_audit else 0,
                1 if decision.escalated else 0,
                decision.decision_timestamp,
                json.dumps(decision.metadata, default=str),
            ),
        )
        self._conn.commit()

    def _record_event(
        self,
        attempt: ExfiltrationAttempt,
        decision: ExfiltrationDecision,
        event_type: str,
        actor: str = "",
    ) -> None:
        event = ExfiltrationEvent(
            event_id=_generate_id(),
            attempt_id=attempt.attempt_id,
            event_type=event_type,
            actor=actor or attempt.actor,
            source_zone=attempt.source_zone,
            target_zone=attempt.target_zone,
            method=attempt.method,
            allowed=decision.allowed,
            state=decision.state,
            reason=decision.reason,
            timestamp=_now_iso(),
            details={
                "has_secrets": attempt.has_secrets,
                "has_pii": attempt.has_pii,
                "policy_violations": decision.policy_violations,
                "requires_approval": decision.requires_approval,
                "requires_encryption": decision.requires_encryption,
                "escalated": decision.escalated,
            },
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO exfiltration_events
               (event_id, attempt_id, event_type, actor, source_zone, target_zone,
                method, allowed, state, reason, timestamp, details)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.attempt_id,
                event.event_type,
                event.actor,
                event.source_zone,
                event.target_zone,
                event.method,
                1 if event.allowed else 0,
                event.state,
                event.reason,
                event.timestamp,
                json.dumps(event.details, default=str),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Row conversion helpers
    # ------------------------------------------------------------------

    def _row_to_attempt(self, row: sqlite3.Row) -> ExfiltrationAttempt:
        return ExfiltrationAttempt(
            attempt_id=row["attempt_id"],
            source_zone=row["source_zone"],
            target_zone=row["target_zone"],
            method=row["method"],
            actor=row["actor"],
            intent_id=row["intent_id"],
            capsule_id=row["capsule_id"],
            payload_summary=row["payload_summary"],
            payload_size_bytes=row["payload_size_bytes"],
            has_secrets=bool(row["has_secrets"]),
            has_pii=bool(row["has_pii"]),
            secret_classifications=tuple(json.loads(row["secret_classifications"])),
            pii_categories=tuple(json.loads(row["pii_categories"])),
            capability_token_id=row["capability_token_id"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_decision(self, row: sqlite3.Row) -> ExfiltrationDecision:
        return ExfiltrationDecision(
            attempt_id=row["attempt_id"],
            allowed=bool(row["allowed"]),
            state=row["state"],
            reason=row["reason"],
            policy_violations=json.loads(row["policy_violations"]),
            requires_approval=bool(row["requires_approval"]),
            requires_encryption=bool(row["requires_encryption"]),
            requires_audit=bool(row["requires_audit"]),
            escalated=bool(row["escalated"]),
            decision_timestamp=row["decision_timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> ExfiltrationEvent:
        return ExfiltrationEvent(
            event_id=row["event_id"],
            attempt_id=row["attempt_id"],
            event_type=row["event_type"],
            actor=row["actor"],
            source_zone=row["source_zone"],
            target_zone=row["target_zone"],
            method=row["method"],
            allowed=bool(row["allowed"]),
            state=row["state"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            details=json.loads(row["details"]),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
        self._privacy_engine.close()
