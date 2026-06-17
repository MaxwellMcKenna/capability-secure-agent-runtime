"""
Agent spam and abuse controls: deny spam, replayed offers, malicious routes,
fake reputation, and unauthorized delegation.

Provides a deterministic, replayable control layer that can be wired in front
of agent ports, route planners, reputation systems, and delegation workflows.
All checks are explicit state transitions recorded for later inspection and
verification.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Set, Tuple

# Existing local modules used for attestation verification
from agent_environment_lab.agent_identity import (
    AgentIdentityStore,
    AttestationRecord,
    verify_json,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AbuseControlError(Exception):
    """Base exception for abuse control failures."""

    pass


class ReplayDeniedError(AbuseControlError):
    """Raised when a replayed message is detected."""

    pass


class RateLimitExceededError(AbuseControlError):
    """Raised when a sender exceeds the allowed message rate."""

    pass


class UnsafeRouteError(AbuseControlError):
    """Raised when a route is considered unsafe (malicious peer)."""

    pass


class FakeReputationError(AbuseControlError):
    """Raised when a reputation attestation is not trustworthy."""

    pass


class UnauthorizedDelegationError(AbuseControlError):
    """Raised when a delegation lacks the required authority."""

    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AbuseDecision:
    """Result of an abuse check."""

    allowed: bool
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AbuseDecision:
        return cls(
            allowed=bool(data["allowed"]),
            reason=str(data.get("reason", "")),
            details=dict(data.get("details", {})),
        )


@dataclass(frozen=True)
class SpamPolicy:
    """Rate limiting policy."""

    max_messages_per_window: int = 100
    window_seconds: float = 60.0


@dataclass(frozen=True)
class RouteSafetyConfig:
    """Configuration for safe route decisions."""

    blacklisted_agent_ids: Set[str] = field(default_factory=set)
    min_reputation: float = 0.0
    trusted_routers: Set[str] = field(default_factory=set)


@dataclass(frozen=True)
class ReputationTrustConfig:
    """Configuration for accepting reputation attestations."""

    required_attest_count: int = 1
    trusted_attesters: Set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# AgentSpamAndAbuseControls
# ---------------------------------------------------------------------------


class AgentSpamAndAbuseControls:
    """
    Deterministic anti-spam and anti-abuse layer for agent-to-agent
    communication, routing, reputation, and delegation.

    Requires explicit policy inputs and records all decisions with
    timestamps and identifiers so that later waves can inspect, replay,
    or verify them.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        spam_policy: SpamPolicy | None = None,
        route_safety_config: RouteSafetyConfig | None = None,
        reputation_trust_config: ReputationTrustConfig | None = None,
        delegation_authorizer: Callable[[str, str, dict[str, Any]], bool] | None = None,
        agent_identity_store: AgentIdentityStore | None = None,
    ) -> None:
        self._spam_policy = spam_policy or SpamPolicy()
        self._route_safety = route_safety_config or RouteSafetyConfig()
        self._reputation_trust = reputation_trust_config or ReputationTrustConfig()
        self._delegation_authorizer = delegation_authorizer

        self._identity_store = agent_identity_store

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS seen_nonces (
                nonce TEXT NOT NULL,
                sender_id TEXT NOT NULL,
                seen_at TEXT NOT NULL,
                PRIMARY KEY (nonce, sender_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS rate_limit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sender_id TEXT NOT NULL,
                ts REAL NOT NULL,
                allowed INTEGER NOT NULL,
                details TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_rate_limit_sender_ts
            ON rate_limit_log(sender_id, ts)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS route_safety_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_agent_id TEXT NOT NULL,
                blacklisted INTEGER NOT NULL,
                reputation_score REAL,
                decision INTEGER NOT NULL,
                reason TEXT NOT NULL,
                ts REAL NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS delegation_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                delegator_id TEXT NOT NULL,
                delegatee_id TEXT NOT NULL,
                capability_ref TEXT NOT NULL,
                decision INTEGER NOT NULL,
                reason TEXT NOT NULL,
                ts REAL NOT NULL
            )
        """)
        self._conn.commit()

    def close(self) -> None:
        """Close the underlying database."""
        self._conn.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    @staticmethod
    def _now_ts() -> float:
        return time.time()

    # ------------------------------------------------------------------
    # Message replay check
    # ------------------------------------------------------------------

    def check_replayed_message(
        self,
        nonce: str,
        sender_id: str,
        envelope_id: str = "",
    ) -> AbuseDecision:
        """
        Detect replayed messages by nonce.

        Returns an allowed AbuseDecision on first use, or a denied
        decision with 'replay' reason if the (nonce, sender_id) pair
        has been seen before.  The nonce is recorded immediately.
        """
        if not nonce:
            raise AbuseControlError("Nonce is required for replay detection")

        now = self._now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT nonce FROM seen_nonces WHERE nonce = ? AND sender_id = ?",
                (nonce, sender_id),
            ).fetchone()
            if row is not None:
                return AbuseDecision(
                    allowed=False,
                    reason="replay",
                    details={
                        "nonce": nonce,
                        "sender_id": sender_id,
                        "envelope_id": envelope_id,
                    },
                )
            # First time – record and allow
            self._conn.execute(
                "INSERT INTO seen_nonces (nonce, sender_id, seen_at) VALUES (?, ?, ?)",
                (nonce, sender_id, now),
            )
            self._conn.commit()
        return AbuseDecision(allowed=True, reason="fresh nonce")

    # ------------------------------------------------------------------
    # Rate limiting (spam)
    # ------------------------------------------------------------------

    def check_rate_limit(self, sender_id: str) -> AbuseDecision:
        """
        Enforce a sliding-window rate limit per sender.

        Records the attempt regardless of outcome.  Returns denied
        if the sender would exceed max_messages_per_window within
        window_seconds.
        """
        policy = self._spam_policy
        now_ts = self._now_ts()
        window_start = now_ts - policy.window_seconds

        with self._lock:
            cur = self._conn.cursor()
            # Count recent allowed messages within the window
            cur.execute(
                "SELECT COUNT(*) as cnt FROM rate_limit_log "
                "WHERE sender_id = ? AND ts >= ? AND allowed = 1",
                (sender_id, window_start),
            )
            row = cur.fetchone()
            count = row["cnt"] if row else 0

            allowed = count < policy.max_messages_per_window

            # Log this attempt
            self._conn.execute(
                "INSERT INTO rate_limit_log (sender_id, ts, allowed, details) "
                "VALUES (?, ?, ?, ?)",
                (
                    sender_id,
                    now_ts,
                    1 if allowed else 0,
                    json.dumps({"window_start": window_start}),
                ),
            )
            self._conn.commit()

            if not allowed:
                return AbuseDecision(
                    allowed=False,
                    reason="rate_limit_exceeded",
                    details={
                        "max": policy.max_messages_per_window,
                        "window_seconds": policy.window_seconds,
                        "current_count": count,
                    },
                )
        return AbuseDecision(allowed=True, reason="rate_ok")

    # ------------------------------------------------------------------
    # Route safety (malicious routes)
    # ------------------------------------------------------------------

    def check_route_safety(
        self,
        candidate_agent_id: str,
        reputation_score: float | None = None,
        router_id: str = "",
    ) -> AbuseDecision:
        """
        Reject routes to blacklisted or low-reputation agents.

        If a router_id is provided and trusted_routers is configured,
        only routes from trusted routers are accepted.
        """
        cfg = self._route_safety

        # Blacklist check
        if candidate_agent_id in cfg.blacklisted_agent_ids:
            self._log_route_decision(
                candidate_agent_id,
                blacklisted=True,
                rep_score=reputation_score,
                decision=False,
                reason="blacklisted",
            )
            return AbuseDecision(
                allowed=False,
                reason="blacklisted",
                details={"agent_id": candidate_agent_id},
            )

        # Reputation threshold
        if cfg.min_reputation > float("-inf"):
            if reputation_score is None:
                # Without a score we cannot guarantee safety; deny by default
                self._log_route_decision(
                    candidate_agent_id,
                    blacklisted=False,
                    rep_score=None,
                    decision=False,
                    reason="missing_reputation",
                )
                return AbuseDecision(
                    allowed=False,
                    reason="missing_reputation",
                    details={
                        "agent_id": candidate_agent_id,
                        "min_reputation": cfg.min_reputation,
                    },
                )
            if reputation_score < cfg.min_reputation:
                self._log_route_decision(
                    candidate_agent_id,
                    blacklisted=False,
                    rep_score=reputation_score,
                    decision=False,
                    reason="low_reputation",
                )
                return AbuseDecision(
                    allowed=False,
                    reason="low_reputation",
                    details={
                        "agent_id": candidate_agent_id,
                        "score": reputation_score,
                        "min": cfg.min_reputation,
                    },
                )

        # Trusted router enforcement (optional)
        if cfg.trusted_routers and router_id:
            if router_id not in cfg.trusted_routers:
                self._log_route_decision(
                    candidate_agent_id,
                    blacklisted=False,
                    rep_score=reputation_score,
                    decision=False,
                    reason="untrusted_router",
                )
                return AbuseDecision(
                    allowed=False,
                    reason="untrusted_router",
                    details={"router_id": router_id},
                )

        self._log_route_decision(
            candidate_agent_id,
            blacklisted=False,
            rep_score=reputation_score,
            decision=True,
            reason="safe",
        )
        return AbuseDecision(allowed=True, reason="route_safe")

    def _log_route_decision(
        self,
        agent_id: str,
        blacklisted: bool,
        rep_score: float | None,
        decision: bool,
        reason: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO route_safety_log
                   (candidate_agent_id, blacklisted, reputation_score, decision, reason, ts)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    agent_id,
                    1 if blacklisted else 0,
                    rep_score,
                    1 if decision else 0,
                    reason,
                    self._now_ts(),
                ),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Fake reputation detection
    # ------------------------------------------------------------------

    def check_reputation_attestation(
        self,
        attestation: AttestationRecord,
        target_agent_id: str,
    ) -> AbuseDecision:
        """
        Verify an attestation record is genuine and from a trusted attester.

        Requires an AgentIdentityStore to perform signature verification
        and check the identity of the attester.
        """
        if self._identity_store is None:
            return AbuseDecision(
                allowed=False,
                reason="no_identity_store",
                details={"attester": attestation.attester_id},
            )

        # 1. Verify attestation signature and validity window
        try:
            valid = self._identity_store.verify_attestation(attestation)
            if not valid:
                return AbuseDecision(
                    allowed=False,
                    reason="invalid_attestation_signature",
                    details={"attester": attestation.attester_id},
                )
        except Exception:
            return AbuseDecision(
                allowed=False,
                reason="attestation_verification_error",
                details={"attester": attestation.attester_id},
            )

        # 2. Check attester trust
        cfg = self._reputation_trust
        if cfg.trusted_attesters:
            if attestation.attester_id not in cfg.trusted_attesters:
                return AbuseDecision(
                    allowed=False,
                    reason="untrusted_attester",
                    details={"attester": attestation.attester_id},
                )

        # 3. Target must match the expected agent (in case of misuse)
        if attestation.attestee_id != target_agent_id:
            return AbuseDecision(
                allowed=False,
                reason="attestation_target_mismatch",
                details={
                    "expected": target_agent_id,
                    "attested": attestation.attestee_id,
                },
            )

        return AbuseDecision(allowed=True, reason="reputation_ok")

    # ------------------------------------------------------------------
    # Unauthorized delegation detection
    # ------------------------------------------------------------------

    def check_delegation_authority(
        self,
        delegator_id: str,
        delegatee_id: str,
        capability_ref: str,
        context: dict[str, Any] | None = None,
    ) -> AbuseDecision:
        """
        Verify that the delegator has the authority to delegate the
        given capability to the delegatee.

        Uses the configured delegation_authorizer callable, or denies
        if no authorizer is configured.
        """
        ctx = context or {}
        if self._delegation_authorizer is None:
            self._log_delegation(delegator_id, delegatee_id, capability_ref, False, "no_authorizer")
            return AbuseDecision(
                allowed=False,
                reason="no_delegation_authorizer",
                details={"delegator": delegator_id, "capability": capability_ref},
            )

        try:
            allowed = self._delegation_authorizer(delegator_id, capability_ref, ctx)
        except Exception as exc:
            self._log_delegation(delegator_id, delegatee_id, capability_ref, False, str(exc))
            return AbuseDecision(
                allowed=False,
                reason="authorizer_error",
                details={"error": str(exc)},
            )

        self._log_delegation(delegator_id, delegatee_id, capability_ref, allowed, "ok" if allowed else "denied")
        if not allowed:
            return AbuseDecision(
                allowed=False,
                reason="unauthorized_delegation",
                details={"delegator": delegator_id, "capability": capability_ref},
            )
        return AbuseDecision(allowed=True, reason="delegation_authorized")

    def _log_delegation(
        self,
        delegator_id: str,
        delegatee_id: str,
        capability_ref: str,
        decision: bool,
        reason: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO delegation_log
                   (delegator_id, delegatee_id, capability_ref, decision, reason, ts)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (delegator_id, delegatee_id, capability_ref, 1 if decision else 0, reason, self._now_ts()),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Serialization helpers (for logging / rehydration)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a snapshot of the control state as a dict (excluding DB contents)."""
        return {
            "schema_version": SCHEMA_VERSION,
            "spam_policy": {
                "max_messages_per_window": self._spam_policy.max_messages_per_window,
                "window_seconds": self._spam_policy.window_seconds,
            },
            "route_safety_config": {
                "blacklisted_agent_ids": sorted(self._route_safety.blacklisted_agent_ids),
                "min_reputation": self._route_safety.min_reputation,
                "trusted_routers": sorted(self._route_safety.trusted_routers),
            },
            "reputation_trust_config": {
                "required_attest_count": self._reputation_trust.required_attest_count,
                "trusted_attesters": sorted(self._reputation_trust.trusted_attesters),
            },
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        db_path: str = ":memory:",
        **kwargs: Any,
    ) -> AgentSpamAndAbuseControls:
        """Reconstruct controls from a previously saved dict (policies only)."""
        spam = SpamPolicy(
            max_messages_per_window=data["spam_policy"]["max_messages_per_window"],
            window_seconds=data["spam_policy"]["window_seconds"],
        )
        route = RouteSafetyConfig(
            blacklisted_agent_ids=set(data["route_safety_config"]["blacklisted_agent_ids"]),
            min_reputation=data["route_safety_config"]["min_reputation"],
            trusted_routers=set(data["route_safety_config"]["trusted_routers"]),
        )
        rep = ReputationTrustConfig(
            required_attest_count=data["reputation_trust_config"]["required_attest_count"],
            trusted_attesters=set(data["reputation_trust_config"]["trusted_attesters"]),
        )
        return cls(
            db_path=db_path,
            spam_policy=spam,
            route_safety_config=route,
            reputation_trust_config=rep,
            **kwargs,
        )
