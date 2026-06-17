"""
Human preferences: scoped, reviewable policy objects for human command surface.

Provides a SQLite-backed store for human preference policies that can be
inspected, reviewed, and enforced by later waves. Preferences are scoped
to domains (e.g., "command", "market", "mesh", "memory", "commit") and
support versioning, review state transitions, and policy evaluation.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_PREFERENCE_DOMAINS = frozenset({
    "command",
    "market",
    "mesh",
    "memory",
    "commit",
    "general",
})

VALID_PREFERENCE_STATES = frozenset({
    "draft",
    "active",
    "reviewed",
    "superseded",
    "revoked",
})

VALID_PREFERENCE_PRIORITIES = frozenset({0, 1, 2, 3})  # low, normal, high, critical


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class HumanPreferenceError(Exception):
    """Base exception for human preference errors."""
    pass


class UnknownPreferenceDomainError(HumanPreferenceError):
    """Raised when an unknown preference domain is used."""

    def __init__(self, domain: str) -> None:
        self.domain = domain
        super().__init__(f"Unknown preference domain: {domain!r}")


class UnknownPreferenceStateError(HumanPreferenceError):
    """Raised when an unknown preference state is used."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(f"Unknown preference state: {state!r}")


class InvalidStateTransitionError(HumanPreferenceError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, preference_id: str, from_state: str, to_state: str) -> None:
        self.preference_id = preference_id
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Cannot transition preference '{preference_id}' from '{from_state}' to '{to_state}'"
        )


class PreferenceNotFoundError(HumanPreferenceError):
    """Raised when a preference is not found."""

    def __init__(self, preference_id: str) -> None:
        self.preference_id = preference_id
        super().__init__(f"Preference not found: {preference_id!r}")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class PreferenceState(Enum):
    """Possible states of a human preference policy."""
    DRAFT = "draft"
    ACTIVE = "active"
    REVIEWED = "reviewed"
    SUPERSEDED = "superseded"
    REVOKED = "revoked"


class PreferencePriority(Enum):
    """Priority levels for human preferences."""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_PREFERENCE_TRANSITIONS: dict[str, frozenset[str]] = {
    "draft": frozenset({"active", "revoked"}),
    "active": frozenset({"reviewed", "superseded", "revoked"}),
    "reviewed": frozenset({"active", "superseded", "revoked"}),
    "superseded": frozenset({"revoked"}),
    "revoked": frozenset(),
}


def _validate_preference_transition(from_state: str, to_state: str) -> None:
    """Raise InvalidStateTransitionError if the transition is not allowed."""
    allowed = _VALID_PREFERENCE_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        raise InvalidStateTransitionError("?", from_state, to_state)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class HumanPreference:
    """A single human preference policy object."""
    preference_id: str = ""
    domain: str = "general"
    name: str = ""
    description: str = ""
    policy: dict[str, Any] = field(default_factory=dict)
    state: str = PreferenceState.DRAFT.value
    priority: int = PreferencePriority.NORMAL.value
    version: int = 1
    created_by: str = ""
    created_at: str = ""
    updated_at: str = ""
    superseded_by: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.preference_id:
            self.preference_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class PreferenceReview:
    """A review record for a human preference."""
    review_id: str = ""
    preference_id: str = ""
    reviewer_id: str = ""
    decision: str = ""  # approved, denied, changes_requested
    reason: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.review_id:
            self.review_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class PreferenceEvaluation:
    """Result of evaluating a preference against a context."""
    preference_id: str
    preference_name: str
    domain: str
    allowed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_domain(domain: str) -> None:
    if domain not in VALID_PREFERENCE_DOMAINS:
        raise UnknownPreferenceDomainError(domain)


def _validate_state(state: str) -> None:
    if state not in VALID_PREFERENCE_STATES:
        raise UnknownPreferenceStateError(state)


# ---------------------------------------------------------------------------
# HumanPreferenceStore
# ---------------------------------------------------------------------------


class HumanPreferenceStore:
    """
    SQLite-backed store for human preference policies.

    Supports:
    - Creating, updating, and versioning preferences
    - State transitions (draft -> active -> reviewed -> superseded -> revoked)
    - Review records
    - Scoping by domain
    - Listing and filtering
    - Policy evaluation against contexts
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS human_preferences (
                preference_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                policy TEXT NOT NULL DEFAULT '{}',
                state TEXT NOT NULL DEFAULT 'draft',
                priority INTEGER NOT NULL DEFAULT 1,
                version INTEGER NOT NULL DEFAULT 1,
                created_by TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                superseded_by TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                schema_version TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS preference_reviews (
                review_id TEXT PRIMARY KEY,
                preference_id TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (preference_id) REFERENCES human_preferences(preference_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_preferences_domain
            ON human_preferences(domain)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_preferences_state
            ON human_preferences(state)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_preferences_priority
            ON human_preferences(priority)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_reviews_preference_id
            ON preference_reviews(preference_id)
        """)
        self._conn.commit()

    def _row_to_preference(self, row: sqlite3.Row) -> HumanPreference:
        return HumanPreference(
            preference_id=row["preference_id"],
            domain=row["domain"],
            name=row["name"],
            description=row["description"],
            policy=json.loads(row["policy"]),
            state=row["state"],
            priority=row["priority"],
            version=row["version"],
            created_by=row["created_by"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            superseded_by=row["superseded_by"],
            metadata=json.loads(row["metadata"]),
            schema_version=row["schema_version"],
        )

    def _row_to_review(self, row: sqlite3.Row) -> PreferenceReview:
        return PreferenceReview(
            review_id=row["review_id"],
            preference_id=row["preference_id"],
            reviewer_id=row["reviewer_id"],
            decision=row["decision"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create(
        self,
        domain: str,
        name: str,
        policy: dict[str, Any],
        *,
        description: str = "",
        priority: int = PreferencePriority.NORMAL.value,
        created_by: str = "",
        metadata: Optional[dict[str, Any]] = None,
        preference_id: Optional[str] = None,
    ) -> HumanPreference:
        """Create a new human preference.

        Args:
            domain: One of the valid preference domains.
            name: A human-readable name for the preference.
            policy: The policy configuration dict.
            description: Optional description.
            priority: Priority level (0=low, 1=normal, 2=high, 3=critical).
            created_by: Optional creator identifier.
            metadata: Optional metadata dict.
            preference_id: Optional explicit ID (auto-generated if not provided).

        Returns:
            The created HumanPreference in 'draft' state.

        Raises:
            UnknownPreferenceDomainError: If domain is invalid.
            ValueError: If name is empty.
        """
        _validate_domain(domain)
        if not name:
            raise ValueError("Preference name must be non-empty")

        pref = HumanPreference(
            preference_id=preference_id or _generate_id(),
            domain=domain,
            name=name,
            description=description,
            policy=policy,
            state=PreferenceState.DRAFT.value,
            priority=priority,
            version=1,
            created_by=created_by,
            metadata=metadata or {},
        )

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO human_preferences
                   (preference_id, domain, name, description, policy, state,
                    priority, version, created_by, created_at, updated_at,
                    superseded_by, metadata, schema_version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    pref.preference_id,
                    pref.domain,
                    pref.name,
                    pref.description,
                    json.dumps(pref.policy, sort_keys=True),
                    pref.state,
                    pref.priority,
                    pref.version,
                    pref.created_by,
                    pref.created_at,
                    pref.updated_at,
                    pref.superseded_by,
                    json.dumps(pref.metadata, sort_keys=True),
                    pref.schema_version,
                ),
            )
            self._conn.commit()

        return pref

    def get(self, preference_id: str) -> Optional[HumanPreference]:
        """Retrieve a preference by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM human_preferences WHERE preference_id = ?",
            (preference_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_preference(row)

    def require(self, preference_id: str) -> HumanPreference:
        """Retrieve a preference by ID, raising PreferenceNotFoundError if not found."""
        pref = self.get(preference_id)
        if pref is None:
            raise PreferenceNotFoundError(preference_id)
        return pref

    def update(
        self,
        preference_id: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        policy: Optional[dict[str, Any]] = None,
        priority: Optional[int] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> HumanPreference:
        """Update a preference's mutable fields.

        Increments the version number on each update.
        Only updates fields that are explicitly provided.

        Args:
            preference_id: The preference ID.
            name: New name (if provided).
            description: New description (if provided).
            policy: New policy dict (if provided).
            priority: New priority (if provided).
            metadata: New metadata dict (if provided).

        Returns:
            The updated HumanPreference.

        Raises:
            PreferenceNotFoundError: If the preference is not found.
        """
        with self._lock:
            pref = self.require(preference_id)
            now = _now_iso()
            new_version = pref.version + 1

            updates: dict[str, Any] = {
                "updated_at": now,
                "version": new_version,
            }
            if name is not None:
                updates["name"] = name
            if description is not None:
                updates["description"] = description
            if policy is not None:
                updates["policy"] = json.dumps(policy, sort_keys=True)
            if priority is not None:
                updates["priority"] = priority
            if metadata is not None:
                updates["metadata"] = json.dumps(metadata, sort_keys=True)

            set_clause = ", ".join(f"{k} = ?" for k in updates)
            values = list(updates.values()) + [preference_id]

            cur = self._conn.cursor()
            cur.execute(
                f"UPDATE human_preferences SET {set_clause} WHERE preference_id = ?",
                values,
            )
            self._conn.commit()

            # Return updated preference
            return self.require(preference_id)

    def delete(self, preference_id: str) -> bool:
        """Delete a preference by ID.

        Returns True if deleted, False if not found.
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "DELETE FROM human_preferences WHERE preference_id = ?",
                (preference_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(
        self,
        preference_id: str,
        new_state: str,
        reason: str = "",
    ) -> HumanPreference:
        """Apply a state transition to a preference. Caller must hold lock."""
        pref = self.require(preference_id)
        _validate_preference_transition(pref.state, new_state)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE human_preferences SET state = ?, updated_at = ? WHERE preference_id = ?",
            (new_state, now, preference_id),
        )
        self._conn.commit()

        pref.state = new_state
        pref.updated_at = now
        return pref

    def activate(self, preference_id: str, reason: str = "") -> HumanPreference:
        """Transition from 'draft' to 'active'."""
        with self._lock:
            return self._transition(preference_id, PreferenceState.ACTIVE.value, reason)

    def mark_reviewed(self, preference_id: str, reason: str = "") -> HumanPreference:
        """Transition from 'active' to 'reviewed'."""
        with self._lock:
            return self._transition(preference_id, PreferenceState.REVIEWED.value, reason)

    def supersede(
        self,
        preference_id: str,
        superseded_by: str,
        reason: str = "",
    ) -> HumanPreference:
        """Transition from 'active' or 'reviewed' to 'superseded'.

        Args:
            preference_id: The preference to supersede.
            superseded_by: The ID of the preference that supersedes this one.
            reason: Optional reason.

        Returns:
            The updated HumanPreference.
        """
        with self._lock:
            pref = self.require(preference_id)
            _validate_preference_transition(pref.state, PreferenceState.SUPERSEDED.value)

            now = _now_iso()
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE human_preferences
                   SET state = ?, superseded_by = ?, updated_at = ?
                   WHERE preference_id = ?""",
                (PreferenceState.SUPERSEDED.value, superseded_by, now, preference_id),
            )
            self._conn.commit()

            pref.state = PreferenceState.SUPERSEDED.value
            pref.superseded_by = superseded_by
            pref.updated_at = now
            return pref

    def revoke(self, preference_id: str, reason: str = "") -> HumanPreference:
        """Transition to 'revoked' from any non-terminal state."""
        with self._lock:
            return self._transition(preference_id, PreferenceState.REVOKED.value, reason)

    # ------------------------------------------------------------------
    # Reviews
    # ------------------------------------------------------------------

    def add_review(
        self,
        preference_id: str,
        reviewer_id: str,
        decision: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> PreferenceReview:
        """Add a review record for a preference.

        Args:
            preference_id: The preference ID.
            reviewer_id: The reviewer's identifier.
            decision: One of 'approved', 'denied', 'changes_requested'.
            reason: Optional reason for the decision.
            metadata: Optional metadata dict.

        Returns:
            The created PreferenceReview.

        Raises:
            PreferenceNotFoundError: If the preference is not found.
            ValueError: If decision is invalid.
        """
        valid_decisions = {"approved", "denied", "changes_requested"}
        if decision not in valid_decisions:
            raise ValueError(f"Decision must be one of {sorted(valid_decisions)}, got {decision!r}")

        self.require(preference_id)  # Ensure preference exists

        review = PreferenceReview(
            preference_id=preference_id,
            reviewer_id=reviewer_id,
            decision=decision,
            reason=reason,
            metadata=metadata or {},
        )

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO preference_reviews
                   (review_id, preference_id, reviewer_id, decision, reason, timestamp, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    review.review_id,
                    review.preference_id,
                    review.reviewer_id,
                    review.decision,
                    review.reason,
                    review.timestamp,
                    json.dumps(review.metadata, sort_keys=True),
                ),
            )
            self._conn.commit()

        return review

    def get_reviews(self, preference_id: str) -> list[PreferenceReview]:
        """Get all reviews for a preference, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM preference_reviews WHERE preference_id = ? ORDER BY timestamp ASC",
            (preference_id,),
        )
        return [self._row_to_review(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Listing / Querying
    # ------------------------------------------------------------------

    def list(
        self,
        domain: Optional[str] = None,
        state: Optional[str] = None,
        min_priority: Optional[int] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[HumanPreference]:
        """List preferences with optional filters.

        Results are ordered by priority descending, then created_at ascending.
        """
        query = "SELECT * FROM human_preferences WHERE 1=1"
        params: list[Any] = []

        if domain is not None:
            _validate_domain(domain)
            query += " AND domain = ?"
            params.append(domain)
        if state is not None:
            _validate_state(state)
            query += " AND state = ?"
            params.append(state)
        if min_priority is not None:
            query += " AND priority >= ?"
            params.append(min_priority)

        query += " ORDER BY priority DESC, created_at ASC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_preference(row) for row in cur.fetchall()]

    def list_active(
        self,
        domain: Optional[str] = None,
        min_priority: Optional[int] = None,
        limit: int = 100,
    ) -> list[HumanPreference]:
        """List active preferences (state = 'active' or 'reviewed')."""
        query = "SELECT * FROM human_preferences WHERE state IN ('active', 'reviewed')"
        params: list[Any] = []

        if domain is not None:
            _validate_domain(domain)
            query += " AND domain = ?"
            params.append(domain)
        if min_priority is not None:
            query += " AND priority >= ?"
            params.append(min_priority)

        query += " ORDER BY priority DESC, created_at ASC LIMIT ?"
        params.append(limit)

        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_preference(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Policy evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        domain: str,
        context: dict[str, Any],
    ) -> list[PreferenceEvaluation]:
        """Evaluate all active preferences for a domain against a context.

        Each preference's policy is evaluated against the context.
        A preference is considered to "allow" an action if its policy
        conditions are satisfied.

        Args:
            domain: The domain to evaluate preferences for.
            context: A dict with evaluation context (e.g., action, actor, target).

        Returns:
            A list of PreferenceEvaluation results, one per active preference.
        """
        _validate_domain(domain)
        active = self.list_active(domain=domain)
        evaluations: list[PreferenceEvaluation] = []

        for pref in active:
            allowed, reason = self._evaluate_policy(pref.policy, context)
            evaluations.append(PreferenceEvaluation(
                preference_id=pref.preference_id,
                preference_name=pref.name,
                domain=pref.domain,
                allowed=allowed,
                reason=reason,
                details={"policy": pref.policy, "context": context},
            ))

        return evaluations

    def _evaluate_policy(
        self,
        policy: dict[str, Any],
        context: dict[str, Any],
    ) -> tuple[bool, str]:
        """Evaluate a single policy dict against a context.

        Supports simple rule types:
        - "allow": always allows
        - "deny": always denies
        - "require_fields": requires specific fields in context
        - "deny_fields": denies if specific fields are present in context
        - "max_value": denies if a numeric field exceeds a threshold
        - "match_value": requires a field to match an expected value
        """
        rule_type = policy.get("type", "allow")

        if rule_type == "allow":
            return True, "Policy allows all actions"

        if rule_type == "deny":
            return False, "Policy denies all actions"

        if rule_type == "require_fields":
            required = policy.get("fields", [])
            missing = [f for f in required if f not in context]
            if missing:
                return False, f"Missing required fields: {missing}"
            return True, "All required fields present"

        if rule_type == "deny_fields":
            denied = policy.get("fields", [])
            present = [f for f in denied if f in context]
            if present:
                return False, f"Denied fields present: {present}"
            return True, "No denied fields present"

        if rule_type == "max_value":
            field = policy.get("field", "")
            max_val = policy.get("max", 0)
            actual = context.get(field, 0)
            if isinstance(actual, (int, float)) and actual > max_val:
                return False, f"Field '{field}' value {actual} exceeds max {max_val}"
            return True, f"Field '{field}' value {actual} within limit"

        if rule_type == "match_value":
            field = policy.get("field", "")
            expected = policy.get("value")
            actual = context.get(field)
            if actual != expected:
                return False, f"Field '{field}' = {actual!r} != expected {expected!r}"
            return True, f"Field '{field}' matches expected value"

        # Unknown rule type: allow by default
        return True, f"Unknown policy type '{rule_type}', allowing by default"

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Compute statistics about stored preferences."""
        cur = self._conn.cursor()

        # Total count
        cur.execute("SELECT COUNT(*) as cnt FROM human_preferences")
        total = cur.fetchone()["cnt"]

        # Counts by state
        cur.execute(
            "SELECT state, COUNT(*) as cnt FROM human_preferences GROUP BY state"
        )
        by_state: dict[str, int] = {}
        for row in cur.fetchall():
            by_state[row["state"]] = row["cnt"]

        # Counts by domain
        cur.execute(
            "SELECT domain, COUNT(*) as cnt FROM human_preferences GROUP BY domain"
        )
        by_domain: dict[str, int] = {}
        for row in cur.fetchall():
            by_domain[row["domain"]] = row["cnt"]

        # Counts by priority
        cur.execute(
            "SELECT priority, COUNT(*) as cnt FROM human_preferences GROUP BY priority"
        )
        by_priority: dict[str, int] = {}
        for row in cur.fetchall():
            by_priority[str(row["priority"])] = row["cnt"]

        return {
            "total": total,
            "by_state": by_state,
            "by_domain": by_domain,
            "by_priority": by_priority,
        }

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def preference_to_dict(self, pref: HumanPreference) -> dict[str, Any]:
        """Convert a HumanPreference to a JSON-compatible dict."""
        return asdict(pref)

    def preference_from_dict(self, data: dict[str, Any]) -> HumanPreference:
        """Create a HumanPreference from a dict."""
        return HumanPreference(
            preference_id=data.get("preference_id", ""),
            domain=data.get("domain", "general"),
            name=data.get("name", ""),
            description=data.get("description", ""),
            policy=data.get("policy", {}),
            state=data.get("state", PreferenceState.DRAFT.value),
            priority=data.get("priority", PreferencePriority.NORMAL.value),
            version=data.get("version", 1),
            created_by=data.get("created_by", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            superseded_by=data.get("superseded_by", ""),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
