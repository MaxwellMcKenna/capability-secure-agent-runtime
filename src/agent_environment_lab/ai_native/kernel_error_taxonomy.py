"""
Kernel error taxonomy: classify substrate failures into authority, policy, proof,
schema, route, resource, memory, instrument, and old-world adapter categories.

Each failure is represented as a KernelError with explicit state transitions
that later waves can inspect, replay, or verify. Where authority, money, side
effects, memory, or cross-peer communication appear, the error requires
explicit policy / capability / proof inputs.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# Valid error states and transitions
_VALID_STATES: Set[str] = {
    "raised",
    "caught",
    "handled",
    "escalated",
    "resolved",
}

_VALID_TRANSITIONS: Dict[str, Set[str]] = {
    "raised": {"caught", "escalated"},
    "caught": {"handled", "escalated"},
    "handled": {"resolved", "escalated"},
    "escalated": {"handled", "resolved"},
    "resolved": set(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class KernelErrorTaxonomyError(Exception):
    """Base exception for kernel error taxonomy errors."""
    pass


class InvalidStateTransitionError(KernelErrorTaxonomyError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, error_id: str, from_state: str, to_state: str) -> None:
        super().__init__(
            f"Invalid transition for error {error_id!r}: {from_state!r} -> {to_state!r}"
        )


class MissingRequiredProofError(KernelErrorTaxonomyError):
    """Raised when a required proof/capability/policy is missing."""

    def __init__(self, missing: str) -> None:
        super().__init__(f"Missing required input: {missing}")


class UnclassifiableError(KernelErrorTaxonomyError):
    """Raised when an error cannot be classified into any known category."""

    def __init__(self, orig: Exception) -> None:
        super().__init__(f"Cannot classify error: {repr(orig)}")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class KernelErrorCategory(str, Enum):
    AUTHORITY = "authority"
    POLICY = "policy"
    PROOF = "proof"
    SCHEMA = "schema"
    ROUTE = "route"
    RESOURCE = "resource"
    MEMORY = "memory"
    INSTRUMENT = "instrument"
    OLDWORLD_ADAPTER = "oldworld_adapter"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class KernelError:
    """A kernel-level failure with explicit category, state, and required proofs."""
    error_id: str
    category: KernelErrorCategory
    message: str
    source_module: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    capability_id: Optional[str] = None
    proof_id: Optional[str] = None
    policy_ref: Optional[str] = None
    authority_ref: Optional[str] = None
    state: str = "raised"
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        now = _now_iso()
        if not self.error_id:
            self.error_id = _generate_id()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now

        # Validate required fields per category
        if self.category == KernelErrorCategory.AUTHORITY and not self.capability_id:
            raise MissingRequiredProofError("capability_id")
        if self.category == KernelErrorCategory.PROOF and not self.proof_id:
            raise MissingRequiredProofError("proof_id")

    def transition_to(self, new_state: str) -> None:
        """Transition the error to a new state, recording the event."""
        if new_state not in _VALID_STATES:
            raise InvalidStateTransitionError(self.error_id, self.state, new_state)
        allowed = _VALID_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidStateTransitionError(self.error_id, self.state, new_state)
        self.state = new_state
        self.updated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        try:
            return json.dumps(self.to_dict(), default=str, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise KernelErrorTaxonomyError(f"Serialization failed: {exc}") from exc

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> KernelError:
        return cls(
            error_id=data.get("error_id", ""),
            category=KernelErrorCategory(data["category"]),
            message=data["message"],
            source_module=data.get("source_module", ""),
            details=data.get("details", {}),
            capability_id=data.get("capability_id"),
            proof_id=data.get("proof_id"),
            policy_ref=data.get("policy_ref"),
            authority_ref=data.get("authority_ref"),
            state=data.get("state", "raised"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    @classmethod
    def from_json(cls, json_str: str) -> KernelError:
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as exc:
            raise KernelErrorTaxonomyError(f"Invalid JSON: {exc}") from exc
        return cls.from_dict(data)


@dataclass
class KernelErrorEvent:
    """A recorded state transition for a KernelError."""
    event_id: str
    error_id: str
    from_state: str
    to_state: str
    reason: str
    created_at: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Classification logic
# ---------------------------------------------------------------------------


def _exception_type_to_category(exc: BaseException) -> Optional[KernelErrorCategory]:
    """Map well-known exception types to kernel error categories."""
    type_map = {
        # Authority / permission errors
        PermissionError: KernelErrorCategory.AUTHORITY,
        "PermissionError": KernelErrorCategory.AUTHORITY,
        # Policy violations (common names)
        "PolicyViolationError": KernelErrorCategory.POLICY,
        "ConstraintViolationError": KernelErrorCategory.POLICY,
        # Proof / verification errors
        "VerificationError": KernelErrorCategory.PROOF,
        "ProofError": KernelErrorCategory.PROOF,
        "SignatureError": KernelErrorCategory.PROOF,
        "AttestationError": KernelErrorCategory.PROOF,
        # Schema errors
        "SchemaError": KernelErrorCategory.SCHEMA,
        "ValidationError": KernelErrorCategory.SCHEMA,
        "SerializationError": KernelErrorCategory.SCHEMA,
        # Route / network errors
        ConnectionError: KernelErrorCategory.ROUTE,
        TimeoutError: KernelErrorCategory.ROUTE,
        "RoutingError": KernelErrorCategory.ROUTE,
        "ConnectionRefusedError": KernelErrorCategory.ROUTE,
        # Resource exhaustion
        MemoryError: KernelErrorCategory.RESOURCE,  # system memory
        "ResourceExhaustedError": KernelErrorCategory.RESOURCE,
        "AllocationError": KernelErrorCategory.RESOURCE,
        "BudgetExhaustedError": KernelErrorCategory.RESOURCE,
        # Memory (causal) – we differentiate by context later
        # Instrument errors
        "InstrumentError": KernelErrorCategory.INSTRUMENT,
        "InstrumentNotFoundError": KernelErrorCategory.INSTRUMENT,
        "InstrumentExecutionError": KernelErrorCategory.INSTRUMENT,
        # Old-world adapter
        "OldWorldError": KernelErrorCategory.OLDWORLD_ADAPTER,
        "FilesystemError": KernelErrorCategory.OLDWORLD_ADAPTER,
        "SandboxError": KernelErrorCategory.OLDWORLD_ADAPTER,
    }

    # Direct type match
    for cls, cat in type_map.items():
        if isinstance(cls, type) and isinstance(exc, cls):
            return cat
    # String-based class name match
    name = type(exc).__name__
    if name in type_map:
        return type_map[name]
    return None


def _string_heuristic_classify(message: str) -> KernelErrorCategory:
    """Heuristic classification from error message keywords."""
    lower = message.lower()
    # Authority-related keywords
    if any(kw in lower for kw in ("permission", "authority", "capability", "grant", "revok")):
        return KernelErrorCategory.AUTHORITY
    # Policy
    if any(kw in lower for kw in ("policy", "constraint", "deny", "forbidden")):
        return KernelErrorCategory.POLICY
    # Proof
    if any(kw in lower for kw in ("proof", "verify", "signature", "attest", "verifier")):
        return KernelErrorCategory.PROOF
    # Schema
    if any(kw in lower for kw in ("schema", "validation", "serial", "format")):
        return KernelErrorCategory.SCHEMA
    # Route
    if any(kw in lower for kw in ("route", "connect", "network", "timeout", "unreachable")):
        return KernelErrorCategory.ROUTE
    # Resource
    if any(kw in lower for kw in ("resource", "exhaust", "allocation", "budget", "quota")):
        return KernelErrorCategory.RESOURCE
    # Memory (causal/ledger)
    if any(kw in lower for kw in ("memory", "ledger", "causal", "recall")):
        return KernelErrorCategory.MEMORY
    # Instrument
    if any(kw in lower for kw in ("instrument", "forge", "promot", "rollback")):
        return KernelErrorCategory.INSTRUMENT
    # Old-world adapter
    if any(kw in lower for kw in ("filesystem", "git", "sandbox", "command", "old")):
        return KernelErrorCategory.OLDWORLD_ADAPTER
    return KernelErrorCategory.UNKNOWN


# ---------------------------------------------------------------------------
# Kernel error classifier
# ---------------------------------------------------------------------------


class KernelErrorTaxonomy:
    """
    Public interface for classifying substrate failures and managing error state.

    Classification is deterministic: first by exception type, then by message
    heuristics.  Context (capabilities, proofs, policy refs) may be attached
    when creating a full KernelError record.
    """

    @staticmethod
    def classify(
        exception: BaseException,
        context: Optional[Dict[str, Any]] = None,
    ) -> KernelErrorCategory:
        """Return the kernel error category for the given exception.

        Args:
            exception: The exception to classify.
            context: Optional contextual data (unused at this layer; exists for
                     future extensibility).

        Returns:
            A KernelErrorCategory.

        Raises:
            UnclassifiableError: If the exception cannot be classified.
        """
        cat = _exception_type_to_category(exception)
        if cat is not None:
            return cat
        # If no type match, try message heuristics
        msg = str(exception)
        if msg:
            return _string_heuristic_classify(msg)
        raise UnclassifiableError(exception)

    @staticmethod
    def to_kernel_error(
        exception: BaseException,
        category: Optional[KernelErrorCategory] = None,
        capability_id: Optional[str] = None,
        proof_id: Optional[str] = None,
        policy_ref: Optional[str] = None,
        authority_ref: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        source_module: str = "",
    ) -> KernelError:
        """Convert a standard exception into a structured KernelError.

        If *category* is not provided, it will be determined by :meth:`classify`.
        Required proofs/capabilities for the category are enforced by
        :class:`KernelError`.

        Args:
            exception: The originating exception.
            category: Optional explicit category (auto-classified if None).
            capability_id: Capability token relevant to the error.
            proof_id: Proof token relevant to the error.
            policy_ref: Policy reference.
            authority_ref: Authority reference.
            details: Additional machine-readable details.
            source_module: Module where the error originated.

        Returns:
            A fully populated KernelError.

        Raises:
            UnclassifiableError: If category cannot be determined and auto-
                classification fails.
        """
        if category is None:
            category = KernelErrorTaxonomy.classify(exception)

        return KernelError(
            error_id=_generate_id(),
            category=category,
            message=str(exception),
            source_module=source_module,
            details=details or {},
            capability_id=capability_id,
            proof_id=proof_id,
            policy_ref=policy_ref,
            authority_ref=authority_ref,
        )


# ---------------------------------------------------------------------------
# SQLite-backed error store with state transitions
# ---------------------------------------------------------------------------


class KernelErrorStore:
    """Persistent store for kernel errors and their state transitions."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS kernel_errors (
                error_id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                message TEXT NOT NULL,
                source_module TEXT NOT NULL DEFAULT '',
                details TEXT NOT NULL DEFAULT '{}',
                capability_id TEXT,
                proof_id TEXT,
                policy_ref TEXT,
                authority_ref TEXT,
                state TEXT NOT NULL DEFAULT 'raised',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS kernel_error_events (
                event_id TEXT PRIMARY KEY,
                error_id TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (error_id) REFERENCES kernel_errors(error_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_kernel_errors_category
            ON kernel_errors(category)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_kernel_errors_state
            ON kernel_errors(state)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_kernel_errors_capability
            ON kernel_errors(capability_id)
        """)
        self._conn.commit()

    def record(self, error: KernelError) -> KernelError:
        """Insert a new kernel error into the store."""
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO kernel_errors
               (error_id, category, message, source_module, details,
                capability_id, proof_id, policy_ref, authority_ref,
                state, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                error.error_id,
                error.category.value,
                error.message,
                error.source_module,
                json.dumps(error.details, default=str, sort_keys=True),
                error.capability_id,
                error.proof_id,
                error.policy_ref,
                error.authority_ref,
                error.state,
                error.created_at,
                error.updated_at,
            ),
        )
        self._conn.commit()
        return error

    def get(self, error_id: str) -> Optional[KernelError]:
        """Retrieve a kernel error by id."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM kernel_errors WHERE error_id = ?", (error_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_error(row)

    def require(self, error_id: str) -> KernelError:
        error = self.get(error_id)
        if error is None:
            raise KeyError(f"KernelError not found: {error_id!r}")
        return error

    def transition(
        self,
        error_id: str,
        new_state: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> KernelError:
        """Transition an error to a new state, recording the event."""
        error = self.require(error_id)
        old_state = error.state
        error.transition_to(new_state)
        now = _now_iso()

        cur = self._conn.cursor()
        cur.execute(
            "UPDATE kernel_errors SET state = ?, updated_at = ? WHERE error_id = ?",
            (new_state, now, error_id),
        )

        event = KernelErrorEvent(
            event_id=_generate_id(),
            error_id=error_id,
            from_state=old_state,
            to_state=new_state,
            reason=reason,
            created_at=now,
            metadata=metadata or {},
        )
        cur.execute(
            """INSERT INTO kernel_error_events
               (event_id, error_id, from_state, to_state, reason, created_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.error_id,
                event.from_state,
                event.to_state,
                event.reason,
                event.created_at,
                json.dumps(event.metadata, default=str, sort_keys=True),
            ),
        )
        self._conn.commit()
        return error

    def list_errors(
        self,
        category: Optional[KernelErrorCategory] = None,
        state: Optional[str] = None,
    ) -> List[KernelError]:
        """List errors with optional filters."""
        query = "SELECT * FROM kernel_errors"
        params: List[Any] = []
        conditions: List[str] = []
        if category is not None:
            conditions.append("category = ?")
            params.append(category.value)
        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_error(row) for row in cur.fetchall()]

    def error_events(self, error_id: str) -> List[KernelErrorEvent]:
        """Return all events for an error, ordered by creation time."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM kernel_error_events WHERE error_id = ? ORDER BY created_at ASC",
            (error_id,),
        )
        return [
            KernelErrorEvent(
                event_id=row["event_id"],
                error_id=row["error_id"],
                from_state=row["from_state"],
                to_state=row["to_state"],
                reason=row["reason"],
                created_at=row["created_at"],
                metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            )
            for row in cur.fetchall()
        ]

    def _row_to_error(self, row: sqlite3.Row) -> KernelError:
        return KernelError(
            error_id=row["error_id"],
            category=KernelErrorCategory(row["category"]),
            message=row["message"],
            source_module=row["source_module"],
            details=json.loads(row["details"]) if row["details"] else {},
            capability_id=row["capability_id"],
            proof_id=row["proof_id"],
            policy_ref=row["policy_ref"],
            authority_ref=row["authority_ref"],
            state=row["state"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------


__all__ = [
    "KernelErrorCategory",
    "KernelError",
    "KernelErrorEvent",
    "KernelErrorTaxonomy",
    "KernelErrorStore",
    "KernelErrorTaxonomyError",
    "InvalidStateTransitionError",
    "MissingRequiredProofError",
    "UnclassifiableError",
]
