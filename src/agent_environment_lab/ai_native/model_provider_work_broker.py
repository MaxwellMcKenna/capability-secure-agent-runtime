"""
Model Provider Work Broker: route worker requests by budget, confidentiality,
risk, context size, expected proof, and model capability.

Provides a deterministic, state-machine-based broker that evaluates worker
requests against model provider capabilities and policy constraints, then
routes to the best matching provider. Supports explicit routing states that
can be inspected, replayed, or verified by later waves.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_MODEL_PROVIDERS = frozenset({
    "deepseek",
    "openai",
    "anthropic",
    "google",
    "local",
    "mock",
})

VALID_ROUTING_STATUSES = frozenset({
    "pending",
    "routing",
    "routed",
    "denied",
    "failed",
})

VALID_CONFIDENTIALITY_LEVELS = frozenset({
    "public",
    "internal",
    "confidential",
    "restricted",
})

VALID_RISK_LEVELS = frozenset({
    "low",
    "medium",
    "high",
    "critical",
})

DEFAULT_MAX_CONTEXT_TOKENS = 128000
DEFAULT_MAX_OUTPUT_TOKENS = 32000


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ModelProviderWorkBrokerError(Exception):
    """Base exception for ModelProviderWorkBroker errors."""
    pass


class UnknownModelProviderError(ModelProviderWorkBrokerError):
    """Raised when an unknown model provider is referenced."""

    def __init__(self, provider: str) -> None:
        self.provider = provider
        super().__init__(f"Unknown model provider: {provider!r}")


class InvalidConfidentialityLevelError(ModelProviderWorkBrokerError):
    """Raised when an invalid confidentiality level is used."""

    def __init__(self, level: str) -> None:
        self.level = level
        super().__init__(f"Invalid confidentiality level: {level!r}")


class InvalidRiskLevelError(ModelProviderWorkBrokerError):
    """Raised when an invalid risk level is used."""

    def __init__(self, level: str) -> None:
        self.level = level
        super().__init__(f"Invalid risk level: {level!r}")


class NoSuitableProviderError(ModelProviderWorkBrokerError):
    """Raised when no provider matches the request constraints."""

    def __init__(self, request_id: str, reason: str) -> None:
        self.request_id = request_id
        self.reason = reason
        super().__init__(f"No suitable provider for request '{request_id}': {reason}")


class RoutingNotFoundError(ModelProviderWorkBrokerError):
    """Raised when a routing record is not found."""

    def __init__(self, routing_id: str) -> None:
        self.routing_id = routing_id
        super().__init__(f"Routing not found: {routing_id!r}")


class InvalidStatusTransitionError(ModelProviderWorkBrokerError):
    """Raised when an invalid status transition is attempted."""

    def __init__(self, routing_id: str, from_status: str, to_status: str) -> None:
        self.routing_id = routing_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition routing '{routing_id}' from '{from_status}' to '{to_status}'"
        )


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RoutingState(Enum):
    """Possible states for a work routing request."""
    PENDING = "pending"
    ROUTING = "routing"
    ROUTED = "routed"
    DENIED = "denied"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ModelCapability:
    """Capabilities of a model provider."""
    provider: str
    model_name: str
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    supports_structured_output: bool = False
    supports_function_calling: bool = False
    supports_streaming: bool = False
    supports_vision: bool = False
    supports_audio: bool = False
    cost_per_1k_input_tokens: float = 0.0
    cost_per_1k_output_tokens: float = 0.0
    confidentiality_levels: tuple[str, ...] = ("public", "internal")
    risk_levels: tuple[str, ...] = ("low", "medium")
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkRequest:
    """A request to route work to a model provider."""
    request_id: str
    intent_id: str
    task_description: str
    estimated_context_tokens: int = 0
    estimated_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    required_capabilities: tuple[str, ...] = field(default_factory=tuple)
    confidentiality: str = "public"
    risk_level: str = "low"
    max_budget: float = float("inf")
    required_proof: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoutingRecord:
    """A record of a routing decision."""
    routing_id: str
    request_id: str
    intent_id: str
    provider: str
    model_name: str
    status: str  # pending, routing, routed, denied, failed
    reason: str = ""
    estimated_cost: float = 0.0
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoutingEvent:
    """A state transition event for a routing."""
    event_id: str
    routing_id: str
    request_id: str
    from_status: str
    to_status: str
    reason: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_confidentiality(level: str) -> None:
    if level not in VALID_CONFIDENTIALITY_LEVELS:
        raise InvalidConfidentialityLevelError(level)


def _validate_risk(level: str) -> None:
    if level not in VALID_RISK_LEVELS:
        raise InvalidRiskLevelError(level)


def _validate_provider(provider: str) -> None:
    if provider not in VALID_MODEL_PROVIDERS:
        raise UnknownModelProviderError(provider)


# ---------------------------------------------------------------------------
# Valid status transitions for routing
# ---------------------------------------------------------------------------

_VALID_ROUTING_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"routing", "denied"}),
    "routing": frozenset({"routed", "failed", "denied"}),
    "routed": frozenset(),  # terminal
    "denied": frozenset(),  # terminal
    "failed": frozenset({"routing"}),  # allow retry
}


def _validate_routing_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_ROUTING_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError("?", from_status, to_status)


# ---------------------------------------------------------------------------
# Default capability registry
# ---------------------------------------------------------------------------

_DEFAULT_CAPABILITIES: dict[str, list[ModelCapability]] = {
    "deepseek": [
        ModelCapability(
            provider="deepseek",
            model_name="deepseek-chat",
            max_context_tokens=128000,
            max_output_tokens=32000,
            supports_structured_output=True,
            supports_function_calling=True,
            supports_streaming=True,
            cost_per_1k_input_tokens=0.002,
            cost_per_1k_output_tokens=0.008,
            confidentiality_levels=("public", "internal", "confidential"),
            risk_levels=("low", "medium", "high"),
        ),
        ModelCapability(
            provider="deepseek",
            model_name="deepseek-reasoner",
            max_context_tokens=128000,
            max_output_tokens=32000,
            supports_structured_output=True,
            supports_function_calling=True,
            supports_streaming=True,
            cost_per_1k_input_tokens=0.004,
            cost_per_1k_output_tokens=0.016,
            confidentiality_levels=("public", "internal"),
            risk_levels=("low", "medium"),
        ),
    ],
    "openai": [
        ModelCapability(
            provider="openai",
            model_name="gpt-4o",
            max_context_tokens=128000,
            max_output_tokens=16384,
            supports_structured_output=True,
            supports_function_calling=True,
            supports_streaming=True,
            supports_vision=True,
            cost_per_1k_input_tokens=0.01,
            cost_per_1k_output_tokens=0.03,
            confidentiality_levels=("public", "internal", "confidential"),
            risk_levels=("low", "medium", "high"),
        ),
    ],
    "anthropic": [
        ModelCapability(
            provider="anthropic",
            model_name="claude-3-opus",
            max_context_tokens=200000,
            max_output_tokens=4096,
            supports_structured_output=True,
            supports_streaming=True,
            supports_vision=True,
            cost_per_1k_input_tokens=0.015,
            cost_per_1k_output_tokens=0.075,
            confidentiality_levels=("public", "internal", "confidential", "restricted"),
            risk_levels=("low", "medium", "high", "critical"),
        ),
    ],
    "google": [
        ModelCapability(
            provider="google",
            model_name="gemini-1.5-pro",
            max_context_tokens=1000000,
            max_output_tokens=8192,
            supports_structured_output=True,
            supports_function_calling=True,
            supports_streaming=True,
            supports_vision=True,
            supports_audio=True,
            cost_per_1k_input_tokens=0.005,
            cost_per_1k_output_tokens=0.015,
            confidentiality_levels=("public", "internal"),
            risk_levels=("low", "medium"),
        ),
    ],
    "local": [
        ModelCapability(
            provider="local",
            model_name="llama-3-8b",
            max_context_tokens=8192,
            max_output_tokens=2048,
            supports_structured_output=False,
            supports_function_calling=False,
            supports_streaming=True,
            cost_per_1k_input_tokens=0.001,
            cost_per_1k_output_tokens=0.002,
            confidentiality_levels=("public", "internal", "confidential", "restricted"),
            risk_levels=("low", "medium", "high", "critical"),
        ),
    ],
    "mock": [
        ModelCapability(
            provider="mock",
            model_name="mock-model",
            max_context_tokens=4096,
            max_output_tokens=1024,
            supports_structured_output=True,
            supports_function_calling=True,
            supports_streaming=True,
            cost_per_1k_input_tokens=0.001,
            cost_per_1k_output_tokens=0.002,
            confidentiality_levels=("public", "internal", "confidential", "restricted"),
            risk_levels=("low", "medium", "high", "critical"),
        ),
    ],
}


# ---------------------------------------------------------------------------
# ModelProviderWorkBroker
# ---------------------------------------------------------------------------


class ModelProviderWorkBroker:
    """
    Routes worker requests to model providers based on budget, confidentiality,
    risk, context size, expected proof, and model capability.

    Thread-safe. Uses SQLite for persistence of routing records and events.
    Supports explicit state transitions that can be inspected, replayed,
    or verified by later waves.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        capabilities: Optional[dict[str, list[ModelCapability]]] = None,
    ) -> None:
        self._db_path = db_path
        source_capabilities = capabilities if capabilities is not None else _DEFAULT_CAPABILITIES
        self._capabilities = {
            provider: list(provider_capabilities)
            for provider, provider_capabilities in source_capabilities.items()
        }
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS routing_records (
                routing_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model_name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                reason TEXT NOT NULL DEFAULT '',
                estimated_cost REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS routing_events (
                event_id TEXT PRIMARY KEY,
                routing_id TEXT NOT NULL,
                request_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (routing_id) REFERENCES routing_records(routing_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_routing_records_request_id
            ON routing_records(request_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_routing_records_intent_id
            ON routing_records(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_routing_records_status
            ON routing_records(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_routing_events_routing_id
            ON routing_events(routing_id)
        """)
        self._conn.commit()

    def _row_to_routing(self, row: sqlite3.Row) -> RoutingRecord:
        return RoutingRecord(
            routing_id=row["routing_id"],
            request_id=row["request_id"],
            intent_id=row["intent_id"],
            provider=row["provider"],
            model_name=row["model_name"],
            status=row["status"],
            reason=row["reason"],
            estimated_cost=row["estimated_cost"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> RoutingEvent:
        return RoutingEvent(
            event_id=row["event_id"],
            routing_id=row["routing_id"],
            request_id=row["request_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        routing_id: str,
        request_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> RoutingEvent:
        event = RoutingEvent(
            event_id=_generate_id(),
            routing_id=routing_id,
            request_id=request_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO routing_events
               (event_id, routing_id, request_id, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.routing_id,
                event.request_id,
                event.from_status,
                event.to_status,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # Capability management
    # ------------------------------------------------------------------

    def register_capability(self, capability: ModelCapability) -> None:
        """Register or update a model capability.

        Args:
            capability: The ModelCapability to register.
        """
        _validate_provider(capability.provider)
        with self._lock:
            if capability.provider not in self._capabilities:
                self._capabilities[capability.provider] = []
            # Replace existing entry with same model_name, or append
            existing = [
                i for i, c in enumerate(self._capabilities[capability.provider])
                if c.model_name == capability.model_name
            ]
            if existing:
                self._capabilities[capability.provider][existing[0]] = capability
            else:
                self._capabilities[capability.provider].append(capability)

    def get_capabilities(
        self,
        provider: Optional[str] = None,
    ) -> dict[str, list[ModelCapability]]:
        """Get registered capabilities, optionally filtered by provider.

        Args:
            provider: Optional provider name to filter by.

        Returns:
            A dict mapping provider names to lists of ModelCapability.
        """
        if provider is not None:
            _validate_provider(provider)
            return {provider: list(self._capabilities.get(provider, []))}
        return dict(self._capabilities)

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route(
        self,
        request: WorkRequest,
        metadata: Optional[dict[str, Any]] = None,
    ) -> RoutingRecord:
        """Route a work request to the best matching model provider.

        Evaluates all registered capabilities against the request constraints:
        - confidentiality level
        - risk level
        - context size
        - budget
        - required capabilities (structured output, function calling, etc.)
        - required proof

        Selects the cheapest matching provider. If no provider matches,
        raises NoSuitableProviderError.

        Args:
            request: The work request to route.
            metadata: Optional metadata for the routing record.

        Returns:
            A RoutingRecord with status 'routed' or 'denied'.

        Raises:
            InvalidConfidentialityLevelError: If confidentiality is invalid.
            InvalidRiskLevelError: If risk level is invalid.
            NoSuitableProviderError: If no provider matches.
        """
        _validate_confidentiality(request.confidentiality)
        _validate_risk(request.risk_level)

        with self._lock:
            # Collect all matching capabilities
            candidates: list[tuple[ModelCapability, float]] = []

            for provider, caps in self._capabilities.items():
                for cap in caps:
                    # Check confidentiality
                    if request.confidentiality not in cap.confidentiality_levels:
                        continue

                    # Check risk level
                    if request.risk_level not in cap.risk_levels:
                        continue

                    # Check context size
                    if request.estimated_context_tokens > cap.max_context_tokens:
                        continue

                    # Check output tokens
                    if request.estimated_output_tokens > cap.max_output_tokens:
                        continue

                    # Check required capabilities
                    if "structured_output" in request.required_capabilities and not cap.supports_structured_output:
                        continue
                    if "function_calling" in request.required_capabilities and not cap.supports_function_calling:
                        continue
                    if "streaming" in request.required_capabilities and not cap.supports_streaming:
                        continue
                    if "vision" in request.required_capabilities and not cap.supports_vision:
                        continue
                    if "audio" in request.required_capabilities and not cap.supports_audio:
                        continue

                    # Check budget
                    estimated_cost = self._estimate_cost(request, cap)
                    if estimated_cost > request.max_budget:
                        continue

                    # Check proof requirement: if proof is required, prefer providers
                    # that support structured output (for verifiable responses)
                    if request.required_proof and not cap.supports_structured_output:
                        continue

                    candidates.append((cap, estimated_cost))

            if not candidates:
                # Create a denied routing record
                routing_id = _generate_id()
                now = _now_iso()
                routing = RoutingRecord(
                    routing_id=routing_id,
                    request_id=request.request_id,
                    intent_id=request.intent_id,
                    provider="",
                    model_name="",
                    status="denied",
                    reason="No suitable provider found matching all constraints",
                    estimated_cost=0.0,
                    created_at=now,
                    updated_at=now,
                    metadata=metadata or {},
                )
                cur = self._conn.cursor()
                cur.execute(
                    """INSERT INTO routing_records
                       (routing_id, request_id, intent_id, provider, model_name,
                        status, reason, estimated_cost, created_at, updated_at, metadata)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        routing.routing_id,
                        routing.request_id,
                        routing.intent_id,
                        routing.provider,
                        routing.model_name,
                        routing.status,
                        routing.reason,
                        routing.estimated_cost,
                        routing.created_at,
                        routing.updated_at,
                        json.dumps(routing.metadata, sort_keys=True),
                    ),
                )
                self._conn.commit()
                self._record_event(
                    routing_id=routing.routing_id,
                    request_id=request.request_id,
                    from_status="",
                    to_status="denied",
                    reason=routing.reason,
                    metadata=metadata,
                )
                raise NoSuitableProviderError(request.request_id, routing.reason)

            # Sort by estimated cost ascending, then by provider name for determinism
            candidates.sort(key=lambda x: (x[1], x[0].provider, x[0].model_name))
            best_cap, best_cost = candidates[0]

            # Create routing record
            routing_id = _generate_id()
            now = _now_iso()
            routing = RoutingRecord(
                routing_id=routing_id,
                request_id=request.request_id,
                intent_id=request.intent_id,
                provider=best_cap.provider,
                model_name=best_cap.model_name,
                status="routed",
                reason=f"Selected {best_cap.provider}/{best_cap.model_name} with estimated cost {best_cost:.6f}",
                estimated_cost=best_cost,
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO routing_records
                   (routing_id, request_id, intent_id, provider, model_name,
                    status, reason, estimated_cost, created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    routing.routing_id,
                    routing.request_id,
                    routing.intent_id,
                    routing.provider,
                    routing.model_name,
                    routing.status,
                    routing.reason,
                    routing.estimated_cost,
                    routing.created_at,
                    routing.updated_at,
                    json.dumps(routing.metadata, sort_keys=True),
                ),
            )
            self._conn.commit()

            self._record_event(
                routing_id=routing.routing_id,
                request_id=request.request_id,
                from_status="",
                to_status="routed",
                reason=routing.reason,
                metadata=metadata,
            )

            return routing

    def _estimate_cost(
        self,
        request: WorkRequest,
        capability: ModelCapability,
    ) -> float:
        """Estimate the cost of a work request against a capability.

        Uses the capability's cost per 1k tokens and the request's estimated
        token counts.
        """
        input_cost = (request.estimated_context_tokens / 1000.0) * capability.cost_per_1k_input_tokens
        output_cost = (request.estimated_output_tokens / 1000.0) * capability.cost_per_1k_output_tokens
        return round(input_cost + output_cost, 6)

    # ------------------------------------------------------------------
    # Routing record management
    # ------------------------------------------------------------------

    def get_routing(self, routing_id: str) -> Optional[RoutingRecord]:
        """Retrieve a routing record by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM routing_records WHERE routing_id = ?",
            (routing_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_routing(row)

    def require_routing(self, routing_id: str) -> RoutingRecord:
        """Retrieve a routing record or raise RoutingNotFoundError."""
        routing = self.get_routing(routing_id)
        if routing is None:
            raise RoutingNotFoundError(routing_id)
        return routing

    def list_routings(
        self,
        request_id: Optional[str] = None,
        intent_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[RoutingRecord]:
        """List routing records with optional filters."""
        query = "SELECT * FROM routing_records WHERE 1=1"
        params: list[Any] = []
        if request_id is not None:
            query += " AND request_id = ?"
            params.append(request_id)
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_routing(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def _set_status(
        self,
        routing_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> RoutingRecord:
        """Internal: set status and record event. Caller must hold lock."""
        routing = self.require_routing(routing_id)
        _validate_routing_transition(routing.status, new_status)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE routing_records SET status = ?, updated_at = ? WHERE routing_id = ?",
            (new_status, now, routing_id),
        )
        self._conn.commit()

        self._record_event(
            routing_id=routing_id,
            request_id=routing.request_id,
            from_status=routing.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        routing.status = new_status
        routing.updated_at = now
        return routing

    def mark_routing(self, routing_id: str, reason: str = "") -> RoutingRecord:
        """Transition from 'pending' to 'routing'."""
        with self._lock:
            return self._set_status(routing_id, "routing", reason=reason)

    def mark_routed(self, routing_id: str, reason: str = "") -> RoutingRecord:
        """Transition from 'routing' to 'routed'."""
        with self._lock:
            return self._set_status(routing_id, "routed", reason=reason)

    def mark_denied(self, routing_id: str, reason: str = "") -> RoutingRecord:
        """Transition to 'denied' from any non-terminal state."""
        with self._lock:
            return self._set_status(routing_id, "denied", reason=reason)

    def mark_failed(self, routing_id: str, reason: str = "") -> RoutingRecord:
        """Transition from 'routing' to 'failed'."""
        with self._lock:
            return self._set_status(routing_id, "failed", reason=reason)

    def retry(self, routing_id: str, reason: str = "") -> RoutingRecord:
        """Retry a failed routing (from 'failed' to 'routing')."""
        with self._lock:
            return self._set_status(routing_id, "routing", reason=reason)

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def events(
        self,
        routing_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> list[RoutingEvent]:
        """Get routing events, optionally filtered."""
        query = "SELECT * FROM routing_events WHERE 1=1"
        params: list[Any] = []
        if routing_id is not None:
            query += " AND routing_id = ?"
            params.append(routing_id)
        if request_id is not None:
            query += " AND request_id = ?"
            params.append(request_id)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[RoutingEvent]:
        """Get all routing events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM routing_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
