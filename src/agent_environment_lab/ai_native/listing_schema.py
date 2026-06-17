"""
Unified listing schema for agents, instruments, verifiers, compute, and human review.

Provides a normalized dataclass-based schema for all listing types in the
AI-native economy. Supports serialization, validation, and state transitions.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_LISTING_TYPES = frozenset({
    "agent",
    "instrument",
    "verifier",
    "compute",
    "human_review",
})

VALID_LISTING_STATES = frozenset({
    "draft",
    "active",
    "filled",
    "expired",
    "cancelled",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ListingSchemaError(Exception):
    """Base exception for listing schema errors."""
    pass


class InvalidListingTypeError(ListingSchemaError):
    """Raised when an invalid listing type is used."""

    def __init__(self, listing_type: str) -> None:
        self.listing_type = listing_type
        super().__init__(f"Invalid listing type: {listing_type!r}. Valid types: {sorted(VALID_LISTING_TYPES)}")


class InvalidListingStateError(ListingSchemaError):
    """Raised when an invalid listing state is used."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(f"Invalid listing state: {state!r}. Valid states: {sorted(VALID_LISTING_STATES)}")


class InvalidStateTransitionError(ListingSchemaError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Cannot transition from {current!r} to {target!r}")


class SerializationError(ListingSchemaError):
    """Raised when serialization/deserialization fails."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ListingType(Enum):
    AGENT = "agent"
    INSTRUMENT = "instrument"
    VERIFIER = "verifier"
    COMPUTE = "compute"
    HUMAN_REVIEW = "human_review"


class ListingState(Enum):
    DRAFT = "draft"
    ACTIVE = "active"
    FILLED = "filled"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_LISTING_TRANSITIONS: dict[ListingState, set[ListingState]] = {
    ListingState.DRAFT: {ListingState.ACTIVE, ListingState.CANCELLED},
    ListingState.ACTIVE: {ListingState.FILLED, ListingState.EXPIRED, ListingState.CANCELLED},
    ListingState.FILLED: set(),
    ListingState.EXPIRED: set(),
    ListingState.CANCELLED: set(),
}


# ---------------------------------------------------------------------------
# Type-specific payload schemas
# ---------------------------------------------------------------------------


@dataclass
class AgentListingPayload:
    """Payload for agent listings."""
    agent_id: str = ""
    capabilities: list[str] = field(default_factory=list)
    instruments: list[str] = field(default_factory=list)
    reputation_min: float = 0.0
    budget_max: float = 0.0
    policy_refs: list[str] = field(default_factory=list)


@dataclass
class InstrumentListingPayload:
    """Payload for instrument listings."""
    instrument_id: str = ""
    name: str = ""
    version: str = ""
    description: str = ""
    required_capabilities: list[str] = field(default_factory=list)
    verifier_ref: str = ""
    cost_model: str = ""
    risk: str = "low"


@dataclass
class VerifierListingPayload:
    """Payload for verifier listings."""
    verifier_id: str = ""
    name: str = ""
    verifier_type: str = "command"  # command, python_callable_name, static_check
    command: list[str] = field(default_factory=list)
    callable_name: str = ""
    check_data: str = ""


@dataclass
class ComputeListingPayload:
    """Payload for compute resource listings."""
    resource_type: str = ""  # cpu, gpu, memory, storage, model_api
    amount: float = 0.0
    unit: str = ""  # cores, hours, GB, tokens
    price_per_unit: float = 0.0
    currency: str = "FCT"
    constraints: dict[str, Any] = field(default_factory=dict)


@dataclass
class HumanReviewListingPayload:
    """Payload for human review listings."""
    review_type: str = ""  # code_review, content_moderation, dispute, approval
    description: str = ""
    required_expertise: list[str] = field(default_factory=list)
    estimated_duration_minutes: int = 0
    price: float = 0.0
    currency: str = "FCT"


# ---------------------------------------------------------------------------
# Unified Listing dataclass
# ---------------------------------------------------------------------------


@dataclass
class Listing:
    """A unified listing for agents, instruments, verifiers, compute, or human review."""
    listing_id: str = ""
    listing_type: str = ""
    seller_ref: str = ""
    title: str = ""
    description: str = ""
    price: float = 0.0
    currency: str = "FCT"
    state: str = ListingState.DRAFT.value
    payload: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.listing_id:
            self.listing_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.listing_type and self.listing_type not in VALID_LISTING_TYPES:
            raise InvalidListingTypeError(self.listing_type)
        if self.state and self.state not in VALID_LISTING_STATES:
            raise InvalidListingStateError(self.state)

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, new_state: ListingState) -> None:
        current = ListingState(self.state)
        if new_state not in _VALID_LISTING_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(current.value, new_state.value)
        self.state = new_state.value
        self.updated_at = _now_iso()

    def activate(self) -> None:
        """Transition from DRAFT to ACTIVE."""
        self._transition(ListingState.ACTIVE)

    def fill(self) -> None:
        """Transition from ACTIVE to FILLED."""
        self._transition(ListingState.FILLED)

    def expire(self) -> None:
        """Transition from ACTIVE to EXPIRED."""
        self._transition(ListingState.EXPIRED)

    def cancel(self) -> None:
        """Transition from DRAFT or ACTIVE to CANCELLED."""
        self._transition(ListingState.CANCELLED)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Listing:
        """Deserialize from a dict, filling missing fields with defaults."""
        return cls(
            listing_id=data.get("listing_id", ""),
            listing_type=data.get("listing_type", ""),
            seller_ref=data.get("seller_ref", ""),
            title=data.get("title", ""),
            description=data.get("description", ""),
            price=data.get("price", 0.0),
            currency=data.get("currency", "FCT"),
            state=data.get("state", ListingState.DRAFT.value),
            payload=data.get("payload", {}),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        try:
            return json.dumps(self.to_dict(), sort_keys=True, default=str)
        except (TypeError, ValueError) as e:
            raise SerializationError(f"Failed to serialize to JSON: {e}") from e

    @classmethod
    def from_json(cls, json_str: str) -> Listing:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise SerializationError(f"Failed to parse JSON: {e}") from e
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def create_agent_listing(
    seller_ref: str,
    title: str,
    description: str = "",
    price: float = 0.0,
    currency: str = "FCT",
    payload: Optional[AgentListingPayload] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Listing:
    """Create a new agent listing."""
    return Listing(
        listing_type=ListingType.AGENT.value,
        seller_ref=seller_ref,
        title=title,
        description=description,
        price=price,
        currency=currency,
        payload=asdict(payload) if payload else {},
        tags=tags or [],
        metadata=metadata or {},
    )


def create_instrument_listing(
    seller_ref: str,
    title: str,
    description: str = "",
    price: float = 0.0,
    currency: str = "FCT",
    payload: Optional[InstrumentListingPayload] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Listing:
    """Create a new instrument listing."""
    return Listing(
        listing_type=ListingType.INSTRUMENT.value,
        seller_ref=seller_ref,
        title=title,
        description=description,
        price=price,
        currency=currency,
        payload=asdict(payload) if payload else {},
        tags=tags or [],
        metadata=metadata or {},
    )


def create_verifier_listing(
    seller_ref: str,
    title: str,
    description: str = "",
    price: float = 0.0,
    currency: str = "FCT",
    payload: Optional[VerifierListingPayload] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Listing:
    """Create a new verifier listing."""
    return Listing(
        listing_type=ListingType.VERIFIER.value,
        seller_ref=seller_ref,
        title=title,
        description=description,
        price=price,
        currency=currency,
        payload=asdict(payload) if payload else {},
        tags=tags or [],
        metadata=metadata or {},
    )


def create_compute_listing(
    seller_ref: str,
    title: str,
    description: str = "",
    price: float = 0.0,
    currency: str = "FCT",
    payload: Optional[ComputeListingPayload] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Listing:
    """Create a new compute resource listing."""
    return Listing(
        listing_type=ListingType.COMPUTE.value,
        seller_ref=seller_ref,
        title=title,
        description=description,
        price=price,
        currency=currency,
        payload=asdict(payload) if payload else {},
        tags=tags or [],
        metadata=metadata or {},
    )


def create_human_review_listing(
    seller_ref: str,
    title: str,
    description: str = "",
    price: float = 0.0,
    currency: str = "FCT",
    payload: Optional[HumanReviewListingPayload] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Listing:
    """Create a new human review listing."""
    return Listing(
        listing_type=ListingType.HUMAN_REVIEW.value,
        seller_ref=seller_ref,
        title=title,
        description=description,
        price=price,
        currency=currency,
        payload=asdict(payload) if payload else {},
        tags=tags or [],
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def validate_listing_type(listing_type: str) -> None:
    """Validate that a listing type is one of the valid types.

    Raises InvalidListingTypeError if invalid.
    """
    if listing_type not in VALID_LISTING_TYPES:
        raise InvalidListingTypeError(listing_type)


def validate_listing_state(state: str) -> None:
    """Validate that a listing state is one of the valid states.

    Raises InvalidListingStateError if invalid.
    """
    if state not in VALID_LISTING_STATES:
        raise InvalidListingStateError(state)


def validate_listing(listing: Listing) -> None:
    """Validate a listing object.

    Checks:
    - listing_type is valid
    - state is valid
    - seller_ref is non-empty
    - title is non-empty
    - price is non-negative

    Raises ListingSchemaError on first failure.
    """
    if listing.listing_type not in VALID_LISTING_TYPES:
        raise InvalidListingTypeError(listing.listing_type)
    if listing.state not in VALID_LISTING_STATES:
        raise InvalidListingStateError(listing.state)
    if not listing.seller_ref:
        raise ListingSchemaError("seller_ref must be non-empty")
    if not listing.title:
        raise ListingSchemaError("title must be non-empty")
    if listing.price < 0:
        raise ListingSchemaError(f"price must be non-negative, got {listing.price}")
