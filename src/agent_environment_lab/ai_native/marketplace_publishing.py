"""
Marketplace Publishing: define how instruments, verifiers, and agents are published and reviewed.

Provides state machine transitions for publishing artifacts to the marketplace,
with explicit policy/capability/proof inputs for authority, money, side effects,
memory, or cross-peer communication.
"""

from __future__ import annotations

import json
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


class PublishingError(Exception):
    """Base exception for marketplace publishing errors."""
    pass


class InvalidStateTransitionError(PublishingError):
    """Raised when an invalid state transition is attempted."""
    pass


class InvalidArtifactError(PublishingError):
    """Raised when an artifact is invalid for publishing."""
    pass


class PolicyDeniedError(PublishingError):
    """Raised when a policy check denies the operation."""
    pass


class SerializationError(PublishingError):
    """Raised when serialization/deserialization fails."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ArtifactKind(Enum):
    """Kinds of artifacts that can be published."""
    INSTRUMENT = "instrument"
    VERIFIER = "verifier"
    AGENT = "agent"


class PublishState(Enum):
    """Possible states of a publishing lifecycle."""
    DRAFT = "draft"
    SUBMITTED = "submitted"
    UNDER_REVIEW = "under_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    PUBLISHED = "published"
    UNPUBLISHED = "unpublished"
    ARCHIVED = "archived"


class ReviewDecision(Enum):
    """Possible review decisions."""
    APPROVE = "approve"
    REJECT = "reject"
    REQUEST_CHANGES = "request_changes"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[PublishState, set[PublishState]] = {
    PublishState.DRAFT: {PublishState.SUBMITTED, PublishState.ARCHIVED},
    PublishState.SUBMITTED: {PublishState.UNDER_REVIEW, PublishState.DRAFT, PublishState.ARCHIVED},
    PublishState.UNDER_REVIEW: {PublishState.APPROVED, PublishState.REJECTED, PublishState.DRAFT},
    PublishState.APPROVED: {PublishState.PUBLISHED, PublishState.UNPUBLISHED, PublishState.ARCHIVED},
    PublishState.REJECTED: {PublishState.DRAFT, PublishState.ARCHIVED},
    PublishState.PUBLISHED: {PublishState.UNPUBLISHED, PublishState.ARCHIVED},
    PublishState.UNPUBLISHED: {PublishState.DRAFT, PublishState.PUBLISHED, PublishState.ARCHIVED},
    PublishState.ARCHIVED: set(),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ArtifactMetadata:
    """Metadata for a published artifact."""
    name: str = ""
    version: str = ""
    description: str = ""
    author_id: str = ""
    tags: list[str] = field(default_factory=list)
    external_url: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReviewRecord:
    """Record of a single review action."""
    review_id: str = ""
    reviewer_id: str = ""
    decision: str = ""  # ReviewDecision value
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.review_id:
            self.review_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class PolicyCheck:
    """Result of a policy check during publishing."""
    policy_name: str = ""
    passed: bool = False
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class PublishEvent:
    """An event in the publishing lifecycle."""
    event_id: str = ""
    event_type: str = ""
    actor_id: str = ""
    from_state: str = ""
    to_state: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()


# ---------------------------------------------------------------------------
# PublishingArtifact
# ---------------------------------------------------------------------------


@dataclass
class PublishingArtifact:
    """A publishable artifact with full lifecycle state."""
    artifact_id: str = ""
    kind: str = ""  # ArtifactKind value
    owner_id: str = ""
    state: str = PublishState.DRAFT.value
    metadata: ArtifactMetadata = field(default_factory=ArtifactMetadata)
    content_ref: str = ""  # ai:// reference to the actual artifact
    required_capabilities: list[str] = field(default_factory=list)
    verifier_refs: list[str] = field(default_factory=list)
    reviews: list[dict[str, Any]] = field(default_factory=list)
    policy_checks: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.artifact_id:
            self.artifact_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, new_state: PublishState, actor_id: str, metadata: Optional[dict[str, Any]] = None) -> None:
        current = PublishState(self.state)
        if new_state not in _VALID_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition from {current.value} to {new_state.value}"
            )
        from_state = self.state
        self.state = new_state.value
        self.updated_at = _now_iso()
        self._add_event(
            event_type="state_transition",
            actor_id=actor_id,
            from_state=from_state,
            to_state=self.state,
            metadata=metadata or {},
        )

    def submit(self, actor_id: str, policy_checks: Optional[list[PolicyCheck]] = None) -> None:
        """Transition from DRAFT to SUBMITTED."""
        if policy_checks:
            for pc in policy_checks:
                self.policy_checks.append(asdict(pc))
                if not pc.passed:
                    raise PolicyDeniedError(f"Policy check '{pc.policy_name}' failed: {pc.reason}")
        self._transition(PublishState.SUBMITTED, actor_id)

    def start_review(self, actor_id: str) -> None:
        """Transition from SUBMITTED to UNDER_REVIEW."""
        self._transition(PublishState.UNDER_REVIEW, actor_id)

    def approve(self, actor_id: str, review: ReviewRecord) -> None:
        """Transition from UNDER_REVIEW to APPROVED."""
        self.reviews.append(asdict(review))
        self._transition(PublishState.APPROVED, actor_id, {"review_id": review.review_id})

    def reject(self, actor_id: str, review: ReviewRecord) -> None:
        """Transition from UNDER_REVIEW to REJECTED."""
        self.reviews.append(asdict(review))
        self._transition(PublishState.REJECTED, actor_id, {"review_id": review.review_id})

    def publish(self, actor_id: str, capability_proof: Optional[dict[str, Any]] = None) -> None:
        """Transition from APPROVED to PUBLISHED.

        Requires explicit capability proof for authority/money/side-effect operations.
        """
        if capability_proof is None:
            raise PolicyDeniedError("Publishing requires explicit capability proof")
        self._transition(PublishState.PUBLISHED, actor_id, {"capability_proof": capability_proof})

    def unpublish(self, actor_id: str, reason: str = "") -> None:
        """Transition from PUBLISHED to UNPUBLISHED."""
        self._transition(PublishState.UNPUBLISHED, actor_id, {"reason": reason})

    def return_to_draft(self, actor_id: str, reason: str = "") -> None:
        """Transition from SUBMITTED, UNDER_REVIEW, REJECTED, or UNPUBLISHED back to DRAFT."""
        current = PublishState(self.state)
        if current not in (PublishState.SUBMITTED, PublishState.UNDER_REVIEW, PublishState.REJECTED, PublishState.UNPUBLISHED):
            raise InvalidStateTransitionError(
                f"Cannot return to draft from {current.value}"
            )
        self._transition(PublishState.DRAFT, actor_id, {"reason": reason})

    def archive(self, actor_id: str, reason: str = "") -> None:
        """Transition from any non-ARCHIVED state to ARCHIVED."""
        current = PublishState(self.state)
        if current == PublishState.ARCHIVED:
            raise InvalidStateTransitionError("Already archived")
        self._transition(PublishState.ARCHIVED, actor_id, {"reason": reason})

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _add_event(
        self,
        event_type: str,
        actor_id: str,
        from_state: str,
        to_state: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        event = PublishEvent(
            event_type=event_type,
            actor_id=actor_id,
            from_state=from_state,
            to_state=to_state,
            metadata=metadata or {},
        )
        self.events.append(asdict(event))

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PublishingArtifact:
        """Deserialize from a dict, filling missing fields with defaults."""
        meta_data = data.get("metadata", {})
        if isinstance(meta_data, dict):
            metadata = ArtifactMetadata(
                name=meta_data.get("name", ""),
                version=meta_data.get("version", ""),
                description=meta_data.get("description", ""),
                author_id=meta_data.get("author_id", ""),
                tags=meta_data.get("tags", []),
                external_url=meta_data.get("external_url", ""),
                extra=meta_data.get("extra", {}),
            )
        else:
            metadata = ArtifactMetadata()

        return cls(
            artifact_id=data.get("artifact_id", ""),
            kind=data.get("kind", ""),
            owner_id=data.get("owner_id", ""),
            state=data.get("state", PublishState.DRAFT.value),
            metadata=metadata,
            content_ref=data.get("content_ref", ""),
            required_capabilities=data.get("required_capabilities", []),
            verifier_refs=data.get("verifier_refs", []),
            reviews=data.get("reviews", []),
            policy_checks=data.get("policy_checks", []),
            events=data.get("events", []),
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
    def from_json(cls, json_str: str) -> PublishingArtifact:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise SerializationError(f"Failed to parse JSON: {e}") from e
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# MarketplacePublisher
# ---------------------------------------------------------------------------


class MarketplacePublisher:
    """
    Orchestrates the publishing lifecycle for instruments, verifiers, and agents.

    Provides methods to create, submit, review, publish, unpublish, and archive
    artifacts. All state transitions are recorded as events for later inspection,
    replay, or verification.
    """

    def __init__(self) -> None:
        self._artifacts: dict[str, PublishingArtifact] = {}

    def create_artifact(
        self,
        kind: str,
        owner_id: str,
        metadata: ArtifactMetadata,
        content_ref: str,
        required_capabilities: Optional[list[str]] = None,
        verifier_refs: Optional[list[str]] = None,
        artifact_id: Optional[str] = None,
    ) -> PublishingArtifact:
        """Create a new artifact in DRAFT state.

        Args:
            kind: ArtifactKind value ('instrument', 'verifier', 'agent').
            owner_id: The agent/principal that owns this artifact.
            metadata: Descriptive metadata.
            content_ref: ai:// reference to the actual artifact content.
            required_capabilities: Capabilities required to use this artifact.
            verifier_refs: References to verifiers that should check this artifact.
            artifact_id: Optional explicit artifact ID.

        Returns:
            The newly created PublishingArtifact in DRAFT state.

        Raises:
            InvalidArtifactError: If kind is invalid or content_ref is empty.
        """
        if kind not in {e.value for e in ArtifactKind}:
            raise InvalidArtifactError(f"Invalid artifact kind: {kind!r}. Must be one of: {[e.value for e in ArtifactKind]}")
        if not content_ref:
            raise InvalidArtifactError("content_ref must be non-empty")
        if artifact_id and artifact_id in self._artifacts:
            raise InvalidArtifactError(f"Artifact with id '{artifact_id}' already exists")

        artifact = PublishingArtifact(
            artifact_id=artifact_id or str(uuid.uuid4()),
            kind=kind,
            owner_id=owner_id,
            state=PublishState.DRAFT.value,
            metadata=metadata,
            content_ref=content_ref,
            required_capabilities=required_capabilities or [],
            verifier_refs=verifier_refs or [],
        )
        self._artifacts[artifact.artifact_id] = artifact
        return artifact

    def get_artifact(self, artifact_id: str) -> Optional[PublishingArtifact]:
        """Retrieve an artifact by ID."""
        return self._artifacts.get(artifact_id)

    def require_artifact(self, artifact_id: str) -> PublishingArtifact:
        """Retrieve an artifact by ID, raising KeyError if not found."""
        artifact = self.get_artifact(artifact_id)
        if artifact is None:
            raise KeyError(f"Artifact with id '{artifact_id}' not found")
        return artifact

    def list_artifacts(
        self,
        kind: Optional[str] = None,
        owner_id: Optional[str] = None,
        state: Optional[str] = None,
    ) -> list[PublishingArtifact]:
        """List artifacts, optionally filtered by kind, owner, or state."""
        result = list(self._artifacts.values())
        if kind is not None:
            result = [a for a in result if a.kind == kind]
        if owner_id is not None:
            result = [a for a in result if a.owner_id == owner_id]
        if state is not None:
            result = [a for a in result if a.state == state]
        return result

    def submit_artifact(
        self,
        artifact_id: str,
        actor_id: str,
        policy_checks: Optional[list[PolicyCheck]] = None,
    ) -> PublishingArtifact:
        """Submit an artifact for review (DRAFT -> SUBMITTED)."""
        artifact = self.require_artifact(artifact_id)
        artifact.submit(actor_id, policy_checks)
        return artifact

    def start_review(
        self,
        artifact_id: str,
        actor_id: str,
    ) -> PublishingArtifact:
        """Start review of a submitted artifact (SUBMITTED -> UNDER_REVIEW)."""
        artifact = self.require_artifact(artifact_id)
        artifact.start_review(actor_id)
        return artifact

    def review_artifact(
        self,
        artifact_id: str,
        reviewer_id: str,
        decision: str,
        reason: str = "",
        evidence: Optional[dict[str, Any]] = None,
    ) -> PublishingArtifact:
        """Review an artifact (UNDER_REVIEW -> APPROVED or REJECTED).

        Args:
            artifact_id: The artifact to review.
            reviewer_id: The agent performing the review.
            decision: ReviewDecision value ('approve', 'reject', 'request_changes').
            reason: Human-readable reason for the decision.
            evidence: Optional evidence supporting the decision.

        Returns:
            The updated artifact.

        Raises:
            InvalidArtifactError: If decision is invalid.
        """
        if decision not in {e.value for e in ReviewDecision}:
            raise InvalidArtifactError(f"Invalid review decision: {decision!r}")

        artifact = self.require_artifact(artifact_id)
        review = ReviewRecord(
            reviewer_id=reviewer_id,
            decision=decision,
            reason=reason,
            evidence=evidence or {},
        )

        if decision == ReviewDecision.APPROVE.value:
            artifact.approve(reviewer_id, review)
        elif decision == ReviewDecision.REJECT.value:
            artifact.reject(reviewer_id, review)
        elif decision == ReviewDecision.REQUEST_CHANGES.value:
            # request_changes returns to DRAFT
            artifact.return_to_draft(reviewer_id, reason)
            artifact.reviews.append(asdict(review))

        return artifact

    def publish_artifact(
        self,
        artifact_id: str,
        actor_id: str,
        capability_proof: dict[str, Any],
    ) -> PublishingArtifact:
        """Publish an approved artifact (APPROVED -> PUBLISHED).

        Requires explicit capability proof for authority/money/side-effect operations.
        """
        artifact = self.require_artifact(artifact_id)
        artifact.publish(actor_id, capability_proof)
        return artifact

    def unpublish_artifact(
        self,
        artifact_id: str,
        actor_id: str,
        reason: str = "",
    ) -> PublishingArtifact:
        """Unpublish a published artifact (PUBLISHED -> UNPUBLISHED)."""
        artifact = self.require_artifact(artifact_id)
        artifact.unpublish(actor_id, reason)
        return artifact

    def archive_artifact(
        self,
        artifact_id: str,
        actor_id: str,
        reason: str = "",
    ) -> PublishingArtifact:
        """Archive an artifact (any non-archived state -> ARCHIVED)."""
        artifact = self.require_artifact(artifact_id)
        artifact.archive(actor_id, reason)
        return artifact

    def get_events(self, artifact_id: str) -> list[dict[str, Any]]:
        """Get all events for an artifact."""
        artifact = self.require_artifact(artifact_id)
        return list(artifact.events)

    def get_reviews(self, artifact_id: str) -> list[dict[str, Any]]:
        """Get all reviews for an artifact."""
        artifact = self.require_artifact(artifact_id)
        return list(artifact.reviews)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def create_instrument_artifact(
    publisher: MarketplacePublisher,
    owner_id: str,
    name: str,
    version: str,
    description: str,
    content_ref: str,
    author_id: str = "",
    tags: Optional[list[str]] = None,
    required_capabilities: Optional[list[str]] = None,
    verifier_refs: Optional[list[str]] = None,
) -> PublishingArtifact:
    """Convenience function to create an instrument artifact."""
    metadata = ArtifactMetadata(
        name=name,
        version=version,
        description=description,
        author_id=author_id or owner_id,
        tags=tags or [],
    )
    return publisher.create_artifact(
        kind=ArtifactKind.INSTRUMENT.value,
        owner_id=owner_id,
        metadata=metadata,
        content_ref=content_ref,
        required_capabilities=required_capabilities,
        verifier_refs=verifier_refs,
    )


def create_verifier_artifact(
    publisher: MarketplacePublisher,
    owner_id: str,
    name: str,
    version: str,
    description: str,
    content_ref: str,
    author_id: str = "",
    tags: Optional[list[str]] = None,
) -> PublishingArtifact:
    """Convenience function to create a verifier artifact."""
    metadata = ArtifactMetadata(
        name=name,
        version=version,
        description=description,
        author_id=author_id or owner_id,
        tags=tags or [],
    )
    return publisher.create_artifact(
        kind=ArtifactKind.VERIFIER.value,
        owner_id=owner_id,
        metadata=metadata,
        content_ref=content_ref,
    )


def create_agent_artifact(
    publisher: MarketplacePublisher,
    owner_id: str,
    name: str,
    version: str,
    description: str,
    content_ref: str,
    author_id: str = "",
    tags: Optional[list[str]] = None,
    required_capabilities: Optional[list[str]] = None,
    verifier_refs: Optional[list[str]] = None,
) -> PublishingArtifact:
    """Convenience function to create an agent artifact."""
    metadata = ArtifactMetadata(
        name=name,
        version=version,
        description=description,
        author_id=author_id or owner_id,
        tags=tags or [],
    )
    return publisher.create_artifact(
        kind=ArtifactKind.AGENT.value,
        owner_id=owner_id,
        metadata=metadata,
        content_ref=content_ref,
        required_capabilities=required_capabilities,
        verifier_refs=verifier_refs,
    )


def full_publish_flow(
    publisher: MarketplacePublisher,
    artifact_id: str,
    owner_id: str,
    reviewer_id: str,
    capability_proof: dict[str, Any],
    policy_checks: Optional[list[PolicyCheck]] = None,
) -> PublishingArtifact:
    """Execute the full publish flow: submit -> review -> approve -> publish.

    This is a convenience function for testing and simple use cases.
    For production use, each step should be called individually with
    appropriate authority checks.

    Args:
        publisher: The MarketplacePublisher instance.
        artifact_id: The artifact to publish.
        owner_id: The owner/submitter.
        reviewer_id: The reviewer.
        capability_proof: Proof required for the publish step.
        policy_checks: Optional policy checks for submission.

    Returns:
        The published artifact.

    Raises:
        PublishingError: If any step fails.
    """
    publisher.submit_artifact(artifact_id, owner_id, policy_checks)
    publisher.start_review(artifact_id, reviewer_id)
    publisher.review_artifact(
        artifact_id,
        reviewer_id,
        ReviewDecision.APPROVE.value,
        reason="Approved via full_publish_flow",
    )
    publisher.publish_artifact(artifact_id, owner_id, capability_proof)
    return publisher.require_artifact(artifact_id)
