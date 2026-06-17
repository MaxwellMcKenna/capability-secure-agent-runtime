"""
Proof and risk review model for the AI-native substrate.

Provides a unified review that combines proof status, verifier confidence,
risk assessment, and rollback planning. Supports state transitions:
PENDING -> IN_REVIEW -> APPROVED / REJECTED / ROLLED_BACK.

Integrates with Proof, VerifierMesh, RiskEngine, and CommitProtocol
for comprehensive review and rollback support.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    ScopeKind,
    aggregate_confidence,
    proofs_all_passed,
    proofs_any_failed,
    filter_proofs_by_scope,
    filter_proofs_by_state,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_REVIEW_STATES = frozenset({
    "pending",
    "in_review",
    "approved",
    "rejected",
    "rolled_back",
})

VALID_RISK_LEVELS = frozenset({
    "low",
    "medium",
    "high",
    "critical",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProofRiskReviewError(Exception):
    """Base exception for proof risk review errors."""
    pass


class InvalidStateTransitionError(ProofRiskReviewError):
    """Raised when an invalid state transition is attempted."""
    pass


class SerializationError(ProofRiskReviewError):
    """Raised when serialization/deserialization fails."""
    pass


class ReviewNotFoundError(ProofRiskReviewError):
    """Raised when a review is not found."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ReviewState(Enum):
    """Possible states of a proof risk review."""
    PENDING = "pending"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


class RiskLevel(Enum):
    """Risk levels for a review."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[ReviewState, set[ReviewState]] = {
    ReviewState.PENDING: {ReviewState.IN_REVIEW, ReviewState.REJECTED},
    ReviewState.IN_REVIEW: {ReviewState.APPROVED, ReviewState.REJECTED, ReviewState.ROLLED_BACK},
    ReviewState.APPROVED: {ReviewState.ROLLED_BACK},
    ReviewState.REJECTED: {ReviewState.IN_REVIEW, ReviewState.ROLLED_BACK},
    ReviewState.ROLLED_BACK: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class VerifierConfidence:
    """Confidence assessment from a single verifier."""
    verifier_id: str
    verifier_name: str
    passed: bool
    confidence: float  # 0.0 to 1.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskAssessment:
    """Risk assessment for a review."""
    overall_risk_level: str = RiskLevel.LOW.value
    overall_risk_score: float = 0.0  # 0.0 (low) to 1.0 (high)
    fraud_risk: float = 0.0
    non_delivery_risk: float = 0.0
    privacy_risk: float = 0.0
    latency_risk: float = 0.0
    cost_risk: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RollbackPlan:
    """Plan for rolling back a reviewed change."""
    steps: list[dict[str, Any]] = field(default_factory=list)
    estimated_duration_seconds: float = 0.0
    requires_human_approval: bool = False
    rollback_script: str = ""
    verification_steps: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProofRiskReview:
    """
    A unified review combining proof status, verifier confidence,
    risk assessment, and rollback planning.

    Supports state transitions: PENDING -> IN_REVIEW -> APPROVED / REJECTED / ROLLED_BACK.
    """
    review_id: str = ""
    intent_id: str = ""
    claim: str = ""
    state: str = ReviewState.PENDING.value
    proofs: list[dict[str, Any]] = field(default_factory=list)
    verifier_confidences: list[dict[str, Any]] = field(default_factory=list)
    risk_assessment: Optional[dict[str, Any]] = None
    rollback_plan: Optional[dict[str, Any]] = None
    reviewer: str = ""
    review_notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.review_id:
            self.review_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, new_state: ReviewState) -> None:
        current = ReviewState(self.state)
        if new_state not in _VALID_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition from {current.value} to {new_state.value}"
            )
        self.state = new_state.value
        self.updated_at = _now_iso()

    def start_review(self) -> None:
        """Transition from PENDING to IN_REVIEW."""
        self._transition(ReviewState.IN_REVIEW)

    def approve(self, reviewer: str = "", notes: str = "") -> None:
        """Transition from IN_REVIEW to APPROVED."""
        self._transition(ReviewState.APPROVED)
        if reviewer:
            self.reviewer = reviewer
        if notes:
            self.review_notes = notes

    def reject(self, reviewer: str = "", notes: str = "") -> None:
        """Transition from IN_REVIEW or PENDING to REJECTED."""
        self._transition(ReviewState.REJECTED)
        if reviewer:
            self.reviewer = reviewer
        if notes:
            self.review_notes = notes

    def rollback(self, reviewer: str = "", notes: str = "") -> None:
        """Transition from any non-ROLLED_BACK state to ROLLED_BACK."""
        self._transition(ReviewState.ROLLED_BACK)
        if reviewer:
            self.reviewer = reviewer
        if notes:
            self.review_notes = notes

    # ------------------------------------------------------------------
    # Proof management
    # ------------------------------------------------------------------

    def add_proof(self, proof: Proof) -> None:
        """Add a proof to the review."""
        self.proofs.append(proof.to_dict())
        self.updated_at = _now_iso()

    def add_verifier_confidence(self, vc: VerifierConfidence) -> None:
        """Add a verifier confidence assessment."""
        self.verifier_confidences.append(asdict(vc))
        self.updated_at = _now_iso()

    def set_risk_assessment(self, ra: RiskAssessment) -> None:
        """Set the risk assessment."""
        self.risk_assessment = asdict(ra)
        self.updated_at = _now_iso()

    def set_rollback_plan(self, rp: RollbackPlan) -> None:
        """Set the rollback plan."""
        self.rollback_plan = asdict(rp)
        self.updated_at = _now_iso()

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    @property
    def aggregate_confidence(self) -> float:
        """Compute aggregate confidence from proofs."""
        if not self.proofs:
            return 0.0
        proof_objects = [Proof.from_dict(p) for p in self.proofs]
        return aggregate_confidence(proof_objects)

    @property
    def all_proofs_passed(self) -> bool:
        """Check if all proofs are in PASSED state."""
        if not self.proofs:
            return False
        proof_objects = [Proof.from_dict(p) for p in self.proofs]
        return proofs_all_passed(proof_objects)

    @property
    def any_proof_failed(self) -> bool:
        """Check if any proof is in FAILED state."""
        if not self.proofs:
            return False
        proof_objects = [Proof.from_dict(p) for p in self.proofs]
        return proofs_any_failed(proof_objects)

    @property
    def average_verifier_confidence(self) -> float:
        """Compute average verifier confidence."""
        if not self.verifier_confidences:
            return 0.0
        total = sum(vc.get("confidence", 0.0) for vc in self.verifier_confidences)
        return total / len(self.verifier_confidences)

    @property
    def all_verifiers_passed(self) -> bool:
        """Check if all verifiers passed."""
        if not self.verifier_confidences:
            return False
        return all(vc.get("passed", False) for vc in self.verifier_confidences)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProofRiskReview:
        """Deserialize from a dict, filling missing fields with defaults."""
        return cls(
            review_id=data.get("review_id", ""),
            intent_id=data.get("intent_id", ""),
            claim=data.get("claim", ""),
            state=data.get("state", ReviewState.PENDING.value),
            proofs=data.get("proofs", []),
            verifier_confidences=data.get("verifier_confidences", []),
            risk_assessment=data.get("risk_assessment"),
            rollback_plan=data.get("rollback_plan"),
            reviewer=data.get("reviewer", ""),
            review_notes=data.get("review_notes", ""),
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
    def from_json(cls, json_str: str) -> ProofRiskReview:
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


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def create_review(
    intent_id: str,
    claim: str,
    proofs: Optional[list[Proof]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> ProofRiskReview:
    """Create a new proof risk review with the given intent and claim."""
    review = ProofRiskReview(
        intent_id=intent_id,
        claim=claim,
        metadata=metadata or {},
    )
    if proofs:
        for p in proofs:
            review.add_proof(p)
    return review


def compute_risk_level(score: float) -> str:
    """Convert a numeric risk score to a risk level string.

    Args:
        score: Risk score between 0.0 and 1.0.

    Returns:
        One of 'low', 'medium', 'high', 'critical'.
    """
    if score < 0.25:
        return RiskLevel.LOW.value
    elif score < 0.5:
        return RiskLevel.MEDIUM.value
    elif score < 0.75:
        return RiskLevel.HIGH.value
    else:
        return RiskLevel.CRITICAL.value


def default_rollback_plan(
    steps: Optional[list[str]] = None,
    estimated_duration: float = 60.0,
    requires_human: bool = False,
) -> RollbackPlan:
    """Create a default rollback plan with optional steps.

    Args:
        steps: Optional list of step descriptions.
        estimated_duration: Estimated duration in seconds.
        requires_human: Whether human approval is required.

    Returns:
        A RollbackPlan instance.
    """
    step_objects = []
    if steps:
        for i, step in enumerate(steps):
            step_objects.append({
                "step_number": i + 1,
                "description": step,
                "action": "manual" if requires_human else "automatic",
            })
    else:
        step_objects = [
            {"step_number": 1, "description": "Revert state to previous checkpoint", "action": "automatic"},
            {"step_number": 2, "description": "Notify affected parties", "action": "automatic"},
            {"step_number": 3, "description": "Log rollback event to causal ledger", "action": "automatic"},
        ]

    return RollbackPlan(
        steps=step_objects,
        estimated_duration_seconds=estimated_duration,
        requires_human_approval=requires_human,
        rollback_script="",
        verification_steps=[
            "Verify state matches pre-change snapshot",
            "Verify no orphaned resources",
            "Verify all affected intents are notified",
        ],
        details={},
    )


def default_risk_assessment(
    fraud_risk: float = 0.0,
    non_delivery_risk: float = 0.0,
    privacy_risk: float = 0.0,
    latency_risk: float = 0.0,
    cost_risk: float = 0.0,
    details: Optional[dict[str, Any]] = None,
) -> RiskAssessment:
    """Create a default risk assessment with given per-category scores.

    Args:
        fraud_risk: Fraud risk score (0.0 to 1.0).
        non_delivery_risk: Non-delivery risk score (0.0 to 1.0).
        privacy_risk: Privacy risk score (0.0 to 1.0).
        latency_risk: Latency risk score (0.0 to 1.0).
        cost_risk: Cost risk score (0.0 to 1.0).
        details: Optional additional details.

    Returns:
        A RiskAssessment instance.
    """
    scores = [fraud_risk, non_delivery_risk, privacy_risk, latency_risk, cost_risk]
    overall_score = sum(scores) / len(scores) if scores else 0.0
    overall_level = compute_risk_level(overall_score)

    return RiskAssessment(
        overall_risk_level=overall_level,
        overall_risk_score=round(overall_score, 4),
        fraud_risk=round(fraud_risk, 4),
        non_delivery_risk=round(non_delivery_risk, 4),
        privacy_risk=round(privacy_risk, 4),
        latency_risk=round(latency_risk, 4),
        cost_risk=round(cost_risk, 4),
        details=details or {},
    )


def review_summary(review: ProofRiskReview) -> dict[str, Any]:
    """Generate a summary dict for a proof risk review.

    Includes state, confidence, risk level, and rollback readiness.

    Args:
        review: The review to summarize.

    Returns:
        A dict with summary fields.
    """
    return {
        "review_id": review.review_id,
        "intent_id": review.intent_id,
        "claim": review.claim,
        "state": review.state,
        "aggregate_confidence": review.aggregate_confidence,
        "all_proofs_passed": review.all_proofs_passed,
        "any_proof_failed": review.any_proof_failed,
        "average_verifier_confidence": review.average_verifier_confidence,
        "all_verifiers_passed": review.all_verifiers_passed,
        "risk_level": review.risk_assessment.get("overall_risk_level", "unknown") if review.risk_assessment else "unknown",
        "risk_score": review.risk_assessment.get("overall_risk_score", 0.0) if review.risk_assessment else 0.0,
        "has_rollback_plan": review.rollback_plan is not None,
        "rollback_steps": len(review.rollback_plan.get("steps", [])) if review.rollback_plan else 0,
        "rollback_requires_human": review.rollback_plan.get("requires_human_approval", False) if review.rollback_plan else False,
        "reviewer": review.reviewer,
        "review_notes": review.review_notes,
        "created_at": review.created_at,
        "updated_at": review.updated_at,
    }


def can_commit(review: ProofRiskReview, max_risk_score: float = 0.7) -> tuple[bool, str]:
    """Check if a review allows committing based on state, proofs, and risk.

    Args:
        review: The review to check.
        max_risk_score: Maximum acceptable overall risk score.

    Returns:
        (allowed, reason) tuple.
    """
    if review.state != ReviewState.APPROVED.value:
        return (False, f"Review state is '{review.state}', must be 'approved'")

    if not review.all_proofs_passed:
        return (False, "Not all proofs have passed")

    if review.any_proof_failed:
        return (False, "Some proofs have failed")

    if review.risk_assessment:
        risk_score = review.risk_assessment.get("overall_risk_score", 0.0)
        if risk_score > max_risk_score:
            return (False, f"Risk score {risk_score:.2f} exceeds max {max_risk_score:.2f}")

    if not review.rollback_plan:
        return (False, "No rollback plan defined")

    return (True, "Review passed all checks")


# ---------------------------------------------------------------------------
# Review store (in-memory for now, can be backed by SQLite later)
# ---------------------------------------------------------------------------


class ProofRiskReviewStore:
    """
    In-memory store for ProofRiskReview objects.

    Provides CRUD operations and querying by state, intent_id, and reviewer.
    """

    def __init__(self) -> None:
        self._reviews: dict[str, ProofRiskReview] = {}

    def save(self, review: ProofRiskReview) -> None:
        """Save a review to the store."""
        self._reviews[review.review_id] = review

    def get(self, review_id: str) -> Optional[ProofRiskReview]:
        """Retrieve a review by ID."""
        return self._reviews.get(review_id)

    def require(self, review_id: str) -> ProofRiskReview:
        """Retrieve a review by ID, raising ReviewNotFoundError if not found."""
        review = self.get(review_id)
        if review is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found")
        return review

    def delete(self, review_id: str) -> bool:
        """Delete a review by ID. Returns True if deleted."""
        if review_id in self._reviews:
            del self._reviews[review_id]
            return True
        return False

    def list(
        self,
        state: Optional[str] = None,
        intent_id: Optional[str] = None,
        reviewer: Optional[str] = None,
    ) -> list[ProofRiskReview]:
        """List reviews, optionally filtered by state, intent_id, or reviewer."""
        results = list(self._reviews.values())
        if state is not None:
            results = [r for r in results if r.state == state]
        if intent_id is not None:
            results = [r for r in results if r.intent_id == intent_id]
        if reviewer is not None:
            results = [r for r in results if r.reviewer == reviewer]
        return sorted(results, key=lambda r: r.created_at, reverse=True)

    def all(self) -> list[ProofRiskReview]:
        """Return all reviews."""
        return list(self._reviews.values())

    def clear(self) -> None:
        """Clear all reviews."""
        self._reviews.clear()
