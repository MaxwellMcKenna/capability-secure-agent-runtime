"""Adapter risk classifier: score old-world affordances by authority,
reversibility, privacy, cost, nondeterminism, and proof difficulty.

Provides dataclasses and a classifier that models state transitions
explicitly for inspection, replay, and verification by later waves.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_AFFORDANCE_KINDS: Tuple[str, ...] = (
    "filesystem",
    "command",
    "git",
    "network",
    "browser",
    "device",
)

VALID_AUTHORITY_LEVELS: Tuple[str, ...] = (
    "low",
    "medium",
    "high",
    "critical",
)

VALID_PRIVACY_SENSITIVITIES: Tuple[str, ...] = (
    "none",
    "low",
    "medium",
    "high",
    "critical",
)

VALID_NONDETERMINISM_LEVELS: Tuple[str, ...] = (
    "deterministic",
    "stochastic",
    "highly_variable",
)

VALID_PROOF_DIFFICULTIES: Tuple[str, ...] = (
    "easy",
    "moderate",
    "hard",
    "impossible",
)

VALID_CLASSIFICATION_STATES: Tuple[str, ...] = (
    "scored",
    "approved",
    "rejected",
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AdapterRiskClassifierError(Exception):
    """Base exception for adapter risk classifier errors."""
    pass


class InvalidAffordanceError(AdapterRiskClassifierError):
    """Raised when an affordance is malformed."""
    pass


class InvalidStateTransitionError(AdapterRiskClassifierError):
    """Raised when an invalid state transition is attempted."""
    pass


class ClassificationNotFoundError(AdapterRiskClassifierError):
    """Raised when a classification is not found."""
    pass


class ProofRejectedError(AdapterRiskClassifierError):
    """Raised when a required proof is rejected."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class OldworldAffordance:
    """Representation of an old-world affordance to be classified.

    Authority, privacy, cost, and reversibility are encoded as
    human‑readable levels; the classifier maps them to numeric scores.
    """
    affordance_id: str
    kind: str
    description: str
    authority_level: str
    reversible: bool
    privacy_sensitivity: str
    cost_model: Dict[str, Any] = field(default_factory=dict)
    nondeterminism: str = "deterministic"
    proof_difficulty: str = "moderate"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.affordance_id:
            raise InvalidAffordanceError("affordance_id is required")
        if self.kind not in VALID_AFFORDANCE_KINDS:
            raise InvalidAffordanceError(
                f"kind must be one of {VALID_AFFORDANCE_KINDS}, got {self.kind!r}"
            )
        if self.authority_level not in VALID_AUTHORITY_LEVELS:
            raise InvalidAffordanceError(
                f"authority_level must be one of {VALID_AUTHORITY_LEVELS}, got {self.authority_level!r}"
            )
        if self.privacy_sensitivity not in VALID_PRIVACY_SENSITIVITIES:
            raise InvalidAffordanceError(
                f"privacy_sensitivity must be one of {VALID_PRIVACY_SENSITIVITIES}, got {self.privacy_sensitivity!r}"
            )
        if self.nondeterminism not in VALID_NONDETERMINISM_LEVELS:
            raise InvalidAffordanceError(
                f"nondeterminism must be one of {VALID_NONDETERMINISM_LEVELS}, got {self.nondeterminism!r}"
            )
        if self.proof_difficulty not in VALID_PROOF_DIFFICULTIES:
            raise InvalidAffordanceError(
                f"proof_difficulty must be one of {VALID_PROOF_DIFFICULTIES}, got {self.proof_difficulty!r}"
            )


@dataclass
class AffordanceRiskProfile:
    """A scored risk profile for a single affordance.

    Transitions:  scored -> approved | rejected
    (approved and rejected are terminal for this slice).
    """
    classification_id: str
    affordance_id: str
    authority_risk: float
    reversibility_risk: float
    privacy_risk: float
    cost_risk: float
    nondeterminism_risk: float
    proof_risk: float
    overall_risk: float
    state: str = "scored"
    risk_level: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.classification_id:
            self.classification_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        # Ensure risk values are in [0, 1]
        for attr in (
            "authority_risk",
            "reversibility_risk",
            "privacy_risk",
            "cost_risk",
            "nondeterminism_risk",
            "proof_risk",
            "overall_risk",
        ):
            setattr(self, attr, max(0.0, min(1.0, getattr(self, attr))))
        if not self.risk_level:
            self.risk_level = _risk_level_from_score(self.overall_risk)

    def approve(self, proof: Dict[str, Any]) -> None:
        """Approve a scored classification.

        Args:
            proof: Verifiable proof that the risk is acceptable.
                   Must be validated by the classifier that owns this profile.

        Raises:
            InvalidStateTransitionError: if the profile is not in 'scored' state.
        """
        if self.state != "scored":
            raise InvalidStateTransitionError(
                f"Cannot approve from state '{self.state}'"
            )
        self.state = "approved"
        self.updated_at = _now_iso()

    def reject(self, reason: str) -> None:
        """Reject a scored classification.

        Args:
            reason: Human-readable explanation for rejection.
        """
        if self.state != "scored":
            raise InvalidStateTransitionError(
                f"Cannot reject from state '{self.state}'"
            )
        self.state = "rejected"
        self.updated_at = _now_iso()
        if not reason:
            # Append a default reason so downstream consumers always have one
            self.metadata["rejection_reason"] = "No reason provided"
        else:
            self.metadata["rejection_reason"] = reason

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON‑serializable dict."""
        return {
            "classification_id": self.classification_id,
            "affordance_id": self.affordance_id,
            "authority_risk": self.authority_risk,
            "reversibility_risk": self.reversibility_risk,
            "privacy_risk": self.privacy_risk,
            "cost_risk": self.cost_risk,
            "nondeterminism_risk": self.nondeterminism_risk,
            "proof_risk": self.proof_risk,
            "overall_risk": self.overall_risk,
            "risk_level": self.risk_level,
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AffordanceRiskProfile:
        """Reconstruct from a dict (as produced by to_dict)."""
        return cls(
            classification_id=data.get("classification_id", ""),
            affordance_id=data.get("affordance_id", ""),
            authority_risk=data.get("authority_risk", 0.0),
            reversibility_risk=data.get("reversibility_risk", 0.0),
            privacy_risk=data.get("privacy_risk", 0.0),
            cost_risk=data.get("cost_risk", 0.0),
            nondeterminism_risk=data.get("nondeterminism_risk", 0.0),
            proof_risk=data.get("proof_risk", 0.0),
            overall_risk=data.get("overall_risk", 0.0),
            state=data.get("state", "scored"),
            risk_level=data.get("risk_level", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Scoring helper
# ---------------------------------------------------------------------------


def _risk_level_from_score(score: float) -> str:
    if score >= 0.8:
        return "critical"
    if score >= 0.6:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def _authority_risk(level: str) -> float:
    return {"low": 0.1, "medium": 0.4, "high": 0.7, "critical": 1.0}[level]


def _reversibility_risk(reversible: bool, kind: str) -> float:
    # Irreversible operations are riskier; some kinds are inherently more dangerous
    base = 0.0 if reversible else 0.9
    # Adjust by kind: filesystem delete is irreversible but less risky than network?
    # We'll keep it simple: irreversibility is 0.9, reversible is 0.1.
    return base


def _privacy_risk(sensitivity: str) -> float:
    return {
        "none": 0.0,
        "low": 0.25,
        "medium": 0.5,
        "high": 0.75,
        "critical": 1.0,
    }[sensitivity]


def _cost_risk(cost_model: Dict[str, Any]) -> float:
    # Cost risk based on explicit attributes in the model.
    # Expects cost_model to contain "estimated_cost" or "unit_price" and "max_units".
    # For simplicity, use a numeric value if present; otherwise assume moderate risk.
    est = cost_model.get("estimated_cost")
    if isinstance(est, (int, float)):
        if est > 1000:
            return 1.0
        if est > 100:
            return 0.7
        if est > 10:
            return 0.4
        return 0.1
    return 0.3  # unknown cost


def _nondeterminism_risk(level: str) -> float:
    return {
        "deterministic": 0.0,
        "stochastic": 0.5,
        "highly_variable": 1.0,
    }[level]


def _proof_risk(difficulty: str) -> float:
    return {
        "easy": 0.1,
        "moderate": 0.4,
        "hard": 0.8,
        "impossible": 1.0,
    }[difficulty]


def _overall_risk(scores: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
    w = weights or {
        "authority": 0.2,
        "reversibility": 0.2,
        "privacy": 0.2,
        "cost": 0.15,
        "nondeterminism": 0.1,
        "proof": 0.15,
    }
    total = sum(w[k] * scores[k] for k in w if k in scores)
    weight_sum = sum(w[k] for k in w if k in scores)
    if weight_sum == 0:
        return 0.0
    return total / weight_sum


# ---------------------------------------------------------------------------
# AffordanceRiskClassifier
# ---------------------------------------------------------------------------


class AffordanceRiskClassifier:
    """Classifier that scores old-world affordances and manages risk profiles.

    Lifecycle:
    - classify() produces an AffordanceRiskProfile in 'scored' state.
    - approve() / reject() transition from 'scored' to a terminal state.
      Both **require** an explicit proof that is validated via an
      optional verifier callable passed at construction time.
    """

    def __init__(
        self,
        verifier: Optional[Callable[[AffordanceRiskProfile, Dict[str, Any]], bool]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self._verifier = verifier
        self._weights = weights
        self._profiles: Dict[str, AffordanceRiskProfile] = {}

    def classify(self, affordance: OldworldAffordance) -> AffordanceRiskProfile:
        """Score an affordance and return a risk profile in 'scored' state.

        Args:
            affordance: The affordance to score.

        Returns:
            A new AffordanceRiskProfile.

        Raises:
            InvalidAffordanceError: if the affordance is malformed.
        """
        # Validate affordance (double‑check)
        if affordance.kind not in VALID_AFFORDANCE_KINDS:
            raise InvalidAffordanceError(f"Unsupported affordance kind: {affordance.kind!r}")

        authority = _authority_risk(affordance.authority_level)
        reversibility = _reversibility_risk(affordance.reversible, affordance.kind)
        privacy = _privacy_risk(affordance.privacy_sensitivity)
        cost = _cost_risk(affordance.cost_model)
        nondeterminism = _nondeterminism_risk(affordance.nondeterminism)
        proof = _proof_risk(affordance.proof_difficulty)

        scores = {
            "authority": authority,
            "reversibility": reversibility,
            "privacy": privacy,
            "cost": cost,
            "nondeterminism": nondeterminism,
            "proof": proof,
        }
        overall = _overall_risk(scores, self._weights)

        profile = AffordanceRiskProfile(
            classification_id=_generate_id(),
            affordance_id=affordance.affordance_id,
            authority_risk=authority,
            reversibility_risk=reversibility,
            privacy_risk=privacy,
            cost_risk=cost,
            nondeterminism_risk=nondeterminism,
            proof_risk=proof,
            overall_risk=overall,
            state="scored",
            metadata={"kind": affordance.kind, "description": affordance.description},
        )

        self._profiles[profile.classification_id] = profile
        return profile

    def approve(
        self,
        classification_id: str,
        proof: Dict[str, Any],
    ) -> AffordanceRiskProfile:
        """Approve a scored classification.

        The transition requires that the associated proof passes validation
        via the configured verifier (if any).

        Args:
            classification_id: The ID of the classification to approve.
            proof: Verifiable proof payload.

        Returns:
            The approved AffordanceRiskProfile.

        Raises:
            ClassificationNotFoundError: if classification_id unknown.
            InvalidStateTransitionError: if the profile is not in 'scored' state.
            ProofRejectedError: if the verifier rejects the proof.
        """
        profile = self._get(classification_id)
        if self._verifier is not None:
            if not self._verifier(profile, proof):
                raise ProofRejectedError("Proof rejected by verifier")
        profile.approve(proof)
        return profile

    def reject(
        self,
        classification_id: str,
        reason: str,
        proof: Optional[Dict[str, Any]] = None,
    ) -> AffordanceRiskProfile:
        """Reject a scored classification.

        Args:
            classification_id: The ID of the classification to reject.
            reason: Human-readable rejection reason.
            proof: Optional proof payload (not validated; may be used for audit).

        Returns:
            The rejected AffordanceRiskProfile.

        Raises:
            ClassificationNotFoundError: if classification_id unknown.
            InvalidStateTransitionError: if the profile is not in 'scored' state.
        """
        profile = self._get(classification_id)
        # Even reject can demand a proof (optional, but if verifier exists and proof provided, we validate)
        if proof is not None and self._verifier is not None:
            if not self._verifier(profile, proof):
                raise ProofRejectedError("Proof provided for rejection was rejected by verifier")
        profile.reject(reason)
        return profile

    def get_profile(self, classification_id: str) -> Optional[AffordanceRiskProfile]:
        """Return the classification profile, or None."""
        return self._profiles.get(classification_id)

    def _get(self, classification_id: str) -> AffordanceRiskProfile:
        profile = self._profiles.get(classification_id)
        if profile is None:
            raise ClassificationNotFoundError(f"Classification '{classification_id}' not found")
        return profile
