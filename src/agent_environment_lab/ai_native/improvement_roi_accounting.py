"""
Improvement ROI Accounting: measure improvement value net of compute, proof cost,
failures, human attention, and rollback risk.

Provides a narrow module for computing the net return-on-investment of an
improvement (instrument promotion, evolution, etc.) with explicit state
transitions, authorization requirements, and persistence for later inspection.

Where authority, money, side effects, memory, or cross-peer communication appear,
explicit policy/capability/proof inputs are required via the ROIAuthorization
dataclass.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.object_ref import is_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

DEFAULT_FAILURE_RISK_WEIGHT = 1.0
DEFAULT_ROLLBACK_RISK_WEIGHT = 1.0


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ImprovementROIError(Exception):
    """Base exception for improvement ROI accounting errors."""
    pass


class AuthorizationDeniedError(ImprovementROIError):
    """Raised when required authorization is missing or insufficient."""
    def __init__(self, reason: str) -> None:
        super().__init__(f"Authorization denied: {reason}")


class InvalidStateTransitionError(ImprovementROIError):
    """Raised when an invalid state transition is attempted."""
    def __init__(self, current: str, target: str) -> None:
        super().__init__(f"Invalid state transition: {current} -> {target}")


class InvalidROIMeasurementError(ImprovementROIError):
    """Raised when a measurement contains invalid data."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ROIState(Enum):
    """Explicit lifecycle states for an ROI measurement."""
    PENDING = "pending"
    EVALUATING = "evaluating"
    APPROVED = "approved"
    REJECTED = "rejected"
    FAILED = "failed"


_VALID_TRANSITIONS: dict[ROIState, set[ROIState]] = {
    ROIState.PENDING: {ROIState.EVALUATING, ROIState.FAILED},
    ROIState.EVALUATING: {ROIState.APPROVED, ROIState.REJECTED, ROIState.FAILED},
    ROIState.APPROVED: set(),
    ROIState.REJECTED: set(),
    ROIState.FAILED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ROIAuthorization:
    """Explicit policy/capability/proof inputs required for ROI evaluation.

    All fields are required unless marked optional.  Where authority, money,
    side effects, memory, or cross-peer communication appear, the corresponding
    field must be provided (and validated as an ``ai://`` reference).
    """
    authority_ref: str = ""
    proof_ref: str = ""         # optional
    capability_ref: str = ""    # optional
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.authority_ref:
            raise ValueError("authority_ref is required")
        if not is_object_ref(self.authority_ref):
            raise ValueError(f"authority_ref is not a valid ai:// reference: {self.authority_ref!r}")
        if self.proof_ref and not is_object_ref(self.proof_ref):
            raise ValueError(f"proof_ref is not a valid ai:// reference: {self.proof_ref!r}")
        if self.capability_ref and not is_object_ref(self.capability_ref):
            raise ValueError(f"capability_ref is not a valid ai:// reference: {self.capability_ref!r}")


@dataclass
class ImprovementROIMeasurement:
    """A single improvement ROI measurement capturing costs and risks."""
    improvement_id: str = ""
    improvement_type: str = ""
    value_estimate: float = 0.0
    compute_cost: float = 0.0
    proof_cost: float = 0.0
    human_attention_cost: float = 0.0
    failure_risk: float = 0.0   # 0.0–1.0
    rollback_risk: float = 0.0  # 0.0–1.0
    net_roi: float = 0.0
    state: str = ROIState.PENDING.value
    authority_ref: str = ""
    proof_ref: str = ""
    capability_ref: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.improvement_id:
            self.improvement_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        # Clamp risks to 0-1
        self.failure_risk = max(0.0, min(1.0, self.failure_risk))
        self.rollback_risk = max(0.0, min(1.0, self.rollback_risk))

    def transition_to(self, new_state: ROIState) -> None:
        """Transition to a new state, raising if the move is invalid."""
        current = ROIState(self.state)
        if new_state not in _VALID_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(current.value, new_state.value)
        self.state = new_state.value
        self.updated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ImprovementROIMeasurement:
        return cls(
            improvement_id=data.get("improvement_id", ""),
            improvement_type=data.get("improvement_type", ""),
            value_estimate=float(data.get("value_estimate", 0.0)),
            compute_cost=float(data.get("compute_cost", 0.0)),
            proof_cost=float(data.get("proof_cost", 0.0)),
            human_attention_cost=float(data.get("human_attention_cost", 0.0)),
            failure_risk=float(data.get("failure_risk", 0.0)),
            rollback_risk=float(data.get("rollback_risk", 0.0)),
            net_roi=float(data.get("net_roi", 0.0)),
            state=data.get("state", ROIState.PENDING.value),
            authority_ref=data.get("authority_ref", ""),
            proof_ref=data.get("proof_ref", ""),
            capability_ref=data.get("capability_ref", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# ROI computation
# ---------------------------------------------------------------------------


def compute_net_roi(
    measurement: ImprovementROIMeasurement,
    *,
    failure_risk_weight: float = DEFAULT_FAILURE_RISK_WEIGHT,
    rollback_risk_weight: float = DEFAULT_ROLLBACK_RISK_WEIGHT,
) -> float:
    """Compute the net ROI for a measurement.

    net_roi = value_estimate
              - compute_cost - proof_cost - human_attention_cost
              - value_estimate * failure_risk * failure_risk_weight
              - value_estimate * rollback_risk * rollback_risk_weight

    All inputs are clamped so that net_roi is always a well-defined float.
    Returns the calculated net ROI (may be negative).
    """
    value = measurement.value_estimate or 0.0
    cost_basis = (
        (measurement.compute_cost or 0.0)
        + (measurement.proof_cost or 0.0)
        + (measurement.human_attention_cost or 0.0)
    )
    risk_penalty = (
        value * measurement.failure_risk * failure_risk_weight
        + value * measurement.rollback_risk * rollback_risk_weight
    )
    return value - cost_basis - risk_penalty


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class ImprovementROIEngine:
    """Evaluates improvement ROI measurements with explicit authorization.

    The engine computes net_roi, validates authorization, and can apply
    additional policy checks via an optional authority_provider callable.

    Typical usage::

        engine = ImprovementROIEngine(authority_provider=my_checker)
        measurement = engine.evaluate(measurement, authorization)
    """

    def __init__(
        self,
        authority_provider: Optional[callable] = None,  # type: ignore
    ) -> None:
        self._authority_provider = authority_provider

    def evaluate(
        self,
        measurement: ImprovementROIMeasurement,
        authorization: ROIAuthorization,
    ) -> ImprovementROIMeasurement:
        """Evaluate the ROI measurement and advance its state.

        Steps:
        1. Validate authorization (authority_ref required; proof_ref recommended
           if monetary side effects are present).
        2. Compute net_roi and store it on the measurement.
        3. Transition state to EVALUATING.
        4. If an authority_provider is configured, call it with the authorization
           and updated measurement; if it returns False, transition to FAILED
           and raise AuthorizationDeniedError.
        5. Transition to APPROVED (net_roi >= 0) or REJECTED otherwise.

        Returns the updated measurement.
        """
        if measurement.state != ROIState.PENDING.value:
            raise InvalidROIMeasurementError(
                f"Measurement must be PENDING, current state: {measurement.state}"
            )

        # Validate monetary/side-effect presence: if any cost is > 0, require
        # at least one of proof_ref or capability_ref (besides authority_ref)
        has_monetary = (
            measurement.compute_cost > 0
            or measurement.proof_cost > 0
            or measurement.human_attention_cost > 0
            or measurement.value_estimate != 0
        )
        if has_monetary and not authorization.proof_ref and not authorization.capability_ref:
            raise AuthorizationDeniedError(
                "proof_ref or capability_ref is required when costs are present"
            )
        if authorization.proof_ref and not is_object_ref(authorization.proof_ref):
            raise AuthorizationDeniedError("proof_ref is not a valid ai:// reference")
        if authorization.capability_ref and not is_object_ref(authorization.capability_ref):
            raise AuthorizationDeniedError("capability_ref is not a valid ai:// reference")

        # Set authorization fields on the measurement for audit
        measurement.authority_ref = authorization.authority_ref
        measurement.proof_ref = authorization.proof_ref
        measurement.capability_ref = authorization.capability_ref

        # Transition to EVALUATING
        measurement.transition_to(ROIState.EVALUATING)

        # External authority provider (optional gate)
        if self._authority_provider is not None:
            if not self._authority_provider(measurement, authorization):
                measurement.transition_to(ROIState.FAILED)
                raise AuthorizationDeniedError("external authority provider denied evaluation")

        # Compute net ROI
        measurement.net_roi = compute_net_roi(measurement)

        # Decide outcome
        if measurement.net_roi >= 0.0:
            measurement.transition_to(ROIState.APPROVED)
        else:
            measurement.transition_to(ROIState.REJECTED)

        return measurement


# ---------------------------------------------------------------------------
# Store (in-memory)
# ---------------------------------------------------------------------------


class ImprovementROIStore:
    """In-memory store for improvement ROI measurements."""

    def __init__(self) -> None:
        self._measurements: Dict[str, ImprovementROIMeasurement] = {}

    def save(self, measurement: ImprovementROIMeasurement) -> None:
        self._measurements[measurement.improvement_id] = measurement

    def get(self, improvement_id: str) -> ImprovementROIMeasurement:
        if improvement_id not in self._measurements:
            raise KeyError(f"ImprovementROIMeasurement '{improvement_id}' not found")
        return self._measurements[improvement_id]

    def list_all(self) -> List[ImprovementROIMeasurement]:
        return list(self._measurements.values())

    def list_by_state(self, state: str) -> List[ImprovementROIMeasurement]:
        return [m for m in self._measurements.values() if m.state == state]

    def remove(self, improvement_id: str) -> bool:
        if improvement_id in self._measurements:
            del self._measurements[improvement_id]
            return True
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
