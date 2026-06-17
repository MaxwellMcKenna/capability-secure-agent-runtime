"""
Compatibility Bridge Planner: Plan bridges between protocol versions or
partial implementations with explicit risk and migration paths.

Models state transitions explicitly for bridge plans (DRAFT → REVIEW →
APPROVED / REJECTED). All state-changing operations require explicit
PolicyInput with appropriate capabilities.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, List, Optional, Set

from agent_environment_lab.ai_native.reference_adapter_interface import (
    AuthorizationError,
    InvalidStateTransitionError,
    PolicyInput,
    PolicyRequiredError,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALLOWED_STATUSES = frozenset({"DRAFT", "REVIEW", "APPROVED", "REJECTED"})

# Capabilities needed for specific operations
CAP_PLAN_BRIDGE = "compatibility_bridge_planning"
CAP_SUBMIT_FOR_REVIEW = "compatibility_bridge_submit"
CAP_APPROVE = "compatibility_bridge_approve"
CAP_REJECT = "compatibility_bridge_reject"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BridgePlannerError(Exception):
    """Base exception for bridge planner errors."""
    pass


class InvalidBridgeStatusError(BridgePlannerError):
    """Raised when an invalid status is used."""
    pass


class BridgeStateError(InvalidStateTransitionError, BridgePlannerError):
    """Raised when an invalid state transition is attempted."""
    pass


# ---------------------------------------------------------------------------
# ProtocolSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProtocolSpec:
    """Specification of a protocol implementation or version."""
    protocol_name: str
    version: str
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    required_verifiers: frozenset[str] = field(default_factory=frozenset)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_name": self.protocol_name,
            "version": self.version,
            "required_capabilities": sorted(self.required_capabilities),
            "required_verifiers": sorted(self.required_verifiers),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProtocolSpec:
        return cls(
            protocol_name=data["protocol_name"],
            version=data["version"],
            required_capabilities=frozenset(data.get("required_capabilities", [])),
            required_verifiers=frozenset(data.get("required_verifiers", [])),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# BridgePlan
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class BridgePlan:
    """A plan to bridge two protocol versions/implementations.

    State transitions:
      DRAFT → REVIEW  (submit_for_review)
      REVIEW → APPROVED  (approve)
      REVIEW → REJECTED  (reject)
    """
    plan_id: str
    source: ProtocolSpec
    target: ProtocolSpec
    status: str = "DRAFT"
    risk_score: float = 0.0
    risk_reasons: List[str] = field(default_factory=list)
    migration_steps: List[str] = field(default_factory=list)
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    required_verifiers: frozenset[str] = field(default_factory=frozenset)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if self.status not in ALLOWED_STATUSES:
            raise InvalidBridgeStatusError(self.status)

    def submit_for_review(self, policy: PolicyInput) -> None:
        """Transition from DRAFT to REVIEW.

        Requires policy with capability ``compatibility_bridge_submit``.
        """
        _require_policy(policy)
        _require_capability(policy, CAP_SUBMIT_FOR_REVIEW)
        if self.status != "DRAFT":
            raise BridgeStateError(
                f"Cannot submit for review from status '{self.status}'"
            )
        self.status = "REVIEW"
        self.updated_at = _now_iso()

    def approve(self, policy: PolicyInput) -> None:
        """Transition from REVIEW to APPROVED.

        Requires policy with capability ``compatibility_bridge_approve``.
        """
        _require_policy(policy)
        _require_capability(policy, CAP_APPROVE)
        if self.status != "REVIEW":
            raise BridgeStateError(
                f"Cannot approve from status '{self.status}'"
            )
        self.status = "APPROVED"
        self.updated_at = _now_iso()

    def reject(self, policy: PolicyInput) -> None:
        """Transition from REVIEW to REJECTED.

        Requires policy with capability ``compatibility_bridge_reject``.
        """
        _require_policy(policy)
        _require_capability(policy, CAP_REJECT)
        if self.status != "REVIEW":
            raise BridgeStateError(
                f"Cannot reject from status '{self.status}'"
            )
        self.status = "REJECTED"
        self.updated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "plan_id": self.plan_id,
            "source": self.source.to_dict(),
            "target": self.target.to_dict(),
            "status": self.status,
            "risk_score": self.risk_score,
            "risk_reasons": self.risk_reasons,
            "migration_steps": self.migration_steps,
            "required_capabilities": sorted(self.required_capabilities),
            "required_verifiers": sorted(self.required_verifiers),
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BridgePlan:
        plan = cls(
            plan_id=data["plan_id"],
            source=ProtocolSpec.from_dict(data["source"]),
            target=ProtocolSpec.from_dict(data["target"]),
            status=data["status"],
            risk_score=data.get("risk_score", 0.0),
            risk_reasons=data.get("risk_reasons", []),
            migration_steps=data.get("migration_steps", []),
            required_capabilities=frozenset(
                data.get("required_capabilities", [])
            ),
            required_verifiers=frozenset(
                data.get("required_verifiers", [])
            ),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )
        return plan


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_policy(policy: PolicyInput) -> None:
    if policy is None:
        raise PolicyRequiredError("PolicyInput is required")


def _require_capability(policy: PolicyInput, capability: str) -> None:
    if capability not in policy.capabilities:
        raise AuthorizationError(
            f"Missing required capability '{capability}'"
        )


# ---------------------------------------------------------------------------
# Risk computation
# ---------------------------------------------------------------------------


def _compute_risk(source: ProtocolSpec, target: ProtocolSpec) -> tuple[float, list[str]]:
    """Compute a risk score (0.0–1.0) and reasons list.

    Factors:
      - version mismatch (major, minor)
      - missing capabilities in target compared to source
      - missing verifiers
    """
    reasons: list[str] = []
    score = 0.0

    # Version difference
    try:
        src_parts = [int(x) for x in source.version.split(".")]
        tgt_parts = [int(x) for x in target.version.split(".")]
        if len(src_parts) >= 2 and len(tgt_parts) >= 2:
            src_major, src_minor = src_parts[0], src_parts[1]
            tgt_major, tgt_minor = tgt_parts[0], tgt_parts[1]
            if tgt_major < src_major:
                score += 0.4
                reasons.append(
                    f"Target major version {tgt_major} < source major version {src_major}"
                )
            elif tgt_major > src_major:
                score += 0.5
                reasons.append(
                    f"Target major version {tgt_major} > source major version {src_major} (breaking change)"
                )
            if tgt_minor != src_minor and score < 1.0:
                extra = 0.2 if abs(tgt_minor - src_minor) > 1 else 0.1
                score += extra
                reasons.append(
                    f"Minor version difference: source {source.version}, target {target.version}"
                )
    except (ValueError, IndexError):
        reasons.append("Version strings could not be parsed; risk increased")
        score += 0.3

    # Missing capabilities in target (source requires, target doesn't have)
    missing_caps = source.required_capabilities - target.required_capabilities
    if missing_caps:
        cap_penalty = min(0.3, len(missing_caps) * 0.1)
        score += cap_penalty
        reasons.append(
            f"Missing capabilities in target: {sorted(missing_caps)}"
        )

    # Missing verifiers
    missing_ver = source.required_verifiers - target.required_verifiers
    if missing_ver:
        ver_penalty = min(0.3, len(missing_ver) * 0.1)
        score += ver_penalty
        reasons.append(
            f"Missing verifiers in target: {sorted(missing_ver)}"
        )

    return (min(1.0, round(score, 4)), reasons)


def _generate_migration_steps(
    source: ProtocolSpec,
    target: ProtocolSpec,
    risk_reasons: List[str],
) -> list[str]:
    """Generate concrete migration steps based on gaps."""
    steps: list[str] = []

    missing_caps = source.required_capabilities - target.required_capabilities
    for cap in sorted(missing_caps):
        steps.append(f"Implement or bridge capability: {cap}")

    missing_ver = source.required_verifiers - target.required_verifiers
    for ver in sorted(missing_ver):
        steps.append(f"Deploy or register verifier: {ver}")

    if any("version" in r.lower() for r in risk_reasons):
        steps.append("Align protocol versions (update schema, models, wire format)")

    steps.append("Run compatibility test suite with known test vectors")
    steps.append("Record bridge plan in causal ledger for auditability")

    return steps


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plan_bridge(
    source: ProtocolSpec,
    target: ProtocolSpec,
    policy: PolicyInput,
) -> BridgePlan:
    """Create a bridge plan between *source* and *target*.

    Requires ``PolicyInput`` with capability ``compatibility_bridge_planning``.

    Returns:
        A ``BridgePlan`` in DRAFT status containing risk assessment and
        migration steps.
    """
    _require_policy(policy)
    _require_capability(policy, CAP_PLAN_BRIDGE)

    risk_score, risk_reasons = _compute_risk(source, target)
    migration_steps = _generate_migration_steps(source, target, risk_reasons)

    # Required set for the bridge itself (may be superset of both)
    required_caps = source.required_capabilities | target.required_capabilities
    required_vers = source.required_verifiers | target.required_verifiers

    now = _now_iso()
    plan = BridgePlan(
        plan_id=_generate_id(),
        source=source,
        target=target,
        status="DRAFT",
        risk_score=risk_score,
        risk_reasons=risk_reasons,
        migration_steps=migration_steps,
        required_capabilities=frozenset(required_caps),
        required_verifiers=frozenset(required_vers),
        created_at=now,
        updated_at=now,
    )
    return plan
