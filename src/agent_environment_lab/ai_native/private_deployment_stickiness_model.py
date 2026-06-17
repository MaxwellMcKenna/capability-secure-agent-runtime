"""
Private deployment stickiness model.

Models switching costs that make a private deployment hard to abandon.
Factors: local state, policies, reputation, work packs, compliance evidence,
and private mesh history.

All computations that access deployment data require an explicit authority
grant (action ``stickiness:compute``) and are recorded in the causal ledger
for later inspection, replay, or verification.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class StickinessModelError(Exception):
    """Base exception for stickiness model errors."""
    pass


class AuthorityDeniedError(StickinessModelError):
    """Raised when the required authority grant is missing or invalid."""
    pass


# ---------------------------------------------------------------------------
# Action stub (avoid circular import)
# ---------------------------------------------------------------------------


@dataclass
class Action:
    """Minimal action for authority checks."""
    kind: str
    target_id: str


# ---------------------------------------------------------------------------
# Weights and normalisation constants
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS = {
    "local_state": 0.30,
    "policies": 0.15,
    "reputation": 0.25,
    "work_packs": 0.10,
    "compliance_evidence": 0.10,
    "mesh_history": 0.10,
}

# Rough maxima for normalisation (they are advisory; the model clamps to [0,1])
MAX_LOCAL_STATE = 1000
MAX_POLICIES = 100
MAX_WORK_PACKS = 500
MAX_COMPLIANCE_EVIDENCE = 200
MAX_MESH_HISTORY = 1000


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StickinessInputs:
    """Aggregated deployment metrics that influence stickiness."""
    local_state_size: int
    policy_count: int
    reputation_score: float
    work_pack_count: int
    compliance_evidence_count: int
    private_mesh_history_count: int

    def __post_init__(self) -> None:
        # Validate non-negative
        if self.local_state_size < 0:
            raise ValueError("local_state_size must be >= 0")
        if self.policy_count < 0:
            raise ValueError("policy_count must be >= 0")
        if self.reputation_score < 0.0:
            raise ValueError("reputation_score must be >= 0")
        if self.work_pack_count < 0:
            raise ValueError("work_pack_count must be >= 0")
        if self.compliance_evidence_count < 0:
            raise ValueError("compliance_evidence_count must be >= 0")
        if self.private_mesh_history_count < 0:
            raise ValueError("private_mesh_history_count must be >= 0")


@dataclass
class StickinessResult:
    """Result of a stickiness computation for a deployment."""
    deployment_id: str
    stickiness_score: float                 # 0.0 (easy to leave) to 1.0 (locked in)
    breakdown: Dict[str, float] = field(default_factory=dict)  # each factor's contribution to the score
    computed_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.computed_at:
            self.computed_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StickinessResult:
        return cls(
            deployment_id=data["deployment_id"],
            stickiness_score=data["stickiness_score"],
            breakdown=data.get("breakdown", {}),
            computed_at=data.get("computed_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Private Deployment Stickiness Model
# ---------------------------------------------------------------------------


class PrivateDeploymentStickinessModel:
    """
    Computes switching-cost stickiness for a private deployment.

    Requires the caller to supply an active capability grant authorising
    the ``stickiness:compute`` action.  Every computation is recorded
    as a causal event for traceability.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger

    def compute_stickiness(
        self,
        deployment_id: str,
        grant_id: str,
        inputs: StickinessInputs,
        weights: Optional[Dict[str, float]] = None,
    ) -> StickinessResult:
        """
        Compute the deployment stickiness score and record the event.

        Args:
            deployment_id: Unique identifier for the deployment.
            grant_id: Active capability grant that authorises ``stickiness:compute``.
            inputs: The deployment metrics.
            weights: Optional custom weight mapping; missing keys use defaults.
                Must be non-negative and sum to at most 1.0.

        Returns:
            A ``StickinessResult`` with the score and breakdown.

        Raises:
            AuthorityDeniedError: If the grant is missing or does not
                allow the required action.
            ValueError: If the weight mapping is invalid.
        """
        self._require_authority(grant_id, "stickiness:compute", deployment_id)

        # Validate and merge weights
        effective_weights = dict(DEFAULT_WEIGHTS)
        if weights is not None:
            total = 0.0
            for k, v in weights.items():
                if v < 0.0:
                    raise ValueError(f"Weight for {k!r} is negative")
                total += v
            if total > 1.0:
                raise ValueError("Sum of provided weights exceeds 1.0")
            effective_weights.update(weights)

        # Compute score and breakdown
        score, breakdown = self._calculate_score(inputs, effective_weights)

        result = StickinessResult(
            deployment_id=deployment_id,
            stickiness_score=score,
            breakdown=breakdown,
        )

        # Record the computation in the causal ledger
        self._ledger.append(
            event_type="stickiness.computed",
            actor_id="stickiness_model",
            intent_id=deployment_id,
            object_ref=f"ai://deployment/{deployment_id}",
            authority_ref=grant_id,
            evidence={
                "stickiness_score": score,
                "breakdown": breakdown,
                "inputs": asdict(inputs),
                "weights": effective_weights,
            },
            before_state={},
            after_state={"computed": True},
            verifier="private_deployment_stickiness_model",
            passed=True,
            metadata={"grant_id": grant_id},
        )

        return result

    def _calculate_score(
        self,
        inputs: StickinessInputs,
        weights: Dict[str, float],
    ) -> tuple[float, Dict[str, float]]:
        # Normalise each component to [0, 1]
        local = min(inputs.local_state_size / max(MAX_LOCAL_STATE, 1), 1.0)
        policies = min(inputs.policy_count / max(MAX_POLICIES, 1), 1.0)
        rep = min(inputs.reputation_score, 1.0)  # assume reputation_score is 0-1, but clamp
        work_packs = min(inputs.work_pack_count / max(MAX_WORK_PACKS, 1), 1.0)
        compliance = min(inputs.compliance_evidence_count / max(MAX_COMPLIANCE_EVIDENCE, 1), 1.0)
        mesh = min(inputs.private_mesh_history_count / max(MAX_MESH_HISTORY, 1), 1.0)

        contrib_local = weights.get("local_state", 0) * local
        contrib_policies = weights.get("policies", 0) * policies
        contrib_rep = weights.get("reputation", 0) * rep
        contrib_work = weights.get("work_packs", 0) * work_packs
        contrib_compliance = weights.get("compliance_evidence", 0) * compliance
        contrib_mesh = weights.get("mesh_history", 0) * mesh

        total = (
            contrib_local
            + contrib_policies
            + contrib_rep
            + contrib_work
            + contrib_compliance
            + contrib_mesh
        )
        # Ensure total is in [0, 1] (sum of weights may be < 1, but total can't exceed 1 because each contrib <= weight and sum weights <=1)
        total = max(0.0, min(1.0, total))

        breakdown = {
            "local_state": contrib_local,
            "policies": contrib_policies,
            "reputation": contrib_rep,
            "work_packs": contrib_work,
            "compliance_evidence": contrib_compliance,
            "mesh_history": contrib_mesh,
        }

        return total, breakdown

    def _require_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        """Verify that the grant allows the requested action."""
        try:
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=Action(kind=action_kind, target_id=target),
                adapter_name="stickiness_model",
            )
            if not decision.allowed:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} denied action {action_kind!r}: {decision.reason}"
                )
        except KeyError:
            raise AuthorityDeniedError(f"Grant {grant_id!r} not found")

    def close(self) -> None:
        """Release resources (ownership lies with the caller)."""
        pass
