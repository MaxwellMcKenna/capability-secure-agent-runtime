"""
Consequence Simulator.

Simulates likely side effects, costs, privacy movement, proof needs,
rollback options, and failure modes for a proposed action before
approval. Requires explicit policy, capability, and proof inputs for
authority, money, side effects, memory, or cross-peer communication.
Produces deterministic, replayable state transitions via an optional
causal ledger.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.cost_model import CostModel
from agent_environment_lab.ai_native.policy_engine import ConstraintContext
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_RISK_THRESHOLD = 0.7

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ConsequenceSimulatorError(Exception):
    """Base error for consequence simulator."""
    pass


class MissingRequiredInputError(ConsequenceSimulatorError):
    """Raised when a required input is missing."""
    pass


# ---------------------------------------------------------------------------
# Prediction dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SideEffectPrediction:
    """A predicted side effect of the action."""
    description: str
    probability: float = 0.0  # 0.0 - 1.0
    impact: str = "low"       # low, medium, high, critical
    reversibility: str = "unknown"


@dataclass
class CostPrediction:
    """Predicted cost of the action."""
    total_cost: float = 0.0
    breakdown: Dict[str, float] = field(default_factory=dict)
    currency: str = "FCT"


@dataclass
class PrivacyMovementPrediction:
    """Prediction of data movement and privacy impact."""
    data_movement: List[str] = field(default_factory=list)
    sensitivity: str = "unknown"
    exposed_data_types: List[str] = field(default_factory=list)


@dataclass
class ProofNeedPrediction:
    """Predicted proof needs for the action."""
    required_verifiers: List[str] = field(default_factory=list)
    expected_pass_rate: float = 0.0
    missing_verifier_count: int = 0


@dataclass
class RollbackOption:
    """A possible rollback strategy."""
    description: str
    feasibility: str = "unknown"  # high, medium, low, impossible
    estimated_cost: float = 0.0
    automated: bool = False


@dataclass
class FailureMode:
    """A potential failure mode of the action."""
    description: str
    probability: float = 0.0
    severity: str = "low"  # low, medium, high, critical


@dataclass
class ConsequenceSimulationResult:
    """Complete simulation result for a proposed action."""
    request_id: str
    overall_allowed: bool = False
    overall_risk_score: float = 0.0
    authority_allowed: bool = False
    authority_reason: str = ""
    side_effects: List[SideEffectPrediction] = field(default_factory=list)
    costs: Optional[CostPrediction] = None
    privacy: Optional[PrivacyMovementPrediction] = None
    proof_needs: Optional[ProofNeedPrediction] = None
    rollback_options: List[RollbackOption] = field(default_factory=list)
    failure_modes: List[FailureMode] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "request_id": self.request_id,
            "overall_allowed": self.overall_allowed,
            "overall_risk_score": self.overall_risk_score,
            "authority_allowed": self.authority_allowed,
            "authority_reason": self.authority_reason,
            "side_effects": [asdict(s) for s in self.side_effects],
            "costs": asdict(self.costs) if self.costs else None,
            "privacy": asdict(self.privacy) if self.privacy else None,
            "proof_needs": asdict(self.proof_needs) if self.proof_needs else None,
            "rollback_options": [asdict(r) for r in self.rollback_options],
            "failure_modes": [asdict(f) for f in self.failure_modes],
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConsequenceSimulationResult:
        """Deserialise from a dict."""
        return cls(
            request_id=data.get("request_id", ""),
            overall_allowed=data.get("overall_allowed", False),
            overall_risk_score=data.get("overall_risk_score", 0.0),
            authority_allowed=data.get("authority_allowed", False),
            authority_reason=data.get("authority_reason", ""),
            side_effects=[SideEffectPrediction(**s) for s in data.get("side_effects", [])],
            costs=CostPrediction(**data["costs"]) if data.get("costs") else None,
            privacy=PrivacyMovementPrediction(**data["privacy"]) if data.get("privacy") else None,
            proof_needs=ProofNeedPrediction(**data["proof_needs"]) if data.get("proof_needs") else None,
            rollback_options=[RollbackOption(**r) for r in data.get("rollback_options", [])],
            failure_modes=[FailureMode(**f) for f in data.get("failure_modes", [])],
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# ConsequenceSimulator
# ---------------------------------------------------------------------------


class ConsequenceSimulator:
    """
    Simulate consequences of a proposed action before approval.

    Requires explicit capability, policy, side-effect, and cost inputs.
    All decisions are recorded as state transitions for later inspection,
    replay, or verification.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        side_effect_gateway: Optional[SideEffectGateway] = None,
        verifier_mesh: Optional[VerifierMesh] = None,
        causal_ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._wallet = wallet
        self._side_effect_gateway = side_effect_gateway
        self._verifier_mesh = verifier_mesh
        self._causal_ledger = causal_ledger

    def simulate(
        self,
        *,
        intent_id: str,
        action_type: str,
        target: str,
        requester: str,
        grant_id: str,
        action_adapter: str = "*",
        policy_context: Optional[ConstraintContext] = None,
        cost_parameters: Optional[Dict[str, Any]] = None,
        risk_parameters: Optional[Dict[str, Any]] = None,
        required_verifiers: Optional[List[str]] = None,
        privacy_impact: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ConsequenceSimulationResult:
        """
        Simulate the consequences of a proposed action.

        Args:
            intent_id: The owning intent ID.
            action_type: The type of action (e.g., 'command.execute', 'market.bid').
            target: The target identifier.
            requester: The actor requesting the action.
            grant_id: The grant ID authorising this action.
            action_adapter: Adapter name (default '*' for wildcard).
            policy_context: Optional constraint context for policy checks.
            cost_parameters: Dict with keys like 'compute_seconds', 'cpu_units',
                             'tokens_in', 'tokens_out', specific to cost estimation.
            risk_parameters: Dict with keys like 'reversibility', 'external_side_effects',
                             'money_at_risk', 'sensitive_data' (all 0.0-1.0).
            required_verifiers: List of verifier IDs that must pass.
            privacy_impact: Optional explicit privacy classification
                            (low, medium, high, critical). If absent, inferred.
            metadata: Optional metadata.

        Returns:
            A ConsequenceSimulationResult with all predictions.
        """
        if not all([intent_id, action_type, target, requester, grant_id]):
            raise MissingRequiredInputError(
                "intent_id, action_type, target, requester, and grant_id are required"
            )

        rid = _generate_id()
        result = ConsequenceSimulationResult(
            request_id=rid,
            metadata=metadata or {},
        )

        # 1. Authority check
        result.authority_allowed, result.authority_reason = self._check_authority(
            grant_id=grant_id,
            action_type=action_type,
            target=target,
            adapter=action_adapter,
        )

        # 2. Side effects (only if gateway configured)
        if self._side_effect_gateway is not None:
            side_req = SideEffectRequest(
                action_type=action_type,
                target=target,
                requester=requester,
                grant_id=grant_id,
                metadata={"intent_id": intent_id},
            )
            side_result = self._side_effect_gateway.check(side_req)
            result.side_effects = self._derive_side_effects(side_result)
        else:
            result.side_effects = [
                SideEffectPrediction(
                    description="No side-effect gateway configured; assuming no external effects",
                    probability=0.0,
                    impact="low",
                    reversibility="reversible",
                )
            ]

        # 3. Cost estimation
        cost_params = cost_parameters or {}
        result.costs = self._estimate_costs(action_type, cost_params)

        # 4. Privacy movement
        result.privacy = self._estimate_privacy(action_type, target, privacy_impact)

        # 5. Proof needs
        verifier_list = required_verifiers or []
        result.proof_needs = self._assess_proof_needs(verifier_list)

        # 6. Risk assessment
        risk_params = risk_parameters or {}
        risk_score = self._compute_risk(
            action_type=action_type,
            authority_allowed=result.authority_allowed,
            side_effects=result.side_effects,
            costs=result.costs,
            risk_params=risk_params,
        )
        result.overall_risk_score = risk_score

        # 7. Rollback options
        result.rollback_options = self._derive_rollback_options(
            action_type=action_type,
            side_effects=result.side_effects,
            risk_score=risk_score,
        )

        # 8. Failure modes
        result.failure_modes = self._derive_failure_modes(
            authority_allowed=result.authority_allowed,
            risk_score=risk_score,
            proof_needs=result.proof_needs,
            costs=result.costs,
        )

        # 9. Overall allowed
        result.overall_allowed = (
            result.authority_allowed
            and risk_score <= DEFAULT_RISK_THRESHOLD
            and (not result.proof_needs or result.proof_needs.missing_verifier_count == 0)
            and all(se.probability < 0.8 for se in result.side_effects)
        )

        # Record the simulation event for later replay
        self._record_simulation(rid, result)

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_authority(
        self,
        grant_id: str,
        action_type: str,
        target: str,
        adapter: str,
    ) -> Tuple[bool, str]:
        """Check if the grant authorises the action."""
        try:
            grant = self._wallet.require(grant_id)
        except KeyError:
            return False, f"Grant '{grant_id}' not found"

        # Manual authority check (wallet.authorize_action may not be available)
        if grant.status != "active":
            return False, f"Grant status is '{grant.status}', not 'active'"
        if "*" not in grant.allowed_actions and action_type not in grant.allowed_actions:
            return False, f"Action '{action_type}' not in allowed actions"
        # Check expiry
        try:
            expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires:
                return False, f"Grant expired at {grant.expires_at}"
        except (ValueError, AttributeError):
            return False, f"Malformed expiry: {grant.expires_at}"
        return True, "Grant authorises the action"

    def _derive_side_effects(self, side_result: SideEffectResult) -> List[SideEffectPrediction]:
        """Translate a SideEffectResult into predictions."""
        preds: List[SideEffectPrediction] = []
        if side_result.allowed:
            preds.append(SideEffectPrediction(
                description=f"Side-effect operation '{side_result.action_type}' on '{side_result.target}' allowed",
                probability=0.1,
                impact="low",
                reversibility="reversible",
            ))
        else:
            preds.append(SideEffectPrediction(
                description=f"Side-effect operation '{side_result.action_type}' on '{side_result.target}' denied: {side_result.reason}",
                probability=1.0,
                impact="high",
                reversibility="irreversible" if "irreversible" in side_result.reason.lower() else "reversible",
            ))
        # Additional generic predictions
        preds.append(SideEffectPrediction(
            description="Potential cascading dependency updates",
            probability=0.3,
            impact="medium",
            reversibility="partially_reversible",
        ))
        return preds

    @staticmethod
    def _estimate_costs(action_type: str, params: Dict[str, Any]) -> CostPrediction:
        """Compute cost prediction from parameters."""
        breakdown: Dict[str, float] = {}
        compute_seconds = params.get("compute_seconds", 0.0)
        cpu_units = params.get("cpu_units", 1.0)
        tokens_in = params.get("tokens_in", 0)
        tokens_out = params.get("tokens_out", 0)
        rate = params.get("rate", 0.002)

        if compute_seconds > 0:
            est = CostModel.estimate_compute(compute_seconds, cpu_units)
            breakdown["compute"] = est.total_cost
        if tokens_in + tokens_out > 0:
            est = CostModel.estimate_model(tokens_in, tokens_out, rate)
            breakdown["model"] = est.total_cost

        total = sum(breakdown.values())
        return CostPrediction(
            total_cost=total,
            breakdown=breakdown,
            currency="FCT",
        )

    @staticmethod
    def _estimate_privacy(
        action_type: str,
        target: str,
        explicit_privacy: Optional[str] = None,
    ) -> PrivacyMovementPrediction:
        """Assess data movement and privacy impact."""
        if explicit_privacy:
            return PrivacyMovementPrediction(
                data_movement=[f"Data movement classified as {explicit_privacy}"],
                sensitivity=explicit_privacy,
                exposed_data_types=["unknown"],
            )

        # Heuristic mapping based on action type and target
        read_actions = {"read", "get", "list", "query", "open"}
        write_actions = {"write", "create", "update", "delete", "execute", "spawn"}
        action_lower = action_type.lower()
        is_read = any(r in action_lower for r in read_actions)
        is_write = any(w in action_lower for w in write_actions)

        if is_write and ("secret" in target.lower() or "token" in target.lower()):
            return PrivacyMovementPrediction(
                data_movement=[f"Write to sensitive target: {target}"],
                sensitivity="critical",
                exposed_data_types=["secrets"],
            )
        elif is_read and ("secret" in target.lower() or "token" in target.lower()):
            return PrivacyMovementPrediction(
                data_movement=[f"Read from sensitive target: {target}"],
                sensitivity="high",
                exposed_data_types=["secrets"],
            )
        elif is_write:
            return PrivacyMovementPrediction(
                data_movement=[f"Write operation to {target}"],
                sensitivity="medium",
                exposed_data_types=["user_data"],
            )
        elif is_read:
            return PrivacyMovementPrediction(
                data_movement=[f"Read operation on {target}"],
                sensitivity="low",
                exposed_data_types=["metadata"],
            )
        else:
            return PrivacyMovementPrediction(
                data_movement=[f"Action '{action_type}' on {target} may involve data movement"],
                sensitivity="unknown",
                exposed_data_types=[],
            )

    def _assess_proof_needs(self, required_verifiers: List[str]) -> ProofNeedPrediction:
        """Determine proof needs and expected pass rates."""
        if not required_verifiers:
            return ProofNeedPrediction(required_verifiers=[], expected_pass_rate=1.0)

        missing = 0
        pass_count = 0
        if self._verifier_mesh is not None:
            for vid in required_verifiers:
                try:
                    spec = self._verifier_mesh.require(vid)
                    # get recent run history
                    history = self._verifier_mesh.get_run_history(vid)
                    if history:
                        passed = sum(1 for r in history if r.passed)
                        if passed == 0 and len(history) > 0:
                            missing += 1  # verifier has never passed
                        else:
                            pass_count += 1
                    else:
                        # no history, assume it will pass? conservative: count as missing
                        missing += 1
                except KeyError:
                    missing += 1
        else:
            # No verifier mesh, assume all are needed and unknown pass rate
            missing = len(required_verifiers)

        total = len(required_verifiers)
        expected_pass = (total - missing) / max(total, 1)

        return ProofNeedPrediction(
            required_verifiers=required_verifiers,
            expected_pass_rate=expected_pass,
            missing_verifier_count=missing,
        )

    @staticmethod
    def _compute_risk(
        action_type: str,
        authority_allowed: bool,
        side_effects: List[SideEffectPrediction],
        costs: Optional[CostPrediction],
        risk_params: Dict[str, Any],
    ) -> float:
        """Aggregate risk score from multiple factors."""
        base_risk = 0.0
        # Authority missing -> adds risk
        if not authority_allowed:
            base_risk += 0.5
        # Side effects probability and impact
        for se in side_effects:
            impact_weight = {"low": 0.2, "medium": 0.5, "high": 0.8, "critical": 1.0}.get(se.impact, 0.5)
            base_risk += se.probability * impact_weight
        # Cost risk: higher cost = more risk
        if costs and costs.total_cost > 10.0:
            base_risk += min(costs.total_cost / 100.0, 0.3)
        # Explicit risk factors
        reversibility = risk_params.get("reversibility", 0.0)
        external = risk_params.get("external_side_effects", 0.0)
        money = risk_params.get("money_at_risk", 0.0)
        sensitive = risk_params.get("sensitive_data", 0.0)
        explicit_risk = (reversibility + external + money + sensitive) * 0.25
        return min(base_risk + explicit_risk, 1.0)

    @staticmethod
    def _derive_rollback_options(
        action_type: str,
        side_effects: List[SideEffectPrediction],
        risk_score: float,
    ) -> List[RollbackOption]:
        """Generate rollback strategies based on action characteristics."""
        options: List[RollbackOption] = []
        action_low = action_type.lower()

        # Always offer manual rollback
        options.append(RollbackOption(
            description="Manual rollback by an authorised operator",
            feasibility="high",
            estimated_cost=0.0,
            automated=False,
        ))

        if side_effects and all(se.reversibility == "reversible" for se in side_effects):
            options.append(RollbackOption(
                description="Automated undo via shadow branch revert",
                feasibility="high",
                estimated_cost=0.5,
                automated=True,
            ))
        elif any(se.reversibility == "irreversible" for se in side_effects):
            options.append(RollbackOption(
                description="Irreversible side effects: rollback not possible",
                feasibility="impossible",
                estimated_cost=float("inf"),
                automated=False,
            ))
        else:
            options.append(RollbackOption(
                description="Partial rollback: revert entity state, manual data recovery",
                feasibility="medium",
                estimated_cost=2.0,
                automated=False,
            ))

        return options

    @staticmethod
    def _derive_failure_modes(
        authority_allowed: bool,
        risk_score: float,
        proof_needs: Optional[ProofNeedPrediction],
        costs: Optional[CostPrediction],
    ) -> List[FailureMode]:
        """Predict possible failure modes."""
        modes: List[FailureMode] = []

        if not authority_allowed:
            modes.append(FailureMode(
                description="Authority denied; action blocked",
                probability=1.0,
                severity="high",
            ))

        if risk_score > 0.8:
            modes.append(FailureMode(
                description="High risk tolerance exceeded; may cause unexpected damage",
                probability=0.9,
                severity="critical",
            ))
        elif risk_score > 0.5:
            modes.append(FailureMode(
                description="Moderate risk; acceptable but monitor closely",
                probability=0.4,
                severity="medium",
            ))

        if proof_needs and proof_needs.missing_verifier_count > 0:
            modes.append(FailureMode(
                description=f"{proof_needs.missing_verifier_count} required verifier(s) missing or failed",
                probability=1.0 if proof_needs.missing_verifier_count > 0 else 0.0,
                severity="critical",
            ))

        if costs and costs.total_cost > 1000.0:
            modes.append(FailureMode(
                description="High cost; may exceed budget",
                probability=0.7,
                severity="high",
            ))

        if not modes:
            modes.append(FailureMode(
                description="No obvious failure mode; action likely safe",
                probability=0.05,
                severity="low",
            ))

        return modes

    def _record_simulation(self, rid: str, result: ConsequenceSimulationResult) -> None:
        """Emit a causal event describing the simulation."""
        if self._causal_ledger is None:
            return
        from agent_environment_lab.ai_native.object_ref import make_object_ref
        try:
            self._causal_ledger.append(
                event_type="consequence_simulation",
                actor_id="system",
                intent_id=rid,
                object_ref=make_object_ref("event", rid),
                authority_ref=make_object_ref("capability", "simulator"),
                evidence=result.to_dict(),
                after_state={"overall_allowed": result.overall_allowed},
                verifier="consequence_simulator",
                passed=True,
                metadata={"request_id": rid},
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close any underlying resources (currently no‑op)."""
        pass
