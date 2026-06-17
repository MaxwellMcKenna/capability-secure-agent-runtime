"""
Synthetic regression environment for governed self-improvement (DS-373).

Runs candidate changes against synthetic missions, adversarial cases,
conformance fixtures, and cost benchmarks under governance.

Models explicit state transitions, requires explicit authority/proof/capability
inputs where side effects, memory, or cross-peer communication appear.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.candidate_experiment_plan import (
    CandidateExperimentPlan,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.cost_model import CostEstimate, RiskEstimate
from agent_environment_lab.ai_native.object_ref import is_object_ref
from agent_environment_lab.ai_native.regression_promotion_gates import (
    BenchmarkEvidence,
    PolicyCheckEvidence,
    RegressionGateDecision,
    RegressionGateInput,
    RegressionPromotionGate,
    RollbackPlanEvidence,
    VerifierEvidence,
)
from agent_environment_lab.ai_native.self_improvement_governance import (
    SelfImprovementGovernance,
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SyntheticRegressionError(Exception):
    """Base for synthetic regression environment errors."""


class AuthorizationError(SyntheticRegressionError):
    """Raised when required authority/proof/capability is missing."""


class InvalidStateError(SyntheticRegressionError):
    """Raised when an illegal state transition is attempted."""


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class RegressionEnvironmentState(str, Enum):
    PENDING = "pending"
    VALIDATING = "validating"
    EVALUATING_GATE = "evaluating_gate"
    COMPLETED = "completed"
    FAILED = "failed"


_VALID_TRANSITIONS: Dict[RegressionEnvironmentState, Tuple[RegressionEnvironmentState, ...]] = {
    RegressionEnvironmentState.PENDING: (RegressionEnvironmentState.VALIDATING,),
    RegressionEnvironmentState.VALIDATING: (
        RegressionEnvironmentState.EVALUATING_GATE,
        RegressionEnvironmentState.FAILED,
    ),
    RegressionEnvironmentState.EVALUATING_GATE: (
        RegressionEnvironmentState.COMPLETED,
        RegressionEnvironmentState.FAILED,
    ),
    RegressionEnvironmentState.COMPLETED: tuple(),
    RegressionEnvironmentState.FAILED: tuple(),
}


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticMission:
    """A synthetic task with input and expected output/verifier."""
    mission_id: str
    description: str = ""
    input_data: Dict[str, Any] = field(default_factory=dict)
    expected_output: Optional[Dict[str, Any]] = None
    verifier_id: str = ""  # ai://verifier/...  reference

    def __post_init__(self) -> None:
        if not self.mission_id:
            raise ValueError("mission_id is required")


@dataclass(frozen=True)
class AdversarialCase:
    """An edge case designed to stress a candidate."""
    case_id: str
    description: str = ""
    input_data: Dict[str, Any] = field(default_factory=dict)
    expected_failure_mode: str = ""  # what should happen (e.g., "denied", "error")
    verifier_id: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            raise ValueError("case_id is required")


@dataclass(frozen=True)
class ConformanceFixture:
    """A conformance check specification."""
    fixture_id: str
    description: str = ""
    spec: Dict[str, Any] = field(default_factory=dict)  # e.g., schema reference

    def __post_init__(self) -> None:
        if not self.fixture_id:
            raise ValueError("fixture_id is required")


@dataclass(frozen=True)
class CostBenchmark:
    """A cost threshold for a particular metric."""
    benchmark_id: str
    metric_name: str
    threshold: float
    unit: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.benchmark_id:
            raise ValueError("benchmark_id is required")
        if not self.metric_name:
            raise ValueError("metric_name is required")


# ---------------------------------------------------------------------------
# Run result helpers
# ---------------------------------------------------------------------------


@dataclass
class MissionResult:
    mission_id: str
    passed: bool
    actual_output: Optional[Dict[str, Any]] = None
    error_message: str = ""


@dataclass
class AdversarialResult:
    case_id: str
    passed: bool  # True if candidate handled it correctly (e.g., denied)
    actual_output: Optional[Dict[str, Any]] = None
    error_message: str = ""


@dataclass
class ConformanceResult:
    fixture_id: str
    passed: bool
    details: str = ""


@dataclass
class CostBenchmarkResult:
    benchmark_id: str
    metric_name: str
    threshold: float
    actual: float
    passed: bool


# ---------------------------------------------------------------------------
# Regression environment result
# ---------------------------------------------------------------------------


@dataclass
class RegressionEnvironmentResult:
    """The outcome of a synthetic regression run."""
    result_id: str
    plan_id: str
    state: RegressionEnvironmentState
    gate_input: Optional[RegressionGateInput] = None
    gate_decision: Optional[RegressionGateDecision] = None
    mission_results: List[MissionResult] = field(default_factory=list)
    adversarial_results: List[AdversarialResult] = field(default_factory=list)
    conformance_results: List[ConformanceResult] = field(default_factory=list)
    cost_results: List[CostBenchmarkResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.result_id:
            self.result_id = str(uuid.uuid4())
        now = _now_iso()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now

    def to_dict(self) -> Dict[str, Any]:
        return {
            "result_id": self.result_id,
            "plan_id": self.plan_id,
            "state": self.state.value,
            "gate_input": None,  # avoid heavy serialization; gate_input can be reconstructed
            "gate_decision": (
                {
                    "decision_id": self.gate_decision.decision_id,
                    "gate_id": self.gate_decision.gate_id,
                    "target_id": self.gate_decision.target_id,
                    "state": self.gate_decision.state.value if self.gate_decision else "",
                    "passed": self.gate_decision.passed if self.gate_decision else False,
                    "reason": self.gate_decision.reason if self.gate_decision else "",
                }
                if self.gate_decision
                else None
            ),
            "mission_results": [
                {
                    "mission_id": r.mission_id,
                    "passed": r.passed,
                    "error_message": r.error_message,
                }
                for r in self.mission_results
            ],
            "adversarial_results": [
                {
                    "case_id": r.case_id,
                    "passed": r.passed,
                    "error_message": r.error_message,
                }
                for r in self.adversarial_results
            ],
            "conformance_results": [
                {"fixture_id": r.fixture_id, "passed": r.passed}
                for r in self.conformance_results
            ],
            "cost_results": [
                {
                    "benchmark_id": r.benchmark_id,
                    "metric_name": r.metric_name,
                    "threshold": r.threshold,
                    "actual": r.actual,
                    "passed": r.passed,
                }
                for r in self.cost_results
            ],
            "errors": self.errors,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RegressionEnvironmentResult:
        """Reconstruct from dict (companion to to_dict)."""
        result = cls(
            result_id=data.get("result_id", ""),
            plan_id=data.get("plan_id", ""),
            state=RegressionEnvironmentState(data.get("state", "pending")),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )
        result.mission_results = [
            MissionResult(**r) for r in data.get("mission_results", [])
        ]
        result.adversarial_results = [
            AdversarialResult(**r) for r in data.get("adversarial_results", [])
        ]
        result.conformance_results = [
            ConformanceResult(**r) for r in data.get("conformance_results", [])
        ]
        result.cost_results = [
            CostBenchmarkResult(**r) for r in data.get("cost_results", [])
        ]
        result.errors = data.get("errors", [])
        # gate_decision not serialized fully in to_dict; skip restoring
        return result


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class SyntheticRegressionEnvironment:
    """
    Evaluates a candidate experiment plan against synthetic scenarios
    and produces a gated go/no-go decision.

    The environment is responsible for:
    - validating the plan and authority inputs
    - constructing gate evidence from provided scenario results
    - invoking the :class:`RegressionPromotionGate` to produce a decision
    - optionally recording causal events via a :class:`CausalLedger`
    """

    def __init__(
        self,
        gate: Optional[RegressionPromotionGate] = None,
        governance: Optional[SelfImprovementGovernance] = None,
        ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._gate = gate or RegressionPromotionGate()
        self._governance = governance  # may be used later for policy checks
        self._ledger = ledger

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run_evaluation(
        self,
        plan: CandidateExperimentPlan,
        *,
        missions: List[SyntheticMission] = tuple(),
        adversarials: List[AdversarialCase] = tuple(),
        conformance_fixtures: List[ConformanceFixture] = tuple(),
        cost_benchmarks: List[CostBenchmark] = tuple(),
        verifier_results: Dict[str, bool] = {},  # verifier_id -> passed
        conformance_results: Dict[str, bool] = {},  # fixture_id -> passed
        cost_measurements: Dict[str, float] = {},  # metric_name -> actual cost
        authority_ref: str,
        proof_ref: str = "",
        capability_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RegressionEnvironmentResult:
        """Run the full regression evaluation pipeline.

        Args:
            plan: Experiment plan with promotion criteria.
            missions: Synthetic missions to evaluate.
            adversarials: Adversarial cases.
            conformance_fixtures: Conformance fixtures.
            cost_benchmarks: Cost thresholds.
            verifier_results: Already-computed verifier outcomes.
            conformance_results: Already-computed conformance outcomes.
            cost_measurements: Actual cost values for metrics.
            authority_ref: Required authority reference.
            proof_ref: Optional proof of authority.
            capability_ref: Optional capability reference.
            metadata: Optional metadata.

        Returns:
            RegressionEnvironmentResult with state and gate decision.

        Raises:
            AuthorizationError: if authority_ref is missing or invalid.
            SyntheticRegressionError: on invalid plan state or unexpected failure.
        """
        # --- 1. Authorization guard ---
        if not authority_ref:
            raise AuthorizationError("authority_ref is required")
        if not is_object_ref(authority_ref):
            raise AuthorizationError(f"invalid authority_ref: {authority_ref!r}")

        # --- 2. State machine ---
        result = RegressionEnvironmentResult(
            plan_id=plan.plan_id,
            state=RegressionEnvironmentState.PENDING,
        )
        result = self._transition(result, RegressionEnvironmentState.VALIDATING)

        # --- 3. Validate plan is in acceptable state ---
        if plan.state.value not in ("proposed", "evaluating", "accepted"):
            return self._fail(result, f"plan state '{plan.state.value}' not suitable for evaluation")

        # --- 4. Collect scenario results ---
        # Missions
        mission_results = self._evaluate_missions(missions, verifier_results)
        result.mission_results = mission_results

        # Adversarial cases
        adversarial_results = self._evaluate_adversarials(adversarials, verifier_results)
        result.adversarial_results = adversarial_results

        # Conformance fixtures
        conform_results = self._evaluate_conformance(conformance_fixtures, conformance_results)
        result.conformance_results = conform_results

        # Cost benchmarks
        cost_results = self._evaluate_cost_benchmarks(cost_benchmarks, cost_measurements)
        result.cost_results = cost_results

        # --- 5. Build gate evidence ---
        benchmark_evidence = [
            BenchmarkEvidence(
                benchmark_id=cr.benchmark_id,
                name=cr.metric_name,
                metrics={cr.metric_name: cr.actual},
                passed=cr.passed,
                threshold={cr.metric_name: cr.threshold} if cr.threshold else None,
            )
            for cr in cost_results
        ]
        # Use mission results as verifier evidence (each mission may have a verifier)
        verifier_evidence = []
        for mr in mission_results:
            # find matching mission to get verifier_id
            mission = next((m for m in missions if m.mission_id == mr.mission_id), None)
            verifier_id = mission.verifier_id if mission else ""
            verifier_evidence.append(
                VerifierEvidence(
                    verifier_id=verifier_id if verifier_id else f"mission:{mr.mission_id}",
                    passed=mr.passed,
                    confidence=1.0 if mr.passed else 0.0,
                    details={"mission_id": mr.mission_id, "output": mr.actual_output},
                )
            )
        # Policy checks: optional governance integration; default to single policy that passes if authority_ref provided
        policy_checks = [
            PolicyCheckEvidence(
                policy_id="authority_check",
                allowed=bool(authority_ref),
                reason="authority_ref provided" if authority_ref else "missing authority_ref",
                domain="authority",
            )
        ]
        # Rollback plan from candidate plan
        rollback_plan = RollbackPlanEvidence(
            plan_id=plan.rollback_plan.plan_id,
            description=plan.rollback_plan.description,
            steps=plan.rollback_plan.steps,
            reversible=plan.rollback_plan.reversible,
            approved_by=plan.rollback_plan.approved_by,
            metadata=plan.rollback_plan.metadata,
        )

        gate_input = RegressionGateInput(
            target_id=plan.plan_id,
            target_type="instrument_promotion",  # reasonable default; can be overridden
            benchmarks=benchmark_evidence,
            verifier_evidence=verifier_evidence,
            policy_checks=policy_checks,
            rollback_plan=rollback_plan,
            authority_ref=authority_ref,
            capabilities=[capability_ref] if capability_ref else [],
        )
        result.gate_input = gate_input

        # --- 6. Evaluate gate ---
        result = self._transition(result, RegressionEnvironmentState.EVALUATING_GATE)
        gate_decision = self._gate.evaluate(gate_input)
        result.gate_decision = gate_decision

        if gate_decision.passed:
            result = self._transition(result, RegressionEnvironmentState.COMPLETED)
        else:
            result.errors.append(f"Gate denied: {gate_decision.reason}")
            result = self._transition(result, RegressionEnvironmentState.FAILED)

        # --- 7. Optional ledger event ---
        if self._ledger is not None:
            self._ledger.append(
                event_type="synthetic_regression.evaluated",
                actor_id=authority_ref,
                intent_id="",
                object_ref=f"ai://candidate/{plan.plan_id}",
                authority_ref=authority_ref,
                evidence={
                    "plan_id": plan.plan_id,
                    "gate_passed": gate_decision.passed,
                    "mission_count": len(missions),
                    "adversarial_count": len(adversarials),
                },
                passed=gate_decision.passed,
                metadata=metadata or {},
            )

        result.updated_at = _now_iso()
        return result

    # ------------------------------------------------------------------
    # Internal evaluation helpers
    # ------------------------------------------------------------------

    def _evaluate_missions(
        self,
        missions: List[SyntheticMission],
        verifier_results: Dict[str, bool],
    ) -> List[MissionResult]:
        results: List[MissionResult] = []
        for m in missions:
            passed = False
            error_msg = ""
            # Check via verifier if provided
            if m.verifier_id and m.verifier_id in verifier_results:
                passed = verifier_results[m.verifier_id]
            elif m.expected_output is not None:
                # compare with actual_output? We need an actual output.
                # Since the environment doesn't execute the candidate, we require the caller to pass
                # a mapping of mission_id -> output or pass a verifier.
                # We'll leave as False because no verifier and we don't have output.
                # Alternatively we could accept a dict of mission_id -> output in the call; but to keep the API simple
                # we expect the caller to compute verifier_results.
                error_msg = "No verifier result and expected_output cannot be checked without actual output"
            else:
                error_msg = "No verification method available"
            results.append(MissionResult(
                mission_id=m.mission_id,
                passed=passed,
                actual_output=None,
                error_message=error_msg,
            ))
        return results

    def _evaluate_adversarials(
        self,
        adversarials: List[AdversarialCase],
        verifier_results: Dict[str, bool],
    ) -> List[AdversarialResult]:
        results: List[AdversarialResult] = []
        for a in adversarials:
            passed = False
            error_msg = ""
            if a.verifier_id and a.verifier_id in verifier_results:
                passed = verifier_results[a.verifier_id]
            else:
                error_msg = f"No verifier result for {a.verifier_id}"
            results.append(AdversarialResult(
                case_id=a.case_id,
                passed=passed,
                actual_output=None,
                error_message=error_msg,
            ))
        return results

    def _evaluate_conformance(
        self,
        fixtures: List[ConformanceFixture],
        conformance_results: Dict[str, bool],
    ) -> List[ConformanceResult]:
        results: List[ConformanceResult] = []
        for f in fixtures:
            passed = conformance_results.get(f.fixture_id, False)
            results.append(ConformanceResult(
                fixture_id=f.fixture_id,
                passed=passed,
                details="",
            ))
        return results

    def _evaluate_cost_benchmarks(
        self,
        benchmarks: List[CostBenchmark],
        cost_measurements: Dict[str, float],
    ) -> List[CostBenchmarkResult]:
        results: List[CostBenchmarkResult] = []
        for b in benchmarks:
            actual = cost_measurements.get(b.metric_name, float("inf"))
            passed = actual <= b.threshold
            results.append(CostBenchmarkResult(
                benchmark_id=b.benchmark_id,
                metric_name=b.metric_name,
                threshold=b.threshold,
                actual=actual,
                passed=passed,
            ))
        return results

    # ------------------------------------------------------------------
    # State machine helpers
    # ------------------------------------------------------------------

    def _transition(
        self,
        result: RegressionEnvironmentResult,
        to_state: RegressionEnvironmentState,
    ) -> RegressionEnvironmentResult:
        allowed = _VALID_TRANSITIONS.get(result.state, ())
        if to_state not in allowed:
            raise InvalidStateError(
                f"Cannot transition from {result.state.value} to {to_state.value}"
            )
        result.state = to_state
        result.updated_at = _now_iso()
        return result

    def _fail(
        self,
        result: RegressionEnvironmentResult,
        reason: str,
    ) -> RegressionEnvironmentResult:
        result.errors.append(reason)
        return self._transition(result, RegressionEnvironmentState.FAILED)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
