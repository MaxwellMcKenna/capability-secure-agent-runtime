"""
Closed-loop self-improvement simulation.

Simulates an improvement cycle: outcome -> candidate -> proof -> promotion -> rollback.
State transitions are explicit and inspectable. Requires explicit policy/capability/proof
inputs for authority, money, side‑effects, memory, or cross‑peer communication.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from .self_improvement_sandbox import SelfImprovementSandbox, SandboxItem
from .self_improvement_governance import (
    SelfImprovementGovernance,
    ChangeType,
    AuthorityRequiredError,
)
from .instrument_promotion import InstrumentPromotionPipeline, PromotionRequest
from .instrument_rollback import (
    InstrumentRollback,
    RollbackRecord,
    RollbackReason,
    DefaultInstrumentEvaluator,
)
from .verifier_mesh import VerifierMesh
from .verifier_attestation import (
    VerifierAttestationStore,
    create_attestation,
)
from .proof_model import (
    Proof,
    ProofState,
    create_proof,
    VerifierResult,
)
from .instrument_evolution import InstrumentVariant


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

class ImprovementCycleState(str, Enum):
    """Explicit states of an improvement cycle."""
    PENDING = "pending"
    OUTCOME_OBSERVED = "outcome_observed"
    CANDIDATE_GENERATED = "candidate_generated"
    PROOF_VERIFIED = "proof_verified"
    PROMOTED = "promoted"
    ROLLBACK_INITIATED = "rollback_initiated"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Input / Config
# ---------------------------------------------------------------------------

@dataclass
class ImprovementCycleInput:
    """All data required to drive one improvement cycle."""
    outcome: Dict[str, Any]                     # e.g. eval results, scores
    candidate_script_content: str               # the candidate script text
    candidate_script_path: str                  # logical path for the script
    name: str                                   # human-readable name
    description: str = ""
    authority_ref: str = ""                     # required – who authorised this
    required_capabilities: List[str] = field(default_factory=list)
    verifier_id: str = ""                       # id of the primary verifier
    regression_verifier_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClosedLoopConfig:
    """Holds all required infrastructure for the closed-loop simulation."""
    governance: SelfImprovementGovernance        # policy evaluation
    verifier_mesh: VerifierMesh                  # runs verifiers
    promotion_pipeline: InstrumentPromotionPipeline  # gated promotion
    rollback_engine: InstrumentRollback           # regression rollback
    sandbox: SelfImprovementSandbox               # isolates candidates
    attestation_store: VerifierAttestationStore   # stores verifier attestations
    # Optional memory graph for provenance recording
    memory_graph: Any = None
    # Optional extra policy checks (accept SandboxItem -> bool)
    policy_checks: List[Callable[[Any], bool]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Cycle steps & result
# ---------------------------------------------------------------------------

@dataclass
class ImprovementCycleStep:
    """Record of a single state transition."""
    step_name: str
    from_state: ImprovementCycleState
    to_state: ImprovementCycleState
    success: bool
    details: Dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass
class ImprovementCycleResult:
    """Complete result of an improvement cycle."""
    cycle_id: str
    state: ImprovementCycleState
    steps: List[ImprovementCycleStep]
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON‑compatible dict."""
        return {
            "cycle_id": self.cycle_id,
            "state": self.state.value,
            "steps": [
                {
                    "step_name": s.step_name,
                    "from_state": s.from_state.value,
                    "to_state": s.to_state.value,
                    "success": s.success,
                    "details": s.details,
                    "error": s.error,
                }
                for s in self.steps
            ],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ImprovementCycleResult:
        """Deserialise from a dict."""
        steps = [
            ImprovementCycleStep(
                step_name=s["step_name"],
                from_state=ImprovementCycleState(s["from_state"]),
                to_state=ImprovementCycleState(s["to_state"]),
                success=s["success"],
                details=s.get("details", {}),
                error=s.get("error", ""),
            )
            for s in data.get("steps", [])
        ]
        return cls(
            cycle_id=data["cycle_id"],
            state=ImprovementCycleState(data["state"]),
            steps=steps,
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Simulation engine
# ---------------------------------------------------------------------------

class ClosedLoopSimulation:
    """Runs a closed‑loop improvement cycle with explicit state transitions."""

    def __init__(self, config: ClosedLoopConfig) -> None:
        self.config = config
        self._state: ImprovementCycleState = ImprovementCycleState.PENDING
        self._steps: List[ImprovementCycleStep] = []
        self._cycle_id: str = _generate_id()
        # Transient data accumulated during the cycle
        self._sandbox_item_id: Optional[str] = None
        self._proof: Optional[Proof] = None
        self._promotion_result: Optional[Any] = None
        self._rollback_record: Optional[RollbackRecord] = None

    @property
    def state(self) -> ImprovementCycleState:
        return self._state

    # ------------------------------------------------------------------
    # State machine helpers
    # ------------------------------------------------------------------

    _TRANSITIONS: Dict[ImprovementCycleState, set[ImprovementCycleState]] = {
        ImprovementCycleState.PENDING: {ImprovementCycleState.OUTCOME_OBSERVED, ImprovementCycleState.FAILED},
        ImprovementCycleState.OUTCOME_OBSERVED: {ImprovementCycleState.CANDIDATE_GENERATED, ImprovementCycleState.FAILED},
        ImprovementCycleState.CANDIDATE_GENERATED: {ImprovementCycleState.PROOF_VERIFIED, ImprovementCycleState.FAILED},
        ImprovementCycleState.PROOF_VERIFIED: {ImprovementCycleState.PROMOTED, ImprovementCycleState.FAILED},
        ImprovementCycleState.PROMOTED: {
            ImprovementCycleState.ROLLBACK_INITIATED,
            ImprovementCycleState.COMPLETED,
            ImprovementCycleState.FAILED,
        },
        ImprovementCycleState.ROLLBACK_INITIATED: {ImprovementCycleState.COMPLETED, ImprovementCycleState.FAILED},
        ImprovementCycleState.COMPLETED: set(),
        ImprovementCycleState.FAILED: set(),
    }

    def _transition(self, to_state: ImprovementCycleState) -> None:
        allowed = self._TRANSITIONS.get(self._state, set())
        if to_state not in allowed:
            raise ValueError(f"Invalid state transition: {self._state.value} -> {to_state.value}")
        self._state = to_state

    def _add_step(
        self,
        step_name: str,
        to_state: ImprovementCycleState,
        success: bool,
        details: Dict[str, Any] = None,
        error: str = "",
    ) -> None:
        from_state = self._state
        self._transition(to_state)
        self._steps.append(ImprovementCycleStep(
            step_name=step_name,
            from_state=from_state,
            to_state=to_state,
            success=success,
            details=details or {},
            error=error,
        ))

    # ------------------------------------------------------------------
    # Cycle steps (each returns True on success, False on failure)
    # ------------------------------------------------------------------

    def _step_outcome(self, input: ImprovementCycleInput) -> bool:
        self._add_step("observe_outcome", ImprovementCycleState.OUTCOME_OBSERVED, True,
                       {"outcome": input.outcome})
        return True

    def _step_candidate(self, input: ImprovementCycleInput) -> bool:
        try:
            # Governance check for sandbox proposal
            decision = self.config.governance.evaluate_change(
                change_type=ChangeType.SANDBOX_PROPOSAL.value,
                description=f"Candidate script {input.name}",
                proposed_by="closed_loop_simulation",
                authority_ref=input.authority_ref,
                payload={"path": input.candidate_script_path},
            )
            if not decision.allowed:
                raise ValueError(f"governance denied candidate: {decision.reason}")

            # Isolate in sandbox
            item = self.config.sandbox.propose(
                item_type="candidate_script",
                description=input.description or input.name,
                payload={
                    "script": input.candidate_script_content,
                    "path": input.candidate_script_path,
                },
            )
            self._sandbox_item_id = item.item_id
            self.config.sandbox.start_evaluation(item.item_id)

            self._add_step("generate_candidate", ImprovementCycleState.CANDIDATE_GENERATED, True,
                           {"sandbox_item_id": item.item_id})
            return True
        except (AuthorityRequiredError, ValueError) as e:
            self._add_step("generate_candidate", ImprovementCycleState.FAILED, False,
                           error=str(e))
            return False
        except Exception as e:
            self._add_step("generate_candidate", ImprovementCycleState.FAILED, False,
                           error=f"unexpected error in candidate step: {e}")
            return False

    def _step_proof(self, input: ImprovementCycleInput) -> bool:
        try:
            if not input.verifier_id:
                raise ValueError("verifier_id is required for proof step")

            run = self.config.verifier_mesh.run(input.verifier_id)

            proof = create_proof(
                claim=f"Candidate '{input.name}' verified",
                scope_kind="verification",
            )
            proof.start_verification()
            if run.passed:
                proof.mark_passed()
            else:
                proof.mark_failed()

            proof.add_verifier_result(VerifierResult(
                verifier_id=run.verifier_id,
                passed=run.passed,
                confidence=1.0 if run.passed else 0.0,
                details={"stdout": run.stdout, "stderr": run.stderr},
            ))
            self._proof = proof

            # Store attestation
            state_hash = "simulated_state_hash"
            att = create_attestation(
                verifier_id=input.verifier_id,
                verifier_name=input.verifier_id,
                object_ref=f"ai://intent/{self._cycle_id}",
                state_hash=state_hash,
                passed=run.passed,
                confidence=1.0 if run.passed else 0.0,
            )
            self.config.attestation_store.store(att)

            if not run.passed:
                raise ValueError("verifier did not pass – proof failed")

            self._add_step("verify_proof", ImprovementCycleState.PROOF_VERIFIED, True,
                           {"proof_id": proof.proof_id, "passed": run.passed})
            return True
        except ValueError as e:
            self._add_step("verify_proof", ImprovementCycleState.FAILED, False,
                           error=str(e))
            return False
        except Exception as e:
            self._add_step("verify_proof", ImprovementCycleState.FAILED, False,
                           error=f"unexpected error in proof step: {e}")
            return False

    def _step_promotion(self, input: ImprovementCycleInput) -> bool:
        try:
            # Governance check for promotion
            decision = self.config.governance.evaluate_change(
                change_type=ChangeType.INSTRUMENT_PROMOTION.value,
                description=f"Promote {input.name}",
                proposed_by="closed_loop_simulation",
                authority_ref=input.authority_ref,
            )
            if not decision.allowed:
                raise ValueError(f"governance denied promotion: {decision.reason}")

            req = PromotionRequest(
                script_path=input.candidate_script_path,
                script_content=input.candidate_script_content,
                name=input.name,
                description=input.description,
                required_capabilities=tuple(input.required_capabilities),
                verifier_id=input.verifier_id,
                regression_verifier_ids=tuple(input.regression_verifier_ids),
            )
            result = self.config.promotion_pipeline.promote(req)
            if result.state != "promoted":
                raise ValueError(f"promotion failed: {result.error}")

            # Accept in sandbox
            self.config.sandbox.accept(self._sandbox_item_id, score=1.0, notes="Promoted to instrument")
            self._promotion_result = result

            self._add_step("promote_instrument", ImprovementCycleState.PROMOTED, True,
                           {"instrument_id": result.instrument_id})
            return True
        except (AuthorityRequiredError, ValueError) as e:
            self._add_step("promote_instrument", ImprovementCycleState.FAILED, False,
                           error=str(e))
            return False
        except Exception as e:
            self._add_step("promote_instrument", ImprovementCycleState.FAILED, False,
                           error=f"unexpected error in promotion step: {e}")
            return False

    def _step_rollback(self, input: ImprovementCycleInput) -> bool:
        # Check for regression using supplied scores in outcome
        previous_score = input.outcome.get("previous_score")
        new_score = input.outcome.get("score")
        if previous_score is None or new_score is None:
            # No score data → skip regression check, go straight to COMPLETED
            self._add_step("complete", ImprovementCycleState.COMPLETED, True,
                           {"reason": "no score data"})
            return True

        if new_score >= previous_score:
            # No regression
            self._add_step("complete", ImprovementCycleState.COMPLETED, True,
                           {"previous_score": previous_score, "new_score": new_score})
            return True

        # Regression detected → must rollback
        if not self._promotion_result:
            # Should not happen in a valid cycle, but record as failure
            self._add_step("initiate_rollback", ImprovementCycleState.FAILED, False,
                           error="no promotion result to rollback from")
            return False

        # Simulate old and new variants for rollback engine
        new_variant = InstrumentVariant(
            variant_id=_generate_id(),
            instrument_id=self._promotion_result.instrument_id,
            parent_id=None,
            content=input.candidate_script_content,
            score=float(new_score),
            metadata={"quality": float(new_score)},
        )
        previous_variant = InstrumentVariant(
            variant_id=_generate_id(),
            instrument_id=self._promotion_result.instrument_id,
            parent_id=None,
            content="previous_content",
            score=float(previous_score),
            metadata={"quality": float(previous_score)},
        )

        reason = RollbackReason(
            reason_type="quality",
            description=f"Score regressed from {previous_score} to {new_score}",
            details={"previous": previous_score, "new": new_score},
        )

        try:
            record = self.config.rollback_engine.rollback(
                variant=new_variant,
                previous_variant=previous_variant,
                instrument_id=self._promotion_result.instrument_id,
                reason=reason,
            )
            self._rollback_record = record
        except Exception as e:
            self._add_step("initiate_rollback", ImprovementCycleState.FAILED, False,
                           error=f"rollback failed: {e}")
            return False

        self._add_step("initiate_rollback", ImprovementCycleState.ROLLBACK_INITIATED, True,
                       {"rollback_id": record.rollback_id})

        # After rollback, complete
        self._add_step("rollback_complete", ImprovementCycleState.COMPLETED, True,
                       {"message": "rollback succeeded"})
        return True

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run_cycle(self, input: ImprovementCycleInput) -> ImprovementCycleResult:
        """Execute the full improvement cycle and return the result."""
        if not self._step_outcome(input):
            return self._build_result()
        if not self._step_candidate(input):
            return self._build_result()
        if not self._step_proof(input):
            return self._build_result()
        if not self._step_promotion(input):
            return self._build_result()
        if not self._step_rollback(input):
            return self._build_result()
        # If we reach here, the cycle completed (rollback step already set COMPLETED)
        return self._build_result()

    def _build_result(self) -> ImprovementCycleResult:
        return ImprovementCycleResult(
            cycle_id=self._cycle_id,
            state=self._state,
            steps=list(self._steps),
        )

    # ------------------------------------------------------------------
    # Serialization of simulation state (for inspection / replay)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the current simulation state for later inspection."""
        return {
            "cycle_id": self._cycle_id,
            "state": self._state.value,
            "steps": [asdict(s) for s in self._steps],
            "sandbox_item_id": self._sandbox_item_id,
            "proof_id": self._proof.proof_id if self._proof else None,
            "promotion_instrument_id": (
                self._promotion_result.instrument_id if self._promotion_result else None
            ),
            "rollback_id": self._rollback_record.rollback_id if self._rollback_record else None,
        }

    @classmethod
    def from_dict(cls, config: ClosedLoopConfig, data: Dict[str, Any]) -> ClosedLoopSimulation:
        """Restore a simulation from a previously serialised state (step replay not implemented)."""
        sim = cls(config)
        sim._cycle_id = data.get("cycle_id", sim._cycle_id)
        state_str = data.get("state")
        if state_str:
            sim._state = ImprovementCycleState(state_str)
        sim._steps = [
            ImprovementCycleStep(
                step_name=s["step_name"],
                from_state=ImprovementCycleState(s["from_state"]),
                to_state=ImprovementCycleState(s["to_state"]),
                success=s["success"],
                details=s.get("details", {}),
                error=s.get("error", ""),
            )
            for s in data.get("steps", [])
        ]
        sim._sandbox_item_id = data.get("sandbox_item_id")
        return sim
