"""
Workflow Decomposition Engine (DS-355).

Decomposes old-world workflows into intents, instruments, approvals,
proofs, state updates, and rollback plans.

State transitions are modeled explicitly so later waves can inspect,
replay, or verify them. All authority, money, side-effect, memory,
and cross-peer communication checks require explicit policy/capability/proof
inputs through the decomposition context.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class WorkflowDecompositionError(Exception):
    """Base exception for workflow decomposition errors."""
    pass


class MissingCapabilityError(WorkflowDecompositionError):
    """Raised when a required capability is not provided in context."""
    pass


class PolicyDeniedError(WorkflowDecompositionError):
    """Raised when policy rejects a step."""
    pass


class InvalidDefinitionError(WorkflowDecompositionError):
    """Raised when the workflow definition is malformed."""
    pass


# ---------------------------------------------------------------------------
# Data types for workflow input
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WorkflowStep:
    """A single step in an old-world workflow."""
    step_id: str
    description: str
    action: str
    required_capabilities: Tuple[str, ...] = ()
    side_effects: Tuple[str, ...] = ()
    human_approval: bool = False
    rollback_action: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkflowDefinition:
    """A complete old-world workflow."""
    workflow_id: str
    name: str
    steps: Tuple[WorkflowStep, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Decomposition output types
# ---------------------------------------------------------------------------

@dataclass
class DecomposedIntent:
    """An intent derived from a workflow step."""
    intent_id: str
    goal: str
    owner: str
    priority: int = 0
    budget: Optional[float] = None
    constraints: List[str] = field(default_factory=list)


@dataclass
class DecomposedInstrument:
    """An instrument derived from a workflow step action."""
    instrument_id: str
    name: str
    required_capabilities: List[str] = field(default_factory=list)
    cost: float = 0.0


@dataclass
class ApprovalGate:
    """A human approval gate required by a step."""
    gate_id: str
    description: str
    required: bool = True


@dataclass
class ProofRequirement:
    """A proof requirement generated for a side-effect."""
    proof_id: str
    claim: str
    verifier: str


@dataclass
class StateUpdate:
    """A planned state update (before/after) for a capsule key."""
    capsule_id: str
    key: str
    before_value: Any
    after_value: Any


@dataclass
class RollbackEntry:
    """A compensating action in the rollback plan."""
    rollback_id: str
    target_step_id: str
    action: str


@dataclass
class DecompositionResult:
    """The result of decomposing a workflow."""
    workflow_id: str
    intents: List[DecomposedIntent] = field(default_factory=list)
    instruments: List[DecomposedInstrument] = field(default_factory=list)
    approval_gates: List[ApprovalGate] = field(default_factory=list)
    proof_requirements: List[ProofRequirement] = field(default_factory=list)
    state_updates: List[StateUpdate] = field(default_factory=list)
    rollback_plan: List[RollbackEntry] = field(default_factory=list)
    state: str = "pending"      # "completed", "failed"
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "workflow_id": self.workflow_id,
            "intents": [asdict(i) for i in self.intents],
            "instruments": [asdict(i) for i in self.instruments],
            "approval_gates": [asdict(g) for g in self.approval_gates],
            "proof_requirements": [asdict(p) for p in self.proof_requirements],
            "state_updates": [asdict(u) for u in self.state_updates],
            "rollback_plan": [asdict(r) for r in self.rollback_plan],
            "state": self.state,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DecompositionResult:
        """Reconstruct from a dict produced by to_dict."""
        return cls(
            workflow_id=data["workflow_id"],
            intents=[DecomposedIntent(**i) for i in data.get("intents", [])],
            instruments=[DecomposedInstrument(**i) for i in data.get("instruments", [])],
            approval_gates=[ApprovalGate(**g) for g in data.get("approval_gates", [])],
            proof_requirements=[ProofRequirement(**p) for p in data.get("proof_requirements", [])],
            state_updates=[StateUpdate(**u) for u in data.get("state_updates", [])],
            rollback_plan=[RollbackEntry(**r) for r in data.get("rollback_plan", [])],
            state=data.get("state", "pending"),
            error=data.get("error"),
        )

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> DecompositionResult:
        """Deserialize from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Decomposition Context
# ---------------------------------------------------------------------------

@dataclass
class DecompositionContext:
    """External inputs required for safe decomposition.

    All authority, money, side-effect, memory, and cross-peer communication
    must be explicitly provided here before the engine proceeds.
    """

    # Set of capabilities the caller holds (identifiers).
    capabilities: frozenset[str] = frozenset()

    # Policy decisions: map from action -> allow/deny + reason.
    policy_decisions: Dict[str, bool] = field(default_factory=dict)

    # Verifier names that should be attached to side-effect proofs.
    default_verifier: str = ""

    # Owner of the resulting intents.
    owner: str = "system"


# ---------------------------------------------------------------------------
# WorkflowDecompositionEngine
# ---------------------------------------------------------------------------

class WorkflowDecompositionEngine:
    """
    Engine that decomposes an old-world workflow into AI-native affordances.

    Returns a DecompositionResult containing intents, instruments, approval
    gates, proof requirements, state updates, and a rollback plan.
    """

    def decompose(
        self,
        workflow: WorkflowDefinition,
        context: Optional[DecompositionContext] = None,
    ) -> DecompositionResult:
        """
        Decompose a workflow definition.

        Args:
            workflow: The old-world workflow to decompose.
            context: Decomposition context with capabilities, policy decisions,
                     verifier, and owner. If None, a default context is used
                     (empty capabilities, allow all, empty verifier).

        Returns:
            A DecompositionResult.  Its state will be "completed" if the
            decomposition succeeded, or "failed" with an error message
            otherwise.
        """
        ctx = context or DecompositionContext()

        if not isinstance(workflow, WorkflowDefinition):
            return DecompositionResult(
                workflow_id="unknown",
                state="failed",
                error="Input must be a WorkflowDefinition",
            )

        if not workflow.steps:
            return DecompositionResult(
                workflow_id=workflow.workflow_id,
                state="completed",
            )

        result = DecompositionResult(workflow_id=workflow.workflow_id)

        try:
            for step in workflow.steps:
                self._process_step(step, ctx, result)
        except WorkflowDecompositionError as exc:
            result.state = "failed"
            result.error = str(exc)
            return result

        result.state = "completed"
        return result

    # ------------------------------------------------------------------
    # Step processing
    # ------------------------------------------------------------------

    def _process_step(
        self,
        step: WorkflowStep,
        ctx: DecompositionContext,
        result: DecompositionResult,
    ) -> None:
        """Process a single workflow step and add entries to result."""

        # 1. Capability check
        if step.required_capabilities:
            missing = set(step.required_capabilities) - ctx.capabilities
            if missing:
                raise MissingCapabilityError(
                    f"Step '{step.step_id}' requires capabilities {sorted(missing)} "
                    f"that are not present in context"
                )

        # 2. Policy check (if action appears in policy_decisions)
        if step.action in ctx.policy_decisions:
            if not ctx.policy_decisions[step.action]:
                raise PolicyDeniedError(
                    f"Step '{step.step_id}' action '{step.action}' denied by policy"
                )

        # 3. Intent
        result.intents.append(
            DecomposedIntent(
                intent_id=step.step_id,
                goal=step.description,
                owner=ctx.owner,
                priority=0,
                budget=None,
                constraints=list(step.required_capabilities),
            )
        )

        # 4. Instrument
        result.instruments.append(
            DecomposedInstrument(
                instrument_id=f"inst-{step.step_id}",
                name=step.action,
                required_capabilities=list(step.required_capabilities),
                cost=0.0,
            )
        )

        # 5. Approval gate (if needed)
        if step.human_approval:
            result.approval_gates.append(
                ApprovalGate(
                    gate_id=f"approval-{step.step_id}",
                    description=f"Human approval required for step {step.step_id}",
                    required=True,
                )
            )

        # 6. Proof requirements for side effects
        verifier = ctx.default_verifier or "default_verifier"
        for side_effect in step.side_effects:
            result.proof_requirements.append(
                ProofRequirement(
                    proof_id=f"proof-{step.step_id}-{side_effect}",
                    claim=f"Side-effect: {side_effect}",
                    verifier=verifier,
                )
            )

        # 7. State update (from metadata if present)
        if "state_key" in step.metadata:
            result.state_updates.append(
                StateUpdate(
                    capsule_id="workflow",
                    key=step.metadata["state_key"],
                    before_value=step.metadata.get("before"),
                    after_value=step.metadata.get("after"),
                )
            )

        # 8. Rollback entry
        if step.rollback_action:
            result.rollback_plan.append(
                RollbackEntry(
                    rollback_id=f"rollback-{step.step_id}",
                    target_step_id=step.step_id,
                    action=step.rollback_action,
                )
            )


# ---------------------------------------------------------------------------
# Convenience functions for working with decomposition results
# ---------------------------------------------------------------------------

def result_allowed(result: DecompositionResult) -> bool:
    """Return True if the decomposition completed successfully."""
    return result.state == "completed"


def result_approval_required(result: DecompositionResult) -> bool:
    """Return True if any approval gates require human approval."""
    return any(g.required for g in result.approval_gates)


def result_rollback_exists(result: DecompositionResult) -> bool:
    """Return True if a rollback plan is present."""
    return len(result.rollback_plan) > 0


def find_intent_by_id(
    result: DecompositionResult,
    intent_id: str,
) -> Optional[DecomposedIntent]:
    """Find a decomposed intent by its id."""
    for intent in result.intents:
        if intent.intent_id == intent_id:
            return intent
    return None


def find_instrument_by_id(
    result: DecompositionResult,
    instrument_id: str,
) -> Optional[DecomposedInstrument]:
    """Find a decomposed instrument by its id."""
    for instrument in result.instruments:
        if instrument.instrument_id == instrument_id:
            return instrument
    return None
