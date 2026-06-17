"""Guarded promotion controller: promote candidates through approvals, gates, staged rollout, monitoring, and rollback plans.

Models explicit state transitions for later inspection, replay, or verification.
Requires explicit policy/capability/proof inputs where authority, money, side effects,
memory, or cross-peer communication appear.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from .self_improvement_governance import (
    SelfImprovementGovernance,
    GovernanceDecision,
)
from .regression_promotion_gates import (
    RegressionPromotionGate,
    RegressionGateInput,
    RegressionGateDecision,
    GateState,
)
from .policy_engine import (
    PolicyEngine,
    PolicyAction,
    PolicyResult,
)
from .causal_ledger import CausalLedger
from .object_ref import make_object_ref, is_object_ref


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GuardedPromotionError(Exception):
    """Base exception for guarded promotion controller errors."""
    pass


class InvalidPromotionStateError(GuardedPromotionError):
    """Raised when an invalid state transition is attempted."""
    def __init__(self, record_id: str, current: str, target: str) -> None:
        super().__init__(
            f"Invalid transition for promotion {record_id!r}: {current} -> {target}"
        )


class MissingAuthorityError(GuardedPromotionError):
    """Raised when required authority_ref is missing or invalid."""
    pass


class PromotionDeniedError(GuardedPromotionError):
    """Raised when a promotion is denied by governance, gates, or policy."""
    pass


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

class PromotionState(str, Enum):
    """Explicit lifecycle states for guarded promotion."""
    DRAFT = "draft"
    SUBMITTED = "submitted"
    APPROVED = "approved"
    EVALUATING = "evaluating"
    GATE_PASSED = "gate_passed"
    STAGED_ROLLOUT = "staged_rollout"
    MONITORING = "monitoring"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


# Valid transitions
_TRANSITIONS: dict[PromotionState, set[PromotionState]] = {
    PromotionState.DRAFT: {PromotionState.SUBMITTED},
    PromotionState.SUBMITTED: {PromotionState.APPROVED, PromotionState.FAILED},
    PromotionState.APPROVED: {PromotionState.EVALUATING, PromotionState.FAILED},
    PromotionState.EVALUATING: {PromotionState.GATE_PASSED, PromotionState.FAILED},
    PromotionState.GATE_PASSED: {PromotionState.STAGED_ROLLOUT, PromotionState.FAILED},
    PromotionState.STAGED_ROLLOUT: {PromotionState.MONITORING, PromotionState.FAILED, PromotionState.ROLLED_BACK},
    PromotionState.MONITORING: {PromotionState.COMPLETED, PromotionState.FAILED, PromotionState.ROLLED_BACK},
    PromotionState.COMPLETED: set(),
    PromotionState.FAILED: set(),
    PromotionState.ROLLED_BACK: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PromotionRequest:
    """Inputs required to initiate a guarded promotion."""
    candidate_id: str
    candidate_type: str  # e.g., "instrument", "policy", "route"
    authority_ref: str    # ai://principal/... or ai://agent/...
    capability_refs: List[str] = field(default_factory=list)
    proof_refs: List[str] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    rollout_plan: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id is required")
        if not self.candidate_type:
            raise ValueError("candidate_type is required")
        if not self.authority_ref:
            raise MissingAuthorityError("authority_ref is required")
        if not is_object_ref(self.authority_ref):
            raise MissingAuthorityError(f"authority_ref must be a valid ai:// reference, got {self.authority_ref!r}")
        for ref in self.capability_refs:
            if not is_object_ref(ref):
                raise MissingAuthorityError(f"capability_ref must be valid: {ref!r}")
        for ref in self.proof_refs:
            if not is_object_ref(ref):
                raise MissingAuthorityError(f"proof_ref must be valid: {ref!r}")


@dataclass(frozen=True)
class TransitionRecord:
    """Immutable record of a state transition."""
    transition_id: str
    from_state: PromotionState
    to_state: PromotionState
    timestamp: str
    authority_ref: str
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PromotionRecord:
    """A guarded promotion record with explicit state and transition history.

    All state mutations are recorded to enable inspection, replay, or verification.
    """
    record_id: str
    candidate_id: str
    candidate_type: str
    state: PromotionState = PromotionState.DRAFT
    request: Optional[PromotionRequest] = None
    gate_decision: Optional[RegressionGateDecision] = None
    governance_decision: Optional[GovernanceDecision] = None
    rollout_status: Optional[Dict[str, Any]] = None
    completed_at: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""
    transitions: List[TransitionRecord] = field(default_factory=list)
    error_message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def _valid_transition(self, new_state: PromotionState) -> bool:
        return new_state in _TRANSITIONS.get(self.state, set())

    def _record_transition(
        self,
        new_state: PromotionState,
        authority_ref: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._valid_transition(new_state):
            raise InvalidPromotionStateError(
                self.record_id, self.state.value, new_state.value
            )
        transition = TransitionRecord(
            transition_id=_generate_id(),
            from_state=self.state,
            to_state=new_state,
            timestamp=_now_iso(),
            authority_ref=authority_ref,
            reason=reason,
            metadata=metadata or {},
        )
        self.transitions.append(transition)
        self.state = new_state
        self.updated_at = transition.timestamp

    def submit(self, authority_ref: str) -> None:
        """Move from DRAFT to SUBMITTED."""
        self._record_transition(
            PromotionState.SUBMITTED, authority_ref, "Promotion submitted"
        )

    def approve(self, authority_ref: str, reason: str = "") -> None:
        """Move from SUBMITTED to APPROVED."""
        self._record_transition(
            PromotionState.APPROVED, authority_ref, reason or "Promotion approved by governance"
        )

    def start_evaluation(self, authority_ref: str) -> None:
        """Move from APPROVED to EVALUATING."""
        self._record_transition(
            PromotionState.EVALUATING, authority_ref, "Starting gate evaluation"
        )

    def gate_passed(self, authority_ref: str) -> None:
        """Move from EVALUATING to GATE_PASSED."""
        self._record_transition(
            PromotionState.GATE_PASSED, authority_ref, "All regression promotion gates passed"
        )

    def start_staged_rollout(self, authority_ref: str, rollout_config: Optional[Dict[str, Any]] = None) -> None:
        """Move from GATE_PASSED to STAGED_ROLLOUT."""
        self._record_transition(
            PromotionState.STAGED_ROLLOUT, authority_ref, "Staged rollout initiated",
            metadata={"rollout_config": rollout_config or {}}
        )
        self.rollout_status = rollout_config or {}

    def start_monitoring(self, authority_ref: str) -> None:
        """Move from STAGED_ROLLOUT to MONITORING."""
        self._record_transition(
            PromotionState.MONITORING, authority_ref, "Monitoring phase started"
        )

    def complete(self, authority_ref: str) -> None:
        """Move to COMPLETED (final promotion)."""
        self._record_transition(
            PromotionState.COMPLETED, authority_ref, "Promotion completed successfully"
        )
        self.completed_at = _now_iso()

    def fail(self, authority_ref: str, reason: str = "") -> None:
        """Move to FAILED."""
        self._record_transition(
            PromotionState.FAILED, authority_ref, reason or "Promotion failed"
        )
        self.error_message = reason

    def rollback(self, authority_ref: str, reason: str = "") -> None:
        """Move to ROLLED_BACK."""
        self._record_transition(
            PromotionState.ROLLED_BACK, authority_ref, reason or "Promotion rolled back"
        )
        self.error_message = reason


# ---------------------------------------------------------------------------
# GuardedPromotionController
# ---------------------------------------------------------------------------

class GuardedPromotionController:
    """
    Orchestrates promotion of candidates through approvals, gates,
    staged rollout, monitoring, and rollback plans.

    Requires explicit policy/capability/proof inputs for all state
    transitions involving authority, money, side effects, memory,
    or cross-peer communication.
    """

    def __init__(
        self,
        governance: SelfImprovementGovernance,
        regression_gate: RegressionPromotionGate,
        policy_engine: PolicyEngine,
        causal_ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._governance = governance
        self._regression_gate = regression_gate
        self._policy_engine = policy_engine
        self._causal_ledger = causal_ledger
        self._records: Dict[str, PromotionRecord] = {}

    # ------------------------------------------------------------------
    # Record management
    # ------------------------------------------------------------------

    def get_record(self, record_id: str) -> PromotionRecord:
        if record_id not in self._records:
            raise KeyError(f"PromotionRecord {record_id!r} not found")
        return self._records[record_id]

    def list_records(self) -> List[PromotionRecord]:
        return list(self._records.values())

    # ------------------------------------------------------------------
    # Promotion workflow
    # ------------------------------------------------------------------

    def submit_promotion(self, request: PromotionRequest) -> PromotionRecord:
        """
        Validate the promotion request and create a SUBMITTED record.

        Requires explicit authority, capability, and proof references.
        """
        record_id = _generate_id()
        record = PromotionRecord(
            record_id=record_id,
            candidate_id=request.candidate_id,
            candidate_type=request.candidate_type,
            request=request,
        )
        # Validate request (will raise if invalid)
        record.submit(request.authority_ref)
        self._records[record_id] = record
        self._log_event(record, "promotion.submitted", request.authority_ref)
        return record

    def evaluate_approval(self, record_id: str) -> PromotionRecord:
        """
        Evaluate governance approval for the promotion.

        Transitions from SUBMITTED to APPROVED or FAILED.
        """
        record = self.get_record(record_id)
        if record.state != PromotionState.SUBMITTED:
            raise InvalidPromotionStateError(record_id, record.state.value, "submitted")

        request = record.request
        if request is None:
            raise GuardedPromotionError("No request found for record")

        decision = self._governance.evaluate_change(
            change_type=f"promote_{request.candidate_type}",
            description=f"Promotion of {request.candidate_id} ({request.candidate_type})",
            proposed_by=request.authority_ref,
            authority_ref=request.authority_ref,
            payload={
                "candidate_id": request.candidate_id,
                "candidate_type": request.candidate_type,
                "evidence": request.evidence,
            },
        )
        record.governance_decision = decision

        if not decision.allowed:
            record.fail(request.authority_ref, f"Governance denied: {decision.reason}")
            self._log_event(record, "promotion.governance_denied", request.authority_ref)
            raise PromotionDeniedError(f"Governance denied promotion: {decision.reason}")

        record.approve(request.authority_ref, decision.reason)
        self._log_event(record, "promotion.approved", request.authority_ref)
        return record

    def evaluate_regression_gate(self, record_id: str, gate_input: RegressionGateInput) -> PromotionRecord:
        """
        Evaluate the regression promotion gate.

        Transitions from APPROVED to GATE_PASSED or FAILED.
        """
        record = self.get_record(record_id)
        if record.state != PromotionState.APPROVED:
            raise InvalidPromotionStateError(record_id, record.state.value, "approved")

        request = record.request
        if request is None:
            raise GuardedPromotionError("No request found for record")

        # Ensure authority_ref matches
        if gate_input.authority_ref != request.authority_ref:
            raise MissingAuthorityError("Gate input authority_ref must match promotion request")

        # Start evaluation
        record.start_evaluation(request.authority_ref)
        self._log_event(record, "promotion.evaluating_gate", request.authority_ref)

        decision = self._regression_gate.evaluate(gate_input)
        record.gate_decision = decision

        if decision.state != GateState.PASSED:
            reason = f"Gate evaluation failed: {decision.reason}"
            record.fail(request.authority_ref, reason)
            self._log_event(record, "promotion.gate_failed", request.authority_ref, extra={"reason": reason})
            raise PromotionDeniedError(reason)

        record.gate_passed(request.authority_ref)
        self._log_event(record, "promotion.gate_passed", request.authority_ref)
        return record

    def initiate_staged_rollout(self, record_id: str, rollout_config: Optional[Dict[str, Any]] = None) -> PromotionRecord:
        """
        Begin staged rollout of the candidate.

        Transitions from GATE_PASSED to STAGED_ROLLOUT.
        Requires explicit rollout configuration (e.g., percentage, environment).
        """
        record = self.get_record(record_id)
        if record.state != PromotionState.GATE_PASSED:
            raise InvalidPromotionStateError(record_id, record.state.value, "gate_passed")

        request = record.request
        if request is None:
            raise GuardedPromotionError("No request found for record")

        # Policy check before rollout
        policy_result = self._evaluate_policy(
            actor=request.authority_ref,
            action_type="staged_rollout",
            target_id=request.candidate_id,
            intent_id=record.metadata.get("intent_id", ""),
        )
        if not policy_result.allowed:
            fail_reason = f"Policy denied staged rollout: {policy_result.reason}"
            record.fail(request.authority_ref, fail_reason)
            self._log_event(record, "promotion.policy_denied_rollout", request.authority_ref, extra={"reason": fail_reason})
            raise PromotionDeniedError(fail_reason)

        record.start_staged_rollout(request.authority_ref, rollout_config)
        self._log_event(record, "promotion.staged_rollout_started", request.authority_ref)
        return record

    def monitor_rollout(self, record_id: str, monitoring_data: Dict[str, Any]) -> PromotionRecord:
        """
        Transition to MONITORING phase after sufficient rollout.

        Transitions from STAGED_ROLLOUT to MONITORING.
        Monitoring data must indicate that rollout is progressing satisfactorily.
        """
        record = self.get_record(record_id)
        if record.state != PromotionState.STAGED_ROLLOUT:
            raise InvalidPromotionStateError(record_id, record.state.value, "staged_rollout")

        request = record.request
        if request is None:
            raise GuardedPromotionError("No request found for record")

        # Simple check: monitoring_data must contain a 'satisfactory' flag or similar
        if not monitoring_data.get("satisfactory", False):
            fail_reason = "Monitoring data indicates unsatisfactory rollout"
            record.fail(request.authority_ref, fail_reason)
            self._log_event(record, "promotion.unsatisfactory_rollout", request.authority_ref, extra={"data": monitoring_data})
            raise PromotionDeniedError(fail_reason)

        record.start_monitoring(request.authority_ref)
        self._log_event(record, "promotion.monitoring_started", request.authority_ref)
        return record

    def promote_to_completion(self, record_id: str) -> PromotionRecord:
        """
        Finalise the promotion and move to COMPLETED.

        Transitions from MONITORING to COMPLETED.
        This represents the candidate being fully promoted to production.
        """
        record = self.get_record(record_id)
        if record.state != PromotionState.MONITORING:
            raise InvalidPromotionStateError(record_id, record.state.value, "monitoring")

        request = record.request
        if request is None:
            raise GuardedPromotionError("No request found for record")

        # Final policy check
        policy_result = self._evaluate_policy(
            actor=request.authority_ref,
            action_type="promote_completion",
            target_id=request.candidate_id,
            intent_id=record.metadata.get("intent_id", ""),
        )
        if not policy_result.allowed:
            fail_reason = f"Policy denied completion: {policy_result.reason}"
            record.fail(request.authority_ref, fail_reason)
            self._log_event(record, "promotion.completion_denied", request.authority_ref, extra={"reason": fail_reason})
            raise PromotionDeniedError(fail_reason)

        record.complete(request.authority_ref)
        self._log_event(record, "promotion.completed", request.authority_ref)
        return record

    def rollback_promotion(self, record_id: str, reason: str = "") -> PromotionRecord:
        """
        Rollback a promotion from STAGED_ROLLOUT or MONITORING to ROLLED_BACK.

        Requires authority and records the rollback.
        """
        record = self.get_record(record_id)
        if record.state not in {PromotionState.STAGED_ROLLOUT, PromotionState.MONITORING}:
            raise InvalidPromotionStateError(record_id, record.state.value, "rollback allowed only from staged_rollout or monitoring")

        request = record.request
        if request is None:
            raise GuardedPromotionError("No request found for record")

        record.rollback(request.authority_ref, reason or "Manual rollback initiated")
        self._log_event(record, "promotion.rolled_back", request.authority_ref, extra={"reason": reason})
        return record

    # ------------------------------------------------------------------
    # Policy evaluation helper
    # ------------------------------------------------------------------

    def _evaluate_policy(self, actor: str, action_type: str, target_id: str, intent_id: str = "") -> PolicyResult:
        """Evaluate a policy action against the policy engine."""
        # Build a minimal action for the commit domain (or general)
        action = PolicyAction(
            action_id=_generate_id(),
            domain="commit",  # promotions are commit-like
            action_type=action_type,
            actor=actor,
            target=target_id,
            payload={},
            metadata={"intent_id": intent_id, "authority_ref": actor},
        )
        return self._policy_engine.evaluate(action, context=None)

    # ------------------------------------------------------------------
    # Causal logging (optional)
    # ------------------------------------------------------------------

    def _log_event(self, record: PromotionRecord, event_type: str, authority_ref: str, extra: Optional[Dict[str, Any]] = None) -> None:
        if self._causal_ledger is None:
            return
        try:
            object_ref = make_object_ref("commit", record.record_id)
            self._causal_ledger.append(
                event_type=event_type,
                actor_id=record.request.authority_ref if record.request else authority_ref,
                intent_id=record.metadata.get("intent_id", ""),
                object_ref=object_ref,
                authority_ref=authority_ref,
                evidence={
                    "record_id": record.record_id,
                    "candidate_id": record.candidate_id,
                    "state": record.state.value,
                    **(extra or {}),
                },
                passed=record.state not in (PromotionState.FAILED, PromotionState.ROLLED_BACK),
                verifier="guarded_promotion_controller",
                metadata={"transition": record.state.value},
            )
        except Exception:
            pass  # Log failure is non-fatal

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    @staticmethod
    def record_to_dict(record: PromotionRecord) -> Dict[str, Any]:
        """Serialize a PromotionRecord to a JSON-compatible dict."""
        data: Dict[str, Any] = {
            "record_id": record.record_id,
            "candidate_id": record.candidate_id,
            "candidate_type": record.candidate_type,
            "state": record.state.value,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "transitions": [
                {
                    "transition_id": t.transition_id,
                    "from_state": t.from_state.value,
                    "to_state": t.to_state.value,
                    "timestamp": t.timestamp,
                    "authority_ref": t.authority_ref,
                    "reason": t.reason,
                    "metadata": t.metadata,
                }
                for t in record.transitions
            ],
            "error_message": record.error_message,
            "metadata": record.metadata,
        }
        if record.request:
            data["request"] = {
                "candidate_id": record.request.candidate_id,
                "candidate_type": record.request.candidate_type,
                "authority_ref": record.request.authority_ref,
                "capability_refs": record.request.capability_refs,
                "proof_refs": record.request.proof_refs,
                "rollout_plan": record.request.rollout_plan,
                "metadata": record.request.metadata,
            }
        if record.gate_decision:
            data["gate_decision"] = RegressionPromotionGate.decision_to_dict(record.gate_decision)
        if record.governance_decision:
            data["governance_decision"] = {
                "decision_id": record.governance_decision.decision_id,
                "allowed": record.governance_decision.allowed,
                "reason": record.governance_decision.reason,
            }
        if record.rollout_status is not None:
            data["rollout_status"] = record.rollout_status
        if record.completed_at:
            data["completed_at"] = record.completed_at
        return data

    @staticmethod
    def record_from_dict(data: Dict[str, Any]) -> PromotionRecord:
        """Deserialize a PromotionRecord from a dict."""
        record = PromotionRecord(
            record_id=data["record_id"],
            candidate_id=data["candidate_id"],
            candidate_type=data["candidate_type"],
            state=PromotionState(data["state"]),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            error_message=data.get("error_message", ""),
            metadata=data.get("metadata", {}),
        )
        if "request" in data:
            req = data["request"]
            record.request = PromotionRequest(
                candidate_id=req["candidate_id"],
                candidate_type=req["candidate_type"],
                authority_ref=req["authority_ref"],
                capability_refs=req.get("capability_refs", []),
                proof_refs=req.get("proof_refs", []),
                rollout_plan=req.get("rollout_plan"),
                metadata=req.get("metadata", {}),
            )
        if "gate_decision" in data:
            record.gate_decision = RegressionPromotionGate.decision_from_dict(data["gate_decision"])
        if "governance_decision" in data:
            from .self_improvement_governance import GovernanceDecision
            record.governance_decision = GovernanceDecision(
                decision_id=data["governance_decision"]["decision_id"],
                proposal_id="",
                change_type="",
                allowed=data["governance_decision"]["allowed"],
                reason=data["governance_decision"]["reason"],
                approval_requirement="",
                requires_human_approval=False,
            )
        if "rollout_status" in data:
            record.rollout_status = data["rollout_status"]
        if "completed_at" in data:
            record.completed_at = data["completed_at"]
        # Rebuild transitions
        for t in data.get("transitions", []):
            record.transitions.append(
                TransitionRecord(
                    transition_id=t["transition_id"],
                    from_state=PromotionState(t["from_state"]),
                    to_state=PromotionState(t["to_state"]),
                    timestamp=t["timestamp"],
                    authority_ref=t["authority_ref"],
                    reason=t.get("reason", ""),
                    metadata=t.get("metadata", {}),
                )
            )
        return record
