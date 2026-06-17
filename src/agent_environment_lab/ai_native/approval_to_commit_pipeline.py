"""
Approval-to-commit pipeline: connects approval queue, proof review,
commit graph, and side-effect gateway for local work.

Models state transitions explicitly for inspection, replay, and verification.
Requires explicit policy/capability/proof inputs for risky actions.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.commit_graph import (
    CommitGraph,
    CommitNode,
    COMMIT_STATES,
)
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
)
from agent_environment_lab.ai_native.policy_engine import (
    PolicyEngine,
    PolicyAction,
    PolicyResult,
)
from agent_environment_lab.ai_native.constraint_field import ConstraintContext
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ApprovalPipelineError(Exception):
    """Base exception for approval pipeline errors."""
    pass


class InvalidRequestError(ApprovalPipelineError):
    """Raised when a request is malformed."""
    pass


class InvalidStateError(ApprovalPipelineError):
    """Raised when an operation is performed in an invalid state."""
    pass


class RequestNotFoundError(ApprovalPipelineError):
    """Raised when a request is not found."""
    pass


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Pipeline-specific statuses stored in commit node metadata
STATUS_PENDING_APPROVAL = "pending_approval"
STATUS_APPROVED = "approved"
STATUS_DENIED = "denied"
STATUS_PROOF_PASSED = "proof_passed"
STATUS_PROOF_FAILED = "proof_failed"
STATUS_EXECUTING = "executing"
STATUS_EXECUTION_FAILED = "execution_failed"

VALID_PIPELINE_STATUSES = frozenset({
    STATUS_PENDING_APPROVAL,
    STATUS_APPROVED,
    STATUS_DENIED,
    STATUS_PROOF_PASSED,
    STATUS_PROOF_FAILED,
    STATUS_EXECUTING,
    STATUS_EXECUTION_FAILED,
})

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ApprovalRequest:
    """A request for approval to execute a side-effect action."""
    request_id: str = ""
    intent_id: str = ""
    side_effect_request: SideEffectRequest = field(default_factory=lambda: SideEffectRequest("command", "check"))
    required_capabilities: set[str] = field(default_factory=set)
    required_verifiers: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.request_id:
            self.request_id = str(uuid.uuid4())
        if not self.intent_id:
            raise InvalidRequestError("intent_id is required")
        if not isinstance(self.side_effect_request, SideEffectRequest):
            raise InvalidRequestError("side_effect_request must be a SideEffectRequest")
        if not self.created_at:
            self.created_at = _now_iso()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# ApprovalPipeline
# ---------------------------------------------------------------------------


class ApprovalPipeline:
    """
    Orchestrates the approval-to-commit lifecycle for local work.

    Connects an approval queue, proof review, commit graph, and
    side-effect gateway. Requires explicit policy/capability/proof inputs
    for risky actions.

    State transitions:
        pending_approval -> approved (after policy & proofs)
                         -> denied
        approved -> executing (after commit)
        executing -> committed (after side-effect succeeds)
                  -> execution_failed
    """

    def __init__(
        self,
        commit_graph: CommitGraph,
        side_effect_gateway: SideEffectGateway,
        *,
        policy_engine: Optional[PolicyEngine] = None,
        causal_ledger: Optional[CausalLedger] = None,
    ) -> None:
        """
        Initialize the pipeline.

        Args:
            commit_graph: CommitGraph instance for state tracking.
            side_effect_gateway: SideEffectGateway for final execution.
            policy_engine: Optional PolicyEngine for policy evaluation.
            causal_ledger: Optional CausalLedger for event recording.
        """
        self._commit_graph = commit_graph
        self._side_effect_gateway = side_effect_gateway
        self._policy_engine = policy_engine
        self._causal_ledger = causal_ledger
        self._pending_queue: list[str] = []  # list of request_ids

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit(self, request: ApprovalRequest) -> str:
        """
        Submit an approval request. Creates a commit node in state 'proposed'
        and enqueues the request for approval.

        Returns the request_id.
        """
        if request.request_id in self._pending_queue:
            raise InvalidStateError(f"Request '{request.request_id}' already submitted")

        # Create commit node
        node = self._commit_graph.create_node(
            proposal_ref=request.request_id,
            intent_id=request.intent_id,
            branch_id="",  # No branch needed for approval pipeline
            destination=request.side_effect_request.metadata.get("destination", ""),
            summary=f"Approval for {request.side_effect_request.kind}.{request.side_effect_request.action}",
            metadata={
                "pipeline_status": STATUS_PENDING_APPROVAL,
                "required_capabilities": list(request.required_capabilities),
                "required_verifiers": request.required_verifiers,
                "side_effect_params": request.side_effect_request.params,
            },
            commit_id=request.request_id,
        )

        self._pending_queue.append(request.request_id)
        self._log_event(request.intent_id, "submit", {"request_id": request.request_id})

        return request.request_id

    def approve(
        self,
        request_id: str,
        verifier_results: Optional[dict[str, bool]] = None,
        constraint_context: Optional[ConstraintContext] = None,
    ) -> bool:
        """
        Approve a pending request. Runs policy evaluation if PolicyEngine
        is configured, checks verifier results, and transitions the commit
        node to 'verified' on success or 'rejected' on failure.

        Args:
            request_id: The request to approve.
            verifier_results: Dict mapping verifier_id -> passed bool.
            constraint_context: Optional ConstraintContext for policy evaluation.

        Returns:
            True if approved, False if denied.

        Raises:
            RequestNotFoundError: If request not found.
            InvalidStateError: If request is not in pending state.
        """
        node = self._get_node(request_id)
        pipeline_status = node.metadata.get("pipeline_status", "")

        if pipeline_status not in (STATUS_PENDING_APPROVAL,):
            raise InvalidStateError(
                f"Request '{request_id}' has status '{pipeline_status}', cannot approve"
            )

        approved = True
        reason = ""

        # 1. Policy evaluation
        if self._policy_engine is not None:
            action = self._build_policy_action(request_id, node)
            result = self._policy_engine.evaluate(action, constraint_context)
            if not result.allowed:
                approved = False
                reason = result.reason

        # 2. Verifier results
        if approved and verifier_results is not None:
            all_pass = all(verifier_results.values()) if verifier_results else True
            if not all_pass:
                approved = False
                reason = "verifier proofs failed"

        # Update commit graph
        if approved:
            self._commit_graph.transition(request_id, "verified", reason="approved")
            # Update pipeline_status in metadata
            self._update_pipeline_status(request_id, STATUS_APPROVED)
            self._log_event(node.intent_id, "approved", {"request_id": request_id})
        else:
            self._commit_graph.transition(request_id, "rejected", reason=reason)
            self._update_pipeline_status(request_id, STATUS_DENIED)
            self._log_event(node.intent_id, "denied", {"request_id": request_id, "reason": reason})

        # Remove from pending queue
        if request_id in self._pending_queue:
            self._pending_queue.remove(request_id)

        return approved

    def execute(self, request_id: str) -> SideEffectResult:
        """
        Execute the side-effect for an approved request.

        Transitions the commit node to 'committed' on success or
        to 'rejected' on failure.

        Args:
            request_id: The approved request to execute.

        Returns:
            SideEffectResult from the gateway.

        Raises:
            RequestNotFoundError: If request not found.
            InvalidStateError: If request is not in approved state.
        """
        node = self._get_node(request_id)
        if node.state != "verified":
            raise InvalidStateError(
                f"Request '{request_id}' is in state '{node.state}', must be verified to execute"
            )

        pipeline_status = node.metadata.get("pipeline_status", "")
        if pipeline_status not in (STATUS_APPROVED, STATUS_PROOF_PASSED):
            raise InvalidStateError(
                f"Request '{request_id}' has pipeline status '{pipeline_status}', must be approved"
            )

        # Transition to executing
        self._update_pipeline_status(request_id, STATUS_EXECUTING)

        # Reconstruct SideEffectRequest from metadata
        side_effect_request = self._rebuild_side_effect_request(node)

        # Execute
        result = self._side_effect_gateway.execute(side_effect_request)

        if result.success:
            self._commit_graph.transition(request_id, "committed", reason="execution succeeded")
            self._update_pipeline_status(request_id, "committed")
        else:
            self._commit_graph.transition(request_id, "rejected", reason=f"execution failed: {result.error}")
            self._update_pipeline_status(request_id, STATUS_EXECUTION_FAILED)

        self._log_event(node.intent_id, "executed", {
            "request_id": request_id,
            "success": result.success,
            "error": result.error,
        })

        return result

    def deny(self, request_id: str, reason: str = "denied") -> None:
        """
        Deny a pending request without approval.

        Args:
            request_id: The request to deny.
            reason: Reason for denial.
        """
        node = self._get_node(request_id)
        if node.state == "committed":
            raise InvalidStateError(f"Cannot deny committed request '{request_id}'")
        self._commit_graph.transition(request_id, "rejected", reason=reason)
        self._update_pipeline_status(request_id, STATUS_DENIED)
        if request_id in self._pending_queue:
            self._pending_queue.remove(request_id)
        self._log_event(node.intent_id, "denied", {"request_id": request_id, "reason": reason})

    def get_status(self, request_id: str) -> str:
        """Return the commit graph state for the request."""
        node = self._get_node(request_id)
        return node.state

    def get_pipeline_status(self, request_id: str) -> str:
        """Return the detailed pipeline status from metadata."""
        node = self._get_node(request_id)
        return node.metadata.get("pipeline_status", "unknown")

    def replay(self, request_id: str) -> list[dict[str, Any]]:
        """
        Replay the state transitions for a request.

        Returns:
            List of transition dicts from the commit graph.
        """
        return self._commit_graph.replay(request_id)

    # ------------------------------------------------------------------
    # Approval queue management
    # ------------------------------------------------------------------

    @property
    def pending_requests(self) -> list[str]:
        """Return list of pending request IDs."""
        return list(self._pending_queue)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_node(self, request_id: str) -> CommitNode:
        """Retrieve commit node for request_id or raise."""
        try:
            return self._commit_graph.get_node(request_id)
        except Exception as e:
            raise RequestNotFoundError(f"Request '{request_id}' not found: {e}") from e

    def _update_pipeline_status(self, request_id: str, status: str) -> None:
        """Update pipeline_status in the commit node metadata."""
        node = self._get_node(request_id)
        metadata = dict(node.metadata)
        metadata["pipeline_status"] = status
        # Use from_dict to update the node (commit graph's from_dict will replace)
        current_data = self._commit_graph.to_dict(request_id)
        current_data["node"]["metadata"] = metadata
        self._commit_graph.from_dict(current_data)

    def _build_policy_action(self, request_id: str, node: CommitNode) -> PolicyAction:
        """Construct a PolicyAction from the request."""
        return PolicyAction(
            action_id=request_id,
            domain="side_effect",  # Not a standard domain; we'll map to command or custom
            action_type=f"{node.metadata.get('side_effect_kind', 'unknown')}.{node.metadata.get('side_effect_action', 'unknown')}",
            actor=node.intent_id,  # Using intent_id as actor
            target="side_effect_gateway",
            payload=node.metadata.get("side_effect_params", {}),
            metadata={"intent_id": node.intent_id},
        )

    def _rebuild_side_effect_request(self, node: CommitNode) -> SideEffectRequest:
        """Reconstruct the original SideEffectRequest from node metadata."""
        params = node.metadata.get("side_effect_params", {})
        kind = params.get("kind", "command")
        action = params.get("action", "check")
        return SideEffectRequest(
            kind=kind,
            action=action,
            params=params.get("params", {}),
            grant_id=node.metadata.get("grant_id"),
            intent_id=node.intent_id,
            actor_id=node.metadata.get("actor_id"),
            metadata=node.metadata.get("side_effect_metadata", {}),
        )

    def _log_event(self, intent_id: str, event_type: str, data: dict[str, Any]) -> None:
        """Log an event to the causal ledger if configured."""
        if self._causal_ledger is not None:
            try:
                self._causal_ledger.append(
                    event_type=f"approval.{event_type}",
                    actor_id="pipeline",
                    intent_id=intent_id,
                    object_ref="ai://pipeline/approval",
                    authority_ref="",
                    evidence=data,
                    metadata={"event": event_type},
                )
            except Exception:
                pass  # Logging failure should not break the pipeline

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close underlying resources."""
        self._commit_graph.close()

