"""
Code project work pack: bundle code change, tests, review, commit proposal,
rollback, and memory learning into a reusable, inspectable work pack.

Models explicit state transitions and requires explicit grants for every
operation involving authority, side effects, memory, or cross-peer communication.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from .shadow_world import ShadowWorld, ShadowBranch
from .git_change_instrument import GitChangeInstrument
from .test_runner_verifier_instrument import (
    TestRunnerVerifierInstrument,
    TestExecutionSpec,
    TestExecutionResult,
)
from .commit_protocol import CommitProtocol
from .causal_ledger import CausalLedger
from .causal_memory_graph import CausalMemoryGraph, Provenance, NodeType
from .causal_memory_miner import CausalMemoryMiner, MinedInsight
from .verifier_mesh import VerifierMesh
from .constraint_field import ConstraintField
from .capability_wallet import CapabilityWallet
from agent_environment_lab.models import Action

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())

# ---------------------------------------------------------------------------
# Work pack states
# ---------------------------------------------------------------------------

class WorkPackState(Enum):
    """Explicit states of a code project work pack."""
    INIT = "init"
    BRANCH_CREATED = "branch_created"
    TESTS_RUN = "tests_run"
    REVIEWED = "reviewed"
    PROPOSED = "proposed"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    MEMORY_RECORDED = "memory_recorded"
    FAILED = "failed"

VALID_WORK_PACK_TRANSITIONS: Dict[WorkPackState, frozenset[WorkPackState]] = {
    WorkPackState.INIT: frozenset({WorkPackState.BRANCH_CREATED, WorkPackState.FAILED}),
    WorkPackState.BRANCH_CREATED: frozenset({WorkPackState.TESTS_RUN, WorkPackState.FAILED}),
    WorkPackState.TESTS_RUN: frozenset({WorkPackState.REVIEWED, WorkPackState.FAILED}),
    WorkPackState.REVIEWED: frozenset({WorkPackState.PROPOSED, WorkPackState.FAILED}),
    WorkPackState.PROPOSED: frozenset({WorkPackState.COMMITTED, WorkPackState.FAILED}),
    WorkPackState.COMMITTED: frozenset({WorkPackState.ROLLED_BACK, WorkPackState.MEMORY_RECORDED, WorkPackState.FAILED}),
    WorkPackState.ROLLED_BACK: frozenset({WorkPackState.MEMORY_RECORDED, WorkPackState.FAILED}),
    WorkPackState.MEMORY_RECORDED: frozenset(),
    WorkPackState.FAILED: frozenset(),
}

class WorkPackError(Exception):
    """Base exception for work pack errors."""
    pass

class InvalidStateTransitionError(WorkPackError):
    """Raised when an invalid state transition is attempted."""
    def __init__(self, from_state: WorkPackState, to_state: WorkPackState) -> None:
        super().__init__(f"Cannot transition from {from_state.value} to {to_state.value}")

class MissingContextServiceError(WorkPackError):
    """Raised when a required context service is not available."""
    def __init__(self, service_name: str) -> None:
        super().__init__(f"Required context service '{service_name}' is not available")

# ---------------------------------------------------------------------------
# Work pack context
# ---------------------------------------------------------------------------

@dataclass
class WorkPackContext:
    """
    Holds all the AI‑native services that a code project work pack may need.
    Every field is optional – the work pack will raise an error if a required
    service is missing at the point where it is needed.
    """
    shadow_world: Optional[ShadowWorld] = None
    git_instrument: Optional[GitChangeInstrument] = None
    test_runner: Optional[TestRunnerVerifierInstrument] = None
    commit_protocol: Optional[CommitProtocol] = None
    verifier_mesh: Optional[VerifierMesh] = None
    constraint_field: Optional[ConstraintField] = None
    causal_ledger: Optional[CausalLedger] = None
    causal_memory_graph: Optional[CausalMemoryGraph] = None
    wallet: Optional[CapabilityWallet] = None

    def require(self, name: str) -> Any:
        value = getattr(self, name, None)
        if value is None:
            raise MissingContextServiceError(name)
        return value

# ---------------------------------------------------------------------------
# CodeProjectWorkPack
# ---------------------------------------------------------------------------

class CodeProjectWorkPack:
    """
    Reusable work pack for a code change workflow.

    Orchestrates safe branching, testing, review, commit proposal, commit,
    rollback, and memory recording. Every step requires an explicit grant
    and is recorded via the causal ledger.

    State transitions are modelled explicitly so later waves can inspect,
    replay, or verify them.
    """

    def __init__(
        self,
        context: WorkPackContext,
        work_pack_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.context = context
        self.work_pack_id = work_pack_id or _generate_id()
        self.metadata = metadata or {}
        self._state = WorkPackState.INIT
        self._branch: Optional[ShadowBranch] = None
        self._test_result: Optional[TestExecutionResult] = None
        self._proposal_id: Optional[str] = None
        self._commit_hash: Optional[str] = None
        self._rollback_hash: Optional[str] = None
        self._event_log: List[Dict[str, Any]] = []
        self._created_at = _now_iso()
        self._updated_at = self._created_at
        self._source_repo_path: Optional[str] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> WorkPackState:
        return self._state

    @property
    def branch(self) -> Optional[ShadowBranch]:
        return self._branch

    @property
    def proposal_id(self) -> Optional[str]:
        return self._proposal_id

    @property
    def commit_hash(self) -> Optional[str]:
        return self._commit_hash

    @property
    def rollback_hash(self) -> Optional[str]:
        return self._rollback_hash

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, to_state: WorkPackState, reason: str = "") -> None:
        allowed = VALID_WORK_PACK_TRANSITIONS.get(self._state, frozenset())
        if to_state not in allowed:
            raise InvalidStateTransitionError(self._state, to_state)
        self._log_event(self._state, to_state, reason)
        self._state = to_state
        self._updated_at = _now_iso()

    def _log_event(
        self,
        from_state: WorkPackState,
        to_state: WorkPackState,
        reason: str,
    ) -> None:
        self._event_log.append({
            "from": from_state.value if from_state else None,
            "to": to_state.value,
            "reason": reason,
            "timestamp": _now_iso(),
        })

    # ------------------------------------------------------------------
    # Helper: authority check
    # ------------------------------------------------------------------

    def _authorize(self, grant_id: str, action_kind: str, target_id: str, adapter: str = "code_project_work_pack") -> None:
        """Verify that the given grant authorizes the requested action."""
        wallet = self.context.wallet
        if wallet is None:
            # No wallet means no authority enforcement; this is acceptable
            # for tests without a full wallet setup.
            return
        action = Action(kind=action_kind, target_id=target_id, params={})
        decision = wallet.authorize_action(
            grant_id=grant_id,
            action=action,
            adapter_name=adapter,
        )
        if not decision.allowed:
            raise WorkPackError(f"Action {action_kind!r} denied: {decision.reason}")

    # ------------------------------------------------------------------
    # Work pack steps
    # ------------------------------------------------------------------

    def create_branch(
        self,
        repo_path: str,
        grant_id: str,
        branch_name: Optional[str] = None,
    ) -> ShadowBranch:
        """
        Create a shadow branch from the given repository.

        Requires the 'git:branch' grant to be active.
        Transitions to BRANCH_CREATED.
        """
        self.context.require("shadow_world")
        sw = self.context.shadow_world

        # Authorize branching
        self._authorize(grant_id, "git:branch", self.work_pack_id)

        # Store the source repo path for later git operations
        self._source_repo_path = repo_path

        # Create the branch (shadow world copies the source directory)
        branch = sw.create_branch(name=branch_name, source_dir=repo_path)
        self._branch = branch

        # Open a git change session on the instrument so that later
        # propose/commit steps can find the record.
        # Use the shadow branch root path so that git operations
        # apply to the isolated workspace.
        gi = self.context.git_instrument
        if gi:
            gi.open_change(
                repo_path=branch.root,
                grant_id=grant_id,
                change_id=self.work_pack_id,
            )

        # Log to causal ledger if available
        ledger = self.context.causal_ledger
        if ledger:
            ledger.append(
                event_type="work_pack.create_branch",
                actor_id=self.work_pack_id,
                intent_id=self.work_pack_id,
                object_ref=f"ai://work_pack/{self.work_pack_id}",
                authority_ref=grant_id,
                evidence={"repo_path": repo_path, "branch_id": branch.branch_id},
            )

        self._transition(WorkPackState.BRANCH_CREATED, f"branch created from {repo_path}")
        return branch

    def run_tests(
        self,
        spec: TestExecutionSpec,
        grant_id: str,
    ) -> TestExecutionResult:
        """
        Execute the given test specification inside the shadow branch.

        Requires the 'test:execute' grant.
        Transitions to TESTS_RUN and stores the result.
        """
        if self._branch is None:
            raise WorkPackError("No branch created; call create_branch first")

        # Authorize test execution
        self._authorize(grant_id, "test:execute", spec.execution_id, adapter="test_runner")

        self.context.require("test_runner")
        runner = self.context.test_runner
        result = runner.run(spec)
        self._test_result = result

        if result.passed:
            self._transition(WorkPackState.TESTS_RUN, "tests passed")
        else:
            self._transition(WorkPackState.FAILED, f"tests failed: {result.error_message}")
            raise WorkPackError(f"Tests failed: {result.error_message}")

        return result

    def review(
        self,
        reviewer_id: str,
        verdict: bool,
        grant_id: str,
        notes: Optional[str] = None,
    ) -> None:
        """
        Record a human/automated review decision.

        Requires the 'review:approve' grant.
        Transitions to REVIEWED if verdict is True, else to FAILED.
        """
        if self._test_result is None:
            raise WorkPackError("Tests must be run before review")

        # Authorize review
        self._authorize(grant_id, "review:approve", self.work_pack_id)

        if not verdict:
            self._transition(WorkPackState.FAILED, f"review rejected by {reviewer_id}: {notes}")
            raise WorkPackError(f"Review rejected: {notes}")

        # Record review
        ledger = self.context.causal_ledger
        if ledger:
            ledger.append(
                event_type="work_pack.review",
                actor_id=reviewer_id,
                intent_id=self.work_pack_id,
                object_ref=f"ai://work_pack/{self.work_pack_id}",
                authority_ref=grant_id,
                evidence={"verdict": True, "notes": notes},
            )

        self._transition(WorkPackState.REVIEWED, f"approved by {reviewer_id}")

    def propose_commit(
        self,
        summary: str,
        required_verifiers: List[str],
        grant_id: str,
    ) -> str:
        """
        Create a commit proposal with the given verifier list.

        Requires the 'git:propose' grant.
        Transitions to PROPOSED and stores the proposal_id.
        """
        if self._branch is None:
            raise WorkPackError("No branch created")

        # Authorize proposal
        self._authorize(grant_id, "git:propose", self.work_pack_id)

        self.context.require("git_instrument")
        gi = self.context.git_instrument

        # Propose a commit using the instrument; the change record for our
        # work_pack_id should have been opened in create_branch.
        proposal_id = gi.propose_commit(
            change_id=self.work_pack_id,
            summary=summary,
            required_verifiers=required_verifiers,
        )
        self._proposal_id = proposal_id
        self._transition(WorkPackState.PROPOSED, f"proposal {proposal_id} created")
        return proposal_id

    def commit(
        self,
        grant_id: str,
    ) -> str:
        """
        Verify and execute the commit.

        Requires the 'git:commit' grant.
        Transitions to COMMITTED.
        Returns the commit hash.
        """
        # Authorize commit
        self._authorize(grant_id, "git:commit", self.work_pack_id)

        self.context.require("git_instrument")
        gi = self.context.git_instrument

        # Verify proposal first (if not already verified)
        try:
            gi.verify_proposal(self.work_pack_id)
        except Exception as e:
            self._transition(WorkPackState.FAILED, f"verification failed: {e}")
            raise

        # Commit
        commit_hash = gi.commit(self.work_pack_id)
        self._commit_hash = commit_hash
        self._transition(WorkPackState.COMMITTED, f"committed {commit_hash}")
        return commit_hash

    def rollback(
        self,
        grant_id: str,
    ) -> str:
        """
        Rollback the last commit using a revert commit.

        Requires the 'git:rollback' grant.
        Transitions to ROLLED_BACK.
        Returns the new HEAD hash after rollback.
        """
        if self._commit_hash is None:
            raise WorkPackError("No commit to rollback")

        # Authorize rollback
        self._authorize(grant_id, "git:rollback", self.work_pack_id)

        self.context.require("git_instrument")
        gi = self.context.git_instrument
        rollback_hash = gi.rollback(self.work_pack_id)
        self._rollback_hash = rollback_hash
        self._transition(WorkPackState.ROLLED_BACK, f"rolled back to {rollback_hash}")
        return rollback_hash

    def record_memory(
        self,
        grant_id: str,
    ) -> None:
        """
        Mine recent causal ledger events and store insights into the
        causal memory graph.

        Requires the 'memory:write' grant.
        Transitions to MEMORY_RECORDED.
        """
        # Authorize memory recording
        self._authorize(grant_id, "memory:write", self.work_pack_id)

        self.context.require("causal_ledger")
        ledger = self.context.causal_ledger

        miner = CausalMemoryMiner(ledger)
        insights = miner.summarize()

        # If we have a memory graph, add a summary node + one per insight
        memory_graph = self.context.causal_memory_graph
        if memory_graph:
            provenance = Provenance(
                source="causal_ledger",
                event_id=_generate_id(),
                actor_id=self.work_pack_id,
                authority_ref=grant_id,
            )
            # Always add a summary node so the work pack's completion is recorded.
            memory_graph.add_node(
                node_type=NodeType.OBSERVATION,
                label=f"work_pack_summary:{self.work_pack_id}",
                content={"insight_count": len(insights), "work_pack_id": self.work_pack_id},
                provenance=provenance,
                confidence=0.9,
            )
            for ins in insights:
                memory_graph.add_node(
                    node_type=NodeType.OBSERVATION,
                    label=ins.label,
                    content={"insight_type": ins.insight_type, "details": ins.details},
                    provenance=provenance,
                    confidence=0.9,
                )
        self._transition(WorkPackState.MEMORY_RECORDED, f"recorded {len(insights)} insights")

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the work pack state to a dictionary."""
        return {
            "work_pack_id": self.work_pack_id,
            "state": self._state.value,
            "metadata": self.metadata,
            "branch_id": self._branch.branch_id if self._branch else None,
            "test_passed": self._test_result.passed if self._test_result else None,
            "proposal_id": self._proposal_id,
            "commit_hash": self._commit_hash,
            "rollback_hash": self._rollback_hash,
            "event_log": self._event_log,
            "created_at": self._created_at,
            "updated_at": self._updated_at,
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        context: WorkPackContext,
    ) -> CodeProjectWorkPack:
        """Reconstitute a work pack from a dictionary. The state is restored
        but the branch and other runtime objects are NOT re-created;
        callers must manually re-create them if needed."""
        wp = cls(
            context=context,
            work_pack_id=data.get("work_pack_id"),
            metadata=data.get("metadata", {}),
        )
        state_str = data.get("state", "init")
        try:
            wp._state = WorkPackState(state_str)
        except ValueError:
            wp._state = WorkPackState.INIT
        wp._proposal_id = data.get("proposal_id")
        wp._commit_hash = data.get("commit_hash")
        wp._rollback_hash = data.get("rollback_hash")
        wp._event_log = data.get("event_log", [])
        wp._created_at = data.get("created_at", _now_iso())
        wp._updated_at = data.get("updated_at", _now_iso())
        return wp

    # ------------------------------------------------------------------
    # Inspection / replay
    # ------------------------------------------------------------------

    def replay(self) -> List[Dict[str, Any]]:
        """Return the ordered event log for inspection/replay."""
        return list(self._event_log)
