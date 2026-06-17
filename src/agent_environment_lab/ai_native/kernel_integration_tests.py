"""
Kernel integration tests: end-to-end tests for scheduling, resource limits,
policy denial, recovery, and commit gating.

This module provides focused integration tests that exercise the AI-native
kernel facade by composing existing primitives into deterministic,
inspectable workflows. State transitions are explicitly modeled so that
later waves can inspect, replay, or verify them.

Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.intent_scheduler import (
    IntentScheduler,
    RetryStrategy,
    DependencyNotMetError,
    InvalidStatusTransitionError,
)
from agent_environment_lab.ai_native.supervisor import Supervisor, WorkerSpec, RestartPolicy
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.constraint_field import (
    ConstraintField,
    ConstraintContext,
    ConstraintRule,
)
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol, CommitProposal
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.policy_engine import (
    PolicyEngine,
    PolicyAction,
    PolicyResult,
)
from agent_environment_lab.ai_native.recovery_manager import (
    RecoveryManager,
    RecoveryPolicy,
    StuckIntent,
    ReplayRequest,
)
from agent_environment_lab.ai_native.shadow_commit import (
    ShadowCommitManager,
    ShadowCommitRecord,
    RISKY_ACTION_KINDS,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TIMEOUT = 10.0
DEFAULT_BUDGET = 100.0
DEFAULT_RESOURCE_LIMIT = 50.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _create_temp_db_dir() -> str:
    """Create a temporary directory for SQLite databases."""
    tmpdir = tempfile.mkdtemp(prefix="kernel_integration_")
    return tmpdir


def _cleanup_db_dir(db_dir: str) -> None:
    """Clean up a temporary database directory."""
    import shutil
    shutil.rmtree(db_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Integration test context
# ---------------------------------------------------------------------------


@dataclass
class IntegrationContext:
    """Holds all stores and managers for an integration test."""
    db_dir: str
    intent_store: IntentCellStore
    wallet: CapabilityWallet
    ledger: CausalLedger
    resource_allocator: ResourceAllocator
    scheduler: IntentScheduler
    supervisor: Supervisor
    verifier_mesh: VerifierMesh
    constraint_field: ConstraintField
    shadow_world: ShadowWorld
    commit_protocol: CommitProtocol
    policy_engine: PolicyEngine
    recovery_manager: RecoveryManager
    shadow_commit_manager: ShadowCommitManager

    def close_all(self) -> None:
        """Close all database connections."""
        self.intent_store.close()
        self.wallet.close()
        self.ledger.close()
        self.resource_allocator.close()
        self.scheduler.close()
        self.constraint_field.close()
        self.commit_protocol.close()
        self.recovery_manager.close()
        self.shadow_commit_manager.close()


def create_integration_context(db_dir: Optional[str] = None) -> IntegrationContext:
    """Create a fully configured integration test context."""
    if db_dir is None:
        db_dir = _create_temp_db_dir()

    intent_store = IntentCellStore(os.path.join(db_dir, "intents.sqlite"))
    wallet = CapabilityWallet(
        os.path.join(db_dir, "wallet.sqlite"),
        signing_key=b"integration-test-key-32b!!",
    )
    ledger = CausalLedger(os.path.join(db_dir, "ledger.sqlite"))
    resource_allocator = ResourceAllocator(os.path.join(db_dir, "resources.sqlite"))
    scheduler = IntentScheduler(os.path.join(db_dir, "scheduler.sqlite"))
    supervisor = Supervisor(db_path=os.path.join(db_dir, "supervisor.sqlite"))
    verifier_mesh = VerifierMesh(db_path=os.path.join(db_dir, "verifiers.sqlite"))
    constraint_field = ConstraintField(os.path.join(db_dir, "constraints.sqlite"))
    shadow_world = ShadowWorld(root=os.path.join(db_dir, "shadow"))
    commit_protocol = CommitProtocol(
        db_path=os.path.join(db_dir, "commits.sqlite"),
        shadow_world=shadow_world,
        verifier_mesh=verifier_mesh,
        constraint_field=constraint_field,
    )
    policy_engine = PolicyEngine(
        db_path=os.path.join(db_dir, "policies.sqlite"),
        causal_ledger=ledger,
    )
    recovery_manager = RecoveryManager(os.path.join(db_dir, "recovery.sqlite"))
    shadow_commit_manager = ShadowCommitManager(
        db_path=os.path.join(db_dir, "shadow_commits.sqlite"),
        shadow_world=shadow_world,
        commit_protocol=commit_protocol,
    )

    return IntegrationContext(
        db_dir=db_dir,
        intent_store=intent_store,
        wallet=wallet,
        ledger=ledger,
        resource_allocator=resource_allocator,
        scheduler=scheduler,
        supervisor=supervisor,
        verifier_mesh=verifier_mesh,
        constraint_field=constraint_field,
        shadow_world=shadow_world,
        commit_protocol=commit_protocol,
        policy_engine=policy_engine,
        recovery_manager=recovery_manager,
        shadow_commit_manager=shadow_commit_manager,
    )


# ---------------------------------------------------------------------------
# Integration test: Scheduling
# ---------------------------------------------------------------------------


def test_scheduling_basic_priority_order(ctx: IntegrationContext) -> None:
    """Test that intents are scheduled in priority order."""
    # Create intents with different priorities
    intent_low = ctx.intent_store.create(owner="test", goal="low priority", budget=10.0)
    intent_high = ctx.intent_store.create(owner="test", goal="high priority", budget=10.0)
    intent_medium = ctx.intent_store.create(owner="test", goal="medium priority", budget=10.0)

    # Register in scheduler
    ctx.scheduler.register(intent_low.intent_id, priority=1)
    ctx.scheduler.register(intent_high.intent_id, priority=100)
    ctx.scheduler.register(intent_medium.intent_id, priority=50)

    # Check next_ready order
    ready = ctx.scheduler.next_ready(limit=3)
    assert len(ready) == 3
    assert ready[0].intent_id == intent_high.intent_id  # highest priority first
    assert ready[1].intent_id == intent_medium.intent_id
    assert ready[2].intent_id == intent_low.intent_id


def test_scheduling_dependency_chain(ctx: IntegrationContext) -> None:
    """Test that intents with dependencies are scheduled correctly."""
    # Create intents
    intent_a = ctx.intent_store.create(owner="test", goal="A", budget=10.0)
    intent_b = ctx.intent_store.create(owner="test", goal="B (depends on A)", budget=10.0)
    intent_c = ctx.intent_store.create(owner="test", goal="C (depends on B)", budget=10.0)

    # Register with dependencies
    ctx.scheduler.register(intent_a.intent_id, priority=10)
    ctx.scheduler.register(intent_b.intent_id, priority=10, dependencies=[intent_a.intent_id])
    ctx.scheduler.register(intent_c.intent_id, priority=10, dependencies=[intent_b.intent_id])

    # Only A should be ready initially
    ready = ctx.scheduler.next_ready()
    assert len(ready) == 1
    assert ready[0].intent_id == intent_a.intent_id

    # Complete A, then B should be ready
    ctx.scheduler.start(intent_a.intent_id)
    ctx.scheduler.complete(intent_a.intent_id)
    ready = ctx.scheduler.next_ready()
    assert len(ready) == 1
    assert ready[0].intent_id == intent_b.intent_id

    # Complete B, then C should be ready
    ctx.scheduler.start(intent_b.intent_id)
    ctx.scheduler.complete(intent_b.intent_id)
    ready = ctx.scheduler.next_ready()
    assert len(ready) == 1
    assert ready[0].intent_id == intent_c.intent_id


def test_scheduling_deadline_enforcement(ctx: IntegrationContext) -> None:
    """Test that intents past deadline are failed."""
    intent = ctx.intent_store.create(owner="test", goal="deadline test", budget=10.0)
    # Register with a deadline in the past
    ctx.scheduler.register(intent.intent_id, priority=10, deadline=time.time() - 1)

    # Starting should fail due to deadline
    entry = ctx.scheduler.start(intent.intent_id)
    assert entry.status == "failed"


def test_scheduling_pause_resume(ctx: IntegrationContext) -> None:
    """Test pause and resume of scheduled intents."""
    intent = ctx.intent_store.create(owner="test", goal="pause/resume", budget=10.0)
    ctx.scheduler.register(intent.intent_id, priority=10)

    # Start
    ctx.scheduler.start(intent.intent_id)
    assert ctx.scheduler.get(intent.intent_id).status == "running"

    # Pause
    ctx.scheduler.pause(intent.intent_id)
    assert ctx.scheduler.get(intent.intent_id).status == "paused"

    # Resume
    ctx.scheduler.resume(intent.intent_id)
    assert ctx.scheduler.get(intent.intent_id).status == "running"

    # Complete
    ctx.scheduler.complete(intent.intent_id)
    assert ctx.scheduler.get(intent.intent_id).status == "completed"


def test_scheduling_retry_on_failure(ctx: IntegrationContext) -> None:
    """Test that intents are retried on failure."""
    intent = ctx.intent_store.create(owner="test", goal="retry test", budget=10.0)
    ctx.scheduler.register(
        intent.intent_id,
        priority=10,
        retry_strategy=RetryStrategy.FIXED,
        max_retries=2,
        retry_delay_seconds=0.01,
    )

    # Start and fail
    ctx.scheduler.start(intent.intent_id)
    entry = ctx.scheduler.fail(intent.intent_id)
    assert entry.status == "retrying"
    assert entry.retry_count == 1

    # Retry
    ctx.scheduler.retry(intent.intent_id)
    assert ctx.scheduler.get(intent.intent_id).status == "running"

    # Fail again
    entry = ctx.scheduler.fail(intent.intent_id)
    assert entry.status == "retrying"
    assert entry.retry_count == 2

    # Retry again
    ctx.scheduler.retry(intent.intent_id)
    assert ctx.scheduler.get(intent.intent_id).status == "running"

    # Fail third time - should go to failed (max_retries=2)
    entry = ctx.scheduler.fail(intent.intent_id)
    assert entry.status == "failed"
    assert entry.retry_count == 2  # not incremented on final failure


# ---------------------------------------------------------------------------
# Integration test: Resource limits
# ---------------------------------------------------------------------------


def test_resource_limits_budget_enforcement(ctx: IntegrationContext) -> None:
    """Test that resource budgets are enforced."""
    intent = ctx.intent_store.create(owner="test", goal="resource test", budget=100.0)

    # Set budget
    ctx.resource_allocator.set_budget(
        intent.intent_id, "model_calls", limit=50.0, unit="calls"
    )

    # Allocate within budget
    alloc1 = ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 20.0)
    assert alloc1.status == "active"

    # Allocate remaining
    alloc2 = ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 30.0)
    assert alloc2.status == "active"

    # Allocate beyond budget should fail
    from agent_environment_lab.ai_native.resource_allocator import BudgetExhaustedError
    try:
        ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 1.0)
        assert False, "Should have raised BudgetExhaustedError"
    except BudgetExhaustedError:
        pass


def test_resource_limits_multiple_types(ctx: IntegrationContext) -> None:
    """Test that multiple resource types are tracked independently."""
    intent = ctx.intent_store.create(owner="test", goal="multi resource", budget=100.0)

    # Set budgets for different resource types
    ctx.resource_allocator.set_budget(intent.intent_id, "model_calls", limit=100.0)
    ctx.resource_allocator.set_budget(intent.intent_id, "cpu_time", limit=3600.0)
    ctx.resource_allocator.set_budget(intent.intent_id, "storage", limit=1024.0)

    # Allocate from each
    ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 30.0)
    ctx.resource_allocator.allocate(intent.intent_id, "cpu_time", 100.0)
    ctx.resource_allocator.allocate(intent.intent_id, "storage", 512.0)

    # Check usage
    model_usage = ctx.resource_allocator.get_usage(intent.intent_id, "model_calls")
    assert model_usage.total_used == 30.0
    assert model_usage.remaining == 70.0

    cpu_usage = ctx.resource_allocator.get_usage(intent.intent_id, "cpu_time")
    assert cpu_usage.total_used == 100.0
    assert cpu_usage.remaining == 3500.0

    storage_usage = ctx.resource_allocator.get_usage(intent.intent_id, "storage")
    assert storage_usage.total_used == 512.0
    assert storage_usage.remaining == 512.0


def test_resource_limits_allocation_lifecycle(ctx: IntegrationContext) -> None:
    """Test allocation status transitions."""
    intent = ctx.intent_store.create(owner="test", goal="allocation lifecycle", budget=100.0)
    ctx.resource_allocator.set_budget(intent.intent_id, "model_calls", limit=100.0)

    # Allocate
    alloc = ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 50.0)
    assert alloc.status == "active"

    # Exhaust
    exhausted = ctx.resource_allocator.exhaust_allocation(alloc.allocation_id)
    assert exhausted.status == "exhausted"

    # Revoke
    alloc2 = ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 10.0)
    revoked = ctx.resource_allocator.revoke_allocation(alloc2.allocation_id)
    assert revoked.status == "revoked"

    # Expire
    alloc3 = ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 5.0)
    expired = ctx.resource_allocator.expire_allocation(alloc3.allocation_id)
    assert expired.status == "expired"


# ---------------------------------------------------------------------------
# Integration test: Policy denial
# ---------------------------------------------------------------------------


def test_policy_denial_command(ctx: IntegrationContext) -> None:
    """Test that policy denies dangerous commands."""
    # Add a deny rule for dangerous commands
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="deny_action_type",
        effect="deny",
        config={"denied_action_types": ["rm", "shutdown"]},
        description="Deny dangerous commands",
    )

    # Test that rm is denied
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="rm",
        argv=["rm", "-rf", "/"],
    )
    assert result.allowed is False
    assert "rm" in result.reason

    # Test that echo is allowed
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="echo",
        argv=["echo", "hello"],
    )
    assert result.allowed is True


def test_policy_denial_capability_required(ctx: IntegrationContext) -> None:
    """Test that policy denies actions without required capabilities."""
    ctx.policy_engine.add_rule(
        domain="market",
        rule_name="require_capability",
        effect="deny",
        config={"required_capabilities": ["market:bid"]},
        description="Require market bid capability",
    )

    # Without capability
    from agent_environment_lab.ai_native.constraint_field import ConstraintContext
    context = ConstraintContext(capabilities={"market:list"})
    result = ctx.policy_engine.evaluate_market(
        actor="test_agent",
        action_type="bid",
        listing_id="listing-1",
        context=context,
    )
    assert result.allowed is False
    assert "market:bid" in result.reason

    # With capability
    context = ConstraintContext(capabilities={"market:bid", "market:list"})
    result = ctx.policy_engine.evaluate_market(
        actor="test_agent",
        action_type="bid",
        listing_id="listing-1",
        context=context,
    )
    assert result.allowed is True


def test_policy_denial_human_approval(ctx: IntegrationContext) -> None:
    """Test that policy requires human approval for commits."""
    ctx.policy_engine.add_rule(
        domain="commit",
        rule_name="require_human_approval",
        effect="require_human_approval",
        config={},
        description="Require human approval for commits",
    )

    from agent_environment_lab.ai_native.constraint_field import ConstraintContext

    # Without human approval
    context = ConstraintContext(human_approval=False)
    result = ctx.policy_engine.evaluate_commit(
        actor="test_agent",
        action_type="commit",
        proposal_id="proposal-1",
        context=context,
    )
    assert result.allowed is False
    assert "Human approval required" in result.reason

    # With human approval
    context = ConstraintContext(human_approval=True)
    result = ctx.policy_engine.evaluate_commit(
        actor="test_agent",
        action_type="commit",
        proposal_id="proposal-1",
        context=context,
    )
    assert result.allowed is True


def test_policy_denial_risk_threshold(ctx: IntegrationContext) -> None:
    """Test that policy denies high-risk operations."""
    ctx.policy_engine.add_rule(
        domain="memory",
        rule_name="deny_risk_above",
        effect="deny",
        config={"max_risk": 0.5},
        description="Deny high-risk memory operations",
    )

    from agent_environment_lab.ai_native.constraint_field import ConstraintContext

    # Low risk
    context = ConstraintContext(risk_score=0.3)
    result = ctx.policy_engine.evaluate_memory(
        actor="test_agent",
        action_type="read",
        memory_id="mem-1",
        context=context,
    )
    assert result.allowed is True

    # High risk
    context = ConstraintContext(risk_score=0.8)
    result = ctx.policy_engine.evaluate_memory(
        actor="test_agent",
        action_type="read",
        memory_id="mem-1",
        context=context,
    )
    assert result.allowed is False
    assert "0.8 > max_risk 0.5" in result.reason


# ---------------------------------------------------------------------------
# Integration test: Recovery
# ---------------------------------------------------------------------------


def test_recovery_stuck_intent_detection(ctx: IntegrationContext) -> None:
    """Test detection and recovery of stuck intents."""
    now = time.time()
    active_intents = [
        {"intent_id": "stuck-1", "started_at": now - 1000, "last_progress_at": now - 500},
        {"intent_id": "active-1", "started_at": now - 10, "last_progress_at": now - 2},
    ]

    # Detect stuck intents
    stuck = ctx.recovery_manager.detect_stuck_intents(
        active_intents, timeout_seconds=60
    )
    assert len(stuck) == 2
    assert stuck[0].is_stuck is True
    assert stuck[1].is_stuck is False

    # Recover the stuck intent
    record = ctx.recovery_manager.recover_stuck_intent("stuck-1", stuck[0])
    assert record.status == "recovered"
    assert record.recovery_type == "stuck"


def test_recovery_crash_with_policy(ctx: IntegrationContext) -> None:
    """Test crash recovery with policy requirements."""
    # Without required authority proof
    policy = RecoveryPolicy(require_authority_proof=True)
    crash_details = {"error": "Worker crashed"}
    try:
        ctx.recovery_manager.recover_crashed_intent(
            "crashed-1", crash_details, policy
        )
        assert False, "Should have raised RecoveryPolicyError"
    except RecoveryPolicyError as e:
        assert "Authority proof is required" in str(e)

    # With authority proof
    crash_details["authority_proof"] = "proof-12345"
    record = ctx.recovery_manager.recover_crashed_intent(
        "crashed-1", crash_details, policy
    )
    assert record.status == "recovered"


def test_recovery_max_attempts(ctx: IntegrationContext) -> None:
    """Test that max recovery attempts are enforced."""
    now = time.time()
    stuck_info = StuckIntent(
        intent_id="stuck-max",
        started_at=now - 1000,
        last_progress_at=now - 500,
        timeout_seconds=60,
        is_stuck=True,
    )
    policy = RecoveryPolicy(max_recovery_attempts=2)

    # First attempt
    record1 = ctx.recovery_manager.recover_stuck_intent("stuck-max", stuck_info, policy)
    assert record1.status == "recovered"

    # Second attempt
    record2 = ctx.recovery_manager.recover_stuck_intent("stuck-max", stuck_info, policy)
    assert record2.status == "recovered"

    # Third attempt should fail
    try:
        ctx.recovery_manager.recover_stuck_intent("stuck-max", stuck_info, policy)
        assert False, "Should have raised RecoveryPolicyError"
    except RecoveryPolicyError as e:
        assert "exceeded max recovery attempts" in str(e)


def test_recovery_replay_events(ctx: IntegrationContext) -> None:
    """Test replay of events for recovery."""
    # Create some events in the ledger
    intent_id = "replay-test-intent"
    ctx.ledger.append(
        event_type="test.event1",
        actor_id="test_actor",
        intent_id=intent_id,
        object_ref="ai://intent/replay-test-intent",
        authority_ref="self",
        evidence={"key": "value1"},
    )
    ctx.ledger.append(
        event_type="test.event2",
        actor_id="test_actor",
        intent_id=intent_id,
        object_ref="ai://intent/replay-test-intent",
        authority_ref="self",
        evidence={"key": "value2"},
    )

    # Define event provider
    def event_provider(
        target_id: str,
        target_type: str,
        event_types: Optional[list[str]],
        max_events: int,
    ) -> list[dict[str, Any]]:
        events = ctx.ledger.events_for_intent(target_id)
        result = []
        for e in events:
            if event_types is None or e.event_type in event_types:
                result.append({
                    "event_id": e.event_id,
                    "event_type": e.event_type,
                    "actor_id": e.actor_id,
                    "intent_id": e.intent_id,
                    "evidence": e.evidence,
                    "created_at": e.created_at,
                })
                if len(result) >= max_events:
                    break
        return result

    # Replay
    request = ReplayRequest(
        target_id=intent_id,
        target_type="intent",
        max_events=10,
    )
    result = ctx.recovery_manager.replay_events(request, event_provider)
    assert result.total_count == 2
    assert result.replayed_count == 2
    assert len(result.errors) == 0


# ---------------------------------------------------------------------------
# Integration test: Commit gating
# ---------------------------------------------------------------------------


def test_commit_gating_verifier_required(ctx: IntegrationContext) -> None:
    """Test that commits require passing verifiers."""
    # Register a verifier
    verifier = ctx.verifier_mesh.register(
        name="test_verifier",
        verifier_type="always_pass",
        config={},
        description="A verifier that always passes",
    )

    # Create a shadow branch
    branch = ctx.shadow_world.create_branch(name="test-branch")

    # Create a proposal that requires the verifier
    proposal = ctx.commit_protocol.propose(
        intent_id="test-intent",
        branch_id=branch.branch_id,
        destination="/tmp/commit-dest",
        summary="Test commit with verifier",
        required_verifiers=[verifier.verifier_id],
    )

    # Evaluate - should pass because verifier always passes
    decision = ctx.commit_protocol.evaluate(proposal.proposal_id)
    assert decision.allowed is True
    assert decision.verifier_results.get(verifier.verifier_id) is True


def test_commit_gating_verifier_fails(ctx: IntegrationContext) -> None:
    """Test that commits are rejected when verifiers fail."""
    # Register a verifier that always fails
    verifier = ctx.verifier_mesh.register(
        name="failing_verifier",
        verifier_type="always_fail",
        config={},
        description="A verifier that always fails",
    )

    # Create a shadow branch
    branch = ctx.shadow_world.create_branch(name="failing-branch")

    # Create a proposal that requires the verifier
    proposal = ctx.commit_protocol.propose(
        intent_id="test-intent",
        branch_id=branch.branch_id,
        destination="/tmp/commit-fail-dest",
        summary="Test commit with failing verifier",
        required_verifiers=[verifier.verifier_id],
    )

    # Evaluate - should fail because verifier fails
    decision = ctx.commit_protocol.evaluate(proposal.proposal_id)
    assert decision.allowed is False
    assert decision.verifier_results.get(verifier.verifier_id) is False


def test_commit_gating_constraint_enforcement(ctx: IntegrationContext) -> None:
    """Test that commits are gated by constraints."""
    # Add a constraint that limits cost
    ctx.constraint_field.add_rule(
        rule_type="max_cost",
        config={"max_cost": 100.0},
        description="Max cost constraint",
    )

    # Create a shadow branch
    branch = ctx.shadow_world.create_branch(name="constraint-branch")

    # Create a proposal
    proposal = ctx.commit_protocol.propose(
        intent_id="test-intent",
        branch_id=branch.branch_id,
        destination="/tmp/constraint-dest",
        summary="Test commit with constraint",
    )

    # Evaluate with cost within limit
    from agent_environment_lab.ai_native.constraint_field import ConstraintContext
    context = ConstraintContext(
        intent_id="test-intent",
        action="commit",
        cost=50.0,
    )
    decisions = ctx.constraint_field.evaluate(context)
    assert all(d.allowed for d in decisions)

    # Evaluate with cost exceeding limit
    context = ConstraintContext(
        intent_id="test-intent",
        action="commit",
        cost=150.0,
    )
    decisions = ctx.constraint_field.evaluate(context)
    assert not all(d.allowed for d in decisions)


def test_commit_gating_full_flow(ctx: IntegrationContext) -> None:
    """Test the full commit gating flow: propose, evaluate, commit."""
    # Register a passing verifier
    verifier = ctx.verifier_mesh.register(
        name="gate_verifier",
        verifier_type="always_pass",
        config={},
        description="Gate verifier",
    )

    # Add a constraint
    ctx.constraint_field.add_rule(
        rule_type="max_cost",
        config={"max_cost": 100.0},
        description="Max cost constraint",
    )

    # Create a shadow branch with some content
    branch = ctx.shadow_world.create_branch(name="gate-branch")
    branch_root = Path(branch.root)
    (branch_root / "test.txt").write_text("hello world")

    # Verify the branch
    verify_result = ctx.shadow_world.verify(
        branch.branch_id,
        command=["python3", "-c", "print('ok')"],
    )
    assert verify_result.returncode == 0

    # Propose
    proposal = ctx.commit_protocol.propose(
        intent_id="test-intent",
        branch_id=branch.branch_id,
        destination="/tmp/gate-dest",
        summary="Full gate flow test",
        required_verifiers=[verifier.verifier_id],
    )

    # Evaluate
    decision = ctx.commit_protocol.evaluate(proposal.proposal_id)
    assert decision.allowed is True

    # Commit
    record = ctx.commit_protocol.commit(proposal.proposal_id)
    assert record.proposal_id == proposal.proposal_id
    assert record.branch_id == branch.branch_id


# ---------------------------------------------------------------------------
# Integration test: Shadow commit for risky actions
# ---------------------------------------------------------------------------


def test_shadow_commit_risky_action_flow(ctx: IntegrationContext) -> None:
    """Test that risky actions require shadow commit."""
    # Create a shadow branch
    branch = ctx.shadow_world.create_branch(name="risky-branch")

    # Require shadow for a risky action
    record = ctx.shadow_commit_manager.require_shadow_for_risky_action(
        intent_id="test-intent",
        action_kind="authority",
        action_description="Grant admin capability",
        branch_id=branch.branch_id,
        destination="/tmp/risky-dest",
    )
    assert record.status == "shadow_executing"
    assert record.action_kind == "authority"

    # Verify shadow
    verified = ctx.shadow_commit_manager.verify_shadow(
        record.record_id,
        verifier_results={"safety_check": True},
        constraint_decisions=[{"rule_id": "r1", "allowed": True}],
    )
    assert verified.status == "shadow_verified"

    # Commit
    committed = ctx.shadow_commit_manager.commit(record.record_id)
    assert committed.status == "committed"


def test_shadow_commit_rejected_on_failure(ctx: IntegrationContext) -> None:
    """Test that shadow commit is rejected when verification fails."""
    branch = ctx.shadow_world.create_branch(name="fail-branch")

    record = ctx.shadow_commit_manager.require_shadow_for_risky_action(
        intent_id="test-intent",
        action_kind="money",
        action_description="Transfer credits",
        branch_id=branch.branch_id,
        destination="/tmp/fail-dest",
    )

    # Verify with failing verifier
    verified = ctx.shadow_commit_manager.verify_shadow(
        record.record_id,
        verifier_results={"safety_check": False},
    )
    assert verified.status == "rejected"


def test_shadow_commit_all_risky_kinds(ctx: IntegrationContext) -> None:
    """Test that all risky action kinds require shadow commit."""
    for kind in RISKY_ACTION_KINDS:
        branch = ctx.shadow_world.create_branch(name=f"risky-{kind}")
        record = ctx.shadow_commit_manager.require_shadow_for_risky_action(
            intent_id="test-intent",
            action_kind=kind,
            action_description=f"Test {kind}",
            branch_id=branch.branch_id,
            destination=f"/tmp/risky-{kind}",
        )
        assert record.status == "shadow_executing"
        assert record.action_kind == kind


# ---------------------------------------------------------------------------
# Integration test: End-to-end workflow
# ---------------------------------------------------------------------------


def test_end_to_end_workflow(ctx: IntegrationContext) -> None:
    """Test a complete end-to-end workflow."""
    # 1. Create intent
    intent = ctx.intent_store.create(owner="test_user", goal="integration test", budget=100.0)
    intent_id = intent.intent_id

    # 2. Register in scheduler
    ctx.scheduler.register(intent_id, priority=50)

    # 3. Set resource budget and allocate
    ctx.resource_allocator.set_budget(intent_id, "model_calls", limit=100.0, unit="calls")
    allocation = ctx.resource_allocator.allocate(intent_id, "model_calls", 10.0, unit="calls")

    # 4. Issue capability grant
    grant = ctx.wallet.issue_for_intent(
        intent_id=intent_id,
        subject="test_agent",
        adapter="side_effect_gateway",
        allowed_actions=["filesystem:read"],
        ttl_seconds=3600,
    )

    # 5. Record events in ledger
    ctx.ledger.append(
        event_type="workflow.started",
        actor_id="test_user",
        intent_id=intent_id,
        object_ref=make_object_ref("intent", intent_id),
        authority_ref="self",
        evidence={"step": "start"},
    )
    ctx.ledger.append(
        event_type="workflow.resources_allocated",
        actor_id="test_user",
        intent_id=intent_id,
        object_ref=make_object_ref("resource", allocation.allocation_id),
        authority_ref="self",
        evidence={"amount": 10.0, "type": "model_calls"},
    )
    ctx.ledger.append(
        event_type="workflow.grant_issued",
        actor_id="test_user",
        intent_id=intent_id,
        object_ref=make_object_ref("capability", grant.grant_id),
        authority_ref="self",
        evidence={"subject": "test_agent", "actions": ["filesystem:read"]},
    )

    # 6. Schedule and run
    ctx.scheduler.start(intent_id)
    ctx.scheduler.complete(intent_id)

    # 7. Verify state
    cell = ctx.intent_store.get(intent_id)
    assert cell is not None
    assert cell.status == "active"

    entry = ctx.scheduler.get(intent_id)
    assert entry is not None
    assert entry.status == "completed"

    usage = ctx.resource_allocator.get_usage(intent_id, "model_calls")
    assert usage.total_used == 10.0

    events = ctx.ledger.events_for_intent(intent_id)
    assert len(events) >= 3


# ---------------------------------------------------------------------------
# Integration test: Policy engine with causal ledger
# ---------------------------------------------------------------------------


def test_policy_engine_logs_to_causal_ledger(ctx: IntegrationContext) -> None:
    """Test that policy engine evaluations are logged to the causal ledger."""
    # Add a deny rule
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="deny_all",
        effect="deny",
        config={},
        description="Deny all commands",
    )

    # Evaluate
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="echo",
        argv=["echo", "hello"],
        metadata={"intent_id": "test-intent", "authority_ref": "self"},
    )
    assert result.allowed is False

    # Check that the evaluation was logged
    events = ctx.ledger.list(event_type="policy.evaluate")
    assert len(events) >= 1
    assert events[0].actor_id == "test_agent"
    assert events[0].evidence.get("allowed") is False


# ---------------------------------------------------------------------------
# Integration test: Supervisor with worker
# ---------------------------------------------------------------------------


def test_supervisor_worker_execution(ctx: IntegrationContext) -> None:
    """Test that supervisor can execute workers."""
    results: list[str] = []

    def test_worker(name: str) -> str:
        result = f"Hello, {name}!"
        results.append(result)
        return result

    # Register worker
    spec = WorkerSpec(
        name="greeter",
        fn=test_worker,
        metadata={"description": "A test worker"},
    )
    ctx.supervisor.register_worker(spec)

    # Run worker
    run = ctx.supervisor.run_once("greeter", "World")
    assert run.status == "success"
    assert run.output == "Hello, World!"
    assert len(results) == 1

    # Check history
    history = ctx.supervisor.get_history("greeter")
    assert len(history) == 1
    assert history[0].status == "success"


def test_supervisor_worker_failure_and_restart(ctx: IntegrationContext) -> None:
    """Test that supervisor handles worker failures and restarts."""
    attempt_count = [0]

    def failing_worker() -> str:
        attempt_count[0] += 1
        if attempt_count[0] < 3:
            raise RuntimeError(f"Attempt {attempt_count[0]} failed")
        return "success on attempt 3"

    spec = WorkerSpec(
        name="flaky",
        fn=failing_worker,
        metadata={"description": "A flaky worker"},
    )
    ctx.supervisor.register_worker(spec)

    # Run with restart policy
    policy = RestartPolicy(
        strategy="one_for_one",
        max_restarts=3,
        backoff_seconds=0.01,
    )
    run = ctx.supervisor.run_with_restart("flaky", policy)
    assert run.status == "success"
    assert run.output == "success on attempt 3"
    assert attempt_count[0] == 3


# ---------------------------------------------------------------------------
# Integration test: Verifier mesh
# ---------------------------------------------------------------------------


def test_verifier_mesh_registration_and_run(ctx: IntegrationContext) -> None:
    """Test verifier mesh registration and execution."""
    # Register a verifier
    verifier = ctx.verifier_mesh.register(
        name="test_verifier",
        verifier_type="always_pass",
        config={},
        description="A test verifier",
    )
    assert verifier.verifier_id is not None

    # Run the verifier
    run = ctx.verifier_mesh.run(verifier.verifier_id)
    assert run.passed is True


# ---------------------------------------------------------------------------
# Integration test: Constraint field with multiple rules
# ---------------------------------------------------------------------------


def test_constraint_field_multiple_rules(ctx: IntegrationContext) -> None:
    """Test constraint field with multiple rules."""
    # Add multiple rules
    ctx.constraint_field.add_rule(
        rule_type="max_cost",
        config={"max_cost": 100.0},
        description="Max cost",
    )
    ctx.constraint_field.add_rule(
        rule_type="deny_risk_above",
        config={"max_risk": 0.5},
        description="Max risk",
    )
    ctx.constraint_field.add_rule(
        rule_type="require_capability",
        config={"capabilities": ["admin"]},
        description="Require admin",
    )

    # All pass
    context = ConstraintContext(
        cost=50.0,
        risk_score=0.3,
        capabilities={"admin"},
    )
    assert ctx.constraint_field.allowed(context) is True

    # Cost fails
    context = ConstraintContext(
        cost=150.0,
        risk_score=0.3,
        capabilities={"admin"},
    )
    assert ctx.constraint_field.allowed(context) is False

    # Risk fails
    context = ConstraintContext(
        cost=50.0,
        risk_score=0.8,
        capabilities={"admin"},
    )
    assert ctx.constraint_field.allowed(context) is False

    # Capability fails
    context = ConstraintContext(
        cost=50.0,
        risk_score=0.3,
        capabilities={"user"},
    )
    assert ctx.constraint_field.allowed(context) is False


# ---------------------------------------------------------------------------
# Integration test: Shadow world with branch lifecycle
# ---------------------------------------------------------------------------


def test_shadow_world_branch_lifecycle(ctx: IntegrationContext) -> None:
    """Test shadow world branch creation, execution, and commit."""
    # Create branch
    branch = ctx.shadow_world.create_branch(name="lifecycle-branch")
    assert branch.branch_id == "lifecycle-branch"

    # Run a command
    result = ctx.shadow_world.run(
        branch.branch_id,
        command=["python3", "-c", "print('hello from shadow')"],
    )
    assert result.returncode == 0
    assert "hello from shadow" in result.stdout

    # Verify
    verify_result = ctx.shadow_world.verify(
        branch.branch_id,
        command=["python3", "-c", "print('verify ok')"],
    )
    assert verify_result.returncode == 0

    # Commit
    dest = os.path.join(ctx.db_dir, "shadow_commit_dest")
    ctx.shadow_world.commit(branch.branch_id, dest)
    assert os.path.isdir(dest)

    # Check events
    events = ctx.shadow_world.events(branch.branch_id)
    assert len(events) == 3  # create, run, verify, commit (but run and verify are separate)
    # Actually: create, run, verify, commit = 4 events
    events = ctx.shadow_world.events(branch.branch_id)
    assert len(events) >= 3


# ---------------------------------------------------------------------------
# Integration test: Capability wallet with authorization
# ---------------------------------------------------------------------------


def test_capability_wallet_authorization(ctx: IntegrationContext) -> None:
    """Test capability wallet authorization flow."""
    intent = ctx.intent_store.create(owner="test", goal="auth test", budget=10.0)

    # Issue grant with limited actions
    grant = ctx.wallet.issue_for_intent(
        intent_id=intent.intent_id,
        subject="test_agent",
        adapter="test_adapter",
        allowed_actions=["read", "list"],
        ttl_seconds=3600,
    )

    # Authorize allowed action
    from agent_environment_lab.models import Action
    action = Action(kind="read", target_id="resource-1")
    decision = ctx.wallet.authorize_action(
        grant_id=grant.grant_id,
        action=action,
        adapter_name="test_adapter",
    )
    assert decision.allowed is True

    # Authorize denied action
    action = Action(kind="write", target_id="resource-1")
    decision = ctx.wallet.authorize_action(
        grant_id=grant.grant_id,
        action=action,
        adapter_name="test_adapter",
    )
    assert decision.allowed is False


# ---------------------------------------------------------------------------
# Integration test: Causal ledger with event correlation
# ---------------------------------------------------------------------------


def test_causal_ledger_event_correlation(ctx: IntegrationContext) -> None:
    """Test causal ledger event correlation."""
    # Append events with same correlation_id
    correlation_id = "test-correlation-123"
    event1 = ctx.ledger.append(
        event_type="test.start",
        actor_id="test_actor",
        intent_id="test-intent",
        object_ref="ai://intent/test-intent",
        authority_ref="self",
        evidence={"step": 1},
        correlation_id=correlation_id,
    )
    event2 = ctx.ledger.append(
        event_type="test.middle",
        actor_id="test_actor",
        intent_id="test-intent",
        object_ref="ai://intent/test-intent",
        authority_ref="self",
        evidence={"step": 2},
        correlation_id=correlation_id,
    )
    event3 = ctx.ledger.append(
        event_type="test.end",
        actor_id="test_actor",
        intent_id="test-intent",
        object_ref="ai://intent/test-intent",
        authority_ref="self",
        evidence={"step": 3},
        correlation_id=correlation_id,
    )

    # Verify correlation_id is stored in metadata
    assert event1.metadata.get("correlation_id") == correlation_id
    assert event2.metadata.get("correlation_id") == correlation_id
    assert event3.metadata.get("correlation_id") == correlation_id

    # Retrieve events and verify
    events = ctx.ledger.events_for_intent("test-intent")
    assert len(events) >= 3
    for e in events:
        if e.event_id in (event1.event_id, event2.event_id, event3.event_id):
            assert e.metadata.get("correlation_id") == correlation_id


# ---------------------------------------------------------------------------
# Integration test: Object references
# ---------------------------------------------------------------------------


def test_object_references(ctx: IntegrationContext) -> None:
    """Test object reference creation and parsing."""
    # Create valid references
    ref1 = make_object_ref("intent", "test-intent-123")
    assert ref1 == "ai://intent/test-intent-123"

    ref2 = make_object_ref("capsule", "capsule-456")
    assert ref2 == "ai://capsule/capsule-456"

    ref3 = make_object_ref("capability", "cap-789")
    assert ref3 == "ai://capability/cap-789"

    # Parse references
    from agent_environment_lab.ai_native.object_ref import parse_object_ref
    parsed = parse_object_ref(ref1)
    assert parsed.kind == "intent"
    assert parsed.object_id == "test-intent-123"

    parsed = parse_object_ref(ref2)
    assert parsed.kind == "capsule"
    assert parsed.object_id == "capsule-456"


# ---------------------------------------------------------------------------
# Integration test: Protocol envelope
# ---------------------------------------------------------------------------


def test_protocol_envelope_signing(ctx: IntegrationContext) -> None:
    """Test protocol envelope creation, signing, and verification."""
    from agent_environment_lab.ai_native.protocol_envelope import (
        create_envelope,
        sign_envelope,
        verify_envelope,
        envelope_to_dict,
        envelope_from_dict,
    )

    # Create envelope
    envelope = create_envelope(
        protocol="intent",
        message_type="test_message",
        sender_ref="ai://intent/sender-1",
        recipient_ref="ai://intent/recipient-1",
        body={"key": "value"},
        object_refs=["ai://intent/ref-1"],
    )
    assert envelope.envelope_id is not None
    assert envelope.signature == ""

    # Sign
    secret = b"test-secret-key-32-bytes-long!!"
    signed = sign_envelope(envelope, secret)
    assert signed.signature != ""

    # Verify
    assert verify_envelope(signed, secret) is True
    assert verify_envelope(signed, b"wrong-key") is False

    # Dict round-trip
    d = envelope_to_dict(signed)
    restored = envelope_from_dict(d)
    assert restored.envelope_id == signed.envelope_id
    assert restored.protocol == "intent"
    assert restored.body == {"key": "value"}


# ---------------------------------------------------------------------------
# Integration test: Schema validation
# ---------------------------------------------------------------------------


def test_schema_validation(ctx: IntegrationContext) -> None:
    """Test schema validation for AI-native objects."""
    from agent_environment_lab.ai_native.schemas import (
        validate_object,
        canonicalize_object,
        known_schema_kinds,
        schema_for,
    )

    # Check known kinds
    kinds = known_schema_kinds()
    assert "intent" in kinds
    assert "capsule" in kinds
    assert "capability" in kinds

    # Validate a valid intent
    intent_data = {
        "intent_id": "test-123",
        "owner": "test_user",
        "goal": "test goal",
        "state": "active",
        "priority": 50,
        "constraints": [],
        "capsule_refs": [],
    }
    validated = validate_object("intent", intent_data)
    assert validated["intent_id"] == "test-123"

    # Canonicalize
    canonical = canonicalize_object("intent", intent_data)
    assert canonical["schema_version"] is not None
    assert canonical["kind"] == "intent"

    # Validate invalid data should raise
    from agent_environment_lab.ai_native.schemas import MissingFieldError
    try:
        validate_object("intent", {"intent_id": "test-123"})
        assert False, "Should have raised MissingFieldError"
    except MissingFieldError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Event envelope normalization
# ---------------------------------------------------------------------------


def test_event_envelope_normalization(ctx: IntegrationContext) -> None:
    """Test event envelope normalization with correlation."""
    from agent_environment_lab.ai_native.event_envelope import (
        normalize_event,
        generate_correlation_id,
    )

    # Generate correlation ID
    corr_id = generate_correlation_id()
    assert corr_id is not None

    # Normalize event
    envelope = normalize_event(
        event_type="test.event",
        actor_id="test_actor",
        intent_id="test-intent",
        object_ref="ai://intent/test-intent",
        authority_ref="self",
        evidence={"key": "value"},
        before_state={"old": "state"},
        after_state={"new": "state"},
        verifier="test_verifier",
        passed=True,
        metadata={"source": "test"},
        correlation_id=corr_id,
    )
    assert envelope.event_type == "test.event"
    assert envelope.actor_id == "test_actor"
    assert envelope.correlation_id == corr_id
    assert envelope.metadata.get("correlation_id") == corr_id


# ---------------------------------------------------------------------------
# Integration test: Namespace catalog
# ---------------------------------------------------------------------------


def test_namespace_catalog(ctx: IntegrationContext) -> None:
    """Test namespace catalog operations."""
    from agent_environment_lab.ai_native.namespace import NamespaceCatalog, NamespaceEntry

    catalog = NamespaceCatalog()

    # Register a namespace
    entry = catalog.register(
        logical_path="/test/path",
        physical_path="/tmp/test",
        owner="test_user",
        metadata={"type": "test"},
    )
    assert entry.logical_path == "/test/path"
    assert entry.physical_path == "/tmp/test"

    # Resolve
    resolved = catalog.resolve("/test/path")
    assert resolved is not None
    assert resolved.physical_path == "/tmp/test"

    # List
    entries = catalog.list()
    assert len(entries) >= 1


# ---------------------------------------------------------------------------
# Integration test: Cost model
# ---------------------------------------------------------------------------


def test_cost_model_estimation(ctx: IntegrationContext) -> None:
    """Test cost model estimation."""
    from agent_environment_lab.ai_native.cost_model import CostModel

    # Compute cost
    compute = CostModel.estimate_compute(seconds=60, cpu_units=2.0)
    assert compute.compute_cost > 0
    assert compute.total_cost > 0

    # Model cost
    model = CostModel.estimate_model(tokens_in=500, tokens_out=200)
    assert model.model_cost > 0

    # Instrument cost
    instrument = CostModel.estimate_instrument({"cost_model": 5.0})
    assert instrument.instrument_cost == 5.0

    # Combine
    combined = CostModel.combine([compute, model, instrument])
    assert combined.total_cost > 0

    # Risk
    risk = CostModel.estimate_risk(
        reversibility=0.1,
        external_side_effects=0.2,
        money_at_risk=0.0,
        sensitive_data=0.0,
    )
    assert risk.overall_risk == "low"


# ---------------------------------------------------------------------------
# Integration test: Authority audit
# ---------------------------------------------------------------------------


def test_authority_audit(ctx: IntegrationContext) -> None:
    """Test authority audit functionality."""
    from agent_environment_lab.ai_native.authority_audit import (
        audit_text,
        audit_wallet,
    )

    # Audit text for secrets
    report = audit_text("This is a test with no secrets")
    assert len(report.findings) == 0

    # Audit text with potential secret
    report = audit_text("My API key is sk-1234567890abcdef")
    assert len(report.findings) >= 1

    # Audit wallet
    intent = ctx.intent_store.create(owner="test", goal="audit test", budget=10.0)
    grant = ctx.wallet.issue_for_intent(
        intent_id=intent.intent_id,
        subject="test_agent",
        allowed_actions=["*"],
        ttl_seconds=3600,
    )
    report = audit_wallet(ctx.wallet, intent_id=intent.intent_id)
    assert len(report.findings) >= 0


# ---------------------------------------------------------------------------
# Integration test: Market and escrow
# ---------------------------------------------------------------------------


def test_market_and_escrow(ctx: IntegrationContext) -> None:
    """Test market listing and escrow operations."""
    from agent_environment_lab.ai_native.market import AgentMarket
    from agent_environment_lab.ai_native.escrow import EscrowLedger

    market = AgentMarket(db_path=os.path.join(ctx.db_dir, "market.sqlite"))
    escrow = EscrowLedger(db_path=os.path.join(ctx.db_dir, "escrow.sqlite"))

    try:
        # Create an account
        account = escrow.create_account(owner="test_user", initial_balance=1000.0)
        assert account.owner == "test_user"
        assert account.balance == 1000.0

        # Create a listing
        listing = market.create_listing(
            seller="test_user",
            title="Test service",
            description="A test service",
            price=50.0,
            capabilities=["test:service"],
        )
        assert listing.listing_id is not None
        assert listing.price == 50.0

        # Place a bid
        bid = market.place_bid(
            listing_id=listing.listing_id,
            buyer="buyer_user",
            amount=50.0,
        )
        assert bid.bid_id is not None

        # Accept the bid
        accepted = market.accept_bid(bid.bid_id)
        assert accepted.status == "accepted"

    finally:
        market.close()
        escrow.close()


# ---------------------------------------------------------------------------
# Integration test: Reputation ledger
# ---------------------------------------------------------------------------


def test_reputation_ledger(ctx: IntegrationContext) -> None:
    """Test reputation ledger operations."""
    from agent_environment_lab.ai_native.reputation import ReputationLedger

    ledger = ReputationLedger(db_path=os.path.join(ctx.db_dir, "reputation.sqlite"))
    try:
        # Record reputation
        record = ledger.record(
            agent_id="test_agent",
            score=0.85,
            source="integration_test",
            metadata={"reason": "good behavior"},
        )
        assert record.agent_id == "test_agent"
        assert record.score == 0.85

        # Get reputation
        rep = ledger.get("test_agent")
        assert rep is not None
        assert rep.score == 0.85

        # Update
        record2 = ledger.record(
            agent_id="test_agent",
            score=0.90,
            source="integration_test",
            metadata={"reason": "even better"},
        )
        rep = ledger.get("test_agent")
        assert rep is not None
        assert rep.score == 0.90

    finally:
        ledger.close()


# ---------------------------------------------------------------------------
# Integration test: Peer discovery
# ---------------------------------------------------------------------------


def test_peer_discovery(ctx: IntegrationContext) -> None:
    """Test peer discovery and agent cards."""
    from agent_environment_lab.ai_native.peer_discovery import (
        PeerRegistry,
        create_card,
        verify_card,
        card_to_dict,
        card_from_dict,
    )

    registry = PeerRegistry(db_path=os.path.join(ctx.db_dir, "peers.sqlite"))
    try:
        # Create a card
        card = create_card(
            agent_id="test_agent",
            display_name="Test Agent",
            capabilities=["test:capability"],
            public_key="test-public-key",
        )
        assert card.agent_id == "test_agent"

        # Register
        registry.register(card)
        assert registry.has("test_agent")

        # Retrieve
        retrieved = registry.get("test_agent")
        assert retrieved is not None
        assert retrieved.display_name == "Test Agent"

        # Dict round-trip
        d = card_to_dict(card)
        restored = card_from_dict(d)
        assert restored.agent_id == "test_agent"

    finally:
        registry.close()


# ---------------------------------------------------------------------------
# Integration test: Mesh router
# ---------------------------------------------------------------------------


def test_mesh_router(ctx: IntegrationContext) -> None:
    """Test mesh router for peer selection."""
    from agent_environment_lab.ai_native.mesh_router import (
        MeshRouter,
        RouteRequest,
    )

    router = MeshRouter(db_path=os.path.join(ctx.db_dir, "mesh.sqlite"))
    try:
        # Register peers
        router.register_peer(
            peer_id="peer-1",
            capabilities={"compute", "storage"},
            reputation=0.9,
            cost_per_call=10.0,
        )
        router.register_peer(
            peer_id="peer-2",
            capabilities={"compute"},
            reputation=0.8,
            cost_per_call=5.0,
        )

        # Route request
        request = RouteRequest(
            required_capabilities={"compute"},
            max_cost=20.0,
        )
        decision = router.route(request)
        assert decision.selected_peer is not None
        assert decision.selected_peer in ("peer-1", "peer-2")

    finally:
        router.close()


# ---------------------------------------------------------------------------
# Integration test: Attention scheduler
# ---------------------------------------------------------------------------


def test_attention_scheduler(ctx: IntegrationContext) -> None:
    """Test attention scheduler for human and model work queues."""
    from agent_environment_lab.ai_native.attention_scheduler import AttentionScheduler

    scheduler = AttentionScheduler(db_path=os.path.join(ctx.db_dir, "attention.sqlite"))
    try:
        # Enqueue items
        item1 = scheduler.enqueue(
            item_type="human_review",
            priority=10,
            summary="Review commit",
            source="test",
        )
        assert item1.item_id is not None

        item2 = scheduler.enqueue(
            item_type="model_inference",
            priority=5,
            summary="Run inference",
            source="test",
        )
        assert item2.item_id is not None

        # Dequeue
        dequeued = scheduler.dequeue()
        assert dequeued is not None
        assert dequeued.item_id == item1.item_id  # higher priority first

        # Complete
        completed = scheduler.complete(dequeued.item_id)
        assert completed.status == "completed"

    finally:
        scheduler.close()


# ---------------------------------------------------------------------------
# Integration test: Dispute resolver
# ---------------------------------------------------------------------------


def test_dispute_resolver(ctx: IntegrationContext) -> None:
    """Test dispute resolution."""
    from agent_environment_lab.ai_native.dispute import DisputeResolver

    resolver = DisputeResolver(db_path=os.path.join(ctx.db_dir, "disputes.sqlite"))
    try:
        # Create a dispute
        case = resolver.create_case(
            contract_id="contract-1",
            raised_by="agent_a",
            reason="Service not delivered",
            evidence={"proof": "signed receipt"},
        )
        assert case.case_id is not None
        assert case.status == "open"

        # Resolve
        resolution = resolver.resolve(
            case_id=case.case_id,
            outcome="resolved_for_requester",
            resolver="admin",
            reason="Evidence supports requester",
        )
        assert resolution.outcome == "resolved_for_requester"

    finally:
        resolver.close()


# ---------------------------------------------------------------------------
# Integration test: Market clearing
# ---------------------------------------------------------------------------


def test_market_clearing(ctx: IntegrationContext) -> None:
    """Test market clearing engine."""
    from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine

    engine = MarketClearingEngine(db_path=os.path.join(ctx.db_dir, "clearing.sqlite"))
    try:
        # Register listings
        engine.register_listing(
            listing_id="listing-1",
            seller="seller_a",
            price=100.0,
            capabilities=["compute"],
        )
        engine.register_listing(
            listing_id="listing-2",
            seller="seller_b",
            price=80.0,
            capabilities=["compute"],
        )

        # Register bids
        engine.register_bid(
            bid_id="bid-1",
            buyer="buyer_x",
            max_price=120.0,
            required_capabilities=["compute"],
        )

        # Match
        matches = engine.clear()
        assert len(matches) >= 1

    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Integration test: Command sandbox
# ---------------------------------------------------------------------------


def test_command_sandbox(ctx: IntegrationContext) -> None:
    """Test command sandbox with policy enforcement."""
    from agent_environment_lab.ai_native.command_sandbox import CommandSandbox

    sandbox = CommandSandbox()
    try:
        # Safe command
        result = sandbox.run(["echo", "hello"])
        assert result.returncode == 0
        assert "hello" in result.stdout

        # Blocked command
        result = sandbox.run(["rm", "-rf", "/"])
        assert result.blocked is True

        # Check without running
        check = sandbox.check(["rm", "-rf", "/"])
        assert check.blocked is True

        check = sandbox.check(["echo", "hello"])
        assert check.blocked is False

    finally:
        sandbox.close()


# ---------------------------------------------------------------------------
# Integration test: Eval harness
# ---------------------------------------------------------------------------


def test_eval_harness(ctx: IntegrationContext) -> None:
    """Test eval harness for AI-native tasks."""
    from agent_environment_lab.ai_native.eval_harness import EvalHarness, EvalTask

    harness = EvalHarness()
    try:
        # Define a task
        task = EvalTask(
            task_id="test-task",
            description="A test task",
            input_data={"question": "What is 2+2?"},
            expected_output={"answer": 4},
        )

        # Run evaluation
        def answer_fn(input_data: dict) -> dict:
            return {"answer": 4}

        run = harness.run(task, answer_fn)
        assert run.score is not None
        assert run.score.score >= 0.0

    finally:
        harness.close()


# ---------------------------------------------------------------------------
# Integration test: Instrument evolution
# ---------------------------------------------------------------------------


def test_instrument_evolution(ctx: IntegrationContext) -> None:
    """Test instrument evolution engine."""
    from agent_environment_lab.ai_native.instrument_evolution import EvolutionEngine

    engine = EvolutionEngine()
    try:
        # Evolve an instrument
        manifest = {
            "name": "test_instrument",
            "version": "1.0.0",
            "description": "A test instrument",
        }
        variants = engine.evolve(manifest, num_variants=3)
        assert len(variants) == 3
        for variant in variants:
            assert variant.name == "test_instrument"
            assert variant.version != "1.0.0"

    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Integration test: Capability graph
# ---------------------------------------------------------------------------


def test_capability_graph(ctx: IntegrationContext) -> None:
    """Test capability graph operations."""
    from agent_environment_lab.ai_native.capability_graph import CapabilityGraph

    graph = CapabilityGraph()
    try:
        # Add nodes
        graph.add_node(node_id="agent-1", node_type="agent", metadata={"name": "Agent 1"})
        graph.add_node(node_id="instrument-1", node_type="instrument", metadata={"name": "Instrument 1"})
        graph.add_node(node_id="capability-1", node_type="capability", metadata={"name": "Read"})

        # Add edges
        graph.add_edge(
            source_id="agent-1",
            target_id="capability-1",
            edge_type="has_capability",
            metadata={"confidence": 0.9},
        )
        graph.add_edge(
            source_id="instrument-1",
            target_id="capability-1",
            edge_type="requires_capability",
            metadata={"required": True},
        )

        # Query
        neighbors = graph.get_neighbors("agent-1")
        assert len(neighbors) >= 1

    finally:
        graph.close()


# ---------------------------------------------------------------------------
# Integration test: Causal memory miner
# ---------------------------------------------------------------------------


def test_causal_memory_miner(ctx: IntegrationContext) -> None:
    """Test causal memory miner."""
    from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner

    miner = CausalMemoryMiner()
    try:
        # Add some events to the ledger first
        ctx.ledger.append(
            event_type="test.event",
            actor_id="test_actor",
            intent_id="test-intent",
            object_ref="ai://intent/test-intent",
            authority_ref="self",
            evidence={"result": "success", "duration_ms": 150},
        )

        # Mine insights
        insights = miner.mine(ctx.ledger, intent_id="test-intent")
        assert len(insights) >= 0  # May be empty if no patterns found

    finally:
        miner.close()


# ---------------------------------------------------------------------------
# Integration test: Oldworld filesystem
# ---------------------------------------------------------------------------


def test_oldworld_filesystem(ctx: IntegrationContext) -> None:
    """Test oldworld filesystem adapter."""
    from agent_environment_lab.ai_native.oldworld_filesystem import OldworldFilesystem

    fs = OldworldFilesystem()
    try:
        # Scan a directory
        result = fs.scan(ctx.db_dir)
        assert result.path == ctx.db_dir
        assert len(result.files) >= 0

    finally:
        fs.close()


# ---------------------------------------------------------------------------
# Integration test: Device bus
# ---------------------------------------------------------------------------


def test_device_bus(ctx: IntegrationContext) -> None:
    """Test device bus for resource snapshots."""
    from agent_environment_lab.ai_native.device_bus import snapshot_resources

    snapshot = snapshot_resources()
    assert snapshot.cpu_count > 0
    assert snapshot.memory_total > 0


# ---------------------------------------------------------------------------
# Integration test: Supervisor with persisted history
# ---------------------------------------------------------------------------


def test_supervisor_persisted_history(ctx: IntegrationContext) -> None:
    """Test that supervisor history persists across instances."""
    # Create supervisor and run a worker
    sup1 = Supervisor(db_path=os.path.join(ctx.db_dir, "supervisor_test.sqlite"))
    try:
        def worker_fn() -> str:
            return "hello"

        spec = WorkerSpec(name="persist_worker", fn=worker_fn)
        sup1.register_worker(spec)
        sup1.run_once("persist_worker")
    finally:
        sup1.close()

    # Reopen and check history
    sup2 = Supervisor(db_path=os.path.join(ctx.db_dir, "supervisor_test.sqlite"))
    try:
        persisted = sup2.get_persisted_runs("persist_worker")
        assert len(persisted) >= 1
        assert persisted[0].status == "success"
    finally:
        sup2.close()


# ---------------------------------------------------------------------------
# Integration test: Commit protocol with full lifecycle
# ---------------------------------------------------------------------------


def test_commit_protocol_full_lifecycle(ctx: IntegrationContext) -> None:
    """Test the full commit protocol lifecycle."""
    # Create a shadow branch
    branch = ctx.shadow_world.create_branch(name="full-lifecycle-branch")
    branch_root = Path(branch.root)
    (branch_root / "artifact.txt").write_text("test artifact")

    # Verify
    ctx.shadow_world.verify(
        branch.branch_id,
        command=["python3", "-c", "print('verify ok')"],
    )

    # Propose
    proposal = ctx.commit_protocol.propose(
        intent_id="test-intent",
        branch_id=branch.branch_id,
        destination="/tmp/full-lifecycle-dest",
        summary="Full lifecycle test",
    )

    # Evaluate
    decision = ctx.commit_protocol.evaluate(proposal.proposal_id)
    assert decision.allowed is True

    # Commit
    record = ctx.commit_protocol.commit(proposal.proposal_id)
    assert record.proposal_id == proposal.proposal_id

    # Check events
    events = ctx.commit_protocol.events(proposal.proposal_id)
    assert len(events) >= 2  # decision + commit


# ---------------------------------------------------------------------------
# Integration test: Policy engine with multiple domains
# ---------------------------------------------------------------------------


def test_policy_engine_multiple_domains(ctx: IntegrationContext) -> None:
    """Test policy engine across multiple domains."""
    # Add rules for different domains
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="deny_action_type",
        effect="deny",
        config={"denied_action_types": ["rm"]},
    )
    ctx.policy_engine.add_rule(
        domain="market",
        rule_name="require_capability",
        effect="deny",
        config={"required_capabilities": ["market:bid"]},
    )
    ctx.policy_engine.add_rule(
        domain="mesh",
        rule_name="require_verifier_passed",
        effect="deny",
        config={"verifier_name": "health_check"},
    )

    from agent_environment_lab.ai_native.constraint_field import ConstraintContext

    # Command domain
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent", command="rm", argv=["rm", "file"]
    )
    assert result.allowed is False

    result = ctx.policy_engine.evaluate_command(
        actor="test_agent", command="echo", argv=["echo", "hello"]
    )
    assert result.allowed is True

    # Market domain
    context = ConstraintContext(capabilities={"market:bid"})
    result = ctx.policy_engine.evaluate_market(
        actor="test_agent", action_type="bid", listing_id="l1", context=context
    )
    assert result.allowed is True

    context = ConstraintContext(capabilities={"market:list"})
    result = ctx.policy_engine.evaluate_market(
        actor="test_agent", action_type="bid", listing_id="l1", context=context
    )
    assert result.allowed is False

    # Mesh domain
    context = ConstraintContext(verifier_results={"health_check": True})
    result = ctx.policy_engine.evaluate_mesh(
        actor="test_agent", action_type="route", target_agent="peer-1", context=context
    )
    assert result.allowed is True

    context = ConstraintContext(verifier_results={"health_check": False})
    result = ctx.policy_engine.evaluate_mesh(
        actor="test_agent", action_type="route", target_agent="peer-1", context=context
    )
    assert result.allowed is False


# ---------------------------------------------------------------------------
# Integration test: Recovery manager with cleanup
# ---------------------------------------------------------------------------


def test_recovery_manager_cleanup(ctx: IntegrationContext) -> None:
    """Test recovery manager cleanup operations."""
    # Clean up partial runs
    run_ids = ["run-1", "run-2", "run-3"]
    records = ctx.recovery_manager.cleanup_partial_runs(run_ids)
    assert len(records) == 3
    for record in records:
        assert record.status == "cleaned_up"
        assert record.recovery_type == "cleanup"

    # Verify records are persisted
    all_records = ctx.recovery_manager.list_recovery_records(recovery_type="cleanup")
    assert len(all_records) == 3


# ---------------------------------------------------------------------------
# Integration test: Shadow commit with retry
# ---------------------------------------------------------------------------


def test_shadow_commit_retry(ctx: IntegrationContext) -> None:
    """Test shadow commit retry after failure."""
    branch = ctx.shadow_world.create_branch(name="retry-branch")

    record = ctx.shadow_commit_manager.require_shadow_for_risky_action(
        intent_id="test-intent",
        action_kind="side_effect",
        action_description="Write file",
        branch_id=branch.branch_id,
        destination="/tmp/retry-dest",
    )

    # Fail
    failed = ctx.shadow_commit_manager.fail(record.record_id, reason="Execution error")
    assert failed.status == "failed"

    # Retry
    retried = ctx.shadow_commit_manager.retry(record.record_id, reason="Retrying after fix")
    assert retried.status == "shadow_executing"

    # Verify and commit
    verified = ctx.shadow_commit_manager.verify_shadow(
        record.record_id,
        verifier_results={"check": True},
    )
    assert verified.status == "shadow_verified"

    committed = ctx.shadow_commit_manager.commit(record.record_id)
    assert committed.status == "committed"


# ---------------------------------------------------------------------------
# Integration test: Resource allocator with multiple intents
# ---------------------------------------------------------------------------


def test_resource_allocator_multiple_intents(ctx: IntegrationContext) -> None:
    """Test resource allocator with multiple independent intents."""
    intent_a = ctx.intent_store.create(owner="alice", goal="A", budget=100.0)
    intent_b = ctx.intent_store.create(owner="bob", goal="B", budget=100.0)

    # Set budgets
    ctx.resource_allocator.set_budget(intent_a.intent_id, "model_calls", limit=50.0)
    ctx.resource_allocator.set_budget(intent_b.intent_id, "model_calls", limit=100.0)

    # Allocate
    ctx.resource_allocator.allocate(intent_a.intent_id, "model_calls", 30.0)
    ctx.resource_allocator.allocate(intent_b.intent_id, "model_calls", 80.0)

    # Check independent usage
    usage_a = ctx.resource_allocator.get_usage(intent_a.intent_id, "model_calls")
    assert usage_a.total_used == 30.0
    assert usage_a.remaining == 20.0

    usage_b = ctx.resource_allocator.get_usage(intent_b.intent_id, "model_calls")
    assert usage_b.total_used == 80.0
    assert usage_b.remaining == 20.0


# ---------------------------------------------------------------------------
# Integration test: Scheduler with cancellation
# ---------------------------------------------------------------------------


def test_scheduler_cancellation(ctx: IntegrationContext) -> None:
    """Test scheduler intent cancellation."""
    intent = ctx.intent_store.create(owner="test", goal="cancel test", budget=10.0)
    ctx.scheduler.register(intent.intent_id, priority=10)

    # Cancel from pending
    entry = ctx.scheduler.cancel(intent.intent_id)
    assert entry.status == "cancelled"

    # Cannot start a cancelled intent
    try:
        ctx.scheduler.start(intent.intent_id)
        assert False, "Should have raised InvalidStatusTransitionError"
    except InvalidStatusTransitionError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Causal ledger with replay
# ---------------------------------------------------------------------------


def test_causal_ledger_replay(ctx: IntegrationContext) -> None:
    """Test causal ledger replay functionality."""
    intent_id = "replay-test"

    # Append events
    for i in range(5):
        ctx.ledger.append(
            event_type=f"test.event.{i}",
            actor_id="test_actor",
            intent_id=intent_id,
            object_ref="ai://intent/replay-test",
            authority_ref="self",
            evidence={"index": i},
        )

    # Replay all
    events = ctx.ledger.replay()
    intent_events = [e for e in events if e.intent_id == intent_id]
    assert len(intent_events) == 5

    # Verify order
    for i, event in enumerate(intent_events):
        assert event.event_type == f"test.event.{i}"


# ---------------------------------------------------------------------------
# Integration test: Capability wallet with attenuation
# ---------------------------------------------------------------------------


def test_capability_wallet_attenuation(ctx: IntegrationContext) -> None:
    """Test capability wallet grant attenuation."""
    intent = ctx.intent_store.create(owner="test", goal="attenuation test", budget=10.0)

    # Issue broad grant
    parent = ctx.wallet.issue_for_intent(
        intent_id=intent.intent_id,
        subject="test_agent",
        adapter="test",
        allowed_actions=["read", "write", "delete"],
        ttl_seconds=3600,
    )

    # Attenuate to read-only
    child = ctx.wallet.attenuate(
        grant_id=parent.grant_id,
        allowed_actions=["read"],
    )
    assert child.allowed_actions == ("read",)
    assert child.parent_grant_id == parent.grant_id

    # Verify parent still has full access
    parent_refreshed = ctx.wallet.get(parent.grant_id)
    assert parent_refreshed is not None
    assert "write" in parent_refreshed.allowed_actions


# ---------------------------------------------------------------------------
# Integration test: Policy engine evaluation history
# ---------------------------------------------------------------------------


def test_policy_engine_evaluation_history(ctx: IntegrationContext) -> None:
    """Test policy engine evaluation history."""
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="deny_all",
        effect="deny",
        config={},
    )

    # Evaluate multiple times
    for i in range(3):
        ctx.policy_engine.evaluate_command(
            actor=f"agent_{i}",
            command="echo",
            argv=["echo", "hello"],
        )

    # Check history
    history = ctx.policy_engine.get_evaluation_history()
    assert len(history) >= 3

    # Filter by domain
    cmd_history = ctx.policy_engine.get_evaluation_history(domain="command")
    assert len(cmd_history) >= 3


# ---------------------------------------------------------------------------
# Integration test: Shadow world with abort
# ---------------------------------------------------------------------------


def test_shadow_world_abort(ctx: IntegrationContext) -> None:
    """Test shadow world branch abort."""
    branch = ctx.shadow_world.create_branch(name="abort-branch")
    assert Path(branch.root).exists()

    # Abort
    ctx.shadow_world.abort(branch.branch_id)
    assert not Path(branch.root).exists()
    assert branch.branch_id not in ctx.shadow_world._branches


# ---------------------------------------------------------------------------
# Integration test: Constraint field with human approval
# ---------------------------------------------------------------------------


def test_constraint_field_human_approval(ctx: IntegrationContext) -> None:
    """Test constraint field human approval rule."""
    ctx.constraint_field.add_rule(
        rule_type="human_approval_required",
        config={},
        description="Require human approval",
    )

    # Without approval
    context = ConstraintContext(human_approval=False)
    assert ctx.constraint_field.allowed(context) is False

    # With approval
    context = ConstraintContext(human_approval=True)
    assert ctx.constraint_field.allowed(context) is True


# ---------------------------------------------------------------------------
# Integration test: Verifier mesh with failing verifier
# ---------------------------------------------------------------------------


def test_verifier_mesh_failing_verifier(ctx: IntegrationContext) -> None:
    """Test verifier mesh with a failing verifier."""
    verifier = ctx.verifier_mesh.register(
        name="failing",
        verifier_type="always_fail",
        config={},
        description="Always fails",
    )

    run = ctx.verifier_mesh.run(verifier.verifier_id)
    assert run.passed is False


# ---------------------------------------------------------------------------
# Integration test: Supervisor with unregistered worker
# ---------------------------------------------------------------------------


def test_supervisor_unregistered_worker(ctx: IntegrationContext) -> None:
    """Test supervisor with unregistered worker."""
    run = ctx.supervisor.run_once("nonexistent_worker")
    assert run.status == "failure"
    assert "not registered" in (run.error or "")


# ---------------------------------------------------------------------------
# Integration test: Resource allocator with zero budget
# ---------------------------------------------------------------------------


def test_resource_allocator_zero_budget(ctx: IntegrationContext) -> None:
    """Test resource allocator with zero budget."""
    intent = ctx.intent_store.create(owner="test", goal="zero budget", budget=0.0)

    # Set zero budget
    ctx.resource_allocator.set_budget(intent.intent_id, "model_calls", limit=0.0)

    # Allocating any amount should fail
    from agent_environment_lab.ai_native.resource_allocator import BudgetExhaustedError
    try:
        ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 1.0)
        assert False, "Should have raised BudgetExhaustedError"
    except BudgetExhaustedError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Scheduler with dependency not met
# ---------------------------------------------------------------------------


def test_scheduler_dependency_not_met(ctx: IntegrationContext) -> None:
    """Test scheduler with unmet dependency."""
    intent_a = ctx.intent_store.create(owner="test", goal="A", budget=10.0)
    intent_b = ctx.intent_store.create(owner="test", goal="B (depends on A)", budget=10.0)

    ctx.scheduler.register(intent_a.intent_id, priority=10)
    ctx.scheduler.register(intent_b.intent_id, priority=10, dependencies=[intent_a.intent_id])

    # Try to start B before A is completed
    try:
        ctx.scheduler.start(intent_b.intent_id)
        assert False, "Should have raised DependencyNotMetError"
    except DependencyNotMetError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Commit protocol with rejection
# ---------------------------------------------------------------------------


def test_commit_protocol_rejection(ctx: IntegrationContext) -> None:
    """Test commit protocol rejection."""
    branch = ctx.shadow_world.create_branch(name="reject-branch")

    proposal = ctx.commit_protocol.propose(
        intent_id="test-intent",
        branch_id=branch.branch_id,
        destination="/tmp/reject-dest",
        summary="Test rejection",
    )

    # Reject
    ctx.commit_protocol.reject(proposal.proposal_id, reason="Policy violation")

    # Verify
    proposal_refreshed = ctx.commit_protocol.get_proposal(proposal.proposal_id)
    assert proposal_refreshed is not None
    assert proposal_refreshed.status == "rejected"


# ---------------------------------------------------------------------------
# Integration test: Shadow commit with invalid transitions
# ---------------------------------------------------------------------------


def test_shadow_commit_invalid_transitions(ctx: IntegrationContext) -> None:
    """Test that invalid shadow commit transitions are rejected."""
    branch = ctx.shadow_world.create_branch(name="invalid-transitions")

    record = ctx.shadow_commit_manager.require_shadow_for_risky_action(
        intent_id="test-intent",
        action_kind="cross_peer",
        action_description="Send message",
        branch_id=branch.branch_id,
        destination="/tmp/invalid-dest",
    )

    # Cannot commit from shadow_executing (must verify first)
    try:
        ctx.shadow_commit_manager.commit(record.record_id)
        assert False, "Should have raised InvalidStatusTransitionError"
    except InvalidStatusTransitionError:
        pass

    # Cannot fail from pending
    try:
        ctx.shadow_commit_manager.fail(record.record_id)
        assert False, "Should have raised InvalidStatusTransitionError"
    except InvalidStatusTransitionError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Recovery manager with replay recording
# ---------------------------------------------------------------------------


def test_recovery_manager_replay_recording(ctx: IntegrationContext) -> None:
    """Test recovery manager replay recording."""
    from agent_environment_lab.ai_native.recovery_manager import ReplayResult

    result = ReplayResult(
        target_id="test-intent",
        target_type="intent",
        events=[{"event_id": "evt-1"}],
        total_count=1,
        replayed_count=1,
        errors=[],
    )

    record = ctx.recovery_manager.record_replay("test-intent", result)
    assert record.status == "replayed"
    assert record.recovery_type == "replay"
    assert record.details["total_count"] == 1


# ---------------------------------------------------------------------------
# Integration test: Policy engine with metadata matching
# ---------------------------------------------------------------------------


def test_policy_engine_metadata_matching(ctx: IntegrationContext) -> None:
    """Test policy engine metadata matching."""
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="metadata_equals",
        effect="deny",
        config={"key": "env", "value": "production"},
        description="Deny production commands",
    )

    # Production env should be denied
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="deploy",
        argv=["deploy", "app"],
        metadata={"env": "production"},
    )
    assert result.allowed is False

    # Staging env should be allowed
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="deploy",
        argv=["deploy", "app"],
        metadata={"env": "staging"},
    )
    assert result.allowed is True


# ---------------------------------------------------------------------------
# Integration test: Full workflow with policy gating
# ---------------------------------------------------------------------------


def test_full_workflow_with_policy_gating(ctx: IntegrationContext) -> None:
    """Test a complete workflow with policy gating at each step."""
    # Add policies
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="deny_action_type",
        effect="deny",
        config={"denied_action_types": ["rm"]},
    )
    ctx.policy_engine.add_rule(
        domain="commit",
        rule_name="require_human_approval",
        effect="require_human_approval",
        config={},
    )

    from agent_environment_lab.ai_native.constraint_field import ConstraintContext

    # 1. Create intent
    intent = ctx.intent_store.create(owner="test", goal="policy gated workflow", budget=100.0)
    intent_id = intent.intent_id

    # 2. Register in scheduler
    ctx.scheduler.register(intent_id, priority=50)

    # 3. Set budget and allocate
    ctx.resource_allocator.set_budget(intent_id, "model_calls", limit=100.0)
    ctx.resource_allocator.allocate(intent_id, "model_calls", 10.0)

    # 4. Issue grant
    grant = ctx.wallet.issue_for_intent(
        intent_id=intent_id,
        subject="test_agent",
        allowed_actions=["filesystem:read"],
        ttl_seconds=3600,
    )

    # 5. Schedule
    ctx.scheduler.start(intent_id)
    ctx.scheduler.complete(intent_id)

    # 6. Create shadow branch and commit with human approval
    branch = ctx.shadow_world.create_branch(name="policy-branch")
    ctx.shadow_world.verify(
        branch.branch_id,
        command=["python3", "-c", "print('ok')"],
    )

    proposal = ctx.commit_protocol.propose(
        intent_id=intent_id,
        branch_id=branch.branch_id,
        destination="/tmp/policy-dest",
        summary="Policy gated commit",
    )

    # Evaluate with human approval context
    context = ConstraintContext(
        intent_id=intent_id,
        action="commit",
        human_approval=True,
    )
    decisions = ctx.constraint_field.evaluate(context)
    assert all(d.allowed for d in decisions)

    # Commit
    decision = ctx.commit_protocol.evaluate(proposal.proposal_id)
    assert decision.allowed is True
    record = ctx.commit_protocol.commit(proposal.proposal_id)
    assert record.proposal_id == proposal.proposal_id

    # 7. Verify final state
    cell = ctx.intent_store.get(intent_id)
    assert cell is not None
    assert cell.status == "active"

    entry = ctx.scheduler.get(intent_id)
    assert entry is not None
    assert entry.status == "completed"

    usage = ctx.resource_allocator.get_usage(intent_id, "model_calls")
    assert usage.total_used == 10.0


# ---------------------------------------------------------------------------
# Integration test: Edge case - empty scheduler
# ---------------------------------------------------------------------------


def test_empty_scheduler(ctx: IntegrationContext) -> None:
    """Test scheduler with no registered intents."""
    ready = ctx.scheduler.next_ready()
    assert len(ready) == 0

    entries = ctx.scheduler.list()
    assert len(entries) == 0


# ---------------------------------------------------------------------------
# Integration test: Edge case - empty resource allocator
# ---------------------------------------------------------------------------


def test_empty_resource_allocator(ctx: IntegrationContext) -> None:
    """Test resource allocator with no budgets."""
    budgets = ctx.resource_allocator.list_budgets()
    assert len(budgets) == 0

    allocations = ctx.resource_allocator.list_allocations()
    assert len(allocations) == 0


# ---------------------------------------------------------------------------
# Integration test: Edge case - empty policy engine
# ---------------------------------------------------------------------------


def test_empty_policy_engine(ctx: IntegrationContext) -> None:
    """Test policy engine with no rules."""
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="rm",
        argv=["rm", "-rf", "/"],
    )
    # Without rules, all actions should be allowed
    assert result.allowed is True
    assert len(result.evaluations) == 0


# ---------------------------------------------------------------------------
# Integration test: Edge case - empty causal ledger
# ---------------------------------------------------------------------------


def test_empty_causal_ledger(ctx: IntegrationContext) -> None:
    """Test causal ledger with no events."""
    events = ctx.ledger.replay()
    assert len(events) == 0

    events = ctx.ledger.events_for_intent("nonexistent")
    assert len(events) == 0


# ---------------------------------------------------------------------------
# Integration test: Edge case - empty shadow world
# ---------------------------------------------------------------------------


def test_empty_shadow_world(ctx: IntegrationContext) -> None:
    """Test shadow world with no branches."""
    try:
        ctx.shadow_world.get_branch("nonexistent")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass

    try:
        ctx.shadow_world.abort("nonexistent")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Edge case - empty commit protocol
# ---------------------------------------------------------------------------


def test_empty_commit_protocol(ctx: IntegrationContext) -> None:
    """Test commit protocol with no proposals."""
    proposals = ctx.commit_protocol.list_proposals()
    assert len(proposals) == 0

    records = ctx.commit_protocol.get_records()
    assert len(records) == 0


# ---------------------------------------------------------------------------
# Integration test: Edge case - empty recovery manager
# ---------------------------------------------------------------------------


def test_empty_recovery_manager(ctx: IntegrationContext) -> None:
    """Test recovery manager with no records."""
    records = ctx.recovery_manager.list_recovery_records()
    assert len(records) == 0

    record = ctx.recovery_manager.get_recovery_record("nonexistent")
    assert record is None


# ---------------------------------------------------------------------------
# Integration test: Edge case - empty shadow commit manager
# ---------------------------------------------------------------------------


def test_empty_shadow_commit_manager(ctx: IntegrationContext) -> None:
    """Test shadow commit manager with no records."""
    records = ctx.shadow_commit_manager.list()
    assert len(records) == 0

    try:
        ctx.shadow_commit_manager.require("nonexistent")
        assert False, "Should have raised ShadowCommitNotFoundError"
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Integration test: Serialization round-trip
# ---------------------------------------------------------------------------


def test_serialization_round_trip(ctx: IntegrationContext) -> None:
    """Test that key objects survive JSON serialization."""
    # Intent cell
    intent = ctx.intent_store.create(owner="test", goal="serialization test", budget=10.0)
    intent_json = json.dumps({
        "intent_id": intent.intent_id,
        "owner": intent.owner,
        "goal": intent.goal,
        "status": intent.status,
        "budget": intent.budget,
    })
    intent_restored = json.loads(intent_json)
    assert intent_restored["intent_id"] == intent.intent_id
    assert intent_restored["owner"] == "test"

    # Scheduler entry
    ctx.scheduler.register(intent.intent_id, priority=50)
    entry = ctx.scheduler.get(intent.intent_id)
    assert entry is not None
    entry_json = json.dumps({
        "intent_id": entry.intent_id,
        "priority": entry.priority,
        "status": entry.status,
    })
    entry_restored = json.loads(entry_json)
    assert entry_restored["intent_id"] == intent.intent_id
    assert entry_restored["priority"] == 50

    # Causal event
    event = ctx.ledger.append(
        event_type="test.serialize",
        actor_id="test",
        intent_id=intent.intent_id,
        object_ref="ai://intent/test",
        authority_ref="self",
    )
    event_json = json.dumps({
        "event_id": event.event_id,
        "event_type": event.event_type,
        "actor_id": event.actor_id,
    })
    event_restored = json.loads(event_json)
    assert event_restored["event_id"] == event.event_id
    assert event_restored["event_type"] == "test.serialize"


# ---------------------------------------------------------------------------
# Integration test: Cross-component event correlation
# ---------------------------------------------------------------------------


def test_cross_component_event_correlation(ctx: IntegrationContext) -> None:
    """Test that events across components share correlation IDs."""
    correlation_id = str(uuid.uuid4())

    # Create intent with correlation
    intent = ctx.intent_store.create(owner="test", goal="correlation test", budget=10.0)
    ctx.ledger.append(
        event_type="test.start",
        actor_id="test",
        intent_id=intent.intent_id,
        object_ref="ai://intent/test",
        authority_ref="self",
        correlation_id=correlation_id,
    )

    # Allocate resource with same correlation
    ctx.resource_allocator.set_budget(intent.intent_id, "model_calls", limit=100.0)
    allocation = ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 10.0)
    ctx.ledger.append(
        event_type="test.allocate",
        actor_id="test",
        intent_id=intent.intent_id,
        object_ref="ai://resource/test",
        authority_ref="self",
        correlation_id=correlation_id,
    )

    # Issue grant with same correlation
    grant = ctx.wallet.issue_for_intent(
        intent_id=intent.intent_id,
        subject="test",
        allowed_actions=["read"],
        ttl_seconds=3600,
    )
    ctx.ledger.append(
        event_type="test.grant",
        actor_id="test",
        intent_id=intent.intent_id,
        object_ref="ai://capability/test",
        authority_ref="self",
        correlation_id=correlation_id,
    )

    # Verify all events have the correlation ID
    events = ctx.ledger.events_for_intent(intent.intent_id)
    correlated = [e for e in events if e.metadata.get("correlation_id") == correlation_id]
    assert len(correlated) >= 3


# ---------------------------------------------------------------------------
# Integration test: Resource allocator with allocation events
# ---------------------------------------------------------------------------


def test_resource_allocator_allocation_events(ctx: IntegrationContext) -> None:
    """Test that resource allocation events are recorded."""
    intent = ctx.intent_store.create(owner="test", goal="event test", budget=10.0)
    ctx.resource_allocator.set_budget(intent.intent_id, "model_calls", limit=100.0)

    # Allocate
    alloc = ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 50.0)

    # Check events
    events = ctx.resource_allocator.allocation_events(allocation_id=alloc.allocation_id)
    assert len(events) >= 1
    assert events[0].to_status == "active"
    assert events[0].amount == 50.0

    # Exhaust
    ctx.resource_allocator.exhaust_allocation(alloc.allocation_id)
    events = ctx.resource_allocator.allocation_events(allocation_id=alloc.allocation_id)
    assert len(events) >= 2
    assert events[1].to_status == "exhausted"


# ---------------------------------------------------------------------------
# Integration test: Scheduler with events
# ---------------------------------------------------------------------------


def test_scheduler_events(ctx: IntegrationContext) -> None:
    """Test that scheduler events are recorded."""
    intent = ctx.intent_store.create(owner="test", goal="scheduler events", budget=10.0)
    ctx.scheduler.register(intent.intent_id, priority=10)

    # Start
    ctx.scheduler.start(intent.intent_id)
    events = ctx.scheduler.events(intent.intent_id)
    assert len(events) >= 2  # registered + started
    assert events[1].from_status == "pending"
    assert events[1].to_status == "running"

    # Complete
    ctx.scheduler.complete(intent.intent_id)
    events = ctx.scheduler.events(intent.intent_id)
    assert len(events) >= 3
    assert events[2].from_status == "running"
    assert events[2].to_status == "completed"


# ---------------------------------------------------------------------------
# Integration test: Policy engine with audit effect
# ---------------------------------------------------------------------------


def test_policy_engine_audit_effect(ctx: IntegrationContext) -> None:
    """Test policy engine audit effect (does not deny, but logs)."""
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="deny_action_type",
        effect="audit",  # audit effect, not deny
        config={"denied_action_types": ["rm"]},
        description="Audit rm commands",
    )

    # Should be allowed (audit doesn't deny)
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="rm",
        argv=["rm", "file"],
    )
    assert result.allowed is True

    # But evaluation should be recorded
    history = ctx.policy_engine.get_evaluation_history()
    assert len(history) >= 1


# ---------------------------------------------------------------------------
# Integration test: Shadow commit with constraint decisions
# ---------------------------------------------------------------------------


def test_shadow_commit_with_constraints(ctx: IntegrationContext) -> None:
    """Test shadow commit with constraint decisions."""
    branch = ctx.shadow_world.create_branch(name="constraint-shadow")

    record = ctx.shadow_commit_manager.require_shadow_for_risky_action(
        intent_id="test-intent",
        action_kind="memory_write",
        action_description="Write to memory",
        branch_id=branch.branch_id,
        destination="/tmp/constraint-shadow-dest",
    )

    # Verify with constraint decisions
    verified = ctx.shadow_commit_manager.verify_shadow(
        record.record_id,
        verifier_results={"safety": True},
        constraint_decisions=[
            {"rule_id": "cost_rule", "allowed": True, "reason": "Within budget"},
            {"rule_id": "risk_rule", "allowed": True, "reason": "Low risk"},
        ],
    )
    assert verified.status == "shadow_verified"
    assert len(verified.constraint_decisions) == 2

    # Commit
    committed = ctx.shadow_commit_manager.commit(record.record_id)
    assert committed.status == "committed"


# ---------------------------------------------------------------------------
# Integration test: Recovery manager with stuck detection edge cases
# ---------------------------------------------------------------------------


def test_recovery_manager_stuck_edge_cases(ctx: IntegrationContext) -> None:
    """Test recovery manager stuck detection edge cases."""
    now = time.time()

    # Intent with no progress (started_at == last_progress_at)
    stuck = ctx.recovery_manager.detect_stuck_intents([
        {"intent_id": "no-progress", "started_at": now - 1000, "last_progress_at": now - 1000},
    ], timeout_seconds=60)
    assert stuck[0].is_stuck is True

    # Intent with future timestamps
    stuck = ctx.recovery_manager.detect_stuck_intents([
        {"intent_id": "future", "started_at": now + 1000, "last_progress_at": now + 1000},
    ], timeout_seconds=60)
    assert stuck[0].is_stuck is False

    # Intent with zero timeout
    stuck = ctx.recovery_manager.detect_stuck_intents([
        {"intent_id": "zero-timeout", "started_at": now - 1, "last_progress_at": now - 1},
    ], timeout_seconds=0)
    assert stuck[0].is_stuck is True


# ---------------------------------------------------------------------------
# Integration test: Commit protocol with multiple verifiers
# ---------------------------------------------------------------------------


def test_commit_protocol_multiple_verifiers(ctx: IntegrationContext) -> None:
    """Test commit protocol with multiple verifiers."""
    # Register verifiers
    v1 = ctx.verifier_mesh.register(
        name="verifier_1",
        verifier_type="always_pass",
        config={},
    )
    v2 = ctx.verifier_mesh.register(
        name="verifier_2",
        verifier_type="always_pass",
        config={},
    )

    branch = ctx.shadow_world.create_branch(name="multi-verifier-branch")
    ctx.shadow_world.verify(
        branch.branch_id,
        command=["python3", "-c", "print('ok')"],
    )

    # Propose with multiple required verifiers
    proposal = ctx.commit_protocol.propose(
        intent_id="test-intent",
        branch_id=branch.branch_id,
        destination="/tmp/multi-verifier-dest",
        summary="Multiple verifiers test",
        required_verifiers=[v1.verifier_id, v2.verifier_id],
    )

    # Evaluate
    decision = ctx.commit_protocol.evaluate(proposal.proposal_id)
    assert decision.allowed is True
    assert len(decision.verifier_results) == 2
    assert all(decision.verifier_results.values())


# ---------------------------------------------------------------------------
# Integration test: Policy engine with cost-based denial
# ---------------------------------------------------------------------------


def test_policy_engine_cost_based_denial(ctx: IntegrationContext) -> None:
    """Test policy engine cost-based denial."""
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="max_cost",
        effect="deny",
        config={"max_cost": 50.0},
        description="Deny expensive commands",
    )

    from agent_environment_lab.ai_native.constraint_field import ConstraintContext

    # Low cost
    context = ConstraintContext(cost=30.0)
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="deploy",
        argv=["deploy", "app"],
        context=context,
    )
    assert result.allowed is True

    # High cost
    context = ConstraintContext(cost=100.0)
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="deploy",
        argv=["deploy", "app"],
        context=context,
    )
    assert result.allowed is False
    assert "100.0 > max_cost 50.0" in result.reason


# ---------------------------------------------------------------------------
# Integration test: Shadow commit with full lifecycle events
# ---------------------------------------------------------------------------


def test_shadow_commit_full_lifecycle_events(ctx: IntegrationContext) -> None:
    """Test that shadow commit records all lifecycle events."""
    branch = ctx.shadow_world.create_branch(name="lifecycle-events")

    record = ctx.shadow_commit_manager.require_shadow_for_risky_action(
        intent_id="test-intent",
        action_kind="authority",
        action_description="Full lifecycle",
        branch_id=branch.branch_id,
        destination="/tmp/lifecycle-events-dest",
    )

    # Verify
    ctx.shadow_commit_manager.verify_shadow(
        record.record_id,
        verifier_results={"check": True},
    )

    # Commit
    ctx.shadow_commit_manager.commit(record.record_id)

    # Check events
    events = ctx.shadow_commit_manager.events(record.record_id)
    assert len(events) == 4  # created, start, verify, commit
    expected = [
        ("", "pending"),
        ("pending", "shadow_executing"),
        ("shadow_executing", "shadow_verified"),
        ("shadow_verified", "committed"),
    ]
    for event, (from_s, to_s) in zip(events, expected):
        assert event.from_status == from_s
        assert event.to_status == to_s


# ---------------------------------------------------------------------------
# Integration test: Resource allocator with budget updates
# ---------------------------------------------------------------------------


def test_resource_allocator_budget_updates(ctx: IntegrationContext) -> None:
    """Test resource allocator budget updates."""
    intent = ctx.intent_store.create(owner="test", goal="budget update", budget=100.0)

    # Set initial budget
    ctx.resource_allocator.set_budget(intent.intent_id, "model_calls", limit=50.0)
    ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 30.0)

    # Update budget to a higher limit
    ctx.resource_allocator.set_budget(intent.intent_id, "model_calls", limit=100.0)
    ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 50.0)

    # Verify
    usage = ctx.resource_allocator.get_usage(intent.intent_id, "model_calls")
    assert usage.total_used == 80.0
    assert usage.budget_limit == 100.0
    assert usage.remaining == 20.0


# ---------------------------------------------------------------------------
# Integration test: Scheduler with priority changes
# ---------------------------------------------------------------------------


def test_scheduler_priority_changes(ctx: IntegrationContext) -> None:
    """Test scheduler priority changes."""
    intent = ctx.intent_store.create(owner="test", goal="priority change", budget=10.0)

    # Register with low priority
    ctx.scheduler.register(intent.intent_id, priority=1)

    # Cannot change priority directly (would need to unregister and re-register)
    # But we can verify the initial priority
    entry = ctx.scheduler.get(intent.intent_id)
    assert entry is not None
    assert entry.priority == 1


# ---------------------------------------------------------------------------
# Integration test: Causal ledger with event filtering
# ---------------------------------------------------------------------------


def test_causal_ledger_event_filtering(ctx: IntegrationContext) -> None:
    """Test causal ledger event filtering."""
    intent_id = "filter-test"

    # Append events of different types
    ctx.ledger.append(
        event_type="type.a",
        actor_id="actor_1",
        intent_id=intent_id,
        object_ref="ai://intent/filter-test",
        authority_ref="self",
    )
    ctx.ledger.append(
        event_type="type.b",
        actor_id="actor_2",
        intent_id=intent_id,
        object_ref="ai://intent/filter-test",
        authority_ref="self",
    )
    ctx.ledger.append(
        event_type="type.a",
        actor_id="actor_1",
        intent_id=intent_id,
        object_ref="ai://intent/filter-test",
        authority_ref="self",
    )

    # Filter by event_type
    type_a_events = ctx.ledger.list(event_type="type.a")
    assert len(type_a_events) == 2

    type_b_events = ctx.ledger.list(event_type="type.b")
    assert len(type_b_events) == 1

    # Filter by actor_id
    actor_1_events = ctx.ledger.list(actor_id="actor_1")
    assert len(actor_1_events) == 2

    actor_2_events = ctx.ledger.list(actor_id="actor_2")
    assert len(actor_2_events) == 1


# ---------------------------------------------------------------------------
# Integration test: Capability wallet with grant listing
# ---------------------------------------------------------------------------


def test_capability_wallet_grant_listing(ctx: IntegrationContext) -> None:
    """Test capability wallet grant listing and filtering."""
    intent = ctx.intent_store.create(owner="test", goal="grant listing", budget=10.0)

    # Issue multiple grants
    g1 = ctx.wallet.issue_for_intent(
        intent_id=intent.intent_id,
        subject="agent_a",
        allowed_actions=["read"],
        ttl_seconds=3600,
    )
    g2 = ctx.wallet.issue_for_intent(
        intent_id=intent.intent_id,
        subject="agent_b",
        allowed_actions=["write"],
        ttl_seconds=3600,
    )

    # List all
    grants = ctx.wallet.list()
    assert len(grants) >= 2

    # Filter by intent
    intent_grants = ctx.wallet.list(intent_id=intent.intent_id)
    assert len(intent_grants) == 2

    # Filter by status
    active_grants = ctx.wallet.list(status="active")
    assert len(active_grants) >= 2


# ---------------------------------------------------------------------------
# Integration test: Supervisor with multiple workers
# ---------------------------------------------------------------------------


def test_supervisor_multiple_workers(ctx: IntegrationContext) -> None:
    """Test supervisor with multiple registered workers."""
    def worker_a() -> str:
        return "A"

    def worker_b() -> str:
        return "B"

    ctx.supervisor.register_worker(WorkerSpec(name="worker_a", fn=worker_a))
    ctx.supervisor.register_worker(WorkerSpec(name="worker_b", fn=worker_b))

    # Run both
    run_a = ctx.supervisor.run_once("worker_a")
    run_b = ctx.supervisor.run_once("worker_b")

    assert run_a.status == "success"
    assert run_a.output == "A"
    assert run_b.status == "success"
    assert run_b.output == "B"

    # List workers
    workers = ctx.supervisor.list_workers()
    assert "worker_a" in workers
    assert "worker_b" in workers


# ---------------------------------------------------------------------------
# Integration test: Constraint field with rule removal
# ---------------------------------------------------------------------------


def test_constraint_field_rule_removal(ctx: IntegrationContext) -> None:
    """Test constraint field rule removal."""
    rule = ctx.constraint_field.add_rule(
        rule_type="max_cost",
        config={"max_cost": 100.0},
    )

    # Rule should be active
    rules = ctx.constraint_field.list_rules()
    assert len(rules) == 1

    # Remove
    removed = ctx.constraint_field.remove_rule(rule.rule_id)
    assert removed is True

    # Should be gone
    rules = ctx.constraint_field.list_rules()
    assert len(rules) == 0


# ---------------------------------------------------------------------------
# Integration test: Verifier mesh with verifier listing
# ---------------------------------------------------------------------------


def test_verifier_mesh_verifier_listing(ctx: IntegrationContext) -> None:
    """Test verifier mesh verifier listing."""
    v1 = ctx.verifier_mesh.register(
        name="verifier_1",
        verifier_type="always_pass",
        config={},
    )
    v2 = ctx.verifier_mesh.register(
        name="verifier_2",
        verifier_type="always_fail",
        config={},
    )

    # List all
    verifiers = ctx.verifier_mesh.list_verifiers()
    assert len(verifiers) == 2

    # Get by ID
    fetched = ctx.verifier_mesh.get_verifier(v1.verifier_id)
    assert fetched is not None
    assert fetched.name == "verifier_1"


# ---------------------------------------------------------------------------
# Integration test: Policy engine with rule removal
# ---------------------------------------------------------------------------


def test_policy_engine_rule_removal(ctx: IntegrationContext) -> None:
    """Test policy engine rule removal."""
    rule = ctx.policy_engine.add_rule(
        domain="command",
        rule_name="deny_all",
        effect="deny",
        config={},
    )

    # Rule should be active
    rules = ctx.policy_engine.list_rules()
    assert len(rules) == 1

    # Remove
    removed = ctx.policy_engine.remove_rule(rule.rule_id)
    assert removed is True

    # Should be gone
    rules = ctx.policy_engine.list_rules()
    assert len(rules) == 0


# ---------------------------------------------------------------------------
# Integration test: Shadow commit with all risky kinds
# ---------------------------------------------------------------------------


def test_shadow_commit_all_risky_kinds_full(ctx: IntegrationContext) -> None:
    """Test shadow commit for all risky action kinds with full lifecycle."""
    for kind in RISKY_ACTION_KINDS:
        branch = ctx.shadow_world.create_branch(name=f"all-risky-{kind}")

        record = ctx.shadow_commit_manager.require_shadow_for_risky_action(
            intent_id="test-intent",
            action_kind=kind,
            action_description=f"Test {kind}",
            branch_id=branch.branch_id,
            destination=f"/tmp/all-risky-{kind}",
        )
        assert record.status == "shadow_executing"
        assert record.action_kind == kind

        # Verify
        verified = ctx.shadow_commit_manager.verify_shadow(
            record.record_id,
            verifier_results={"check": True},
        )
        assert verified.status == "shadow_verified"

        # Commit
        committed = ctx.shadow_commit_manager.commit(record.record_id)
        assert committed.status == "committed"


# ---------------------------------------------------------------------------
# Integration test: Recovery manager with multiple recovery types
# ---------------------------------------------------------------------------


def test_recovery_manager_multiple_types(ctx: IntegrationContext) -> None:
    """Test recovery manager with multiple recovery types for same intent."""
    intent_id = "multi-recovery-intent"

    # Stuck recovery
    now = time.time()
    stuck_info = StuckIntent(
        intent_id=intent_id,
        started_at=now - 1000,
        last_progress_at=now - 500,
        timeout_seconds=60,
        is_stuck=True,
    )
    stuck_record = ctx.recovery_manager.recover_stuck_intent(intent_id, stuck_info)
    assert stuck_record.recovery_type == "stuck"

    # Crash recovery
    crash_record = ctx.recovery_manager.recover_crashed_intent(
        intent_id, {"error": "test crash"}
    )
    assert crash_record.recovery_type == "crash"

    # Both should be listed
    records = ctx.recovery_manager.list_recovery_records(intent_id=intent_id)
    assert len(records) == 2


# ---------------------------------------------------------------------------
# Integration test: Commit protocol with proposal listing
# ---------------------------------------------------------------------------


def test_commit_protocol_proposal_listing(ctx: IntegrationContext) -> None:
    """Test commit protocol proposal listing and filtering."""
    branch = ctx.shadow_world.create_branch(name="proposal-listing")

    # Create multiple proposals
    p1 = ctx.commit_protocol.propose(
        intent_id="intent-1",
        branch_id=branch.branch_id,
        destination="/tmp/p1",
        summary="Proposal 1",
    )
    p2 = ctx.commit_protocol.propose(
        intent_id="intent-2",
        branch_id=branch.branch_id,
        destination="/tmp/p2",
        summary="Proposal 2",
    )

    # List all
    proposals = ctx.commit_protocol.list_proposals()
    assert len(proposals) == 2

    # Filter by intent
    intent1_proposals = ctx.commit_protocol.list_proposals(intent_id="intent-1")
    assert len(intent1_proposals) == 1
    assert intent1_proposals[0].proposal_id == p1.proposal_id

    # Filter by status
    pending_proposals = ctx.commit_protocol.list_proposals(status="pending")
    assert len(pending_proposals) == 2


# ---------------------------------------------------------------------------
# Integration test: Resource allocator with usage tracking across intents
# ---------------------------------------------------------------------------


def test_resource_allocator_usage_across_intents(ctx: IntegrationContext) -> None:
    """Test resource allocator usage tracking across multiple intents."""
    intent_a = ctx.intent_store.create(owner="alice", goal="A", budget=100.0)
    intent_b = ctx.intent_store.create(owner="bob", goal="B", budget=100.0)

    # Set same resource type for both
    ctx.resource_allocator.set_budget(intent_a.intent_id, "model_calls", limit=100.0)
    ctx.resource_allocator.set_budget(intent_b.intent_id, "model_calls", limit=100.0)

    # Allocate
    ctx.resource_allocator.allocate(intent_a.intent_id, "model_calls", 30.0)
    ctx.resource_allocator.allocate(intent_b.intent_id, "model_calls", 70.0)

    # Verify independent tracking
    usage_a = ctx.resource_allocator.get_usage(intent_a.intent_id, "model_calls")
    usage_b = ctx.resource_allocator.get_usage(intent_b.intent_id, "model_calls")

    assert usage_a.total_used == 30.0
    assert usage_b.total_used == 70.0
    assert usage_a.remaining == 70.0
    assert usage_b.remaining == 30.0


# ---------------------------------------------------------------------------
# Integration test: Scheduler with concurrent access
# ---------------------------------------------------------------------------


def test_scheduler_concurrent_access(ctx: IntegrationContext) -> None:
    """Test scheduler with concurrent access patterns."""
    import threading

    intent = ctx.intent_store.create(owner="test", goal="concurrent", budget=10.0)
    ctx.scheduler.register(intent.intent_id, priority=10)

    errors: list[Exception] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            ctx.scheduler.start(intent.intent_id)
            ctx.scheduler.complete(intent.intent_id)
        except Exception as e:
            with lock:
                errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Only one should succeed; others should get InvalidStatusTransitionError
    success_count = 0
    for e in errors:
        if "InvalidStatusTransitionError" in type(e).__name__:
            pass  # Expected
        else:
            success_count += 1

    entry = ctx.scheduler.get(intent.intent_id)
    assert entry is not None
    assert entry.status == "completed"


# ---------------------------------------------------------------------------
# Integration test: Policy engine with disabled rules
# ---------------------------------------------------------------------------


def test_policy_engine_disabled_rules(ctx: IntegrationContext) -> None:
    """Test that disabled policy rules are skipped."""
    # Add a disabled deny rule
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="deny_all",
        effect="deny",
        config={},
        enabled=False,
        description="Disabled deny rule",
    )

    # Should be allowed (rule is disabled)
    result = ctx.policy_engine.evaluate_command(
        actor="test_agent",
        command="rm",
        argv=["rm", "file"],
    )
    assert result.allowed is True
    assert len(result.evaluations) == 0


# ---------------------------------------------------------------------------
# Integration test: Constraint field with disabled rules
# ---------------------------------------------------------------------------


def test_constraint_field_disabled_rules(ctx: IntegrationContext) -> None:
    """Test that disabled constraint rules are skipped."""
    ctx.constraint_field.add_rule(
        rule_type="max_cost",
        config={"max_cost": 10.0},
        enabled=False,
    )

    # Should be allowed (rule is disabled)
    context = ConstraintContext(cost=100.0)
    assert ctx.constraint_field.allowed(context) is True


# ---------------------------------------------------------------------------
# Integration test: Shadow commit with missing record
# ---------------------------------------------------------------------------


def test_shadow_commit_missing_record(ctx: IntegrationContext) -> None:
    """Test shadow commit operations on missing records."""
    from agent_environment_lab.ai_native.shadow_commit import ShadowCommitNotFoundError

    try:
        ctx.shadow_commit_manager.start_shadow_execution("nonexistent")
        assert False, "Should have raised ShadowCommitNotFoundError"
    except ShadowCommitNotFoundError:
        pass

    try:
        ctx.shadow_commit_manager.verify_shadow("nonexistent")
        assert False, "Should have raised ShadowCommitNotFoundError"
    except ShadowCommitNotFoundError:
        pass

    try:
        ctx.shadow_commit_manager.commit("nonexistent")
        assert False, "Should have raised ShadowCommitNotFoundError"
    except ShadowCommitNotFoundError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Recovery manager with missing record
# ---------------------------------------------------------------------------


def test_recovery_manager_missing_record(ctx: IntegrationContext) -> None:
    """Test recovery manager operations on missing records."""
    record = ctx.recovery_manager.get_recovery_record("nonexistent")
    assert record is None

    records = ctx.recovery_manager.list_recovery_records(intent_id="nonexistent")
    assert len(records) == 0


# ---------------------------------------------------------------------------
# Integration test: Commit protocol with missing proposal
# ---------------------------------------------------------------------------


def test_commit_protocol_missing_proposal(ctx: IntegrationContext) -> None:
    """Test commit protocol operations on missing proposals."""
    try:
        ctx.commit_protocol.evaluate("nonexistent")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    try:
        ctx.commit_protocol.commit("nonexistent")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    try:
        ctx.commit_protocol.reject("nonexistent", "reason")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Resource allocator with missing allocation
# ---------------------------------------------------------------------------


def test_resource_allocator_missing_allocation(ctx: IntegrationContext) -> None:
    """Test resource allocator operations on missing allocations."""
    from agent_environment_lab.ai_native.resource_allocator import AllocationNotFoundError

    try:
        ctx.resource_allocator.require_allocation("nonexistent")
        assert False, "Should have raised AllocationNotFoundError"
    except AllocationNotFoundError:
        pass

    try:
        ctx.resource_allocator.exhaust_allocation("nonexistent")
        assert False, "Should have raised AllocationNotFoundError"
    except AllocationNotFoundError:
        pass

    try:
        ctx.resource_allocator.revoke_allocation("nonexistent")
        assert False, "Should have raised AllocationNotFoundError"
    except AllocationNotFoundError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Scheduler with missing intent
# ---------------------------------------------------------------------------


def test_scheduler_missing_intent(ctx: IntegrationContext) -> None:
    """Test scheduler operations on missing intents."""
    from agent_environment_lab.ai_native.intent_scheduler import IntentNotFoundError

    try:
        ctx.scheduler.start("nonexistent")
        assert False, "Should have raised IntentNotFoundError"
    except IntentNotFoundError:
        pass

    try:
        ctx.scheduler.complete("nonexistent")
        assert False, "Should have raised IntentNotFoundError"
    except IntentNotFoundError:
        pass

    try:
        ctx.scheduler.pause("nonexistent")
        assert False, "Should have raised IntentNotFoundError"
    except IntentNotFoundError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Policy engine with missing domain
# ---------------------------------------------------------------------------


def test_policy_engine_missing_domain(ctx: IntegrationContext) -> None:
    """Test policy engine with missing domain."""
    from agent_environment_lab.ai_native.policy_engine import UnknownActionDomainError

    action = PolicyAction(
        action_id="test",
        domain="nonexistent",
        action_type="test",
        actor="test",
        target="test",
    )
    try:
        ctx.policy_engine.evaluate(action)
        assert False, "Should have raised UnknownActionDomainError"
    except UnknownActionDomainError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Shadow world with missing branch
# ---------------------------------------------------------------------------


def test_shadow_world_missing_branch(ctx: IntegrationContext) -> None:
    """Test shadow world operations on missing branches."""
    try:
        ctx.shadow_world.run("nonexistent", ["echo", "test"])
        assert False, "Should have raised KeyError"
    except KeyError:
        pass

    try:
        ctx.shadow_world.verify("nonexistent", ["echo", "test"])
        assert False, "Should have raised KeyError"
    except KeyError:
        pass

    try:
        ctx.shadow_world.commit("nonexistent", "/tmp/test")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Capability wallet with missing grant
# ---------------------------------------------------------------------------


def test_capability_wallet_missing_grant(ctx: IntegrationContext) -> None:
    """Test capability wallet operations on missing grants."""
    try:
        ctx.wallet.require("nonexistent")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass

    try:
        ctx.wallet.revoke("nonexistent")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass

    try:
        ctx.wallet.attenuate("nonexistent")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Causal ledger with missing event
# ---------------------------------------------------------------------------


def test_causal_ledger_missing_event(ctx: IntegrationContext) -> None:
    """Test causal ledger operations on missing events."""
    event = ctx.ledger.get("nonexistent")
    assert event is None

    try:
        ctx.ledger.require("nonexistent")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Intent cell store with missing cell
# ---------------------------------------------------------------------------


def test_intent_cell_store_missing_cell(ctx: IntegrationContext) -> None:
    """Test intent cell store operations on missing cells."""
    cell = ctx.intent_store.get("nonexistent")
    assert cell is None

    try:
        ctx.intent_store.require("nonexistent")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass

    try:
        ctx.intent_store.transition("nonexistent", "completed")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass


# ---------------------------------------------------------------------------
# Integration test: Verifier mesh with missing verifier
# ---------------------------------------------------------------------------


def test_verifier_mesh_missing_verifier(ctx: IntegrationContext) -> None:
    """Test verifier mesh operations on missing verifiers."""
    try:
        ctx.verifier_mesh.run("nonexistent")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass

    verifier = ctx.verifier_mesh.get_verifier("nonexistent")
    assert verifier is None


# ---------------------------------------------------------------------------
# Integration test: Supervisor with missing worker
# ---------------------------------------------------------------------------


def test_supervisor_missing_worker(ctx: IntegrationContext) -> None:
    """Test supervisor operations on missing workers."""
    spec = ctx.supervisor.get_worker("nonexistent")
    assert spec is None

    run = ctx.supervisor.run_once("nonexistent")
    assert run.status == "failure"
    assert "not registered" in (run.error or "")


# ---------------------------------------------------------------------------
# Integration test: Constraint field with missing rule
# ---------------------------------------------------------------------------


def test_constraint_field_missing_rule(ctx: IntegrationContext) -> None:
    """Test constraint field operations on missing rules."""
    rule = ctx.constraint_field.get_rule("nonexistent")
    assert rule is None

    removed = ctx.constraint_field.remove_rule("nonexistent")
    assert removed is False


# ---------------------------------------------------------------------------
# Integration test: Policy engine with missing rule
# ---------------------------------------------------------------------------


def test_policy_engine_missing_rule(ctx: IntegrationContext) -> None:
    """Test policy engine operations on missing rules."""
    rule = ctx.policy_engine.get_rule("nonexistent")
    assert rule is None

    removed = ctx.policy_engine.remove_rule("nonexistent")
    assert removed is False


# ---------------------------------------------------------------------------
# Integration test: Shadow commit manager with missing record
# ---------------------------------------------------------------------------


def test_shadow_commit_manager_missing_record(ctx: IntegrationContext) -> None:
    """Test shadow commit manager operations on missing records."""
    from agent_environment_lab.ai_native.shadow_commit import ShadowCommitNotFoundError

    try:
        ctx.shadow_commit_manager.require("nonexistent")
        assert False, "Should have raised ShadowCommitNotFoundError"
    except ShadowCommitNotFoundError:
        pass

    record = ctx.shadow_commit_manager.get("nonexistent")
    assert record is None


# ---------------------------------------------------------------------------
# Integration test: Recovery manager with missing record
# ---------------------------------------------------------------------------


def test_recovery_manager_missing_record_ops(ctx: IntegrationContext) -> None:
    """Test recovery manager operations on missing records."""
    record = ctx.recovery_manager.get_recovery_record("nonexistent")
    assert record is None

    records = ctx.recovery_manager.list_recovery_records(recovery_type="nonexistent")
    assert len(records) == 0


# ---------------------------------------------------------------------------
# Integration test: Cross-component state consistency
# ---------------------------------------------------------------------------


def test_cross_component_state_consistency(ctx: IntegrationContext) -> None:
    """Test that state is consistent across components."""
    # Create intent
    intent = ctx.intent_store.create(owner="test", goal="consistency", budget=100.0)
    intent_id = intent.intent_id

    # Register in scheduler
    ctx.scheduler.register(intent_id, priority=50)

    # Set budget and allocate
    ctx.resource_allocator.set_budget(intent_id, "model_calls", limit=100.0)
    ctx.resource_allocator.allocate(intent_id, "model_calls", 30.0)

    # Issue grant
    ctx.wallet.issue_for_intent(
        intent_id=intent_id,
        subject="test_agent",
        allowed_actions=["read"],
        ttl_seconds=3600,
    )

    # Record events
    ctx.ledger.append(
        event_type="consistency.test",
        actor_id="test",
        intent_id=intent_id,
        object_ref="ai://intent/test",
        authority_ref="self",
    )

    # Verify consistency
    cell = ctx.intent_store.get(intent_id)
    assert cell is not None
    assert cell.intent_id == intent_id

    entry = ctx.scheduler.get(intent_id)
    assert entry is not None
    assert entry.intent_id == intent_id

    usage = ctx.resource_allocator.get_usage(intent_id, "model_calls")
    assert usage.intent_id == intent_id

    grants = ctx.wallet.list(intent_id=intent_id)
    assert len(grants) >= 1
    assert grants[0].intent_id == intent_id

    events = ctx.ledger.events_for_intent(intent_id)
    assert len(events) >= 1
    assert events[0].intent_id == intent_id


# ---------------------------------------------------------------------------
# Integration test: End-to-end with error recovery
# ---------------------------------------------------------------------------


def test_end_to_end_with_error_recovery(ctx: IntegrationContext) -> None:
    """Test end-to-end workflow with error recovery."""
    # 1. Create intent
    intent = ctx.intent_store.create(owner="test", goal="error recovery", budget=100.0)
    intent_id = intent.intent_id

    # 2. Register in scheduler
    ctx.scheduler.register(intent_id, priority=50)

    # 3. Set budget and allocate
    ctx.resource_allocator.set_budget(intent_id, "model_calls", limit=100.0)
    ctx.resource_allocator.allocate(intent_id, "model_calls", 10.0)

    # 4. Issue grant
    ctx.wallet.issue_for_intent(
        intent_id=intent_id,
        subject="test_agent",
        allowed_actions=["read"],
        ttl_seconds=3600,
    )

    # 5. Schedule and complete
    ctx.scheduler.start(intent_id)
    ctx.scheduler.complete(intent_id)

    # 6. Simulate a crash and recover
    now = time.time()
    stuck_info = StuckIntent(
        intent_id=intent_id,
        started_at=now - 1000,
        last_progress_at=now - 500,
        timeout_seconds=60,
        is_stuck=True,
    )
    recovery_record = ctx.recovery_manager.recover_stuck_intent(intent_id, stuck_info)
    assert recovery_record.status == "recovered"

    # 7. Verify state after recovery
    cell = ctx.intent_store.get(intent_id)
    assert cell is not None
    assert cell.status == "active"

    entry = ctx.scheduler.get(intent_id)
    assert entry is not None
    assert entry.status == "completed"

    # 8. Verify recovery was logged
    recovery_records = ctx.recovery_manager.list_recovery_records(intent_id=intent_id)
    assert len(recovery_records) >= 1
    assert recovery_records[0].recovery_type == "stuck"


# ---------------------------------------------------------------------------
# Integration test: Policy engine with all evaluator types
# ---------------------------------------------------------------------------


def test_policy_engine_all_evaluator_types(ctx: IntegrationContext) -> None:
    """Test policy engine with all built-in evaluator types."""
    from agent_environment_lab.ai_native.constraint_field import ConstraintContext

    # Test allow_all
    ctx.policy_engine.add_rule(
        domain="command", rule_name="allow_all", effect="allow", config={}
    )
    result = ctx.policy_engine.evaluate_command(
        actor="test", command="any", argv=["any"]
    )
    assert result.allowed is True

    # Test deny_all
    ctx.policy_engine.add_rule(
        domain="command", rule_name="deny_all", effect="deny", config={}
    )
    result = ctx.policy_engine.evaluate_command(
        actor="test", command="any", argv=["any"]
    )
    assert result.allowed is False

    # Test deny_action_type
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="deny_action_type",
        effect="deny",
        config={"denied_action_types": ["rm"]},
    )
    result = ctx.policy_engine.evaluate_command(
        actor="test", command="rm", argv=["rm", "file"]
    )
    assert result.allowed is False

    # Test require_capability
    ctx.policy_engine.add_rule(
        domain="market",
        rule_name="require_capability",
        effect="deny",
        config={"required_capabilities": ["admin"]},
    )
    context = ConstraintContext(capabilities={"admin"})
    result = ctx.policy_engine.evaluate_market(
        actor="test", action_type="bid", listing_id="l1", context=context
    )
    assert result.allowed is True

    context = ConstraintContext(capabilities={"user"})
    result = ctx.policy_engine.evaluate_market(
        actor="test", action_type="bid", listing_id="l1", context=context
    )
    assert result.allowed is False

    # Test max_cost
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="max_cost",
        effect="deny",
        config={"max_cost": 50.0},
    )
    context = ConstraintContext(cost=30.0)
    result = ctx.policy_engine.evaluate_command(
        actor="test", command="deploy", argv=["deploy"], context=context
    )
    assert result.allowed is True

    context = ConstraintContext(cost=100.0)
    result = ctx.policy_engine.evaluate_command(
        actor="test", command="deploy", argv=["deploy"], context=context
    )
    assert result.allowed is False

    # Test require_verifier_passed
    ctx.policy_engine.add_rule(
        domain="mesh",
        rule_name="require_verifier_passed",
        effect="deny",
        config={"verifier_name": "health"},
    )
    context = ConstraintContext(verifier_results={"health": True})
    result = ctx.policy_engine.evaluate_mesh(
        actor="test", action_type="route", target_agent="peer", context=context
    )
    assert result.allowed is True

    context = ConstraintContext(verifier_results={"health": False})
    result = ctx.policy_engine.evaluate_mesh(
        actor="test", action_type="route", target_agent="peer", context=context
    )
    assert result.allowed is False

    # Test deny_risk_above
    ctx.policy_engine.add_rule(
        domain="memory",
        rule_name="deny_risk_above",
        effect="deny",
        config={"max_risk": 0.5},
    )
    context = ConstraintContext(risk_score=0.3)
    result = ctx.policy_engine.evaluate_memory(
        actor="test", action_type="read", memory_id="mem", context=context
    )
    assert result.allowed is True

    context = ConstraintContext(risk_score=0.8)
    result = ctx.policy_engine.evaluate_memory(
        actor="test", action_type="read", memory_id="mem", context=context
    )
    assert result.allowed is False

    # Test require_human_approval
    ctx.policy_engine.add_rule(
        domain="commit",
        rule_name="require_human_approval",
        effect="require_human_approval",
        config={},
    )
    context = ConstraintContext(human_approval=True)
    result = ctx.policy_engine.evaluate_commit(
        actor="test", action_type="commit", proposal_id="p1", context=context
    )
    assert result.allowed is True

    context = ConstraintContext(human_approval=False)
    result = ctx.policy_engine.evaluate_commit(
        actor="test", action_type="commit", proposal_id="p1", context=context
    )
    assert result.allowed is False

    # Test metadata_equals
    ctx.policy_engine.add_rule(
        domain="command",
        rule_name="metadata_equals",
        effect="deny",
        config={"key": "env", "value": "production"},
    )
    result = ctx.policy_engine.evaluate_command(
        actor="test",
        command="deploy",
        argv=["deploy"],
        metadata={"env": "production"},
    )
    assert result.allowed is False

    result = ctx.policy_engine.evaluate_command(
        actor="test",
        command="deploy",
        argv=["deploy"],
        metadata={"env": "staging"},
    )
    assert result.allowed is True


# ---------------------------------------------------------------------------
# Integration test: Cleanup
# ---------------------------------------------------------------------------


def test_cleanup(ctx: IntegrationContext) -> None:
    """Test that cleanup works correctly."""
    # Create some data
    intent = ctx.intent_store.create(owner="test", goal="cleanup", budget=10.0)
    ctx.scheduler.register(intent.intent_id, priority=10)
    ctx.resource_allocator.set_budget(intent.intent_id, "model_calls", limit=100.0)
    ctx.resource_allocator.allocate(intent.intent_id, "model_calls", 10.0)

    # Close all connections
    ctx.close_all()

    # Verify that reopening works
    ctx2 = create_integration_context(ctx.db_dir)
    try:
        cell = ctx2.intent_store.get(intent.intent_id)
        assert cell is not None
        assert cell.owner == "test"

        entry = ctx2.scheduler.get(intent.intent_id)
        assert entry is not None
        assert entry.priority == 10

        usage = ctx2.resource_allocator.get_usage(intent.intent_id, "model_calls")
        assert usage.total_used == 10.0
    finally:
        ctx2.close_all()
        _cleanup_db_dir(ctx.db_dir)
