"""
Tests for the daemon state inspection API.

Covers:
- Inspection of intents, actors, resources, events, authority, pending approvals
- Policy-gated inspection (denial)
- State transition verification
- Lifecycle replay
- Edge cases: unknown scope, missing intent, empty results
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.daemon_inspection import (
    DaemonInspector,
    DaemonInspectionError,
    InspectionRequest,
    InspectionResult,
    InspectionPolicyDeniedError,
    PendingApproval,
    UnknownInspectionScopeError,
    create_daemon_inspector,
)
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.policy_engine import PolicyEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for SQLite databases."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def intent_store(db_dir: Path) -> IntentCellStore:
    """Create an IntentCellStore for testing."""
    return IntentCellStore(str(db_dir / "intents.sqlite"))


@pytest.fixture
def causal_ledger(db_dir: Path) -> CausalLedger:
    """Create a CausalLedger for testing."""
    return CausalLedger(str(db_dir / "ledger.sqlite"))


@pytest.fixture
def wallet(db_dir: Path) -> CapabilityWallet:
    """Create a CapabilityWallet for testing."""
    return CapabilityWallet(str(db_dir / "wallet.sqlite"))


@pytest.fixture
def scheduler(db_dir: Path) -> IntentScheduler:
    """Create an IntentScheduler for testing."""
    return IntentScheduler(str(db_dir / "scheduler.sqlite"))


@pytest.fixture
def resource_allocator(db_dir: Path) -> ResourceAllocator:
    """Create a ResourceAllocator for testing."""
    return ResourceAllocator(str(db_dir / "resources.sqlite"))


@pytest.fixture
def policy_engine(db_dir: Path) -> PolicyEngine:
    """Create a PolicyEngine for testing."""
    return PolicyEngine(str(db_dir / "policies.sqlite"))


@pytest.fixture
def inspector(
    intent_store: IntentCellStore,
    causal_ledger: CausalLedger,
    wallet: CapabilityWallet,
    scheduler: IntentScheduler,
    resource_allocator: ResourceAllocator,
    policy_engine: PolicyEngine,
) -> DaemonInspector:
    """Create a fully configured DaemonInspector for testing."""
    return create_daemon_inspector(
        intent_store=intent_store,
        causal_ledger=causal_ledger,
        wallet=wallet,
        scheduler=scheduler,
        resource_allocator=resource_allocator,
        policy_engine=policy_engine,
    )


@pytest.fixture
def populated_inspector(
    inspector: DaemonInspector,
    intent_store: IntentCellStore,
    causal_ledger: CausalLedger,
    wallet: CapabilityWallet,
    scheduler: IntentScheduler,
    resource_allocator: ResourceAllocator,
) -> DaemonInspector:
    """Populate the inspector with test data."""
    # Create intents
    intent1 = intent_store.create(owner="alice", goal="test goal 1", budget=100.0)
    intent2 = intent_store.create(owner="bob", goal="test goal 2", budget=200.0)
    intent3 = intent_store.create(owner="alice", goal="test goal 3", budget=50.0)

    # Register in scheduler
    scheduler.register(intent1.intent_id, priority=10)
    scheduler.register(intent2.intent_id, priority=5)
    scheduler.register(intent3.intent_id, priority=1)

    # Set budgets
    resource_allocator.set_budget(intent1.intent_id, "model_calls", limit=100, unit="calls")
    resource_allocator.set_budget(intent2.intent_id, "cpu_time", limit=3600, unit="seconds")

    # Allocate some resources
    resource_allocator.allocate(intent1.intent_id, "model_calls", 10, unit="calls")
    resource_allocator.allocate(intent2.intent_id, "cpu_time", 100, unit="seconds")

    # Issue grants
    wallet.issue_for_intent(
        intent_id=intent1.intent_id,
        subject="alice",
        allowed_actions=["read", "write"],
    )
    wallet.issue_for_intent(
        intent_id=intent2.intent_id,
        subject="bob",
        allowed_actions=["read"],
    )

    # Add causal events
    causal_ledger.append(
        event_type="intent.created",
        actor_id="alice",
        intent_id=intent1.intent_id,
        object_ref=f"ai://intent/{intent1.intent_id}",
        authority_ref="self",
        evidence={"goal": "test goal 1"},
    )
    causal_ledger.append(
        event_type="intent.created",
        actor_id="bob",
        intent_id=intent2.intent_id,
        object_ref=f"ai://intent/{intent2.intent_id}",
        authority_ref="self",
        evidence={"goal": "test goal 2"},
    )
    causal_ledger.append(
        event_type="intent.transitioned",
        actor_id="alice",
        intent_id=intent1.intent_id,
        object_ref=f"ai://intent/{intent1.intent_id}",
        authority_ref="self",
        evidence={"from": "active", "to": "paused"},
    )

    # Add pending approvals
    inspector.add_pending_approval(
        intent_id=intent1.intent_id,
        actor="alice",
        action="delete",
        target="some_resource",
        reason="Requires human approval",
    )

    return inspector


# ---------------------------------------------------------------------------
# Tests: Inspection scopes
# ---------------------------------------------------------------------------


class TestInspectIntents:
    """Tests for inspecting intents."""

    def test_list_all_intents(self, populated_inspector: DaemonInspector) -> None:
        """Should list all intents."""
        request = InspectionRequest(scope="intents", actor="alice")
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 3
        assert len(result.data) == 3

    def test_get_single_intent(self, populated_inspector: DaemonInspector) -> None:
        """Should get a single intent by ID."""
        # Get the first intent
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        request = InspectionRequest(
            scope="intents", actor="alice", intent_id=intent_id
        )
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 1
        assert result.data[0]["intent_id"] == intent_id
        assert "scheduler" in result.data[0]

    def test_get_nonexistent_intent(self, populated_inspector: DaemonInspector) -> None:
        """Should return empty for nonexistent intent."""
        request = InspectionRequest(
            scope="intents", actor="alice", intent_id="nonexistent"
        )
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 0
        assert len(result.data) == 0

    def test_intent_with_scheduler_info(self, populated_inspector: DaemonInspector) -> None:
        """Should include scheduler info when available."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        for entry in list_result.data:
            assert "scheduler" in entry
            assert entry["scheduler"]["status"] == "pending"

    def test_pagination(self, populated_inspector: DaemonInspector) -> None:
        """Should respect offset and limit."""
        request = InspectionRequest(scope="intents", actor="alice", limit=2, offset=0)
        result = populated_inspector.inspect(request)
        assert result.total_count == 3
        assert len(result.data) == 2


class TestInspectActors:
    """Tests for inspecting actors."""

    def test_list_all_actors(self, populated_inspector: DaemonInspector) -> None:
        """Should list all unique actors from the ledger."""
        request = InspectionRequest(scope="actors", actor="alice")
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count >= 2  # alice and bob
        actor_ids = [d["actor_id"] for d in result.data]
        assert "alice" in actor_ids
        assert "bob" in actor_ids

    def test_actor_event_count(self, populated_inspector: DaemonInspector) -> None:
        """Should include event count per actor."""
        request = InspectionRequest(scope="actors", actor="alice")
        result = populated_inspector.inspect(request)
        alice_data = [d for d in result.data if d["actor_id"] == "alice"]
        assert len(alice_data) == 1
        assert alice_data[0]["event_count"] >= 2  # created + transitioned

    def test_empty_actors(self, inspector: DaemonInspector) -> None:
        """Should return empty for no events."""
        request = InspectionRequest(scope="actors", actor="anonymous")
        result = inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 0


class TestInspectResources:
    """Tests for inspecting resources."""

    def test_list_resources_for_intent(self, populated_inspector: DaemonInspector) -> None:
        """Should list resource usage for a specific intent."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        request = InspectionRequest(
            scope="resources", actor="alice", intent_id=intent_id
        )
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count > 0

    def test_specific_resource_type(self, populated_inspector: DaemonInspector) -> None:
        """Should filter by resource type."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        request = InspectionRequest(
            scope="resources",
            actor="alice",
            intent_id=intent_id,
            resource_type="model_calls",
        )
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 1
        assert result.data[0]["resource_type"] == "model_calls"
        assert result.data[0]["total_used"] == 10.0

    def test_no_resource_allocator(self, inspector: DaemonInspector) -> None:
        """Should handle missing resource allocator gracefully."""
        request = InspectionRequest(scope="resources", actor="alice")
        result = inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 0
        assert result.reason == "Resource allocator not configured"


class TestInspectEvents:
    """Tests for inspecting events."""

    def test_list_all_events(self, populated_inspector: DaemonInspector) -> None:
        """Should list all events."""
        request = InspectionRequest(scope="events", actor="alice")
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count >= 3

    def test_events_for_intent(self, populated_inspector: DaemonInspector) -> None:
        """Should filter events by intent."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        request = InspectionRequest(
            scope="events", actor="alice", intent_id=intent_id
        )
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count >= 2  # created + transitioned

    def test_events_for_object(self, populated_inspector: DaemonInspector) -> None:
        """Should filter events by object ref."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]
        object_ref = f"ai://intent/{intent_id}"

        request = InspectionRequest(
            scope="events", actor="alice", object_ref=object_ref
        )
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count >= 2

    def test_event_structure(self, populated_inspector: DaemonInspector) -> None:
        """Should include all event fields."""
        request = InspectionRequest(scope="events", actor="alice")
        result = populated_inspector.inspect(request)
        if result.data:
            event = result.data[0]
            assert "event_id" in event
            assert "event_type" in event
            assert "actor_id" in event
            assert "intent_id" in event
            assert "object_ref" in event
            assert "authority_ref" in event
            assert "evidence" in event
            assert "created_at" in event


class TestInspectAuthority:
    """Tests for inspecting authority (wallet grants)."""

    def test_list_all_grants(self, populated_inspector: DaemonInspector) -> None:
        """Should list all grants."""
        request = InspectionRequest(scope="authority", actor="alice")
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count >= 2

    def test_grants_for_intent(self, populated_inspector: DaemonInspector) -> None:
        """Should filter grants by intent."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        request = InspectionRequest(
            scope="authority", actor="alice", intent_id=intent_id
        )
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count >= 1
        assert result.data[0]["intent_id"] == intent_id

    def test_grant_structure(self, populated_inspector: DaemonInspector) -> None:
        """Should include all grant fields."""
        request = InspectionRequest(scope="authority", actor="alice")
        result = populated_inspector.inspect(request)
        if result.data:
            grant = result.data[0]
            assert "grant_id" in grant
            assert "intent_id" in grant
            assert "token_id" in grant
            assert "subject" in grant
            assert "allowed_actions" in grant
            assert "status" in grant
            assert "created_at" in grant


class TestInspectPendingApprovals:
    """Tests for inspecting pending approvals."""

    def test_list_pending_approvals(self, populated_inspector: DaemonInspector) -> None:
        """Should list all pending approvals."""
        request = InspectionRequest(scope="pending_approvals", actor="alice")
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count >= 1

    def test_approvals_for_intent(self, populated_inspector: DaemonInspector) -> None:
        """Should filter approvals by intent."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        request = InspectionRequest(
            scope="pending_approvals", actor="alice", intent_id=intent_id
        )
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count >= 1

    def test_add_and_resolve_approval(self, inspector: DaemonInspector) -> None:
        """Should add and resolve pending approvals."""
        approval = inspector.add_pending_approval(
            intent_id="test-intent",
            actor="alice",
            action="delete",
            target="resource-1",
            reason="Needs approval",
        )
        assert approval.approval_id is not None
        assert approval.intent_id == "test-intent"
        assert approval.actor == "alice"

        # List should include it
        request = InspectionRequest(scope="pending_approvals", actor="alice")
        result = inspector.inspect(request)
        assert result.total_count == 1

        # Resolve it
        resolved = inspector.resolve_pending_approval(
            approval_id=approval.approval_id,
            approved=True,
            resolver="admin",
        )
        assert resolved is not None
        assert resolved.approval_id == approval.approval_id

        # Should be gone
        result = inspector.inspect(request)
        assert result.total_count == 0

    def test_resolve_nonexistent_approval(self, inspector: DaemonInspector) -> None:
        """Should return None for nonexistent approval."""
        resolved = inspector.resolve_pending_approval(
            approval_id="nonexistent",
            approved=True,
        )
        assert resolved is None


# ---------------------------------------------------------------------------
# Tests: Policy-gated inspection
# ---------------------------------------------------------------------------


class TestPolicyGatedInspection:
    """Tests for policy-gated inspection."""

    def test_inspection_denied_by_policy(
        self,
        populated_inspector: DaemonInspector,
        policy_engine: PolicyEngine,
    ) -> None:
        """Should deny inspection when policy denies it."""
        # Add a deny-all rule for memory domain
        policy_engine.add_rule(
            domain="memory",
            rule_name="deny_all",
            effect="deny",
            config={},
            description="Deny all memory access",
        )

        request = InspectionRequest(scope="intents", actor="alice")
        with pytest.raises(InspectionPolicyDeniedError) as excinfo:
            populated_inspector.inspect(request)
        assert "denied" in str(excinfo.value).lower()

    def test_inspection_allowed_by_policy(
        self,
        populated_inspector: DaemonInspector,
        policy_engine: PolicyEngine,
    ) -> None:
        """Should allow inspection when policy allows it."""
        # Add an allow-all rule for memory domain
        policy_engine.add_rule(
            domain="memory",
            rule_name="allow_all",
            effect="allow",
            config={},
            description="Allow all memory access",
        )

        request = InspectionRequest(scope="intents", actor="alice")
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 3


# ---------------------------------------------------------------------------
# Tests: State transition verification
# ---------------------------------------------------------------------------


class TestStateTransitionVerification:
    """Tests for state transition verification."""

    def test_verify_valid_transition(self, populated_inspector: DaemonInspector) -> None:
        """Should verify a valid state transition."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        result = populated_inspector.verify_state_transition(
            intent_id=intent_id,
            from_status="active",
            to_status="paused",
            actor="alice",
        )
        assert result.allowed is True
        assert result.total_count >= 1

    def test_verify_invalid_transition(self, populated_inspector: DaemonInspector) -> None:
        """Should fail for an invalid state transition."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        result = populated_inspector.verify_state_transition(
            intent_id=intent_id,
            from_status="paused",
            to_status="completed",
            actor="alice",
        )
        assert result.allowed is False

    def test_verify_nonexistent_intent(self, populated_inspector: DaemonInspector) -> None:
        """Should fail for nonexistent intent."""
        result = populated_inspector.verify_state_transition(
            intent_id="nonexistent",
            from_status="active",
            to_status="paused",
            actor="alice",
        )
        assert result.allowed is False
        assert "not found" in result.reason


# ---------------------------------------------------------------------------
# Tests: Lifecycle replay
# ---------------------------------------------------------------------------


class TestLifecycleReplay:
    """Tests for lifecycle replay."""

    def test_replay_intent_lifecycle(self, populated_inspector: DaemonInspector) -> None:
        """Should replay all events for an intent."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        result = populated_inspector.replay_intent_lifecycle(
            intent_id=intent_id,
            actor="alice",
        )
        assert result.allowed is True
        assert result.total_count >= 2
        # Events should be in chronological order
        timestamps = [e["created_at"] for e in result.data]
        assert timestamps == sorted(timestamps)

    def test_replay_nonexistent_intent(self, populated_inspector: DaemonInspector) -> None:
        """Should return empty for nonexistent intent."""
        result = populated_inspector.replay_intent_lifecycle(
            intent_id="nonexistent",
            actor="alice",
        )
        assert result.allowed is True
        assert result.total_count == 0


# ---------------------------------------------------------------------------
# Tests: Convenience methods
# ---------------------------------------------------------------------------


class TestConvenienceMethods:
    """Tests for convenience methods."""

    def test_get_intent_details(self, populated_inspector: DaemonInspector) -> None:
        """Should get detailed intent information."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        result = populated_inspector.get_intent_details(
            intent_id=intent_id,
            actor="alice",
        )
        assert result.allowed is True
        assert result.total_count == 1
        assert result.data[0]["intent_id"] == intent_id

    def test_get_actor_activity(self, populated_inspector: DaemonInspector) -> None:
        """Should get actor activity summary."""
        result = populated_inspector.get_actor_activity(
            actor_id="alice",
            limit=10,
        )
        assert result.allowed is True
        assert result.total_count >= 1

    def test_get_resource_summary(self, populated_inspector: DaemonInspector) -> None:
        """Should get resource summary for an intent."""
        list_result = populated_inspector.inspect(
            InspectionRequest(scope="intents", actor="alice")
        )
        intent_id = list_result.data[0]["intent_id"]

        result = populated_inspector.get_resource_summary(
            intent_id=intent_id,
            actor="alice",
        )
        assert result.allowed is True
        assert result.total_count > 0

    def test_get_event_log(self, populated_inspector: DaemonInspector) -> None:
        """Should get event log."""
        result = populated_inspector.get_event_log(actor="alice")
        assert result.allowed is True
        assert result.total_count >= 3

    def test_get_authority_grants(self, populated_inspector: DaemonInspector) -> None:
        """Should get authority grants."""
        result = populated_inspector.get_authority_grants(actor="alice")
        assert result.allowed is True
        assert result.total_count >= 2

    def test_get_pending_approvals(self, populated_inspector: DaemonInspector) -> None:
        """Should get pending approvals."""
        result = populated_inspector.get_pending_approvals(actor="alice")
        assert result.allowed is True
        assert result.total_count >= 1


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_unknown_scope(self, inspector: DaemonInspector) -> None:
        """Should raise for unknown scope."""
        request = InspectionRequest(scope="unknown", actor="alice")
        with pytest.raises(UnknownInspectionScopeError) as excinfo:
            inspector.inspect(request)
        assert "unknown" in str(excinfo.value).lower()

    def test_empty_inspector(self, inspector: DaemonInspector) -> None:
        """Should handle empty stores gracefully."""
        request = InspectionRequest(scope="intents", actor="alice")
        result = inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 0

    def test_inspect_without_scheduler(self, intent_store: IntentCellStore, causal_ledger: CausalLedger, wallet: CapabilityWallet) -> None:
        """Should work without scheduler."""
        inspector = create_daemon_inspector(
            intent_store=intent_store,
            causal_ledger=causal_ledger,
            wallet=wallet,
        )
        # Create an intent
        intent_store.create(owner="alice", goal="test")

        request = InspectionRequest(scope="intents", actor="alice")
        result = inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 1
        # Should not have scheduler info
        assert "scheduler" not in result.data[0]

    def test_inspect_without_resource_allocator(self, intent_store: IntentCellStore, causal_ledger: CausalLedger, wallet: CapabilityWallet) -> None:
        """Should work without resource allocator."""
        inspector = create_daemon_inspector(
            intent_store=intent_store,
            causal_ledger=causal_ledger,
            wallet=wallet,
        )
        request = InspectionRequest(scope="resources", actor="alice")
        result = inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 0
        assert "not configured" in result.reason

    def test_inspect_without_policy_engine(self, intent_store: IntentCellStore, causal_ledger: CausalLedger, wallet: CapabilityWallet) -> None:
        """Should work without policy engine (no policy gating)."""
        inspector = create_daemon_inspector(
            intent_store=intent_store,
            causal_ledger=causal_ledger,
            wallet=wallet,
        )
        intent_store.create(owner="alice", goal="test")
        request = InspectionRequest(scope="intents", actor="alice")
        result = inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 1

    def test_large_limit(self, populated_inspector: DaemonInspector) -> None:
        """Should handle large limit values."""
        request = InspectionRequest(scope="intents", actor="alice", limit=1000)
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 3
        assert len(result.data) == 3

    def test_negative_offset(self, populated_inspector: DaemonInspector) -> None:
        """Should handle negative offset (treated as 0)."""
        request = InspectionRequest(scope="intents", actor="alice", offset=-1)
        result = populated_inspector.inspect(request)
        assert result.allowed is True
        assert result.total_count == 3
        assert len(result.data) == 3


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for serialization of inspection results."""

    def test_result_json_serializable(self, populated_inspector: DaemonInspector) -> None:
        """Should produce JSON-serializable results."""
        request = InspectionRequest(scope="intents", actor="alice")
        result = populated_inspector.inspect(request)
        # Should not raise
        json_str = json.dumps({
            "scope": result.scope,
            "allowed": result.allowed,
            "reason": result.reason,
            "total_count": result.total_count,
            "data": result.data,
        }, default=str)
        assert isinstance(json_str, str)
        assert len(json_str) > 0

    def test_pending_approval_json_serializable(self, inspector: DaemonInspector) -> None:
        """Should produce JSON-serializable pending approvals."""
        approval = inspector.add_pending_approval(
            intent_id="test",
            actor="alice",
            action="delete",
            target="resource",
            reason="test",
        )
        json_str = json.dumps({
            "approval_id": approval.approval_id,
            "intent_id": approval.intent_id,
            "actor": approval.actor,
            "action": approval.action,
            "target": approval.target,
            "reason": approval.reason,
            "created_at": approval.created_at,
            "metadata": approval.metadata,
        }, default=str)
        assert isinstance(json_str, str)
        assert len(json_str) > 0


# ---------------------------------------------------------------------------
# Tests: Factory function
# ---------------------------------------------------------------------------


class TestFactoryFunction:
    """Tests for the create_daemon_inspector factory."""

    def test_create_with_all_dependencies(
        self,
        intent_store: IntentCellStore,
        causal_ledger: CausalLedger,
        wallet: CapabilityWallet,
        scheduler: IntentScheduler,
        resource_allocator: ResourceAllocator,
        policy_engine: PolicyEngine,
    ) -> None:
        """Should create inspector with all dependencies."""
        inspector = create_daemon_inspector(
            intent_store=intent_store,
            causal_ledger=causal_ledger,
            wallet=wallet,
            scheduler=scheduler,
            resource_allocator=resource_allocator,
            policy_engine=policy_engine,
        )
        assert isinstance(inspector, DaemonInspector)

    def test_create_with_minimal_dependencies(
        self,
        intent_store: IntentCellStore,
        causal_ledger: CausalLedger,
        wallet: CapabilityWallet,
    ) -> None:
        """Should create inspector with minimal dependencies."""
        inspector = create_daemon_inspector(
            intent_store=intent_store,
            causal_ledger=causal_ledger,
            wallet=wallet,
        )
        assert isinstance(inspector, DaemonInspector)
        # Should work without optional dependencies
        request = InspectionRequest(scope="intents", actor="alice")
        result = inspector.inspect(request)
        assert result.allowed is True
