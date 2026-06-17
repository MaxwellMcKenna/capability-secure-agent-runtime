"""
Tests for the AgentExecutionActor module.

Covers:
- Creating executions with valid and invalid inputs.
- State machine transitions (start, complete, fail, pause, resume, deny).
- Invalid transitions (e.g., completing a pending execution).
- Policy evaluation denial.
- Capability authorization denial.
- Serialization round-trip for records and events.
- Edge case: empty policy/capability refs.
"""

import json
import os
import tempfile
import time
import pytest

from agent_environment_lab.ai_native.agent_execution_actor import (
    AgentExecutionActor,
    AgentExecutionRecord,
    ExecutionEvent,
    ExecutionNotFoundError,
    InvalidStatusTransitionError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def actor(db_path: str) -> AgentExecutionActor:
    """Create an AgentExecutionActor with no policy/capability evaluators."""
    return AgentExecutionActor(db_path)


@pytest.fixture
def actor_with_policy_deny(db_path: str) -> AgentExecutionActor:
    """Create an AgentExecutionActor with a policy evaluator that always denies."""
    def deny_evaluator(policy_ref: str, context: dict) -> bool:
        return False
    return AgentExecutionActor(db_path, policy_evaluator=deny_evaluator)


@pytest.fixture
def actor_with_policy_allow(db_path: str) -> AgentExecutionActor:
    """Create an AgentExecutionActor with a policy evaluator that always allows."""
    def allow_evaluator(policy_ref: str, context: dict) -> bool:
        return True
    return AgentExecutionActor(db_path, policy_evaluator=allow_evaluator)


@pytest.fixture
def actor_with_capability_deny(db_path: str) -> AgentExecutionActor:
    """Create an AgentExecutionActor with a capability authorizer that always denies."""
    def deny_authorizer(cap_ref: str, action: str, context: dict) -> bool:
        return False
    return AgentExecutionActor(db_path, capability_authorizer=deny_authorizer)


@pytest.fixture
def actor_with_capability_allow(db_path: str) -> AgentExecutionActor:
    """Create an AgentExecutionActor with a capability authorizer that always allows."""
    def allow_authorizer(cap_ref: str, action: str, context: dict) -> bool:
        return True
    return AgentExecutionActor(db_path, capability_authorizer=allow_authorizer)


# ---------------------------------------------------------------------------
# Test: create_execution
# ---------------------------------------------------------------------------


class TestCreateExecution:
    def test_create_basic(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
        )
        assert record.execution_id
        assert record.agent_id == "agent_001"
        assert record.intent_id == "intent_001"
        assert record.state == "pending"
        assert record.policy_refs == ()
        assert record.capability_refs == ()
        assert record.created_at > 0
        assert record.updated_at > 0

    def test_create_with_refs(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(
            agent_id="agent_002",
            intent_id="intent_002",
            policy_refs=["policy:001", "policy:002"],
            capability_refs=["cap:001"],
            metadata={"source": "test"},
        )
        assert record.policy_refs == ("policy:001", "policy:002")
        assert record.capability_refs == ("cap:001",)
        assert record.metadata == {"source": "test"}

    def test_create_empty_agent_id(self, actor: AgentExecutionActor) -> None:
        with pytest.raises(ValueError, match="agent_id must be non-empty"):
            actor.create_execution(agent_id="", intent_id="intent_001")

    def test_create_empty_intent_id(self, actor: AgentExecutionActor) -> None:
        with pytest.raises(ValueError, match="intent_id must be non-empty"):
            actor.create_execution(agent_id="agent_001", intent_id="")

    def test_create_with_explicit_id(self, actor: AgentExecutionActor) -> None:
        eid = "my-custom-id"
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            execution_id=eid,
        )
        assert record.execution_id == eid

    def test_get_execution(self, actor: AgentExecutionActor) -> None:
        created = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        fetched = actor.get_execution(created.execution_id)
        assert fetched is not None
        assert fetched.execution_id == created.execution_id
        assert fetched.agent_id == "agent_001"
        assert fetched.intent_id == "intent_001"

    def test_get_execution_not_found(self, actor: AgentExecutionActor) -> None:
        assert actor.get_execution("nonexistent") is None

    def test_require_execution_not_found(self, actor: AgentExecutionActor) -> None:
        with pytest.raises(ExecutionNotFoundError):
            actor.require_execution("nonexistent")

    def test_list_executions(self, actor: AgentExecutionActor) -> None:
        actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.create_execution(agent_id="agent_001", intent_id="intent_002")
        actor.create_execution(agent_id="agent_002", intent_id="intent_003")

        all_records = actor.list_executions()
        assert len(all_records) == 3

        agent_records = actor.list_executions(agent_id="agent_001")
        assert len(agent_records) == 2

        intent_records = actor.list_executions(intent_id="intent_001")
        assert len(intent_records) == 1

        state_records = actor.list_executions(state="pending")
        assert len(state_records) == 3


# ---------------------------------------------------------------------------
# Test: state transitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_start(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        started = actor.start(record.execution_id)
        assert started.state == "running"
        assert started.updated_at >= started.created_at

    def test_complete(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.start(record.execution_id)
        completed = actor.complete(record.execution_id)
        assert completed.state == "completed"

    def test_fail(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.start(record.execution_id)
        failed = actor.fail(record.execution_id)
        assert failed.state == "failed"

    def test_pause_and_resume(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.start(record.execution_id)
        paused = actor.pause(record.execution_id)
        assert paused.state == "paused"
        resumed = actor.resume(record.execution_id)
        assert resumed.state == "running"

    def test_deny_from_pending(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        denied = actor.deny(record.execution_id)
        assert denied.state == "denied"

    def test_deny_from_running(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.start(record.execution_id)
        denied = actor.deny(record.execution_id)
        assert denied.state == "denied"

    def test_invalid_transition_complete_from_pending(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        with pytest.raises(InvalidStatusTransitionError):
            actor.complete(record.execution_id)

    def test_invalid_transition_fail_from_pending(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        with pytest.raises(InvalidStatusTransitionError):
            actor.fail(record.execution_id)

    def test_invalid_transition_resume_from_pending(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        with pytest.raises(InvalidStatusTransitionError):
            actor.resume(record.execution_id)

    def test_invalid_transition_from_completed(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.start(record.execution_id)
        actor.complete(record.execution_id)
        with pytest.raises(InvalidStatusTransitionError):
            actor.start(record.execution_id)

    def test_invalid_transition_from_denied(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.deny(record.execution_id)
        with pytest.raises(InvalidStatusTransitionError):
            actor.start(record.execution_id)

    def test_retry_from_failed(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.start(record.execution_id)
        actor.fail(record.execution_id)
        retried = actor.start(record.execution_id)
        assert retried.state == "running"

    def test_events_recorded(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.start(record.execution_id)
        actor.complete(record.execution_id)

        events = actor.events(record.execution_id)
        assert len(events) == 3  # created, started, completed

        assert events[0].from_state == ""
        assert events[0].to_state == "pending"
        assert events[0].reason == "execution created"

        assert events[1].from_state == "pending"
        assert events[1].to_state == "running"

        assert events[2].from_state == "running"
        assert events[2].to_state == "completed"

    def test_all_events(self, actor: AgentExecutionActor) -> None:
        r1 = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        r2 = actor.create_execution(agent_id="agent_002", intent_id="intent_002")
        actor.start(r1.execution_id)
        actor.start(r2.execution_id)

        all_events = actor.all_events()
        assert len(all_events) == 4  # 2 created + 2 started


# ---------------------------------------------------------------------------
# Test: policy evaluation
# ---------------------------------------------------------------------------


class TestPolicyEvaluation:
    def test_policy_denies_start(self, actor_with_policy_deny: AgentExecutionActor) -> None:
        actor = actor_with_policy_deny
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            policy_refs=["policy:deny_all"],
        )
        started = actor.start(record.execution_id)
        assert started.state == "denied"

    def test_policy_allows_start(self, actor_with_policy_allow: AgentExecutionActor) -> None:
        actor = actor_with_policy_allow
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            policy_refs=["policy:allow_all"],
        )
        started = actor.start(record.execution_id)
        assert started.state == "running"

    def test_policy_deny_with_context(self, db_path: str) -> None:
        """Test that context is passed to the policy evaluator."""
        captured_contexts: list[dict] = []

        def capturing_evaluator(policy_ref: str, context: dict) -> bool:
            captured_contexts.append(context)
            return False

        actor = AgentExecutionActor(db_path, policy_evaluator=capturing_evaluator)
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            policy_refs=["policy:check_context"],
        )
        ctx = {"user": "test_user", "risk_level": "high"}
        actor.start(record.execution_id, context=ctx)

        assert len(captured_contexts) == 1
        assert captured_contexts[0] == ctx

    def test_policy_deny_without_refs(self, actor_with_policy_deny: AgentExecutionActor) -> None:
        """If no policy refs are set, policy evaluator is not called."""
        actor = actor_with_policy_deny
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
        )
        started = actor.start(record.execution_id)
        assert started.state == "running"  # no policy refs to evaluate


# ---------------------------------------------------------------------------
# Test: capability authorization
# ---------------------------------------------------------------------------


class TestCapabilityAuthorization:
    def test_capability_denies_start(self, actor_with_capability_deny: AgentExecutionActor) -> None:
        actor = actor_with_capability_deny
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            capability_refs=["cap:deny_all"],
        )
        started = actor.start(record.execution_id)
        assert started.state == "denied"

    def test_capability_allows_start(self, actor_with_capability_allow: AgentExecutionActor) -> None:
        actor = actor_with_capability_allow
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            capability_refs=["cap:allow_all"],
        )
        started = actor.start(record.execution_id)
        assert started.state == "running"

    def test_capability_deny_with_context(self, db_path: str) -> None:
        """Test that context is passed to the capability authorizer."""
        captured_contexts: list[dict] = []

        def capturing_authorizer(cap_ref: str, action: str, context: dict) -> bool:
            captured_contexts.append(context)
            return False

        actor = AgentExecutionActor(db_path, capability_authorizer=capturing_authorizer)
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            capability_refs=["cap:check_context"],
        )
        ctx = {"action": "execute", "resource": "db"}
        actor.start(record.execution_id, context=ctx)

        assert len(captured_contexts) == 1
        assert captured_contexts[0] == ctx

    def test_capability_deny_without_refs(self, actor_with_capability_deny: AgentExecutionActor) -> None:
        """If no capability refs are set, authorizer is not called."""
        actor = actor_with_capability_deny
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
        )
        started = actor.start(record.execution_id)
        assert started.state == "running"


# ---------------------------------------------------------------------------
# Test: serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_record_round_trip(self, actor: AgentExecutionActor) -> None:
        record = AgentExecutionRecord(
            execution_id="test-eid",
            agent_id="agent_001",
            intent_id="intent_001",
            policy_refs=("policy:001",),
            capability_refs=("cap:001",),
            state="running",
            created_at=100.0,
            updated_at=200.0,
            metadata={"key": "value"},
        )
        d = actor.record_to_dict(record)
        restored = actor.record_from_dict(d)
        assert restored == record

    def test_event_round_trip(self, actor: AgentExecutionActor) -> None:
        event = ExecutionEvent(
            event_id="test-evid",
            execution_id="test-eid",
            from_state="pending",
            to_state="running",
            reason="started",
            timestamp=150.0,
            metadata={"source": "test"},
        )
        d = actor.event_to_dict(event)
        restored = actor.event_from_dict(d)
        assert restored == event

    def test_record_to_dict_json_serializable(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            policy_refs=["policy:001"],
            capability_refs=["cap:001"],
            metadata={"nested": {"key": "value"}},
        )
        d = actor.record_to_dict(record)
        # Should not raise
        json_str = json.dumps(d, sort_keys=True)
        assert json_str

    def test_event_to_dict_json_serializable(self, actor: AgentExecutionActor) -> None:
        record = actor.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor.start(record.execution_id)
        events = actor.events(record.execution_id)
        d = actor.event_to_dict(events[0])
        json_str = json.dumps(d, sort_keys=True)
        assert json_str


# ---------------------------------------------------------------------------
# Test: edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_policy_refs(self, actor: AgentExecutionActor) -> None:
        """Empty policy refs should not cause errors."""
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            policy_refs=[],
        )
        assert record.policy_refs == ()
        started = actor.start(record.execution_id)
        assert started.state == "running"

    def test_empty_capability_refs(self, actor: AgentExecutionActor) -> None:
        """Empty capability refs should not cause errors."""
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            capability_refs=[],
        )
        assert record.capability_refs == ()
        started = actor.start(record.execution_id)
        assert started.state == "running"

    def test_multiple_policy_refs_all_deny(self, db_path: str) -> None:
        """Multiple policy refs: if any denies, execution is denied."""
        call_count = 0

        def deny_second(policy_ref: str, context: dict) -> bool:
            nonlocal call_count
            call_count += 1
            return policy_ref != "policy:deny"

        actor = AgentExecutionActor(db_path, policy_evaluator=deny_second)
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            policy_refs=["policy:allow", "policy:deny", "policy:allow2"],
        )
        started = actor.start(record.execution_id)
        assert started.state == "denied"
        # Should have stopped evaluating after the deny
        assert call_count == 2  # first allow, then deny

    def test_multiple_capability_refs_all_deny(self, db_path: str) -> None:
        """Multiple capability refs: if any denies, execution is denied."""
        call_count = 0

        def deny_second(cap_ref: str, action: str, context: dict) -> bool:
            nonlocal call_count
            call_count += 1
            return cap_ref != "cap:deny"

        actor = AgentExecutionActor(db_path, capability_authorizer=deny_second)
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            capability_refs=["cap:allow", "cap:deny", "cap:allow2"],
        )
        started = actor.start(record.execution_id)
        assert started.state == "denied"
        assert call_count == 2

    def test_policy_and_capability_both_deny(self, db_path: str) -> None:
        """Policy denial should take precedence over capability denial."""
        policy_called = False
        cap_called = False

        def deny_policy(policy_ref: str, context: dict) -> bool:
            nonlocal policy_called
            policy_called = True
            return False

        def allow_cap(cap_ref: str, action: str, context: dict) -> bool:
            nonlocal cap_called
            cap_called = True
            return True

        actor = AgentExecutionActor(
            db_path,
            policy_evaluator=deny_policy,
            capability_authorizer=allow_cap,
        )
        record = actor.create_execution(
            agent_id="agent_001",
            intent_id="intent_001",
            policy_refs=["policy:deny"],
            capability_refs=["cap:allow"],
        )
        started = actor.start(record.execution_id)
        assert started.state == "denied"
        assert policy_called
        # Capability authorizer should not be called if policy already denied
        assert not cap_called

    def test_close_and_reopen(self, db_path: str) -> None:
        """Test that data persists after close and reopen."""
        actor1 = AgentExecutionActor(db_path)
        record = actor1.create_execution(agent_id="agent_001", intent_id="intent_001")
        actor1.start(record.execution_id)
        actor1.complete(record.execution_id)
        actor1.close()

        actor2 = AgentExecutionActor(db_path)
        fetched = actor2.get_execution(record.execution_id)
        assert fetched is not None
        assert fetched.state == "completed"
        assert fetched.agent_id == "agent_001"
        assert fetched.intent_id == "intent_001"
        actor2.close()
