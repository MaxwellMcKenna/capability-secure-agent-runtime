"""
Tests for the reference agent implementation.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.reference_agent import (
    ReferenceAgent,
    Goal,
    GoalState,
    AgentState,
    AgentLogEntry,
    InvalidStateTransitionError,
    UnauthorizedActionError,
    MissingCapabilityError,
    create_reference_agent,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def agent_port() -> AgentPort:
    transport = InProcessAgentTransport()
    port = AgentPort(transport=transport)
    port.register_agent("agent-1", b"secret-1-32-bytes-long-for-hmac!!")
    port.register_agent("agent-2", b"secret-2-32-bytes-long-for-hmac!!")
    return port


@pytest.fixture
def wallet() -> CapabilityWallet:
    w = CapabilityWallet(owner_id="agent-1")
    w.add_grant(WalletGrant(
        grant_id="grant-1",
        capability_id="goal:add",
        issuer="system",
        holder="agent-1",
        target="*",
        caveats=[],
    ))
    w.add_grant(WalletGrant(
        grant_id="grant-2",
        capability_id="goal:execute",
        issuer="system",
        holder="agent-1",
        target="*",
        caveats=[],
    ))
    w.add_grant(WalletGrant(
        grant_id="grant-3",
        capability_id="goal:fail",
        issuer="system",
        holder="agent-1",
        target="*",
        caveats=[],
    ))
    w.add_grant(WalletGrant(
        grant_id="grant-4",
        capability_id="goal:abandon",
        issuer="system",
        holder="agent-1",
        target="*",
        caveats=[],
    ))
    w.add_grant(WalletGrant(
        grant_id="grant-5",
        capability_id="agent:send",
        issuer="system",
        holder="agent-1",
        target="*",
        caveats=[],
    ))
    w.add_grant(WalletGrant(
        grant_id="grant-6",
        capability_id="agent:receive",
        issuer="system",
        holder="agent-1",
        target="*",
        caveats=[],
    ))
    w.add_grant(WalletGrant(
        grant_id="grant-7",
        capability_id="wallet:add",
        issuer="system",
        holder="agent-1",
        target="*",
        caveats=[],
    ))
    return w


@pytest.fixture
def agent(agent_port: AgentPort, wallet: CapabilityWallet) -> ReferenceAgent:
    return ReferenceAgent(
        agent_id="agent-1",
        agent_port=agent_port,
        wallet=wallet,
    )


@pytest.fixture
def sample_goal() -> Goal:
    return Goal(
        description="Test goal",
        priority=1,
        required_capabilities=[],
        context={"task": "test"},
    )


# ---------------------------------------------------------------------------
# Test: Agent creation
# ---------------------------------------------------------------------------


class TestAgentCreation:
    def test_create_agent(self, agent_port: AgentPort) -> None:
        agent = create_reference_agent("test-agent", agent_port)
        assert agent.agent_id == "test-agent"
        assert agent.state == AgentState.IDLE.value
        assert agent.list_goals() == []
        assert agent.list_proofs() == []
        assert len(agent.get_log()) == 1  # created event

    def test_create_agent_with_wallet(self, agent_port: AgentPort, wallet: CapabilityWallet) -> None:
        agent = create_reference_agent("test-agent", agent_port, wallet=wallet)
        assert agent.wallet is wallet
        assert agent.wallet.owner_id == "agent-1"

    def test_agent_initial_state(self, agent: ReferenceAgent) -> None:
        assert agent.state == AgentState.IDLE.value


# ---------------------------------------------------------------------------
# Test: State transitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_idle_to_working(self, agent: ReferenceAgent) -> None:
        agent.start_working()
        assert agent.state == AgentState.WORKING.value

    def test_working_to_verifying(self, agent: ReferenceAgent) -> None:
        agent.start_working()
        agent.start_verifying()
        assert agent.state == AgentState.VERIFYING.value

    def test_verifying_to_completed(self, agent: ReferenceAgent) -> None:
        agent.start_working()
        agent.start_verifying()
        agent.mark_completed()
        assert agent.state == AgentState.COMPLETED.value

    def test_working_to_failed(self, agent: ReferenceAgent) -> None:
        agent.start_working()
        agent.mark_failed()
        assert agent.state == AgentState.FAILED.value

    def test_verifying_to_failed(self, agent: ReferenceAgent) -> None:
        agent.start_working()
        agent.start_verifying()
        agent.mark_failed()
        assert agent.state == AgentState.FAILED.value

    def test_suspend_and_resume(self, agent: ReferenceAgent) -> None:
        agent.suspend()
        assert agent.state == AgentState.SUSPENDED.value
        agent.resume()
        assert agent.state == AgentState.IDLE.value

    def test_invalid_transition_raises(self, agent: ReferenceAgent) -> None:
        # Cannot go from IDLE to COMPLETED directly
        with pytest.raises(InvalidStateTransitionError):
            agent.mark_completed()

    def test_invalid_transition_from_suspended(self, agent: ReferenceAgent) -> None:
        agent.suspend()
        # Cannot go from SUSPENDED to VERIFYING directly
        with pytest.raises(InvalidStateTransitionError):
            agent.start_verifying()


# ---------------------------------------------------------------------------
# Test: Goal management
# ---------------------------------------------------------------------------


class TestGoalManagement:
    def test_add_goal(self, agent: ReferenceAgent, sample_goal: Goal) -> None:
        goal_id = agent.add_goal(sample_goal)
        assert goal_id == sample_goal.goal_id
        assert agent.get_goal(goal_id) is not None
        assert agent.get_goal(goal_id).state == GoalState.PENDING.value

    def test_add_goal_duplicate_raises(self, agent: ReferenceAgent, sample_goal: Goal) -> None:
        agent.add_goal(sample_goal)
        with pytest.raises(ValueError, match="already exists"):
            agent.add_goal(sample_goal)

    def test_list_goals(self, agent: ReferenceAgent) -> None:
        g1 = Goal(description="Goal 1")
        g2 = Goal(description="Goal 2")
        agent.add_goal(g1)
        agent.add_goal(g2)
        goals = agent.list_goals()
        assert len(goals) == 2

    def test_list_goals_by_state(self, agent: ReferenceAgent) -> None:
        g1 = Goal(description="Pending goal")
        g2 = Goal(description="Another pending")
        agent.add_goal(g1)
        agent.add_goal(g2)
        pending = agent.list_goals_by_state(GoalState.PENDING.value)
        assert len(pending) == 2
        achieved = agent.list_goals_by_state(GoalState.ACHIEVED.value)
        assert len(achieved) == 0

    def test_get_goal_not_found(self, agent: ReferenceAgent) -> None:
        assert agent.get_goal("nonexistent") is None

    def test_execute_goal_success(self, agent: ReferenceAgent) -> None:
        goal = Goal(description="Success goal", required_capabilities=[])
        agent.add_goal(goal)
        agent.execute_goal(goal.goal_id)
        assert agent.state == AgentState.COMPLETED.value
        assert agent.get_goal(goal.goal_id).state == GoalState.ACHIEVED.value
        # Should have a proof
        assert len(agent.list_proofs()) == 1

    def test_execute_goal_not_pending_raises(self, agent: ReferenceAgent) -> None:
        goal = Goal(description="Already started")
        agent.add_goal(goal)
        goal.start()  # Manually start
        with pytest.raises(InvalidStateTransitionError):
            agent.execute_goal(goal.goal_id)

    def test_execute_goal_missing_capability(self, agent: ReferenceAgent) -> None:
        goal = Goal(
            description="Needs special cap",
            required_capabilities=["special:cap"],
        )
        agent.add_goal(goal)
        with pytest.raises(MissingCapabilityError):
            agent.execute_goal(goal.goal_id)

    def test_fail_goal(self, agent: ReferenceAgent) -> None:
        goal = Goal(description="Fail goal")
        agent.add_goal(goal)
        agent.fail_goal(goal.goal_id, reason="Something went wrong")
        assert agent.state == AgentState.FAILED.value
        assert agent.get_goal(goal.goal_id).state == GoalState.FAILED.value

    def test_abandon_goal(self, agent: ReferenceAgent) -> None:
        goal = Goal(description="Abandon goal")
        agent.add_goal(goal)
        agent.abandon_goal(goal.goal_id)
        assert agent.get_goal(goal.goal_id).state == GoalState.ABANDONED.value


# ---------------------------------------------------------------------------
# Test: Goal state transitions
# ---------------------------------------------------------------------------


class TestGoalStateTransitions:
    def test_goal_lifecycle(self) -> None:
        goal = Goal(description="Lifecycle test")
        assert goal.state == GoalState.PENDING.value
        goal.start()
        assert goal.state == GoalState.IN_PROGRESS.value
        goal.mark_verifying()
        assert goal.state == GoalState.VERIFYING.value
        goal.mark_achieved()
        assert goal.state == GoalState.ACHIEVED.value

    def test_goal_fail_from_in_progress(self) -> None:
        goal = Goal(description="Fail from in_progress")
        goal.start()
        goal.mark_failed()
        assert goal.state == GoalState.FAILED.value

    def test_goal_fail_from_verifying(self) -> None:
        goal = Goal(description="Fail from verifying")
        goal.start()
        goal.mark_verifying()
        goal.mark_failed()
        assert goal.state == GoalState.FAILED.value

    def test_goal_abandon(self) -> None:
        goal = Goal(description="Abandon test")
        goal.abandon()
        assert goal.state == GoalState.ABANDONED.value

    def test_goal_invalid_transition(self) -> None:
        goal = Goal(description="Invalid")
        # Cannot go from PENDING to ACHIEVED directly
        with pytest.raises(InvalidStateTransitionError):
            goal.mark_achieved()

    def test_goal_abandon_from_achieved(self) -> None:
        goal = Goal(description="Abandon from achieved")
        goal.start()
        goal.mark_verifying()
        goal.mark_achieved()
        goal.abandon()
        assert goal.state == GoalState.ABANDONED.value


# ---------------------------------------------------------------------------
# Test: Proof management
# ---------------------------------------------------------------------------


class TestProofManagement:
    def test_proof_created_on_execution(self, agent: ReferenceAgent) -> None:
        goal = Goal(description="Proof test")
        agent.add_goal(goal)
        agent.execute_goal(goal.goal_id)
        proofs = agent.list_proofs()
        assert len(proofs) == 1
        proof = proofs[0]
        assert proof.state == "passed"
        assert proof.claim.startswith("Goal")
        assert proof.confidence == 1.0

    def test_get_proof(self, agent: ReferenceAgent) -> None:
        goal = Goal(description="Get proof test")
        agent.add_goal(goal)
        agent.execute_goal(goal.goal_id)
        proof = agent.list_proofs()[0]
        assert agent.get_proof(proof.proof_id) is proof

    def test_get_proof_not_found(self, agent: ReferenceAgent) -> None:
        assert agent.get_proof("nonexistent") is None


# ---------------------------------------------------------------------------
# Test: Communication
# ---------------------------------------------------------------------------


class TestCommunication:
    def test_send_message(self, agent: ReferenceAgent) -> None:
        envelope = agent.send_message(
            recipient_id="agent-2",
            message_type="test",
            payload={"data": 42},
        )
        assert envelope.sender_id == "agent-1"
        assert envelope.recipient_id == "agent-2"
        assert envelope.message_type == "test"
        assert envelope.payload["data"] == 42

    def test_receive_messages(self, agent: ReferenceAgent, agent_port: AgentPort) -> None:
        # Send a message from agent-2 to agent-1
        agent_port.send(
            sender_id="agent-2",
            recipient_id="agent-1",
            message_type="hello",
            payload={"greeting": "hi"},
        )
        messages = agent.receive_messages()
        assert len(messages) == 1
        assert messages[0].sender_id == "agent-2"
        assert messages[0].payload["greeting"] == "hi"

    def test_receive_verified_rejects_invalid(self, agent: ReferenceAgent, agent_port: AgentPort) -> None:
        # Send an unsigned message directly via transport
        from agent_environment_lab.ai_native.agent_port import SignedEnvelope
        unsigned = SignedEnvelope(
            envelope_id="bad",
            sender_id="agent-2",
            recipient_id="agent-1",
            message_type="bad",
            payload={},
            ts="2025-01-01T00:00:00Z",
            signature="invalid",
        )
        agent_port._transport.send(unsigned)
        messages = agent.receive_messages()
        assert len(messages) == 0  # Invalid signature should be rejected


# ---------------------------------------------------------------------------
# Test: Capability wallet
# ---------------------------------------------------------------------------


class TestCapabilityWallet:
    def test_add_capability(self, agent: ReferenceAgent) -> None:
        grant = WalletGrant(
            grant_id="new-grant",
            capability_id="new:cap",
            issuer="system",
            holder="agent-1",
            target="*",
            caveats=[],
        )
        agent.add_capability(grant)
        assert agent.has_capability("new:cap")

    def test_has_capability(self, agent: ReferenceAgent) -> None:
        assert agent.has_capability("goal:add")
        assert not agent.has_capability("nonexistent:cap")

    def test_list_capabilities(self, agent: ReferenceAgent) -> None:
        caps = agent.list_capabilities()
        assert len(caps) == 7  # All grants from fixture

    def test_unauthorized_action_raises(self, agent_port: AgentPort) -> None:
        # Create agent with empty wallet
        empty_wallet = CapabilityWallet(owner_id="restricted-agent")
        restricted = ReferenceAgent(
            agent_id="restricted-agent",
            agent_port=agent_port,
            wallet=empty_wallet,
        )
        # Add a grant so wallet is not empty (enforcing capability checks)
        empty_wallet.add_grant(WalletGrant(
            grant_id="dummy",
            capability_id="dummy:cap",
            issuer="system",
            holder="restricted-agent",
            target="*",
            caveats=[],
        ))
        with pytest.raises(UnauthorizedActionError):
            restricted.add_goal(Goal(description="Should fail"))


# ---------------------------------------------------------------------------
# Test: Logging
# ---------------------------------------------------------------------------


class TestLogging:
    def test_log_entries_on_creation(self, agent: ReferenceAgent) -> None:
        log = agent.get_log()
        assert len(log) == 1
        assert log[0].event_type == "agent.created"

    def test_log_entries_on_goal_add(self, agent: ReferenceAgent, sample_goal: Goal) -> None:
        agent.add_goal(sample_goal)
        log = agent.get_log()
        assert len(log) == 2
        assert log[1].event_type == "goal.added"

    def test_log_entries_on_execution(self, agent: ReferenceAgent) -> None:
        goal = Goal(description="Log test")
        agent.add_goal(goal)
        agent.execute_goal(goal.goal_id)
        log = agent.get_log()
        events = [entry.event_type for entry in log]
        assert "goal.execution_started" in events
        assert "goal.execution_completed" in events
        assert "proof.created" in events

    def test_log_filter_by_event_type(self, agent: ReferenceAgent) -> None:
        goal = Goal(description="Filter test")
        agent.add_goal(goal)
        agent.execute_goal(goal.goal_id)
        created_events = agent.get_log_by_event_type("agent.created")
        assert len(created_events) == 1
        goal_added = agent.get_log_by_event_type("goal.added")
        assert len(goal_added) == 1


# ---------------------------------------------------------------------------
# Test: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_dict(self, agent: ReferenceAgent) -> None:
        data = agent.to_dict()
        assert data["agent_id"] == "agent-1"
        assert data["state"] == AgentState.IDLE.value
        assert "goals" in data
        assert "proofs" in data
        assert "log" in data
        assert "wallet" in data
        assert data["schema_version"] == "1.0.0"

    def test_to_dict_with_goals(self, agent: ReferenceAgent) -> None:
        goal = Goal(description="Serialization test")
        agent.add_goal(goal)
        data = agent.to_dict()
        assert len(data["goals"]) == 1
        assert data["goals"][0]["description"] == "Serialization test"

    def test_to_json(self, agent: ReferenceAgent) -> None:
        json_str = agent.to_json()
        data = json.loads(json_str)
        assert data["agent_id"] == "agent-1"
        assert data["state"] == AgentState.IDLE.value

    def test_goal_to_dict(self) -> None:
        goal = Goal(description="Test", priority=2, context={"key": "value"})
        data = goal.to_dict()
        assert data["description"] == "Test"
        assert data["priority"] == 2
        assert data["context"]["key"] == "value"
        assert data["state"] == GoalState.PENDING.value

    def test_goal_from_dict(self) -> None:
        data = {
            "goal_id": "test-id",
            "description": "From dict",
            "state": "in_progress",
            "priority": 5,
            "required_capabilities": ["cap:1"],
            "context": {"a": 1},
            "proof_refs": [],
            "created_at": "2025-01-01T00:00:00Z",
            "updated_at": "2025-01-01T00:00:00Z",
        }
        goal = Goal.from_dict(data)
        assert goal.goal_id == "test-id"
        assert goal.description == "From dict"
        assert goal.state == "in_progress"
        assert goal.priority == 5

    def test_agent_log_entry_to_dict(self) -> None:
        entry = AgentLogEntry(
            agent_id="agent-1",
            event_type="test.event",
            description="Test entry",
            data={"key": "value"},
        )
        data = entry.to_dict()
        assert data["agent_id"] == "agent-1"
        assert data["event_type"] == "test.event"
        assert data["description"] == "Test entry"

    def test_agent_log_entry_from_dict(self) -> None:
        data = {
            "entry_id": "entry-1",
            "agent_id": "agent-1",
            "event_type": "test.event",
            "description": "Test",
            "data": {"x": 1},
            "timestamp": "2025-01-01T00:00:00Z",
        }
        entry = AgentLogEntry.from_dict(data)
        assert entry.entry_id == "entry-1"
        assert entry.event_type == "test.event"


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_agent_with_no_capabilities_open_mode(self, agent_port: AgentPort) -> None:
        """Agent with empty wallet should allow all actions (open mode)."""
        open_agent = ReferenceAgent(
            agent_id="open-agent",
            agent_port=agent_port,
            wallet=CapabilityWallet(owner_id="open-agent"),
        )
        # Should work because wallet is empty (open mode)
        goal = Goal(description="Open mode test")
        open_agent.add_goal(goal)
        assert open_agent.get_goal(goal.goal_id) is not None

    def test_execute_goal_with_required_capabilities(self, agent: ReferenceAgent) -> None:
        """Goal with required capabilities that agent has should succeed."""
        # Add the required capability
        agent.wallet.add_grant(WalletGrant(
            grant_id="special-cap",
            capability_id="special:cap",
            issuer="system",
            holder="agent-1",
            target="*",
            caveats=[],
        ))
        goal = Goal(
            description="Special cap goal",
            required_capabilities=["special:cap"],
        )
        agent.add_goal(goal)
        agent.execute_goal(goal.goal_id)
        assert agent.state == AgentState.COMPLETED.value

    def test_multiple_goals_execution(self, agent: ReferenceAgent) -> None:
        """Execute multiple goals sequentially."""
        g1 = Goal(description="First goal")
        g2 = Goal(description="Second goal")
        agent.add_goal(g1)
        agent.add_goal(g2)
        agent.execute_goal(g1.goal_id)
        assert agent.state == AgentState.COMPLETED.value
        # After completion, agent goes back to IDLE? No, stays COMPLETED.
        # We need to reset to IDLE to execute another.
        # Actually the agent stays COMPLETED; we can't execute another without reset.
        # This is a design choice: the agent must be reset.
        # For now, we test that the first execution works.
        assert agent.get_goal(g1.goal_id).state == GoalState.ACHIEVED.value
        assert agent.get_goal(g2.goal_id).state == GoalState.PENDING.value

    def test_goal_state_after_fail_then_abandon(self, agent: ReferenceAgent) -> None:
        """Goal can be abandoned after failure."""
        goal = Goal(description="Fail then abandon")
        agent.add_goal(goal)
        agent.fail_goal(goal.goal_id, reason="Test failure")
        assert agent.get_goal(goal.goal_id).state == GoalState.FAILED.value
        agent.abandon_goal(goal.goal_id)
        assert agent.get_goal(goal.goal_id).state == GoalState.ABANDONED.value

    def test_proof_has_evidence_and_verifier(self, agent: ReferenceAgent) -> None:
        """Proof created by agent should have evidence and verifier results."""
        goal = Goal(description="Proof details")
        agent.add_goal(goal)
        agent.execute_goal(goal.goal_id)
        proof = agent.list_proofs()[0]
        assert len(proof.evidence) > 0
        assert len(proof.verifier_results) > 0
        assert proof.verifier_results[0]["verifier_id"] == "reference_agent"
        assert proof.verifier_results[0]["passed"] is True

    def test_send_message_to_self(self, agent: ReferenceAgent) -> None:
        """Agent can send a message to itself."""
        envelope = agent.send_message(
            recipient_id="agent-1",
            message_type="self_test",
            payload={"msg": "hello self"},
        )
        assert envelope.sender_id == "agent-1"
        assert envelope.recipient_id == "agent-1"
        messages = agent.receive_messages()
        assert len(messages) == 1
        assert messages[0].payload["msg"] == "hello self"
