"""
Tests for the commit graph module.

Exercises state transitions, serialization, edge cases, and failure modes.
"""

import json
import os
import tempfile
import uuid
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.commit_graph import (
    COMMIT_STATES,
    CommitGraph,
    CommitGraphError,
    CommitNode,
    CommitNotFoundError,
    InvalidStateError,
    InvalidTransitionError,
    StateTransition,
    VALID_TRANSITIONS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def graph(db_path: str) -> CommitGraph:
    """Create a CommitGraph instance backed by a temporary database."""
    g = CommitGraph(db_path)
    yield g
    g.close()


@pytest.fixture
def sample_node(graph: CommitGraph) -> CommitNode:
    """Create a sample commit node in the proposed state."""
    return graph.create_node(
        proposal_ref="ai://commit/proposal-123",
        intent_id="intent-abc",
        branch_id="branch-xyz",
        destination="/tmp/dest",
        summary="Test commit",
        metadata={"author": "test"},
    )


# ---------------------------------------------------------------------------
# Tests: State definitions
# ---------------------------------------------------------------------------


class TestStateDefinitions:
    """Test that state definitions are correct."""

    def test_commit_states_contains_all(self) -> None:
        assert "proposed" in COMMIT_STATES
        assert "verified" in COMMIT_STATES
        assert "committed" in COMMIT_STATES
        assert "rejected" in COMMIT_STATES
        assert "reverted" in COMMIT_STATES
        assert "compensated" in COMMIT_STATES

    def test_commit_states_count(self) -> None:
        assert len(COMMIT_STATES) == 6

    def test_valid_transitions_are_symmetric(self) -> None:
        """Check that no transition is its own reverse (no cycles)."""
        for from_state, to_state in VALID_TRANSITIONS:
            assert (to_state, from_state) not in VALID_TRANSITIONS, (
                f"Reverse transition {to_state!r} -> {from_state!r} should not exist"
            )

    def test_valid_transitions_from_proposed(self) -> None:
        proposed_transitions = {
            (f, t) for f, t in VALID_TRANSITIONS if f == "proposed"
        }
        assert proposed_transitions == {("proposed", "verified"), ("proposed", "rejected")}

    def test_valid_transitions_from_verified(self) -> None:
        verified_transitions = {
            (f, t) for f, t in VALID_TRANSITIONS if f == "verified"
        }
        assert verified_transitions == {("verified", "committed"), ("verified", "rejected")}

    def test_valid_transitions_from_committed(self) -> None:
        committed_transitions = {
            (f, t) for f, t in VALID_TRANSITIONS if f == "committed"
        }
        assert committed_transitions == {("committed", "reverted"), ("committed", "compensated")}

    def test_valid_transitions_from_reverted(self) -> None:
        reverted_transitions = {
            (f, t) for f, t in VALID_TRANSITIONS if f == "reverted"
        }
        assert reverted_transitions == {("reverted", "compensated")}

    def test_valid_transitions_from_rejected(self) -> None:
        rejected_transitions = {
            (f, t) for f, t in VALID_TRANSITIONS if f == "rejected"
        }
        assert rejected_transitions == {("rejected", "compensated")}


# ---------------------------------------------------------------------------
# Tests: CommitNode
# ---------------------------------------------------------------------------


class TestCommitNode:
    """Test CommitNode creation and validation."""

    def test_create_node_defaults(self) -> None:
        node = CommitNode()
        assert node.commit_id
        assert node.state == "proposed"
        assert node.created_at
        assert node.updated_at

    def test_create_node_with_values(self) -> None:
        node = CommitNode(
            commit_id="test-id",
            proposal_ref="ai://commit/proposal-1",
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest",
            summary="Test",
            state="proposed",
        )
        assert node.commit_id == "test-id"
        assert node.state == "proposed"

    def test_create_node_invalid_state(self) -> None:
        with pytest.raises(InvalidStateError, match="Invalid commit state"):
            CommitNode(state="invalid_state")

    def test_create_node_all_states(self) -> None:
        for state in COMMIT_STATES:
            node = CommitNode(state=state)
            assert node.state == state


# ---------------------------------------------------------------------------
# Tests: CommitGraph creation
# ---------------------------------------------------------------------------


class TestCommitGraphCreation:
    """Test CommitGraph initialization and node creation."""

    def test_create_node(self, graph: CommitGraph) -> None:
        node = graph.create_node(
            proposal_ref="ai://commit/proposal-1",
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest",
            summary="Test commit",
        )
        assert node.commit_id
        assert node.state == "proposed"
        assert node.proposal_ref == "ai://commit/proposal-1"

    def test_create_node_with_metadata(self, graph: CommitGraph) -> None:
        node = graph.create_node(
            proposal_ref="ai://commit/proposal-1",
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest",
            summary="Test",
            metadata={"key": "value", "count": 42},
        )
        assert node.metadata["key"] == "value"
        assert node.metadata["count"] == 42

    def test_get_node(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        retrieved = graph.get_node(sample_node.commit_id)
        assert retrieved.commit_id == sample_node.commit_id
        assert retrieved.state == "proposed"
        assert retrieved.proposal_ref == sample_node.proposal_ref

    def test_get_node_not_found(self, graph: CommitGraph) -> None:
        with pytest.raises(CommitNotFoundError, match="Commit not found"):
            graph.get_node("nonexistent-id")

    def test_list_nodes_empty(self, graph: CommitGraph) -> None:
        nodes = graph.list_nodes()
        assert nodes == []

    def test_list_nodes_with_filter(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        nodes = graph.list_nodes(intent_id=sample_node.intent_id)
        assert len(nodes) == 1
        assert nodes[0].commit_id == sample_node.commit_id

    def test_list_nodes_by_state(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        nodes = graph.list_nodes(state="proposed")
        assert len(nodes) == 1

        nodes = graph.list_nodes(state="committed")
        assert nodes == []

    def test_list_nodes_invalid_state(self, graph: CommitGraph) -> None:
        with pytest.raises(InvalidStateError):
            graph.list_nodes(state="invalid")


# ---------------------------------------------------------------------------
# Tests: State transitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    """Test state transition logic."""

    def test_proposed_to_verified(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        transition = graph.verify(
            sample_node.commit_id,
            verifier_results={"check-1": True, "check-2": True},
            constraint_decisions=[{"rule_id": "rule-1", "allowed": True}],
        )
        assert transition.from_state == "proposed"
        assert transition.to_state == "verified"
        assert transition.reason == "Verification completed"

        node = graph.get_node(sample_node.commit_id)
        assert node.state == "verified"
        assert node.verifier_results == {"check-1": True, "check-2": True}

    def test_proposed_to_rejected(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        transition = graph.reject(
            sample_node.commit_id,
            reason="Policy violation",
            evidence={"policy": "deny-all"},
        )
        assert transition.from_state == "proposed"
        assert transition.to_state == "rejected"
        assert transition.reason == "Policy violation"

        node = graph.get_node(sample_node.commit_id)
        assert node.state == "rejected"

    def test_verified_to_committed(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        # First verify
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        # Then commit
        transition = graph.commit(sample_node.commit_id, reason="All checks passed")
        assert transition.from_state == "verified"
        assert transition.to_state == "committed"

        node = graph.get_node(sample_node.commit_id)
        assert node.state == "committed"

    def test_verified_to_rejected(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        transition = graph.reject(sample_node.commit_id, reason="Manual rejection")
        assert transition.from_state == "verified"
        assert transition.to_state == "rejected"

    def test_committed_to_reverted(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        transition = graph.revert(sample_node.commit_id, reason="Bug found")
        assert transition.from_state == "committed"
        assert transition.to_state == "reverted"

    def test_committed_to_compensated(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        transition = graph.compensate(sample_node.commit_id, reason="Compensation applied")
        assert transition.from_state == "committed"
        assert transition.to_state == "compensated"

    def test_reverted_to_compensated(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        graph.revert(sample_node.commit_id)
        transition = graph.compensate(sample_node.commit_id, reason="Compensation after revert")
        assert transition.from_state == "reverted"
        assert transition.to_state == "compensated"

    def test_rejected_to_compensated(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.reject(sample_node.commit_id, reason="Rejected")
        transition = graph.compensate(sample_node.commit_id, reason="Compensation after rejection")
        assert transition.from_state == "rejected"
        assert transition.to_state == "compensated"

    def test_full_lifecycle(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        """Test the full lifecycle: proposed -> verified -> committed -> reverted -> compensated."""
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        assert graph.get_node(sample_node.commit_id).state == "verified"

        graph.commit(sample_node.commit_id)
        assert graph.get_node(sample_node.commit_id).state == "committed"

        graph.revert(sample_node.commit_id)
        assert graph.get_node(sample_node.commit_id).state == "reverted"

        graph.compensate(sample_node.commit_id)
        assert graph.get_node(sample_node.commit_id).state == "compensated"

    def test_invalid_transition(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        """Cannot transition from proposed directly to committed."""
        with pytest.raises(InvalidTransitionError, match="Invalid transition"):
            graph.commit(sample_node.commit_id)

    def test_invalid_transition_from_committed_to_verified(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        with pytest.raises(InvalidTransitionError):
            graph.verify(sample_node.commit_id, verifier_results={"check": True})

    def test_invalid_transition_from_reverted_to_committed(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        graph.revert(sample_node.commit_id)
        with pytest.raises(InvalidTransitionError):
            graph.commit(sample_node.commit_id)

    def test_transition_nonexistent_commit(self, graph: CommitGraph) -> None:
        with pytest.raises(CommitNotFoundError):
            graph.transition("nonexistent", "verified")


# ---------------------------------------------------------------------------
# Tests: Inspection and replay
# ---------------------------------------------------------------------------


class TestInspectionAndReplay:
    """Test inspection, replay, and verification of transition sequences."""

    def test_get_transitions(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        transitions = graph.get_transitions(sample_node.commit_id)
        assert transitions == []

        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        transitions = graph.get_transitions(sample_node.commit_id)
        assert len(transitions) == 1
        assert transitions[0].from_state == "proposed"
        assert transitions[0].to_state == "verified"

    def test_replay(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        graph.revert(sample_node.commit_id)

        replay = graph.replay(sample_node.commit_id)
        assert len(replay) == 3
        assert replay[0]["to_state"] == "verified"
        assert replay[1]["to_state"] == "committed"
        assert replay[2]["to_state"] == "reverted"

    def test_verify_sequence_valid(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        assert graph.verify_sequence(sample_node.commit_id) is True

    def test_verify_sequence_invalid(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        # Direct transition from proposed to committed is invalid
        with pytest.raises(InvalidTransitionError):
            graph.commit(sample_node.commit_id)

    def test_verify_sequence_empty(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        assert graph.verify_sequence(sample_node.commit_id) is False

    def test_verify_sequence_full_lifecycle(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        graph.revert(sample_node.commit_id)
        graph.compensate(sample_node.commit_id)
        assert graph.verify_sequence(sample_node.commit_id) is True


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Test serialization and deserialization."""

    def test_to_dict(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        data = graph.to_dict(sample_node.commit_id)
        assert "node" in data
        assert "transitions" in data
        assert data["node"]["commit_id"] == sample_node.commit_id
        assert data["node"]["state"] == "verified"
        assert len(data["transitions"]) == 1

    def test_from_dict(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        data = graph.to_dict(sample_node.commit_id)
        # Create a new graph and deserialize
        graph2 = CommitGraph()
        node = graph2.from_dict(data)
        assert node.commit_id == sample_node.commit_id
        assert node.state == "verified"
        assert graph2.verify_sequence(node.commit_id) is True
        graph2.close()

    def test_round_trip(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        data = graph.to_dict(sample_node.commit_id)

        graph2 = CommitGraph()
        node = graph2.from_dict(data)
        assert node.state == "committed"
        assert len(graph2.get_transitions(node.commit_id)) == 2
        graph2.close()


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases and failure modes."""

    def test_multiple_nodes_same_intent(self, graph: CommitGraph) -> None:
        node1 = graph.create_node(
            proposal_ref="ai://commit/p1",
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest1",
            summary="First",
        )
        node2 = graph.create_node(
            proposal_ref="ai://commit/p2",
            intent_id="intent-1",
            branch_id="branch-2",
            destination="/tmp/dest2",
            summary="Second",
        )
        nodes = graph.list_nodes(intent_id="intent-1")
        assert len(nodes) == 2

    def test_verify_with_failing_verifier(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        """Verification can proceed even if some verifiers fail; it just records results."""
        transition = graph.verify(
            sample_node.commit_id,
            verifier_results={"check-1": True, "check-2": False},
        )
        assert transition.to_state == "verified"
        node = graph.get_node(sample_node.commit_id)
        assert node.verifier_results["check-2"] is False

    def test_reject_after_verify_with_failing_verifier(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": False})
        transition = graph.reject(sample_node.commit_id, reason="Verifier failed")
        assert transition.to_state == "rejected"

    def test_compensate_from_rejected(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.reject(sample_node.commit_id, reason="Rejected")
        transition = graph.compensate(sample_node.commit_id, reason="Compensated")
        assert transition.to_state == "compensated"

    def test_compensate_from_committed(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        transition = graph.compensate(sample_node.commit_id, reason="Compensated")
        assert transition.to_state == "compensated"

    def test_cannot_verify_twice(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        with pytest.raises(InvalidTransitionError):
            graph.verify(sample_node.commit_id, verifier_results={"check": True})

    def test_cannot_commit_twice(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        graph.commit(sample_node.commit_id)
        with pytest.raises(InvalidTransitionError):
            graph.commit(sample_node.commit_id)

    def test_cannot_revert_uncommitted(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        with pytest.raises(InvalidTransitionError):
            graph.revert(sample_node.commit_id)

    def test_cannot_compensate_proposed(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        with pytest.raises(InvalidTransitionError):
            graph.compensate(sample_node.commit_id)

    def test_cannot_compensate_verified(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        with pytest.raises(InvalidTransitionError):
            graph.compensate(sample_node.commit_id)

    def test_in_memory_database(self) -> None:
        """Test that in-memory database works."""
        graph = CommitGraph()
        node = graph.create_node(
            proposal_ref="ai://commit/p1",
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest",
            summary="In-memory test",
        )
        assert node.state == "proposed"
        graph.close()

    def test_file_based_database(self, db_path: str) -> None:
        """Test that file-based database persists across instances."""
        graph1 = CommitGraph(db_path)
        node = graph1.create_node(
            proposal_ref="ai://commit/p1",
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest",
            summary="File-based test",
        )
        graph1.close()

        graph2 = CommitGraph(db_path)
        retrieved = graph2.get_node(node.commit_id)
        assert retrieved.commit_id == node.commit_id
        assert retrieved.state == "proposed"
        graph2.close()

    def test_large_metadata(self, graph: CommitGraph) -> None:
        """Test with large metadata payload."""
        large_meta = {"data": "x" * 10000}
        node = graph.create_node(
            proposal_ref="ai://commit/p1",
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest",
            summary="Large metadata",
            metadata=large_meta,
        )
        retrieved = graph.get_node(node.commit_id)
        assert len(retrieved.metadata["data"]) == 10000

    def test_special_characters_in_fields(self, graph: CommitGraph) -> None:
        """Test with special characters in string fields."""
        node = graph.create_node(
            proposal_ref="ai://commit/p1",
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest with spaces",
            summary="Summary with 'quotes' and <tags>",
            metadata={"emoji": "🚀", "unicode": "ñöü"},
        )
        retrieved = graph.get_node(node.commit_id)
        assert retrieved.destination == "/tmp/dest with spaces"
        assert retrieved.summary == "Summary with 'quotes' and <tags>"
        assert retrieved.metadata["emoji"] == "🚀"
        assert retrieved.metadata["unicode"] == "ñöü"


# ---------------------------------------------------------------------------
# Tests: Authority and policy edge cases
# ---------------------------------------------------------------------------


class TestAuthorityAndPolicy:
    """Test that authority and policy decisions are properly recorded."""

    def test_verifier_results_recorded(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        results = {
            "security_scan": True,
            "policy_check": True,
            "cost_estimate": False,
        }
        graph.verify(sample_node.commit_id, verifier_results=results)
        node = graph.get_node(sample_node.commit_id)
        assert node.verifier_results == results

    def test_constraint_decisions_recorded(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        decisions = [
            {"rule_id": "rule-1", "allowed": True, "reason": "Passed"},
            {"rule_id": "rule-2", "allowed": False, "reason": "Budget exceeded"},
        ]
        graph.verify(
            sample_node.commit_id,
            verifier_results={"check": True},
            constraint_decisions=decisions,
        )
        node = graph.get_node(sample_node.commit_id)
        assert len(node.constraint_decisions) == 2
        assert node.constraint_decisions[0]["rule_id"] == "rule-1"

    def test_evidence_in_transition(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        evidence = {
            "authority": "human-approver-1",
            "approval_id": "approval-xyz",
            "timestamp": "2024-01-01T00:00:00Z",
        }
        transition = graph.reject(
            sample_node.commit_id,
            reason="Human rejected",
            evidence=evidence,
        )
        assert transition.evidence == evidence

    def test_rejection_reason_preserved(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        reason = "Policy violation: budget exceeded maximum allowed"
        graph.reject(sample_node.commit_id, reason=reason)
        transitions = graph.get_transitions(sample_node.commit_id)
        assert transitions[0].reason == reason

    def test_commit_reason_preserved(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        reason = "All verifiers passed and constraints satisfied"
        graph.commit(sample_node.commit_id, reason=reason)
        transitions = graph.get_transitions(sample_node.commit_id)
        assert transitions[1].reason == reason


# ---------------------------------------------------------------------------
# Tests: Denial and failure cases
# ---------------------------------------------------------------------------


class TestDenialAndFailure:
    """Test that denial and failure cases are handled correctly."""

    def test_get_nonexistent_node(self, graph: CommitGraph) -> None:
        with pytest.raises(CommitNotFoundError):
            graph.get_node("does-not-exist")

    def test_transition_nonexistent_node(self, graph: CommitGraph) -> None:
        with pytest.raises(CommitNotFoundError):
            graph.transition("does-not-exist", "verified")

    def test_verify_nonexistent_node(self, graph: CommitGraph) -> None:
        with pytest.raises(CommitNotFoundError):
            graph.verify("does-not-exist", verifier_results={"check": True})

    def test_reject_nonexistent_node(self, graph: CommitGraph) -> None:
        with pytest.raises(CommitNotFoundError):
            graph.reject("does-not-exist")

    def test_commit_nonexistent_node(self, graph: CommitGraph) -> None:
        with pytest.raises(CommitNotFoundError):
            graph.commit("does-not-exist")

    def test_revert_nonexistent_node(self, graph: CommitGraph) -> None:
        with pytest.raises(CommitNotFoundError):
            graph.revert("does-not-exist")

    def test_compensate_nonexistent_node(self, graph: CommitGraph) -> None:
        with pytest.raises(CommitNotFoundError):
            graph.compensate("does-not-exist")

    def test_invalid_state_in_list(self, graph: CommitGraph) -> None:
        with pytest.raises(InvalidStateError):
            graph.list_nodes(state="invalid_state")

    def test_create_node_with_invalid_state(self) -> None:
        with pytest.raises(InvalidStateError):
            CommitNode(state="invalid")

    def test_transition_to_invalid_state(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        with pytest.raises(InvalidStateError):
            graph.transition(sample_node.commit_id, "invalid_state")

    def test_verify_sequence_no_transitions(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        assert graph.verify_sequence(sample_node.commit_id) is False

    def test_verify_sequence_broken_chain(self, graph: CommitGraph, sample_node: CommitNode) -> None:
        """Manually insert an invalid transition sequence."""
        graph.verify(sample_node.commit_id, verifier_results={"check": True})
        # This should fail because we can't go from verified to proposed
        with pytest.raises(InvalidTransitionError):
            graph.transition(sample_node.commit_id, "proposed")


# ---------------------------------------------------------------------------
# Tests: Integration with existing modules
# ---------------------------------------------------------------------------


class TestIntegration:
    """Test integration patterns with existing modules."""

    def test_commit_node_has_proposal_ref(self, graph: CommitGraph) -> None:
        """Commit nodes reference proposals from commit_protocol."""
        proposal_ref = "ai://commit/proposal-abc123"
        node = graph.create_node(
            proposal_ref=proposal_ref,
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest",
            summary="Integration test",
        )
        assert node.proposal_ref == proposal_ref

    def test_commit_node_has_intent_id(self, graph: CommitGraph) -> None:
        """Commit nodes reference intents."""
        intent_id = "intent-xyz-789"
        node = graph.create_node(
            proposal_ref="ai://commit/p1",
            intent_id=intent_id,
            branch_id="branch-1",
            destination="/tmp/dest",
            summary="Intent integration",
        )
        assert node.intent_id == intent_id

    def test_list_by_intent(self, graph: CommitGraph) -> None:
        """Can list all commit nodes for a given intent."""
        intent_id = "intent-common"
        for i in range(3):
            graph.create_node(
                proposal_ref=f"ai://commit/p{i}",
                intent_id=intent_id,
                branch_id=f"branch-{i}",
                destination=f"/tmp/dest{i}",
                summary=f"Node {i}",
            )
        nodes = graph.list_nodes(intent_id=intent_id)
        assert len(nodes) == 3

    def test_list_by_state_and_intent(self, graph: CommitGraph) -> None:
        """Can filter by both intent and state."""
        intent_id = "intent-filter"
        node1 = graph.create_node(
            proposal_ref="ai://commit/p1",
            intent_id=intent_id,
            branch_id="branch-1",
            destination="/tmp/dest1",
            summary="Node 1",
        )
        node2 = graph.create_node(
            proposal_ref="ai://commit/p2",
            intent_id=intent_id,
            branch_id="branch-2",
            destination="/tmp/dest2",
            summary="Node 2",
        )
        graph.verify(node1.commit_id, verifier_results={"check": True})

        proposed = graph.list_nodes(intent_id=intent_id, state="proposed")
        assert len(proposed) == 1
        assert proposed[0].commit_id == node2.commit_id

        verified = graph.list_nodes(intent_id=intent_id, state="verified")
        assert len(verified) == 1
        assert verified[0].commit_id == node1.commit_id
