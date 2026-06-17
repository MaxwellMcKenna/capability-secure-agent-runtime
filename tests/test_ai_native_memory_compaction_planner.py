"""Tests for memory_compaction_planner."""

import os
import sys
import unittest
from copy import deepcopy
from unittest.mock import MagicMock, patch

# Ensure the src directory is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    EdgeType,
    NodeType,
    Provenance,
)
from agent_environment_lab.ai_native.memory_compaction_planner import (
    AuthorizationError,
    CompactionOperation,
    CompactionOperationType,
    CompactionPlanState,
    InvalidPlanStateError,
    MemoryCompactionPlan,
    MemoryCompactionPlanner,
    CAPABILITY_APPROVE,
    CAPABILITY_EXECUTE,
    CAPABILITY_PROPOSE,
    CAPABILITY_REJECT,
    CAPABILITY_ROLLBACK,
    _generate_id,
)
from agent_environment_lab.ai_native.memory_decay_and_expiry_engine import (
    MemoryNodeLifecycleState,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_proof(*capabilities: str) -> dict:
    return {"capabilities": list(capabilities)}


def _make_node(
    graph: CausalMemoryGraph,
    node_id: str,
    label: str = "test",
    confidence: float = 1.0,
) -> str:
    provenance = Provenance(
        source="test",
        event_id="evt-1",
        actor_id="tester",
        authority_ref="ai://capability/test",
    )
    node = graph.add_node(
        node_type=NodeType.BELIEF,
        label=label,
        content={"key": "value"},
        provenance=provenance,
        confidence=confidence,
        node_id=node_id,
    )
    return node.node_id


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCompactionOperation(unittest.TestCase):
    """Unit tests for CompactionOperation apply/rollback."""

    def setUp(self):
        self.graph = CausalMemoryGraph()
        _make_node(self.graph, "n1", "Node 1")
        _make_node(self.graph, "n2", "Node 2")
        self.edge = self.graph.add_edge(
            source_id="n1",
            target_id="n2",
            edge_type=EdgeType.SUPPORTS,
            provenance=Provenance(
                source="test", event_id="e1",
                actor_id="a", authority_ref="ai://test",
            ),
            edge_id="e1",
        )

    def test_delete_operation(self):
        op = CompactionOperation(
            op_type=CompactionOperationType.DELETE,
            target_node_ids=["n1"],
        )
        op.apply(self.graph)
        self.assertIsNone(self.graph.get_node("n1"))
        self.assertIsNotNone(self.graph.get_node("n2"))
        # edge should be gone too
        self.assertIsNone(self.graph.get_edge("e1"))

        op.rollback(self.graph)
        self.assertIsNotNone(self.graph.get_node("n1"))
        self.assertIsNotNone(self.graph.get_node("n2"))
        self.assertIsNotNone(self.graph.get_edge("e1"))

    def test_archive_operation(self):
        op = CompactionOperation(
            op_type=CompactionOperationType.ARCHIVE,
            target_node_ids=["n1", "n2"],
        )
        op.apply(self.graph)
        self.assertIsNone(self.graph.get_node("n1"))
        self.assertIsNone(self.graph.get_node("n2"))
        self.assertIsNone(self.graph.get_edge("e1"))

        op.rollback(self.graph)
        self.assertIsNotNone(self.graph.get_node("n1"))
        self.assertIsNotNone(self.graph.get_node("n2"))
        self.assertIsNotNone(self.graph.get_edge("e1"))

    def test_merge_operation(self):
        op = CompactionOperation(
            op_type=CompactionOperationType.MERGE,
            target_node_ids=["n1", "n2"],
            merged_node_data={
                "node_id": "merged",
                "node_type": NodeType.BELIEF.value,
                "label": "merged",
                "content": {"merged": True},
                "provenance": Provenance(
                    source="merge", event_id="e-m",
                    actor_id="a", authority_ref="ai://test",
                ),
                "confidence": 0.5,
            },
        )
        op.apply(self.graph)
        self.assertIsNone(self.graph.get_node("n1"))
        self.assertIsNone(self.graph.get_node("n2"))
        self.assertIsNone(self.graph.get_edge("e1"))
        merged = self.graph.get_node("merged")
        self.assertIsNotNone(merged)
        self.assertEqual(merged.label, "merged")

        op.rollback(self.graph)
        self.assertIsNotNone(self.graph.get_node("n1"))
        self.assertIsNotNone(self.graph.get_node("n2"))
        self.assertIsNotNone(self.graph.get_edge("e1"))
        self.assertIsNone(self.graph.get_node("merged"))


class TestMemoryCompactionPlanStateMachine(unittest.TestCase):
    """Verify plan state transitions and authority checks."""

    def setUp(self):
        self.plan = MemoryCompactionPlan(plan_id=_generate_id())
        self.graph = CausalMemoryGraph()

    def test_draft_to_proposed(self):
        self.plan.propose("alice", _make_proof(CAPABILITY_PROPOSE))
        self.assertEqual(self.plan.state, CompactionPlanState.PROPOSED)
        self.assertEqual(self.plan.proposed_by, "alice")

    def test_propose_missing_capability(self):
        with self.assertRaises(AuthorizationError):
            self.plan.propose("alice", _make_proof(CAPABILITY_APPROVE))

    def test_propose_no_proof(self):
        with self.assertRaises(AuthorizationError):
            self.plan.propose("alice", None)

    def test_approve_from_proposed(self):
        self.plan.propose("alice", _make_proof(CAPABILITY_PROPOSE))
        self.plan.approve("bob", _make_proof(CAPABILITY_APPROVE))
        self.assertEqual(self.plan.state, CompactionPlanState.APPROVED)

    def test_approve_wrong_state(self):
        with self.assertRaises(InvalidPlanStateError):
            self.plan.approve("bob", _make_proof(CAPABILITY_APPROVE))

    def test_reject(self):
        self.plan.propose("alice", _make_proof(CAPABILITY_PROPOSE))
        self.plan.reject("bob", _make_proof(CAPABILITY_REJECT))
        self.assertEqual(self.plan.state, CompactionPlanState.REJECTED)

    def test_execute(self):
        self.plan.propose("alice", _make_proof(CAPABILITY_PROPOSE))
        self.plan.approve("bob", _make_proof(CAPABILITY_APPROVE))
        self.plan.execute(self.graph, "carol", _make_proof(CAPABILITY_EXECUTE))
        self.assertEqual(self.plan.state, CompactionPlanState.EXECUTED)

    def test_execute_not_approved(self):
        self.plan.propose("alice", _make_proof(CAPABILITY_PROPOSE))
        with self.assertRaises(InvalidPlanStateError):
            self.plan.execute(self.graph, "carol", _make_proof(CAPABILITY_EXECUTE))

    def test_rollback(self):
        self.plan.propose("alice", _make_proof(CAPABILITY_PROPOSE))
        self.plan.approve("bob", _make_proof(CAPABILITY_APPROVE))
        self.plan.execute(self.graph, "carol", _make_proof(CAPABILITY_EXECUTE))
        self.plan.rollback(self.graph, "dave", _make_proof(CAPABILITY_ROLLBACK))
        self.assertEqual(self.plan.state, CompactionPlanState.ROLLED_BACK)

    def test_rollback_not_executed(self):
        self.plan.propose("alice", _make_proof(CAPABILITY_PROPOSE))
        with self.assertRaises(InvalidPlanStateError):
            self.plan.rollback(self.graph, "dave", _make_proof(CAPABILITY_ROLLBACK))


class TestMemoryCompactionPlanner(unittest.TestCase):
    """Integration-style tests for the planner with mocked providers."""

    def setUp(self):
        self.graph = CausalMemoryGraph()
        _make_node(self.graph, "n1", "expired", confidence=0.8)
        _make_node(self.graph, "n2", "contradiction_a", confidence=0.9)
        _make_node(self.graph, "n3", "contradiction_b", confidence=0.7)
        _make_node(self.graph, "n4", "active", confidence=1.0)

    def test_plan_no_providers(self):
        planner = MemoryCompactionPlanner()
        plan = planner.plan(self.graph)
        self.assertEqual(len(plan.operations), 0)
        self.assertEqual(plan.state, CompactionPlanState.DRAFT)

    def test_plan_expired_nodes(self):
        # Mock lifecycle provider: n1 is expired, n4 is active
        def lifecycle(nid):
            if nid == "n1":
                return MemoryNodeLifecycleState.EXPIRED
            if nid == "n4":
                return MemoryNodeLifecycleState.ACTIVE
            return None

        planner = MemoryCompactionPlanner(lifecycle_provider=lifecycle)
        plan = planner.plan(self.graph)
        self.assertEqual(len(plan.operations), 1)
        op = plan.operations[0]
        self.assertEqual(op.op_type, CompactionOperationType.ARCHIVE)
        self.assertIn("n1", op.target_node_ids)

    def test_plan_resolved_contradiction(self):
        # Mock contradiction provider: n2 vs n3 resolved
        def contradictions():
            return [("n2", "n3", {"strategy": "merge"})]

        planner = MemoryCompactionPlanner(contradiction_provider=contradictions)
        plan = planner.plan(self.graph)
        self.assertEqual(len(plan.operations), 1)
        op = plan.operations[0]
        self.assertEqual(op.op_type, CompactionOperationType.MERGE)
        self.assertCountEqual(op.target_node_ids, ["n2", "n3"])
        self.assertIsNotNone(op.merged_node_data)

    def test_plan_both_providers(self):
        def lifecycle(nid):
            if nid == "n1":
                return MemoryNodeLifecycleState.TOMBSTONED
            return None

        def contradictions():
            return [("n2", "n3", {})]

        planner = MemoryCompactionPlanner(lifecycle, contradictions)
        plan = planner.plan(self.graph)
        # Expect 2 operations: archive n1, merge n2/n3
        self.assertEqual(len(plan.operations), 2)
        types = [op.op_type for op in plan.operations]
        self.assertIn(CompactionOperationType.ARCHIVE, types)
        self.assertIn(CompactionOperationType.MERGE, types)

    def test_plan_duplicate_pairs_ignored(self):
        def contradictions():
            return [
                ("n2", "n3", {}),
                ("n3", "n2", {}),  # duplicate
            ]

        planner = MemoryCompactionPlanner(contradiction_provider=contradictions)
        plan = planner.plan(self.graph)
        # Only one merge for the pair
        self.assertEqual(len(plan.operations), 1)

    def test_plan_execute_and_rollback(self):
        # Full cycle with lifecycle
        _make_node(self.graph, "n_expired", "expired")
        def lifecycle(nid):
            if nid == "n_expired":
                return MemoryNodeLifecycleState.EXPIRED
            return None

        planner = MemoryCompactionPlanner(lifecycle_provider=lifecycle)
        plan = planner.plan(self.graph)
        self.assertEqual(len(plan.operations), 1)

        # State machine
        plan.propose("alice", _make_proof(CAPABILITY_PROPOSE))
        plan.approve("bob", _make_proof(CAPABILITY_APPROVE))
        plan.execute(self.graph, "carol", _make_proof(CAPABILITY_EXECUTE))
        self.assertEqual(plan.state, CompactionPlanState.EXECUTED)
        self.assertIsNone(self.graph.get_node("n_expired"))

        # Rollback
        plan.rollback(self.graph, "dave", _make_proof(CAPABILITY_ROLLBACK))
        self.assertEqual(plan.state, CompactionPlanState.ROLLED_BACK)
        self.assertIsNotNone(self.graph.get_node("n_expired"))


class TestMemoryCompactionPlanSerialization(unittest.TestCase):

    def test_serialization_roundtrip(self):
        plan = MemoryCompactionPlan(
            plan_id="plan-1",
            operations=[
                CompactionOperation(
                    op_type=CompactionOperationType.ARCHIVE,
                    target_node_ids=["n1"],
                    reason="test",
                ),
                CompactionOperation(
                    op_type=CompactionOperationType.MERGE,
                    target_node_ids=["n2", "n3"],
                    merged_node_data={"node_id": "m1"},
                ),
            ],
            metadata={"author": "test"},
        )
        plan.proposed_by = "alice"

        data = plan.to_dict()
        restored = MemoryCompactionPlan.from_dict(data)

        self.assertEqual(restored.plan_id, plan.plan_id)
        self.assertEqual(restored.state, plan.state)
        self.assertEqual(len(restored.operations), len(plan.operations))
        self.assertEqual(
            restored.operations[0].op_type, plan.operations[0].op_type
        )
        self.assertEqual(restored.proposed_by, "alice")

    def test_empty_plan_serialization(self):
        plan = MemoryCompactionPlan(plan_id="empty")
        data = plan.to_dict()
        restored = MemoryCompactionPlan.from_dict(data)
        self.assertEqual(restored.plan_id, "empty")
        self.assertEqual(restored.operations, [])


class TestEdgeCases(unittest.TestCase):

    def test_execute_empty_plan_succeeds(self):
        """Executing a plan with no operations should not raise."""
        graph = CausalMemoryGraph()
        plan = MemoryCompactionPlan(plan_id=_generate_id())
        plan.propose("a", _make_proof(CAPABILITY_PROPOSE))
        plan.approve("b", _make_proof(CAPABILITY_APPROVE))
        plan.execute(graph, "c", _make_proof(CAPABILITY_EXECUTE))
        self.assertEqual(plan.state, CompactionPlanState.EXECUTED)

    def test_delete_missing_node_no_error(self):
        """Operation on a missing node should not raise on apply/rollback."""
        graph = CausalMemoryGraph()
        # node n1 doesn't exist
        op = CompactionOperation(
            op_type=CompactionOperationType.DELETE,
            target_node_ids=["n1"],
        )
        op.apply(graph)  # must not raise
        op.rollback(graph)  # must not raise (since no snapshot)

    def test_unauthorized_rollback(self):
        plan = MemoryCompactionPlan(plan_id=_generate_id())
        plan.propose("a", _make_proof(CAPABILITY_PROPOSE))
        plan.approve("b", _make_proof(CAPABILITY_APPROVE))
        plan.execute(CausalMemoryGraph(), "c", _make_proof(CAPABILITY_EXECUTE))
        with self.assertRaises(AuthorizationError):
            plan.rollback(CausalMemoryGraph(), "d", _make_proof(CAPABILITY_EXECUTE))

    def test_invalid_transition_from_rejected(self):
        plan = MemoryCompactionPlan(plan_id=_generate_id())
        plan.propose("a", _make_proof(CAPABILITY_PROPOSE))
        plan.reject("b", _make_proof(CAPABILITY_REJECT))
        with self.assertRaises(InvalidPlanStateError):
            plan.approve("c", _make_proof(CAPABILITY_APPROVE))


if __name__ == "__main__":
    unittest.main()
