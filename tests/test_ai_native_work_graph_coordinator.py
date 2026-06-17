"""
Tests for work_graph_coordinator module.

Exercises success, denial/failure, serialization, and edge cases.
"""

import json
import pytest

from agent_environment_lab.ai_native.work_graph_coordinator import (
    WorkGraphCoordinator,
    WorkGraphNode,
    WorkGraphError,
    AuthorizationDeniedError,
    InvalidStatusTransitionError,
    NodeNotFoundError,
    ResourceShortfallError,
)


class MockCausalLedger:
    """Mock causal ledger for testing integration."""
    def __init__(self):
        self.events = []

    def append(self, event_type, actor_id, intent_id, object_ref, authority_ref,
               evidence, passed, metadata):
        self.events.append({
            "event_type": event_type,
            "actor_id": actor_id,
            "intent_id": intent_id,
            "passed": passed,
        })


class MockResourceAllocator:
    """Mock resource allocator for budget checks."""
    def __init__(self):
        self.budgets = {}  # intent_id -> { resource_type: limit }

    def set_budget(self, intent_id, rtype, limit):
        if intent_id not in self.budgets:
            self.budgets[intent_id] = {}
        self.budgets[intent_id][rtype] = limit

    def get_usage(self, intent_id, rtype):
        # Simple: total usage is 0, so remaining = limit
        from dataclasses import dataclass
        @dataclass
        class Usage:
            remaining: float
        limit = self.budgets.get(intent_id, {}).get(rtype, 0)
        return Usage(remaining=limit)


def test_basic_node_lifecycle():
    """Create a node, start, complete, check events."""
    coord = WorkGraphCoordinator()
    node = coord.add_node(label="Node A")
    assert node.status == "pending"

    # Direct start from pending should fail because not ready
    with pytest.raises(InvalidStatusTransitionError):
        coord.start(node.node_id)

    # Manually set dependencies met -> no dependencies, so promote to ready
    coord._promote_to_ready(node.node_id)
    node = coord.get_node(node.node_id)
    assert node.status == "ready"

    # Start without grant_id is allowed (no required capabilities)
    node = coord.start(node.node_id, reason="begin work")
    assert node.status == "running"

    # Complete
    node = coord.complete(node.node_id, reason="done")
    assert node.status == "completed"

    events = coord.events(node.node_id)
    assert len(events) == 4  # created, promoted to ready, started, completed


def test_dependency_chain():
    """Three nodes: C depends on B depends on A. A must complete before B can start."""
    coord = WorkGraphCoordinator()
    a = coord.add_node(label="A")
    b = coord.add_node(label="B", dependencies=[a.node_id])
    c = coord.add_node(label="C", dependencies=[b.node_id])

    # Nothing ready yet
    assert coord.get_next_ready_node() is None

    # Promote A (no deps) -> ready
    promoted = coord.check_and_promote()
    assert a.node_id in promoted
    assert coord.get_node(a.node_id).status == "ready"

    # Start A
    coord.start(a.node_id)
    assert coord.get_node(a.node_id).status == "running"

    # B still pending because A not completed
    assert coord.get_node(b.node_id).status == "pending"

    # Complete A
    coord.complete(a.node_id)
    assert coord.get_node(a.node_id).status == "completed"

    # B should now be ready
    promoted = coord.check_and_promote()
    assert b.node_id in promoted
    assert coord.get_node(b.node_id).status == "ready"

    # Complete C's dependency B -> B must complete before C is ready
    coord.start(b.node_id)
    coord.complete(b.node_id)
    promoted = coord.check_and_promote()
    assert c.node_id in promoted
    assert coord.get_node(c.node_id).status == "ready"


def test_pause_resume():
    """Test pausing and resuming a running node."""
    coord = WorkGraphCoordinator()
    node = coord.add_node(label="Pauser")
    coord._promote_to_ready(node.node_id)
    coord.start(node.node_id)

    paused = coord.pause(node.node_id)
    assert paused.status == "paused"

    # Resume
    resumed = coord.resume(node.node_id)
    assert resumed.status == "running"

    coord.complete(node.node_id)
    assert coord.get_node(node.node_id).status == "completed"


def test_cancel_from_ready():
    """Cancel a node that is ready."""
    coord = WorkGraphCoordinator()
    node = coord.add_node(label="CancelMe")
    coord._promote_to_ready(node.node_id)
    cancelled = coord.cancel(node.node_id)
    assert cancelled.status == "cancelled"

    # Cannot start a cancelled node
    with pytest.raises(InvalidStatusTransitionError):
        coord.start(node.node_id)


def test_denial_on_missing_authority():
    """Node with required capabilities must have grant_id to start."""
    coord = WorkGraphCoordinator()
    node = coord.add_node(
        label="SecureNode",
        required_capabilities=["exec:shell"],
    )
    coord._promote_to_ready(node.node_id)

    # Start without grant_id should fail
    with pytest.raises(AuthorizationDeniedError):
        coord.start(node.node_id)

    # Start with grant_id should succeed
    node = coord.start(node.node_id, grant_id="urn:capability:exec-shell")
    assert node.status == "running"


def test_resource_budget_shortfall():
    """Node with resource budget in metadata checks allocator."""
    mock_allocator = MockResourceAllocator()
    coord = WorkGraphCoordinator(resource_allocator=mock_allocator)

    node = coord.add_node(
        label="ResourceHeavy",
        metadata={"resource_budget": {"money_credits": 100}},
        intent_ref="intent:budget-test",
    )
    # Set budget to 50, which is less than 100
    mock_allocator.set_budget("intent:budget-test", "money_credits", 50)

    coord._promote_to_ready(node.node_id)
    with pytest.raises(ResourceShortfallError):
        coord.start(node.node_id)

    # Increase budget to 150
    mock_allocator.set_budget("intent:budget-test", "money_credits", 150)
    node = coord.start(node.node_id)  # now should pass
    assert node.status == "running"


def test_serialization_roundtrip():
    """Graph can be serialized to dict and reloaded, preserving state."""
    orig = WorkGraphCoordinator()
    a = orig.add_node(label="A")
    orig._promote_to_ready(a.node_id)
    orig.start(a.node_id)
    orig.complete(a.node_id)

    data = orig.to_dict()
    restored = WorkGraphCoordinator.from_dict(data)
    nodes = restored.list_nodes()
    assert len(nodes) == 1
    assert nodes[0].node_id == a.node_id
    assert nodes[0].status == "completed"
    events = restored.events(a.node_id)
    assert len(events) > 0


def test_causal_ledger_integration():
    """Events are propagated to an injected causal ledger."""
    ledger = MockCausalLedger()
    coord = WorkGraphCoordinator(causal_ledger=ledger)
    node = coord.add_node(label="LedgerTest")
    coord._promote_to_ready(node.node_id)
    coord.start(node.node_id)
    coord.complete(node.node_id)

    # Should be at least 3 ledger events (created, started, completed)
    assert len(ledger.events) >= 3
    event_types = [e["event_type"] for e in ledger.events]
    assert "work_graph.running" in event_types
    assert "work_graph.completed" in event_types


def test_edge_case_cancel_dependent():
    """Cancelling a node that other nodes depend on should keep them pending."""
    coord = WorkGraphCoordinator()
    a = coord.add_node(label="A")
    b = coord.add_node(label="B", dependencies=[a.node_id])
    coord._promote_to_ready(a.node_id)  # A -> ready

    # Cancel A before it completes
    coord.cancel(a.node_id)
    assert coord.get_node(a.node_id).status == "cancelled"

    # B should still be pending because its dependency A is not completed
    b_node = coord.get_node(b.node_id)
    assert b_node.status == "pending"
    assert coord.check_and_promote() == []
    assert coord.get_next_ready_node() is None
