"""
Tests for MemoryQueryPlanner.

Exercises query by intent, capability, object ref, causal chain, and trust zone.
Tests success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pytest

from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.capability_graph import (
    CapabilityGraph,
    CapabilityNode,
    CapabilityEdge,
)
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    MemoryNode,
    MemoryEdge,
    NodeType,
    EdgeType,
    Provenance,
)
from agent_environment_lab.ai_native.memory_query_planner import (
    MemoryQueryPlanner,
    MemoryQuery,
    QueryResult,
    QueryDimension,
    IntentFilter,
    CapabilityFilter,
    ObjectRefFilter,
    CausalChainFilter,
    TrustZoneFilter,
    InvalidQueryError,
    QueryExecutionError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def ledger(db_path: str) -> CausalLedger:
    """Create a CausalLedger with some test events."""
    ledger = CausalLedger(db_path)

    # Add test events
    ledger.append(
        event_type="instrument:run",
        actor_id="agent_alpha",
        intent_id="intent_001",
        object_ref="ai://instrument/forge_v1",
        authority_ref="ai://principal/admin",
        evidence={"result": "success"},
        before_state={},
        after_state={"status": "completed"},
        verifier="verifier_01",
        passed=True,
        metadata={"correlation_id": "corr_001"},
    )
    ledger.append(
        event_type="instrument:run",
        actor_id="agent_beta",
        intent_id="intent_002",
        object_ref="ai://instrument/scan_v1",
        authority_ref="ai://principal/operator",
        evidence={"result": "failure"},
        before_state={},
        after_state={"status": "failed"},
        verifier="verifier_01",
        passed=False,
        metadata={"correlation_id": "corr_002"},
    )
    ledger.append(
        event_type="capability:grant",
        actor_id="agent_alpha",
        intent_id="intent_001",
        object_ref="ai://capability/cap_001",
        authority_ref="ai://principal/admin",
        evidence={"granted_to": "agent_alpha"},
        before_state={},
        after_state={"capability": "active"},
        verifier="verifier_02",
        passed=True,
        metadata={"correlation_id": "corr_003"},
    )
    ledger.append(
        event_type="contract:complete",
        actor_id="agent_gamma",
        intent_id="intent_003",
        object_ref="ai://contract/contract_001",
        authority_ref="ai://principal/admin",
        evidence={"outcome": "success"},
        before_state={"status": "active"},
        after_state={"status": "completed"},
        verifier="verifier_03",
        passed=True,
        metadata={"correlation_id": "corr_004"},
    )
    return ledger


@pytest.fixture
def capability_graph() -> CapabilityGraph:
    """Create a CapabilityGraph with some test nodes and edges."""
    graph = CapabilityGraph(":memory:")

    # Add nodes
    graph.add_node(CapabilityNode(
        node_id="cap_001",
        label="forge capability",
        node_type="capability",
        metadata="{}",
    ))
    graph.add_node(CapabilityNode(
        node_id="inst_001",
        label="forge instrument",
        node_type="instrument",
        metadata="{}",
    ))
    graph.add_node(CapabilityNode(
        node_id="agent_alpha",
        label="Agent Alpha",
        node_type="agent",
        metadata="{}",
    ))

    # Add edges
    graph.add_edge(CapabilityEdge(
        source_id="agent_alpha",
        target_id="cap_001",
        edge_type="uses",
        weight=1.0,
    ))
    graph.add_edge(CapabilityEdge(
        source_id="cap_001",
        target_id="inst_001",
        edge_type="created_by",
        weight=1.0,
    ))
    return graph


@pytest.fixture
def memory_graph() -> CausalMemoryGraph:
    """Create a CausalMemoryGraph with some test nodes and edges."""
    graph = CausalMemoryGraph()

    # Add nodes
    node1 = graph.add_node(
        node_type=NodeType.OBSERVATION,
        label="forge run success",
        content={"result": "success", "intent_id": "intent_001"},
        provenance=Provenance(
            source="causal_ledger",
            event_id="evt_001",
            actor_id="agent_alpha",
            authority_ref="ai://principal/admin",
        ),
        confidence=0.95,
        node_id="node_001",
    )
    node2 = graph.add_node(
        node_type=NodeType.FAILURE,
        label="scan run failure",
        content={"result": "failure", "intent_id": "intent_002"},
        provenance=Provenance(
            source="causal_ledger",
            event_id="evt_002",
            actor_id="agent_beta",
            authority_ref="ai://principal/operator",
        ),
        confidence=0.8,
        node_id="node_002",
    )
    node3 = graph.add_node(
        node_type=NodeType.OUTCOME,
        label="contract completed",
        content={"outcome": "success", "intent_id": "intent_003"},
        provenance=Provenance(
            source="causal_ledger",
            event_id="evt_004",
            actor_id="agent_gamma",
            authority_ref="ai://principal/admin",
        ),
        confidence=1.0,
        node_id="node_003",
    )

    # Add edges
    graph.add_edge(
        source_id="node_001",
        target_id="node_002",
        edge_type=EdgeType.CONTRADICTS,
        provenance=Provenance(
            source="inference",
            event_id="evt_003",
            actor_id="system",
            authority_ref="ai://principal/system",
        ),
        weight=0.5,
        edge_id="edge_001",
    )
    graph.add_edge(
        source_id="node_001",
        target_id="node_003",
        edge_type=EdgeType.SUPPORTS,
        provenance=Provenance(
            source="inference",
            event_id="evt_005",
            actor_id="system",
            authority_ref="ai://principal/system",
        ),
        weight=0.9,
        edge_id="edge_002",
    )
    return graph


@pytest.fixture
def planner(
    ledger: CausalLedger,
    capability_graph: CapabilityGraph,
    memory_graph: CausalMemoryGraph,
) -> MemoryQueryPlanner:
    """Create a MemoryQueryPlanner with test stores."""
    return MemoryQueryPlanner(
        ledger=ledger,
        capability_graph=capability_graph,
        memory_graph=memory_graph,
    )


# ---------------------------------------------------------------------------
# Tests: Query creation
# ---------------------------------------------------------------------------


class TestQueryCreation:
    """Tests for MemoryQueryPlanner.create_query."""

    def test_create_query_minimal(self, planner: MemoryQueryPlanner) -> None:
        """Test creating a query with minimal required parameters."""
        query = planner.create_query(
            dimensions=[QueryDimension.INTENT],
            intent_filter=IntentFilter(intent_id="intent_001"),
        )
        assert query.query_id
        assert query.dimensions == (QueryDimension.INTENT,)
        assert query.intent_filter is not None
        assert query.intent_filter.intent_id == "intent_001"
        assert query.limit == 100
        assert query.offset == 0

    def test_create_query_all_dimensions(self, planner: MemoryQueryPlanner) -> None:
        """Test creating a query with all dimensions and filters."""
        query = planner.create_query(
            dimensions=[
                QueryDimension.INTENT,
                QueryDimension.CAPABILITY,
                QueryDimension.OBJECT_REF,
                QueryDimension.CAUSAL_CHAIN,
                QueryDimension.TRUST_ZONE,
            ],
            intent_filter=IntentFilter(intent_id="intent_001"),
            capability_filter=CapabilityFilter(capability_id="cap_001"),
            object_ref_filter=ObjectRefFilter(object_ref="ai://instrument/forge_v1"),
            causal_chain_filter=CausalChainFilter(
                event_types=("instrument:run", "capability:grant"),
                max_depth=5,
            ),
            trust_zone_filter=TrustZoneFilter(authority_ref="ai://principal/admin"),
            limit=50,
            offset=10,
            metadata={"source": "test"},
        )
        assert query.query_id
        assert len(query.dimensions) == 5
        assert query.limit == 50
        assert query.offset == 10
        assert query.metadata == {"source": "test"}

    def test_create_query_no_dimensions_raises(self, planner: MemoryQueryPlanner) -> None:
        """Test that creating a query with no dimensions raises InvalidQueryError."""
        with pytest.raises(InvalidQueryError, match="At least one query dimension"):
            planner.create_query(
                dimensions=[],
                intent_filter=IntentFilter(intent_id="intent_001"),
            )

    def test_create_query_no_filters_raises(self, planner: MemoryQueryPlanner) -> None:
        """Test that creating a query with no filters raises InvalidQueryError."""
        with pytest.raises(InvalidQueryError, match="At least one filter"):
            planner.create_query(
                dimensions=[QueryDimension.INTENT],
            )

    def test_create_query_negative_limit_raises(self, planner: MemoryQueryPlanner) -> None:
        """Test that creating a query with negative limit raises InvalidQueryError."""
        with pytest.raises(InvalidQueryError, match="limit must be non-negative"):
            planner.create_query(
                dimensions=[QueryDimension.INTENT],
                intent_filter=IntentFilter(intent_id="intent_001"),
                limit=-1,
            )

    def test_create_query_negative_offset_raises(self, planner: MemoryQueryPlanner) -> None:
        """Test that creating a query with negative offset raises InvalidQueryError."""
        with pytest.raises(InvalidQueryError, match="offset must be non-negative"):
            planner.create_query(
                dimensions=[QueryDimension.INTENT],
                intent_filter=IntentFilter(intent_id="intent_001"),
                offset=-1,
            )


# ---------------------------------------------------------------------------
# Tests: Query execution
# ---------------------------------------------------------------------------


class TestQueryExecution:
    """Tests for MemoryQueryPlanner.execute."""

    def test_query_by_intent(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by intent ID."""
        result = planner.query_by_intent(intent_id="intent_001")
        assert result.query_id
        assert len(result.events) == 2  # two events for intent_001
        assert result.total_count >= 2
        # Check that events are for the correct intent
        for ev in result.events:
            assert ev.intent_id == "intent_001"

    def test_query_by_intent_no_results(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by intent ID that has no events."""
        result = planner.query_by_intent(intent_id="intent_nonexistent")
        assert result.query_id
        assert len(result.events) == 0
        assert result.total_count == 0

    def test_query_by_capability_action_type(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by capability action type."""
        result = planner.query_by_capability(action_type="instrument:run")
        assert result.query_id
        assert len(result.events) == 2  # two instrument:run events
        for ev in result.events:
            assert ev.event_type == "instrument:run"

    def test_query_by_capability_id(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by capability ID (via memory graph)."""
        # Add a memory node that references the capability
        planner._memory_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="capability usage",
            content={"capability_id": "cap_001", "result": "success"},
            provenance=Provenance(
                source="causal_ledger",
                event_id="evt_cap_001",
                actor_id="agent_alpha",
                authority_ref="ai://principal/admin",
            ),
            confidence=0.9,
            node_id="node_cap_001",
        )
        result = planner.query_by_capability(capability_id="cap_001")
        assert result.query_id
        assert len(result.memory_nodes) >= 1
        assert any(n.node_id == "node_cap_001" for n in result.memory_nodes)

    def test_query_by_object_ref(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by object reference."""
        result = planner.query_by_object_ref(object_ref="ai://instrument/forge_v1")
        assert result.query_id
        assert len(result.events) == 1
        assert result.events[0].object_ref == "ai://instrument/forge_v1"

    def test_query_by_object_ref_no_results(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by object reference that has no events."""
        result = planner.query_by_object_ref(object_ref="ai://instrument/nonexistent")
        assert result.query_id
        assert len(result.events) == 0

    def test_query_by_causal_chain(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by causal chain (sequence of event types)."""
        result = planner.query_by_causal_chain(
            event_types=["instrument:run", "capability:grant"],
            max_depth=10,
        )
        assert result.query_id
        # Should find at least the two events in sequence
        assert len(result.events) >= 2

    def test_query_by_causal_chain_no_match(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by causal chain that does not exist."""
        result = planner.query_by_causal_chain(
            event_types=["nonexistent:type"],
            max_depth=10,
        )
        assert result.query_id
        assert len(result.events) == 0

    def test_query_by_trust_zone(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by trust zone (authority ref)."""
        result = planner.query_by_trust_zone(authority_ref="ai://principal/admin")
        assert result.query_id
        # Should find events with authority_ref = ai://principal/admin
        assert len(result.events) >= 1
        for ev in result.events:
            assert ev.authority_ref == "ai://principal/admin"

    def test_query_by_trust_zone_no_results(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by trust zone that has no events."""
        result = planner.query_by_trust_zone(authority_ref="ai://principal/unknown")
        assert result.query_id
        assert len(result.events) == 0

    def test_query_multiple_dimensions(self, planner: MemoryQueryPlanner) -> None:
        """Test querying with multiple dimensions simultaneously."""
        query = planner.create_query(
            dimensions=[QueryDimension.INTENT, QueryDimension.TRUST_ZONE],
            intent_filter=IntentFilter(intent_id="intent_001"),
            trust_zone_filter=TrustZoneFilter(authority_ref="ai://principal/admin"),
        )
        result = planner.execute(query)
        assert result.query_id
        # Should find events matching both filters
        assert len(result.events) >= 1
        for ev in result.events:
            assert ev.intent_id == "intent_001"
            assert ev.authority_ref == "ai://principal/admin"

    def test_query_with_limit(self, planner: MemoryQueryPlanner) -> None:
        """Test query with limit parameter."""
        query = planner.create_query(
            dimensions=[QueryDimension.INTENT],
            intent_filter=IntentFilter(intent_id="intent_001"),
            limit=1,
        )
        result = planner.execute(query)
        assert result.query_id
        assert len(result.events) <= 1

    def test_query_with_offset(self, planner: MemoryQueryPlanner) -> None:
        """Test query with offset parameter."""
        # First, get all events for intent_001
        all_result = planner.query_by_intent(intent_id="intent_001")
        total = len(all_result.events)
        if total > 1:
            # Query with offset
            query = planner.create_query(
                dimensions=[QueryDimension.INTENT],
                intent_filter=IntentFilter(intent_id="intent_001"),
                offset=1,
            )
            result = planner.execute(query)
            assert result.query_id
            assert len(result.events) <= total - 1


# ---------------------------------------------------------------------------
# Tests: Edge cases and failure modes
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases and failure modes."""

    def test_query_empty_ledger(self, db_path: str) -> None:
        """Test querying against an empty ledger."""
        empty_ledger = CausalLedger(db_path)
        graph = CapabilityGraph(":memory:")
        mem_graph = CausalMemoryGraph()
        planner = MemoryQueryPlanner(
            ledger=empty_ledger,
            capability_graph=graph,
            memory_graph=mem_graph,
        )
        result = planner.query_by_intent(intent_id="intent_001")
        assert result.query_id
        assert len(result.events) == 0
        assert result.total_count == 0

    def test_query_empty_memory_graph(self, planner: MemoryQueryPlanner) -> None:
        """Test querying when memory graph is empty (no nodes)."""
        # Create a planner with an empty memory graph
        empty_mem_graph = CausalMemoryGraph()
        planner_with_empty_mem = MemoryQueryPlanner(
            ledger=planner._ledger,
            capability_graph=planner._capability_graph,
            memory_graph=empty_mem_graph,
        )
        result = planner_with_empty_mem.query_by_intent(intent_id="intent_001")
        assert result.query_id
        assert len(result.events) >= 1  # events still found from ledger
        assert len(result.memory_nodes) == 0  # no memory nodes

    def test_query_with_invalid_dimension(self, planner: MemoryQueryPlanner) -> None:
        """Test that querying with an invalid dimension raises an error."""
        query = planner.create_query(
            dimensions=[QueryDimension.INTENT],
            intent_filter=IntentFilter(intent_id="intent_001"),
        )
        # Modify the query to have an invalid dimension (simulate corruption)
        query.dimensions = ("invalid_dimension",)  # type: ignore
        with pytest.raises(QueryExecutionError):
            planner.execute(query)

    def test_query_result_serialization(self, planner: MemoryQueryPlanner) -> None:
        """Test that QueryResult can be serialized to dict and back."""
        result = planner.query_by_intent(intent_id="intent_001")
        # Convert to dict (JSON-compatible)
        result_dict = {
            "query_id": result.query_id,
            "events": [
                {
                    "event_id": ev.event_id,
                    "event_type": ev.event_type,
                    "actor_id": ev.actor_id,
                    "intent_id": ev.intent_id,
                    "object_ref": ev.object_ref,
                    "authority_ref": ev.authority_ref,
                    "evidence": ev.evidence,
                    "before_state": ev.before_state,
                    "after_state": ev.after_state,
                    "verifier": ev.verifier,
                    "passed": ev.passed,
                    "created_at": ev.created_at,
                    "metadata": ev.metadata,
                }
                for ev in result.events
            ],
            "memory_nodes": [
                {
                    "node_id": n.node_id,
                    "node_type": n.node_type.value,
                    "label": n.label,
                    "content": n.content,
                    "confidence": n.confidence,
                    "created_at": n.created_at,
                    "metadata": n.metadata,
                }
                for n in result.memory_nodes
            ],
            "total_count": result.total_count,
            "metadata": result.metadata,
        }
        # Serialize to JSON and back
        json_str = json.dumps(result_dict, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["query_id"] == result.query_id
        assert loaded["total_count"] == result.total_count
        assert len(loaded["events"]) == len(result.events)
        assert len(loaded["memory_nodes"]) == len(result.memory_nodes)

    def test_query_with_all_filters_none(self, planner: MemoryQueryPlanner) -> None:
        """Test that creating a query with all filters as None raises error."""
        with pytest.raises(InvalidQueryError, match="At least one filter"):
            planner.create_query(
                dimensions=[QueryDimension.INTENT],
            )

    def test_query_by_causal_chain_empty_types(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by causal chain with empty event types list."""
        result = planner.query_by_causal_chain(event_types=[])
        assert result.query_id
        assert len(result.events) == 0

    def test_query_by_capability_no_filters(self, planner: MemoryQueryPlanner) -> None:
        """Test querying by capability with no capability_id or action_type."""
        result = planner.query_by_capability()
        assert result.query_id
        assert len(result.events) == 0
        assert len(result.memory_nodes) == 0

    def test_query_deduplication(self, planner: MemoryQueryPlanner) -> None:
        """Test that duplicate events are deduplicated when querying by multiple dimensions."""
        # Query by intent and trust zone that both match the same events
        query = planner.create_query(
            dimensions=[QueryDimension.INTENT, QueryDimension.TRUST_ZONE],
            intent_filter=IntentFilter(intent_id="intent_001"),
            trust_zone_filter=TrustZoneFilter(authority_ref="ai://principal/admin"),
        )
        result = planner.execute(query)
        # Check that events are unique by event_id
        event_ids = [ev.event_id for ev in result.events]
        assert len(event_ids) == len(set(event_ids))


# ---------------------------------------------------------------------------
# Tests: Authority and policy boundaries
# ---------------------------------------------------------------------------


class TestAuthorityBoundaries:
    """Tests that verify authority and policy boundaries are respected."""

    def test_query_denied_for_empty_authority(self, planner: MemoryQueryPlanner) -> None:
        """Test that querying with empty authority ref returns no results."""
        result = planner.query_by_trust_zone(authority_ref="")
        assert result.query_id
        assert len(result.events) == 0

    def test_query_denied_for_nonexistent_authority(self, planner: MemoryQueryPlanner) -> None:
        """Test that querying with nonexistent authority ref returns no results."""
        result = planner.query_by_trust_zone(authority_ref="ai://principal/nonexistent")
        assert result.query_id
        assert len(result.events) == 0

    def test_query_denied_for_revoked_intent(self, planner: MemoryQueryPlanner) -> None:
        """Test that querying by a revoked intent returns no results (simulated)."""
        # Simulate a revoked intent by querying for an intent that has no events
        result = planner.query_by_intent(intent_id="intent_revoked")
        assert result.query_id
        assert len(result.events) == 0

    def test_query_denied_for_unknown_capability(self, planner: MemoryQueryPlanner) -> None:
        """Test that querying by an unknown capability returns no results."""
        result = planner.query_by_capability(capability_id="cap_unknown")
        assert result.query_id
        assert len(result.memory_nodes) == 0
        assert len(result.events) == 0
