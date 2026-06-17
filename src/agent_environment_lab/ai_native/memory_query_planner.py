"""
MemoryQueryPlanner: query memory by intent, capability, object ref, causal chain, and trust zone.

Provides a planner that constructs and executes queries against the causal ledger,
capability graph, and causal memory graph. Supports filtering by intent, capability,
object reference, causal chain (event type sequences), and trust zone (authority ref).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.capability_graph import CapabilityGraph
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    MemoryNode,
    MemoryEdge,
    NodeType,
    EdgeType,
    Provenance,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MemoryQueryPlannerError(Exception):
    """Base exception for memory query planner errors."""
    pass


class InvalidQueryError(MemoryQueryPlannerError):
    """Raised when a query is invalid."""
    pass


class QueryExecutionError(MemoryQueryPlannerError):
    """Raised when query execution fails."""
    pass


# ---------------------------------------------------------------------------
# Query dimensions
# ---------------------------------------------------------------------------


class QueryDimension(str, Enum):
    """Dimensions along which memory can be queried."""
    INTENT = "intent"
    CAPABILITY = "capability"
    OBJECT_REF = "object_ref"
    CAUSAL_CHAIN = "causal_chain"
    TRUST_ZONE = "trust_zone"


# ---------------------------------------------------------------------------
# Query filters
# ---------------------------------------------------------------------------


@dataclass
class IntentFilter:
    """Filter by intent ID."""
    intent_id: str


@dataclass
class CapabilityFilter:
    """Filter by capability ID or action type."""
    capability_id: Optional[str] = None
    action_type: Optional[str] = None


@dataclass
class ObjectRefFilter:
    """Filter by object reference."""
    object_ref: str


@dataclass
class CausalChainFilter:
    """Filter by causal chain (sequence of event types)."""
    event_types: Tuple[str, ...]
    max_depth: int = 10


@dataclass
class TrustZoneFilter:
    """Filter by trust zone (authority ref)."""
    authority_ref: str


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


@dataclass
class MemoryQuery:
    """A query against memory stores."""
    query_id: str
    dimensions: Tuple[QueryDimension, ...]
    intent_filter: Optional[IntentFilter] = None
    capability_filter: Optional[CapabilityFilter] = None
    object_ref_filter: Optional[ObjectRefFilter] = None
    causal_chain_filter: Optional[CausalChainFilter] = None
    trust_zone_filter: Optional[TrustZoneFilter] = None
    limit: int = 100
    offset: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Query result
# ---------------------------------------------------------------------------


@dataclass
class QueryResult:
    """Result of a memory query."""
    query_id: str
    events: List[CausalEvent] = field(default_factory=list)
    memory_nodes: List[MemoryNode] = field(default_factory=list)
    memory_edges: List[MemoryEdge] = field(default_factory=list)
    total_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# MemoryQueryPlanner
# ---------------------------------------------------------------------------


class MemoryQueryPlanner:
    """
    Query memory by intent, capability, object ref, causal chain, and trust zone.

    Composes queries across the causal ledger, capability graph, and causal memory graph.
    Supports filtering by multiple dimensions simultaneously.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        capability_graph: CapabilityGraph,
        memory_graph: CausalMemoryGraph,
    ) -> None:
        self._ledger = ledger
        self._capability_graph = capability_graph
        self._memory_graph = memory_graph

    # -----------------------------------------------------------------------
    # Query construction
    # -----------------------------------------------------------------------

    def create_query(
        self,
        dimensions: List[QueryDimension],
        intent_filter: Optional[IntentFilter] = None,
        capability_filter: Optional[CapabilityFilter] = None,
        object_ref_filter: Optional[ObjectRefFilter] = None,
        causal_chain_filter: Optional[CausalChainFilter] = None,
        trust_zone_filter: Optional[TrustZoneFilter] = None,
        limit: int = 100,
        offset: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryQuery:
        """Create a new memory query.

        Args:
            dimensions: List of query dimensions to include.
            intent_filter: Optional filter by intent ID.
            capability_filter: Optional filter by capability ID or action type.
            object_ref_filter: Optional filter by object reference.
            causal_chain_filter: Optional filter by causal chain (event type sequence).
            trust_zone_filter: Optional filter by trust zone (authority ref).
            limit: Maximum number of results to return.
            offset: Number of results to skip.
            metadata: Optional metadata dict.

        Returns:
            A new MemoryQuery instance.

        Raises:
            InvalidQueryError: If no dimensions are specified or if filters are invalid.
        """
        if not dimensions:
            raise InvalidQueryError("At least one query dimension must be specified")
        if limit < 0:
            raise InvalidQueryError("limit must be non-negative")
        if offset < 0:
            raise InvalidQueryError("offset must be non-negative")

        # Validate that at least one filter is provided
        if not any([
            intent_filter,
            capability_filter,
            object_ref_filter,
            causal_chain_filter,
            trust_zone_filter,
        ]):
            raise InvalidQueryError("At least one filter must be provided")

        query_id = _generate_id()
        return MemoryQuery(
            query_id=query_id,
            dimensions=tuple(dimensions),
            intent_filter=intent_filter,
            capability_filter=capability_filter,
            object_ref_filter=object_ref_filter,
            causal_chain_filter=causal_chain_filter,
            trust_zone_filter=trust_zone_filter,
            limit=limit,
            offset=offset,
            metadata=metadata or {},
        )

    # -----------------------------------------------------------------------
    # Query execution
    # -----------------------------------------------------------------------

    def execute(self, query: MemoryQuery) -> QueryResult:
        """Execute a memory query across all configured stores.

        Args:
            query: The MemoryQuery to execute.

        Returns:
            A QueryResult containing matching events, memory nodes, and edges.

        Raises:
            QueryExecutionError: If query execution fails.
        """
        try:
            # Collect results from each dimension
            events: List[CausalEvent] = []
            memory_nodes: List[MemoryNode] = []
            memory_edges: List[MemoryEdge] = []

            for dimension in query.dimensions:
                if dimension == QueryDimension.INTENT:
                    dim_events, dim_nodes, dim_edges = self._query_by_intent(query)
                    events.extend(dim_events)
                    memory_nodes.extend(dim_nodes)
                    memory_edges.extend(dim_edges)
                elif dimension == QueryDimension.CAPABILITY:
                    dim_events, dim_nodes, dim_edges = self._query_by_capability(query)
                    events.extend(dim_events)
                    memory_nodes.extend(dim_nodes)
                    memory_edges.extend(dim_edges)
                elif dimension == QueryDimension.OBJECT_REF:
                    dim_events, dim_nodes, dim_edges = self._query_by_object_ref(query)
                    events.extend(dim_events)
                    memory_nodes.extend(dim_nodes)
                    memory_edges.extend(dim_edges)
                elif dimension == QueryDimension.CAUSAL_CHAIN:
                    dim_events, dim_nodes, dim_edges = self._query_by_causal_chain(query)
                    events.extend(dim_events)
                    memory_nodes.extend(dim_nodes)
                    memory_edges.extend(dim_edges)
                elif dimension == QueryDimension.TRUST_ZONE:
                    dim_events, dim_nodes, dim_edges = self._query_by_trust_zone(query)
                    events.extend(dim_events)
                    memory_nodes.extend(dim_nodes)
                    memory_edges.extend(dim_edges)

            # Deduplicate by event_id, node_id, edge_id
            seen_events: Set[str] = set()
            unique_events: List[CausalEvent] = []
            for ev in events:
                if ev.event_id not in seen_events:
                    seen_events.add(ev.event_id)
                    unique_events.append(ev)

            seen_nodes: Set[str] = set()
            unique_nodes: List[MemoryNode] = []
            for node in memory_nodes:
                if node.node_id not in seen_nodes:
                    seen_nodes.add(node.node_id)
                    unique_nodes.append(node)

            seen_edges: Set[str] = set()
            unique_edges: List[MemoryEdge] = []
            for edge in memory_edges:
                if edge.edge_id not in seen_edges:
                    seen_edges.add(edge.edge_id)
                    unique_edges.append(edge)

            # Apply limit and offset
            total_count = len(unique_events) + len(unique_nodes) + len(unique_edges)
            if query.offset > 0:
                unique_events = unique_events[query.offset:]
                unique_nodes = unique_nodes[query.offset:]
                unique_edges = unique_edges[query.offset:]
            if query.limit > 0:
                unique_events = unique_events[:query.limit]
                unique_nodes = unique_nodes[:query.limit]
                unique_edges = unique_edges[:query.limit]

            return QueryResult(
                query_id=query.query_id,
                events=unique_events,
                memory_nodes=unique_nodes,
                memory_edges=unique_edges,
                total_count=total_count,
                metadata={
                    "dimensions": [d.value for d in query.dimensions],
                    "limit": query.limit,
                    "offset": query.offset,
                },
            )
        except Exception as e:
            raise QueryExecutionError(f"Query execution failed: {e}") from e

    # -----------------------------------------------------------------------
    # Dimension-specific query methods
    # -----------------------------------------------------------------------

    def _query_by_intent(
        self, query: MemoryQuery
    ) -> Tuple[List[CausalEvent], List[MemoryNode], List[MemoryEdge]]:
        """Query by intent ID."""
        if query.intent_filter is None:
            return [], [], []

        intent_id = query.intent_filter.intent_id

        # Query causal ledger
        events = self._ledger.events_for_intent(intent_id)

        # Query memory graph for nodes with matching provenance
        nodes: List[MemoryNode] = []
        edges: List[MemoryEdge] = []
        for node in self._memory_graph.list_nodes():
            if node.provenance.event_id in [ev.event_id for ev in events]:
                nodes.append(node)
                edges.extend(self._memory_graph.edges_from(node.node_id))
                edges.extend(self._memory_graph.edges_to(node.node_id))

        return events, nodes, edges

    def _query_by_capability(
        self, query: MemoryQuery
    ) -> Tuple[List[CausalEvent], List[MemoryNode], List[MemoryEdge]]:
        """Query by capability ID or action type."""
        if query.capability_filter is None:
            return [], [], []

        cap_filter = query.capability_filter

        # Query causal ledger by event_type (action type) if provided
        events: List[CausalEvent] = []
        if cap_filter.action_type is not None:
            events = self._ledger.list(event_type=cap_filter.action_type)

        # Query capability graph for nodes related to the capability
        nodes: List[MemoryNode] = []
        edges: List[MemoryEdge] = []
        if cap_filter.capability_id is not None:
            # Find nodes in memory graph that reference this capability
            for node in self._memory_graph.list_nodes():
                content = node.content
                if isinstance(content, dict):
                    if content.get("capability_id") == cap_filter.capability_id:
                        nodes.append(node)
                        edges.extend(self._memory_graph.edges_from(node.node_id))
                        edges.extend(self._memory_graph.edges_to(node.node_id))

        return events, nodes, edges

    def _query_by_object_ref(
        self, query: MemoryQuery
    ) -> Tuple[List[CausalEvent], List[MemoryNode], List[MemoryEdge]]:
        """Query by object reference."""
        if query.object_ref_filter is None:
            return [], [], []

        object_ref = query.object_ref_filter.object_ref

        # Query causal ledger
        events = self._ledger.events_for_object(object_ref)

        # Query memory graph for nodes with matching provenance or content
        nodes: List[MemoryNode] = []
        edges: List[MemoryEdge] = []
        for node in self._memory_graph.list_nodes():
            content = node.content
            if isinstance(content, dict):
                if content.get("object_ref") == object_ref:
                    nodes.append(node)
                    edges.extend(self._memory_graph.edges_from(node.node_id))
                    edges.extend(self._memory_graph.edges_to(node.node_id))

        return events, nodes, edges

    def _query_by_causal_chain(
        self, query: MemoryQuery
    ) -> Tuple[List[CausalEvent], List[MemoryNode], List[MemoryEdge]]:
        """Query by causal chain (sequence of event types)."""
        if query.causal_chain_filter is None:
            return [], [], []

        chain_filter = query.causal_chain_filter
        event_types = chain_filter.event_types
        max_depth = chain_filter.max_depth

        if not event_types:
            return [], [], []

        # Get all events from ledger
        all_events = self._ledger.replay()

        # Find sequences of events matching the chain
        matching_events: List[CausalEvent] = []
        for i in range(len(all_events)):
            if i + len(event_types) > len(all_events):
                break
            match = True
            for j, et in enumerate(event_types):
                if all_events[i + j].event_type != et:
                    match = False
                    break
            if match:
                matching_events.extend(all_events[i:i + len(event_types)])
                if len(matching_events) >= max_depth * len(event_types):
                    break

        # Query memory graph for nodes with matching provenance
        nodes: List[MemoryNode] = []
        edges: List[MemoryEdge] = []
        matching_event_ids = {ev.event_id for ev in matching_events}
        for node in self._memory_graph.list_nodes():
            if node.provenance.event_id in matching_event_ids:
                nodes.append(node)
                edges.extend(self._memory_graph.edges_from(node.node_id))
                edges.extend(self._memory_graph.edges_to(node.node_id))

        return matching_events, nodes, edges

    def _query_by_trust_zone(
        self, query: MemoryQuery
    ) -> Tuple[List[CausalEvent], List[MemoryNode], List[MemoryEdge]]:
        """Query by trust zone (authority ref)."""
        if query.trust_zone_filter is None:
            return [], [], []

        authority_ref = query.trust_zone_filter.authority_ref

        # Query causal ledger by authority_ref (not directly supported, so filter in memory)
        all_events = self._ledger.replay()
        events = [ev for ev in all_events if ev.authority_ref == authority_ref]

        # Query memory graph for nodes with matching provenance
        nodes: List[MemoryNode] = []
        edges: List[MemoryEdge] = []
        for node in self._memory_graph.list_nodes():
            if node.provenance.authority_ref == authority_ref:
                nodes.append(node)
                edges.extend(self._memory_graph.edges_from(node.node_id))
                edges.extend(self._memory_graph.edges_to(node.node_id))

        return events, nodes, edges

    # -----------------------------------------------------------------------
    # Convenience methods
    # -----------------------------------------------------------------------

    def query_by_intent(
        self,
        intent_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> QueryResult:
        """Convenience method to query by intent ID only."""
        query = self.create_query(
            dimensions=[QueryDimension.INTENT],
            intent_filter=IntentFilter(intent_id=intent_id),
            limit=limit,
            offset=offset,
        )
        return self.execute(query)

    def query_by_capability(
        self,
        capability_id: Optional[str] = None,
        action_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> QueryResult:
        """Convenience method to query by capability or action type only."""
        query = self.create_query(
            dimensions=[QueryDimension.CAPABILITY],
            capability_filter=CapabilityFilter(
                capability_id=capability_id,
                action_type=action_type,
            ),
            limit=limit,
            offset=offset,
        )
        return self.execute(query)

    def query_by_object_ref(
        self,
        object_ref: str,
        limit: int = 100,
        offset: int = 0,
    ) -> QueryResult:
        """Convenience method to query by object reference only."""
        query = self.create_query(
            dimensions=[QueryDimension.OBJECT_REF],
            object_ref_filter=ObjectRefFilter(object_ref=object_ref),
            limit=limit,
            offset=offset,
        )
        return self.execute(query)

    def query_by_causal_chain(
        self,
        event_types: List[str],
        max_depth: int = 10,
        limit: int = 100,
        offset: int = 0,
    ) -> QueryResult:
        """Convenience method to query by causal chain only."""
        query = self.create_query(
            dimensions=[QueryDimension.CAUSAL_CHAIN],
            causal_chain_filter=CausalChainFilter(
                event_types=tuple(event_types),
                max_depth=max_depth,
            ),
            limit=limit,
            offset=offset,
        )
        return self.execute(query)

    def query_by_trust_zone(
        self,
        authority_ref: str,
        limit: int = 100,
        offset: int = 0,
    ) -> QueryResult:
        """Convenience method to query by trust zone only."""
        query = self.create_query(
            dimensions=[QueryDimension.TRUST_ZONE],
            trust_zone_filter=TrustZoneFilter(authority_ref=authority_ref),
            limit=limit,
            offset=offset,
        )
        return self.execute(query)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_id() -> str:
    return str(uuid.uuid4())
