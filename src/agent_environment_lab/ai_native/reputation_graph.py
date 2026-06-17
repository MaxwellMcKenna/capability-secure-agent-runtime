"""
Reputation Graph: graph-based reputation tracking by capability, verifier, domain, and counterparty.

Replaces flat scores with a directed graph where nodes represent agents, capabilities,
verifiers, domains, and counterparties. Edges carry weighted reputation signals.
Supports querying reputation along multiple dimensions and serialization.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# Valid node types in the reputation graph
NODE_TYPES = frozenset({
    "agent",
    "capability",
    "verifier",
    "domain",
    "counterparty",
})

# Valid edge types (reputation signal kinds)
EDGE_TYPES = frozenset({
    "success",
    "failure",
    "endorsement",
    "dispute",
    "verification_pass",
    "verification_fail",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReputationGraphError(Exception):
    """Base exception for reputation graph errors."""
    pass


class InvalidNodeTypeError(ReputationGraphError):
    """Raised when an invalid node type is used."""

    def __init__(self, node_type: str) -> None:
        self.node_type = node_type
        super().__init__(f"Invalid node type: {node_type!r}. Valid types: {sorted(NODE_TYPES)}")


class InvalidEdgeTypeError(ReputationGraphError):
    """Raised when an invalid edge type is used."""

    def __init__(self, edge_type: str) -> None:
        self.edge_type = edge_type
        super().__init__(f"Invalid edge type: {edge_type!r}. Valid types: {sorted(EDGE_TYPES)}")


class NodeNotFoundError(ReputationGraphError):
    """Raised when a node is not found."""

    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        super().__init__(f"Node not found: {node_id!r}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ReputationNode:
    """A node in the reputation graph."""
    node_id: str
    node_type: str  # agent, capability, verifier, domain, counterparty
    label: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("node_id must be non-empty")
        if self.node_type not in NODE_TYPES:
            raise InvalidNodeTypeError(self.node_type)
        if not self.label:
            self.label = self.node_id


@dataclass
class ReputationEdge:
    """A directed edge carrying a reputation signal between two nodes."""
    source_id: str
    target_id: str
    edge_type: str  # success, failure, endorsement, dispute, verification_pass, verification_fail
    weight: float = 1.0
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_id:
            raise ValueError("source_id must be non-empty")
        if not self.target_id:
            raise ValueError("target_id must be non-empty")
        if self.edge_type not in EDGE_TYPES:
            raise InvalidEdgeTypeError(self.edge_type)
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class ReputationScore:
    """Aggregated reputation score for a node along a specific dimension."""
    node_id: str
    node_type: str
    score: float = 0.0
    total_weight: float = 0.0
    positive_weight: float = 0.0
    negative_weight: float = 0.0
    edge_count: int = 0

    @property
    def success_rate(self) -> float:
        """Return the success rate (0.0 to 1.0), or 0.0 if no edges."""
        if self.total_weight == 0.0:
            return 0.0
        return self.positive_weight / self.total_weight


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# ReputationGraph
# ---------------------------------------------------------------------------


class ReputationGraph:
    """
    SQLite-backed directed graph for multi-dimensional reputation tracking.

    Nodes represent agents, capabilities, verifiers, domains, and counterparties.
    Edges carry weighted reputation signals (success, failure, endorsement, etc.).
    Supports querying reputation along multiple dimensions.
    """

    def __init__(self, db_path: str = ":memory:"):
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    def _create_tables(self) -> None:
        cursor = self._conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reputation_nodes (
                node_id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                label TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_reputation_nodes_type
            ON reputation_nodes(node_type)
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reputation_edges (
                edge_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (source_id) REFERENCES reputation_nodes(node_id),
                FOREIGN KEY (target_id) REFERENCES reputation_nodes(node_id)
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_reputation_edges_source
            ON reputation_edges(source_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_reputation_edges_target
            ON reputation_edges(target_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_reputation_edges_type
            ON reputation_edges(edge_type)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_reputation_edges_source_type
            ON reputation_edges(source_id, edge_type)
        """)
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    # ------------------------------------------------------------------
    # Node management
    # ------------------------------------------------------------------

    def add_node(self, node: ReputationNode) -> ReputationNode:
        """Add a node to the graph. If the node already exists, update its label and metadata."""
        cursor = self._conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO reputation_nodes (node_id, node_type, label, metadata, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                node.node_id,
                node.node_type,
                node.label,
                json.dumps(node.metadata, sort_keys=True),
                _now_iso(),
            ),
        )
        self._conn.commit()
        return node

    def get_node(self, node_id: str) -> Optional[ReputationNode]:
        """Retrieve a node by ID, or None if not found."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT node_id, node_type, label, metadata FROM reputation_nodes WHERE node_id = ?",
            (node_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return ReputationNode(
            node_id=row["node_id"],
            node_type=row["node_type"],
            label=row["label"],
            metadata=json.loads(row["metadata"]),
        )

    def require_node(self, node_id: str) -> ReputationNode:
        """Retrieve a node by ID, raising NodeNotFoundError if not found."""
        node = self.get_node(node_id)
        if node is None:
            raise NodeNotFoundError(node_id)
        return node

    def get_or_create_node(
        self,
        node_id: str,
        node_type: str,
        label: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReputationNode:
        """Get an existing node or create a new one."""
        existing = self.get_node(node_id)
        if existing is not None:
            return existing
        node = ReputationNode(
            node_id=node_id,
            node_type=node_type,
            label=label or node_id,
            metadata=metadata or {},
        )
        return self.add_node(node)

    def list_nodes(self, node_type: Optional[str] = None) -> List[ReputationNode]:
        """List all nodes, optionally filtered by type."""
        cursor = self._conn.cursor()
        if node_type is not None:
            cursor.execute(
                "SELECT node_id, node_type, label, metadata FROM reputation_nodes WHERE node_type = ? ORDER BY node_id",
                (node_type,),
            )
        else:
            cursor.execute(
                "SELECT node_id, node_type, label, metadata FROM reputation_nodes ORDER BY node_id"
            )
        return [
            ReputationNode(
                node_id=row["node_id"],
                node_type=row["node_type"],
                label=row["label"],
                metadata=json.loads(row["metadata"]),
            )
            for row in cursor.fetchall()
        ]

    def remove_node(self, node_id: str) -> None:
        """Remove a node and all its incident edges."""
        cursor = self._conn.cursor()
        cursor.execute("DELETE FROM reputation_edges WHERE source_id = ? OR target_id = ?", (node_id, node_id))
        cursor.execute("DELETE FROM reputation_nodes WHERE node_id = ?", (node_id,))
        self._conn.commit()

    # ------------------------------------------------------------------
    # Edge management
    # ------------------------------------------------------------------

    def add_edge(self, edge: ReputationEdge) -> ReputationEdge:
        """Add a directed edge between two nodes. Both nodes must exist."""
        # Verify both nodes exist
        self.require_node(edge.source_id)
        self.require_node(edge.target_id)

        cursor = self._conn.cursor()
        edge_id = _generate_id()
        cursor.execute(
            "INSERT INTO reputation_edges (edge_id, source_id, target_id, edge_type, weight, timestamp, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                edge_id,
                edge.source_id,
                edge.target_id,
                edge.edge_type,
                edge.weight,
                edge.timestamp,
                json.dumps(edge.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return edge

    def record_success(
        self,
        source_id: str,
        target_id: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReputationEdge:
        """Record a successful interaction between two nodes."""
        return self.add_edge(ReputationEdge(
            source_id=source_id,
            target_id=target_id,
            edge_type="success",
            weight=weight,
            metadata=metadata or {},
        ))

    def record_failure(
        self,
        source_id: str,
        target_id: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReputationEdge:
        """Record a failed interaction between two nodes."""
        return self.add_edge(ReputationEdge(
            source_id=source_id,
            target_id=target_id,
            edge_type="failure",
            weight=weight,
            metadata=metadata or {},
        ))

    def record_endorsement(
        self,
        source_id: str,
        target_id: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReputationEdge:
        """Record an endorsement from one node to another."""
        return self.add_edge(ReputationEdge(
            source_id=source_id,
            target_id=target_id,
            edge_type="endorsement",
            weight=weight,
            metadata=metadata or {},
        ))

    def record_dispute(
        self,
        source_id: str,
        target_id: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReputationEdge:
        """Record a dispute from one node to another."""
        return self.add_edge(ReputationEdge(
            source_id=source_id,
            target_id=target_id,
            edge_type="dispute",
            weight=weight,
            metadata=metadata or {},
        ))

    def record_verification_pass(
        self,
        source_id: str,
        target_id: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReputationEdge:
        """Record a verification pass from a verifier to a capability or agent."""
        return self.add_edge(ReputationEdge(
            source_id=source_id,
            target_id=target_id,
            edge_type="verification_pass",
            weight=weight,
            metadata=metadata or {},
        ))

    def record_verification_fail(
        self,
        source_id: str,
        target_id: str,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReputationEdge:
        """Record a verification failure from a verifier to a capability or agent."""
        return self.add_edge(ReputationEdge(
            source_id=source_id,
            target_id=target_id,
            edge_type="verification_fail",
            weight=weight,
            metadata=metadata or {},
        ))

    def get_edges(
        self,
        source_id: Optional[str] = None,
        target_id: Optional[str] = None,
        edge_type: Optional[str] = None,
    ) -> List[ReputationEdge]:
        """Get edges, optionally filtered by source, target, and/or type."""
        conditions: List[str] = []
        params: List[Any] = []
        if source_id is not None:
            conditions.append("source_id = ?")
            params.append(source_id)
        if target_id is not None:
            conditions.append("target_id = ?")
            params.append(target_id)
        if edge_type is not None:
            conditions.append("edge_type = ?")
            params.append(edge_type)
        where = ""
        if conditions:
            where = "WHERE " + " AND ".join(conditions)
        cursor = self._conn.cursor()
        cursor.execute(
            f"SELECT edge_id, source_id, target_id, edge_type, weight, timestamp, metadata FROM reputation_edges {where} ORDER BY timestamp",
            params,
        )
        return [
            ReputationEdge(
                source_id=row["source_id"],
                target_id=row["target_id"],
                edge_type=row["edge_type"],
                weight=row["weight"],
                timestamp=row["timestamp"],
                metadata=json.loads(row["metadata"]),
            )
            for row in cursor.fetchall()
        ]

    # ------------------------------------------------------------------
    # Reputation queries
    # ------------------------------------------------------------------

    def score_for_agent_by_capability(self, agent_id: str, capability_id: str) -> ReputationScore:
        """Get the reputation score of an agent for a specific capability.

        Considers edges from the agent to the capability node.
        """
        return self._compute_score(agent_id, capability_id)

    def score_for_agent_by_verifier(self, agent_id: str, verifier_id: str) -> ReputationScore:
        """Get the reputation score of an agent as assessed by a specific verifier.

        Considers edges from the verifier to the agent.
        """
        return self._compute_score(verifier_id, agent_id)

    def score_for_agent_by_domain(self, agent_id: str, domain_id: str) -> ReputationScore:
        """Get the reputation score of an agent within a specific domain.

        Considers edges from the agent to the domain node.
        """
        return self._compute_score(agent_id, domain_id)

    def score_for_agent_by_counterparty(self, agent_id: str, counterparty_id: str) -> ReputationScore:
        """Get the reputation score between an agent and a counterparty.

        Considers edges in both directions between the two agents.
        """
        return self._compute_bidirectional_score(agent_id, counterparty_id)

    def overall_score(self, node_id: str) -> ReputationScore:
        """Get the overall reputation score for a node across all edges."""
        cursor = self._conn.cursor()
        # Sum weights for edges where this node is the source
        cursor.execute(
            "SELECT edge_type, SUM(weight) as total_weight FROM reputation_edges WHERE source_id = ? GROUP BY edge_type",
            (node_id,),
        )
        positive_types = {"success", "endorsement", "verification_pass"}
        negative_types = {"failure", "dispute", "verification_fail"}
        total_weight = 0.0
        positive_weight = 0.0
        negative_weight = 0.0
        edge_count = 0
        for row in cursor.fetchall():
            et = row["edge_type"]
            w = float(row["total_weight"])
            total_weight += w
            edge_count += 1
            if et in positive_types:
                positive_weight += w
            elif et in negative_types:
                negative_weight += w
        # Also count edges where this node is the target
        cursor.execute(
            "SELECT COUNT(*) as cnt FROM reputation_edges WHERE target_id = ?",
            (node_id,),
        )
        row = cursor.fetchone()
        edge_count += int(row["cnt"]) if row else 0

        node = self.get_node(node_id)
        node_type = node.node_type if node else "unknown"
        return ReputationScore(
            node_id=node_id,
            node_type=node_type,
            score=positive_weight - negative_weight,
            total_weight=total_weight,
            positive_weight=positive_weight,
            negative_weight=negative_weight,
            edge_count=edge_count,
        )

    def _compute_score(self, source_id: str, target_id: str) -> ReputationScore:
        """Compute reputation score from source to target based on direct edges."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT edge_type, SUM(weight) as total_weight FROM reputation_edges WHERE source_id = ? AND target_id = ? GROUP BY edge_type",
            (source_id, target_id),
        )
        positive_types = {"success", "endorsement", "verification_pass"}
        negative_types = {"failure", "dispute", "verification_fail"}
        total_weight = 0.0
        positive_weight = 0.0
        negative_weight = 0.0
        edge_count = 0
        for row in cursor.fetchall():
            et = row["edge_type"]
            w = float(row["total_weight"])
            total_weight += w
            edge_count += 1
            if et in positive_types:
                positive_weight += w
            elif et in negative_types:
                negative_weight += w

        node = self.get_node(target_id)
        node_type = node.node_type if node else "unknown"
        return ReputationScore(
            node_id=target_id,
            node_type=node_type,
            score=positive_weight - negative_weight,
            total_weight=total_weight,
            positive_weight=positive_weight,
            negative_weight=negative_weight,
            edge_count=edge_count,
        )

    def _compute_bidirectional_score(self, node_a: str, node_b: str) -> ReputationScore:
        """Compute bidirectional reputation score between two nodes."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT edge_type, SUM(weight) as total_weight FROM reputation_edges WHERE (source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?) GROUP BY edge_type",
            (node_a, node_b, node_b, node_a),
        )
        positive_types = {"success", "endorsement", "verification_pass"}
        negative_types = {"failure", "dispute", "verification_fail"}
        total_weight = 0.0
        positive_weight = 0.0
        negative_weight = 0.0
        edge_count = 0
        for row in cursor.fetchall():
            et = row["edge_type"]
            w = float(row["total_weight"])
            total_weight += w
            edge_count += 1
            if et in positive_types:
                positive_weight += w
            elif et in negative_types:
                negative_weight += w

        node = self.get_node(node_b)
        node_type = node.node_type if node else "unknown"
        return ReputationScore(
            node_id=node_b,
            node_type=node_type,
            score=positive_weight - negative_weight,
            total_weight=total_weight,
            positive_weight=positive_weight,
            negative_weight=negative_weight,
            edge_count=edge_count,
        )

    def top_agents_by_capability(self, capability_id: str, limit: int = 10) -> List[ReputationScore]:
        """Return the top agents for a given capability, ranked by reputation score."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT source_id, edge_type, SUM(weight) as total_weight FROM reputation_edges WHERE target_id = ? AND source_id IN (SELECT node_id FROM reputation_nodes WHERE node_type = 'agent') GROUP BY source_id, edge_type",
            (capability_id,),
        )
        positive_types = {"success", "endorsement", "verification_pass"}
        negative_types = {"failure", "dispute", "verification_fail"}
        agent_scores: Dict[str, ReputationScore] = {}
        for row in cursor.fetchall():
            agent_id = row["source_id"]
            et = row["edge_type"]
            w = float(row["total_weight"])
            if agent_id not in agent_scores:
                agent_scores[agent_id] = ReputationScore(
                    node_id=agent_id,
                    node_type="agent",
                )
            score = agent_scores[agent_id]
            score.total_weight += w
            score.edge_count += 1
            if et in positive_types:
                score.positive_weight += w
            elif et in negative_types:
                score.negative_weight += w
            score.score = score.positive_weight - score.negative_weight

        sorted_scores = sorted(agent_scores.values(), key=lambda s: (-s.score, s.node_id))
        return sorted_scores[:limit]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the entire graph to a dict."""
        nodes = self.list_nodes()
        edges = self.get_edges()
        return {
            "schema_version": SCHEMA_VERSION,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "node_type": n.node_type,
                    "label": n.label,
                    "metadata": n.metadata,
                }
                for n in nodes
            ],
            "edges": [
                {
                    "source_id": e.source_id,
                    "target_id": e.target_id,
                    "edge_type": e.edge_type,
                    "weight": e.weight,
                    "timestamp": e.timestamp,
                    "metadata": e.metadata,
                }
                for e in edges
            ],
        }

    def to_json(self) -> str:
        """Serialize the entire graph to a JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    def clear(self) -> None:
        """Remove all nodes and edges from the graph."""
        cursor = self._conn.cursor()
        cursor.execute("DELETE FROM reputation_edges")
        cursor.execute("DELETE FROM reputation_nodes")
        self._conn.commit()
