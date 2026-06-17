"""
Capability graph: a directed graph of capabilities, instruments, agents, and outcomes.

Stores nodes (CapabilityNode) and edges (CapabilityEdge) in an SQLite database.
Supports path finding, ranking by success rate, and persistence.
"""

import sqlite3
import os
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple, Dict
from collections import deque


# Edge types as defined in the requirements
EDGE_TYPES = frozenset({
    "created_by",
    "verifies",
    "uses",
    "paid",
    "failed",
    "improved",
})


@dataclass
class CapabilityNode:
    """Represents a node in the capability graph."""
    node_id: str
    label: str
    node_type: str  # e.g., "capability", "instrument", "agent", "outcome"
    metadata: str = ""  # JSON or plain text metadata

    def __post_init__(self):
        if not self.node_id:
            raise ValueError("node_id must be non-empty")
        if not self.label:
            raise ValueError("label must be non-empty")
        if not self.node_type:
            raise ValueError("node_type must be non-empty")


@dataclass
class CapabilityEdge:
    """Represents a directed edge between two nodes."""
    source_id: str
    target_id: str
    edge_type: str
    weight: float = 1.0
    metadata: str = ""

    def __post_init__(self):
        if not self.source_id:
            raise ValueError("source_id must be non-empty")
        if not self.target_id:
            raise ValueError("target_id must be non-empty")
        if self.edge_type not in EDGE_TYPES:
            raise ValueError(f"edge_type must be one of {EDGE_TYPES}, got {self.edge_type!r}")
        if self.weight < 0.0:
            raise ValueError("weight must be non-negative")


class CapabilityGraph:
    """SQLite-backed directed graph of capabilities, instruments, agents, and outcomes."""

    def __init__(self, db_path: str = ":memory:"):
        self._db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._connect()
        self._create_tables()

    def _connect(self) -> None:
        """Open or create the SQLite database."""
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

    def _create_tables(self) -> None:
        """Create the nodes and edges tables if they don't exist."""
        cursor = self._conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS nodes (
                node_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                node_type TEXT NOT NULL,
                metadata TEXT DEFAULT ''
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS edges (
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                weight REAL DEFAULT 1.0,
                metadata TEXT DEFAULT '',
                PRIMARY KEY (source_id, target_id, edge_type),
                FOREIGN KEY (source_id) REFERENCES nodes(node_id),
                FOREIGN KEY (target_id) REFERENCES nodes(node_id)
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id)
        """)
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    def add_node(self, node: CapabilityNode) -> None:
        """Insert or update a node."""
        cursor = self._conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO nodes (node_id, label, node_type, metadata) VALUES (?, ?, ?, ?)",
            (node.node_id, node.label, node.node_type, node.metadata),
        )
        self._conn.commit()

    def add_edge(self, edge: CapabilityEdge) -> None:
        """Insert or update an edge. Both source and target nodes must exist."""
        cursor = self._conn.cursor()
        # Verify nodes exist
        cursor.execute("SELECT node_id FROM nodes WHERE node_id = ?", (edge.source_id,))
        if cursor.fetchone() is None:
            raise ValueError(f"Source node {edge.source_id!r} does not exist")
        cursor.execute("SELECT node_id FROM nodes WHERE node_id = ?", (edge.target_id,))
        if cursor.fetchone() is None:
            raise ValueError(f"Target node {edge.target_id!r} does not exist")
        cursor.execute(
            "INSERT OR REPLACE INTO edges (source_id, target_id, edge_type, weight, metadata) VALUES (?, ?, ?, ?, ?)",
            (edge.source_id, edge.target_id, edge.edge_type, edge.weight, edge.metadata),
        )
        self._conn.commit()

    def neighbors(self, node_id: str, edge_type: Optional[str] = None) -> List[Tuple[str, str, float]]:
        """
        Return outgoing neighbors of a node as (target_id, edge_type, weight) tuples.
        Optionally filter by edge_type.
        """
        cursor = self._conn.cursor()
        if edge_type is not None:
            cursor.execute(
                "SELECT target_id, edge_type, weight FROM edges WHERE source_id = ? AND edge_type = ?",
                (node_id, edge_type),
            )
        else:
            cursor.execute(
                "SELECT target_id, edge_type, weight FROM edges WHERE source_id = ?",
                (node_id,),
            )
        return [(row["target_id"], row["edge_type"], row["weight"]) for row in cursor.fetchall()]

    def path_exists(self, source_id: str, target_id: str, max_depth: int = 100) -> bool:
        """Check if a directed path exists from source to target using BFS."""
        if source_id == target_id:
            return True
        visited: Set[str] = set()
        queue: deque = deque()
        queue.append((source_id, 0))
        visited.add(source_id)
        cursor = self._conn.cursor()
        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            cursor.execute("SELECT target_id FROM edges WHERE source_id = ?", (current,))
            for row in cursor.fetchall():
                neighbor = row["target_id"]
                if neighbor == target_id:
                    return True
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
        return False

    def shortest_path(self, source_id: str, target_id: str) -> Optional[List[str]]:
        """
        Find the shortest directed path from source to target using BFS.
        Returns a list of node IDs (including source and target) or None if no path exists.
        """
        if source_id == target_id:
            return [source_id]
        visited: Set[str] = set()
        parent: Dict[str, Optional[str]] = {source_id: None}
        queue: deque = deque()
        queue.append(source_id)
        visited.add(source_id)
        cursor = self._conn.cursor()
        while queue:
            current = queue.popleft()
            cursor.execute("SELECT target_id FROM edges WHERE source_id = ?", (current,))
            for row in cursor.fetchall():
                neighbor = row["target_id"]
                if neighbor not in visited:
                    visited.add(neighbor)
                    parent[neighbor] = current
                    if neighbor == target_id:
                        # Reconstruct path
                        path: List[str] = []
                        node: Optional[str] = target_id
                        while node is not None:
                            path.append(node)
                            node = parent[node]
                        path.reverse()
                        return path
                    queue.append(neighbor)
        return None

    def rank_by_success(self, node_id: str, max_depth: int = 10) -> List[Tuple[str, float]]:
        """
        Rank nodes reachable from node_id by success ratio.
        Success ratio = (number of 'verifies' edges) / (number of 'verifies' + 'failed' edges) for each node.
        Only considers nodes within max_depth steps.
        Returns list of (node_id, success_ratio) sorted descending by ratio.
        """
        # Collect reachable nodes within max_depth
        reachable: Set[str] = set()
        queue: deque = deque()
        queue.append((node_id, 0))
        reachable.add(node_id)
        cursor = self._conn.cursor()
        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            cursor.execute("SELECT target_id FROM edges WHERE source_id = ?", (current,))
            for row in cursor.fetchall():
                neighbor = row["target_id"]
                if neighbor not in reachable:
                    reachable.add(neighbor)
                    queue.append((neighbor, depth + 1))

        # Compute success ratio for each reachable node
        ratios: List[Tuple[str, float]] = []
        for nid in reachable:
            cursor.execute(
                "SELECT edge_type, COUNT(*) as cnt FROM edges WHERE source_id = ? AND edge_type IN ('verifies', 'failed') GROUP BY edge_type",
                (nid,),
            )
            counts: Dict[str, int] = {}
            for row in cursor.fetchall():
                counts[row["edge_type"]] = row["cnt"]
            verifies = counts.get("verifies", 0)
            failed = counts.get("failed", 0)
            total = verifies + failed
            if total == 0:
                ratio = 0.0
            else:
                ratio = verifies / total
            ratios.append((nid, ratio))

        ratios.sort(key=lambda x: (-x[1], x[0]))
        return ratios

    def get_node(self, node_id: str) -> Optional[CapabilityNode]:
        """Retrieve a node by ID, or None if not found."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT node_id, label, node_type, metadata FROM nodes WHERE node_id = ?", (node_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return CapabilityNode(
            node_id=row["node_id"],
            label=row["label"],
            node_type=row["node_type"],
            metadata=row["metadata"],
        )

    def get_edge(self, source_id: str, target_id: str, edge_type: str) -> Optional[CapabilityEdge]:
        """Retrieve an edge by its primary key, or None if not found."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT source_id, target_id, edge_type, weight, metadata FROM edges WHERE source_id = ? AND target_id = ? AND edge_type = ?",
            (source_id, target_id, edge_type),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return CapabilityEdge(
            source_id=row["source_id"],
            target_id=row["target_id"],
            edge_type=row["edge_type"],
            weight=row["weight"],
            metadata=row["metadata"],
        )

    def all_nodes(self) -> List[CapabilityNode]:
        """Return all nodes in the graph."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT node_id, label, node_type, metadata FROM nodes")
        return [
            CapabilityNode(
                node_id=row["node_id"],
                label=row["label"],
                node_type=row["node_type"],
                metadata=row["metadata"],
            )
            for row in cursor.fetchall()
        ]

    def all_edges(self) -> List[CapabilityEdge]:
        """Return all edges in the graph."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT source_id, target_id, edge_type, weight, metadata FROM edges")
        return [
            CapabilityEdge(
                source_id=row["source_id"],
                target_id=row["target_id"],
                edge_type=row["edge_type"],
                weight=row["weight"],
                metadata=row["metadata"],
            )
            for row in cursor.fetchall()
        ]

    def clear(self) -> None:
        """Remove all nodes and edges from the graph."""
        cursor = self._conn.cursor()
        cursor.execute("DELETE FROM edges")
        cursor.execute("DELETE FROM nodes")
        self._conn.commit()
