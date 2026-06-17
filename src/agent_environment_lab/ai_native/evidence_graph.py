"""
Evidence graph for linking claims, evidence, verifier outputs, policies,
artifacts, events, commits, and disputes.

Provides typed nodes and edges with explicit states so that later waves
can inspect, replay, or verify the full evidential chain.

State transitions for claims:
  UNVERIFIED -> SUPPORTED | REJECTED -> DISPUTED -> RESOLVED
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class NodeType(Enum):
    """Possible evidence graph node types."""
    CLAIM = "claim"
    EVIDENCE = "evidence"
    VERIFIER_OUTPUT = "verifier_output"
    POLICY = "policy"
    ARTIFACT = "artifact"
    EVENT = "event"
    COMMIT = "commit"
    DISPUTE = "dispute"
    # Additional node types supported by underlying primitives
    PROOF = "proof"
    CONSTRAINT = "constraint"
    RESOURCE = "resource"
    ROUTE = "route"


class EdgeType(Enum):
    """Possible evidence graph edge types."""
    SUPPORTS = "supports"         # evidence / verifier supports claim
    CONTRADICTS = "contradicts"   # evidence / verifier contradicts claim
    VERIFIES = "verifies"         # verifier verifies claim
    ENFORCES = "enforces"         # policy enforces constraint
    PRODUCES = "produces"         # commit / event produces artifact
    TRIGGERS = "triggers"         # event triggers another
    RESOLVES = "resolves"         # dispute resolves claim
    REFERENCES = "references"     # generic reference


class ClaimStatus(Enum):
    """Possible status values for a CLAIM node."""
    UNVERIFIED = "unverified"
    SUPPORTED = "supported"
    REJECTED = "rejected"
    DISPUTED = "disputed"
    RESOLVED = "resolved"


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

_VALID_CLAIM_TRANSITIONS: Dict[ClaimStatus, Set[ClaimStatus]] = {
    ClaimStatus.UNVERIFIED: {ClaimStatus.SUPPORTED, ClaimStatus.REJECTED},
    ClaimStatus.SUPPORTED: {ClaimStatus.DISPUTED},
    ClaimStatus.REJECTED: {ClaimStatus.DISPUTED},
    ClaimStatus.DISPUTED: {ClaimStatus.RESOLVED},
    ClaimStatus.RESOLVED: set(),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class EvidenceNode:
    """A node in the evidence graph."""
    node_id: str = ""
    node_type: str = ""  # NodeType value
    object_ref: str = ""  # ai:// reference (optional but highly recommended)
    claim_text: str = ""  # only relevant for CLAIM nodes
    payload: Dict[str, Any] = field(default_factory=dict)
    authority_ref: str = ""
    intent_ref: str = ""
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.node_id:
            self.node_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.node_type not in {nt.value for nt in NodeType}:
            raise ValueError(f"Invalid node type: {self.node_type}")


@dataclass
class EvidenceEdge:
    """A directed edge in the evidence graph."""
    edge_id: str = ""
    source_node_id: str = ""
    target_node_id: str = ""
    edge_type: str = ""  # EdgeType value
    weight: float = 1.0
    payload: Dict[str, Any] = field(default_factory=dict)
    authority_ref: str = ""
    intent_ref: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.edge_id:
            self.edge_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if self.edge_type not in {et.value for et in EdgeType}:
            raise ValueError(f"Invalid edge type: {self.edge_type}")


# ---------------------------------------------------------------------------
# EvidenceGraph
# ---------------------------------------------------------------------------


class EvidenceGraph:
    """
    SQLite-backed evidence graph linking claims, evidence, verifiers,
    policies, artifacts, events, commits, and disputes.

    Every mutation records the authority that performed it so that later
    waves can audit the entire graph construction.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS evidence_nodes (
                node_id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                object_ref TEXT NOT NULL DEFAULT '',
                claim_text TEXT NOT NULL DEFAULT '',
                payload TEXT NOT NULL DEFAULT '{}',
                authority_ref TEXT NOT NULL DEFAULT '',
                intent_ref TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS evidence_edges (
                edge_id TEXT PRIMARY KEY,
                source_node_id TEXT NOT NULL,
                target_node_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                payload TEXT NOT NULL DEFAULT '{}',
                authority_ref TEXT NOT NULL DEFAULT '',
                intent_ref TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_node_id) REFERENCES evidence_nodes(node_id),
                FOREIGN KEY (target_node_id) REFERENCES evidence_nodes(node_id)
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_type ON evidence_nodes(node_type);
            CREATE INDEX IF NOT EXISTS idx_nodes_objref ON evidence_nodes(object_ref);
            CREATE INDEX IF NOT EXISTS idx_edges_source ON evidence_edges(source_node_id);
            CREATE INDEX IF NOT EXISTS idx_edges_target ON evidence_edges(target_node_id);
            CREATE INDEX IF NOT EXISTS idx_edges_type ON evidence_edges(edge_type);
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Node CRUD
    # ------------------------------------------------------------------

    def create_node(
        self,
        node_type: str,
        *,
        object_ref: str = "",
        claim_text: str = "",
        payload: Optional[Dict[str, Any]] = None,
        authority_ref: str = "",
        intent_ref: str = "",
    ) -> EvidenceNode:
        """
        Create a new evidence node.

        `authority_ref` is required for auditability (e.g., ai://principal/<id>).

        Returns the newly created EvidenceNode.
        """
        node = EvidenceNode(
            node_type=node_type,
            object_ref=object_ref,
            claim_text=claim_text,
            payload=payload or {},
            authority_ref=authority_ref,
            intent_ref=intent_ref,
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO evidence_nodes
               (node_id, node_type, object_ref, claim_text, payload,
                authority_ref, intent_ref, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                node.node_id,
                node.node_type,
                node.object_ref,
                node.claim_text,
                json.dumps(node.payload, sort_keys=True, default=str),
                node.authority_ref,
                node.intent_ref,
                node.created_at,
                node.updated_at,
            ),
        )
        self._conn.commit()
        return node

    def get_node(self, node_id: str) -> Optional[EvidenceNode]:
        """Retrieve a node by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM evidence_nodes WHERE node_id = ?", (node_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_node(row)

    def require_node(self, node_id: str) -> EvidenceNode:
        """Retrieve a node or raise KeyError."""
        node = self.get_node(node_id)
        if node is None:
            raise KeyError(f"EvidenceNode '{node_id}' not found")
        return node

    def list_nodes(
        self,
        node_type: Optional[str] = None,
        object_ref: Optional[str] = None,
        limit: int = 100,
    ) -> List[EvidenceNode]:
        """List nodes with optional filters."""
        query = "SELECT * FROM evidence_nodes WHERE 1=1"
        params: List[Any] = []
        if node_type is not None:
            query += " AND node_type = ?"
            params.append(node_type)
        if object_ref is not None:
            query += " AND object_ref = ?"
            params.append(object_ref)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_node(r) for r in cur.fetchall()]

    def _row_to_node(self, row: sqlite3.Row) -> EvidenceNode:
        return EvidenceNode(
            node_id=row["node_id"],
            node_type=row["node_type"],
            object_ref=row["object_ref"],
            claim_text=row["claim_text"],
            payload=json.loads(row["payload"]),
            authority_ref=row["authority_ref"],
            intent_ref=row["intent_ref"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Edge CRUD
    # ------------------------------------------------------------------

    def create_edge(
        self,
        source_node_id: str,
        target_node_id: str,
        edge_type: str,
        *,
        weight: float = 1.0,
        payload: Optional[Dict[str, Any]] = None,
        authority_ref: str = "",
        intent_ref: str = "",
    ) -> EvidenceEdge:
        """
        Create a directed edge between two existing nodes.

        Both nodes must exist. `authority_ref` is required for audit.
        """
        self.require_node(source_node_id)  # validate existence
        self.require_node(target_node_id)
        edge = EvidenceEdge(
            source_node_id=source_node_id,
            target_node_id=target_node_id,
            edge_type=edge_type,
            weight=weight,
            payload=payload or {},
            authority_ref=authority_ref,
            intent_ref=intent_ref,
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO evidence_edges
               (edge_id, source_node_id, target_node_id, edge_type,
                weight, payload, authority_ref, intent_ref, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                edge.edge_id,
                edge.source_node_id,
                edge.target_node_id,
                edge.edge_type,
                edge.weight,
                json.dumps(edge.payload, sort_keys=True, default=str),
                edge.authority_ref,
                edge.intent_ref,
                edge.created_at,
            ),
        )
        self._conn.commit()
        return edge

    def get_edge(self, edge_id: str) -> Optional[EvidenceEdge]:
        """Retrieve an edge by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM evidence_edges WHERE edge_id = ?", (edge_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_edge(row)

    def list_edges(
        self,
        source_node_id: Optional[str] = None,
        target_node_id: Optional[str] = None,
        edge_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[EvidenceEdge]:
        """List edges with optional filters."""
        query = "SELECT * FROM evidence_edges WHERE 1=1"
        params: List[Any] = []
        if source_node_id is not None:
            query += " AND source_node_id = ?"
            params.append(source_node_id)
        if target_node_id is not None:
            query += " AND target_node_id = ?"
            params.append(target_node_id)
        if edge_type is not None:
            query += " AND edge_type = ?"
            params.append(edge_type)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_edge(r) for r in cur.fetchall()]

    def _row_to_edge(self, row: sqlite3.Row) -> EvidenceEdge:
        return EvidenceEdge(
            edge_id=row["edge_id"],
            source_node_id=row["source_node_id"],
            target_node_id=row["target_node_id"],
            edge_type=row["edge_type"],
            weight=row["weight"],
            payload=json.loads(row["payload"]),
            authority_ref=row["authority_ref"],
            intent_ref=row["intent_ref"],
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Graph traversal helpers
    # ------------------------------------------------------------------

    def get_supporting_edges(self, claim_node_id: str) -> List[EvidenceEdge]:
        """Return edges that support the given claim (incoming SUPPORTS edges)."""
        return self.list_edges(target_node_id=claim_node_id, edge_type=EdgeType.SUPPORTS.value)

    def get_contradicting_edges(self, claim_node_id: str) -> List[EvidenceEdge]:
        """Return edges that contradict the given claim (incoming CONTRADICTS edges)."""
        return self.list_edges(target_node_id=claim_node_id, edge_type=EdgeType.CONTRADICTS.value)

    def get_verifier_edges(self, claim_node_id: str) -> List[EvidenceEdge]:
        """Return verifier edges (VERIFIES) pointing to the claim."""
        return self.list_edges(target_node_id=claim_node_id, edge_type=EdgeType.VERIFIES.value)

    def compute_support_score(self, claim_node_id: str) -> float:
        """
        Compute a simple support score: sum of weights of supporting edges
        minus sum of weights of contradicting edges.
        """
        supporting = self.get_supporting_edges(claim_node_id)
        contradicting = self.get_contradicting_edges(claim_node_id)
        score = sum(e.weight for e in supporting) - sum(e.weight for e in contradicting)
        return score

    # ------------------------------------------------------------------
    # Claim status management
    # ------------------------------------------------------------------

    def get_claim_status(self, claim_node_id: str) -> ClaimStatus:
        """Retrieve the current claim status from the node's payload."""
        node = self.require_node(claim_node_id)
        if node.node_type != NodeType.CLAIM.value:
            raise ValueError(f"Node '{claim_node_id}' is not a CLAIM node")
        raw = node.payload.get("claim_status", ClaimStatus.UNVERIFIED.value)
        try:
            return ClaimStatus(raw)
        except ValueError:
            return ClaimStatus.UNVERIFIED

    def set_claim_status(
        self,
        claim_node_id: str,
        new_status: ClaimStatus,
        reason: str = "",
        authority_ref: str = "",
    ) -> None:
        """
        Transition a claim node to a new status, validating the transition.

        Stores the new status in the node's payload and records the change reason.
        Raises ValueError if the transition is invalid.
        """
        node = self.require_node(claim_node_id)
        if node.node_type != NodeType.CLAIM.value:
            raise ValueError(f"Node '{claim_node_id}' is not a CLAIM node")
        current = self.get_claim_status(claim_node_id)
        if new_status not in _VALID_CLAIM_TRANSITIONS.get(current, set()):
            raise ValueError(
                f"Invalid claim status transition from {current.value} to {new_status.value}"
            )

        # Update payload
        payload = dict(node.payload)
        payload["claim_status"] = new_status.value
        if reason:
            history = payload.get("status_history", [])
            history.append({
                "from": current.value,
                "to": new_status.value,
                "reason": reason,
                "authority": authority_ref,
                "timestamp": _now_iso(),
            })
            payload["status_history"] = history

        cur = self._conn.cursor()
        cur.execute(
            "UPDATE evidence_nodes SET payload = ?, updated_at = ? WHERE node_id = ?",
            (
                json.dumps(payload, sort_keys=True, default=str),
                _now_iso(),
                claim_node_id,
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Dispute integration
    # ------------------------------------------------------------------

    def link_dispute(
        self,
        dispute_node_id: str,
        claim_node_id: str,
        authority_ref: str = "",
    ) -> EvidenceEdge:
        """
        Link a dispute node to a claim via a CONTRADICTS edge (from dispute to claim).
        Also transitions the claim to DISPUTED if currently supported/rejected.
        """
        node = self.require_node(dispute_node_id)
        if node.node_type != NodeType.DISPUTE.value:
            raise ValueError(f"Node '{dispute_node_id}' is not a DISPUTE node")
        claim = self.require_node(claim_node_id)
        if claim.node_type != NodeType.CLAIM.value:
            raise ValueError(f"Node '{claim_node_id}' is not a CLAIM node")

        edge = self.create_edge(
            source_node_id=dispute_node_id,
            target_node_id=claim_node_id,
            edge_type=EdgeType.CONTRADICTS.value,
            authority_ref=authority_ref,
        )

        # Transition the claim to DISPUTED if it is in a non-terminal state that allows it
        current_status = self.get_claim_status(claim_node_id)
        if current_status in (ClaimStatus.SUPPORTED, ClaimStatus.REJECTED):
            try:
                self.set_claim_status(
                    claim_node_id,
                    ClaimStatus.DISPUTED,
                    reason=f"Dispute linked: {dispute_node_id}",
                    authority_ref=authority_ref,
                )
            except ValueError:
                # Transition may be disallowed; ignore and rely on explicit resolution
                pass
        return edge

    def resolve_claim_from_dispute(
        self,
        claim_node_id: str,
        outcome: str,  # "upheld" or "rejected"
        reason: str = "",
        authority_ref: str = "",
    ) -> None:
        """
        Resolve a claim after a dispute has been settled.

        Transitions the claim to RESOLVED and records the outcome.
        """
        current = self.get_claim_status(claim_node_id)
        if current != ClaimStatus.DISPUTED:
            raise ValueError("Claim must be in DISPUTED state to resolve from dispute")
        self.set_claim_status(
            claim_node_id,
            ClaimStatus.RESOLVED,
            reason=reason,
            authority_ref=authority_ref,
        )
        # Optionally record resolution payload
        node = self.require_node(claim_node_id)
        payload = dict(node.payload)
        payload["resolution_outcome"] = outcome
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE evidence_nodes SET payload = ? WHERE node_id = ?",
            (json.dumps(payload, sort_keys=True, default=str), claim_node_id),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Serialization (for inspection / replay)
    # ------------------------------------------------------------------

    def export_graph(self) -> Dict[str, Any]:
        """Export the entire graph as a dict (nodes + edges)."""
        nodes = [
            asdict(self._row_to_node(r))
            for r in self._conn.execute("SELECT * FROM evidence_nodes").fetchall()
        ]
        edges = [
            asdict(self._row_to_edge(r))
            for r in self._conn.execute("SELECT * FROM evidence_edges").fetchall()
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "nodes": nodes,
            "edges": edges,
        }

    def import_graph(self, data: Dict[str, Any]) -> None:
        """
        Import a graph from a dict as produced by export_graph().
        WARNING: This will replace all existing nodes and edges.
        """
        with self._conn:
            self._conn.execute("DELETE FROM evidence_edges")
            self._conn.execute("DELETE FROM evidence_nodes")
            for nd in data.get("nodes", []):
                self.create_node(
                    node_type=nd["node_type"],
                    object_ref=nd.get("object_ref", ""),
                    claim_text=nd.get("claim_text", ""),
                    payload=nd.get("payload", {}),
                    authority_ref=nd.get("authority_ref", ""),
                    intent_ref=nd.get("intent_ref", ""),
                )
            for ed in data.get("edges", []):
                self.create_edge(
                    source_node_id=ed["source_node_id"],
                    target_node_id=ed["target_node_id"],
                    edge_type=ed["edge_type"],
                    weight=ed.get("weight", 1.0),
                    payload=ed.get("payload", {}),
                    authority_ref=ed.get("authority_ref", ""),
                    intent_ref=ed.get("intent_ref", ""),
                )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()
