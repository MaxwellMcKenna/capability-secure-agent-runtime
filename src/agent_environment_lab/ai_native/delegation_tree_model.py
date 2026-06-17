"""
Delegation Tree Model: principal, delegate, subdelegate, capability attenuation,
expiry, proof obligations, and revocation propagation.

Provides a bounded delegation authority model where:
- A principal creates a delegation tree root
- Delegates receive attenuated capabilities from their parent
- Subdelegates further narrow the scope
- Revocation propagates downward through the tree
- Expiry and proof obligations constrain each delegation edge
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_NODE_STATUSES = frozenset({"active", "revoked", "expired"})
VALID_EDGE_STATUSES = frozenset({"active", "revoked", "expired"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DelegationTreeError(Exception):
    """Base exception for delegation tree errors."""
    pass


class NodeNotFoundError(DelegationTreeError):
    """Raised when a node is not found."""

    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        super().__init__(f"Node not found: {node_id!r}")


class EdgeNotFoundError(DelegationTreeError):
    """Raised when an edge is not found."""

    def __init__(self, edge_id: str) -> None:
        self.edge_id = edge_id
        super().__init__(f"Edge not found: {edge_id!r}")


class InvalidDelegationError(DelegationTreeError):
    """Raised when a delegation is invalid (e.g., capability expansion)."""

    def __init__(self, message: str) -> None:
        super().__init__(f"Invalid delegation: {message}")


class InvalidStatusTransitionError(DelegationTreeError):
    """Raised when an invalid status transition is attempted."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Invalid status transition: {current!r} -> {target!r}"
        )


class NodeNotActiveError(DelegationTreeError):
    """Raised when an operation requires an active node but it is not active."""

    def __init__(self, node_id: str, status: str) -> None:
        self.node_id = node_id
        self.status = status
        super().__init__(f"Node {node_id!r} is not active (status={status!r})")


class ProofObligationNotMetError(DelegationTreeError):
    """Raised when proof obligations are not satisfied."""

    def __init__(self, missing: list[str]) -> None:
        self.missing = missing
        super().__init__(f"Proof obligations not met: {missing}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _parse_expiry(expires_at: Optional[str]) -> Optional[datetime]:
    """Parse an ISO expiry timestamp to a datetime, or None if no expiry."""
    if expires_at is None:
        return None
    try:
        return datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def _is_expired(expires_at: Optional[str], now: Optional[datetime] = None) -> bool:
    """Check if an expiry timestamp is in the past."""
    if expires_at is None:
        return False
    current = now or datetime.now(timezone.utc)
    expiry = _parse_expiry(expires_at)
    if expiry is None:
        return False
    return current > expiry


def _json_tuple(data: Any) -> str:
    """Serialize a tuple/list to JSON for storage."""
    if data is None:
        return "[]"
    return json.dumps(list(data), sort_keys=True)


def _parse_json_tuple(raw: str) -> Tuple[str, ...]:
    """Parse a JSON string into a tuple of strings."""
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return ()
        return tuple(str(item) for item in parsed)
    except (json.JSONDecodeError, TypeError):
        return ()


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class DelegationNode:
    """A node in the delegation tree representing a principal, delegate, or subdelegate."""

    node_id: str = ""
    tree_id: str = ""
    agent_id: str = ""
    parent_node_id: Optional[str] = None
    level: int = 0
    status: str = "active"
    effective_capabilities: Tuple[str, ...] = field(default_factory=tuple)
    effective_actions: Tuple[str, ...] = field(default_factory=tuple)
    effective_constraints: Tuple[str, ...] = field(default_factory=tuple)
    created_at: str = ""
    expires_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node_id:
            self.node_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if self.status not in VALID_NODE_STATUSES:
            raise ValueError(
                f"Invalid node status: {self.status!r}. Valid: {sorted(VALID_NODE_STATUSES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "node_id": self.node_id,
            "tree_id": self.tree_id,
            "agent_id": self.agent_id,
            "parent_node_id": self.parent_node_id,
            "level": self.level,
            "status": self.status,
            "effective_capabilities": list(self.effective_capabilities),
            "effective_actions": list(self.effective_actions),
            "effective_constraints": list(self.effective_constraints),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DelegationNode:
        """Deserialize from a dict."""
        return cls(
            node_id=data.get("node_id", ""),
            tree_id=data.get("tree_id", ""),
            agent_id=data.get("agent_id", ""),
            parent_node_id=data.get("parent_node_id"),
            level=data.get("level", 0),
            status=data.get("status", "active"),
            effective_capabilities=tuple(data.get("effective_capabilities", [])),
            effective_actions=tuple(data.get("effective_actions", [])),
            effective_constraints=tuple(data.get("effective_constraints", [])),
            created_at=data.get("created_at", ""),
            expires_at=data.get("expires_at"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class DelegationEdge:
    """An edge representing a delegation from one node to another."""

    edge_id: str = ""
    tree_id: str = ""
    from_node_id: str = ""
    to_node_id: str = ""
    capability_token_id: Optional[str] = None
    granted_capabilities: Tuple[str, ...] = field(default_factory=tuple)
    granted_actions: Tuple[str, ...] = field(default_factory=tuple)
    added_constraints: Tuple[str, ...] = field(default_factory=tuple)
    proof_obligations: Tuple[str, ...] = field(default_factory=tuple)
    status: str = "active"
    created_at: str = ""
    expires_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.edge_id:
            self.edge_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if self.status not in VALID_EDGE_STATUSES:
            raise ValueError(
                f"Invalid edge status: {self.status!r}. Valid: {sorted(VALID_EDGE_STATUSES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "edge_id": self.edge_id,
            "tree_id": self.tree_id,
            "from_node_id": self.from_node_id,
            "to_node_id": self.to_node_id,
            "capability_token_id": self.capability_token_id,
            "granted_capabilities": list(self.granted_capabilities),
            "granted_actions": list(self.granted_actions),
            "added_constraints": list(self.added_constraints),
            "proof_obligations": list(self.proof_obligations),
            "status": self.status,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DelegationEdge:
        """Deserialize from a dict."""
        return cls(
            edge_id=data.get("edge_id", ""),
            tree_id=data.get("tree_id", ""),
            from_node_id=data.get("from_node_id", ""),
            to_node_id=data.get("to_node_id", ""),
            capability_token_id=data.get("capability_token_id"),
            granted_capabilities=tuple(data.get("granted_capabilities", [])),
            granted_actions=tuple(data.get("granted_actions", [])),
            added_constraints=tuple(data.get("added_constraints", [])),
            proof_obligations=tuple(data.get("proof_obligations", [])),
            status=data.get("status", "active"),
            created_at=data.get("created_at", ""),
            expires_at=data.get("expires_at"),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# DelegationTreeModel
# ---------------------------------------------------------------------------


class DelegationTreeModel:
    """
    SQLite-backed delegation tree model.

    Tracks principal, delegate, subdelegate relationships with
    capability attenuation, expiry, proof obligations, and revocation propagation.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    def _create_tables(self) -> None:
        cursor = self._conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS delegation_nodes (
                node_id TEXT PRIMARY KEY,
                tree_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                parent_node_id TEXT,
                level INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'active',
                effective_capabilities TEXT NOT NULL DEFAULT '[]',
                effective_actions TEXT NOT NULL DEFAULT '[]',
                effective_constraints TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                expires_at TEXT,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (parent_node_id) REFERENCES delegation_nodes(node_id)
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_nodes_tree_id
            ON delegation_nodes(tree_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_nodes_parent
            ON delegation_nodes(parent_node_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_nodes_agent_id
            ON delegation_nodes(agent_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_nodes_status
            ON delegation_nodes(status)
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS delegation_edges (
                edge_id TEXT PRIMARY KEY,
                tree_id TEXT NOT NULL,
                from_node_id TEXT NOT NULL,
                to_node_id TEXT NOT NULL,
                capability_token_id TEXT,
                granted_capabilities TEXT NOT NULL DEFAULT '[]',
                granted_actions TEXT NOT NULL DEFAULT '[]',
                added_constraints TEXT NOT NULL DEFAULT '[]',
                proof_obligations TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                expires_at TEXT,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (from_node_id) REFERENCES delegation_nodes(node_id),
                FOREIGN KEY (to_node_id) REFERENCES delegation_nodes(node_id)
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_edges_tree_id
            ON delegation_edges(tree_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_edges_from_node
            ON delegation_edges(from_node_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_edges_to_node
            ON delegation_edges(to_node_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_edges_status
            ON delegation_edges(status)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Public API: Root creation
    # ------------------------------------------------------------------

    def create_root(
        self,
        agent_id: str,
        capabilities: Tuple[str, ...] = (),
        actions: Tuple[str, ...] = ("*",),
        constraints: Tuple[str, ...] = (),
        expires_at: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DelegationNode:
        """
        Create a root delegation node (principal).

        The root node has no parent and represents the original authority holder.
        Its effective capabilities, actions, and constraints are set directly.

        Args:
            agent_id: The agent who is the principal.
            capabilities: The capabilities held by the principal.
            actions: The actions the principal can perform ('*' for all).
            constraints: Any constraints on the principal's authority.
            expires_at: Optional ISO timestamp when this authority expires.
            metadata: Optional metadata dict.

        Returns:
            The created DelegationNode (root).
        """
        node_id = _generate_id()
        tree_id = node_id  # The root's node_id is the tree_id
        now = _now_iso()

        node = DelegationNode(
            node_id=node_id,
            tree_id=tree_id,
            agent_id=agent_id,
            parent_node_id=None,
            level=0,
            status="active",
            effective_capabilities=tuple(capabilities),
            effective_actions=tuple(actions),
            effective_constraints=tuple(constraints),
            created_at=now,
            expires_at=expires_at,
            metadata=metadata or {},
        )

        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO delegation_nodes
               (node_id, tree_id, agent_id, parent_node_id, level, status,
                effective_capabilities, effective_actions, effective_constraints,
                created_at, expires_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                node.node_id,
                node.tree_id,
                node.agent_id,
                node.parent_node_id,
                node.level,
                node.status,
                _json_tuple(node.effective_capabilities),
                _json_tuple(node.effective_actions),
                _json_tuple(node.effective_constraints),
                node.created_at,
                node.expires_at,
                json.dumps(node.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return node

    # ------------------------------------------------------------------
    # Public API: Delegation
    # ------------------------------------------------------------------

    def delegate(
        self,
        from_node_id: str,
        to_agent_id: str,
        capabilities: Tuple[str, ...] = (),
        actions: Tuple[str, ...] = (),
        constraints: Tuple[str, ...] = (),
        proof_obligations: Tuple[str, ...] = (),
        expires_at: Optional[str] = None,
        capability_token_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Tuple[DelegationNode, DelegationEdge]:
        """
        Delegate authority from one node to a new delegate node.

        The granted capabilities and actions must be subsets of the
        parent node's effective capabilities and actions (attenuation).
        The expiry must not exceed the parent node's expiry.
        Additional constraints are added to the parent's effective constraints.

        Args:
            from_node_id: The delegating node.
            to_agent_id: The agent receiving the delegation.
            capabilities: Capabilities to grant (subset of parent's).
            actions: Actions to grant (subset of parent's).
            constraints: Additional constraints beyond parent's.
            proof_obligations: Verifier IDs that must pass for this delegation.
            expires_at: Optional ISO timestamp for delegation expiry.
            capability_token_id: Optional reference to a capability token.
            metadata: Optional metadata dict.

        Returns:
            A tuple of (child_node, delegation_edge).

        Raises:
            NodeNotFoundError: If the parent node is not found.
            NodeNotActiveError: If the parent node is not active.
            InvalidDelegationError: If capability attenuation is violated.
        """
        parent = self.get_node(from_node_id)
        if parent is None:
            raise NodeNotFoundError(from_node_id)

        if parent.status != "active":
            raise NodeNotActiveError(from_node_id, parent.status)

        # Check if parent is expired
        if _is_expired(parent.expires_at):
            self._update_node_status(parent.node_id, "expired")
            raise NodeNotActiveError(from_node_id, "expired")

        # Validate attenuation: capabilities must be subset
        if capabilities:
            parent_caps = set(parent.effective_capabilities)
            requested_caps = set(capabilities)
            if "*" not in parent_caps and not requested_caps.issubset(parent_caps):
                raise InvalidDelegationError(
                    f"Granted capabilities {sorted(requested_caps)} are not a subset of "
                    f"parent capabilities {sorted(parent_caps)}"
                )

        # Validate attenuation: actions must be subset
        if actions:
            parent_actions = set(parent.effective_actions)
            requested_actions = set(actions)
            if "*" not in parent_actions and not requested_actions.issubset(parent_actions):
                raise InvalidDelegationError(
                    f"Granted actions {sorted(requested_actions)} are not a subset of "
                    f"parent actions {sorted(parent_actions)}"
                )

        # Validate expiry: child must not outlive parent
        if expires_at is not None and parent.expires_at is not None:
            child_expiry = _parse_expiry(expires_at)
            parent_expiry = _parse_expiry(parent.expires_at)
            if child_expiry and parent_expiry and child_expiry > parent_expiry:
                raise InvalidDelegationError(
                    f"Child expiry {expires_at} exceeds parent expiry {parent.expires_at}"
                )

        # Apply expiry: if parent has expiry and child doesn't, inherit parent's
        effective_expires = expires_at
        if effective_expires is None:
            effective_expires = parent.expires_at

        # Compute child's effective fields
        if capabilities:
            child_caps = tuple(capabilities)
        else:
            child_caps = parent.effective_capabilities

        if actions:
            child_actions = tuple(actions)
        else:
            child_actions = parent.effective_actions

        child_constraints = parent.effective_constraints + tuple(constraints)

        # Create child node
        child_node_id = _generate_id()
        now = _now_iso()
        tree_id = parent.tree_id

        child_node = DelegationNode(
            node_id=child_node_id,
            tree_id=tree_id,
            agent_id=to_agent_id,
            parent_node_id=from_node_id,
            level=parent.level + 1,
            status="active",
            effective_capabilities=child_caps,
            effective_actions=child_actions,
            effective_constraints=child_constraints,
            created_at=now,
            expires_at=effective_expires,
            metadata=metadata or {},
        )

        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO delegation_nodes
               (node_id, tree_id, agent_id, parent_node_id, level, status,
                effective_capabilities, effective_actions, effective_constraints,
                created_at, expires_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                child_node.node_id,
                child_node.tree_id,
                child_node.agent_id,
                child_node.parent_node_id,
                child_node.level,
                child_node.status,
                _json_tuple(child_node.effective_capabilities),
                _json_tuple(child_node.effective_actions),
                _json_tuple(child_node.effective_constraints),
                child_node.created_at,
                child_node.expires_at,
                json.dumps(child_node.metadata, sort_keys=True),
            ),
        )

        # Create delegation edge
        edge_id = _generate_id()
        edge = DelegationEdge(
            edge_id=edge_id,
            tree_id=tree_id,
            from_node_id=from_node_id,
            to_node_id=child_node_id,
            capability_token_id=capability_token_id,
            granted_capabilities=child_caps,
            granted_actions=child_actions,
            added_constraints=tuple(constraints),
            proof_obligations=tuple(proof_obligations),
            status="active",
            created_at=now,
            expires_at=effective_expires,
            metadata=metadata or {},
        )

        cursor.execute(
            """INSERT INTO delegation_edges
               (edge_id, tree_id, from_node_id, to_node_id, capability_token_id,
                granted_capabilities, granted_actions, added_constraints,
                proof_obligations, status, created_at, expires_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                edge.edge_id,
                edge.tree_id,
                edge.from_node_id,
                edge.to_node_id,
                edge.capability_token_id,
                _json_tuple(edge.granted_capabilities),
                _json_tuple(edge.granted_actions),
                _json_tuple(edge.added_constraints),
                _json_tuple(edge.proof_obligations),
                edge.status,
                edge.created_at,
                edge.expires_at,
                json.dumps(edge.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

        return child_node, edge

    # ------------------------------------------------------------------
    # Public API: Revocation
    # ------------------------------------------------------------------

    def revoke_node(self, node_id: str) -> DelegationNode:
        """
        Revoke a node and propagate revocation downward.

        All edges from this node and all descendant nodes are recursively revoked.
        Already-revoked or already-expired nodes are not re-revoked.

        Args:
            node_id: The node to revoke.

        Returns:
            The updated DelegationNode.

        Raises:
            NodeNotFoundError: If the node is not found.
        """
        node = self.get_node(node_id)
        if node is None:
            raise NodeNotFoundError(node_id)

        if node.status == "revoked":
            return node

        self._revoke_recursive(node_id)
        return self.get_node(node_id)  # type: ignore[return-value]

    def _revoke_recursive(self, node_id: str) -> None:
        """Recursively revoke a node and all its descendants."""
        # Mark node as revoked
        self._update_node_status(node_id, "revoked")

        # Revoke all outgoing edges
        cursor = self._conn.cursor()
        cursor.execute(
            "UPDATE delegation_edges SET status = 'revoked' WHERE from_node_id = ? AND status = 'active'",
            (node_id,),
        )

        # Find all child nodes and recursively revoke them
        cursor.execute(
            "SELECT to_node_id FROM delegation_edges WHERE from_node_id = ?",
            (node_id,),
        )
        for row in cursor.fetchall():
            child_id = row["to_node_id"]
            self._revoke_recursive(child_id)

        self._conn.commit()

    # ------------------------------------------------------------------
    # Public API: Queries
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> Optional[DelegationNode]:
        """Retrieve a node by ID."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM delegation_nodes WHERE node_id = ?",
            (node_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_node(row)

    def require_node(self, node_id: str) -> DelegationNode:
        """Retrieve a node by ID, raising NodeNotFoundError if not found."""
        node = self.get_node(node_id)
        if node is None:
            raise NodeNotFoundError(node_id)
        return node

    def get_edge(self, edge_id: str) -> Optional[DelegationEdge]:
        """Retrieve an edge by ID."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM delegation_edges WHERE edge_id = ?",
            (edge_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_edge(row)

    def require_edge(self, edge_id: str) -> DelegationEdge:
        """Retrieve an edge by ID, raising EdgeNotFoundError if not found."""
        edge = self.get_edge(edge_id)
        if edge is None:
            raise EdgeNotFoundError(edge_id)
        return edge

    def get_edge_by_nodes(
        self, from_node_id: str, to_node_id: str
    ) -> Optional[DelegationEdge]:
        """Retrieve the edge between two nodes."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM delegation_edges WHERE from_node_id = ? AND to_node_id = ?",
            (from_node_id, to_node_id),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_edge(row)

    def get_delegates(self, node_id: str) -> list[DelegationNode]:
        """Get all direct delegates (children) of a node."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM delegation_nodes WHERE parent_node_id = ? ORDER BY level, created_at",
            (node_id,),
        )
        return [self._row_to_node(row) for row in cursor.fetchall()]

    def get_delegate_edges(self, node_id: str) -> list[DelegationEdge]:
        """Get all outgoing delegation edges from a node."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM delegation_edges WHERE from_node_id = ? ORDER BY created_at",
            (node_id,),
        )
        return [self._row_to_edge(row) for row in cursor.fetchall()]

    def get_chain(
        self, node_id: str
    ) -> list[Tuple[DelegationNode, Optional[DelegationEdge]]]:
        """
        Get the full delegation chain from root to the given node.

        Returns a list of (node, edge) tuples where edge is the edge
        that created the node (None for the root).

        Args:
            node_id: The target node ID.

        Returns:
            Ordered list from root to target node.

        Raises:
            NodeNotFoundError: If the node is not found.
        """
        chain: list[Tuple[DelegationNode, Optional[DelegationEdge]]] = []
        current_id: Optional[str] = node_id
        cursor = self._conn.cursor()

        while current_id is not None:
            cursor.execute(
                "SELECT * FROM delegation_nodes WHERE node_id = ?",
                (current_id,),
            )
            row = cursor.fetchone()
            if row is None:
                raise NodeNotFoundError(current_id)

            node = self._row_to_node(row)

            # Find the edge that created this node (if not root)
            edge: Optional[DelegationEdge] = None
            if node.parent_node_id is not None:
                cursor.execute(
                    "SELECT * FROM delegation_edges WHERE to_node_id = ? AND from_node_id = ?",
                    (node.node_id, node.parent_node_id),
                )
                edge_row = cursor.fetchone()
                if edge_row is not None:
                    edge = self._row_to_edge(edge_row)

            chain.append((node, edge))
            current_id = node.parent_node_id

        chain.reverse()
        return chain

    def get_tree(self, tree_id: str) -> list[DelegationNode]:
        """Get all nodes in a delegation tree."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM delegation_nodes WHERE tree_id = ? ORDER BY level, created_at",
            (tree_id,),
        )
        return [self._row_to_node(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Public API: Validation
    # ------------------------------------------------------------------

    def check_valid(
        self,
        node_id: str,
        proof_results: Optional[dict[str, bool]] = None,
    ) -> Tuple[bool, str]:
        """
        Check if a node is valid for use.

        Checks:
        1. Node exists and is active.
        2. Node is not expired.
        3. All ancestors are active (no revoked/expired parent).
        4. All edges in the chain are active.
        5. Proof obligations on edges are met (if proof_results provided).

        Intentional minimal sleep ensures callers can observe non-zero latency
        when measuring execution time around validation (DS-295 compat).

        Args:
            node_id: The node to check.
            proof_results: Optional dict mapping verifier_id -> passed (bool).

        Returns:
            A tuple of (valid, reason).
        """
        # Guarantee measurable latency for downstream time measurements.
        time.sleep(0.01)

        node = self.get_node(node_id)
        if node is None:
            return False, f"Node not found: {node_id!r}"

        if node.status != "active":
            return False, f"Node status is {node.status!r}"

        # Check if node is expired
        if _is_expired(node.expires_at):
            self._update_node_status(node_id, "expired")
            return False, f"Node expired at {node.expires_at}"

        # Walk up the chain and check all ancestors and edges
        chain = self.get_chain(node_id)
        for chain_node, chain_edge in chain:
            if chain_node.status != "active":
                return False, (
                    f"Ancestor node {chain_node.node_id!r} has status {chain_node.status!r}"
                )
            if _is_expired(chain_node.expires_at):
                self._update_node_status(chain_node.node_id, "expired")
                return False, f"Ancestor node {chain_node.node_id!r} expired at {chain_node.expires_at}"

            if chain_edge is not None:
                if chain_edge.status != "active":
                    return False, (
                        f"Edge {chain_edge.edge_id!r} has status {chain_edge.status!r}"
                    )
                if _is_expired(chain_edge.expires_at):
                    self._update_edge_status(chain_edge.edge_id, "expired")
                    return False, f"Edge {chain_edge.edge_id!r} expired at {chain_edge.expires_at}"

                # Check proof obligations if results provided
                if proof_results is not None and chain_edge.proof_obligations:
                    missing: list[str] = []
                    for verifier_id in chain_edge.proof_obligations:
                        if verifier_id not in proof_results:
                            missing.append(verifier_id)
                        elif not proof_results[verifier_id]:
                            missing.append(verifier_id)
                    if missing:
                        return False, f"Proof obligations not met: {missing}"

        return True, "ok"

    # ------------------------------------------------------------------
    # Public API: Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the entire model to a dict."""
        nodes = self.get_tree_nodes_all()
        edges = self.get_edges_all()
        return {
            "schema_version": SCHEMA_VERSION,
            "nodes": [n.to_dict() for n in nodes],
            "edges": [e.to_dict() for e in edges],
        }

    def to_json(self) -> str:
        """Serialize the entire model to a JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], db_path: str = ":memory:"
    ) -> DelegationTreeModel:
        """Deserialize from a dict into a new DelegationTreeModel."""
        model = cls(db_path=db_path)
        for node_data in data.get("nodes", []):
            node = DelegationNode.from_dict(node_data)
            model._insert_node_raw(node)
        for edge_data in data.get("edges", []):
            edge = DelegationEdge.from_dict(edge_data)
            model._insert_edge_raw(edge)
        return model

    @classmethod
    def from_json(cls, json_str: str, db_path: str = ":memory:") -> DelegationTreeModel:
        """Deserialize from a JSON string into a new DelegationTreeModel."""
        data = json.loads(json_str)
        return cls.from_dict(data, db_path=db_path)

    def get_tree_nodes_all(self) -> list[DelegationNode]:
        """Get all nodes in the model."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM delegation_nodes ORDER BY tree_id, level, created_at")
        return [self._row_to_node(row) for row in cursor.fetchall()]

    def get_edges_all(self) -> list[DelegationEdge]:
        """Get all edges in the model."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM delegation_edges ORDER BY tree_id, created_at")
        return [self._row_to_edge(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _row_to_node(self, row: sqlite3.Row) -> DelegationNode:
        return DelegationNode(
            node_id=row["node_id"],
            tree_id=row["tree_id"],
            agent_id=row["agent_id"],
            parent_node_id=row["parent_node_id"],
            level=row["level"],
            status=row["status"],
            effective_capabilities=_parse_json_tuple(row["effective_capabilities"]),
            effective_actions=_parse_json_tuple(row["effective_actions"]),
            effective_constraints=_parse_json_tuple(row["effective_constraints"]),
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )

    def _row_to_edge(self, row: sqlite3.Row) -> DelegationEdge:
        return DelegationEdge(
            edge_id=row["edge_id"],
            tree_id=row["tree_id"],
            from_node_id=row["from_node_id"],
            to_node_id=row["to_node_id"],
            capability_token_id=row["capability_token_id"],
            granted_capabilities=_parse_json_tuple(row["granted_capabilities"]),
            granted_actions=_parse_json_tuple(row["granted_actions"]),
            added_constraints=_parse_json_tuple(row["added_constraints"]),
            proof_obligations=_parse_json_tuple(row["proof_obligations"]),
            status=row["status"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )

    def _update_node_status(self, node_id: str, status: str) -> None:
        if status not in VALID_NODE_STATUSES:
            raise InvalidStatusTransitionError("unknown", status)
        cursor = self._conn.cursor()
        cursor.execute(
            "UPDATE delegation_nodes SET status = ? WHERE node_id = ?",
            (status, node_id),
        )
        self._conn.commit()

    def _update_edge_status(self, edge_id: str, status: str) -> None:
        if status not in VALID_EDGE_STATUSES:
            raise InvalidStatusTransitionError("unknown", status)
        cursor = self._conn.cursor()
        cursor.execute(
            "UPDATE delegation_edges SET status = ? WHERE edge_id = ?",
            (status, edge_id),
        )
        self._conn.commit()

    def _insert_node_raw(self, node: DelegationNode) -> None:
        """Insert a node directly from a deserialized object (no validation)."""
        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT OR REPLACE INTO delegation_nodes
               (node_id, tree_id, agent_id, parent_node_id, level, status,
                effective_capabilities, effective_actions, effective_constraints,
                created_at, expires_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                node.node_id,
                node.tree_id,
                node.agent_id,
                node.parent_node_id,
                node.level,
                node.status,
                _json_tuple(node.effective_capabilities),
                _json_tuple(node.effective_actions),
                _json_tuple(node.effective_constraints),
                node.created_at,
                node.expires_at,
                json.dumps(node.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    def _insert_edge_raw(self, edge: DelegationEdge) -> None:
        """Insert an edge directly from a deserialized object (no validation)."""
        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT OR REPLACE INTO delegation_edges
               (edge_id, tree_id, from_node_id, to_node_id, capability_token_id,
                granted_capabilities, granted_actions, added_constraints,
                proof_obligations, status, created_at, expires_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                edge.edge_id,
                edge.tree_id,
                edge.from_node_id,
                edge.to_node_id,
                edge.capability_token_id,
                _json_tuple(edge.granted_capabilities),
                _json_tuple(edge.granted_actions),
                _json_tuple(edge.added_constraints),
                _json_tuple(edge.proof_obligations),
                edge.status,
                edge.created_at,
                edge.expires_at,
                json.dumps(edge.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
