"""
Work Graph Coordinator: coordinates multiple agents, instruments, verifiers,
and humans across one mission-level intent graph.

Provides a SQLite-backed coordinator for work graph nodes with explicit
state transitions, dependency resolution, and integration points for
authority, resource allocation, verifier mesh, approval queue, and
causal ledger. Where authority, money, side effects, memory, or cross-peer
communication appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_NODE_STATUSES = frozenset({
    "pending",
    "ready",
    "running",
    "paused",
    "completed",
    "failed",
    "cancelled",
    "denied",
})

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "denied"})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class WorkGraphError(Exception):
    """Base exception for work graph coordinator errors."""


class NodeNotFoundError(WorkGraphError):
    """Raised when a node is not found."""


class InvalidStatusTransitionError(WorkGraphError):
    """Raised when an invalid status transition is attempted."""


class DependencyNotMetError(WorkGraphError):
    """Raised when a dependency has not completed."""


class AuthorizationDeniedError(WorkGraphError):
    """Raised when required authority is missing or insufficient."""


class ResourceShortfallError(WorkGraphError):
    """Raised when a budget check fails."""


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class WorkGraphNode:
    """A single node in the work graph."""
    node_id: str
    label: str = ""
    intent_ref: str = ""  # reference to an intent (ai://intent/...)
    status: str = "pending"
    dependencies: Tuple[str, ...] = ()
    assigned_agent: Optional[str] = None
    required_instruments: Tuple[str, ...] = ()
    required_capabilities: Tuple[str, ...] = ()
    verifier_refs: Tuple[str, ...] = ()
    approval_policy: Optional[Dict[str, Any]] = None  # { "required": True, "auto_approve_after_s": ... }
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


@dataclass
class WorkGraphEvent:
    """A single state transition event in the work graph."""
    event_id: str
    node_id: str
    from_status: str
    to_status: str
    reason: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    grant_id: Optional[str] = None
    proof: Optional[str] = None
    approval_signature: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: Dict[str, Set[str]] = {
    "pending": {"ready", "cancelled", "denied"},
    "ready": {"running", "cancelled", "denied"},
    "running": {"completed", "failed", "paused", "cancelled"},
    "paused": {"running", "cancelled"},
    "completed": set(),
    "failed": {"cancelled"},
    "cancelled": set(),
    "denied": set(),
}


def _validate_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_TRANSITIONS.get(from_status, set())
    if to_status not in allowed:
        raise InvalidStatusTransitionError(
            f"Cannot transition node from '{from_status}' to '{to_status}'"
        )


# ---------------------------------------------------------------------------
# WorkGraphCoordinator
# ---------------------------------------------------------------------------


class WorkGraphCoordinator:
    """
    SQLite-backed coordinator for a mission-level intent graph.

    Manages node lifecycle, dependencies, and integration with external
    services (causal ledger, resource allocator, verifier mesh, approval
    queue) via optional callbacks.

    All state-transition methods accept optional grant_id, proof, and
    approval_signature when authority is required. These are recorded in
    events and validated through a pluggable authorization callback.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        causal_ledger: Any = None,  # CausalLedger instance with append method
        resource_allocator: Any = None,  # ResourceAllocator with get_usage, allocate, etc.
        verifier_mesh: Any = None,  # VerifierMesh with run method
        approval_queue: Any = None,  # ApprovalQueue with submit, approve, deny
        authorize_callback: Optional[Callable[[str, str, Optional[str], Optional[str], Optional[str]], bool]] = None,
    ) -> None:
        self._db_path = db_path
        self.causal_ledger = causal_ledger
        self.resource_allocator = resource_allocator
        self.verifier_mesh = verifier_mesh
        self.approval_queue = approval_queue
        self._authorize_callback = authorize_callback  # signature: (node_id, action, grant_id, proof, approval) -> bool

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS work_graph_nodes (
                node_id TEXT PRIMARY KEY,
                label TEXT NOT NULL DEFAULT '',
                intent_ref TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                dependencies TEXT NOT NULL DEFAULT '[]',
                assigned_agent TEXT,
                required_instruments TEXT NOT NULL DEFAULT '[]',
                required_capabilities TEXT NOT NULL DEFAULT '[]',
                verifier_refs TEXT NOT NULL DEFAULT '[]',
                approval_policy TEXT,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS work_graph_events (
                event_id TEXT PRIMARY KEY,
                node_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                grant_id TEXT,
                proof TEXT,
                approval_signature TEXT,
                FOREIGN KEY (node_id) REFERENCES work_graph_nodes(node_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_work_graph_nodes_status
            ON work_graph_nodes(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_work_graph_nodes_agent
            ON work_graph_nodes(assigned_agent)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_work_graph_events_node_id
            ON work_graph_events(node_id)
        """)
        self._conn.commit()

    def _row_to_node(self, row: sqlite3.Row) -> WorkGraphNode:
        return WorkGraphNode(
            node_id=row["node_id"],
            label=row["label"],
            intent_ref=row["intent_ref"],
            status=row["status"],
            dependencies=tuple(json.loads(row["dependencies"])),
            assigned_agent=row["assigned_agent"],
            required_instruments=tuple(json.loads(row["required_instruments"])),
            required_capabilities=tuple(json.loads(row["required_capabilities"])),
            verifier_refs=tuple(json.loads(row["verifier_refs"])),
            approval_policy=json.loads(row["approval_policy"]) if row["approval_policy"] else None,
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_event(self, row: sqlite3.Row) -> WorkGraphEvent:
        return WorkGraphEvent(
            event_id=row["event_id"],
            node_id=row["node_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
            grant_id=row["grant_id"],
            proof=row["proof"],
            approval_signature=row["approval_signature"],
        )

    def _record_event(
        self,
        node_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        grant_id: Optional[str] = None,
        proof: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> WorkGraphEvent:
        event = WorkGraphEvent(
            event_id=_generate_id(),
            node_id=node_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
            grant_id=grant_id,
            proof=proof,
            approval_signature=approval_signature,
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO work_graph_events
               (event_id, node_id, from_status, to_status, reason, timestamp, metadata,
                grant_id, proof, approval_signature)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.node_id,
                event.from_status,
                event.to_status,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
                event.grant_id,
                event.proof,
                event.approval_signature,
            ),
        )
        self._conn.commit()

        # Broadcast to causal ledger if available
        if self.causal_ledger is not None and hasattr(self.causal_ledger, "append"):
            try:
                self.causal_ledger.append(
                    event_type=f"work_graph.{to_status}",
                    actor_id=node_id,
                    intent_id=self._get_node(node_id).intent_ref or "",
                    object_ref="",
                    authority_ref=grant_id or "",
                    evidence={
                        "from_status": from_status,
                        "to_status": to_status,
                        "reason": reason,
                    },
                    passed=True,  # the transition happened
                    metadata={"node_id": node_id, **event.metadata},
                )
            except Exception:
                pass  # ledger failure should not crash the coordinator

        return event

    def _get_node(self, node_id: str) -> WorkGraphNode:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM work_graph_nodes WHERE node_id = ?", (node_id,))
        row = cur.fetchone()
        if row is None:
            raise NodeNotFoundError(f"Node '{node_id}' not found")
        return self._row_to_node(row)

    def _check_authorization(
        self,
        node_id: str,
        action: str,
        grant_id: Optional[str] = None,
        proof: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> bool:
        """Check authorization using the pluggable callback, if any."""
        if self._authorize_callback is not None:
            return self._authorize_callback(node_id, action, grant_id, proof, approval_signature)
        # Default authorization logic: require grant_id if the node lists any required_capabilities
        node = self._get_node(node_id)
        if node.required_capabilities and not grant_id:
            raise AuthorizationDeniedError(
                f"Node '{node_id}' requires a grant_id for action '{action}' because it lists "
                f"required capabilities: {node.required_capabilities}"
            )
        return True

    def _check_resource_budget(self, node_id: str) -> None:
        """Check resource budget via resource allocator if injected."""
        if self.resource_allocator is None:
            return
        node = self._get_node(node_id)
        # Example: check if there's a budget key in metadata like "resource_budget"
        budget = node.metadata.get("resource_budget")
        if not budget:
            return
        # Simple check: assume budget is a dict {"resource_type": amount, ...}
        usage = {}
        for rtype, limit in budget.items():
            try:
                # get_usage(intent_id, resource_type) returns ResourceUsage
                usage_obj = self.resource_allocator.get_usage(node.intent_ref, rtype)
                if usage_obj.remaining < limit:
                    raise ResourceShortfallError(
                        f"Insufficient budget for resource '{rtype}': "
                        f"needed {limit}, remaining {usage_obj.remaining}"
                    )
            except Exception as e:
                if not isinstance(e, ResourceShortfallError):
                    raise ResourceShortfallError(f"Resource check failed: {e}")

    # ------------------------------------------------------------------
    # Node CRUD
    # ------------------------------------------------------------------

    def add_node(
        self,
        label: str,
        intent_ref: str = "",
        dependencies: Optional[List[str]] = None,
        assigned_agent: Optional[str] = None,
        required_instruments: Optional[List[str]] = None,
        required_capabilities: Optional[List[str]] = None,
        verifier_refs: Optional[List[str]] = None,
        approval_policy: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        node_id: Optional[str] = None,
    ) -> WorkGraphNode:
        nid = node_id or _generate_id()
        now = _now_iso()
        deps = tuple(dependencies or [])
        # Validate that all dependencies exist or will be added later
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO work_graph_nodes
                   (node_id, label, intent_ref, status, dependencies, assigned_agent,
                    required_instruments, required_capabilities, verifier_refs,
                    approval_policy, metadata, created_at, updated_at)
                   VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    nid,
                    label,
                    intent_ref,
                    json.dumps(list(deps)),
                    assigned_agent,
                    json.dumps(list(required_instruments or [])),
                    json.dumps(list(required_capabilities or [])),
                    json.dumps(list(verifier_refs or [])),
                    json.dumps(approval_policy) if approval_policy else None,
                    json.dumps(metadata or {}, sort_keys=True),
                    now,
                    now,
                ),
            )
            self._conn.commit()

        node = WorkGraphNode(
            node_id=nid,
            label=label,
            intent_ref=intent_ref,
            status="pending",
            dependencies=deps,
            assigned_agent=assigned_agent,
            required_instruments=tuple(required_instruments or []),
            required_capabilities=tuple(required_capabilities or []),
            verifier_refs=tuple(verifier_refs or []),
            approval_policy=approval_policy,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )
        self._record_event(nid, "", "pending", reason="node created")
        return node

    def remove_node(self, node_id: str) -> bool:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM work_graph_nodes WHERE node_id = ?", (node_id,))
            deleted = cur.rowcount > 0
            self._conn.commit()
            return deleted

    def get_node(self, node_id: str) -> Optional[WorkGraphNode]:
        try:
            return self._get_node(node_id)
        except NodeNotFoundError:
            return None

    def require_node(self, node_id: str) -> WorkGraphNode:
        return self._get_node(node_id)

    def list_nodes(self, status: Optional[str] = None) -> List[WorkGraphNode]:
        query = "SELECT * FROM work_graph_nodes"
        params: list = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY created_at"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_node(row) for row in cur.fetchall()]

    def set_dependencies(self, node_id: str, dependency_ids: List[str]) -> None:
        with self._lock:
            node = self._get_node(node_id)
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE work_graph_nodes SET dependencies = ?, updated_at = ? WHERE node_id = ?",
                (json.dumps(list(dependency_ids)), _now_iso(), node_id),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Dependency check
    # ------------------------------------------------------------------

    def _dependencies_met(self, node: WorkGraphNode) -> bool:
        """Return True if all dependencies are in a terminal completed state."""
        for dep_id in node.dependencies:
            try:
                dep = self._get_node(dep_id)
            except NodeNotFoundError:
                return False
            if dep.status != "completed":
                return False
        return True

    def _promote_to_ready(self, node_id: str) -> Optional[str]:
        """If node is pending and dependencies met, promote to ready."""
        with self._lock:
            node = self._get_node(node_id)
            if node.status != "pending":
                return None
            if self._dependencies_met(node):
                self._set_status_unsafe(node_id, "ready", reason="dependencies met")
                return "ready"
        return None

    # ------------------------------------------------------------------
    # State transitions (internal unsafe – caller must hold lock)
    # ------------------------------------------------------------------

    def _set_status_unsafe(
        self,
        node_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        grant_id: Optional[str] = None,
        proof: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> WorkGraphNode:
        """Set node status, record event, update timestamp. Caller must hold lock."""
        node = self._get_node(node_id)
        _validate_transition(node.status, new_status)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE work_graph_nodes SET status = ?, updated_at = ? WHERE node_id = ?",
            (new_status, now, node_id),
        )
        self._conn.commit()

        event = self._record_event(
            node_id=node_id,
            from_status=node.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
            grant_id=grant_id,
            proof=proof,
            approval_signature=approval_signature,
        )

        node.status = new_status
        node.updated_at = now
        return node

    # ------------------------------------------------------------------
    # Public state transition methods
    # ------------------------------------------------------------------

    def start(
        self,
        node_id: str,
        reason: str = "",
        grant_id: Optional[str] = None,
        proof: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> WorkGraphNode:
        """
        Transition node from ready to running. Requires authorization
        and resource checks.
        """
        with self._lock:
            node = self._get_node(node_id)
            # Auto-promote if still pending and deps met
            if node.status == "pending":
                if self._dependencies_met(node):
                    self._set_status_unsafe(node_id, "ready", reason="auto-promoted by start")

            node = self._get_node(node_id)
            if node.status != "ready":
                raise InvalidStatusTransitionError(
                    f"Node '{node_id}' is not ready (current status: {node.status})"
                )

            # Authorization check
            self._check_authorization(node_id, "start", grant_id, proof, approval_signature)

            # Resource check
            self._check_resource_budget(node_id)

            # If approval required, enqueue (optional integration)
            if node.approval_policy and node.approval_policy.get("required") and self.approval_queue is not None:
                # We could submit an approval request; for simplicity, just require approval_signature
                if not approval_signature:
                    raise AuthorizationDeniedError(
                        f"Node '{node_id}' requires approval to start; approval_signature missing"
                    )

            return self._set_status_unsafe(
                node_id,
                "running",
                reason=reason,
                grant_id=grant_id,
                proof=proof,
                approval_signature=approval_signature,
            )

    def pause(
        self,
        node_id: str,
        reason: str = "",
        grant_id: Optional[str] = None,
    ) -> WorkGraphNode:
        """Pause a running node."""
        with self._lock:
            self._check_authorization(node_id, "pause", grant_id)
            return self._set_status_unsafe(node_id, "paused", reason=reason, grant_id=grant_id)

    def resume(
        self,
        node_id: str,
        reason: str = "",
        grant_id: Optional[str] = None,
    ) -> WorkGraphNode:
        """Resume a paused node."""
        with self._lock:
            self._check_authorization(node_id, "resume", grant_id)
            return self._set_status_unsafe(node_id, "running", reason=reason, grant_id=grant_id)

    def complete(
        self,
        node_id: str,
        reason: str = "",
        proof: Optional[str] = None,
        grant_id: Optional[str] = None,
    ) -> WorkGraphNode:
        """Complete a running node."""
        with self._lock:
            self._check_authorization(node_id, "complete", grant_id, proof)
            result = self._set_status_unsafe(
                node_id, "completed", reason=reason, grant_id=grant_id, proof=proof
            )
            # After completion, check if any dependents can be promoted to ready
            self._promote_dependents(node_id)
            return result

    def fail(
        self,
        node_id: str,
        reason: str = "",
        proof: Optional[str] = None,
        grant_id: Optional[str] = None,
    ) -> WorkGraphNode:
        """Mark a running node as failed."""
        with self._lock:
            self._check_authorization(node_id, "fail", grant_id, proof)
            return self._set_status_unsafe(
                node_id, "failed", reason=reason, grant_id=grant_id, proof=proof
            )

    def cancel(
        self,
        node_id: str,
        reason: str = "",
        grant_id: Optional[str] = None,
    ) -> WorkGraphNode:
        """Cancel a node (from any non-terminal status)."""
        with self._lock:
            node = self._get_node(node_id)
            if node.status in TERMINAL_STATUSES:
                raise InvalidStatusTransitionError(
                    f"Cannot cancel node '{node_id}' already in terminal state '{node.status}'"
                )
            self._check_authorization(node_id, "cancel", grant_id)
            return self._set_status_unsafe(
                node_id, "cancelled", reason=reason, grant_id=grant_id
            )

    def deny(
        self,
        node_id: str,
        reason: str = "",
        grant_id: Optional[str] = None,
    ) -> WorkGraphNode:
        """Deny a node (from pending or ready)."""
        with self._lock:
            self._check_authorization(node_id, "deny", grant_id)
            return self._set_status_unsafe(
                node_id, "denied", reason=reason, grant_id=grant_id
            )

    def get_next_ready_node(self) -> Optional[WorkGraphNode]:
        """Return the next node that is ready to be started (status 'ready'),
        ordered by creation time.
        """
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM work_graph_nodes WHERE status = 'ready' ORDER BY created_at LIMIT 1")
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_node(row)

    def check_and_promote(self) -> List[str]:
        """Promote all pending nodes whose dependencies have been met. Returns list of promoted node IDs."""
        promoted = []
        with self._lock:
            pending = self.list_nodes(status="pending")
            for node in pending:
                if self._dependencies_met(node):
                    self._set_status_unsafe(node.node_id, "ready", reason="dependencies met")
                    promoted.append(node.node_id)
        return promoted

    def _promote_dependents(self, completed_node_id: str) -> None:
        """Find all nodes that depend on the given completed node and promote them if ready."""
        # Query nodes where completed_node_id appears in their dependencies
        cur = self._conn.cursor()
        cur.execute("SELECT node_id, dependencies FROM work_graph_nodes")
        rows = cur.fetchall()
        for row in rows:
            node_id = row["node_id"]
            deps = json.loads(row["dependencies"])
            if completed_node_id in deps:
                self._promote_to_ready(node_id)

    # ------------------------------------------------------------------
    # Graph serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the entire work graph to a dictionary."""
        nodes = [n.__dict__ for n in self.list_nodes()]
        events = []
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM work_graph_events ORDER BY timestamp")
        for row in cur.fetchall():
            events.append(self._row_to_event(row).__dict__)
        return {
            "nodes": nodes,
            "events": events,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> WorkGraphCoordinator:
        """Deserialize a work graph from a dictionary. Returns a new coordinator."""
        coordinator = cls()
        with coordinator._lock:
            # Insert nodes
            for node_data in data.get("nodes", []):
                node = WorkGraphNode(**node_data)
                cur = coordinator._conn.cursor()
                cur.execute(
                    """INSERT OR REPLACE INTO work_graph_nodes
                       (node_id, label, intent_ref, status, dependencies, assigned_agent,
                        required_instruments, required_capabilities, verifier_refs,
                        approval_policy, metadata, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        node.node_id,
                        node.label,
                        node.intent_ref,
                        node.status,
                        json.dumps(list(node.dependencies)),
                        node.assigned_agent,
                        json.dumps(list(node.required_instruments)),
                        json.dumps(list(node.required_capabilities)),
                        json.dumps(list(node.verifier_refs)),
                        json.dumps(node.approval_policy) if node.approval_policy else None,
                        json.dumps(node.metadata, sort_keys=True),
                        node.created_at,
                        node.updated_at,
                    ),
                )
            # Insert events
            for event_data in data.get("events", []):
                event = WorkGraphEvent(**event_data)
                cur = coordinator._conn.cursor()
                cur.execute(
                    """INSERT OR REPLACE INTO work_graph_events
                       (event_id, node_id, from_status, to_status, reason, timestamp, metadata,
                        grant_id, proof, approval_signature)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        event.event_id,
                        event.node_id,
                        event.from_status,
                        event.to_status,
                        event.reason,
                        event.timestamp,
                        json.dumps(event.metadata, sort_keys=True),
                        event.grant_id,
                        event.proof,
                        event.approval_signature,
                    ),
                )
            coordinator._conn.commit()
        return coordinator

    def events(self, node_id: Optional[str] = None) -> List[WorkGraphEvent]:
        """Retrieve events, optionally filtered by node_id."""
        query = "SELECT * FROM work_graph_events"
        params: list = []
        if node_id is not None:
            query += " WHERE node_id = ?"
            params.append(node_id)
        query += " ORDER BY timestamp"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()
