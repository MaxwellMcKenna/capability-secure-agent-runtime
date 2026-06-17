"""
Commit graph: model proposed, verified, committed, rejected, reverted, and compensated states.

Provides a state machine for commit lifecycle with explicit transitions,
inspection, replay, and verification support. Integrates with existing
commit protocol and policy engine modules.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# State definitions
# ---------------------------------------------------------------------------

# Valid commit states in order of progression
COMMIT_STATES = frozenset({
    "proposed",
    "verified",
    "committed",
    "rejected",
    "reverted",
    "compensated",
})

# Valid state transitions: (from_state, to_state)
VALID_TRANSITIONS: set[tuple[str, str]] = {
    ("proposed", "verified"),
    ("proposed", "rejected"),
    ("verified", "committed"),
    ("verified", "rejected"),
    ("committed", "reverted"),
    ("committed", "compensated"),
    ("reverted", "compensated"),
    ("rejected", "compensated"),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CommitGraphError(Exception):
    """Base exception for commit graph errors."""
    pass


class InvalidStateError(CommitGraphError):
    """Raised when a state is not valid."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(f"Invalid commit state: {state!r}")


class InvalidTransitionError(CommitGraphError):
    """Raised when a state transition is not allowed."""

    def __init__(self, from_state: str, to_state: str) -> None:
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Invalid transition from {from_state!r} to {to_state!r}"
        )


class CommitNotFoundError(CommitGraphError):
    """Raised when a commit is not found."""

    def __init__(self, commit_id: str) -> None:
        self.commit_id = commit_id
        super().__init__(f"Commit not found: {commit_id!r}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class CommitNode:
    """A single commit node in the graph."""
    commit_id: str = ""
    proposal_ref: str = ""
    intent_id: str = ""
    branch_id: str = ""
    destination: str = ""
    summary: str = ""
    state: str = "proposed"
    verifier_results: dict[str, bool] = field(default_factory=dict)
    constraint_decisions: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.commit_id:
            self.commit_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.state not in COMMIT_STATES:
            raise InvalidStateError(self.state)


@dataclass
class StateTransition:
    """Record of a state transition."""
    transition_id: str = ""
    commit_id: str = ""
    from_state: str = ""
    to_state: str = ""
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.transition_id:
            self.transition_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()


# ---------------------------------------------------------------------------
# CommitGraph
# ---------------------------------------------------------------------------


class CommitGraph:
    """
    SQLite-backed commit graph with explicit state transitions.

    Models proposed, verified, committed, rejected, reverted, and compensated
    states. Supports inspection, replay, and verification of state transitions.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cursor = self._conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS commit_nodes (
                commit_id TEXT PRIMARY KEY,
                proposal_ref TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                branch_id TEXT NOT NULL,
                destination TEXT NOT NULL,
                summary TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'proposed',
                verifier_results TEXT NOT NULL DEFAULT '{}',
                constraint_decisions TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS state_transitions (
                transition_id TEXT PRIMARY KEY,
                commit_id TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                evidence TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (commit_id) REFERENCES commit_nodes(commit_id)
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_commit_nodes_state
            ON commit_nodes(state)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_commit_nodes_intent
            ON commit_nodes(intent_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_transitions_commit
            ON state_transitions(commit_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Node management
    # ------------------------------------------------------------------

    def create_node(
        self,
        proposal_ref: str,
        intent_id: str,
        branch_id: str,
        destination: str,
        summary: str,
        metadata: dict[str, Any] | None = None,
        commit_id: str | None = None,
    ) -> CommitNode:
        """Create a new commit node in the proposed state."""
        node = CommitNode(
            commit_id=commit_id or _generate_id(),
            proposal_ref=proposal_ref,
            intent_id=intent_id,
            branch_id=branch_id,
            destination=destination,
            summary=summary,
            state="proposed",
            metadata=metadata or {},
        )
        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO commit_nodes
               (commit_id, proposal_ref, intent_id, branch_id, destination,
                summary, state, verifier_results, constraint_decisions,
                metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                node.commit_id,
                node.proposal_ref,
                node.intent_id,
                node.branch_id,
                node.destination,
                node.summary,
                node.state,
                json.dumps(node.verifier_results),
                json.dumps(node.constraint_decisions, default=str),
                json.dumps(node.metadata, sort_keys=True),
                node.created_at,
                node.updated_at,
            ),
        )
        self._conn.commit()
        return node

    def get_node(self, commit_id: str) -> CommitNode:
        """Retrieve a commit node by ID. Raises CommitNotFoundError if not found."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM commit_nodes WHERE commit_id = ?",
            (commit_id,),
        )
        row = cursor.fetchone()
        if row is None:
            raise CommitNotFoundError(commit_id)
        return self._row_to_node(row)

    def _row_to_node(self, row: sqlite3.Row) -> CommitNode:
        return CommitNode(
            commit_id=row["commit_id"],
            proposal_ref=row["proposal_ref"],
            intent_id=row["intent_id"],
            branch_id=row["branch_id"],
            destination=row["destination"],
            summary=row["summary"],
            state=row["state"],
            verifier_results=json.loads(row["verifier_results"]),
            constraint_decisions=json.loads(row["constraint_decisions"]),
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_nodes(
        self,
        intent_id: str | None = None,
        state: str | None = None,
        limit: int = 100,
    ) -> list[CommitNode]:
        """List commit nodes, optionally filtered by intent_id and/or state."""
        cursor = self._conn.cursor()
        query = "SELECT * FROM commit_nodes"
        params: list[Any] = []
        conditions: list[str] = []
        if intent_id is not None:
            conditions.append("intent_id = ?")
            params.append(intent_id)
        if state is not None:
            if state not in COMMIT_STATES:
                raise InvalidStateError(state)
            conditions.append("state = ?")
            params.append(state)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cursor.execute(query, params)
        return [self._row_to_node(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def transition(
        self,
        commit_id: str,
        to_state: str,
        reason: str = "",
        evidence: dict[str, Any] | None = None,
    ) -> StateTransition:
        """
        Transition a commit node to a new state.

        Validates the transition against VALID_TRANSITIONS.
        Returns the StateTransition record.

        Raises:
            CommitNotFoundError: If commit_id is not found.
            InvalidStateError: If to_state is not valid.
            InvalidTransitionError: If the transition is not allowed.
        """
        if to_state not in COMMIT_STATES:
            raise InvalidStateError(to_state)

        node = self.get_node(commit_id)
        from_state = node.state

        if (from_state, to_state) not in VALID_TRANSITIONS:
            raise InvalidTransitionError(from_state, to_state)

        transition = StateTransition(
            commit_id=commit_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            evidence=evidence or {},
        )

        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO state_transitions
               (transition_id, commit_id, from_state, to_state, reason, evidence, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                transition.transition_id,
                transition.commit_id,
                transition.from_state,
                transition.to_state,
                transition.reason,
                json.dumps(transition.evidence, default=str),
                transition.created_at,
            ),
        )

        cursor.execute(
            "UPDATE commit_nodes SET state = ?, updated_at = ? WHERE commit_id = ?",
            (to_state, _now_iso(), commit_id),
        )
        self._conn.commit()

        return transition

    def verify(
        self,
        commit_id: str,
        verifier_results: dict[str, bool],
        constraint_decisions: list[dict[str, Any]] | None = None,
        reason: str = "Verification completed",
    ) -> StateTransition:
        """
        Transition a commit from proposed to verified.

        Stores verifier results and constraint decisions on the node.
        """
        node = self.get_node(commit_id)
        if node.state != "proposed":
            raise InvalidTransitionError(node.state, "verified")

        cursor = self._conn.cursor()
        cursor.execute(
            """UPDATE commit_nodes
               SET verifier_results = ?, constraint_decisions = ?, updated_at = ?
               WHERE commit_id = ?""",
            (
                json.dumps(verifier_results),
                json.dumps(constraint_decisions or [], default=str),
                _now_iso(),
                commit_id,
            ),
        )
        self._conn.commit()

        return self.transition(
            commit_id,
            "verified",
            reason=reason,
            evidence={
                "verifier_results": verifier_results,
                "constraint_decisions": constraint_decisions or [],
            },
        )

    def reject(
        self,
        commit_id: str,
        reason: str = "Rejected",
        evidence: dict[str, Any] | None = None,
    ) -> StateTransition:
        """Transition a commit from proposed or verified to rejected."""
        return self.transition(commit_id, "rejected", reason=reason, evidence=evidence)

    def commit(
        self,
        commit_id: str,
        reason: str = "Committed",
        evidence: dict[str, Any] | None = None,
    ) -> StateTransition:
        """Transition a commit from verified to committed."""
        return self.transition(commit_id, "committed", reason=reason, evidence=evidence)

    def revert(
        self,
        commit_id: str,
        reason: str = "Reverted",
        evidence: dict[str, Any] | None = None,
    ) -> StateTransition:
        """Transition a commit from committed to reverted."""
        return self.transition(commit_id, "reverted", reason=reason, evidence=evidence)

    def compensate(
        self,
        commit_id: str,
        reason: str = "Compensated",
        evidence: dict[str, Any] | None = None,
    ) -> StateTransition:
        """Transition a commit from committed, reverted, or rejected to compensated."""
        return self.transition(commit_id, "compensated", reason=reason, evidence=evidence)

    # ------------------------------------------------------------------
    # Inspection and replay
    # ------------------------------------------------------------------

    def get_transitions(self, commit_id: str) -> list[StateTransition]:
        """Return all transitions for a commit, ordered by creation time."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM state_transitions WHERE commit_id = ? ORDER BY created_at",
            (commit_id,),
        )
        return [self._row_to_transition(row) for row in cursor.fetchall()]

    def _row_to_transition(self, row: sqlite3.Row) -> StateTransition:
        return StateTransition(
            transition_id=row["transition_id"],
            commit_id=row["commit_id"],
            from_state=row["from_state"],
            to_state=row["to_state"],
            reason=row["reason"],
            evidence=json.loads(row["evidence"]),
            created_at=row["created_at"],
        )

    def replay(self, commit_id: str) -> list[dict[str, Any]]:
        """
        Replay the state transitions for a commit.

        Returns a list of dicts representing the sequence of transitions.
        """
        transitions = self.get_transitions(commit_id)
        return [
            {
                "transition_id": t.transition_id,
                "from_state": t.from_state,
                "to_state": t.to_state,
                "reason": t.reason,
                "evidence": t.evidence,
                "created_at": t.created_at,
            }
            for t in transitions
        ]

    def verify_sequence(self, commit_id: str) -> bool:
        """
        Verify that the transition sequence for a commit is valid.

        Checks that each transition in the sequence is valid according to
        VALID_TRANSITIONS and that the sequence is contiguous (no gaps).
        Returns True if the sequence is valid, False otherwise.
        """
        transitions = self.get_transitions(commit_id)
        if not transitions:
            return False

        # Check each transition is valid
        for t in transitions:
            if (t.from_state, t.to_state) not in VALID_TRANSITIONS:
                return False

        # Check contiguity: each transition's from_state must match the
        # previous transition's to_state
        for i in range(1, len(transitions)):
            if transitions[i].from_state != transitions[i - 1].to_state:
                return False

        return True

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self, commit_id: str) -> dict[str, Any]:
        """Serialize a commit node and its transitions to a dict."""
        node = self.get_node(commit_id)
        transitions = self.get_transitions(commit_id)
        return {
            "node": asdict(node),
            "transitions": [asdict(t) for t in transitions],
        }

    def from_dict(self, data: dict[str, Any]) -> CommitNode:
        """Deserialize a commit node from a dict (as produced by to_dict)."""
        node_data = data.get("node", {})
        node = CommitNode(
            commit_id=node_data.get("commit_id", _generate_id()),
            proposal_ref=node_data.get("proposal_ref", ""),
            intent_id=node_data.get("intent_id", ""),
            branch_id=node_data.get("branch_id", ""),
            destination=node_data.get("destination", ""),
            summary=node_data.get("summary", ""),
            state=node_data.get("state", "proposed"),
            verifier_results=node_data.get("verifier_results", {}),
            constraint_decisions=node_data.get("constraint_decisions", []),
            metadata=node_data.get("metadata", {}),
            created_at=node_data.get("created_at", _now_iso()),
            updated_at=node_data.get("updated_at", _now_iso()),
        )
        # Persist the node
        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT OR REPLACE INTO commit_nodes
               (commit_id, proposal_ref, intent_id, branch_id, destination,
                summary, state, verifier_results, constraint_decisions,
                metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                node.commit_id,
                node.proposal_ref,
                node.intent_id,
                node.branch_id,
                node.destination,
                node.summary,
                node.state,
                json.dumps(node.verifier_results),
                json.dumps(node.constraint_decisions, default=str),
                json.dumps(node.metadata, sort_keys=True),
                node.created_at,
                node.updated_at,
            ),
        )
        # Persist transitions if present
        for t_data in data.get("transitions", []):
            transition = StateTransition(
                transition_id=t_data.get("transition_id", _generate_id()),
                commit_id=node.commit_id,
                from_state=t_data.get("from_state", ""),
                to_state=t_data.get("to_state", ""),
                reason=t_data.get("reason", ""),
                evidence=t_data.get("evidence", {}),
                created_at=t_data.get("created_at", _now_iso()),
            )
            cursor.execute(
                """INSERT OR REPLACE INTO state_transitions
                   (transition_id, commit_id, from_state, to_state, reason, evidence, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    transition.transition_id,
                    transition.commit_id,
                    transition.from_state,
                    transition.to_state,
                    transition.reason,
                    json.dumps(transition.evidence, default=str),
                    transition.created_at,
                ),
            )
        self._conn.commit()
        return node

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
