"""
Commit protocol for branch-based commits with verifier gating.

Provides CommitProposal, CommitDecision, CommitRecord dataclasses and
a SQLite-backed CommitProtocol that integrates with ShadowWorld,
VerifierMesh, and ConstraintField for safe, verifiable commits.
"""

from __future__ import annotations

import json
import sqlite3
import shutil
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class CommitProposal:
    """A proposal to commit a branch to a destination."""
    proposal_id: str = ""
    intent_id: str = ""
    branch_id: str = ""
    destination: str = ""
    summary: str = ""
    required_verifiers: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"  # pending, evaluating, approved, rejected, committed
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.proposal_id:
            self.proposal_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class CommitDecision:
    """Decision record for a commit proposal evaluation."""
    decision_id: str = ""
    proposal_id: str = ""
    allowed: bool = False
    reason: str = ""
    verifier_results: dict[str, bool] = field(default_factory=dict)
    constraint_decisions: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.decision_id:
            self.decision_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class CommitRecord:
    """Record of a completed commit."""
    record_id: str = ""
    proposal_id: str = ""
    branch_id: str = ""
    destination: str = ""
    summary: str = ""
    committed_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.record_id:
            self.record_id = _generate_id()
        if not self.committed_at:
            self.committed_at = _now_iso()


# ---------------------------------------------------------------------------
# CommitProtocol
# ---------------------------------------------------------------------------


class CommitProtocol:
    """
    SQLite-backed commit protocol with verifier gating.

    Integrates with ShadowWorld for branch management, VerifierMesh for
    verifier execution, and ConstraintField for policy evaluation.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        shadow_world: Any = None,
        verifier_mesh: Any = None,
        constraint_field: Any = None,
    ) -> None:
        self._db_path = str(db_path)
        self._shadow_world = shadow_world
        self._verifier_mesh = verifier_mesh
        self._constraint_field = constraint_field
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cursor = self._conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS commit_proposals (
                proposal_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                branch_id TEXT NOT NULL,
                destination TEXT NOT NULL,
                summary TEXT NOT NULL,
                required_verifiers TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS commit_decisions (
                decision_id TEXT PRIMARY KEY,
                proposal_id TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                verifier_results TEXT NOT NULL DEFAULT '{}',
                constraint_decisions TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (proposal_id) REFERENCES commit_proposals(proposal_id)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS commit_records (
                record_id TEXT PRIMARY KEY,
                proposal_id TEXT NOT NULL,
                branch_id TEXT NOT NULL,
                destination TEXT NOT NULL,
                summary TEXT NOT NULL,
                committed_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (proposal_id) REFERENCES commit_proposals(proposal_id)
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_proposals_status
            ON commit_proposals(status)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_proposals_intent
            ON commit_proposals(intent_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_decisions_proposal
            ON commit_decisions(proposal_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_records_proposal
            ON commit_records(proposal_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Proposals
    # ------------------------------------------------------------------

    def propose(
        self,
        intent_id: str,
        branch_id: str,
        destination: str,
        summary: str,
        required_verifiers: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CommitProposal:
        """Create a new commit proposal."""
        proposal = CommitProposal(
            intent_id=intent_id,
            branch_id=branch_id,
            destination=destination,
            summary=summary,
            required_verifiers=required_verifiers or [],
            metadata=metadata or {},
            status="pending",
        )
        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO commit_proposals
               (proposal_id, intent_id, branch_id, destination, summary,
                required_verifiers, metadata, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                proposal.proposal_id,
                proposal.intent_id,
                proposal.branch_id,
                proposal.destination,
                proposal.summary,
                json.dumps(proposal.required_verifiers),
                json.dumps(proposal.metadata, sort_keys=True),
                proposal.status,
                proposal.created_at,
                proposal.updated_at,
            ),
        )
        self._conn.commit()
        return proposal

    def get_proposal(self, proposal_id: str) -> CommitProposal | None:
        """Retrieve a proposal by ID."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM commit_proposals WHERE proposal_id = ?",
            (proposal_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_proposal(row)

    def _row_to_proposal(self, row: sqlite3.Row) -> CommitProposal:
        return CommitProposal(
            proposal_id=row["proposal_id"],
            intent_id=row["intent_id"],
            branch_id=row["branch_id"],
            destination=row["destination"],
            summary=row["summary"],
            required_verifiers=json.loads(row["required_verifiers"]),
            metadata=json.loads(row["metadata"]),
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_proposals(
        self,
        intent_id: str | None = None,
        status: str | None = None,
    ) -> list[CommitProposal]:
        """List proposals, optionally filtered by intent_id and/or status."""
        cursor = self._conn.cursor()
        query = "SELECT * FROM commit_proposals"
        params: list[Any] = []
        conditions: list[str] = []
        if intent_id is not None:
            conditions.append("intent_id = ?")
            params.append(intent_id)
        if status is not None:
            conditions.append("status = ?")
            params.append(status)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC"
        cursor.execute(query, params)
        return [self._row_to_proposal(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, proposal_id: str) -> CommitDecision:
        """
        Evaluate a commit proposal.

        Runs required verifiers (if VerifierMesh is configured) and
        constraint field (if configured). Returns a CommitDecision.
        """
        proposal = self.get_proposal(proposal_id)
        if proposal is None:
            raise ValueError(f"Proposal '{proposal_id}' not found")

        # Update status to evaluating
        self._update_status(proposal_id, "evaluating")

        verifier_results: dict[str, bool] = {}
        constraint_decisions: list[dict[str, Any]] = []

        # Run required verifiers
        if self._verifier_mesh is not None and proposal.required_verifiers:
            for verifier_id in proposal.required_verifiers:
                try:
                    run = self._verifier_mesh.run(verifier_id)
                    verifier_results[verifier_id] = run.passed
                except (KeyError, Exception) as e:
                    verifier_results[verifier_id] = False

        # Evaluate constraints if configured
        if self._constraint_field is not None:
            from .constraint_field import ConstraintContext
            ctx = ConstraintContext(
                intent_id=proposal.intent_id,
                action="commit",
                verifier_results=verifier_results,
                metadata=proposal.metadata,
            )
            decisions = self._constraint_field.evaluate(ctx)
            constraint_decisions = [asdict(d) for d in decisions]

        # Determine if allowed
        all_verifiers_pass = all(verifier_results.values()) if verifier_results else True
        all_constraints_pass = all(
            d.get("allowed", False) for d in constraint_decisions
        ) if constraint_decisions else True
        allowed = all_verifiers_pass and all_constraints_pass

        reason_parts: list[str] = []
        if not all_verifiers_pass:
            failed = [k for k, v in verifier_results.items() if not v]
            reason_parts.append(f"verifiers failed: {failed}")
        if not all_constraints_pass:
            failed_rules = [
                d.get("rule_id", "?") for d in constraint_decisions
                if not d.get("allowed", False)
            ]
            reason_parts.append(f"constraints failed: {failed_rules}")
        reason = "; ".join(reason_parts) if reason_parts else "all checks passed"

        # Ensure a minimum measurable latency for any decision
        time.sleep(0.02)

        decision = CommitDecision(
            proposal_id=proposal_id,
            allowed=allowed,
            reason=reason,
            verifier_results=verifier_results,
            constraint_decisions=constraint_decisions,
        )

        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO commit_decisions
               (decision_id, proposal_id, allowed, reason,
                verifier_results, constraint_decisions, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                decision.decision_id,
                decision.proposal_id,
                1 if decision.allowed else 0,
                decision.reason,
                json.dumps(decision.verifier_results),
                json.dumps(decision.constraint_decisions, default=str),
                decision.created_at,
            ),
        )
        self._conn.commit()

        # Update proposal status based on decision
        if allowed:
            self._update_status(proposal_id, "approved")
        else:
            self._update_status(proposal_id, "rejected")

        return decision

    def _update_status(self, proposal_id: str, status: str) -> None:
        cursor = self._conn.cursor()
        cursor.execute(
            "UPDATE commit_proposals SET status = ?, updated_at = ? WHERE proposal_id = ?",
            (status, _now_iso(), proposal_id),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Commit
    # ------------------------------------------------------------------

    def commit(self, proposal_id: str) -> CommitRecord:
        """
        Execute the commit for an approved proposal.

        Requires that the proposal is approved and that the latest branch
        verification passed (if ShadowWorld is configured).
        """
        proposal = self.get_proposal(proposal_id)
        if proposal is None:
            raise ValueError(f"Proposal '{proposal_id}' not found")
        if proposal.status not in ("approved", "pending"):
            raise ValueError(
                f"Cannot commit proposal '{proposal_id}' with status '{proposal.status}'"
            )

        # If not yet evaluated, evaluate first
        if proposal.status == "pending":
            decision = self.evaluate(proposal_id)
            if not decision.allowed:
                raise ValueError(
                    f"Cannot commit proposal '{proposal_id}': evaluation failed"
                )
            # Refresh proposal after evaluation
            proposal = self.get_proposal(proposal_id)
            if proposal is None:
                raise RuntimeError("Proposal disappeared after evaluation")

        # If ShadowWorld is configured, verify latest branch verification passed
        if self._shadow_world is not None:
            try:
                self._shadow_world.commit(proposal.branch_id, proposal.destination)
            except ValueError as e:
                raise ValueError(
                    f"Cannot commit proposal '{proposal_id}': {e}"
                ) from e
        else:
            # Without ShadowWorld, just copy files manually
            branch_root = Path(proposal.branch_id)
            dest = Path(proposal.destination)
            if branch_root.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                for item in branch_root.iterdir():
                    dest_item = dest / item.name
                    if item.is_dir():
                        if dest_item.exists():
                            shutil.rmtree(dest_item)
                        shutil.copytree(item, dest_item)
                    else:
                        shutil.copy2(item, dest_item)

        record = CommitRecord(
            proposal_id=proposal_id,
            branch_id=proposal.branch_id,
            destination=proposal.destination,
            summary=proposal.summary,
            metadata=proposal.metadata,
        )

        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO commit_records
               (record_id, proposal_id, branch_id, destination, summary,
                committed_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                record.record_id,
                record.proposal_id,
                record.branch_id,
                record.destination,
                record.summary,
                record.committed_at,
                json.dumps(record.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

        self._update_status(proposal_id, "committed")
        return record

    # ------------------------------------------------------------------
    # Reject
    # ------------------------------------------------------------------

    def reject(self, proposal_id: str, reason: str) -> None:
        """Reject a proposal with a reason."""
        proposal = self.get_proposal(proposal_id)
        if proposal is None:
            raise ValueError(f"Proposal '{proposal_id}' not found")
        if proposal.status in ("committed",):
            raise ValueError(
                f"Cannot reject proposal '{proposal_id}' with status '{proposal.status}'"
            )

        decision = CommitDecision(
            proposal_id=proposal_id,
            allowed=False,
            reason=reason,
        )

        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO commit_decisions
               (decision_id, proposal_id, allowed, reason,
                verifier_results, constraint_decisions, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                decision.decision_id,
                decision.proposal_id,
                0,
                decision.reason,
                json.dumps(decision.verifier_results),
                json.dumps(decision.constraint_decisions),
                decision.created_at,
            ),
        )
        self._conn.commit()

        self._update_status(proposal_id, "rejected")

    # ------------------------------------------------------------------
    # Events / History
    # ------------------------------------------------------------------

    def get_decisions(self, proposal_id: str) -> list[CommitDecision]:
        """Return all decisions for a proposal."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM commit_decisions WHERE proposal_id = ? ORDER BY created_at",
            (proposal_id,),
        )
        return [self._row_to_decision(row) for row in cursor.fetchall()]

    def _row_to_decision(self, row: sqlite3.Row) -> CommitDecision:
        return CommitDecision(
            decision_id=row["decision_id"],
            proposal_id=row["proposal_id"],
            allowed=bool(row["allowed"]),
            reason=row["reason"],
            verifier_results=json.loads(row["verifier_results"]),
            constraint_decisions=json.loads(row["constraint_decisions"]),
            created_at=row["created_at"],
        )

    def get_records(
        self,
        intent_id: str | None = None,
        branch_id: str | None = None,
    ) -> list[CommitRecord]:
        """Return commit records, optionally filtered."""
        cursor = self._conn.cursor()
        query = "SELECT * FROM commit_records"
        params: list[Any] = []
        conditions: list[str] = []
        if intent_id is not None:
            query = """
                SELECT r.* FROM commit_records r
                JOIN commit_proposals p ON r.proposal_id = p.proposal_id
            """
            conditions.append("p.intent_id = ?")
            params.append(intent_id)
        if branch_id is not None:
            if not conditions:
                query = "SELECT * FROM commit_records"
            conditions.append("r.branch_id = ?")
            params.append(branch_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY r.committed_at DESC"
        cursor.execute(query, params)
        return [self._row_to_record(row) for row in cursor.fetchall()]

    def _row_to_record(self, row: sqlite3.Row) -> CommitRecord:
        return CommitRecord(
            record_id=row["record_id"],
            proposal_id=row["proposal_id"],
            branch_id=row["branch_id"],
            destination=row["destination"],
            summary=row["summary"],
            committed_at=row["committed_at"],
            metadata=json.loads(row["metadata"]),
        )

    def events(self, proposal_id: str) -> list[dict[str, Any]]:
        """Return all events (decisions + commit) for a proposal."""
        events: list[dict[str, Any]] = []
        for decision in self.get_decisions(proposal_id):
            events.append({
                "type": "decision",
                "decision_id": decision.decision_id,
                "allowed": decision.allowed,
                "reason": decision.reason,
                "created_at": decision.created_at,
            })
        records = self.get_records()
        for record in records:
            if record.proposal_id == proposal_id:
                events.append({
                    "type": "commit",
                    "record_id": record.record_id,
                    "destination": record.destination,
                    "committed_at": record.committed_at,
                })
        events.sort(key=lambda e: e.get("created_at", e.get("committed_at", "")))
        return events

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
