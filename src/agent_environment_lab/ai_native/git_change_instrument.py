"""
Governed git change instrument.

Provides a capability‑gated instrument for branch, diff, commit proposal,
proof, and rollback.  Every action requires an explicit grant, and the
instrument models explicit state transitions so that later waves can
inspect, replay, or verify them.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

from agent_environment_lab.models import Action

# ---------------------------------------------------------------------------
# Existing substrate modules
# ---------------------------------------------------------------------------
from agent_environment_lab.ai_native.capability_wallet import (
    CapabilityWallet,
    WalletGrant,
)
from agent_environment_lab.ai_native.command_sandbox import (
    CommandSandbox,
    CommandPolicy,
    CommandResult,
)
from agent_environment_lab.ai_native.commit_protocol import (
    CommitProtocol,
    CommitProposal,
    CommitDecision,
)
from agent_environment_lab.ai_native.constraint_field import (
    ConstraintField,
    ConstraintContext,
)
from agent_environment_lab.ai_native.oldworld_git import (
    OldworldGit,
    GitStatus,
    GitDiffSummary,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    Evidence,
    ProofState,
    create_proof,
)
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GIT_CHANGE_KINDS: frozenset[str] = frozenset({
    "git:diff",
    "git:branch",
    "git:propose",
    "git:commit",
    "git:rollback",
})

VALID_CHANGE_STATES: frozenset[str] = frozenset({
    "PENDING",
    "DIFFED",
    "PROPOSED",
    "PROVEN",
    "COMMITTED",
    "ROLLED_BACK",
    "FAILED",
})

CHANGE_STATE_TRANSITIONS: dict[str, frozenset[str]] = {
    "PENDING":       frozenset({"DIFFED", "PROPOSED", "FAILED"}),
    "DIFFED":        frozenset({"PROPOSED", "FAILED"}),
    "PROPOSED":      frozenset({"PROVEN", "FAILED"}),
    "PROVEN":        frozenset({"COMMITTED", "FAILED"}),
    "COMMITTED":     frozenset({"ROLLED_BACK", "FAILED"}),
    "ROLLED_BACK":   frozenset(),
    "FAILED":         frozenset({"PENDING"}),   # allow retry from scratch
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GitChangeError(Exception):
    """Base exception for git change instrument errors."""
    pass

class GitChangeCapabilityDeniedError(GitChangeError):
    """Raised when a required capability is denied."""
    pass

class GitChangeStateError(GitChangeError):
    """Raised when an operation is attempted in an invalid state."""
    pass

class GitChangeNotFoundError(GitChangeError):
    """Raised when a change is not found."""
    pass

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())

def _validate_state_transition(current: str, next_state: str) -> None:
    allowed = CHANGE_STATE_TRANSITIONS.get(current)
    if allowed is None:
        raise GitChangeStateError(f"Unknown state: {current!r}")
    if next_state not in allowed:
        raise GitChangeStateError(
            f"Cannot transition from {current!r} to {next_state!r}"
        )

def _action_for_kind(kind: str, details: dict[str, Any] | None = None) -> Action:
    return Action(
        kind=kind,
        target_id="git_change_instrument",
        params=details or {},
    )

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class GitChangeRecord:
    """Persistent record of a git change session."""
    change_id: str = ""
    repo_path: str = ""
    grant_id: str = ""
    state: str = "PENDING"
    diff_summary: dict[str, Any] = field(default_factory=dict)
    proposal_id: str = ""
    proof_id: str = ""
    verifier_results: dict[str, bool] = field(default_factory=dict)
    constraint_decisions: list[dict[str, Any]] = field(default_factory=list)
    commit_hash: str = ""
    rollback_hash: str = ""
    sandbox_command_log: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.change_id:
            self.change_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GitChangeRecord:
        return cls(
            change_id=data.get("change_id", ""),
            repo_path=data.get("repo_path", ""),
            grant_id=data.get("grant_id", ""),
            state=data.get("state", "PENDING"),
            diff_summary=data.get("diff_summary", {}),
            proposal_id=data.get("proposal_id", ""),
            proof_id=data.get("proof_id", ""),
            verifier_results=data.get("verifier_results", {}),
            constraint_decisions=data.get("constraint_decisions", []),
            commit_hash=data.get("commit_hash", ""),
            rollback_hash=data.get("rollback_hash", ""),
            sandbox_command_log=data.get("sandbox_command_log", []),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

@dataclass
class ChangeEvent:
    """Individual state transition logged for inspection/replay."""
    event_id: str = ""
    change_id: str = ""
    from_state: str = ""
    to_state: str = ""
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()

# ---------------------------------------------------------------------------
# GitChangeInstrument
# ---------------------------------------------------------------------------

class GitChangeInstrument:
    """
    Governed instrument for git branch, diff, commit proposal, proof, and
    rollback.  Every operation requires a grant (wallet).  State transitions
    are explicit and persisted so that later waves can inspect, replay,
    or verify the full lifecycle.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        command_sandbox: CommandSandbox,
        commit_protocol: CommitProtocol,
        verifier_mesh: VerifierMesh,
        constraint_field: ConstraintField | None = None,
        db_path: str | Path = ":memory:",
    ) -> None:
        self._wallet = wallet
        self._sandbox = command_sandbox
        self._commit_protocol = commit_protocol
        self._verifier_mesh = verifier_mesh
        self._constraint_field = constraint_field
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS git_changes (
                change_id TEXT PRIMARY KEY,
                repo_path TEXT NOT NULL,
                grant_id TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'PENDING',
                diff_summary TEXT NOT NULL DEFAULT '{}',
                proposal_id TEXT NOT NULL DEFAULT '',
                proof_id TEXT NOT NULL DEFAULT '',
                verifier_results TEXT NOT NULL DEFAULT '{}',
                constraint_decisions TEXT NOT NULL DEFAULT '[]',
                commit_hash TEXT NOT NULL DEFAULT '',
                rollback_hash TEXT NOT NULL DEFAULT '',
                sandbox_command_log TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS git_change_events (
                event_id TEXT PRIMARY KEY,
                change_id TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                timestamp TEXT NOT NULL,
                FOREIGN KEY (change_id) REFERENCES git_changes(change_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_git_changes_state
            ON git_changes(state)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_git_change_events_change_id
            ON git_change_events(change_id)
        """)
        self._conn.commit()

    def _store_record(self, record: GitChangeRecord) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO git_changes
               (change_id, repo_path, grant_id, state, diff_summary,
                proposal_id, proof_id, verifier_results, constraint_decisions,
                commit_hash, rollback_hash, sandbox_command_log, metadata,
                created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.change_id,
                record.repo_path,
                record.grant_id,
                record.state,
                json.dumps(record.diff_summary, default=str, sort_keys=True),
                record.proposal_id,
                record.proof_id,
                json.dumps(record.verifier_results, sort_keys=True),
                json.dumps(record.constraint_decisions, default=str),
                record.commit_hash,
                record.rollback_hash,
                json.dumps(record.sandbox_command_log, default=str),
                json.dumps(record.metadata, sort_keys=True),
                record.created_at,
                record.updated_at,
            ),
        )
        self._conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> GitChangeRecord:
        return GitChangeRecord(
            change_id=row["change_id"],
            repo_path=row["repo_path"],
            grant_id=row["grant_id"],
            state=row["state"],
            diff_summary=json.loads(row["diff_summary"]),
            proposal_id=row["proposal_id"],
            proof_id=row["proof_id"],
            verifier_results=json.loads(row["verifier_results"]),
            constraint_decisions=json.loads(row["constraint_decisions"]),
            commit_hash=row["commit_hash"],
            rollback_hash=row["rollback_hash"],
            sandbox_command_log=json.loads(row["sandbox_command_log"]),
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _get_record(self, change_id: str) -> GitChangeRecord:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM git_changes WHERE change_id = ?", (change_id,))
        row = cur.fetchone()
        if row is None:
            raise GitChangeNotFoundError(f"Change record '{change_id}' not found")
        return self._row_to_record(row)

    def _log_event(
        self,
        change_id: str,
        from_state: str,
        to_state: str,
        reason: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        event = ChangeEvent(
            change_id=change_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO git_change_events
               (event_id, change_id, from_state, to_state, reason, metadata, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.change_id,
                event.from_state,
                event.to_state,
                event.reason,
                json.dumps(event.metadata, sort_keys=True),
                event.timestamp,
            ),
        )
        self._conn.commit()

    def _set_state(
        self,
        record: GitChangeRecord,
        new_state: str,
        reason: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        _validate_state_transition(record.state, new_state)
        old = record.state
        record.state = new_state
        record.updated_at = _now_iso()
        self._store_record(record)
        self._log_event(record.change_id, old, new_state, reason, metadata)

    # ------------------------------------------------------------------
    # Capability check
    # ------------------------------------------------------------------

    def _require_grant(self, grant_id: str, action_kind: str) -> WalletGrant:
        grant = self._wallet.require(grant_id)
        if grant.status != "active":
            raise GitChangeCapabilityDeniedError(
                f"Grant '{grant_id}' is not active (status: {grant.status})"
            )
        decision = self._wallet.authorize_action(
            grant_id=grant_id,
            action=_action_for_kind(action_kind),
            adapter_name="git_change_instrument",
        )
        if not decision.allowed:
            raise GitChangeCapabilityDeniedError(
                f"Grant '{grant_id}' denied action '{action_kind}': {decision.reason}"
            )
        return grant

    # ------------------------------------------------------------------
    # Helper: run a git command through sandbox
    # ------------------------------------------------------------------

    def _run_git(
        self,
        repo_path: str,
        git_args: Sequence[str],
        grant_id: str,
        timeout: int = 30,
    ) -> CommandResult:
        """Execute a git command via the sandbox, using the supplied grant."""
        args = ["git", "-C", repo_path] + list(git_args)
        result = self._sandbox.run(
            args,
            timeout=timeout,
            grant_id=grant_id,
        )
        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def open_change(
        self,
        repo_path: str,
        grant_id: str,
        metadata: dict[str, Any] | None = None,
        change_id: str | None = None,
    ) -> GitChangeRecord:
        """Create a new change session.  Requires READ access to the repo.

        An optional `change_id` can be supplied to reuse a specific identifier
        (e.g., a work‑pack ID).  If omitted, a new UUID is generated.
        """
        # validate repo_path is a git repo
        og = OldworldGit(repo_path)
        if not og.is_repo():
            raise GitChangeError(f"'{repo_path}' is not a git repository")
        self._require_grant(grant_id, "git:branch")   # read-like check
        record = GitChangeRecord(
            change_id=change_id or "",
            repo_path=repo_path,
            grant_id=grant_id,
            metadata=metadata or {},
        )
        self._store_record(record)
        return record

    def diff(
        self,
        change_id: str,
        base: str = "HEAD",
    ) -> dict[str, Any]:
        """Compute a diff summary for the session's repo.  Transitions to DIFFED."""
        record = self._get_record(change_id)
        self._require_grant(record.grant_id, "git:diff")
        og = OldworldGit(record.repo_path)
        diff_summary = og.diff_stat(base)
        record.diff_summary = {
            "files_changed": diff_summary.files_changed,
            "insertions": diff_summary.insertions,
            "deletions": diff_summary.deletions,
            "base": base,
        }
        self._set_state(record, "DIFFED", reason=f"diff against {base}")
        return record.diff_summary

    def propose_commit(
        self,
        change_id: str,
        summary: str,
        required_verifiers: list[str],
    ) -> str:
        """Create a commit proposal.  Transitions to PROPOSED."""
        record = self._get_record(change_id)
        if record.state not in ("PENDING", "DIFFED"):
            raise GitChangeStateError(f"Must be PENDING or DIFFED to propose, got {record.state}")
        self._require_grant(record.grant_id, "git:propose")

        # The `branch_id` is our change_id – treat it as a logical branch.
        proposal = self._commit_protocol.propose(
            intent_id=record.change_id,
            branch_id=record.change_id,        # logical branch identifier
            destination=record.repo_path,      # where to land
            summary=summary,
            required_verifiers=required_verifiers,
        )
        record.proposal_id = proposal.proposal_id
        self._set_state(record, "PROPOSED", reason=f"proposal {proposal.proposal_id} created")
        return record.proposal_id

    def verify_proposal(
        self,
        change_id: str,
    ) -> dict[str, Any]:
        """Evaluate the commit proposal via verifier mesh and constraint field.
        Transitions to PROVEN or FAILED.
        """
        record = self._get_record(change_id)
        if record.state != "PROPOSED":
            raise GitChangeStateError("Proposal must be in PROPOSED state")
        self._require_grant(record.grant_id, "git:propose")  # same cap for verification

        # Evaluate through commit protocol
        decision: CommitDecision = self._commit_protocol.evaluate(record.proposal_id)
        record.verifier_results = decision.verifier_results
        record.constraint_decisions = decision.constraint_decisions

        if decision.allowed:
            # Create a proof object
            proof = create_proof(
                claim=f"commit proposal {record.proposal_id} verified",
                metadata={
                    "proposal_id": record.proposal_id,
                    "verifier_results": decision.verifier_results,
                },
            )
            proof.start_verification()
            proof.add_evidence(Evidence(
                description="verifier results",
                data={"verifier_results": decision.verifier_results},
            ))
            proof.mark_passed()
            record.proof_id = proof.proof_id
            self._set_state(record, "PROVEN", reason="all verifiers and constraints passed")
        else:
            self._set_state(record, "FAILED", reason=decision.reason)

        return {
            "allowed": decision.allowed,
            "reason": decision.reason,
            "verifier_results": decision.verifier_results,
            "proof_id": record.proof_id,
        }

    def commit(
        self,
        change_id: str,
    ) -> str:
        """Execute the git commit (git add -A && git commit).  Transitions to COMMITTED.
        Returns the commit hash.
        """
        record = self._get_record(change_id)
        if record.state != "PROVEN":
            raise GitChangeStateError("Change must be PROVEN before commit")
        self._require_grant(record.grant_id, "git:commit")

        # Gather paths to stage (ideally we should respect constraints; here we stage everything)
        stage_result = self._run_git(
            repo_path=record.repo_path,
            git_args=["add", "-A"],
            grant_id=record.grant_id,
        )
        record.sandbox_command_log.append({
            "command": "git add -A",
            "returncode": stage_result.returncode,
            "stdout": stage_result.stdout,
            "stderr": stage_result.stderr,
        })
        if stage_result.returncode != 0:
            self._set_state(record, "FAILED", reason=f"git add failed: {stage_result.stderr}")
            raise GitChangeError(f"git add failed: {stage_result.stderr}")

        # Retrieve the proposal summary for commit message
        proposal = self._commit_protocol.get_proposal(record.proposal_id)
        commit_msg = proposal.summary if proposal else "commit via git_change_instrument"

        commit_result = self._run_git(
            repo_path=record.repo_path,
            git_args=["commit", "-m", commit_msg],
            grant_id=record.grant_id,
        )
        record.sandbox_command_log.append({
            "command": f"git commit -m '{commit_msg}'",
            "returncode": commit_result.returncode,
            "stdout": commit_result.stdout,
            "stderr": commit_result.stderr,
        })
        if commit_result.returncode != 0:
            self._set_state(record, "FAILED", reason=f"git commit failed: {commit_result.stderr}")
            raise GitChangeError(f"git commit failed: {commit_result.stderr}")

        # Extract commit hash from stdout (e.g., "[main abc123] ...")
        commit_hash = ""
        for line in commit_result.stdout.splitlines() + commit_result.stderr.splitlines():
            if "] " in line:
                commit_hash = line.split("]")[0].split()[-1]
                break
        # Fallback: use rev-parse HEAD
        if not commit_hash:
            rev_result = self._run_git(
                repo_path=record.repo_path,
                git_args=["rev-parse", "HEAD"],
                grant_id=record.grant_id,
            )
            if rev_result.returncode == 0:
                commit_hash = rev_result.stdout.strip()

        record.commit_hash = commit_hash
        self._set_state(record, "COMMITTED", reason=f"committed {commit_hash}")
        return commit_hash

    def rollback(
        self,
        change_id: str,
    ) -> str:
        """Revert the last commit.  Transitions to ROLLED_BACK.
        Returns the new HEAD hash after the revert commit.
        """
        record = self._get_record(change_id)
        if record.state != "COMMITTED":
            raise GitChangeStateError("Change must be COMMITTED before rollback")
        self._require_grant(record.grant_id, "git:rollback")

        # Use `git revert --no-edit HEAD` to create a revert commit
        revert_result = self._run_git(
            repo_path=record.repo_path,
            git_args=["revert", "--no-edit", "HEAD"],
            grant_id=record.grant_id,
        )
        record.sandbox_command_log.append({
            "command": "git revert --no-edit HEAD",
            "returncode": revert_result.returncode,
            "stdout": revert_result.stdout,
            "stderr": revert_result.stderr,
        })
        if revert_result.returncode != 0:
            self._set_state(record, "FAILED", reason=f"revert failed: {revert_result.stderr}")
            raise GitChangeError(f"git revert failed: {revert_result.stderr}")

        # Get the new HEAD hash
        rev_result = self._run_git(
            repo_path=record.repo_path,
            git_args=["rev-parse", "HEAD"],
            grant_id=record.grant_id,
        )
        rollback_hash = rev_result.stdout.strip() if rev_result.returncode == 0 else "unknown"
        record.rollback_hash = rollback_hash
        self._set_state(record, "ROLLED_BACK", reason=f"rolled back to {rollback_hash}")
        return rollback_hash

    # ------------------------------------------------------------------
    # Inspection helpers (for later waves)
    # ------------------------------------------------------------------

    def get_record(self, change_id: str) -> GitChangeRecord:
        return self._get_record(change_id)

    def get_events(self, change_id: str) -> list[ChangeEvent]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM git_change_events WHERE change_id = ? ORDER BY timestamp ASC",
            (change_id,),
        )
        return [
            ChangeEvent(
                event_id=row["event_id"],
                change_id=row["change_id"],
                from_state=row["from_state"],
                to_state=row["to_state"],
                reason=row["reason"],
                metadata=json.loads(row["metadata"]),
                timestamp=row["timestamp"],
            )
            for row in cur.fetchall()
        ]

    def replay(self, change_id: str) -> list[dict[str, Any]]:
        """Return ordered list of state transitions for inspection/replay."""
        events = self.get_events(change_id)
        return [
            {
                "from_state": e.from_state,
                "to_state": e.to_state,
                "reason": e.reason,
                "timestamp": e.timestamp,
            }
            for e in events
        ]

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def record_to_dict(self, change_id: str) -> dict[str, Any]:
        return self.get_record(change_id).to_dict()

    def record_from_dict(self, data: dict[str, Any]) -> GitChangeRecord:
        record = GitChangeRecord.from_dict(data)
        self._store_record(record)
        return record
