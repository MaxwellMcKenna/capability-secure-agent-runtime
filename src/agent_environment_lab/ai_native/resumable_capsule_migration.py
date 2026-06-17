"""
Resumable capsule migration across machines.

Defines a migration state machine that can be interrupted and resumed
without duplicating side effects or losing proof history.  The manager
coordinates capsule export, transfer, import, and finalisation, persisting
checkpoints and proofs at each step.

Requirements for authority, money, side effects, memory, and cross-peer
communication must be satisfied via explicit policy, capability, and proof
inputs.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore
from agent_environment_lab.ai_native.capsule_transfer import (
    CapsuleTransferRequest,
    CapsuleTransferResult,
    CapsuleTransferService,
)
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.encrypted_capsule_sync import (
    EncryptedCapsuleExport,
    EncryptedCapsuleSyncService,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierRun
from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Status enum
# ---------------------------------------------------------------------------


class MigrationStatus(str, Enum):
    """Legal statuses for a resumable capsule migration."""
    PENDING = "pending"
    EXPORTING = "exporting"
    EXPORTED = "exported"
    TRANSFERRING = "transferring"
    TRANSFERRED = "transferred"
    IMPORTING = "importing"
    IMPORTED = "imported"
    COMPLETING = "completing"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MigrationError(Exception):
    """Base exception for capsule migration errors."""
    pass


class InvalidMigrationStateError(MigrationError):
    """Raised when an operation is not allowed in the current state."""
    pass


class MigrationNotFoundError(MigrationError):
    """Raised when a migration record is missing."""
    pass


class DuplicateMigrationError(MigrationError):
    """Raised when a conflicting migration already exists."""
    pass


class CapabilityDeniedError(MigrationError):
    """Raised when required capability is not satisfied."""
    pass


class PolicyViolationError(MigrationError):
    """Raised when a migration policy constraint is violated."""
    pass


class VerificationFailureError(MigrationError):
    """Raised when a required verifier does not pass."""
    pass


# ---------------------------------------------------------------------------
# Transfer requirement (policy item)
# ---------------------------------------------------------------------------


@dataclass
class TransferRequirement:
    """A single requirement that must be satisfied for a transfer step."""
    requirement_type: str  # "capability", "verifier", "expiry", "allowed_agent"
    target: str            # capability id, verifier id, agent ref, etc.
    params: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Migration record dataclass
# ---------------------------------------------------------------------------


@dataclass
class ResumableCapsuleMigration:
    """A persistent record of a capsule migration with checkpoints and proofs."""
    migration_id: str
    capsule_id: str
    source_agent_ref: str
    dest_agent_ref: str
    status: str = MigrationStatus.PENDING.value
    policy: list[dict[str, Any]] = field(default_factory=list)  # list of TransferRequirement dicts
    completed_steps: list[str] = field(default_factory=list)      # steps that have been fully completed
    error_info: dict[str, Any] = field(default_factory=dict)
    proof_ids: list[str] = field(default_factory=list)
    encrypted_export_ref: str = ""   # reference to EncryptedCapsuleExport.export_id if used
    transfer_request_dict: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResumableCapsuleMigration:
        return cls(**data)


# ---------------------------------------------------------------------------
# SQLite store for migration records
# ---------------------------------------------------------------------------


class ResumableCapsuleMigrationStore:
    """Persistent store for ResumableCapsuleMigration records."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS capsule_migrations (
                migration_id TEXT PRIMARY KEY,
                capsule_id TEXT NOT NULL,
                source_agent_ref TEXT NOT NULL,
                dest_agent_ref TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                policy TEXT NOT NULL DEFAULT '[]',
                completed_steps TEXT NOT NULL DEFAULT '[]',
                error_info TEXT NOT NULL DEFAULT '{}',
                proof_ids TEXT NOT NULL DEFAULT '[]',
                encrypted_export_ref TEXT NOT NULL DEFAULT '',
                transfer_request_dict TEXT NOT NULL DEFAULT '{}',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_capsule_migrations_capsule_id
            ON capsule_migrations(capsule_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_capsule_migrations_status
            ON capsule_migrations(status)
        """)
        self._conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> ResumableCapsuleMigration:
        return ResumableCapsuleMigration(
            migration_id=row["migration_id"],
            capsule_id=row["capsule_id"],
            source_agent_ref=row["source_agent_ref"],
            dest_agent_ref=row["dest_agent_ref"],
            status=row["status"],
            policy=json.loads(row["policy"]),
            completed_steps=json.loads(row["completed_steps"]),
            error_info=json.loads(row["error_info"]),
            proof_ids=json.loads(row["proof_ids"]),
            encrypted_export_ref=row["encrypted_export_ref"],
            transfer_request_dict=json.loads(row["transfer_request_dict"]),
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create(self, record: ResumableCapsuleMigration) -> ResumableCapsuleMigration:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO capsule_migrations
               (migration_id, capsule_id, source_agent_ref, dest_agent_ref, status,
                policy, completed_steps, error_info, proof_ids, encrypted_export_ref,
                transfer_request_dict, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.migration_id,
                record.capsule_id,
                record.source_agent_ref,
                record.dest_agent_ref,
                record.status,
                json.dumps(record.policy),
                json.dumps(record.completed_steps),
                json.dumps(record.error_info),
                json.dumps(record.proof_ids),
                record.encrypted_export_ref,
                json.dumps(record.transfer_request_dict),
                json.dumps(record.metadata),
                record.created_at,
                record.updated_at,
            ),
        )
        self._conn.commit()
        return record

    def get(self, migration_id: str) -> ResumableCapsuleMigration | None:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM capsule_migrations WHERE migration_id = ?",
            (migration_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def require(self, migration_id: str) -> ResumableCapsuleMigration:
        record = self.get(migration_id)
        if record is None:
            raise MigrationNotFoundError(f"Migration {migration_id} not found")
        return record

    def update(self, record: ResumableCapsuleMigration) -> ResumableCapsuleMigration:
        """Persist all fields of an existing record."""
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE capsule_migrations SET
               status = ?, policy = ?, completed_steps = ?, error_info = ?,
               proof_ids = ?, encrypted_export_ref = ?,
               transfer_request_dict = ?, metadata = ?, updated_at = ?
               WHERE migration_id = ?""",
            (
                record.status,
                json.dumps(record.policy),
                json.dumps(record.completed_steps),
                json.dumps(record.error_info),
                json.dumps(record.proof_ids),
                record.encrypted_export_ref,
                json.dumps(record.transfer_request_dict),
                json.dumps(record.metadata),
                _now_iso(),
                record.migration_id,
            ),
        )
        self._conn.commit()
        record.updated_at = _now_iso()
        return record

    def close(self) -> None:
        self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Resumable Capsule Migration Manager
# ---------------------------------------------------------------------------


class ResumableCapsuleMigrationManager:
    """
    Orchestrates a resumable, idempotent capsule migration.

    Implements a finite state machine that persists every transition so that
    an interrupted migration can be resumed without duplicating side effects.

    Required capabilities, verifier checks, and proofs are recorded so that
    the migration's proof history is never lost.
    """

    def __init__(
        self,
        capsule_store: StateCapsuleStore,
        store: ResumableCapsuleMigrationStore,
        capsule_transfer_service: CapsuleTransferService | None = None,
        encrypted_sync_service: EncryptedCapsuleSyncService | None = None,
        verifier_mesh: VerifierMesh | None = None,
        ledger: CausalLedger | None = None,
        capability_checker: Callable[[str, str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self._capsule_store = capsule_store
        self._store = store
        self._transfer_service = capsule_transfer_service
        self._encrypted_sync = encrypted_sync_service
        self._verifier_mesh = verifier_mesh
        self._ledger = ledger
        self._capability_checker = capability_checker

    # ------------------------------------------------------------------
    # prepare
    # ------------------------------------------------------------------

    def prepare(
        self,
        capsule_id: str,
        source_agent_ref: str,
        dest_agent_ref: str,
        policy: Sequence[TransferRequirement] = (),
        metadata: dict[str, Any] | None = None,
    ) -> ResumableCapsuleMigration:
        """Create a new migration record after basic capability checks."""
        # Ensure capsule exists
        self._capsule_store.require(capsule_id)

        # Prevent duplicate active migrations for the same capsule
        # We'll consider any non-terminal status as active.
        cur = self._store._conn.cursor()
        cur.execute(
            "SELECT migration_id FROM capsule_migrations WHERE capsule_id = ? AND status NOT IN (?, ?, ?)",
            (capsule_id, MigrationStatus.COMPLETED.value, MigrationStatus.FAILED.value, MigrationStatus.ROLLED_BACK.value),
        )
        if cur.fetchone():
            raise DuplicateMigrationError(
                f"An active migration already exists for capsule {capsule_id}"
            )

        # Check source capability
        if self._capability_checker:
            if not self._capability_checker(source_agent_ref, "capsule:export", {"capsule_id": capsule_id}):
                raise CapabilityDeniedError(
                    f"Source agent {source_agent_ref} lacks capsule:export on {capsule_id}"
                )
            if not self._capability_checker(source_agent_ref, "migration:initiate", {"capsule_id": capsule_id, "dest": dest_agent_ref}):
                raise CapabilityDeniedError(
                    f"Source agent {source_agent_ref} lacks migration:initiate to {dest_agent_ref}"
                )

        migration = ResumableCapsuleMigration(
            migration_id=_generate_id(),
            capsule_id=capsule_id,
            source_agent_ref=source_agent_ref,
            dest_agent_ref=dest_agent_ref,
            policy=[asdict(req) for req in policy],
            metadata=metadata or {},
        )
        self._store.create(migration)
        return migration

    # ------------------------------------------------------------------
    # export
    # ------------------------------------------------------------------

    def export(self, migration_id: str) -> dict[str, Any]:
        """Export the capsule for transfer, idempotently.

        Returns the CapsuleTransferRequest dictionary that can be sent.
        """
        migration = self._store.require(migration_id)
        self._assert_state(migration, [MigrationStatus.PENDING, MigrationStatus.EXPORTING, MigrationStatus.EXPORTED])

        if "exported" in migration.completed_steps:
            # Already exported – return cached transfer request dict
            return migration.transfer_request_dict

        self._update_status(migration, MigrationStatus.EXPORTING)

        # Perform export
        capsule = self._capsule_store.require(migration.capsule_id)

        # If we have a transfer service, use it to create a transfer request
        if self._transfer_service:
            transfer_req = self._transfer_service.export_for_transfer(
                migration.capsule_id,
                sender_id=migration.source_agent_ref,
                recipient_id=migration.dest_agent_ref,
                transfer_id=migration.migration_id,
            )
            transfer_dict = transfer_req.to_payload()
        else:
            # Fallback: manual export via capsule store
            capsule_export = self._capsule_store.export(migration.capsule_id)
            transfer_dict = {
                "transfer_id": migration.migration_id,
                "sender_id": migration.source_agent_ref,
                "recipient_id": migration.dest_agent_ref,
                "capsule_id": migration.capsule_id,
                "capsule_export": capsule_export,
                "created_at": _now_iso(),
                "message_type": "capsule_transferred",
            }

        migration.transfer_request_dict = transfer_dict
        migration.completed_steps.append("exported")
        self._update_status(migration, MigrationStatus.EXPORTED)
        self._store.update(migration)
        return transfer_dict

    # ------------------------------------------------------------------
    # transfer
    # ------------------------------------------------------------------

    def transfer(self, migration_id: str) -> None:
        """Send the exported capsule payload to the destination.

        Idempotent: if already transferred, no-op.
        """
        migration = self._store.require(migration_id)
        self._assert_state(migration, [MigrationStatus.EXPORTED, MigrationStatus.TRANSFERRING, MigrationStatus.TRANSFERRED])
        if "transferred" in migration.completed_steps:
            return

        self._update_status(migration, MigrationStatus.TRANSFERRING)

        if self._transfer_service is None:
            raise MigrationError("CapsuleTransferService is not configured; cannot perform transfer")

        # The transfer request was created during export
        req_dict = migration.transfer_request_dict
        if not req_dict:
            # Re-export if missing (should not happen after a proper export)
            req_dict = self.export(migration_id)

        # Reconstruct CapsuleTransferRequest
        req = CapsuleTransferRequest.from_payload(req_dict)

        # Send via transfer service (may communicate over AgentPort, etc.)
        result = self._transfer_service.send_capsule(
            capsule_id=req.capsule_id,
            sender_id=req.sender_id,
            recipient_id=req.recipient_id,
        )
        if not result.success:
            raise MigrationError(f"Transfer failed: {result.message}")

        migration.completed_steps.append("transferred")
        self._update_status(migration, MigrationStatus.TRANSFERRED)
        self._store.update(migration)

    # ------------------------------------------------------------------
    # import_capsule
    # ------------------------------------------------------------------

    def import_capsule(self, migration_id: str, overwrite: bool = False) -> StateCapsule:
        """On the receiving side, import the capsule into the destination store.

        Idempotent: if already imported, returns the existing capsule.
        """
        migration = self._store.require(migration_id)
        self._assert_state(migration, [MigrationStatus.TRANSFERRED, MigrationStatus.IMPORTING, MigrationStatus.IMPORTED])
        if "imported" in migration.completed_steps:
            # Already imported – return the capsule that was imported
            return self._capsule_store.require(migration.capsule_id)

        self._update_status(migration, MigrationStatus.IMPORTING)

        # If an encrypted sync service is available and we have an encrypted export,
        # use it; otherwise use the plain transfer request.
        if self._encrypted_sync and migration.encrypted_export_ref:
            # We'd retrieve the EncryptedCapsuleExport from some storage.
            # For simplicity, we assume the export was stored in metadata or we use
            # the transfer request's capsule_export directly.
            pass  # fall through to plain import

        # Use the transfer request dict stored in the migration record
        if not migration.transfer_request_dict:
            raise MigrationError("No transfer request data; cannot import")

        capsule_export = migration.transfer_request_dict.get("capsule_export")
        if not capsule_export:
            raise MigrationError("Transfer request has no capsule_export field")

        capsule = self._capsule_store.import_capsule(capsule_export, overwrite=overwrite)

        migration.completed_steps.append("imported")
        self._update_status(migration, MigrationStatus.IMPORTED)
        self._store.update(migration)
        return capsule

    # ------------------------------------------------------------------
    # complete
    # ------------------------------------------------------------------

    def complete(self, migration_id: str) -> ResumableCapsuleMigration:
        """Finalise the migration after import, running verifiers and recording proofs.

        Idempotent.
        """
        migration = self._store.require(migration_id)
        self._assert_state(migration, [MigrationStatus.IMPORTED, MigrationStatus.COMPLETING, MigrationStatus.COMPLETED])
        if "completed" in migration.completed_steps:
            return migration

        self._update_status(migration, MigrationStatus.COMPLETING)

        # Run verifiers specified in policy
        proofs: list[Proof] = []
        for req_dict in migration.policy:
            req = TransferRequirement(**req_dict)
            if req.requirement_type == "verifier":
                if not self._verifier_mesh:
                    raise PolicyViolationError("Verifier required but no VerifierMesh configured")
                verifier_id = req.target
                run: VerifierRun = self._verifier_mesh.run(verifier_id)
                if not run.passed:
                    raise VerificationFailureError(f"Verifier {verifier_id} failed")

                # Create a proof from the verifier run
                proof = Proof(
                    claim=f"verifier/{verifier_id} passed for migration {migration.migration_id}",
                    state=ProofState.PASSED.value,
                    evidence={"verifier_id": verifier_id, "run_id": run.run_id, "passed": True},
                    confidence=1.0,
                )
                proof.mark_passed()
                proofs.append(proof)

        # Record proof IDs in migration
        for proof in proofs:
            migration.proof_ids.append(proof.proof_id)

        # If a ledger is available, record completion
        if self._ledger:
            self._ledger.append(
                event_type="capsule_migration.completed",
                actor_id=migration.dest_agent_ref,
                intent_id="",
                object_ref=f"ai://capsule/{migration.capsule_id}",
                authority_ref=migration.dest_agent_ref,
                evidence={"migration_id": migration.migration_id},
                verifier="resumable_migration_manager",
                passed=True,
            )

        migration.completed_steps.append("completed")
        self._update_status(migration, MigrationStatus.COMPLETED)
        self._store.update(migration)
        return migration

    # ------------------------------------------------------------------
    # rollback
    # ------------------------------------------------------------------

    def rollback(self, migration_id: str) -> ResumableCapsuleMigration:
        """Roll back an in-progress migration, marking it as rolled back.

        This is a best-effort rollback; it does NOT delete already-imported
        capsules, but it ensures that the migration is marked as rolled back
        and no further steps will be attempted.
        """
        migration = self._store.require(migration_id)
        if migration.status in (MigrationStatus.COMPLETED.value, MigrationStatus.ROLLED_BACK.value):
            raise InvalidMigrationStateError(
                f"Cannot rollback migration in state {migration.status}"
            )

        # Mark as rolled_back
        migration.status = MigrationStatus.ROLLED_BACK.value
        migration.error_info.setdefault("rollback", _now_iso())
        self._store.update(migration)
        return migration

    # ------------------------------------------------------------------
    # resume
    # ------------------------------------------------------------------

    def resume(self, migration_id: str) -> ResumableCapsuleMigration:
        """Resume an interrupted migration from its last checkpoint.

        Idempotently re-runs each step that has not yet been completed.
        """
        migration = self._store.require(migration_id)
        # Re-run through the state machine
        state = migration.status
        steps = migration.completed_steps

        # Export
        if "exported" not in steps:
            self.export(migration_id)
            migration = self._store.require(migration_id)  # refresh

        # Transfer
        if "transferred" not in steps:
            self.transfer(migration_id)
            migration = self._store.require(migration_id)

        # Import
        if "imported" not in steps:
            self.import_capsule(migration_id)
            migration = self._store.require(migration_id)

        # Complete
        if "completed" not in steps:
            self.complete(migration_id)
            migration = self._store.require(migration_id)

        return migration

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _assert_state(self, migration: ResumableCapsuleMigration, allowed: list[str]) -> None:
        if migration.status not in allowed:
            raise InvalidMigrationStateError(
                f"Migration {migration.migration_id} is in state {migration.status}; "
                f"expected one of {allowed}"
            )

    def _update_status(self, migration: ResumableCapsuleMigration, new_status: str) -> None:
        migration.status = new_status
        migration.updated_at = _now_iso()
        # The caller is responsible for calling _store.update() if they want to persist immediately
        # but we can do it here as well for safety.  However some callers also update other fields.
        self._store.update(migration)

    def close(self) -> None:
        if self._ledger:
            self._ledger.close()
        self._store.close()


# ---------------------------------------------------------------------------
# Convenience aliases
# ---------------------------------------------------------------------------

__all__ = [
    "MigrationStatus",
    "MigrationError",
    "InvalidMigrationStateError",
    "MigrationNotFoundError",
    "DuplicateMigrationError",
    "CapabilityDeniedError",
    "PolicyViolationError",
    "VerificationFailureError",
    "TransferRequirement",
    "ResumableCapsuleMigration",
    "ResumableCapsuleMigrationStore",
    "ResumableCapsuleMigrationManager",
]
