"""
State Capsule Workspace Projection.

Project a capsule into a bounded workspace view and re-import changes
with object refs and diffs.

Provides a way to export capsule artifacts to a local directory,
allow old-world tools to operate on them, then synchronize changes
back into the capsule with explicit diffs and AI-native object
references. All state transitions are recorded for later inspection,
replay, or verification.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.object_ref import make_object_ref
from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Statuses for a workspace projection lifecycle
PROJECTION_STATUS_INITIALIZED = "initialized"
PROJECTION_STATUS_PROJECTING = "projecting"
PROJECTION_STATUS_PROJECTED = "projected"
PROJECTION_STATUS_SYNCING = "syncing"
PROJECTION_STATUS_SYNCED = "synced"
PROJECTION_STATUS_FAILED = "failed"

VALID_PROJECTION_STATUSES = frozenset({
    PROJECTION_STATUS_INITIALIZED,
    PROJECTION_STATUS_PROJECTING,
    PROJECTION_STATUS_PROJECTED,
    PROJECTION_STATUS_SYNCING,
    PROJECTION_STATUS_SYNCED,
    PROJECTION_STATUS_FAILED,
})

# Valid state transitions
VALID_PROJECTION_TRANSITIONS: dict[str, frozenset[str]] = {
    PROJECTION_STATUS_INITIALIZED: frozenset({PROJECTION_STATUS_PROJECTING}),
    PROJECTION_STATUS_PROJECTING: frozenset({PROJECTION_STATUS_PROJECTED, PROJECTION_STATUS_FAILED}),
    PROJECTION_STATUS_PROJECTED: frozenset({PROJECTION_STATUS_SYNCING}),
    PROJECTION_STATUS_SYNCING: frozenset({PROJECTION_STATUS_SYNCED, PROJECTION_STATUS_FAILED}),
    PROJECTION_STATUS_SYNCED: frozenset(),
    PROJECTION_STATUS_FAILED: frozenset(),
}

# File extension for text artifacts; non‑text values are serialized to JSON
TEXT_EXTENSIONS: dict[str, str] = {
    "txt": ".txt",
    "json": ".json",
    "md": ".md",
    "py": ".py",
    "yaml": ".yaml",
    "yml": ".yml",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())

def _artifact_ref(capsule_id: str, artifact_name: str) -> str:
    """Create an AI‑native object reference for a capsule artifact."""
    return make_object_ref("capsule", f"{capsule_id}/artifact/{artifact_name}")

def _canonical_artifacts(artifacts: dict[str, Any]) -> dict[str, Any]:
    """Return a canonical copy of the artifacts dict for hashing/comparison."""
    # Artifacts values may be arbitrary JSON‑serializable; we sort keys.
    return {
        key: data.get("value", data) if isinstance(data, dict) and "value" in data else data
        for key, data in sorted(artifacts.items())
    }

def _hash_dict(data: dict[str, Any]) -> str:
    """SHA‑256 hex digest of a canonical JSON representation."""
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def _artifact_value_to_string(value: Any) -> str:
    """Convert an artifact value to a string suitable for file writing."""
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, ensure_ascii=False)

def _string_to_artifact_value(text: str, original: Any) -> Any:
    """Try to parse a string back to the original type, fallback to plain string."""
    if isinstance(original, (dict, list, int, float, bool)):
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return text
    return text

def _compute_unified_diff(old_text: str, new_text: str, artifact_name: str) -> str:
    """Compute a unified diff between two text representations."""
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    return "".join(difflib.unified_diff(
        old_lines, new_lines,
        fromfile=artifact_name + ".old",
        tofile=artifact_name + ".new",
    ))

# ---------------------------------------------------------------------------
# Exception types
# ---------------------------------------------------------------------------

class ProjectionError(Exception):
    """Base exception for projection‑related errors."""

class CapsuleNotFoundError(ProjectionError):
    """Raised when a requested capsule does not exist."""

class ProjectionStateError(ProjectionError):
    """Raised when a status transition is invalid."""

class WorkspaceNotBoundedError(ProjectionError):
    """Raised when a workspace path is outside the allowed bounds."""

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ProjectionRecord:
    """Record of a single projection operation."""
    projection_id: str
    capsule_id: str
    workspace_dir: str
    status: str
    base_artifact_hash: str
    created_at: str
    updated_at: str

@dataclass
class ProjectionEvent:
    """A state transition event for a projection."""
    event_id: str
    projection_id: str
    from_status: str
    to_status: str
    reason: str
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

# ---------------------------------------------------------------------------
# StateCapsuleWorkspaceProjection
# ---------------------------------------------------------------------------

class StateCapsuleWorkspaceProjection:
    """
    Project a capsule into a bounded workspace directory and back.

    Exports capsule artifacts as files in a local directory, allows
    external tools to modify them, then synchronizes changes back
    into the capsule with object refs and diffs.  Every state
    transition is recorded for auditability.
    """

    def __init__(
        self,
        capsule_store: StateCapsuleStore,
        db_path: str = ":memory:",
        *,
        policy_enforcer: Optional[Callable[[str, dict[str, Any]], bool]] = None,
    ) -> None:
        """
        Args:
            capsule_store: The StateCapsuleStore that owns the capsules.
            db_path: Path to an SQLite database for projection records.
            policy_enforcer: Optional callable that receives an action name
                and a dict of parameters; it must return True to allow the
                action.  If not provided, all actions are allowed.
        """
        self._store = capsule_store
        self._policy = policy_enforcer
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS projection_records (
                projection_id TEXT PRIMARY KEY,
                capsule_id TEXT NOT NULL,
                workspace_dir TEXT NOT NULL,
                status TEXT NOT NULL,
                base_artifact_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS projection_events (
                event_id TEXT PRIMARY KEY,
                projection_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                details TEXT NOT NULL DEFAULT '{}',
                timestamp TEXT NOT NULL,
                FOREIGN KEY (projection_id) REFERENCES projection_records(projection_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_projection_records_capsule
            ON projection_records(capsule_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_projection_events_projection
            ON projection_events(projection_id)
        """)
        self._conn.commit()

    def _record_event(
        self,
        projection_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        details: dict[str, Any] | None = None,
    ) -> ProjectionEvent:
        event = ProjectionEvent(
            event_id=_generate_id(),
            projection_id=projection_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            details=details or {},
            timestamp=_now_iso(),
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO projection_events
               (event_id, projection_id, from_status, to_status,
                reason, details, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id, event.projection_id,
                event.from_status, event.to_status,
                event.reason,
                json.dumps(event.details, sort_keys=True, default=str),
                event.timestamp,
            ),
        )
        self._conn.commit()
        return event

    def _set_status(
        self,
        projection_id: str,
        new_status: str,
        reason: str = "",
        details: dict[str, Any] | None = None,
    ) -> ProjectionRecord:
        record = self._require_record(projection_id)
        allowed = VALID_PROJECTION_TRANSITIONS.get(record.status, frozenset())
        if new_status not in allowed:
            raise ProjectionStateError(
                f"Cannot transition from '{record.status}' to '{new_status}'"
            )
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE projection_records
               SET status = ?, updated_at = ?
               WHERE projection_id = ?""",
            (new_status, now, projection_id),
        )
        self._conn.commit()
        self._record_event(projection_id, record.status, new_status, reason, details)
        record.status = new_status
        record.updated_at = now
        return record

    def _require_record(self, projection_id: str) -> ProjectionRecord:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM projection_records WHERE projection_id = ?",
            (projection_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise KeyError(f"Projection record '{projection_id}' not found")
        return ProjectionRecord(
            projection_id=row["projection_id"],
            capsule_id=row["capsule_id"],
            workspace_dir=row["workspace_dir"],
            status=row["status"],
            base_artifact_hash=row["base_artifact_hash"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Policy enforcement
    # ------------------------------------------------------------------

    def _enforce(self, action: str, params: dict[str, Any]) -> None:
        if self._policy is None:
            return
        if not self._policy(action, params):
            raise ProjectionError(
                f"Policy denied action '{action}' with params {params}"
            )

    # ------------------------------------------------------------------
    # Public API: project
    # ------------------------------------------------------------------

    def project(
        self,
        capsule_id: str,
        workspace_dir: str,
        *,
        artifact_filter: Optional[Set[str]] = None,
        allow_existing_workspace: bool = False,
    ) -> ProjectionRecord:
        """
        Export the capsule's artifacts to a workspace directory.

        Args:
            capsule_id: Id of the capsule to project.
            workspace_dir: Absolute path to the workspace directory.
                It will be created if it does not exist.
            artifact_filter: If provided, only these artifact names are exported.
            allow_existing_workspace: If False, raise an error if the directory
                already exists and is non‑empty.

        Returns:
            A ProjectionRecord capturing the state of this projection.

        Raises:
            CapsuleNotFoundError: If the capsule does not exist.
            ProjectionStateError: If the workspace directory policy check fails.
            WorkspaceNotBoundedError: If workspace_dir escapes a bounded view.
        """
        self._enforce("project", {"capsule_id": capsule_id, "workspace_dir": workspace_dir})

        capsule = self._store.get(capsule_id)
        if capsule is None:
            raise CapsuleNotFoundError(f"Capsule '{capsule_id}' not found")

        ws_path = os.path.abspath(workspace_dir)

        # Boundedness: ensure the resolved path does not escape the intended workspace.
        # We'll simply check that it doesn't contain '..' and is a plausible directory.
        if not os.path.isabs(ws_path):
            raise WorkspaceNotBoundedError("workspace_dir must be an absolute path")
        if ".." in ws_path:
            raise WorkspaceNotBoundedError("workspace_dir must not contain '..'")

        # Existing workspace check
        if not allow_existing_workspace and os.path.isdir(ws_path) and os.listdir(ws_path):
            raise ProjectionStateError(
                f"Workspace directory '{ws_path}' already exists and is non‑empty"
            )

        os.makedirs(ws_path, exist_ok=True)

        # Create a new projection record
        projection_id = _generate_id()
        now = _now_iso()
        base_hash = _hash_dict(_canonical_artifacts(capsule.artifacts))

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO projection_records
               (projection_id, capsule_id, workspace_dir, status,
                base_artifact_hash, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                projection_id, capsule_id, ws_path,
                PROJECTION_STATUS_INITIALIZED, base_hash,
                now, now,
            ),
        )
        self._conn.commit()
        # Transition: INITIALIZED -> PROJECTING
        self._set_status(projection_id, PROJECTION_STATUS_PROJECTING, "starting projection")

        # Write artifacts to files
        for name, artifact in capsule.artifacts.items():
            if artifact_filter is not None and name not in artifact_filter:
                continue
            # artifact is a dict with 'value' and 'media_type'
            value = artifact.get("value", "") if isinstance(artifact, dict) else artifact
            file_path = os.path.join(ws_path, name)
            # Prevent writing outside workspace (symlink attacks) – enforce basename
            if os.path.dirname(file_path) != ws_path:
                raise WorkspaceNotBoundedError(
                    f"Artifact name '{name}' resolves outside workspace"
                )
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(_artifact_value_to_string(value))

        # Transition: PROJECTING -> PROJECTED
        self._set_status(projection_id, PROJECTION_STATUS_PROJECTED, "artifacts exported")
        return self._require_record(projection_id)

    # ------------------------------------------------------------------
    # Public API: sync
    # ------------------------------------------------------------------

    def sync(
        self,
        capsule_id: str,
        workspace_dir: str,
        *,
        include_diffs: bool = True,
    ) -> dict[str, Any]:
        """
        Detect changes in the workspace and update the capsule.

        For every file in the workspace that corresponds to a capsule
        artifact (by name), the file content is compared to the current
        artifact value.  If changed, a unified diff is computed (optional)
        and the artifact is updated.  New files become new artifacts.
        Missing files cause artifacts to be removed.  All changes are
        recorded in the capsule's provenance.

        Args:
            capsule_id: Id of the capsule to synchronize.
            workspace_dir: Absolute path to the workspace directory.
            include_diffs: If True (default), store unified diffs in provenance.

        Returns:
            A dict summarizing the changes applied, including diffs and object refs.

        Raises:
            CapsuleNotFoundError: If the capsule does not exist.
            ProjectionStateError: If the workspace policy check fails.
        """
        self._enforce("sync", {"capsule_id": capsule_id, "workspace_dir": workspace_dir})

        capsule = self._store.get(capsule_id)
        if capsule is None:
            raise CapsuleNotFoundError(f"Capsule '{capsule_id}' not found")

        ws_path = os.path.abspath(workspace_dir)
        if not os.path.isdir(ws_path):
            raise ProjectionStateError(f"Workspace directory '{ws_path}' does not exist")

        # Create a new projection record for the sync.
        projection_id = _generate_id()
        now = _now_iso()
        base_hash = _hash_dict(_canonical_artifacts(capsule.artifacts))

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO projection_records
               (projection_id, capsule_id, workspace_dir, status,
                base_artifact_hash, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                projection_id, capsule_id, ws_path,
                PROJECTION_STATUS_INITIALIZED, base_hash,
                now, now,
            ),
        )
        self._conn.commit()
        self._set_status(projection_id, PROJECTION_STATUS_SYNCING, "syncing changes")

        # Collect current artifacts (the 'base')
        base_artifacts: dict[str, Any] = {
            name: data.get("value", data) if isinstance(data, dict) else data
            for name, data in capsule.artifacts.items()
        }

        # Scan workspace files (only regular files, no hidden, no subdirs)
        workspace_files: dict[str, str] = {}
        try:
            for entry in os.listdir(ws_path):
                entry_path = os.path.join(ws_path, entry)
                if os.path.isfile(entry_path) and not entry.startswith("."):
                    with open(entry_path, "r", encoding="utf-8") as f:
                        workspace_files[entry] = f.read()
        except OSError as e:
            raise ProjectionStateError(f"Error reading workspace: {e}") from e

        changes: list[dict[str, Any]] = []
        updated_artifacts: dict[str, dict] = {}

        # Compare workspace files against base artifacts
        all_keys = set(base_artifacts.keys()) | set(workspace_files.keys())
        for name in sorted(all_keys):
            old_value = base_artifacts.get(name, "")  # before sync
            new_content = workspace_files.get(name)  # None if not present

            if new_content is None:
                # File missing – remove artifact if it existed
                if name in base_artifacts:
                    changes.append({
                        "artifact": name,
                        "operation": "removed",
                        "old_value": old_value,
                        "new_value": None,
                        "object_ref": _artifact_ref(capsule.capsule_id, name),
                    })
                continue

            # New file or modified
            if name not in base_artifacts or new_content != _artifact_value_to_string(old_value):
                # Compute diff if requested
                diff_text = ""
                if include_diffs:
                    old_text = _artifact_value_to_string(base_artifacts.get(name, "")) if name in base_artifacts else ""
                    diff_text = _compute_unified_diff(old_text, new_content, name)

                # Determine the actual value to store (try to preserve type)
                original_type = base_artifacts.get(name) if name in base_artifacts else new_content
                store_value = _string_to_artifact_value(new_content, original_type)

                changes.append({
                    "artifact": name,
                    "operation": "added" if name not in base_artifacts else "modified",
                    "old_value": old_value,
                    "new_value": store_value,
                    "diff": diff_text if diff_text else None,
                    "object_ref": _artifact_ref(capsule.capsule_id, name),
                })

                updated_artifacts[name] = {
                    "value": store_value,
                    "media_type": capsule.artifacts.get(name, {}).get("media_type", "text/plain"),
                }

        # Apply the changes to the capsule via direct database update
        new_artifacts = dict(capsule.artifacts)
        for name in workspace_files:
            if name in updated_artifacts:
                new_artifacts[name] = updated_artifacts[name]
        for name in base_artifacts:
            if name not in workspace_files and name in new_artifacts:
                del new_artifacts[name]

        new_artifacts_json = json.dumps(new_artifacts, sort_keys=True)
        conn = sqlite3.connect(self._store._db_path)
        conn.execute("UPDATE state_capsules SET artifacts = ? WHERE capsule_id = ?",
                     (new_artifacts_json, capsule_id))
        conn.commit()
        conn.close()

        # Update provenance: store the list of changes
        existing_provenance = dict(capsule.provenance)
        existing_provenance.setdefault("sync_changes", []).extend(changes)
        prov_json = json.dumps(existing_provenance, sort_keys=True, default=str)
        conn = sqlite3.connect(self._store._db_path)
        conn.execute("UPDATE state_capsules SET provenance = ? WHERE capsule_id = ?",
                     (prov_json, capsule_id))
        conn.commit()
        conn.close()

        # Record sync event in capsule store
        self._store.append_event(
            capsule_id,
            "workspace.synced",
            {"projection_id": projection_id, "changes_count": len(changes)},
        )

        # Transition: SYNCING -> SYNCED
        self._set_status(projection_id, PROJECTION_STATUS_SYNCED, f"synced {len(changes)} changes")

        return {
            "projection_id": projection_id,
            "capsule_id": capsule_id,
            "changes": changes,
            "new_artifact_count": len(new_artifacts),
        }

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def get_record(self, projection_id: str) -> ProjectionRecord:
        return self._require_record(projection_id)

    def get_events(self, projection_id: str) -> list[ProjectionEvent]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM projection_events WHERE projection_id = ? ORDER BY timestamp",
            (projection_id,),
        )
        rows = cur.fetchall()
        return [
            ProjectionEvent(
                event_id=row["event_id"],
                projection_id=row["projection_id"],
                from_status=row["from_status"],
                to_status=row["to_status"],
                reason=row["reason"],
                details=json.loads(row["details"]),
                timestamp=row["timestamp"],
            )
            for row in rows
        ]

    def close(self) -> None:
        self._conn.close()
