"""
File tree dissolution adapter: convert files and folders into capsule-backed
objects with provenance, schema, permissions, and reversible projections.

Implements the Old-World Dissolution Adapter wave (DS-352).
"""

from __future__ import annotations

import base64
import os
import stat
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from .state_capsule import StateCapsule, StateCapsuleStore
from .causal_ledger import CausalLedger, CausalEvent

if TYPE_CHECKING:
    from .capability_wallet import CapabilityWallet


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DISSOLUTION_OWNER = "ai-native-dissolver"
MANIFEST_SUFFIX = "_dissolution_manifest"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DissolutionError(Exception):
    """Base exception for dissolution adapter errors."""


class CapabilityDeniedError(DissolutionError):
    """Raised when a required capability grant is missing or denied."""

    def __init__(self, action: str, detail: str) -> None:
        self.action = action
        self.detail = detail
        super().__init__(f"Capability denied for {action}: {detail}")


class ProjectionError(DissolutionError):
    """Raised when projection fails."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class DissolutionState(Enum):
    """Lifecycle states of a dissolution adapter session."""

    CREATED = "created"
    SCANNING = "scanning"
    CAPSULATING = "capsulating"
    DISSOLVED = "dissolved"
    PROJECTING = "projecting"
    PROJECTED = "projected"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DissolutionResult:
    """Result of a successful dissolution operation."""

    dissolution_id: str
    state: DissolutionState
    manifest_capsule_id: str
    capsule_ids: List[str] = field(default_factory=list)
    manifest: Dict[str, str] = field(default_factory=dict)  # relpath -> capsule_id
    root_path: str = ""


@dataclass
class ProjectionResult:
    """Result of a projection operation."""

    dissolution_id: str
    success: bool
    state: DissolutionState
    target_root: str = ""
    files_created: int = 0
    directories_created: int = 0
    errors: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class FileTreeDissolutionAdapter:
    """Dissolve a filesystem tree into capsule-backed objects and project back.

    The adapter walks a directory tree, creates a StateCapsule for every file
    and directory, records provenance (original path, permissions, stats),
    attaches the file content (base64-encoded for safety) as an artifact,
    and stores the mapping from relative paths to capsule IDs in a special
    "dissolution manifest" capsule.

    The process is reversible: the ``project`` method uses the manifest to
    recreate the original directory structure from the capsule store.

    Authority, policy, and capability inputs:
    - ``CapabilityWallet`` can be injected for capability-gated operations.
    - ``CausalLedger`` can be injected to record an auditable event log.
    - Optional ``grant_id`` and ``policy`` parameters allow explicit
      capability checks for both dissolution and projection.
    """

    def __init__(
        self,
        store: StateCapsuleStore,
        ledger: Optional[CausalLedger] = None,
        wallet: Optional[CapabilityWallet] = None,
    ) -> None:
        self._store = store
        self._ledger = ledger
        self._wallet = wallet
        self.state = DissolutionState.CREATED

    # ------------------------------------------------------------------
    # Dissolution
    # ------------------------------------------------------------------

    def dissolve(
        self,
        source_root: str,
        *,
        dissolution_id: Optional[str] = None,
        grant_id: Optional[str] = None,
        policy: Optional[Dict[str, Any]] = None,
        owner: str = DEFAULT_DISSOLUTION_OWNER,
    ) -> DissolutionResult:
        """Dissolve the file tree under *source_root* into capsules.

        Args:
            source_root: Absolute path to the directory to dissolve.
            dissolution_id: If given, used as the dissolution identifier.
                Otherwise a new UUID is generated.
            grant_id: If a capability wallet is configured, this grant must
                allow the action ``"filesystem:read"``. If the check fails,
                ``CapabilityDeniedError`` is raised.
            policy: Optional policy dict (reserved for future constraints).
            owner: Owner string placed in every capsule.

        Returns:
            DissolutionResult with dissolution_id, manifest, capsule_ids.

        Raises:
            CapabilityDeniedError: If the wallet denies read access.
            OSError: If source_root is inaccessible.
        """
        # Check capability
        if self._wallet and grant_id:
            self._check_capability(grant_id, "filesystem:read",
                                   "Dissolution requires filesystem:read capability")

        self._set_state(DissolutionState.SCANNING)

        if dissolution_id is None:
            dissolution_id = str(uuid.uuid4())

        source_root = os.path.abspath(source_root)
        if not os.path.isdir(source_root):
            raise FileNotFoundError(f"Source root is not a directory: {source_root}")

        self._record_event("dissolution.started", actor_id=owner,
                           intent_id=dissolution_id, object_ref="",
                           authority_ref=f"grant:{grant_id}" if grant_id else "",
                           evidence={"source_root": source_root})

        # Scan the tree and build capsules
        manifest: Dict[str, str] = {}
        capsule_ids: List[str] = []
        # We'll walk the tree, top-down
        for dirpath, dirnames, filenames in os.walk(source_root):
            # Compute relative path
            rel_dir = os.path.relpath(dirpath, source_root)
            if rel_dir == ".":
                rel_dir = ""
            # Create capsule for this directory
            dir_abs = dirpath
            dir_capsule_id = self._create_directory_capsule(
                dissolution_id, rel_dir if rel_dir else "", owner, dir_abs
            )
            manifest[rel_dir if rel_dir else ""] = dir_capsule_id
            capsule_ids.append(dir_capsule_id)
            # Walk files
            for fname in filenames:
                file_abs = os.path.join(dirpath, fname)
                rel_file = os.path.join(rel_dir, fname) if rel_dir else fname
                file_capsule_id = self._create_file_capsule(
                    dissolution_id, rel_file, owner, file_abs
                )
                manifest[rel_file] = file_capsule_id
                capsule_ids.append(file_capsule_id)

        self._set_state(DissolutionState.CAPSULATING)

        # Create manifest capsule
        manifest_capsule_id = f"{dissolution_id}{MANIFEST_SUFFIX}"
        manifest_capsule = self._store.create(
            owner=owner,
            title=f"Dissolution Manifest {dissolution_id}",
            capsule_id=manifest_capsule_id,
            intent_id=dissolution_id,
        )
        self._store.attach_artifact(
            manifest_capsule_id,
            "dissolution_manifest",
            manifest,
            media_type="application/json",
        )
        self._record_event("dissolution.manifest_created",
                           actor_id=owner, intent_id=dissolution_id,
                           object_ref=f"ai://capsule/{manifest_capsule_id}",
                           authority_ref="",
                           evidence={"manifest_capsule_id": manifest_capsule_id,
                                     "manifest": manifest})

        self._set_state(DissolutionState.DISSOLVED)
        self._record_event("dissolution.completed", actor_id=owner,
                           intent_id=dissolution_id, object_ref="",
                           authority_ref="",
                           evidence={"root_path": source_root,
                                     "capsule_count": len(capsule_ids)})

        return DissolutionResult(
            dissolution_id=dissolution_id,
            state=self.state,
            manifest_capsule_id=manifest_capsule_id,
            capsule_ids=capsule_ids,
            manifest=manifest,
            root_path=source_root,
        )

    # ------------------------------------------------------------------
    # Projection
    # ------------------------------------------------------------------

    def project(
        self,
        dissolution_id: str,
        target_root: str,
        *,
        grant_id: Optional[str] = None,
        policy: Optional[Dict[str, Any]] = None,
        owner: str = DEFAULT_DISSOLUTION_OWNER,
    ) -> ProjectionResult:
        """Reconstruct the file tree from the dissolution capsules.

        Args:
            dissolution_id: The dissolution identifier whose manifest provides
                the path -> capsule_id mapping.
            target_root: Absolute directory under which the tree is recreated.
            grant_id: If a capability wallet is configured, this grant must
                allow the action ``"filesystem:write"``. Denial raises
                ``CapabilityDeniedError``.
            policy: Optional policy dict (reserved).
            owner: Owner identifier for event recording.

        Returns:
            ProjectionResult indicating success, counts, and errors.
        """
        if self._wallet and grant_id:
            self._check_capability(grant_id, "filesystem:write",
                                   "Projection requires filesystem:write capability")

        self._set_state(DissolutionState.PROJECTING)
        self._record_event("projection.started", actor_id=owner,
                           intent_id=dissolution_id, object_ref="",
                           authority_ref=f"grant:{grant_id}" if grant_id else "",
                           evidence={"target_root": target_root})

        # Retrieve manifest capsule
        manifest_capsule_id = f"{dissolution_id}{MANIFEST_SUFFIX}"
        try:
            manifest_capsule = self._store.require(manifest_capsule_id)
        except KeyError:
            self._set_state(DissolutionState.ERROR)
            raise ProjectionError(
                f"Manifest capsule not found: {manifest_capsule_id}"
            )

        manifest_artifact = manifest_capsule.artifacts.get("dissolution_manifest")
        if not manifest_artifact or isinstance(manifest_artifact, dict) is False:
            raise ProjectionError("Dissolution manifest artifact is missing or malformed")

        manifest: Dict[str, str] = manifest_artifact.get("value", {})
        if not isinstance(manifest, dict):
            raise ProjectionError("Manifest value is not a dict")

        target_root = os.path.abspath(target_root)
        os.makedirs(target_root, exist_ok=True)

        files_created = 0
        dirs_created = 0
        errors: List[str] = []

        # Sort paths by depth so that parent directories are created first
        sorted_paths = sorted(manifest.keys(),
                              key=lambda p: (p.count(os.sep), p))

        created_dirs: Set[str] = set()
        for rel_path in sorted_paths:
            capsule_id = manifest[rel_path]
            try:
                capsule = self._store.require(capsule_id)
            except KeyError:
                errors.append(f"Capsule {capsule_id} for path {rel_path} not found")
                continue

            # Reconstruct absolute path
            dest = os.path.join(target_root, rel_path) if rel_path else target_root

            # Determine if directory or file
            is_dir = capsule.artifacts.get("is_directory")
            if is_dir is None:
                # Fallback: check provenance for os stat
                prov_stats = capsule.provenance.get("original_stats", {})
                is_dir = prov_stats.get("is_dir", False)
            else:
                is_dir = is_dir.get("value", False)

            if is_dir:
                os.makedirs(dest, exist_ok=True)
                dirs_created += 1
                created_dirs.add(rel_path)
                # Restore metadata if available (permissions, mtime)
                self._restore_metadata(dest, capsule)
                self._record_event("projection.dir_created", actor_id=owner,
                                   intent_id=dissolution_id,
                                   object_ref=f"ai://capsule/{capsule_id}",
                                   authority_ref="",
                                   evidence={"path": rel_path})
            else:
                # Ensure parent directory exists
                parent_rel = os.path.dirname(rel_path)
                if parent_rel and parent_rel not in created_dirs:
                    os.makedirs(os.path.join(target_root, parent_rel), exist_ok=True)
                    # Optionally create directory capsules here? But not needed.

                # Write file content
                content_artifact = capsule.artifacts.get("content_base64")
                if not content_artifact:
                    errors.append(f"No content artifact for {rel_path}")
                    continue
                content_b64 = content_artifact.get("value")
                if not isinstance(content_b64, str):
                    errors.append(f"Invalid content encoding for {rel_path}")
                    continue
                try:
                    content_bytes = base64.b64decode(content_b64)
                except Exception as e:
                    errors.append(f"Base64 decode error for {rel_path}: {e}")
                    continue

                with open(dest, "wb") as f:
                    f.write(content_bytes)

                files_created += 1
                # Restore metadata
                self._restore_metadata(dest, capsule)
                self._record_event("projection.file_created", actor_id=owner,
                                   intent_id=dissolution_id,
                                   object_ref=f"ai://capsule/{capsule_id}",
                                   authority_ref="",
                                   evidence={"path": rel_path,
                                             "size_bytes": len(content_bytes)})

        self._set_state(DissolutionState.PROJECTED)
        self._record_event("projection.completed", actor_id=owner,
                           intent_id=dissolution_id, object_ref="",
                           authority_ref="",
                           evidence={"target_root": target_root,
                                     "files_created": files_created,
                                     "directories_created": dirs_created,
                                     "errors": errors})

        return ProjectionResult(
            dissolution_id=dissolution_id,
            success=len(errors) == 0,
            state=self.state,
            target_root=target_root,
            files_created=files_created,
            directories_created=dirs_created,
            errors=errors,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _create_file_capsule(
        self,
        dissolution_id: str,
        rel_path: str,
        owner: str,
        abs_path: str,
    ) -> str:
        """Create a capsule for a single file."""
        capsule_id = str(uuid.uuid4())
        title = f"file:{rel_path}"
        # Read file bytes
        with open(abs_path, "rb") as fh:
            raw = fh.read()
        content_b64 = base64.b64encode(raw).decode("ascii")

        st = os.stat(abs_path)
        provenance = {
            "original_path": rel_path,
            "dissolution_id": dissolution_id,
            "original_stats": {
                "size": st.st_size,
                "mtime": st.st_mtime,
                "inode": st.st_ino,
                "mode": st.st_mode,
                "is_dir": False,
            },
        }
        capsule = self._store.create(
            owner=owner,
            title=title,
            capsule_id=capsule_id,
            intent_id=dissolution_id,
        )
        self._store.add_provenance(capsule_id, "file_info", provenance)
        self._store.attach_artifact(
            capsule_id, "content_base64", content_b64, media_type="application/base64"
        )
        self._store.attach_artifact(
            capsule_id, "is_directory", False, media_type="application/json"
        )
        self._record_event("dissolution.file_processed", actor_id=owner,
                           intent_id=dissolution_id,
                           object_ref=f"ai://capsule/{capsule_id}",
                           authority_ref="",
                           evidence={"path": rel_path, "size": st.st_size})
        return capsule_id

    def _create_directory_capsule(
        self,
        dissolution_id: str,
        rel_dir: str,
        owner: str,
        abs_path: str,
    ) -> str:
        """Create a capsule for a directory."""
        capsule_id = str(uuid.uuid4())
        title = f"dir:{rel_dir}" if rel_dir else "root"
        st = os.stat(abs_path)
        provenance = {
            "original_path": rel_dir if rel_dir else ".",
            "dissolution_id": dissolution_id,
            "original_stats": {
                "mtime": st.st_mtime,
                "inode": st.st_ino,
                "mode": st.st_mode,
                "is_dir": True,
            },
        }
        capsule = self._store.create(
            owner=owner,
            title=title,
            capsule_id=capsule_id,
            intent_id=dissolution_id,
        )
        self._store.add_provenance(capsule_id, "directory_info", provenance)
        self._store.attach_artifact(
            capsule_id, "is_directory", True, media_type="application/json"
        )
        self._record_event("dissolution.dir_processed", actor_id=owner,
                           intent_id=dissolution_id,
                           object_ref=f"ai://capsule/{capsule_id}",
                           authority_ref="",
                           evidence={"path": rel_dir if rel_dir else "."})
        return capsule_id

    def _check_capability(self, grant_id: str, action: str, detail: str) -> None:
        """Raise CapabilityDeniedError if the wallet denies the action."""
        # We need the wallet’s authorize_action method.
        # Construct a minimal Action-like object.
        class _Action:
            def __init__(self, kind: str, target_id: str = "", payload: Dict[str, Any] = None):
                self.kind = kind
                self.target_id = target_id
                self.payload = payload or {}
        action_obj = _Action(kind=action)
        try:
            # wallet.authorize_action might need a grant_id and action.
            # Use getattr for robustness.
            decide_fn = getattr(self._wallet, "authorize_action", None)
            if decide_fn is None:
                # Fallback: check if any grant matches (simplified).
                # We assume wallet has a "require" that returns a grant with allowed_actions.
                grant = self._wallet.require(grant_id)
                allowed = grant.allowed_actions if hasattr(grant, "allowed_actions") else frozenset()
                if action not in allowed and "*" not in allowed:
                    raise CapabilityDeniedError(action, detail)
            else:
                decision = decide_fn(grant_id=grant_id, action=action_obj,
                                     adapter_name="file_tree_dissolution")
                if not decision.allowed:
                    raise CapabilityDeniedError(action, decision.reason)
        except KeyError:
            raise CapabilityDeniedError(action, f"Grant {grant_id} not found")
        except CapabilityDeniedError:
            raise
        except Exception as e:
            raise CapabilityDeniedError(action, f"Wallet error: {e}")

    def _set_state(self, state: DissolutionState) -> None:
        self.state = state

    def _record_event(
        self,
        event_type: str,
        actor_id: str,
        intent_id: str,
        object_ref: str,
        authority_ref: str,
        evidence: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._ledger is None:
            return
        try:
            self._ledger.append(
                event_type=event_type,
                actor_id=actor_id,
                intent_id=intent_id,
                object_ref=object_ref,
                authority_ref=authority_ref,
                evidence=evidence,
                metadata=metadata or {},
            )
        except Exception:
            # Event recording should never break the main flow
            pass

    def _restore_metadata(self, dest: str, capsule: StateCapsule) -> None:
        """Optionally restore file metadata (mode, mtime) from provenance."""
        # Extract provenance dict (stored under key "file_info" or "directory_info")
        prov = None
        for key in ("file_info", "directory_info"):
            prov_entry = capsule.provenance.get(key)
            if prov_entry and isinstance(prov_entry, dict):
                prov = prov_entry
                break
        if not prov:
            return
        stats = prov.get("original_stats")
        if not stats or not isinstance(stats, dict):
            return
        # Attempt to restore mode
        mode = stats.get("mode")
        if mode is not None:
            try:
                os.chmod(dest, mode)
            except OSError:
                pass
        # Restore mtime
        mtime = stats.get("mtime")
        if mtime is not None:
            try:
                os.utime(dest, (mtime, mtime))
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Convenience class methods for persistence-less usage
    # ------------------------------------------------------------------

    @classmethod
    def dissolve_to_store(
        cls,
        source_root: str,
        store: StateCapsuleStore,
        ledger: Optional[CausalLedger] = None,
        **kwargs,
    ) -> DissolutionResult:
        """Convenience: create adapter, dissolve, return result."""
        adapter = cls(store=store, ledger=ledger)
        return adapter.dissolve(source_root, **kwargs)

    @classmethod
    def project_from_store(
        cls,
        dissolution_id: str,
        target_root: str,
        store: StateCapsuleStore,
        ledger: Optional[CausalLedger] = None,
        **kwargs,
    ) -> ProjectionResult:
        """Convenience: create adapter, project, return result."""
        adapter = cls(store=store, ledger=ledger)
        return adapter.project(dissolution_id, target_root, **kwargs)
