"""
Compatibility matrix for AI-native protocol versions.

Tracks compatibility between different protocol, object schema, and SDK
versions, and provides migration path lookups.  Version entries are
managed with explicit policy/capability/proof requirements for mutation
so that later waves can inspect and verify decisions.
"""

from __future__ import annotations

import json
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.python_sdk import (
    PolicyRequiredError,
    set_policy_enforcement,
    _require_policy,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMPATIBILITY_MATRIX_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CompatibilityMatrixError(Exception):
    """Base exception for compatibility matrix errors."""
    pass


class InvalidVersionError(CompatibilityMatrixError):
    """Raised when a version specification is invalid."""
    pass


class EntryNotFoundError(CompatibilityMatrixError):
    """Raised when an entry ID is not found."""
    pass


class MigrationPathError(CompatibilityMatrixError):
    """Raised when no migration path exists."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CompatibilityType(Enum):
    """Types of compatibility relationships between versions."""
    SUPPORTS = "supports"
    MIGRATES_TO = "migrates_to"
    EQUIVALENT = "equivalent"
    BREAKS = "breaks"

    @classmethod
    def from_str(cls, s: str) -> "CompatibilityType":
        for member in cls:
            if member.value == s:
                return member
        raise ValueError(f"Invalid compatibility type: {s!r}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VersionInfo:
    """Identifies a specific version within a namespace.

    Examples:
        VersionInfo("protocol", "agent_port", "1.0.0")
        VersionInfo("object_schema", "intent", "1.0.0")
        VersionInfo("sdk", "AINativeSDK", "0.5.0")
    """
    domain: str
    name: str
    version: str

    def __post_init__(self) -> None:
        if not self.domain or not isinstance(self.domain, str):
            raise InvalidVersionError(f"domain must be a non‑empty string, got {self.domain!r}")
        if not self.name or not isinstance(self.name, str):
            raise InvalidVersionError(f"name must be a non‑empty string, got {self.name!r}")
        if not self.version or not isinstance(self.version, str):
            raise InvalidVersionError(f"version must be a non‑empty string, got {self.version!r}")

    def to_dict(self) -> Dict[str, str]:
        return {"domain": self.domain, "name": self.name, "version": self.version}

    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> "VersionInfo":
        return cls(domain=data.get("domain", ""),
                   name=data.get("name", ""),
                   version=data.get("version", ""))

    def __str__(self) -> str:
        return f"{self.domain}/{self.name}@{self.version}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VersionInfo):
            return NotImplemented
        return (self.domain == other.domain and
                self.name == other.name and
                self.version == other.version)

    def __hash__(self) -> int:
        return hash((self.domain, self.name, self.version))


@dataclass
class CompatibilityEntry:
    """A single compatibility statement between two versions.

    Attributes:
        entry_id: unique identifier.
        source_version, target_version: the two endpoints.
        compatibility: the relationship type.
        migration_path_desc: human‑readable description of migration steps.
        created_at, updated_at: timestamps.
        metadata: optional free‑form metadata.
    """
    entry_id: str
    source_version: VersionInfo
    target_version: VersionInfo
    compatibility: CompatibilityType
    migration_path_desc: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if not self.entry_id:
            self.entry_id = _generate_id()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "source_version": self.source_version.to_dict(),
            "target_version": self.target_version.to_dict(),
            "compatibility": self.compatibility.value,
            "migration_path_desc": self.migration_path_desc,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CompatibilityEntry":
        entry = cls(
            entry_id=data.get("entry_id", ""),
            source_version=VersionInfo.from_dict(data["source_version"]),
            target_version=VersionInfo.from_dict(data["target_version"]),
            compatibility=CompatibilityType.from_str(data["compatibility"]),
            migration_path_desc=data.get("migration_path_desc", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )
        return entry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Compatibility Matrix
# ---------------------------------------------------------------------------

@dataclass
class CompatibilityMatrix:
    """Maintains a graph of compatibility entries between version specifications.

    All mutation methods require an explicit ``policy`` argument.  When global
    policy enforcement is enabled (see ``agent_environment_lab.ai_native.python_sdk.set_policy_enforcement``)
    a ``PolicyRequiredError`` is raised if ``policy`` is ``None``.
    """
    _entries: Dict[str, CompatibilityEntry] = field(default_factory=dict)
    _version_index: Dict[VersionInfo, List[str]] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------
    # Mutation operations (require policy)
    # ------------------------------------------------------------------

    def add_entry(
        self,
        source_version: VersionInfo,
        target_version: VersionInfo,
        compatibility: CompatibilityType,
        migration_path_desc: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        policy: Any = None,
    ) -> CompatibilityEntry:
        """Add a new compatibility entry.

        Args:
            source_version: The source version.
            target_version: The target version.
            compatibility: The relationship type.
            migration_path_desc: Optional description of migration steps.
            metadata: Optional metadata dict.
            policy: Required policy input when enforcement is active.

        Returns:
            The newly created CompatibilityEntry.

        Raises:
            PolicyRequiredError: If policy is required but ``None``.
        """
        _require_policy(policy, "add_compatibility_entry")
        entry = CompatibilityEntry(
            entry_id=_generate_id(),
            source_version=source_version,
            target_version=target_version,
            compatibility=compatibility,
            migration_path_desc=migration_path_desc,
            metadata=metadata or {},
        )
        self._entries[entry.entry_id] = entry
        self._index_version(source_version, entry.entry_id)
        self._index_version(target_version, entry.entry_id)
        return entry

    def remove_entry(self, entry_id: str, policy: Any = None) -> None:
        """Remove an entry by its ID.

        Args:
            entry_id: The ID of the entry to remove.
            policy: Required policy input when enforcement is active.

        Raises:
            EntryNotFoundError: If the entry does not exist.
            PolicyRequiredError: If policy is required but ``None``.
        """
        _require_policy(policy, "remove_compatibility_entry")
        if entry_id not in self._entries:
            raise EntryNotFoundError(f"Entry {entry_id!r} not found")
        entry = self._entries[entry_id]
        self._unindex_version(entry.source_version, entry_id)
        self._unindex_version(entry.target_version, entry_id)
        del self._entries[entry_id]

    def update_entry(
        self,
        entry_id: str,
        compatibility: Optional[CompatibilityType] = None,
        migration_path_desc: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        policy: Any = None,
    ) -> CompatibilityEntry:
        """Update mutable fields of an existing entry.

        Only non‑None arguments are applied.

        Args:
            entry_id: The ID of the entry to update.
            compatibility: New compatibility type if provided.
            migration_path_desc: New migration description if provided.
            metadata: New metadata if provided.
            policy: Required policy input when enforcement is active.

        Returns:
            The updated CompatibilityEntry.

        Raises:
            EntryNotFoundError: If the entry does not exist.
            PolicyRequiredError: If policy is required but ``None``.
        """
        _require_policy(policy, "update_compatibility_entry")
        if entry_id not in self._entries:
            raise EntryNotFoundError(f"Entry {entry_id!r} not found")
        entry = self._entries[entry_id]
        if compatibility is not None:
            entry.compatibility = compatibility
        if migration_path_desc is not None:
            entry.migration_path_desc = migration_path_desc
        if metadata is not None:
            entry.metadata = dict(metadata)
        entry.updated_at = _now_iso()
        return entry

    # ------------------------------------------------------------------
    # Query operations (no policy required)
    # ------------------------------------------------------------------

    def get_entry(self, entry_id: str) -> CompatibilityEntry:
        """Return an entry by its ID.

        Raises:
            EntryNotFoundError: If no such entry exists.
        """
        if entry_id not in self._entries:
            raise EntryNotFoundError(f"Entry {entry_id!r} not found")
        return self._entries[entry_id]

    def list_entries(self) -> List[CompatibilityEntry]:
        """Return all registered entries."""
        return list(self._entries.values())

    def find_entries(
        self,
        source_version: Optional[VersionInfo] = None,
        target_version: Optional[VersionInfo] = None,
        compatibility: Optional[CompatibilityType] = None,
    ) -> List[CompatibilityEntry]:
        """Filter entries by source, target, and/or compatibility type."""
        results: List[CompatibilityEntry] = []
        for entry in self._entries.values():
            if source_version is not None and entry.source_version != source_version:
                continue
            if target_version is not None and entry.target_version != target_version:
                continue
            if compatibility is not None and entry.compatibility != compatibility:
                continue
            results.append(entry)
        return results

    def check_compatibility(self, source: VersionInfo, target: VersionInfo) -> bool:
        """Return ``True`` if *source* is directly compatible with *target*.

        Direct compatibility means there exists an entry with compatibility
        ``SUPPORTS``, ``MIGRATES_TO``, or ``EQUIVALENT`` pointing from *source*
        to *target*.
        """
        entries = self.find_entries(source_version=source, target_version=target)
        for entry in entries:
            if entry.compatibility in (
                CompatibilityType.SUPPORTS,
                CompatibilityType.MIGRATES_TO,
                CompatibilityType.EQUIVALENT,
            ):
                return True
        return False

    def find_migration_chain(
        self,
        source: VersionInfo,
        target: VersionInfo,
        max_depth: int = 100,
    ) -> List[CompatibilityEntry]:
        """Find the shortest chain of **MIGRATES_TO** edges from *source* to *target*.

        Only entries whose ``compatibility`` is ``MIGRATES_TO`` are traversed.
        The returned list contains the entries in order from source to target
        (i.e. the first entry departs from *source*; the last arrives at
        *target*).  If *source* already equals *target*, an empty list is
        returned.

        Args:
            source: Starting version.
            target: Desired end version.
            max_depth: Maximum search depth (default 100).

        Returns:
            List of CompatibilityEntry forming the migration path.

        Raises:
            MigrationPathError: If no migration path exists.
        """
        if source == target:
            return []  # trivial path

        visited = {source}
        queue = deque()
        queue.append((source, []))  # (current_vertex, path_entries_so_far)

        while queue:
            current, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            outgoing = self.find_entries(
                source_version=current,
                compatibility=CompatibilityType.MIGRATES_TO,
            )
            for entry in outgoing:
                nxt = entry.target_version
                if nxt == target:
                    return path + [entry]
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, path + [entry]))

        raise MigrationPathError(f"No migration path from {source} to {target}")

    def can_migrate(self, source: VersionInfo, target: VersionInfo) -> bool:
        """Check whether migration from *source* to *target* is possible.

        Returns ``True`` if a non‑empty chain of ``MIGRATES_TO`` edges exists,
        or if *source* already equals *target*; ``False`` otherwise.
        """
        try:
            self.find_migration_chain(source, target)
            return True
        except MigrationPathError:
            return False

    # ------------------------------------------------------------------
    # Index helpers
    # ------------------------------------------------------------------

    def _index_version(self, version: VersionInfo, entry_id: str) -> None:
        self._version_index.setdefault(version, []).append(entry_id)

    def _unindex_version(self, version: VersionInfo, entry_id: str) -> None:
        ids = self._version_index.get(version, [])
        if entry_id in ids:
            ids.remove(entry_id)
            if not ids:
                del self._version_index[version]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entries": {eid: entry.to_dict() for eid, entry in self._entries.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CompatibilityMatrix":
        matrix = cls()
        entries_dict = data.get("entries", {})
        for eid, e_data in entries_dict.items():
            entry = CompatibilityEntry.from_dict(e_data)
            matrix._entries[eid] = entry
            matrix._index_version(entry.source_version, eid)
            matrix._index_version(entry.target_version, eid)
        return matrix

    def to_json(self) -> str:
        """Serialize the matrix to a JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> "CompatibilityMatrix":
        """Deserialize a matrix from a JSON string."""
        data = json.loads(json_str)
        if not isinstance(data, dict):
            raise TypeError("JSON root must be a dict")
        return cls.from_dict(data)

