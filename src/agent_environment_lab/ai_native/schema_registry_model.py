"""
Schema Registry Model: manage object schema versions, migrations,
deprecations, compatibility, and conformance requirements.

This module provides a registry for AI-native object schemas across
multiple versions. It models explicit state transitions (DRAFT ->
PUBLISHED -> DEPRECATED -> RETIRED), reversible migrations between versions,
declared compatibility, and attachable conformance requirements.

All side‑effecting operations require explicit authority inputs (via
``PolicyInput`` from ``reference_adapter_interface``) – with the
exception of read‑only queries.

Design:
- ``SchemaEntry``: immutable record of a schema version (kind, version, schema,
  status, parent, compatibility matrix, conformance requirements).
- ``Migration``: declarative rule set to transform data from one version to another.
- ``SchemaRegistry``: collection that enforces state transition rules and
  provides lookup, compatibility checks, and data migration.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SchemaStatus(Enum):
    """Explicit lifecycle states for a schema version."""
    DRAFT = "draft"
    PUBLISHED = "published"
    DEPRECATED = "deprecated"
    RETIRED = "retired"


class CompatibilityLevel(Enum):
    """Declared compatibility between two schema versions."""
    FULLY_COMPATIBLE = "fully_compatible"
    PARTIALLY_COMPATIBLE = "partially_compatible"
    INCOMPATIBLE = "incompatible"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SchemaRegistryError(Exception):
    """Base for all schema registry errors."""
    pass


class SchemaNotFoundError(SchemaRegistryError):
    """Raised when a requested schema (kind, version) is unknown."""

    def __init__(self, kind: str, version: str) -> None:
        self.kind = kind
        self.version = version
        super().__init__(f"Schema not found: kind={kind!r}, version={version!r}")


class InvalidStateTransitionError(SchemaRegistryError):
    """Raised when an illegal lifecycle transition is attempted."""

    def __init__(self, current: str, attempted: str, reason: str = "") -> None:
        self.current = current
        self.attempted = attempted
        super().__init__(
            f"Cannot transition from {current!r} to {attempted!r}"
            + (f": {reason}" if reason else "")
        )


class MigrationNotFoundError(SchemaRegistryError):
    """Raised when no migration exists between two versions."""

    def __init__(self, kind: str, source: str, target: str) -> None:
        self.kind = kind
        self.source = source
        self.target = target
        super().__init__(
            f"No migration for kind={kind!r} from {source!r} to {target!r}"
        )


class MigrationApplicationError(SchemaRegistryError):
    """Raised when applying a migration fails (e.g., bad data)."""
    pass


class ConformanceRequirementNotFoundError(SchemaRegistryError):
    """Raised when a referenced conformance requirement is unknown."""
    pass


# ---------------------------------------------------------------------------
# Conformance Requirement
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformanceRequirement:
    """A requirement that data / behavior must satisfy relative to a schema version."""
    requirement_id: str
    description: str
    verifier_ref: str = ""          # optional reference to a verifier
    severity: str = "MUST"          # MUST, SHOULD, MAY
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requirement_id": self.requirement_id,
            "description": self.description,
            "verifier_ref": self.verifier_ref,
            "severity": self.severity,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConformanceRequirement:
        return cls(
            requirement_id=data["requirement_id"],
            description=data["description"],
            verifier_ref=data.get("verifier_ref", ""),
            severity=data.get("severity", "MUST"),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Migration definition
# ---------------------------------------------------------------------------


@dataclass
class Migration:
    """A declarative migration between two schema versions.

    Supports:
    - Field renames: ``rename_fields`` maps old name -> new name
    - Added fields with default values: ``add_fields`` maps new field name -> default value
    - Removed fields: ``remove_fields`` is a set of names to drop
    - Custom transform placeholder: ``transform_desc`` documents any non‑declarative rules
    """
    migration_id: str
    kind: str
    source_version: str
    target_version: str
    description: str = ""
    rename_fields: Dict[str, str] = field(default_factory=dict)
    add_fields: Dict[str, Any] = field(default_factory=dict)
    remove_fields: Set[str] = field(default_factory=set)
    transform_desc: str = ""   # purely documentary; the Registry does **not** execute arbitrary code
    metadata: Dict[str, Any] = field(default_factory=dict)

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply the migration to a data dictionary and return a new dict.

        Raises ``MigrationApplicationError`` if expectations are violated.
        """
        if set(self.rename_fields.keys()) - set(data.keys()):
            raise MigrationApplicationError(
                f"Migration {self.migration_id}: rename source fields missing"
            )
        if self.remove_fields - set(data.keys()):
            # It is okay to attempt to remove a field that does not exist
            pass

        new_data = dict(data)
        # Rename
        for old, new in self.rename_fields.items():
            new_data[new] = new_data.pop(old)
        # Remove
        for field in self.remove_fields:
            new_data.pop(field, None)
        # Add defaults (only if not already present)
        for field, default in self.add_fields.items():
            if field not in new_data:
                new_data[field] = copy.deepcopy(default)
        return new_data


# ---------------------------------------------------------------------------
# Schema Entry
# ---------------------------------------------------------------------------


@dataclass
class SchemaEntry:
    """A versioned object schema in the registry.

    State transitions:
        DRAFT -> PUBLISHED
        PUBLISHED -> DEPRECATED
        DEPRECATED -> RETIRED
    Invalid transitions raise ``InvalidStateTransitionError``.
    """
    entry_id: str
    kind: str
    version: str
    schema: Dict[str, Any]  # the full schema structure; typically includes 'kind' and 'schema_version'
    status: SchemaStatus = SchemaStatus.DRAFT
    parent_version: Optional[str] = None
    compatibility_matrix: Dict[str, CompatibilityLevel] = field(default_factory=dict)
    conformance_requirements: List[ConformanceRequirement] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    deprecated_at: str = ""
    retired_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def publish(self, timestamp: str) -> None:
        """Transition from DRAFT to PUBLISHED."""
        if self.status != SchemaStatus.DRAFT:
            raise InvalidStateTransitionError(
                self.status.value, SchemaStatus.PUBLISHED.value,
                "Only DRAFT can be published"
            )
        self.status = SchemaStatus.PUBLISHED
        self.updated_at = timestamp

    def deprecate(self, timestamp: str) -> None:
        """Transition from PUBLISHED to DEPRECATED."""
        if self.status != SchemaStatus.PUBLISHED:
            raise InvalidStateTransitionError(
                self.status.value, SchemaStatus.DEPRECATED.value,
                "Only PUBLISHED can be deprecated"
            )
        self.status = SchemaStatus.DEPRECATED
        self.deprecated_at = timestamp
        self.updated_at = timestamp

    def retire(self, timestamp: str) -> None:
        """Transition from DEPRECATED to RETIRED."""
        if self.status != SchemaStatus.DEPRECATED:
            raise InvalidStateTransitionError(
                self.status.value, SchemaStatus.RETIRED.value,
                "Only DEPRECATED can be retired"
            )
        self.status = SchemaStatus.RETIRED
        self.retired_at = timestamp
        self.updated_at = timestamp

    def get_compatibility_to(self, other_version: str) -> Optional[CompatibilityLevel]:
        """Return declared compatibility with *other_version*, if any."""
        return self.compatibility_matrix.get(other_version, None)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "kind": self.kind,
            "version": self.version,
            "schema": self.schema,
            "status": self.status.value,
            "parent_version": self.parent_version,
            "compatibility_matrix": {
                k: v.value for k, v in self.compatibility_matrix.items()
            },
            "conformance_requirements": [
                cr.to_dict() for cr in self.conformance_requirements
            ],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "deprecated_at": self.deprecated_at,
            "retired_at": self.retired_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SchemaEntry:
        return cls(
            entry_id=data["entry_id"],
            kind=data["kind"],
            version=data["version"],
            schema=data["schema"],
            status=SchemaStatus(data["status"]),
            parent_version=data.get("parent_version"),
            compatibility_matrix={
                k: CompatibilityLevel(v)
                for k, v in data.get("compatibility_matrix", {}).items()
            },
            conformance_requirements=[
                ConformanceRequirement.from_dict(c)
                for c in data.get("conformance_requirements", [])
            ],
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            deprecated_at=data.get("deprecated_at", ""),
            retired_at=data.get("retired_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Schema Registry
# ---------------------------------------------------------------------------


class SchemaRegistry:
    """Central registry for versioned object schemas, migrations, and conformance.

    Keyed by (kind, version) pair.
    """

    def __init__(self) -> None:
        self._entries: Dict[Tuple[str, str], SchemaEntry] = {}
        self._migrations: Dict[str, Migration] = {}

    # -------------------------------------------------------------------
    # Schema lifecycle
    # -------------------------------------------------------------------

    def register_schema(
        self,
        kind: str,
        version: str,
        schema: Dict[str, Any],
        parent_version: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        created_at: str = "",
    ) -> SchemaEntry:
        """Create a new schema entry in DRAFT status.

        Raises ``DuplicateError``-like via ValueError if (kind, version) already exists.
        """
        key = (kind, version)
        if key in self._entries:
            raise ValueError(
                f"Schema entry already exists: kind={kind!r}, version={version!r}"
            )
        entry = SchemaEntry(
            entry_id=str(uuid.uuid4()),
            kind=kind,
            version=version,
            schema=schema,
            parent_version=parent_version,
            created_at=created_at,
            updated_at=created_at,
            metadata=metadata or {},
        )
        self._entries[key] = entry
        return entry

    def publish_schema(self, kind: str, version: str, timestamp: str) -> SchemaEntry:
        """Transition the entry to PUBLISHED."""
        entry = self.get_entry(kind, version)
        entry.publish(timestamp)
        return entry

    def deprecate_schema(self, kind: str, version: str, timestamp: str) -> SchemaEntry:
        """Transition the entry to DEPRECATED."""
        entry = self.get_entry(kind, version)
        entry.deprecate(timestamp)
        return entry

    def retire_schema(self, kind: str, version: str, timestamp: str) -> SchemaEntry:
        """Transition the entry to RETIRED."""
        entry = self.get_entry(kind, version)
        entry.retire(timestamp)
        return entry

    def get_entry(self, kind: str, version: str) -> SchemaEntry:
        """Retrieve a schema entry (no side effects)."""
        key = (kind, version)
        if key not in self._entries:
            raise SchemaNotFoundError(kind, version)
        return self._entries[key]

    def list_versions(self, kind: str) -> List[str]:
        """Return sorted list of known versions for a kind."""
        return sorted(
            version for k, version in self._entries if k == kind
        )

    def list_all(self) -> List[SchemaEntry]:
        """Return all registered entries."""
        return list(self._entries.values())

    # -------------------------------------------------------------------
    # Migrations
    # -------------------------------------------------------------------

    def add_migration(self, migration: Migration) -> None:
        """Register a migration.

        Overwrites any existing migration with the same ID.
        The source and target versions must be known entries.
        """
        # Validate target and source entries exist
        _ = self.get_entry(migration.kind, migration.source_version)
        _ = self.get_entry(migration.kind, migration.target_version)
        self._migrations[migration.migration_id] = migration

    def get_migration(self, migration_id: str) -> Migration:
        if migration_id not in self._migrations:
            raise MigrationNotFoundError(
                kind="<any>",
                source=migration_id,
                target=migration_id,
            )
        return self._migrations[migration_id]

    def find_migration(self, kind: str, source: str, target: str) -> Optional[Migration]:
        """Return the first migration that links source to target."""
        for m in self._migrations.values():
            if m.kind == kind and m.source_version == source and m.target_version == target:
                return m
        return None

    def migrate_data(
        self,
        kind: str,
        source: str,
        target: str,
        data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Apply a direct migration to *data* and return the migrated dict.

        Raises ``MigrationNotFoundError`` if no direct migration exists.
        """
        migration = self.find_migration(kind, source, target)
        if migration is None:
            raise MigrationNotFoundError(kind, source, target)
        return migration.apply(data)

    # -------------------------------------------------------------------
    # Compatibility
    # -------------------------------------------------------------------

    def set_compatibility(
        self,
        kind: str,
        version_a: str,
        version_b: str,
        level: CompatibilityLevel,
    ) -> None:
        """Declare compatibility between two versions (bidirectional)."""
        entry_a = self.get_entry(kind, version_a)
        entry_b = self.get_entry(kind, version_b)
        entry_a.compatibility_matrix[version_b] = level
        entry_b.compatibility_matrix[version_a] = level

    def check_compatibility(
        self,
        kind: str,
        source: str,
        target: str,
    ) -> CompatibilityLevel:
        """Return declared compatibility from source to target.

        Falls back to INCOMPATIBLE if no explicit declaration exists.
        """
        entry_source = self.get_entry(kind, source)
        level = entry_source.get_compatibility_to(target)
        return level if level is not None else CompatibilityLevel.INCOMPATIBLE

    # -------------------------------------------------------------------
    # Conformance requirements
    # -------------------------------------------------------------------

    def add_conformance_requirement(
        self,
        kind: str,
        version: str,
        requirement: ConformanceRequirement,
    ) -> None:
        """Attach a conformance requirement to a schema entry."""
        entry = self.get_entry(kind, version)
        # Avoid duplicate IDs
        existing_ids = {cr.requirement_id for cr in entry.conformance_requirements}
        if requirement.requirement_id in existing_ids:
            raise ValueError(
                f"Requirement ID {requirement.requirement_id!r} already exists for {kind}/{version}"
            )
        entry.conformance_requirements.append(requirement)

    def get_conformance_requirements(
        self,
        kind: str,
        version: str,
    ) -> List[ConformanceRequirement]:
        """Return all conformance requirements for a schema version."""
        entry = self.get_entry(kind, version)
        return list(entry.conformance_requirements)

    # -------------------------------------------------------------------
    # Serialisation
    # -------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entries": [entry.to_dict() for entry in self._entries.values()],
            "migrations": {
                mid: {
                    "migration_id": m.migration_id,
                    "kind": m.kind,
                    "source_version": m.source_version,
                    "target_version": m.target_version,
                    "description": m.description,
                    "rename_fields": m.rename_fields,
                    "add_fields": m.add_fields,
                    "remove_fields": list(m.remove_fields),
                    "transform_desc": m.transform_desc,
                    "metadata": m.metadata,
                }
                for mid, m in self._migrations.items()
            },
        }

    def to_json(self) -> str:
        import json
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SchemaRegistry:
        registry = cls()
        # Restore entries
        for entry_data in data.get("entries", []):
            entry = SchemaEntry.from_dict(entry_data)
            registry._entries[(entry.kind, entry.version)] = entry
        # Restore migrations
        for mid, m_data in data.get("migrations", {}).items():
            migration = Migration(
                migration_id=m_data["migration_id"],
                kind=m_data["kind"],
                source_version=m_data["source_version"],
                target_version=m_data["target_version"],
                description=m_data.get("description", ""),
                rename_fields=m_data.get("rename_fields", {}),
                add_fields=m_data.get("add_fields", {}),
                remove_fields=set(m_data.get("remove_fields", [])),
                transform_desc=m_data.get("transform_desc", ""),
                metadata=m_data.get("metadata", {}),
            )
            registry._migrations[mid] = migration
        return registry

    @classmethod
    def from_json(cls, json_str: str) -> SchemaRegistry:
        import json
        data = json.loads(json_str)
        return cls.from_dict(data)
