"""
Tests for schema_registry_model module.
"""

import uuid
import pytest

from agent_environment_lab.ai_native.schema_registry_model import (
    SchemaStatus,
    CompatibilityLevel,
    ConformanceRequirement,
    Migration,
    SchemaEntry,
    SchemaRegistry,
    SchemaNotFoundError,
    InvalidStateTransitionError,
    MigrationNotFoundError,
    MigrationApplicationError,
    ConformanceRequirementNotFoundError,
    SchemaRegistryError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def registry():
    return SchemaRegistry()

@pytest.fixture
def sample_schema():
    return {
        "kind": "agent",
        "schema_version": "1.0.0",
        "fields": [
            {"name": "agent_id", "type": "str", "required": True},
            {"name": "name", "type": "str", "required": True},
        ],
    }

@pytest.fixture
def sample_entry(registry, sample_schema):
    return registry.register_schema("agent", "1.0.0", sample_schema)


# ---------------------------------------------------------------------------
# SchemaEntry lifecycle
# ---------------------------------------------------------------------------

class TestSchemaEntryLifecycle:

    def test_initial_status_is_draft(self, sample_entry):
        assert sample_entry.status == SchemaStatus.DRAFT

    def test_publish_from_draft(self, sample_entry):
        sample_entry.publish("2025-01-01T00:00:00Z")
        assert sample_entry.status == SchemaStatus.PUBLISHED

    def test_publish_from_published_raises(self, sample_entry):
        sample_entry.publish("2025-01-01T00:00:00Z")
        with pytest.raises(InvalidStateTransitionError) as exc:
            sample_entry.publish("2025-01-02T00:00:00Z")
        assert "Only DRAFT can be published" in str(exc.value)

    def test_deprecate_from_published(self, sample_entry):
        sample_entry.publish("t1")
        sample_entry.deprecate("t2")
        assert sample_entry.status == SchemaStatus.DEPRECATED
        assert sample_entry.deprecated_at == "t2"

    def test_deprecate_from_draft_raises(self, sample_entry):
        with pytest.raises(InvalidStateTransitionError):
            sample_entry.deprecate("t1")

    def test_retire_from_deprecated(self, sample_entry):
        sample_entry.publish("t1")
        sample_entry.deprecate("t2")
        sample_entry.retire("t3")
        assert sample_entry.status == SchemaStatus.RETIRED
        assert sample_entry.retired_at == "t3"

    def test_retire_from_published_raises(self, sample_entry):
        sample_entry.publish("t1")
        with pytest.raises(InvalidStateTransitionError):
            sample_entry.retire("t2")


# ---------------------------------------------------------------------------
# SchemaRegistry CRUD
# ---------------------------------------------------------------------------

class TestRegistryBasic:

    def test_register_schema_creates_entry(self, registry, sample_schema):
        entry = registry.register_schema("agent", "1.0.0", sample_schema)
        assert entry.kind == "agent"
        assert entry.version == "1.0.0"
        assert entry.schema == sample_schema
        assert entry.status == SchemaStatus.DRAFT

    def test_register_duplicate_raises(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        with pytest.raises(ValueError, match="already exists"):
            registry.register_schema("agent", "1.0.0", sample_schema)

    def test_get_entry_existing(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        entry = registry.get_entry("agent", "1.0.0")
        assert entry.version == "1.0.0"

    def test_get_entry_nonexistent(self, registry):
        with pytest.raises(SchemaNotFoundError) as exc:
            registry.get_entry("agent", "2.0.0")
        assert exc.value.kind == "agent"
        assert exc.value.version == "2.0.0"

    def test_list_versions(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        registry.register_schema("agent", "1.1.0", sample_schema)
        registry.register_schema("capsule", "1.0.0", {"kind": "capsule"})
        versions = registry.list_versions("agent")
        assert versions == ["1.0.0", "1.1.0"]

    def test_publish_deprecate_retire_flow(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        entry = registry.publish_schema("agent", "1.0.0", "t1")
        assert entry.status == SchemaStatus.PUBLISHED
        entry = registry.deprecate_schema("agent", "1.0.0", "t2")
        assert entry.status == SchemaStatus.DEPRECATED
        entry = registry.retire_schema("agent", "1.0.0", "t3")
        assert entry.status == SchemaStatus.RETIRED

    def test_publish_nonexistent_raises(self, registry):
        with pytest.raises(SchemaNotFoundError):
            registry.publish_schema("agent", "1.0.0", "t1")


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------

class TestMigration:

    def test_add_migration_and_apply(self, registry, sample_schema):
        entry_v1 = registry.register_schema("agent", "1.0.0", sample_schema)
        v2_schema = dict(sample_schema, schema_version="1.1.0")
        entry_v2 = registry.register_schema("agent", "1.1.0", v2_schema, parent_version="1.0.0")

        migration = Migration(
            migration_id="mig1",
            kind="agent",
            source_version="1.0.0",
            target_version="1.1.0",
            rename_fields={"name": "display_name"},
            remove_fields={"extra"},
            add_fields={"age": 0},
        )
        registry.add_migration(migration)

        data = {"agent_id": "a1", "name": "Alice", "extra": 123}
        new_data = registry.migrate_data("agent", "1.0.0", "1.1.0", data)
        assert new_data == {"agent_id": "a1", "display_name": "Alice", "age": 0}

    def test_migration_missing_source_field_raises(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        registry.register_schema("agent", "1.1.0", sample_schema)
        migration = Migration(
            migration_id="mig2",
            kind="agent",
            source_version="1.0.0",
            target_version="1.1.0",
            rename_fields={"missing": "new"},
        )
        registry.add_migration(migration)
        data = {"agent_id": "a1"}
        with pytest.raises(MigrationApplicationError):
            registry.migrate_data("agent", "1.0.0", "1.1.0", data)

    def test_no_migration_raises(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        registry.register_schema("agent", "2.0.0", sample_schema)
        with pytest.raises(MigrationNotFoundError):
            registry.migrate_data("agent", "1.0.0", "2.0.0", {})

    def test_add_migration_requires_existing_entries(self, registry):
        migration = Migration(
            migration_id="mig3",
            kind="agent",
            source_version="1.0.0",
            target_version="2.0.0",
        )
        with pytest.raises(SchemaNotFoundError):
            registry.add_migration(migration)


# ---------------------------------------------------------------------------
# Compatibility
# ---------------------------------------------------------------------------

class TestCompatibility:

    def test_default_incompatible(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        registry.register_schema("agent", "2.0.0", sample_schema)
        level = registry.check_compatibility("agent", "1.0.0", "2.0.0")
        assert level == CompatibilityLevel.INCOMPATIBLE

    def test_set_and_check_compatibility(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        registry.register_schema("agent", "2.0.0", sample_schema)
        registry.set_compatibility("agent", "1.0.0", "2.0.0", CompatibilityLevel.FULLY_COMPATIBLE)
        level_fwd = registry.check_compatibility("agent", "1.0.0", "2.0.0")
        level_rev = registry.check_compatibility("agent", "2.0.0", "1.0.0")
        assert level_fwd == CompatibilityLevel.FULLY_COMPATIBLE
        assert level_rev == CompatibilityLevel.FULLY_COMPATIBLE

    def test_compatibility_is_bidirectional(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        registry.register_schema("agent", "2.0.0", sample_schema)
        registry.set_compatibility("agent", "2.0.0", "1.0.0", CompatibilityLevel.PARTIALLY_COMPATIBLE)
        level_fwd = registry.check_compatibility("agent", "1.0.0", "2.0.0")
        level_rev = registry.check_compatibility("agent", "2.0.0", "1.0.0")
        assert level_fwd == CompatibilityLevel.PARTIALLY_COMPATIBLE
        assert level_rev == CompatibilityLevel.PARTIALLY_COMPATIBLE


# ---------------------------------------------------------------------------
# Conformance requirements
# ---------------------------------------------------------------------------

class TestConformanceRequirements:

    def test_add_and_get_requirements(self, registry, sample_schema):
        entry = registry.register_schema("agent", "1.0.0", sample_schema)
        req = ConformanceRequirement(
            requirement_id="req-1",
            description="agent_id must be non‑empty",
            severity="MUST",
        )
        registry.add_conformance_requirement("agent", "1.0.0", req)
        reqs = registry.get_conformance_requirements("agent", "1.0.0")
        assert len(reqs) == 1
        assert reqs[0].requirement_id == "req-1"

    def test_duplicate_requirement_id_raises(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        req = ConformanceRequirement(requirement_id="req-1", description="a")
        registry.add_conformance_requirement("agent", "1.0.0", req)
        with pytest.raises(ValueError, match="already exists"):
            registry.add_conformance_requirement("agent", "1.0.0", req)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

class TestSerialization:

    def test_registry_to_dict_and_back(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        migration = Migration(
            migration_id="mig1",
            kind="agent",
            source_version="1.0.0",
            target_version="2.0.0",
        )
        # Create target entry first
        registry.register_schema("agent", "2.0.0", sample_schema, parent_version="1.0.0")
        registry.add_migration(migration)
        req = ConformanceRequirement(requirement_id="req1", description="d")
        registry.add_conformance_requirement("agent", "1.0.0", req)
        registry.set_compatibility("agent", "1.0.0", "2.0.0", CompatibilityLevel.FULLY_COMPATIBLE)

        data = registry.to_dict()
        restored = SchemaRegistry.from_dict(data)

        assert restored.list_versions("agent") == ["1.0.0", "2.0.0"]
        assert restored.check_compatibility("agent", "1.0.0", "2.0.0") == CompatibilityLevel.FULLY_COMPATIBLE
        reqs = restored.get_conformance_requirements("agent", "1.0.0")
        assert len(reqs) == 1
        mig = restored.find_migration("agent", "1.0.0", "2.0.0")
        assert mig is not None
        assert mig.migration_id == "mig1"

    def test_json_roundtrip(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        json_str = registry.to_json()
        restored = SchemaRegistry.from_json(json_str)
        assert restored.list_versions("agent") == ["1.0.0"]


# ---------------------------------------------------------------------------
# Edge cases: state transitions
# ---------------------------------------------------------------------------

class TestStateTransitionsEdge:

    def test_retire_from_retired_raises(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        registry.publish_schema("agent", "1.0.0", "t1")
        registry.deprecate_schema("agent", "1.0.0", "t2")
        registry.retire_schema("agent", "1.0.0", "t3")
        with pytest.raises(InvalidStateTransitionError):
            registry.retire_schema("agent", "1.0.0", "t4")

    def test_publish_from_retired_raises(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        registry.publish_schema("agent", "1.0.0", "t1")
        registry.deprecate_schema("agent", "1.0.0", "t2")
        registry.retire_schema("agent", "1.0.0", "t3")
        with pytest.raises(InvalidStateTransitionError):
            registry.publish_schema("agent", "1.0.0", "t4")

    def test_deprecate_from_retired_raises(self, registry, sample_schema):
        registry.register_schema("agent", "1.0.0", sample_schema)
        registry.publish_schema("agent", "1.0.0", "t1")
        registry.deprecate_schema("agent", "1.0.0", "t2")
        registry.retire_schema("agent", "1.0.0", "t3")
        with pytest.raises(InvalidStateTransitionError):
            registry.deprecate_schema("agent", "1.0.0", "t4")


# ---------------------------------------------------------------------------
# SchemaEntry serialization
# ---------------------------------------------------------------------------

class TestSchemaEntrySerialization:

    def test_entry_to_dict_and_back(self, sample_entry):
        sample_entry.publish("t1")
        sample_entry.deprecate("t2")
        req = ConformanceRequirement(requirement_id="r1", description="test")
        sample_entry.conformance_requirements.append(req)
        sample_entry.compatibility_matrix["1.1.0"] = CompatibilityLevel.FULLY_COMPATIBLE

        data = sample_entry.to_dict()
        restored = SchemaEntry.from_dict(data)
        assert restored.kind == sample_entry.kind
        assert restored.version == sample_entry.version
        assert restored.status == SchemaStatus.DEPRECATED
        assert restored.deprecated_at == "t2"
        assert restored.compatibility_matrix["1.1.0"] == CompatibilityLevel.FULLY_COMPATIBLE
        assert len(restored.conformance_requirements) == 1
        assert restored.conformance_requirements[0].requirement_id == "r1"
