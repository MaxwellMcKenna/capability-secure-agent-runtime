"""Tests for the AI‑native compatibility matrix."""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.compatibility_matrix import (
    CompatibilityMatrix,
    CompatibilityEntry,
    CompatibilityType,
    VersionInfo,
    InvalidVersionError,
    EntryNotFoundError,
    MigrationPathError,
)
from agent_environment_lab.ai_native.python_sdk import (
    PolicyRequiredError,
    set_policy_enforcement,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def v1() -> VersionInfo:
    return VersionInfo("protocol", "agent_port", "1.0.0")

@pytest.fixture
def v2() -> VersionInfo:
    return VersionInfo("protocol", "agent_port", "1.1.0")

@pytest.fixture
def v3() -> VersionInfo:
    return VersionInfo("protocol", "agent_port", "1.2.0")

@pytest.fixture
def empty_matrix() -> CompatibilityMatrix:
    return CompatibilityMatrix()


# ---------------------------------------------------------------------------
# VersionInfo validation
# ---------------------------------------------------------------------------

class TestVersionInfo:
    def test_valid_creation(self):
        v = VersionInfo("sdk", "test", "0.1.0")
        assert v.domain == "sdk"
        assert v.name == "test"
        assert v.version == "0.1.0"

    @pytest.mark.parametrize("domain,name,version", [
        ("", "x", "1"),
        ("x", "", "1"),
        ("x", "y", ""),
    ])
    def test_invalid_creation_raises(self, domain, name, version):
        with pytest.raises(InvalidVersionError):
            VersionInfo(domain, name, version)

    def test_equality(self):
        a = VersionInfo("p", "n", "1.0")
        b = VersionInfo("p", "n", "1.0")
        c = VersionInfo("p", "n", "2.0")
        assert a == b
        assert a != c

    def test_hashable(self):
        s = {VersionInfo("x", "y", "z")}
        assert VersionInfo("x", "y", "z") in s

    def test_str_representation(self):
        v = VersionInfo("protocol", "agent_port", "1.0.0")
        assert "agent_port" in str(v) and "1.0.0" in str(v)


# ---------------------------------------------------------------------------
# Adding entries and policy enforcement
# ---------------------------------------------------------------------------

class TestAddEntry:
    def test_add_entry_without_policy_no_enforcement(self, empty_matrix, v1, v2):
        # enforcement disabled by default, should succeed
        entry = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        assert entry.source_version == v1
        assert entry.target_version == v2
        assert len(empty_matrix.list_entries()) == 1

    def test_add_entry_with_policy_when_enforcement_on(self, empty_matrix, v1, v2):
        set_policy_enforcement(True)
        try:
            # without policy should raise
            with pytest.raises(PolicyRequiredError):
                empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
            # with policy should succeed
            entry = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS, policy="allow")
            assert entry is not None
        finally:
            set_policy_enforcement(False)  # reset

    def test_add_entry_duplicate_source_target_different_id(self, empty_matrix, v1, v2):
        e1 = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        e2 = empty_matrix.add_entry(v1, v2, CompatibilityType.BREAKS)
        assert e1.entry_id != e2.entry_id
        assert len(empty_matrix.list_entries()) == 2

    def test_remove_entry(self, empty_matrix, v1, v2):
        entry = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        assert len(empty_matrix.list_entries()) == 1
        empty_matrix.remove_entry(entry.entry_id)
        assert len(empty_matrix.list_entries()) == 0

    def test_remove_entry_with_enforcement(self, empty_matrix, v1, v2):
        set_policy_enforcement(True)
        try:
            entry = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS, policy="allow")
            # without policy on remove
            with pytest.raises(PolicyRequiredError):
                empty_matrix.remove_entry(entry.entry_id)
            # with policy
            empty_matrix.remove_entry(entry.entry_id, policy="allow")
            assert len(empty_matrix.list_entries()) == 0
        finally:
            set_policy_enforcement(False)

    def test_remove_nonexistent_entry(self, empty_matrix):
        with pytest.raises(EntryNotFoundError):
            empty_matrix.remove_entry("nonexistent")

    def test_update_entry(self, empty_matrix, v1, v2):
        entry = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        empty_matrix.update_entry(entry.entry_id, migration_path_desc="upgrade steps")
        updated = empty_matrix.get_entry(entry.entry_id)
        assert updated.migration_path_desc == "upgrade steps"
        assert updated.compatibility == CompatibilityType.SUPPORTS

    def test_update_entry_with_enforcement(self, empty_matrix, v1, v2):
        set_policy_enforcement(True)
        try:
            entry = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS, policy="allow")
            # without policy
            with pytest.raises(PolicyRequiredError):
                empty_matrix.update_entry(entry.entry_id, migration_path_desc="desc")
            # with policy
            empty_matrix.update_entry(entry.entry_id, migration_path_desc="desc", policy="allow")
            updated = empty_matrix.get_entry(entry.entry_id)
            assert updated.migration_path_desc == "desc"
        finally:
            set_policy_enforcement(False)

    def test_update_nonexistent_entry(self, empty_matrix):
        with pytest.raises(EntryNotFoundError):
            empty_matrix.update_entry("nonexistent", compatibility=CompatibilityType.SUPPORTS)


# ---------------------------------------------------------------------------
# Query operations
# ---------------------------------------------------------------------------

class TestQueries:
    def test_find_entries_by_source(self, empty_matrix, v1, v2, v3):
        e1 = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        e2 = empty_matrix.add_entry(v2, v3, CompatibilityType.MIGRATES_TO)
        e3 = empty_matrix.add_entry(v1, v3, CompatibilityType.BREAKS)

        from_v1 = empty_matrix.find_entries(source_version=v1)
        assert len(from_v1) == 2
        assert e1 in from_v1
        assert e3 in from_v1

    def test_find_entries_by_compatibility(self, empty_matrix, v1, v2):
        empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        empty_matrix.add_entry(v1, v2, CompatibilityType.BREAKS)
        supports = empty_matrix.find_entries(compatibility=CompatibilityType.SUPPORTS)
        assert len(supports) == 1

    def test_get_entry(self, empty_matrix, v1, v2):
        entry = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        fetched = empty_matrix.get_entry(entry.entry_id)
        assert fetched == entry

    def test_get_entry_missing(self, empty_matrix):
        with pytest.raises(EntryNotFoundError):
            empty_matrix.get_entry("no-such-id")


# ---------------------------------------------------------------------------
# Compatibility checks
# ---------------------------------------------------------------------------

class TestCheckCompatibility:
    def test_direct_compatibility(self, empty_matrix, v1, v2):
        empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        assert empty_matrix.check_compatibility(v1, v2) is True
        assert empty_matrix.check_compatibility(v2, v1) is False  # no reverse

    def test_equivalent_is_compatible(self, empty_matrix, v1, v2):
        empty_matrix.add_entry(v1, v2, CompatibilityType.EQUIVALENT)
        assert empty_matrix.check_compatibility(v1, v2) is True

    def test_breaks_is_not_compatible(self, empty_matrix, v1, v2):
        empty_matrix.add_entry(v1, v2, CompatibilityType.BREAKS)
        assert empty_matrix.check_compatibility(v1, v2) is False

    def test_no_entry(self, empty_matrix, v1, v2):
        assert empty_matrix.check_compatibility(v1, v2) is False


# ---------------------------------------------------------------------------
# Migration paths
# ---------------------------------------------------------------------------

class TestMigrationPath:
    def test_direct_migration(self, empty_matrix, v1, v2):
        empty_matrix.add_entry(v1, v2, CompatibilityType.MIGRATES_TO)
        path = empty_matrix.find_migration_chain(v1, v2)
        assert len(path) == 1
        assert path[0].source_version == v1
        assert path[0].target_version == v2
        assert empty_matrix.can_migrate(v1, v2) is True

    def test_two_step_migration(self, empty_matrix, v1, v2, v3):
        empty_matrix.add_entry(v1, v2, CompatibilityType.MIGRATES_TO)
        empty_matrix.add_entry(v2, v3, CompatibilityType.MIGRATES_TO)
        path = empty_matrix.find_migration_chain(v1, v3)
        assert len(path) == 2
        assert path[0].source_version == v1
        assert path[0].target_version == v2
        assert path[1].source_version == v2
        assert path[1].target_version == v3

    def test_no_path(self, empty_matrix, v1, v2):
        with pytest.raises(MigrationPathError):
            empty_matrix.find_migration_chain(v1, v2)
        assert empty_matrix.can_migrate(v1, v2) is False

    def test_self_migration(self, empty_matrix, v1):
        path = empty_matrix.find_migration_chain(v1, v1)
        assert path == []
        assert empty_matrix.can_migrate(v1, v1) is True

    def test_uses_only_migrates_to_edges(self, empty_matrix, v1, v2, v3):
        # v1 supports v2, but only migrates_to counts for migration path
        empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        empty_matrix.add_entry(v2, v3, CompatibilityType.MIGRATES_TO)
        # v1 -> v3 should not be possible because first step isn't MIGRATES_TO
        with pytest.raises(MigrationPathError):
            empty_matrix.find_migration_chain(v1, v3)

    def test_shortest_path(self, empty_matrix, v1, v2, v3):
        # direct migrates_to v1->v3 and v1->v2->v3
        empty_matrix.add_entry(v1, v3, CompatibilityType.MIGRATES_TO)
        empty_matrix.add_entry(v1, v2, CompatibilityType.MIGRATES_TO)
        empty_matrix.add_entry(v2, v3, CompatibilityType.MIGRATES_TO)
        path = empty_matrix.find_migration_chain(v1, v3)
        assert len(path) == 1  # direct path wins

    def test_cycle_handling(self, empty_matrix, v1, v2):
        empty_matrix.add_entry(v1, v2, CompatibilityType.MIGRATES_TO)
        empty_matrix.add_entry(v2, v1, CompatibilityType.MIGRATES_TO)
        # v1 -> v2 should be direct
        path = empty_matrix.find_migration_chain(v1, v2)
        assert len(path) == 1


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_matrix_roundtrip_via_dict(self, empty_matrix, v1, v2, v3):
        e1 = empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS, migration_path_desc="desc",
                                    metadata={"k": "v"})
        e2 = empty_matrix.add_entry(v2, v3, CompatibilityType.MIGRATES_TO)
        data = empty_matrix.to_dict()
        restored = CompatibilityMatrix.from_dict(data)
        assert len(restored.list_entries()) == 2
        # check one entry precisely
        r_entry = restored.get_entry(e1.entry_id)
        assert r_entry.source_version == v1
        assert r_entry.target_version == v2
        assert r_entry.compatibility == CompatibilityType.SUPPORTS
        assert r_entry.migration_path_desc == "desc"
        assert r_entry.metadata == {"k": "v"}

    def test_matrix_roundtrip_via_json(self, empty_matrix, v1, v2):
        empty_matrix.add_entry(v1, v2, CompatibilityType.BREAKS)
        json_str = empty_matrix.to_json()
        restored = CompatibilityMatrix.from_json(json_str)
        assert len(restored.list_entries()) == 1

    def test_empty_matrix_serialization(self, empty_matrix):
        data = empty_matrix.to_dict()
        assert data == {"entries": {}}
        restored = CompatibilityMatrix.from_dict(data)
        assert len(restored.list_entries()) == 0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_invalid_compatibility_type_str(self):
        with pytest.raises(ValueError):
            CompatibilityType.from_str("unknown")

    def test_entry_not_found_on_update(self, empty_matrix):
        with pytest.raises(EntryNotFoundError):
            empty_matrix.update_entry("no-such-id", compatibility=CompatibilityType.SUPPORTS)

    def test_version_info_from_dict_missing_fields(self):
        # from_dict should tolerate missing fields but result in empty strings that then fail validation
        data = {"domain": "x"}
        with pytest.raises(InvalidVersionError):
            VersionInfo.from_dict(data)  # name and version missing -> empty -> validation error
        # but from_dict itself doesn't validate (it returns empty strings), the validation happens later when used
        vi = VersionInfo.from_dict({"domain": "x", "name": "y", "version": "z"})
        assert vi.name == "y"

    def test_migration_path_max_depth(self, empty_matrix, v1, v2):
        # create a chain longer than max_depth
        cur = v1
        for i in range(5):
            next_v = VersionInfo("p", f"v{i}", "1.0")
            empty_matrix.add_entry(cur, next_v, CompatibilityType.MIGRATES_TO)
            cur = next_v
        target = VersionInfo("p", "target", "1.0")
        empty_matrix.add_entry(cur, target, CompatibilityType.MIGRATES_TO)
        # search with max_depth=3 should fail
        with pytest.raises(MigrationPathError):
            empty_matrix.find_migration_chain(v1, target, max_depth=3)
        # with higher depth should succeed
        path = empty_matrix.find_migration_chain(v1, target, max_depth=10)
        assert path

    def test_policy_required_for_add_entry(self, empty_matrix, v1, v2):
        set_policy_enforcement(True)
        try:
            with pytest.raises(PolicyRequiredError):
                empty_matrix.add_entry(v1, v2, CompatibilityType.SUPPORTS)
        finally:
            set_policy_enforcement(False)

