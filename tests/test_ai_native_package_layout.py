"""
Tests for the package_layout module.

Covers:
- ServiceEntrypoint creation and validation
- PackageMetadata creation and validation
- EntrypointRegistry registration, lookup, serialization
- PackageLayout generation and serialization
- Default entrypoints
- Error cases (invalid names, types, duplicates, not found)
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

from agent_environment_lab.ai_native.package_layout import (
    ServiceEntrypoint,
    PackageMetadata,
    EntrypointRegistry,
    PackageLayout,
    default_entrypoints,
    default_package_layout,
    VALID_ENTRYPOINT_TYPES,
    InvalidEntrypointNameError,
    InvalidEntrypointTypeError,
    InvalidPackageNameError,
    DuplicateEntrypointError,
    EntrypointNotFoundError,
    PackageLayoutError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_entrypoint() -> ServiceEntrypoint:
    return ServiceEntrypoint(
        name="test-daemon",
        entrypoint_type="console_scripts",
        module="agent_environment_lab.ai_native.daemon",
        function="main",
        description="Test daemon entrypoint",
        metadata={"env": "test"},
    )


@pytest.fixture
def valid_metadata() -> PackageMetadata:
    return PackageMetadata(
        name="test-package",
        version="0.1.0",
        description="Test package",
        entrypoints=[],
        dependencies=["requests>=2.0"],
        python_requires=">=3.10",
        metadata={"author": "Test"},
    )


@pytest.fixture
def populated_registry(valid_entrypoint: ServiceEntrypoint) -> EntrypointRegistry:
    registry = EntrypointRegistry()
    registry.register(valid_entrypoint)
    return registry


# ---------------------------------------------------------------------------
# ServiceEntrypoint tests
# ---------------------------------------------------------------------------


class TestServiceEntrypoint:
    def test_create_valid(self, valid_entrypoint: ServiceEntrypoint) -> None:
        assert valid_entrypoint.name == "test-daemon"
        assert valid_entrypoint.entrypoint_type == "console_scripts"
        assert valid_entrypoint.module == "agent_environment_lab.ai_native.daemon"
        assert valid_entrypoint.function == "main"
        assert valid_entrypoint.description == "Test daemon entrypoint"
        assert valid_entrypoint.metadata == {"env": "test"}

    def test_create_empty_name_raises(self) -> None:
        with pytest.raises(InvalidEntrypointNameError, match="name is empty"):
            ServiceEntrypoint(
                name="",
                entrypoint_type="console_scripts",
                module="mod",
                function="func",
            )

    def test_create_invalid_name_raises(self) -> None:
        with pytest.raises(InvalidEntrypointNameError, match="must match pattern"):
            ServiceEntrypoint(
                name="invalid name!",
                entrypoint_type="console_scripts",
                module="mod",
                function="func",
            )

    def test_create_invalid_type_raises(self) -> None:
        with pytest.raises(InvalidEntrypointTypeError, match="Invalid entrypoint type"):
            ServiceEntrypoint(
                name="test",
                entrypoint_type="invalid_type",
                module="mod",
                function="func",
            )

    def test_create_empty_module_raises(self) -> None:
        with pytest.raises(PackageLayoutError, match="module must be non-empty"):
            ServiceEntrypoint(
                name="test",
                entrypoint_type="console_scripts",
                module="",
                function="func",
            )

    def test_create_empty_function_raises(self) -> None:
        with pytest.raises(PackageLayoutError, match="function must be non-empty"):
            ServiceEntrypoint(
                name="test",
                entrypoint_type="console_scripts",
                module="mod",
                function="",
            )

    def test_to_entrypoint_string(self, valid_entrypoint: ServiceEntrypoint) -> None:
        assert valid_entrypoint.to_entrypoint_string() == (
            "agent_environment_lab.ai_native.daemon:main"
        )

    def test_to_dict(self, valid_entrypoint: ServiceEntrypoint) -> None:
        d = valid_entrypoint.to_dict()
        assert d["name"] == "test-daemon"
        assert d["entrypoint_type"] == "console_scripts"
        assert d["module"] == "agent_environment_lab.ai_native.daemon"
        assert d["function"] == "main"
        assert d["description"] == "Test daemon entrypoint"
        assert d["metadata"] == {"env": "test"}

    def test_from_dict(self, valid_entrypoint: ServiceEntrypoint) -> None:
        d = valid_entrypoint.to_dict()
        restored = ServiceEntrypoint.from_dict(d)
        assert restored == valid_entrypoint

    def test_roundtrip_json(self, valid_entrypoint: ServiceEntrypoint) -> None:
        d = valid_entrypoint.to_dict()
        json_str = json.dumps(d)
        restored = ServiceEntrypoint.from_dict(json.loads(json_str))
        assert restored == valid_entrypoint

    def test_all_valid_types(self) -> None:
        for ep_type in VALID_ENTRYPOINT_TYPES:
            ep = ServiceEntrypoint(
                name=f"test-{ep_type.replace('.', '-')}",
                entrypoint_type=ep_type,
                module="mod",
                function="func",
            )
            assert ep.entrypoint_type == ep_type

    def test_name_with_hyphens_and_dots(self) -> None:
        ep = ServiceEntrypoint(
            name="my-service.v1",
            entrypoint_type="console_scripts",
            module="mod",
            function="func",
        )
        assert ep.name == "my-service.v1"

    def test_name_with_underscores(self) -> None:
        ep = ServiceEntrypoint(
            name="my_service",
            entrypoint_type="console_scripts",
            module="mod",
            function="func",
        )
        assert ep.name == "my_service"


# ---------------------------------------------------------------------------
# PackageMetadata tests
# ---------------------------------------------------------------------------


class TestPackageMetadata:
    def test_create_valid(self, valid_metadata: PackageMetadata) -> None:
        assert valid_metadata.name == "test-package"
        assert valid_metadata.version == "0.1.0"
        assert valid_metadata.description == "Test package"
        assert valid_metadata.entrypoints == []
        assert valid_metadata.dependencies == ["requests>=2.0"]
        assert valid_metadata.python_requires == ">=3.10"
        assert valid_metadata.metadata == {"author": "Test"}

    def test_create_empty_name_raises(self) -> None:
        with pytest.raises(InvalidPackageNameError, match="name is empty"):
            PackageMetadata(name="", version="1.0.0")

    def test_create_invalid_name_raises(self) -> None:
        with pytest.raises(InvalidPackageNameError, match="must match PEP 508"):
            PackageMetadata(name="-invalid", version="1.0.0")

    def test_create_empty_version_raises(self) -> None:
        with pytest.raises(PackageLayoutError, match="version must be non-empty"):
            PackageMetadata(name="test", version="")

    def test_to_dict(self, valid_metadata: PackageMetadata) -> None:
        d = valid_metadata.to_dict()
        assert d["name"] == "test-package"
        assert d["version"] == "0.1.0"
        assert d["description"] == "Test package"
        assert d["entrypoints"] == []
        assert d["dependencies"] == ["requests>=2.0"]
        assert d["python_requires"] == ">=3.10"
        assert d["metadata"] == {"author": "Test"}

    def test_from_dict(self, valid_metadata: PackageMetadata) -> None:
        d = valid_metadata.to_dict()
        restored = PackageMetadata.from_dict(d)
        assert restored == valid_metadata

    def test_roundtrip_json(self, valid_metadata: PackageMetadata) -> None:
        d = valid_metadata.to_dict()
        json_str = json.dumps(d)
        restored = PackageMetadata.from_dict(json.loads(json_str))
        assert restored == valid_metadata

    def test_with_entrypoints(self, valid_entrypoint: ServiceEntrypoint) -> None:
        metadata = PackageMetadata(
            name="test-package",
            version="1.0.0",
            entrypoints=[valid_entrypoint],
        )
        assert len(metadata.entrypoints) == 1
        assert metadata.entrypoints[0] == valid_entrypoint

    def test_default_python_requires(self) -> None:
        metadata = PackageMetadata(name="test", version="1.0.0")
        assert metadata.python_requires == ">=3.10"

    def test_default_metadata(self) -> None:
        metadata = PackageMetadata(name="test", version="1.0.0")
        assert metadata.metadata == {}


# ---------------------------------------------------------------------------
# EntrypointRegistry tests
# ---------------------------------------------------------------------------


class TestEntrypointRegistry:
    def test_register_and_get(self, valid_entrypoint: ServiceEntrypoint) -> None:
        registry = EntrypointRegistry()
        registry.register(valid_entrypoint)
        retrieved = registry.get("test-daemon", "console_scripts")
        assert retrieved == valid_entrypoint

    def test_register_duplicate_raises(self, valid_entrypoint: ServiceEntrypoint) -> None:
        registry = EntrypointRegistry()
        registry.register(valid_entrypoint)
        with pytest.raises(DuplicateEntrypointError, match="Duplicate entrypoint"):
            registry.register(valid_entrypoint)

    def test_register_different_types_same_name(self) -> None:
        registry = EntrypointRegistry()
        ep1 = ServiceEntrypoint(
            name="test", entrypoint_type="console_scripts", module="mod", function="func"
        )
        ep2 = ServiceEntrypoint(
            name="test", entrypoint_type="ai_native.daemon", module="mod", function="func"
        )
        registry.register(ep1)
        registry.register(ep2)  # Should not raise (different types)
        assert registry.count() == 2

    def test_get_not_found_raises(self) -> None:
        registry = EntrypointRegistry()
        with pytest.raises(EntrypointNotFoundError, match="not found"):
            registry.get("nonexistent", "console_scripts")

    def test_get_wrong_type_raises(self, valid_entrypoint: ServiceEntrypoint) -> None:
        registry = EntrypointRegistry()
        registry.register(valid_entrypoint)
        with pytest.raises(EntrypointNotFoundError, match="not found"):
            registry.get("test-daemon", "ai_native.daemon")

    def test_unregister(self, valid_entrypoint: ServiceEntrypoint) -> None:
        registry = EntrypointRegistry()
        registry.register(valid_entrypoint)
        registry.unregister("test-daemon", "console_scripts")
        assert registry.count() == 0

    def test_unregister_not_found_raises(self) -> None:
        registry = EntrypointRegistry()
        with pytest.raises(EntrypointNotFoundError, match="not found"):
            registry.unregister("nonexistent", "console_scripts")

    def test_unregister_wrong_type_raises(self, valid_entrypoint: ServiceEntrypoint) -> None:
        registry = EntrypointRegistry()
        registry.register(valid_entrypoint)
        with pytest.raises(EntrypointNotFoundError, match="not found"):
            registry.unregister("test-daemon", "ai_native.daemon")

    def test_list_by_type(self, valid_entrypoint: ServiceEntrypoint) -> None:
        registry = EntrypointRegistry()
        registry.register(valid_entrypoint)
        eps = registry.list_by_type("console_scripts")
        assert len(eps) == 1
        assert eps[0] == valid_entrypoint

    def test_list_by_type_empty(self) -> None:
        registry = EntrypointRegistry()
        eps = registry.list_by_type("console_scripts")
        assert eps == []

    def test_list_all(self, valid_entrypoint: ServiceEntrypoint) -> None:
        registry = EntrypointRegistry()
        registry.register(valid_entrypoint)
        all_eps = registry.list_all()
        assert "console_scripts" in all_eps
        assert len(all_eps["console_scripts"]) == 1

    def test_list_all_empty(self) -> None:
        registry = EntrypointRegistry()
        assert registry.list_all() == {}

    def test_count(self, valid_entrypoint: ServiceEntrypoint) -> None:
        registry = EntrypointRegistry()
        assert registry.count() == 0
        registry.register(valid_entrypoint)
        assert registry.count() == 1

    def test_to_dict(self, populated_registry: EntrypointRegistry) -> None:
        d = populated_registry.to_dict()
        assert "entries" in d
        assert "console_scripts" in d["entries"]
        assert len(d["entries"]["console_scripts"]) == 1

    def test_from_dict(self, populated_registry: EntrypointRegistry) -> None:
        d = populated_registry.to_dict()
        restored = EntrypointRegistry.from_dict(d)
        assert restored.count() == 1
        assert restored.get("test-daemon", "console_scripts") is not None

    def test_to_json(self, populated_registry: EntrypointRegistry) -> None:
        json_str = populated_registry.to_json()
        data = json.loads(json_str)
        assert "entries" in data

    def test_from_json(self, populated_registry: EntrypointRegistry) -> None:
        json_str = populated_registry.to_json()
        restored = EntrypointRegistry.from_json(json_str)
        assert restored.count() == 1

    def test_save_and_load(self, populated_registry: EntrypointRegistry) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            path = f.name
        try:
            populated_registry.save(path)
            loaded = EntrypointRegistry.load(path)
            assert loaded.count() == 1
            assert loaded.get("test-daemon", "console_scripts") is not None
        finally:
            os.unlink(path)

    def test_load_nonexistent_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            EntrypointRegistry.load("/nonexistent/path.json")


# ---------------------------------------------------------------------------
# PackageLayout tests
# ---------------------------------------------------------------------------


class TestPackageLayout:
    def test_create_with_metadata(self, valid_metadata: PackageMetadata) -> None:
        layout = PackageLayout(metadata=valid_metadata)
        assert layout.metadata == valid_metadata
        assert layout.registry.count() == 0

    def test_create_with_entrypoints(self, valid_entrypoint: ServiceEntrypoint) -> None:
        metadata = PackageMetadata(
            name="test-package",
            version="1.0.0",
            entrypoints=[valid_entrypoint],
        )
        layout = PackageLayout(metadata=metadata)
        assert layout.registry.count() == 1
        assert layout.registry.get("test-daemon", "console_scripts") == valid_entrypoint

    def test_to_setup_kwargs(self, valid_entrypoint: ServiceEntrypoint) -> None:
        metadata = PackageMetadata(
            name="test-package",
            version="1.0.0",
            description="Test",
            entrypoints=[valid_entrypoint],
            dependencies=["requests>=2.0"],
            python_requires=">=3.10",
        )
        layout = PackageLayout(metadata=metadata)
        kwargs = layout.to_setup_kwargs()
        assert kwargs["name"] == "test-package"
        assert kwargs["version"] == "1.0.0"
        assert kwargs["description"] == "Test"
        assert "console_scripts" in kwargs["entry_points"]
        assert kwargs["entry_points"]["console_scripts"] == [
            "test-daemon=agent_environment_lab.ai_native.daemon:main"
        ]
        assert kwargs["install_requires"] == ["requests>=2.0"]
        assert kwargs["python_requires"] == ">=3.10"

    def test_to_dict(self, valid_entrypoint: ServiceEntrypoint) -> None:
        metadata = PackageMetadata(
            name="test-package",
            version="1.0.0",
            entrypoints=[valid_entrypoint],
        )
        layout = PackageLayout(metadata=metadata)
        d = layout.to_dict()
        assert "metadata" in d
        assert "registry" in d
        assert d["metadata"]["name"] == "test-package"

    def test_from_dict(self, valid_entrypoint: ServiceEntrypoint) -> None:
        metadata = PackageMetadata(
            name="test-package",
            version="1.0.0",
            entrypoints=[valid_entrypoint],
        )
        layout = PackageLayout(metadata=metadata)
        d = layout.to_dict()
        restored = PackageLayout.from_dict(d)
        assert restored.metadata.name == "test-package"
        assert restored.registry.count() == 1

    def test_to_json(self, valid_entrypoint: ServiceEntrypoint) -> None:
        metadata = PackageMetadata(
            name="test-package",
            version="1.0.0",
            entrypoints=[valid_entrypoint],
        )
        layout = PackageLayout(metadata=metadata)
        json_str = layout.to_json()
        data = json.loads(json_str)
        assert "metadata" in data
        assert "registry" in data

    def test_from_json(self, valid_entrypoint: ServiceEntrypoint) -> None:
        metadata = PackageMetadata(
            name="test-package",
            version="1.0.0",
            entrypoints=[valid_entrypoint],
        )
        layout = PackageLayout(metadata=metadata)
        json_str = layout.to_json()
        restored = PackageLayout.from_json(json_str)
        assert restored.metadata.name == "test-package"
        assert restored.registry.count() == 1

    def test_save_and_load(self, valid_entrypoint: ServiceEntrypoint) -> None:
        metadata = PackageMetadata(
            name="test-package",
            version="1.0.0",
            entrypoints=[valid_entrypoint],
        )
        layout = PackageLayout(metadata=metadata)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            path = f.name
        try:
            layout.save(path)
            loaded = PackageLayout.load(path)
            assert loaded.metadata.name == "test-package"
            assert loaded.registry.count() == 1
        finally:
            os.unlink(path)

    def test_load_nonexistent_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            PackageLayout.load("/nonexistent/path.json")


# ---------------------------------------------------------------------------
# Default entrypoints tests
# ---------------------------------------------------------------------------


class TestDefaultEntrypoints:
    def test_default_entrypoints_not_empty(self) -> None:
        eps = default_entrypoints()
        assert len(eps) > 0

    def test_default_entrypoints_all_valid(self) -> None:
        eps = default_entrypoints()
        for ep in eps:
            assert ep.name
            assert ep.entrypoint_type in VALID_ENTRYPOINT_TYPES
            assert ep.module
            assert ep.function

    def test_default_entrypoints_unique_names_per_type(self) -> None:
        eps = default_entrypoints()
        seen: Dict[str, set] = {}
        for ep in eps:
            if ep.entrypoint_type not in seen:
                seen[ep.entrypoint_type] = set()
            assert ep.name not in seen[ep.entrypoint_type], (
                f"Duplicate entrypoint name {ep.name!r} in type {ep.entrypoint_type!r}"
            )
            seen[ep.entrypoint_type].add(ep.name)

    def test_default_entrypoints_include_daemon(self) -> None:
        eps = default_entrypoints()
        names = {ep.name for ep in eps}
        assert "ai-daemon" in names

    def test_default_entrypoints_include_governance(self) -> None:
        eps = default_entrypoints()
        names = {ep.name for ep in eps}
        assert "ai-governance" in names

    def test_default_package_layout(self) -> None:
        layout = default_package_layout()
        assert layout.metadata.name == "agent-environment-lab"
        assert layout.metadata.version == "1.0.0"
        assert layout.registry.count() > 0

    def test_default_package_layout_all_entrypoints_registered(self) -> None:
        layout = default_package_layout()
        default_eps = default_entrypoints()
        assert layout.registry.count() == len(default_eps)

    def test_default_package_layout_to_setup_kwargs(self) -> None:
        layout = default_package_layout()
        kwargs = layout.to_setup_kwargs()
        assert kwargs["name"] == "agent-environment-lab"
        assert "entry_points" in kwargs
        assert "console_scripts" in kwargs["entry_points"]


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_entrypoint_name_with_dots(self) -> None:
        ep = ServiceEntrypoint(
            name="my.service.v1",
            entrypoint_type="console_scripts",
            module="mod",
            function="func",
        )
        assert ep.name == "my.service.v1"

    def test_entrypoint_name_starting_with_underscore(self) -> None:
        ep = ServiceEntrypoint(
            name="_internal",
            entrypoint_type="console_scripts",
            module="mod",
            function="func",
        )
        assert ep.name == "_internal"

    def test_package_name_with_dots(self) -> None:
        metadata = PackageMetadata(
            name="my.package.name",
            version="1.0.0",
        )
        assert metadata.name == "my.package.name"

    def test_package_name_with_hyphens(self) -> None:
        metadata = PackageMetadata(
            name="my-package",
            version="1.0.0",
        )
        assert metadata.name == "my-package"

    def test_package_name_with_underscores(self) -> None:
        metadata = PackageMetadata(
            name="my_package",
            version="1.0.0",
        )
        assert metadata.name == "my_package"

    def test_registry_empty_after_unregister_all(self) -> None:
        registry = EntrypointRegistry()
        ep = ServiceEntrypoint(
            name="test", entrypoint_type="console_scripts", module="mod", function="func"
        )
        registry.register(ep)
        registry.unregister("test", "console_scripts")
        assert registry.count() == 0
        assert registry.list_all() == {}

    def test_registry_multiple_types(self) -> None:
        registry = EntrypointRegistry()
        ep1 = ServiceEntrypoint(
            name="ep1", entrypoint_type="console_scripts", module="mod", function="func"
        )
        ep2 = ServiceEntrypoint(
            name="ep2", entrypoint_type="ai_native.daemon", module="mod", function="func"
        )
        registry.register(ep1)
        registry.register(ep2)
        assert registry.count() == 2
        assert len(registry.list_by_type("console_scripts")) == 1
        assert len(registry.list_by_type("ai_native.daemon")) == 1

    def test_serialization_preserves_metadata(self) -> None:
        ep = ServiceEntrypoint(
            name="test",
            entrypoint_type="console_scripts",
            module="mod",
            function="func",
            description="Test entrypoint",
            metadata={"key": "value", "nested": {"a": 1}},
        )
        d = ep.to_dict()
        restored = ServiceEntrypoint.from_dict(d)
        assert restored.description == "Test entrypoint"
        assert restored.metadata == {"key": "value", "nested": {"a": 1}}

    def test_package_layout_with_empty_registry(self) -> None:
        metadata = PackageMetadata(name="test", version="1.0.0")
        layout = PackageLayout(metadata=metadata)
        kwargs = layout.to_setup_kwargs()
        assert kwargs["entry_points"] == {}
