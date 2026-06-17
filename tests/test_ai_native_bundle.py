"""
Tests for the AI-native bundle module.
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.bundle import (
    AINativeBundle,
    BundleError,
    BundleValidationError,
    DuplicateObjectError,
    InvalidObjectError,
    add_object,
    bundle_from_dict,
    bundle_from_json,
    bundle_hash,
    bundle_to_dict,
    bundle_to_json,
    create_bundle,
    validate_bundle,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref
from agent_environment_lab.ai_native.schemas import SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def empty_bundle() -> AINativeBundle:
    return create_bundle()


@pytest.fixture
def sample_principal_data() -> dict:
    return {
        "principal_id": "alice",
        "kind": "user",
        "public_identity": {"key": "abc123"},
        "trust_domain": "example.com",
        "policy_refs": [],
        "revoked": False,
    }


@pytest.fixture
def sample_intent_data() -> dict:
    return {
        "intent_id": "intent-001",
        "owner": "alice",
        "goal": "process data",
        "state": "active",
        "priority": 1.0,
        "constraints": [],
        "capsule_refs": [],
    }


# ---------------------------------------------------------------------------
# create_bundle
# ---------------------------------------------------------------------------


class TestCreateBundle:
    def test_creates_empty_bundle(self) -> None:
        bundle = create_bundle()
        assert isinstance(bundle, AINativeBundle)
        assert bundle.bundle_id
        assert bundle.schema_version == SCHEMA_VERSION
        assert bundle.created_at
        assert bundle.objects == {}
        assert bundle.metadata == {}

    def test_creates_bundle_with_metadata(self) -> None:
        meta = {"source": "test", "version": 1}
        bundle = create_bundle(metadata=meta)
        assert bundle.metadata == meta

    def test_creates_bundle_with_none_metadata(self) -> None:
        bundle = create_bundle(metadata=None)
        assert bundle.metadata == {}


# ---------------------------------------------------------------------------
# add_object
# ---------------------------------------------------------------------------


class TestAddObject:
    def test_adds_object(self, empty_bundle: AINativeBundle, sample_principal_data: dict) -> None:
        bundle = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        ref = make_object_ref("principal", "alice")
        assert ref in bundle.objects
        assert bundle.objects[ref]["principal_id"] == "alice"
        # Original bundle unchanged
        assert empty_bundle.objects == {}

    def test_adds_multiple_objects(
        self,
        empty_bundle: AINativeBundle,
        sample_principal_data: dict,
        sample_intent_data: dict,
    ) -> None:
        bundle = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        bundle = add_object(bundle, "intent", "intent-001", sample_intent_data)
        assert len(bundle.objects) == 2
        assert make_object_ref("principal", "alice") in bundle.objects
        assert make_object_ref("intent", "intent-001") in bundle.objects

    def test_rejects_duplicate_ref(
        self,
        empty_bundle: AINativeBundle,
        sample_principal_data: dict,
    ) -> None:
        bundle = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        with pytest.raises(DuplicateObjectError) as exc:
            add_object(bundle, "principal", "alice", sample_principal_data)
        assert "alice" in str(exc.value)

    def test_rejects_invalid_kind(
        self,
        empty_bundle: AINativeBundle,
    ) -> None:
        with pytest.raises(InvalidObjectError):
            add_object(empty_bundle, "nonexistent_kind", "obj1", {"data": 1})

    def test_rejects_invalid_object_data(
        self,
        empty_bundle: AINativeBundle,
    ) -> None:
        # Missing required field 'principal_id'
        with pytest.raises(InvalidObjectError):
            add_object(empty_bundle, "principal", "bob", {"kind": "user"})

    def test_does_not_mutate_original(
        self,
        empty_bundle: AINativeBundle,
        sample_principal_data: dict,
    ) -> None:
        original_objects = empty_bundle.objects
        add_object(empty_bundle, "principal", "alice", sample_principal_data)
        assert empty_bundle.objects is original_objects
        assert empty_bundle.objects == {}


# ---------------------------------------------------------------------------
# bundle_to_dict / bundle_from_dict
# ---------------------------------------------------------------------------


class TestBundleDictRoundTrip:
    def test_round_trip(self, empty_bundle: AINativeBundle, sample_principal_data: dict) -> None:
        bundle = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        d = bundle_to_dict(bundle)
        restored = bundle_from_dict(d)
        assert restored.bundle_id == bundle.bundle_id
        assert restored.schema_version == bundle.schema_version
        assert restored.created_at == bundle.created_at
        assert restored.objects == bundle.objects
        assert restored.metadata == bundle.metadata

    def test_from_dict_validates_refs(self) -> None:
        data = {
            "bundle_id": "test-id",
            "schema_version": SCHEMA_VERSION,
            "created_at": "2025-01-01T00:00:00.000000Z",
            "objects": {"invalid://ref": {"data": 1}},
            "metadata": {},
        }
        with pytest.raises(BundleValidationError):
            bundle_from_dict(data)

    def test_from_dict_validates_objects(self) -> None:
        ref = make_object_ref("principal", "alice")
        data = {
            "bundle_id": "test-id",
            "schema_version": SCHEMA_VERSION,
            "created_at": "2025-01-01T00:00:00.000000Z",
            "objects": {ref: {"invalid": "data"}},
            "metadata": {},
        }
        with pytest.raises(BundleValidationError):
            bundle_from_dict(data)

    def test_from_dict_missing_fields(self) -> None:
        with pytest.raises(BundleValidationError):
            bundle_from_dict({})


# ---------------------------------------------------------------------------
# bundle_to_json / bundle_from_json
# ---------------------------------------------------------------------------


class TestBundleJsonRoundTrip:
    def test_round_trip(self, empty_bundle: AINativeBundle, sample_principal_data: dict) -> None:
        bundle = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        json_str = bundle_to_json(bundle)
        restored = bundle_from_json(json_str)
        assert restored.bundle_id == bundle.bundle_id
        assert restored.objects == bundle.objects

    def test_pretty_print(self, empty_bundle: AINativeBundle) -> None:
        json_str = bundle_to_json(empty_bundle, indent=2)
        assert "\n" in json_str
        # Verify it's valid JSON
        parsed = json.loads(json_str)
        assert parsed["bundle_id"] == empty_bundle.bundle_id

    def test_from_json_invalid(self) -> None:
        with pytest.raises(BundleValidationError):
            bundle_from_json("not json")

    def test_from_json_non_dict(self) -> None:
        with pytest.raises(BundleValidationError):
            bundle_from_json("[]")


# ---------------------------------------------------------------------------
# validate_bundle
# ---------------------------------------------------------------------------


class TestValidateBundle:
    def test_valid_bundle(self, empty_bundle: AINativeBundle, sample_principal_data: dict) -> None:
        bundle = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        report = validate_bundle(bundle)
        assert report["valid"] is True
        assert report["errors"] == []
        assert report["object_count"] == 1
        assert make_object_ref("principal", "alice") in report["refs"]

    def test_invalid_ref(self) -> None:
        bundle = AINativeBundle(
            bundle_id="test",
            schema_version=SCHEMA_VERSION,
            created_at="2025-01-01T00:00:00.000000Z",
            objects={"invalid://ref": {"data": 1}},
        )
        report = validate_bundle(bundle)
        assert report["valid"] is False
        assert len(report["errors"]) > 0

    def test_invalid_object_data(self) -> None:
        ref = make_object_ref("principal", "alice")
        bundle = AINativeBundle(
            bundle_id="test",
            schema_version=SCHEMA_VERSION,
            created_at="2025-01-01T00:00:00.000000Z",
            objects={ref: {"invalid": "data"}},
        )
        report = validate_bundle(bundle)
        assert report["valid"] is False
        assert len(report["errors"]) > 0

    def test_empty_bundle(self, empty_bundle: AINativeBundle) -> None:
        report = validate_bundle(empty_bundle)
        assert report["valid"] is True
        assert report["object_count"] == 0


# ---------------------------------------------------------------------------
# bundle_hash
# ---------------------------------------------------------------------------


class TestBundleHash:
    def test_deterministic_hash(self, empty_bundle: AINativeBundle, sample_principal_data: dict) -> None:
        bundle1 = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        bundle2 = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        assert bundle_hash(bundle1) == bundle_hash(bundle2)

    def test_different_objects_different_hash(
        self,
        empty_bundle: AINativeBundle,
        sample_principal_data: dict,
        sample_intent_data: dict,
    ) -> None:
        bundle1 = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        bundle2 = add_object(empty_bundle, "intent", "intent-001", sample_intent_data)
        assert bundle_hash(bundle1) != bundle_hash(bundle2)

    def test_hash_ignores_bundle_id(self, empty_bundle: AINativeBundle, sample_principal_data: dict) -> None:
        bundle1 = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        bundle2 = AINativeBundle(
            bundle_id="different-id",
            schema_version=bundle1.schema_version,
            created_at=bundle1.created_at,
            objects=bundle1.objects,
            metadata=bundle1.metadata,
        )
        assert bundle_hash(bundle1) == bundle_hash(bundle2)

    def test_hash_ignores_created_at(self, empty_bundle: AINativeBundle, sample_principal_data: dict) -> None:
        bundle1 = add_object(empty_bundle, "principal", "alice", sample_principal_data)
        bundle2 = AINativeBundle(
            bundle_id=bundle1.bundle_id,
            schema_version=bundle1.schema_version,
            created_at="different-timestamp",
            objects=bundle1.objects,
            metadata=bundle1.metadata,
        )
        assert bundle_hash(bundle1) == bundle_hash(bundle2)

    def test_hash_is_string(self, empty_bundle: AINativeBundle) -> None:
        h = bundle_hash(empty_bundle)
        assert isinstance(h, str)
        assert len(h) == 64  # SHA-256 hex


# ---------------------------------------------------------------------------
# Integration: full round-trip with validation
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_full_round_trip(
        self,
        sample_principal_data: dict,
        sample_intent_data: dict,
    ) -> None:
        # Create bundle
        bundle = create_bundle(metadata={"source": "integration-test"})

        # Add objects
        bundle = add_object(bundle, "principal", "alice", sample_principal_data)
        bundle = add_object(bundle, "intent", "intent-001", sample_intent_data)

        # Validate
        report = validate_bundle(bundle)
        assert report["valid"] is True
        assert report["object_count"] == 2

        # Serialize to JSON
        json_str = bundle_to_json(bundle)

        # Deserialize
        restored = bundle_from_json(json_str)

        # Validate restored
        report2 = validate_bundle(restored)
        assert report2["valid"] is True

        # Hash should match
        assert bundle_hash(bundle) == bundle_hash(restored)

    def test_rejects_invalid_object_in_bundle(self) -> None:
        bundle = create_bundle()
        with pytest.raises(InvalidObjectError):
            add_object(bundle, "principal", "bad", {"missing": "fields"})
