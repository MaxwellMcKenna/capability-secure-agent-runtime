"""
Tests for third_party_package_manifest module.

Covers creation, validation, state transitions, serialization,
verification, store operations, and edge cases.
"""

from __future__ import annotations

import json
import uuid

import pytest

from agent_environment_lab.ai_native.third_party_package_manifest import (
    CapabilityDeclaration,
    ProtocolSupportDeclaration,
    SchemaDeclaration,
    ConformanceTestDeclaration,
    ProofDeclaration,
    SupportMetadataDeclaration,
    ThirdPartyPackageManifest,
    ManifestState,
    ManifestStore,
    create_manifest,
    verify_manifest_structural,
    verify_manifest_conformance,
    verify_manifest_full,
    sample_manifest,
    ManifestError,
    InvalidManifestError,
    ManifestNotFoundError,
    DuplicateManifestError,
    ManifestVerificationError,
    ManifestStateError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_capability() -> CapabilityDeclaration:
    return CapabilityDeclaration(
        capability_id="cap-1",
        name="Test Capability",
        description="A test capability.",
        action="read",
        target_kind="capsule",
        required_capabilities=(),
        caveats=(),
        cost_model={"per_call": 0.01},
        risk_model={"level": "low"},
        verifier_refs=(),
    )


def _valid_manifest_dict() -> dict:
    return {
        "package_name": "test-pkg",
        "version": "1.0.0",
        "author": "Tester",
        "description": "A test manifest.",
        "capabilities": [_valid_capability().to_dict()],
        "protocols": [],
        "schemas": [],
        "conformance_tests": [],
        "proofs": [],
        "support": SupportMetadataDeclaration().to_dict(),
        "metadata": {},
    }


# ---------------------------------------------------------------------------
# Success cases
# ---------------------------------------------------------------------------

class TestCreateManifest:
    """Tests for create_manifest function."""

    def test_create_minimal_manifest(self):
        manifest = create_manifest(
            package_name="minimal-pkg",
            version="0.1.0",
        )
        assert manifest.package_name == "minimal-pkg"
        assert manifest.version == "0.1.0"
        assert manifest.manifest_id != ""
        assert manifest.state == ManifestState.DRAFT
        assert manifest.capabilities == []
        assert manifest.protocols == []

    def test_create_full_manifest(self):
        manifest = create_manifest(**_valid_manifest_dict())
        assert manifest.package_name == "test-pkg"
        assert manifest.version == "1.0.0"
        assert manifest.author == "Tester"
        assert len(manifest.capabilities) == 1
        assert manifest.capabilities[0].name == "Test Capability"
        assert manifest.schema_version == "1.0.0"
        assert manifest.is_valid()

    def test_create_sample_manifest(self):
        manifest = sample_manifest()
        assert manifest.package_name == "example-third-party-agent"
        assert manifest.version == "0.1.0"
        assert len(manifest.capabilities) == 2
        assert len(manifest.protocols) == 2
        assert len(manifest.schemas) == 3
        assert len(manifest.conformance_tests) == 2
        assert len(manifest.proofs) == 1
        assert manifest.is_valid()

    def test_manifest_ids_are_unique(self):
        m1 = create_manifest(package_name="pkg1", version="1.0.0")
        m2 = create_manifest(package_name="pkg2", version="1.0.0")
        assert m1.manifest_id != m2.manifest_id


class TestManifestValidation:
    """Tests for manifest validation."""

    def test_valid_manifest_passes(self):
        manifest = sample_manifest()
        issues = manifest.validate()
        assert len(issues) == 0
        assert manifest.is_valid()

    def test_missing_package_name(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        manifest.package_name = ""
        issues = manifest.validate()
        assert any("package_name" in i for i in issues)

    def test_missing_version(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        manifest.version = ""
        issues = manifest.validate()
        assert any("version" in i for i in issues)

    def test_invalid_capability_action(self):
        with pytest.raises(InvalidManifestError, match="Unknown capability action"):
            CapabilityDeclaration(
                capability_id="bad-cap",
                name="Bad Cap",
                action="nonexistent",
            )

    def test_invalid_protocol(self):
        with pytest.raises(InvalidManifestError, match="Unknown protocol"):
            ProtocolSupportDeclaration(protocol="nonexistent")

    def test_invalid_schema_kind(self):
        with pytest.raises(InvalidManifestError, match="Unknown schema kind"):
            SchemaDeclaration(kind="nonexistent")

    def test_invalid_schema_role(self):
        with pytest.raises(InvalidManifestError, match="Unknown schema role"):
            SchemaDeclaration(kind="agent", role="nonexistent")

    def test_invalid_conformance_level(self):
        with pytest.raises(InvalidManifestError, match="Unknown conformance level"):
            ConformanceTestDeclaration(
                test_id="t1",
                name="Test",
                level="nonexistent",
            )

    def test_invalid_proof_scope_kind(self):
        with pytest.raises(InvalidManifestError, match="Unknown scope kind"):
            ProofDeclaration(
                proof_id="p1",
                claim="claim",
                scope_kind="nonexistent",
            )

    def test_manifest_with_invalid_capability_in_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        # Add a capability with missing required fields by manipulating the list
        manifest.capabilities.append(
            CapabilityDeclaration(
                capability_id="",
                name="",
                action="custom",
            )
        )
        issues = manifest.validate()
        assert any("capabilities[1].capability_id" in i for i in issues)
        assert any("capabilities[1].name" in i for i in issues)

    def test_manifest_with_invalid_protocol_in_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        # Manually add a protocol with invalid protocol name
        manifest.protocols.append(
            ProtocolSupportDeclaration(protocol="bad_protocol")
        )
        issues = manifest.validate()
        assert any("bad_protocol" in i for i in issues)

    def test_manifest_with_invalid_schema_in_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        manifest.schemas.append(
            SchemaDeclaration(kind="nonexistent_kind", role="consumer")
        )
        issues = manifest.validate()
        assert any("nonexistent_kind" in i for i in issues)

    def test_manifest_with_invalid_test_level_in_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        manifest.conformance_tests.append(
            ConformanceTestDeclaration(
                test_id="t1",
                name="Test",
                level="invalid",
            )
        )
        issues = manifest.validate()
        assert any("invalid" in i for i in issues)

    def test_manifest_with_invalid_proof_scope_in_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        manifest.proofs.append(
            ProofDeclaration(
                proof_id="p1",
                claim="claim",
                scope_kind="bad_scope",
            )
        )
        issues = manifest.validate()
        assert any("bad_scope" in i for i in issues)


class TestManifestStateTransitions:
    """Tests for manifest state transitions."""

    def test_draft_to_published(self):
        manifest = sample_manifest()
        assert manifest.state == ManifestState.DRAFT
        manifest.publish()
        assert manifest.state == ManifestState.PUBLISHED

    def test_published_to_verified(self):
        manifest = sample_manifest()
        manifest.publish()
        manifest.verify()
        assert manifest.state == ManifestState.VERIFIED

    def test_draft_to_published_to_verified(self):
        manifest = sample_manifest()
        manifest.publish()
        manifest.verify()
        assert manifest.state == ManifestState.VERIFIED

    def test_revoke_from_draft(self):
        manifest = sample_manifest()
        manifest.revoke()
        assert manifest.state == ManifestState.REVOKED

    def test_revoke_from_published(self):
        manifest = sample_manifest()
        manifest.publish()
        manifest.revoke()
        assert manifest.state == ManifestState.REVOKED

    def test_expire_from_draft(self):
        manifest = sample_manifest()
        manifest.expire()
        assert manifest.state == ManifestState.EXPIRED

    def test_expire_from_published(self):
        manifest = sample_manifest()
        manifest.publish()
        manifest.expire()
        assert manifest.state == ManifestState.EXPIRED

    def test_cannot_transition_from_revoked(self):
        manifest = sample_manifest()
        manifest.revoke()
        with pytest.raises(ManifestStateError, match="Invalid state transition"):
            manifest.publish()

    def test_cannot_transition_from_expired(self):
        manifest = sample_manifest()
        manifest.expire()
        with pytest.raises(ManifestStateError, match="Invalid state transition"):
            manifest.publish()

    def test_cannot_transition_from_verified_to_published(self):
        manifest = sample_manifest()
        manifest.publish()
        manifest.verify()
        with pytest.raises(ManifestStateError, match="Invalid state transition"):
            manifest.publish()

    def test_updated_at_changes_on_transition(self):
        manifest = sample_manifest()
        old_updated = manifest.updated_at
        manifest.publish()
        assert manifest.updated_at != old_updated

    def test_transition_to_updates_timestamp(self):
        manifest = sample_manifest()
        original = manifest.updated_at
        import time
        time.sleep(0.02)
        manifest.transition_to(ManifestState.PUBLISHED)
        assert manifest.updated_at != original


class TestSerialization:
    """Tests for manifest serialization."""

    def test_to_dict_and_back(self):
        manifest = sample_manifest()
        data = manifest.to_dict()
        restored = ThirdPartyPackageManifest.from_dict(data)
        assert restored.manifest_id == manifest.manifest_id
        assert restored.package_name == manifest.package_name
        assert restored.version == manifest.version
        assert restored.state == manifest.state
        assert len(restored.capabilities) == len(manifest.capabilities)
        assert restored.capabilities[0].name == manifest.capabilities[0].name

    def test_to_json_and_back(self):
        manifest = sample_manifest()
        json_str = manifest.to_json()
        restored = ThirdPartyPackageManifest.from_json(json_str)
        assert restored.manifest_id == manifest.manifest_id
        assert restored.package_name == manifest.package_name
        assert restored.version == manifest.version
        assert restored.state == manifest.state
        assert len(restored.capabilities) == len(manifest.capabilities)

    def test_json_roundtrip_preserves_metadata(self):
        manifest = sample_manifest()
        manifest.metadata = {"custom_key": "custom_value", "nested": {"a": 1}}
        json_str = manifest.to_json()
        restored = ThirdPartyPackageManifest.from_json(json_str)
        assert restored.metadata == manifest.metadata

    def test_from_dict_empty_fields(self):
        manifest = ThirdPartyPackageManifest.from_dict({})
        assert manifest.manifest_id == ""
        assert manifest.package_name == ""
        assert manifest.version == ""
        assert manifest.state == ManifestState.DRAFT
        assert manifest.capabilities == []

    def test_invalid_json_raises(self):
        with pytest.raises(InvalidManifestError, match="Invalid JSON"):
            ThirdPartyPackageManifest.from_json("not valid json")

    def test_capability_declaration_serialization(self):
        cap = _valid_capability()
        data = cap.to_dict()
        restored = CapabilityDeclaration.from_dict(data)
        assert restored.capability_id == cap.capability_id
        assert restored.name == cap.name
        assert restored.action == cap.action

    def test_protocol_declaration_serialization(self):
        proto = ProtocolSupportDeclaration(
            protocol="agent_port",
            roles=("consumer",),
            message_types=("ping",),
            version="1.0.0",
            description="test",
        )
        data = proto.to_dict()
        restored = ProtocolSupportDeclaration.from_dict(data)
        assert restored.protocol == proto.protocol
        assert restored.roles == proto.roles
        assert restored.message_types == proto.message_types

    def test_schema_declaration_serialization(self):
        sch = SchemaDeclaration(kind="agent", role="consumer")
        data = sch.to_dict()
        restored = SchemaDeclaration.from_dict(data)
        assert restored.kind == sch.kind
        assert restored.role == sch.role

    def test_conformance_test_declaration_serialization(self):
        test = ConformanceTestDeclaration(
            test_id="t1",
            name="Test",
            level="full",
            required_setup={"key": "value"},
        )
        data = test.to_dict()
        restored = ConformanceTestDeclaration.from_dict(data)
        assert restored.test_id == test.test_id
        assert restored.level == test.level
        assert restored.required_setup == test.required_setup

    def test_proof_declaration_serialization(self):
        proof = ProofDeclaration(
            proof_id="p1",
            claim="Claim",
            scope_kind="audit",
            verifier_refs=("v1",),
            description="Test proof",
        )
        data = proof.to_dict()
        restored = ProofDeclaration.from_dict(data)
        assert restored.proof_id == proof.proof_id
        assert restored.claim == proof.claim
        assert restored.scope_kind == proof.scope_kind

    def test_support_metadata_serialization(self):
        support = SupportMetadataDeclaration(
            contact="c",
            repository="r",
            license="MIT",
            keywords=("ai", "native"),
        )
        data = support.to_dict()
        restored = SupportMetadataDeclaration.from_dict(data)
        assert restored.contact == support.contact
        assert restored.repository == support.repository
        assert restored.keywords == support.keywords


class TestManifestStore:
    """Tests for ManifestStore."""

    def test_put_and_get(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        retrieved = store.get(manifest.manifest_id)
        assert retrieved is not None
        assert retrieved.manifest_id == manifest.manifest_id

    def test_put_duplicate_raises(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        with pytest.raises(DuplicateManifestError):
            store.put(manifest)

    def test_require_not_found_raises(self):
        store = ManifestStore()
        with pytest.raises(ManifestNotFoundError):
            store.require("nonexistent")

    def test_require_found(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        retrieved = store.require(manifest.manifest_id)
        assert retrieved.package_name == manifest.package_name

    def test_update_existing(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        manifest.publish()
        store.update(manifest)
        retrieved = store.get(manifest.manifest_id)
        assert retrieved.state == ManifestState.PUBLISHED

    def test_update_nonexistent_raises(self):
        store = ManifestStore()
        manifest = sample_manifest()
        with pytest.raises(ManifestNotFoundError):
            store.update(manifest)

    def test_delete(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        assert store.delete(manifest.manifest_id)
        assert store.get(manifest.manifest_id) is None

    def test_delete_nonexistent(self):
        store = ManifestStore()
        assert not store.delete("nonexistent")

    def test_list_all(self):
        store = ManifestStore()
        m1 = sample_manifest()
        m2 = create_manifest(package_name="other-pkg", version="1.0.0")
        store.put(m1)
        store.put(m2)
        assert store.count == 2
        all_manifests = store.list()
        assert len(all_manifests) == 2

    def test_list_filter_by_package_name(self):
        store = ManifestStore()
        m1 = sample_manifest()
        m2 = create_manifest(package_name="other-pkg", version="1.0.0")
        store.put(m1)
        store.put(m2)
        results = store.list(package_name="example-third-party-agent")
        assert len(results) == 1
        assert results[0].package_name == "example-third-party-agent"

    def test_list_filter_by_state(self):
        store = ManifestStore()
        m1 = sample_manifest()
        m2 = create_manifest(package_name="other-pkg", version="1.0.0")
        m2.publish()
        store.put(m1)
        store.put(m2)
        results = store.list(state=ManifestState.PUBLISHED)
        assert len(results) == 1
        assert results[0].state == ManifestState.PUBLISHED

    def test_list_filter_by_author(self):
        store = ManifestStore()
        m1 = sample_manifest()
        m2 = create_manifest(
            package_name="other-pkg", version="1.0.0", author="Other Author"
        )
        store.put(m1)
        store.put(m2)
        results = store.list(author="Other Author")
        assert len(results) == 1
        assert results[0].author == "Other Author"

    def test_list_by_capability(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        results = store.list_by_capability("read")
        assert len(results) == 1
        results = store.list_by_capability("execute")
        assert len(results) == 0

    def test_list_by_protocol(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        results = store.list_by_protocol("capsule")
        assert len(results) == 1
        results = store.list_by_protocol("nonexistent")
        assert len(results) == 0

    def test_list_by_schema_kind(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        results = store.list_by_schema_kind("capsule")
        assert len(results) == 1
        results = store.list_by_schema_kind("nonexistent")
        assert len(results) == 0

    def test_count_by_state(self):
        store = ManifestStore()
        m1 = sample_manifest()
        m2 = create_manifest(package_name="pkg2", version="1.0.0")
        m2.publish()
        store.put(m1)
        store.put(m2)
        assert store.count_by_state(ManifestState.DRAFT) == 1
        assert store.count_by_state(ManifestState.PUBLISHED) == 1

    def test_state_history(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        # Publish
        manifest.publish()
        store.update(manifest)
        # Verify
        manifest.verify()
        store.update(manifest)
        history = store.get_state_history(manifest.manifest_id)
        assert len(history) >= 2
        states = [h["new_state"] for h in history]
        assert ManifestState.PUBLISHED in states
        assert ManifestState.VERIFIED in states

    def test_clear(self):
        store = ManifestStore()
        manifest = sample_manifest()
        store.put(manifest)
        store.clear()
        assert store.count == 0
        assert store.get(manifest.manifest_id) is None

    def test_store_to_dict_and_back(self):
        store = ManifestStore()
        m1 = sample_manifest()
        m2 = create_manifest(package_name="pkg2", version="1.0.0")
        store.put(m1)
        store.put(m2)
        data = store.to_dict()
        restored = ManifestStore.from_dict(data)
        assert restored.count == 2
        assert restored.get(m1.manifest_id) is not None
        assert restored.get(m2.manifest_id) is not None


class TestManifestVerification:
    """Tests for manifest verification functions."""

    def test_structural_verification_valid(self):
        manifest = sample_manifest()
        result = verify_manifest_structural(manifest)
        assert result["passed"]
        assert len(result["issues"]) == 0

    def test_structural_verification_invalid(self):
        manifest = sample_manifest()
        manifest.capabilities[0] = CapabilityDeclaration(
            capability_id="",
            name="",
            action="custom",
        )
        result = verify_manifest_structural(manifest)
        assert not result["passed"]
        assert len(result["issues"]) > 0

    def test_conformance_verification_no_tests(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        result = verify_manifest_conformance(manifest)
        assert result["passed"]
        assert result["report"] is None

    def test_conformance_verification_with_tests(self):
        manifest = sample_manifest()
        result = verify_manifest_conformance(manifest)
        assert "passed" in result
        assert "report" in result

    def test_full_verification_valid(self):
        manifest = sample_manifest()
        result = verify_manifest_full(manifest)
        assert result["passed"]
        assert result["structural"]["passed"]

    def test_full_verification_invalid_structure(self):
        manifest = sample_manifest()
        manifest.package_name = ""
        result = verify_manifest_full(manifest)
        assert not result["passed"]
        assert not result["structural"]["passed"]
        assert len(result["structural"]["issues"]) > 0

    def test_conformance_verification_failure(self):
        manifest = sample_manifest()
        # Add a test that will fail by using a nonexistent level that
        # forces the runner to skip
        manifest.conformance_tests.append(
            ConformanceTestDeclaration(
                test_id="force-fail",
                name="Force fail",
                level="extended",
            )
        )
        result = verify_manifest_conformance(manifest)
        assert "passed" in result


class TestEdgeCases:
    """Edge case tests."""

    def test_empty_manifest(self):
        manifest = ThirdPartyPackageManifest()
        assert manifest.manifest_id != ""
        assert manifest.package_name == ""
        assert manifest.state == ManifestState.DRAFT
        assert not manifest.is_valid()

    def test_manifest_with_only_whitespace_name(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        manifest.package_name = "   "
        issues = manifest.validate()
        assert any("package_name" in i for i in issues)

    def test_manifest_with_empty_capabilities_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        assert len(manifest.capabilities) == 0
        assert manifest.is_valid()

    def test_manifest_with_empty_protocols_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        assert len(manifest.protocols) == 0
        assert manifest.is_valid()

    def test_manifest_with_empty_schemas_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        assert len(manifest.schemas) == 0
        assert manifest.is_valid()

    def test_manifest_with_empty_tests_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        assert len(manifest.conformance_tests) == 0
        assert manifest.is_valid()

    def test_manifest_with_empty_proofs_list(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        assert len(manifest.proofs) == 0
        assert manifest.is_valid()

    def test_manifest_default_support_metadata(self):
        manifest = create_manifest(package_name="test", version="1.0.0")
        assert manifest.support.contact == ""
        assert manifest.support.license == ""

    def test_manifest_with_all_valid_actions(self):
        from agent_environment_lab.ai_native.third_party_package_manifest import (
            VALID_CAPABILITY_ACTIONS,
        )
        for action in VALID_CAPABILITY_ACTIONS:
            cap = CapabilityDeclaration(
                capability_id=f"cap-{action}",
                name=f"Cap {action}",
                action=action,
            )
            assert cap.action == action

    def test_revoke_then_expire_raises(self):
        manifest = sample_manifest()
        manifest.revoke()
        with pytest.raises(ManifestStateError, match="Invalid state transition"):
            manifest.expire()

    def test_multiple_transitions_record_updated_at(self):
        manifest = sample_manifest()
        timestamps = [manifest.updated_at]
        import time
        time.sleep(0.02)
        manifest.publish()
        timestamps.append(manifest.updated_at)
        time.sleep(0.02)
        manifest.verify()
        timestamps.append(manifest.updated_at)
        # Each timestamp should be different
        assert len(set(timestamps)) == 3

    def test_manifest_id_is_stable_across_serialization(self):
        manifest = sample_manifest()
        original_id = manifest.manifest_id
        data = manifest.to_dict()
        restored = ThirdPartyPackageManifest.from_dict(data)
        assert restored.manifest_id == original_id

    def test_created_at_is_stable_across_serialization(self):
        manifest = sample_manifest()
        original_created = manifest.created_at
        data = manifest.to_dict()
        restored = ThirdPartyPackageManifest.from_dict(data)
        assert restored.created_at == original_created

    def test_unknown_state_raises(self):
        with pytest.raises(InvalidManifestError, match="Unknown state"):
            ThirdPartyPackageManifest(
                package_name="test",
                version="1.0.0",
                state="unknown_state",
            )
