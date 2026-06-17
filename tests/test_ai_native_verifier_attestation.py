"""
Tests for the verifier_attestation module.

Covers:
- Creating attestations with valid and invalid inputs
- Signing and verifying attestations
- Serialization (to_dict, from_dict, to_json, from_json)
- VerifierAttestationStore CRUD operations
- Edge cases: empty refs, missing state hash, signature tampering
"""

import json
import os
import tempfile
import pytest

from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestation,
    VerifierAttestationStore,
    VerifierAttestationError,
    InvalidAttestationError,
    SignatureVerificationError,
    AttestationNotFoundError,
    create_attestation,
    sign_attestation,
    verify_attestation,
    compute_state_hash,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def secret() -> bytes:
    return b"test-secret-key-32-bytes-long!!"


@pytest.fixture
def valid_object_ref() -> str:
    return "ai://proof/test-proof-123"


@pytest.fixture
def valid_state_hash() -> str:
    return "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"


@pytest.fixture
def sample_attestation(valid_object_ref: str, valid_state_hash: str) -> VerifierAttestation:
    return VerifierAttestation(
        verifier_id="verifier-001",
        verifier_name="test-verifier",
        object_ref=valid_object_ref,
        state_hash=valid_state_hash,
        passed=True,
        confidence=0.95,
        evidence={"output": "all checks passed"},
        metadata={"run_id": "run-001"},
    )


@pytest.fixture
def store() -> VerifierAttestationStore:
    s = VerifierAttestationStore()
    yield s
    s.close()


# ---------------------------------------------------------------------------
# Test: create_attestation
# ---------------------------------------------------------------------------


class TestCreateAttestation:
    def test_create_unsigned(self, valid_object_ref: str, valid_state_hash: str):
        att = create_attestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref=valid_object_ref,
            state_hash=valid_state_hash,
            passed=True,
        )
        assert att.verifier_id == "v1"
        assert att.verifier_name == "test"
        assert att.object_ref == valid_object_ref
        assert att.state_hash == valid_state_hash
        assert att.passed is True
        assert att.signature == ""
        assert att.attestation_id != ""

    def test_create_signed(self, valid_object_ref: str, valid_state_hash: str, secret: bytes):
        att = create_attestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref=valid_object_ref,
            state_hash=valid_state_hash,
            passed=True,
            secret=secret,
        )
        assert att.signature != ""
        assert verify_attestation(att, secret) is True

    def test_create_with_evidence_and_metadata(self, valid_object_ref: str, valid_state_hash: str):
        att = create_attestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref=valid_object_ref,
            state_hash=valid_state_hash,
            passed=False,
            confidence=0.0,
            evidence={"error": "timeout"},
            metadata={"run_id": "run-001"},
        )
        assert att.evidence == {"error": "timeout"}
        assert att.metadata == {"run_id": "run-001"}
        assert att.passed is False
        assert att.confidence == 0.0

    def test_create_invalid_object_ref(self):
        with pytest.raises(InvalidAttestationError, match="object_ref"):
            create_attestation(
                verifier_id="v1",
                verifier_name="test",
                object_ref="invalid-ref",
                state_hash="abc123",
                passed=True,
            )

    def test_create_empty_object_ref(self):
        with pytest.raises(InvalidAttestationError, match="object_ref"):
            create_attestation(
                verifier_id="v1",
                verifier_name="test",
                object_ref="",
                state_hash="abc123",
                passed=True,
            )

    def test_create_empty_state_hash(self):
        with pytest.raises(InvalidAttestationError, match="state_hash"):
            create_attestation(
                verifier_id="v1",
                verifier_name="test",
                object_ref="ai://proof/test",
                state_hash="",
                passed=True,
            )


# ---------------------------------------------------------------------------
# Test: sign and verify
# ---------------------------------------------------------------------------


class TestSignAndVerify:
    def test_sign_and_verify(self, sample_attestation: VerifierAttestation, secret: bytes):
        sign_attestation(sample_attestation, secret)
        assert sample_attestation.signature != ""
        assert verify_attestation(sample_attestation, secret) is True

    def test_verify_wrong_secret(self, sample_attestation: VerifierAttestation, secret: bytes):
        sign_attestation(sample_attestation, secret)
        wrong_secret = b"wrong-secret-key-32-bytes-long!!"
        assert verify_attestation(sample_attestation, wrong_secret) is False

    def test_verify_empty_signature(self, sample_attestation: VerifierAttestation, secret: bytes):
        assert sample_attestation.signature == ""
        assert verify_attestation(sample_attestation, secret) is False

    def test_verify_tampered_fields(self, sample_attestation: VerifierAttestation, secret: bytes):
        sign_attestation(sample_attestation, secret)
        sample_attestation.passed = not sample_attestation.passed
        assert verify_attestation(sample_attestation, secret) is False

    def test_sign_twice(self, sample_attestation: VerifierAttestation, secret: bytes):
        sign_attestation(sample_attestation, secret)
        sig1 = sample_attestation.signature
        sign_attestation(sample_attestation, secret)
        sig2 = sample_attestation.signature
        # Same data should produce same signature
        assert sig1 == sig2


# ---------------------------------------------------------------------------
# Test: serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_dict(self, sample_attestation: VerifierAttestation):
        d = sample_attestation.to_dict()
        assert d["verifier_id"] == "verifier-001"
        assert d["object_ref"] == "ai://proof/test-proof-123"
        assert d["passed"] is True
        assert d["signature"] == ""

    def test_from_dict(self, sample_attestation: VerifierAttestation):
        d = sample_attestation.to_dict()
        restored = VerifierAttestation.from_dict(d)
        assert restored.verifier_id == sample_attestation.verifier_id
        assert restored.object_ref == sample_attestation.object_ref
        assert restored.passed == sample_attestation.passed
        assert restored.signature == sample_attestation.signature

    def test_from_dict_missing_fields(self):
        d = {}
        restored = VerifierAttestation.from_dict(d)
        assert restored.attestation_id == ""
        assert restored.verifier_id == ""
        assert restored.passed is False
        assert restored.signature == ""

    def test_to_json(self, sample_attestation: VerifierAttestation):
        json_str = sample_attestation.to_json()
        parsed = json.loads(json_str)
        assert parsed["verifier_id"] == "verifier-001"
        assert parsed["object_ref"] == "ai://proof/test-proof-123"

    def test_from_json(self, sample_attestation: VerifierAttestation):
        json_str = sample_attestation.to_json()
        restored = VerifierAttestation.from_json(json_str)
        assert restored.verifier_id == sample_attestation.verifier_id
        assert restored.object_ref == sample_attestation.object_ref
        assert restored.passed == sample_attestation.passed

    def test_from_json_invalid(self):
        with pytest.raises(InvalidAttestationError):
            VerifierAttestation.from_json("not json")

    def test_round_trip_with_signature(self, sample_attestation: VerifierAttestation, secret: bytes):
        sign_attestation(sample_attestation, secret)
        json_str = sample_attestation.to_json()
        restored = VerifierAttestation.from_json(json_str)
        assert verify_attestation(restored, secret) is True


# ---------------------------------------------------------------------------
# Test: compute_state_hash
# ---------------------------------------------------------------------------


class TestComputeStateHash:
    def test_compute_sha256(self):
        state = {"key": "value", "number": 42}
        h = compute_state_hash(state, "sha256")
        assert isinstance(h, str)
        assert len(h) == 64  # sha256 hex is 64 chars

    def test_compute_sha512(self):
        state = {"key": "value"}
        h = compute_state_hash(state, "sha512")
        assert isinstance(h, str)
        assert len(h) == 128  # sha512 hex is 128 chars

    def test_deterministic(self):
        state = {"a": 1, "b": 2}
        h1 = compute_state_hash(state)
        h2 = compute_state_hash(state)
        assert h1 == h2

    def test_different_states_different_hashes(self):
        h1 = compute_state_hash({"a": 1})
        h2 = compute_state_hash({"a": 2})
        assert h1 != h2

    def test_unsupported_algorithm(self):
        with pytest.raises(ValueError, match="Unsupported hash algorithm"):
            compute_state_hash({}, "md5")


# ---------------------------------------------------------------------------
# Test: VerifierAttestationStore
# ---------------------------------------------------------------------------


class TestVerifierAttestationStore:
    def test_store_and_get(self, store: VerifierAttestationStore, sample_attestation: VerifierAttestation):
        stored = store.store(sample_attestation)
        assert stored.attestation_id == sample_attestation.attestation_id

        retrieved = store.get(sample_attestation.attestation_id)
        assert retrieved is not None
        assert retrieved.verifier_id == sample_attestation.verifier_id
        assert retrieved.object_ref == sample_attestation.object_ref
        assert retrieved.passed == sample_attestation.passed

    def test_get_not_found(self, store: VerifierAttestationStore):
        assert store.get("nonexistent") is None

    def test_require_found(self, store: VerifierAttestationStore, sample_attestation: VerifierAttestation):
        store.store(sample_attestation)
        retrieved = store.require(sample_attestation.attestation_id)
        assert retrieved is not None

    def test_require_not_found(self, store: VerifierAttestationStore):
        with pytest.raises(AttestationNotFoundError):
            store.require("nonexistent")

    def test_list_all(self, store: VerifierAttestationStore, sample_attestation: VerifierAttestation):
        store.store(sample_attestation)
        all_att = store.list()
        assert len(all_att) >= 1
        assert any(a.attestation_id == sample_attestation.attestation_id for a in all_att)

    def test_list_filter_by_verifier_id(self, store: VerifierAttestationStore):
        a1 = create_attestation("v1", "verifier-one", "ai://proof/p1", "hash1", True)
        a2 = create_attestation("v2", "verifier-two", "ai://proof/p2", "hash2", False)
        store.store(a1)
        store.store(a2)

        v1_results = store.list(verifier_id="v1")
        assert len(v1_results) == 1
        assert v1_results[0].attestation_id == a1.attestation_id

        v2_results = store.list(verifier_id="v2")
        assert len(v2_results) == 1
        assert v2_results[0].attestation_id == a2.attestation_id

    def test_list_filter_by_object_ref(self, store: VerifierAttestationStore):
        a1 = create_attestation("v1", "v1", "ai://proof/p1", "hash1", True)
        a2 = create_attestation("v2", "v2", "ai://proof/p2", "hash2", False)
        store.store(a1)
        store.store(a2)

        results = store.list(object_ref="ai://proof/p1")
        assert len(results) == 1
        assert results[0].attestation_id == a1.attestation_id

    def test_list_filter_by_passed(self, store: VerifierAttestationStore):
        a1 = create_attestation("v1", "v1", "ai://proof/p1", "hash1", True)
        a2 = create_attestation("v2", "v2", "ai://proof/p2", "hash2", False)
        store.store(a1)
        store.store(a2)

        passed_results = store.list(passed=True)
        assert len(passed_results) == 1
        assert passed_results[0].attestation_id == a1.attestation_id

        failed_results = store.list(passed=False)
        assert len(failed_results) == 1
        assert failed_results[0].attestation_id == a2.attestation_id

    def test_list_limit(self, store: VerifierAttestationStore):
        for i in range(5):
            a = create_attestation(f"v{i}", f"v{i}", "ai://proof/p", "hash", True)
            store.store(a)
        results = store.list(limit=3)
        assert len(results) == 3

    def test_count(self, store: VerifierAttestationStore):
        a1 = create_attestation("v1", "v1", "ai://proof/p1", "hash1", True)
        a2 = create_attestation("v2", "v2", "ai://proof/p2", "hash2", False)
        a3 = create_attestation("v1", "v1", "ai://proof/p3", "hash3", True)
        store.store(a1)
        store.store(a2)
        store.store(a3)

        assert store.count() == 3
        assert store.count(verifier_id="v1") == 2
        assert store.count(verifier_id="v2") == 1
        assert store.count(passed=True) == 2
        assert store.count(passed=False) == 1
        assert store.count(object_ref="ai://proof/p1") == 1

    def test_delete(self, store: VerifierAttestationStore, sample_attestation: VerifierAttestation):
        store.store(sample_attestation)
        assert store.get(sample_attestation.attestation_id) is not None

        deleted = store.delete(sample_attestation.attestation_id)
        assert deleted is True
        assert store.get(sample_attestation.attestation_id) is None

    def test_delete_not_found(self, store: VerifierAttestationStore):
        deleted = store.delete("nonexistent")
        assert deleted is False

    def test_store_invalid_object_ref(self, store: VerifierAttestationStore):
        att = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="invalid",
            state_hash="abc",
            passed=True,
        )
        with pytest.raises(InvalidAttestationError, match="object_ref"):
            store.store(att)

    def test_store_empty_verifier_id(self, store: VerifierAttestationStore):
        att = VerifierAttestation(
            verifier_id="",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc",
            passed=True,
        )
        with pytest.raises(InvalidAttestationError, match="verifier_id"):
            store.store(att)

    def test_store_empty_state_hash(self, store: VerifierAttestationStore):
        att = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="",
            passed=True,
        )
        with pytest.raises(InvalidAttestationError, match="state_hash"):
            store.store(att)

    def test_store_and_verify_signature(self, store: VerifierAttestationStore, secret: bytes):
        att = create_attestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc123",
            passed=True,
            secret=secret,
        )
        store.store(att)
        retrieved = store.get(att.attestation_id)
        assert retrieved is not None
        assert verify_attestation(retrieved, secret) is True

    def test_store_and_verify_tampered(self, store: VerifierAttestationStore, secret: bytes):
        att = create_attestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc123",
            passed=True,
            secret=secret,
        )
        store.store(att)
        # Tamper with the stored data directly
        cursor = store._conn.cursor()
        cursor.execute(
            "UPDATE verifier_attestations SET passed = 0 WHERE attestation_id = ?",
            (att.attestation_id,),
        )
        store._conn.commit()
        retrieved = store.get(att.attestation_id)
        assert retrieved is not None
        assert retrieved.passed is False
        # Signature should no longer match
        assert verify_attestation(retrieved, secret) is False

    def test_persistence_on_disk(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        try:
            store = VerifierAttestationStore(db_path)
            att = create_attestation("v1", "test", "ai://proof/p1", "hash1", True)
            store.store(att)
            store.close()

            # Reopen and verify
            store2 = VerifierAttestationStore(db_path)
            retrieved = store2.get(att.attestation_id)
            assert retrieved is not None
            assert retrieved.verifier_id == "v1"
            store2.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)


# ---------------------------------------------------------------------------
# Test: edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_attestation_with_minimal_fields(self):
        att = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc",
            passed=True,
        )
        assert att.attestation_id != ""
        assert att.created_at != ""
        assert att.confidence == 0.0
        assert att.evidence == {}
        assert att.metadata == {}

    def test_attestation_with_max_confidence(self):
        att = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc",
            passed=True,
            confidence=1.0,
        )
        assert att.confidence == 1.0

    def test_attestation_with_zero_confidence(self):
        att = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc",
            passed=False,
            confidence=0.0,
        )
        assert att.confidence == 0.0

    def test_attestation_with_nested_evidence(self):
        evidence = {
            "results": [{"id": 1, "status": "ok"}, {"id": 2, "status": "fail"}],
            "summary": {"passed": 1, "failed": 1},
        }
        att = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc",
            passed=True,
            evidence=evidence,
        )
        assert att.evidence["results"][0]["id"] == 1
        assert att.evidence["summary"]["passed"] == 1

    def test_attestation_with_metadata(self):
        metadata = {
            "intent_id": "intent-001",
            "branch_id": "branch-001",
            "run_id": "run-001",
        }
        att = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc",
            passed=True,
            metadata=metadata,
        )
        assert att.metadata["intent_id"] == "intent-001"

    def test_store_multiple_attestations_same_verifier(self, store: VerifierAttestationStore):
        for i in range(3):
            att = create_attestation(
                "v1", "test", f"ai://proof/p{i}", f"hash{i}", True
            )
            store.store(att)
        results = store.list(verifier_id="v1")
        assert len(results) == 3

    def test_store_multiple_attestations_same_object_ref(self, store: VerifierAttestationStore):
        for i in range(3):
            att = create_attestation(
                f"v{i}", f"test-{i}", "ai://proof/p1", f"hash{i}", i % 2 == 0
            )
            store.store(att)
        results = store.list(object_ref="ai://proof/p1")
        assert len(results) == 3

    def test_signature_determinism(self, secret: bytes):
        att1 = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc",
            passed=True,
        )
        att2 = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc",
            passed=True,
        )
        sign_attestation(att1, secret)
        sign_attestation(att2, secret)
        assert att1.signature == att2.signature

    def test_signature_changes_with_data(self, secret: bytes):
        att1 = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="abc",
            passed=True,
        )
        att2 = VerifierAttestation(
            verifier_id="v1",
            verifier_name="test",
            object_ref="ai://proof/test",
            state_hash="def",  # different hash
            passed=True,
        )
        sign_attestation(att1, secret)
        sign_attestation(att2, secret)
        assert att1.signature != att2.signature
