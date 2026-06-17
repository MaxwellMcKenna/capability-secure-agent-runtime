"""
Tests for reproducibility_metadata module.
"""

import json
import pytest
from agent_environment_lab.ai_native.reproducibility_metadata import (
    # dataclasses
    EnvironmentMetadata,
    DependencyMetadata,
    ReproducibilityMetadata,
    # functions
    compute_content_hash,
    update_content_hash,
    sign_record,
    verify_record,
    create_basic_record,
    # store
    ReproducibilityMetadataStore,
    # exceptions
    InvalidStatusError,
    InvalidStateTransitionError,
    AuthorityRequiredError,
    RecordNotFoundError,
    VerificationError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_record() -> ReproducibilityMetadata:
    return create_basic_record(
        command=["python", "-c", "print('hello')"],
        input_hash="abc123",
        seed=42,
        version="0.1.0",
    )


@pytest.fixture
def store() -> ReproducibilityMetadataStore:
    s = ReproducibilityMetadataStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def secret() -> bytes:
    return b"test-secret-key"


# ---------------------------------------------------------------------------
# Content hash tests
# ---------------------------------------------------------------------------

def test_content_hash_deterministic(sample_record: ReproducibilityMetadata):
    h1 = compute_content_hash(sample_record)
    h2 = compute_content_hash(sample_record)
    assert h1 == h2
    assert len(h1) == 64  # SHA-256 hex length


def test_content_hash_changes_with_input(sample_record: ReproducibilityMetadata):
    h1 = compute_content_hash(sample_record)
    sample_record.input_hash = "different"
    sample_record.content_hash = ""  # reset
    h2 = compute_content_hash(sample_record)
    assert h1 != h2


# ---------------------------------------------------------------------------
# Sign & verify
# ---------------------------------------------------------------------------

def test_sign_and_verify(sample_record: ReproducibilityMetadata, secret: bytes):
    sign_record(sample_record, secret)
    assert sample_record.signature != ""
    assert verify_record(sample_record, secret, raise_on_invalid=False) is True


def test_verify_wrong_secret(sample_record: ReproducibilityMetadata, secret: bytes):
    sign_record(sample_record, secret)
    wrong_secret = b"wrong"
    assert verify_record(sample_record, wrong_secret, raise_on_invalid=False) is False


def test_verify_raises_on_invalid(sample_record: ReproducibilityMetadata, secret: bytes):
    sign_record(sample_record, secret)
    wrong_secret = b"wrong"
    with pytest.raises(VerificationError, match="Signature verification failed"):
        verify_record(sample_record, wrong_secret, raise_on_invalid=True)


def test_verify_no_signature_raises(secret: bytes):
    record = create_basic_record(command=["echo"], input_hash="hash")
    assert record.signature == ""
    with pytest.raises(VerificationError, match="no signature"):
        verify_record(record, secret, raise_on_invalid=True)
    # But with raise_on_invalid=False returns False
    assert verify_record(record, secret, raise_on_invalid=False) is False


# ---------------------------------------------------------------------------
# Store CRUD
# ---------------------------------------------------------------------------

def test_store_create_and_get(store: ReproducibilityMetadataStore, sample_record: ReproducibilityMetadata):
    store.create(sample_record)
    retrieved = store.get(sample_record.record_id)
    assert retrieved is not None
    assert retrieved.record_id == sample_record.record_id
    assert retrieved.command == sample_record.command


def test_store_list(store: ReproducibilityMetadataStore):
    r1 = create_basic_record(command=["cmd1"], input_hash="hash1")
    r2 = create_basic_record(command=["cmd2"], input_hash="hash2")
    store.create(r1)
    store.create(r2)
    records = store.list()
    assert len(records) == 2


def test_store_list_filter_by_status(store: ReproducibilityMetadataStore):
    r1 = create_basic_record(command=["cmd1"], input_hash="hash1")
    store.create(r1)
    store.finalize(r1.record_id, authority_token="token1")
    r2 = create_basic_record(command=["cmd2"], input_hash="hash2")
    store.create(r2)  # stays drafted
    drafted = store.list(status="drafted")
    finalized = store.list(status="finalized")
    assert len(drafted) == 1
    assert len(finalized) == 1


# ---------------------------------------------------------------------------
# State transitions & authority
# ---------------------------------------------------------------------------

def test_finalize_requires_authority(store: ReproducibilityMetadataStore, sample_record: ReproducibilityMetadata):
    store.create(sample_record)
    with pytest.raises(AuthorityRequiredError):
        store.finalize(sample_record.record_id, authority_token=None)  # type: ignore
    # With token it works
    store.finalize(sample_record.record_id, authority_token="token")
    assert store.get(sample_record.record_id).status == "finalized"


def test_verify_status_requires_authority(store: ReproducibilityMetadataStore, sample_record: ReproducibilityMetadata):
    store.create(sample_record)
    store.finalize(sample_record.record_id, authority_token="token")
    with pytest.raises(AuthorityRequiredError):
        store.verify_status(sample_record.record_id, authority_token=None)  # type: ignore
    store.verify_status(sample_record.record_id, authority_token="token")
    assert store.get(sample_record.record_id).status == "verified"


def test_revoke_requires_authority(store: ReproducibilityMetadataStore, sample_record: ReproducibilityMetadata):
    store.create(sample_record)
    with pytest.raises(AuthorityRequiredError):
        store.revoke(sample_record.record_id, authority_token=None)  # type: ignore
    store.revoke(sample_record.record_id, authority_token="token")
    assert store.get(sample_record.record_id).status == "revoked"


def test_invalid_transitions(store: ReproducibilityMetadataStore, sample_record: ReproducibilityMetadata):
    store.create(sample_record)
    # can't go from drafted → verified directly
    with pytest.raises(InvalidStateTransitionError):
        store.verify_status(sample_record.record_id, authority_token="token")
    # can't finalize an already finalized record
    store.finalize(sample_record.record_id, authority_token="token")
    with pytest.raises(InvalidStateTransitionError):
        store.finalize(sample_record.record_id, authority_token="token")


def test_sign_requires_authority_and_finalized(store: ReproducibilityMetadataStore, sample_record: ReproducibilityMetadata, secret: bytes):
    store.create(sample_record)
    with pytest.raises(AuthorityRequiredError):
        store.sign(sample_record.record_id, secret, authority_token="")
    with pytest.raises(InvalidStateTransitionError):
        store.sign(sample_record.record_id, secret, authority_token="token")
    store.finalize(sample_record.record_id, authority_token="token")
    store.sign(sample_record.record_id, secret, authority_token="token")
    assert store.get(sample_record.record_id).signature != ""


def test_delete_requires_revoked_and_authority(store: ReproducibilityMetadataStore, sample_record: ReproducibilityMetadata):
    store.create(sample_record)
    with pytest.raises(InvalidStateTransitionError):
        store.delete(sample_record.record_id, authority_token="token")
    store.revoke(sample_record.record_id, authority_token="token")
    with pytest.raises(AuthorityRequiredError):
        store.delete(sample_record.record_id, authority_token=None)  # type: ignore
    assert store.delete(sample_record.record_id, authority_token="token") is True
    assert store.get(sample_record.record_id) is None


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_record_not_found_raises(store: ReproducibilityMetadataStore):
    with pytest.raises(RecordNotFoundError):
        store.require("nonexistent")


def test_create_basic_record_populates_hashes(sample_record: ReproducibilityMetadata):
    assert sample_record.content_hash != ""
    # env_vars_hash should also be set
    assert sample_record.environment.env_vars_hash != ""


def test_serialization_roundtrip(sample_record: ReproducibilityMetadata):
    d = {
        "record_id": sample_record.record_id,
        "environment": sample_record.environment.__dict__,
        "command": sample_record.command,
        "dependencies": sample_record.dependencies.__dict__,
        "input_hash": sample_record.input_hash,
        "seed": sample_record.seed,
        "timestamp": sample_record.timestamp,
        "version": sample_record.version,
        "content_hash": sample_record.content_hash,
        "signature": "",
        "status": "drafted",
        "proof_ref": "",
        "metadata": {},
    }
    # reconstruct via dataclass
    rec2 = ReproducibilityMetadata(
        record_id=d["record_id"],
        environment=EnvironmentMetadata(**d["environment"]),
        command=d["command"],
        dependencies=DependencyMetadata(packages=d["dependencies"]["packages"]),
        input_hash=d["input_hash"],
        seed=d["seed"],
        timestamp=d["timestamp"],
        version=d["version"],
        content_hash="",
    )
    # missing content_hash, compute
    h1 = compute_content_hash(sample_record)
    h2 = compute_content_hash(rec2)
    assert h1 == h2
