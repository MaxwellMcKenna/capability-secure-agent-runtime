"""
Tests for proof_cache_with_invalidation module.

Covers:
- Successful caching, retrieval, and round-trip serialisation
- Invalidation by inputs (hash mismatch)
- Invalidation by verifier id, policy hash, environment hash, dependency hash
- Authorization failures for mutation operations
- TTL-based expiry
- Edge cases: empty inputs, missing authority, invalid states
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.proof_cache_with_invalidation import (
    AuthorizationError,
    CacheAlreadyExistsError,
    CacheEntryState,
    ProofCache,
    ProofCacheEntry,
    ProofInputs,
    ProofCacheError,
    InvalidCacheStateError,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_inputs(**overrides: Any) -> ProofInputs:
    defaults = dict(
        claim="test claim",
        evidence={"a": 1},
        verifier_ids=["v1", "v2"],
        verifier_versions={"v1": "1.0", "v2": "2.0"},
        policy_hash="policy_abc",
        environment_hash="env_xyz",
        dependency_hashes={"libA": "hashA", "libB": "hashB"},
        metadata={"source": "unit_test"},
    )
    defaults.update(overrides)
    return ProofInputs(**defaults)


def _build_proof(claim: str = "test claim") -> Proof:
    return Proof(claim=claim, state=ProofState.PASSED.value, confidence=0.95)


def _roundtrip_entry(entry: ProofCacheEntry) -> ProofCacheEntry:
    return ProofCacheEntry.from_dict(entry.to_dict())


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_cache_creation():
    cache = ProofCache()
    assert cache._ttl_seconds is None
    cache.close()


def test_cache_creation_with_token():
    cache = ProofCache(authority_token="secret")
    assert cache is not None
    cache.close()


def test_proof_inputs_hash_deterministic():
    a = _build_inputs()
    b = _build_inputs()
    assert a.input_hash() == b.input_hash()
    # ordering should not affect hash
    c = _build_inputs(
        verifier_ids=["v2", "v1"],
        dependency_hashes={"libB": "hashB", "libA": "hashA"},
    )
    assert a.input_hash() == c.input_hash()


def test_proof_inputs_hash_differs_on_change():
    a = _build_inputs()
    b = _build_inputs(claim="different")
    assert a.input_hash() != b.input_hash()


# ---------------------------------------------------------------------------
# Put / Get
# ---------------------------------------------------------------------------

def test_put_and_get(cache_fresh: ProofCache):
    inputs = _build_inputs()
    proof = _build_proof()
    entry = cache_fresh.put(inputs, proof)
    assert entry.state == CacheEntryState.VALID.value

    retrieved = cache_fresh.get(inputs)
    assert retrieved is not None
    assert retrieved.claim == "test claim"
    assert retrieved.state == ProofState.PASSED.value
    assert retrieved.confidence == 0.95


def test_get_miss(cache_fresh: ProofCache):
    inputs = _build_inputs()
    assert cache_fresh.get(inputs) is None


def test_duplicate_put_raises(cache_fresh: ProofCache):
    inputs = _build_inputs()
    proof = _build_proof()
    cache_fresh.put(inputs, proof)
    with pytest.raises(CacheAlreadyExistsError):
        cache_fresh.put(inputs, proof)


def test_put_after_invalidation_succeeds(cache_fresh: ProofCache):
    inputs = _build_inputs()
    proof = _build_proof()
    entry = cache_fresh.put(inputs, proof)
    cache_fresh.invalidate(entry.entry_id)
    # new put with same inputs should succeed (old entry invalidated)
    entry2 = cache_fresh.put(inputs, _build_proof(claim="new"))
    assert entry2.entry_id != entry.entry_id
    retrieved = cache_fresh.get(inputs)
    assert retrieved is not None
    assert retrieved.claim == "new"


# ---------------------------------------------------------------------------
# Invalidation & state transitions
# ---------------------------------------------------------------------------

def test_invalidate_single_entry(cache_fresh: ProofCache):
    inputs = _build_inputs()
    proof = _build_proof()
    entry = cache_fresh.put(inputs, proof)
    assert cache_fresh.invalidate(entry.entry_id) is True
    assert cache_fresh.get(inputs) is None


def test_invalidate_nonexistent(cache_fresh: ProofCache):
    assert cache_fresh.invalidate("no-such-id") is False


def test_invalidate_by_verifier(cache_fresh: ProofCache):
    i1 = _build_inputs(verifier_ids=["v1"])
    i2 = _build_inputs(verifier_ids=["v2"])
    proof = _build_proof()
    cache_fresh.put(i1, proof)
    cache_fresh.put(i2, proof)

    count = cache_fresh.invalidate_by_verifier("v1")
    assert count == 1
    assert cache_fresh.get(i1) is None
    assert cache_fresh.get(i2) is not None


def test_invalidate_by_policy_hash(cache_fresh: ProofCache):
    i1 = _build_inputs(policy_hash="old")
    i2 = _build_inputs(policy_hash="new")
    proof = _build_proof()
    cache_fresh.put(i1, proof)
    cache_fresh.put(i2, proof)

    # Current policy hash is "new" -> invalidates entries whose policy_hash != "new"
    count = cache_fresh.invalidate_by_policy_hash("new")
    assert count == 1
    assert cache_fresh.get(i1) is None
    assert cache_fresh.get(i2) is not None


def test_invalidate_by_environment_hash(cache_fresh: ProofCache):
    i1 = _build_inputs(environment_hash="old_env")
    i2 = _build_inputs(environment_hash="new_env")
    proof = _build_proof()
    cache_fresh.put(i1, proof)
    cache_fresh.put(i2, proof)

    count = cache_fresh.invalidate_by_environment_hash("new_env")
    assert count == 1
    assert cache_fresh.get(i1) is None
    assert cache_fresh.get(i2) is not None


def test_invalidate_by_dependency(cache_fresh: ProofCache):
    i1 = _build_inputs(dependency_hashes={"libA": "v1"})
    i2 = _build_inputs(dependency_hashes={"libA": "v2"})
    proof = _build_proof()
    cache_fresh.put(i1, proof)
    cache_fresh.put(i2, proof)

    count = cache_fresh.invalidate_by_dependency("libA", "v2")
    assert count == 1
    assert cache_fresh.get(i1) is None
    assert cache_fresh.get(i2) is not None


# ---------------------------------------------------------------------------
# TTL expiry
# ---------------------------------------------------------------------------

def test_ttl_expiry(tmp_path: Path):
    cache = ProofCache(db_path=tmp_path / "cache.db", ttl_seconds=0.01)
    inputs = _build_inputs()
    proof = _build_proof()
    cache.put(inputs, proof)
    time.sleep(0.02)
    assert cache.get(inputs) is None
    cache.close()


# ---------------------------------------------------------------------------
# Authorization
# ---------------------------------------------------------------------------

def test_authorization_token_required_for_put():
    cache = ProofCache(authority_token="secret")
    inputs = _build_inputs()
    proof = _build_proof()
    with pytest.raises(AuthorizationError):
        cache.put(inputs, proof, authority="wrong")
    # with correct token it works
    cache.put(inputs, proof, authority="secret")
    cache.close()


def test_authorization_token_required_for_invalidate():
    cache = ProofCache(authority_token="secret")
    inputs = _build_inputs()
    proof = _build_proof()
    entry = cache.put(inputs, proof, authority="secret")
    with pytest.raises(AuthorizationError):
        cache.invalidate(entry.entry_id, authority="wrong")
    assert cache.invalidate(entry.entry_id, authority="secret") is True
    cache.close()


def test_authorization_token_required_for_clear():
    cache = ProofCache(authority_token="secret")
    with pytest.raises(AuthorizationError):
        cache.clear(authority="wrong")
    assert cache.clear(authority="secret") == 0
    cache.close()


def test_get_does_not_require_authority(cache_fresh: ProofCache):
    inputs = _build_inputs()
    # no token configured, so get works without auth
    cache_fresh.put(inputs, _build_proof())
    assert cache_fresh.get(inputs) is not None


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

def test_proof_inputs_roundtrip():
    original = _build_inputs()
    data = original.to_dict()
    restored = ProofInputs.from_dict(data)
    assert restored == original
    assert restored.input_hash() == original.input_hash()


def test_cache_entry_roundtrip():
    inputs = _build_inputs()
    proof = _build_proof()
    entry = ProofCacheEntry(
        input_hash=inputs.input_hash(),
        inputs=inputs,
        result=proof.to_dict(),
    )
    restored = _roundtrip_entry(entry)
    assert restored.entry_id == entry.entry_id
    assert restored.input_hash == entry.input_hash
    assert restored.inputs == entry.inputs
    assert restored.result == entry.result


def test_cache_entry_state_transition_validation():
    entry = ProofCacheEntry(state=CacheEntryState.VALID.value)
    # Cannot transition EXPIRED -> VALID (not allowed)
    from agent_environment_lab.ai_native.proof_cache_with_invalidation import _validate_transition
    with pytest.raises(InvalidCacheStateError):
        _validate_transition(CacheEntryState.EXPIRED, CacheEntryState.VALID)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_empty_inputs():
    empty = ProofInputs()
    assert empty.input_hash() is not None
    cache = ProofCache()
    proof = Proof(claim="")
    cache.put(empty, proof)
    retrieved = cache.get(empty)
    assert retrieved is not None
    assert retrieved.claim == ""
    cache.close()


def test_cache_clear(cache_fresh: ProofCache):
    cache_fresh.put(_build_inputs(), _build_proof())
    cache_fresh.put(_build_inputs(claim="other"), _build_proof("other"))
    assert cache_fresh.clear() == 2
    assert cache_fresh.get(_build_inputs()) is None


def test_state_string_values():
    assert CacheEntryState.VALID.value == "valid"
    assert CacheEntryState.INVALIDATED.value == "invalidated"
    assert CacheEntryState.EXPIRED.value == "expired"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def cache_fresh() -> ProofCache:
    cache = ProofCache()
    yield cache
    cache.close()
