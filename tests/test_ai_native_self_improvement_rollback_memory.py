"""Tests for SelfImprovementRollbackMemory."""

import pytest

from agent_environment_lab.ai_native.self_improvement_rollback_memory import (
    SelfImprovementRollbackMemory,
    RollbackMemoryEntry,
    RollbackMemoryState,
    AuthorizationError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store() -> SelfImprovementRollbackMemory:
    return SelfImprovementRollbackMemory()


# ---------------------------------------------------------------------------
# Success and denial / failure
# ---------------------------------------------------------------------------

def test_record_and_retry_gate(store: SelfImprovementRollbackMemory) -> None:
    """Recording a failure should block future attempts with insufficient evidence,
    but allow them once the evidence score meets the recorded threshold."""
    target_id = "instrument:alpha"
    target_type = "instrument_promotion"
    evidence_score = 0.3
    required_score = 0.7

    store.record_failure(
        target_id=target_id,
        target_type=target_type,
        reason="benchmark regression",
        evidence={"benchmark_score": 0.3},
        evidence_score=evidence_score,
        required_score_for_retry=required_score,
        authority_ref="ai://principal/admin",
    )

    # Too weak
    assert store.can_retry(target_id, target_type, 0.5) is False
    # Exactly at threshold – allowed
    assert store.can_retry(target_id, target_type, 0.7) is True
    # Stronger – allowed
    assert store.can_retry(target_id, target_type, 0.9) is True


def test_no_history_always_allows_retry(store: SelfImprovementRollbackMemory) -> None:
    """Without any recorded failure, can_retry should always return True."""
    assert store.can_retry("unknown", "hypothesis", 0.0) is True


def test_record_without_authority_raises(store: SelfImprovementRollbackMemory) -> None:
    """Recording a failure without an authority_ref must raise AuthorizationError."""
    with pytest.raises(AuthorizationError, match="authority_ref"):
        store.record_failure(
            target_id="x",
            target_type="memory_write",
            reason="test",
            evidence={},
            evidence_score=0.5,
            required_score_for_retry=0.6,
            authority_ref="",  # empty
        )


def test_high_bar_without_proof_raises(store: SelfImprovementRollbackMemory) -> None:
    """When the required_score_for_retry exceeds 1.0, a proof or capability ref is required."""
    with pytest.raises(AuthorizationError, match="proof_ref or capability_ref"):
        store.record_failure(
            target_id="y",
            target_type="instrument_promotion",
            reason="test",
            evidence={},
            evidence_score=0.2,
            required_score_for_retry=1.5,
            authority_ref="ai://principal/admin",
            # proof_ref and capability_ref left empty
        )


def test_supersede_lifts_restriction(store: SelfImprovementRollbackMemory) -> None:
    """After an active rollback entry is superseded, the gate should open again."""
    target_id = "instrument:beta"
    target_type = "instrument_promotion"

    store.record_failure(
        target_id=target_id,
        target_type=target_type,
        reason="flaky",
        evidence={},
        evidence_score=0.4,
        required_score_for_retry=0.9,
        authority_ref="ai://principal/admin",
    )

    # Even a perfect score is blocked while the entry is active
    assert store.can_retry(target_id, target_type, 1.0) is False

    entries = store.get_entries(target_id, target_type)
    assert len(entries) == 1
    entry_id = entries[0].entry_id

    store.supersede(entry_id, authority_ref="ai://principal/admin")
    # Now any score passes because no active gate remains
    assert store.can_retry(target_id, target_type, 0.0) is True


def test_expire_removes_restriction(store: SelfImprovementRollbackMemory) -> None:
    """Expiring an active entry should also open the gate."""
    target_id = "hypothesis:42"
    target_type = "hypothesis"

    store.record_failure(
        target_id=target_id,
        target_type=target_type,
        reason="contradicted",
        evidence={},
        evidence_score=0.2,
        required_score_for_retry=0.5,
        authority_ref="ai://principal/admin",
    )

    assert store.can_retry(target_id, target_type, 0.9) is False

    entries = store.get_entries(target_id, target_type)
    entry_id = entries[0].entry_id
    store.expire(entry_id)

    assert store.can_retry(target_id, target_type, 0.0) is True


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def test_roundtrip(store: SelfImprovementRollbackMemory) -> None:
    """The store should serialise and deserialise without loss of behaviour."""
    store.record_failure(
        target_id="i:v1",
        target_type="instrument_promotion",
        reason="performance",
        evidence={"metrics": {"latency": 500}},
        evidence_score=0.6,
        required_score_for_retry=0.85,
        authority_ref="ai://agent/peer1",
        proof_ref="ai://proof/abc",
    )

    data = store.to_dict()
    restored = SelfImprovementRollbackMemory.from_dict(data)

    # Verify the same gate applies
    assert restored.can_retry("i:v1", "instrument_promotion", 0.8) is False
    assert restored.can_retry("i:v1", "instrument_promotion", 0.85) is True

    # Check entry details
    entries = restored.get_entries("i:v1", "instrument_promotion")
    assert len(entries) == 1
    assert entries[0].required_score_for_retry == 0.85
    assert entries[0].evidence_at_time == {"metrics": {"latency": 500}}


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_multiple_rollbacks_for_same_target(store: SelfImprovementRollbackMemory) -> None:
    """When there are several rollbacks for the same target, the *most recent*
    active entry’s required_score must be used."""
    target_id = "instrument:gamma"
    target_type = "instrument_promotion"

    # First failure – lower bar
    store.record_failure(
        target_id=target_id,
        target_type=target_type,
        reason="first",
        evidence={},
        evidence_score=0.2,
        required_score_for_retry=0.5,
        authority_ref="ai://principal/admin",
    )
    # Second failure – higher bar
    store.record_failure(
        target_id=target_id,
        target_type=target_type,
        reason="second",
        evidence={},
        evidence_score=0.4,
        required_score_for_retry=0.9,
        authority_ref="ai://principal/admin",
    )

    # The gate should use 0.9
    assert store.can_retry(target_id, target_type, 0.85) is False
    assert store.can_retry(target_id, target_type, 0.9) is True

    # Supersede the second (most recent) entry
    entries = store.get_entries(target_id, target_type)
    second_entry = max(entries, key=lambda e: e.created_at)
    store.supersede(second_entry.entry_id, authority_ref="ai://principal/admin")

    # Now the first entry (0.5) is the most recent active one
    assert store.can_retry(target_id, target_type, 0.49) is False
    assert store.can_retry(target_id, target_type, 0.5) is True


def test_supersede_requires_authority(store: SelfImprovementRollbackMemory) -> None:
    """The supersede transition should fail without an authority_ref."""
    store.record_failure(
        target_id="a",
        target_type="memory_write",
        reason="test",
        evidence={},
        evidence_score=0.1,
        required_score_for_retry=0.5,
        authority_ref="ai://principal/admin",
    )
    entries = store.get_entries("a", "memory_write")
    entry_id = entries[0].entry_id

    with pytest.raises(AuthorizationError, match="authority_ref"):
        store.supersede(entry_id, authority_ref="")
