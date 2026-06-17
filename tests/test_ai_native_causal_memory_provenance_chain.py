"""Tests for causal memory provenance chain."""

import pytest
from datetime import datetime, timezone, timedelta
from agent_environment_lab.ai_native.causal_memory_provenance_chain import (
    CausalMemoryProvenanceChain,
    ProvenanceChainError,
    MissingFieldError,
    InvalidFieldError,
    create_provenance_chain,
)


# helpers
def future_iso(seconds=3600):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()

def past_iso(seconds=-3600):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


VALID_SOURCE_EVENTS = ["evt-001", "evt-002"]
VALID_POLICIES = ["ai://policy/p1"]


def test_create_valid_chain():
    chain = create_provenance_chain(
        memory_record_id="mem-1",
        source_event_ids=VALID_SOURCE_EVENTS,
        trust_domain="auth-1",
        actor="alice",
        confidence=0.9,
        expiry=future_iso(),
        policy_refs=VALID_POLICIES,
    )
    assert chain.memory_record_id == "mem-1"
    assert chain.source_event_ids == ("evt-001", "evt-002")
    assert chain.trust_domain == "auth-1"
    assert chain.actor == "alice"
    assert chain.confidence == 0.9
    assert len(chain.policy_refs) == 1
    assert not chain.is_expired()


def test_chain_expiry():
    chain = create_provenance_chain(
        memory_record_id="mem-1",
        source_event_ids=VALID_SOURCE_EVENTS,
        trust_domain="auth-1",
        actor="alice",
        confidence=0.9,
        expiry=past_iso(),
        policy_refs=VALID_POLICIES,
    )
    assert chain.is_expired()


def test_missing_source_events():
    with pytest.raises(MissingFieldError, match="source_event_ids"):
        create_provenance_chain(
            memory_record_id="mem-1",
            source_event_ids=[],
            trust_domain="auth-1",
            actor="alice",
            confidence=0.9,
            expiry=future_iso(),
            policy_refs=VALID_POLICIES,
        )


def test_missing_trust_domain():
    with pytest.raises(MissingFieldError, match="trust_domain"):
        create_provenance_chain(
            memory_record_id="mem-1",
            source_event_ids=VALID_SOURCE_EVENTS,
            trust_domain="",
            actor="alice",
            confidence=0.9,
            expiry=future_iso(),
            policy_refs=VALID_POLICIES,
        )


def test_missing_actor():
    with pytest.raises(MissingFieldError, match="actor"):
        create_provenance_chain(
            memory_record_id="mem-1",
            source_event_ids=VALID_SOURCE_EVENTS,
            trust_domain="auth-1",
            actor="",
            confidence=0.9,
            expiry=future_iso(),
            policy_refs=VALID_POLICIES,
        )


def test_invalid_confidence_low():
    with pytest.raises(InvalidFieldError, match="confidence"):
        create_provenance_chain(
            memory_record_id="mem-1",
            source_event_ids=VALID_SOURCE_EVENTS,
            trust_domain="auth-1",
            actor="alice",
            confidence=-0.1,
            expiry=future_iso(),
            policy_refs=VALID_POLICIES,
        )


def test_invalid_confidence_high():
    with pytest.raises(InvalidFieldError, match="confidence"):
        create_provenance_chain(
            memory_record_id="mem-1",
            source_event_ids=VALID_SOURCE_EVENTS,
            trust_domain="auth-1",
            actor="alice",
            confidence=1.5,
            expiry=future_iso(),
            policy_refs=VALID_POLICIES,
        )


def test_invalid_expiry_format():
    with pytest.raises(InvalidFieldError, match="expiry"):
        create_provenance_chain(
            memory_record_id="mem-1",
            source_event_ids=VALID_SOURCE_EVENTS,
            trust_domain="auth-1",
            actor="alice",
            confidence=0.9,
            expiry="not-a-timestamp",
            policy_refs=VALID_POLICIES,
        )


def test_missing_policy_refs():
    with pytest.raises(MissingFieldError, match="policy_refs"):
        create_provenance_chain(
            memory_record_id="mem-1",
            source_event_ids=VALID_SOURCE_EVENTS,
            trust_domain="auth-1",
            actor="alice",
            confidence=0.9,
            expiry=future_iso(),
            policy_refs=[],
        )


def test_source_event_ids_non_string():
    with pytest.raises(InvalidFieldError, match="source_event_ids"):
        create_provenance_chain(
            memory_record_id="mem-1",
            source_event_ids=["evt-001", ""],
            trust_domain="auth-1",
            actor="alice",
            confidence=0.9,
            expiry=future_iso(),
            policy_refs=VALID_POLICIES,
        )


def test_policy_refs_non_string():
    with pytest.raises(InvalidFieldError, match="policy_refs"):
        create_provenance_chain(
            memory_record_id="mem-1",
            source_event_ids=VALID_SOURCE_EVENTS,
            trust_domain="auth-1",
            actor="alice",
            confidence=0.9,
            expiry=future_iso(),
            policy_refs=["ai://policy/p1", ""],
        )


def test_serialization_roundtrip():
    chain = create_provenance_chain(
        memory_record_id="mem-1",
        source_event_ids=VALID_SOURCE_EVENTS,
        trust_domain="auth-1",
        actor="alice",
        confidence=0.9,
        expiry=future_iso(),
        policy_refs=VALID_POLICIES,
    )
    d = chain.to_dict()
    restored = CausalMemoryProvenanceChain.from_dict(d)
    assert restored == chain


def test_serialization_preserves_tuple():
    chain = create_provenance_chain(
        memory_record_id="mem-1",
        source_event_ids=["e1"],
        trust_domain="auth-1",
        actor="alice",
        confidence=1.0,
        expiry=future_iso(),
        policy_refs=["p1"],
    )
    d = chain.to_dict()
    assert isinstance(d["source_event_ids"], list)
    restored = CausalMemoryProvenanceChain.from_dict(d)
    assert restored.source_event_ids == ("e1",)


def test_is_expired_with_timezone():
    exp = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    chain = create_provenance_chain(
        memory_record_id="mem-1",
        source_event_ids=["e1"],
        trust_domain="auth-1",
        actor="alice",
        confidence=0.5,
        expiry=exp,
        policy_refs=["p1"],
    )
    assert chain.is_expired()


def test_custom_id():
    chain = create_provenance_chain(
        memory_record_id="mem-1",
        source_event_ids=["e1"],
        trust_domain="auth-1",
        actor="alice",
        confidence=0.5,
        expiry=future_iso(),
        policy_refs=["p1"],
        chain_id="custom-chain-id",
        created_at="2025-01-01T00:00:00+00:00",
    )
    assert chain.chain_id == "custom-chain-id"
    assert chain.created_at == "2025-01-01T00:00:00+00:00"


def test_missing_memory_record_id():
    with pytest.raises(MissingFieldError, match="memory_record_id"):
        CausalMemoryProvenanceChain(
            chain_id="c1",
            memory_record_id="",
            source_event_ids=("e1",),
            trust_domain="auth-1",
            actor="alice",
            confidence=0.5,
            expiry=future_iso(),
            policy_refs=("p1",),
        )


def test_naive_expiry():
    chain = create_provenance_chain(
        memory_record_id="mem-1",
        source_event_ids=["e1"],
        trust_domain="auth-1",
        actor="alice",
        confidence=0.9,
        expiry="2025-06-15T12:00:00",
        policy_refs=["p1"],
    )
    assert not chain.is_expired()
