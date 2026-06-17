"""
Tests for memory routing index.

Covers: add entry, query by mission / object refs / proof graph / actor /
policy / domain / semantic tags, authority gating, state transitions,
serialization, and edge cases.
"""

from __future__ import annotations

import copy
import os
import tempfile

import pytest

from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.memory_routing_index import (
    AuthorityDeniedError,
    EntryNotFoundError,
    InvalidStateTransitionError,
    MemoryIndexEntry,
    MemoryIndexState,
    MemoryQueryFilter,
    MemoryRoutingIndex,
    MemoryRoutingQueryRequest,
    MemoryRoutingQueryResult,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def empty_index():
    return MemoryRoutingIndex()


@pytest.fixture
def ledger(tmp_path):
    db_path = str(tmp_path / "test_ledger.db")
    return CausalLedger(db_path)


@pytest.fixture
def index_with_ledger(ledger):
    return MemoryRoutingIndex(causal_ledger=ledger)


@pytest.fixture
def sample_entries(empty_index):
    idx = empty_index
    # Entry 1: same trust zone as actor "agent-a"/"zone-a"
    idx.add_entry(
        memory_id="ai://memory/1",
        mission="intent-1",
        object_refs=["ai://capsule/1", "ai://proof/1"],
        proof_graph_refs=["pg-node-1"],
        actor="agent-a",
        policy_refs=["policy-1"],
        domain="research",
        semantic_tags=["tag1", "tag2"],
        trust_zone="zone-a",
        actor_id="agent-a",
        authority_ref="zone-a",
    )
    # Entry 2: requires capability for cross-zone
    idx.add_entry(
        memory_id="ai://memory/2",
        mission="intent-2",
        object_refs=["ai://capsule/2"],
        proof_graph_refs=["pg-node-2"],
        actor="agent-b",
        policy_refs=["policy-2"],
        domain="engineering",
        semantic_tags=["tag2", "tag3"],
        trust_zone="zone-b",
        required_capability="cap-write",
        actor_id="admin",
        authority_ref="zone-b",
    )
    # Entry 3: active, different zone
    idx.add_entry(
        memory_id="ai://memory/3",
        mission="intent-1",
        object_refs=["ai://intent/1"],
        proof_graph_refs=["pg-node-3"],
        actor="agent-a",
        policy_refs=["policy-1", "policy-3"],
        domain="research",
        semantic_tags=["tag4"],
        trust_zone="zone-a",
        actor_id="agent-a",
        authority_ref="zone-a",
    )
    # Entry 4: deprecated (not active)
    entry4 = idx.add_entry(
        memory_id="ai://memory/4",
        mission="old-project",
        object_refs=[],
        proof_graph_refs=[],
        actor="agent-c",
        policy_refs=[],
        domain="legacy",
        semantic_tags=[],
        trust_zone="zone-a",
        actor_id="agent-a",
        authority_ref="zone-a",
    )
    idx.deactivate_entry(entry4.entry_id, actor_id="agent-a", authority_ref="zone-a")
    return idx


# ---------------------------------------------------------------------------
# Add entry
# ---------------------------------------------------------------------------


def test_add_entry_basic(empty_index):
    idx = empty_index
    entry = idx.add_entry(
        memory_id="ai://memory/10",
        mission="test",
        object_refs=["ai://capsule/10"],
        proof_graph_refs=[],
        actor="actor-1",
        policy_refs=["pol-1"],
        domain="dev",
        semantic_tags=["urgent"],
        trust_zone="zone-1",
        actor_id="actor-1",
        authority_ref="zone-1",
    )
    assert entry.state == MemoryIndexState.ACTIVE.value
    assert idx.get_entry(entry.entry_id) == entry
    assert len(idx.entries()) == 1


def test_add_entry_cross_zone_denied(empty_index):
    idx = empty_index
    with pytest.raises(AuthorityDeniedError):
        idx.add_entry(
            memory_id="ai://memory/11",
            mission="x",
            object_refs=[],
            proof_graph_refs=[],
            actor="a",
            policy_refs=[],
            domain="x",
            semantic_tags=[],
            trust_zone="zone-b",
            actor_id="a",
            authority_ref="zone-a",
            # no capability provided
        )


def test_add_entry_cross_zone_allowed_with_capability(empty_index):
    idx = empty_index
    entry = idx.add_entry(
        memory_id="ai://memory/12",
        mission="cross",
        object_refs=[],
        proof_graph_refs=[],
        actor="a",
        policy_refs=[],
        domain="x",
        semantic_tags=[],
        trust_zone="zone-b",
        required_capability="admCap",
        actor_id="admin",
        authority_ref="zone-a",
        capability={"capability_id": "admCap"},
    )
    assert entry.state == MemoryIndexState.ACTIVE.value
    assert entry.trust_zone == "zone-b"
    assert entry.required_capability == "admCap"


def test_add_entry_logs_event(index_with_ledger, tmp_path):
    idx = index_with_ledger
    idx.add_entry(
        memory_id="ai://memory/20",
        mission="log",
        object_refs=[],
        proof_graph_refs=[],
        actor="a",
        policy_refs=[],
        domain="dom",
        semantic_tags=[],
        trust_zone="z",
        actor_id="a",
        authority_ref="z",
    )
    events = idx._ledger.replay()
    assert any("memory_routing_index_add" in e.event_type for e in events)


# ---------------------------------------------------------------------------
# Query by filter dimensions
# ---------------------------------------------------------------------------


def _query(idx, **filter_kwargs):
    flt = MemoryQueryFilter(**filter_kwargs)
    req = MemoryRoutingQueryRequest(
        filter=flt,
        actor_id="agent-a",
        authority_ref="zone-a",
    )
    return idx.query(req)


def test_query_by_mission(sample_entries):
    result = _query(sample_entries, mission="intent-1")
    # Should match entries 1 and 3 (zone-a)
    assert len(result.matching_entries) == 2
    assert all(e.mission == "intent-1" for e in result.matching_entries)


def test_query_by_object_refs(sample_entries):
    result = _query(sample_entries, object_refs=["ai://capsule/1"])
    assert len(result.matching_entries) == 1
    assert result.matching_entries[0].memory_id == "ai://memory/1"


def test_query_by_proof_graph_refs(sample_entries):
    result = _query(sample_entries, proof_graph_refs=["pg-node-2"])
    # entry 2 is in zone-b and requires capability -> denied for zone-a
    assert len(result.matching_entries) == 0


def test_query_by_actor(sample_entries):
    result = _query(sample_entries, actor="agent-b")
    # entry 2 actor agent-b but zone-b => denied
    assert len(result.matching_entries) == 0


def test_query_by_policy_refs(sample_entries):
    result = _query(sample_entries, policy_refs=["policy-3"])
    # entry 3 has policy-3 in zone-a
    assert len(result.matching_entries) == 1
    assert result.matching_entries[0].memory_id == "ai://memory/3"


def test_query_by_domain(sample_entries):
    result = _query(sample_entries, domain="engineering")
    # entry 2 zone-b denied
    assert len(result.matching_entries) == 0


def test_query_by_semantic_tags(sample_entries):
    result = _query(sample_entries, semantic_tags=["tag2"])
    # entry 1 matches (zone-a)
    assert len(result.matching_entries) == 1


def test_query_multiple_filters(sample_entries):
    result = _query(
        sample_entries,
        mission="intent-1",
        domain="research",
        semantic_tags=["tag4"],
    )
    assert len(result.matching_entries) == 1
    assert result.matching_entries[0].memory_id == "ai://memory/3"


def test_query_no_matches(sample_entries):
    result = _query(sample_entries, domain="nonexistent")
    assert len(result.matching_entries) == 0
    assert "No" in result.reason


# ---------------------------------------------------------------------------
# Authority gating
# ---------------------------------------------------------------------------


def test_same_zone_allowed(sample_entries):
    req = MemoryRoutingQueryRequest(
        filter=MemoryQueryFilter(actor="agent-a"),
        actor_id="agent-a",
        authority_ref="zone-a",
    )
    result = sample_entries.query(req)
    assert len(result.matching_entries) == 2  # entries 1 and 3


def test_cross_zone_denied_without_capability(sample_entries):
    req = MemoryRoutingQueryRequest(
        filter=MemoryQueryFilter(domain="engineering"),
        actor_id="agent-a",
        authority_ref="zone-a",
    )
    result = sample_entries.query(req)
    assert len(result.matching_entries) == 0


def test_cross_zone_allowed_with_capability(sample_entries):
    req = MemoryRoutingQueryRequest(
        filter=MemoryQueryFilter(domain="engineering"),
        actor_id="agent-x",
        authority_ref="zone-x",
        capability={"capability_id": "cap-write"},
    )
    result = sample_entries.query(req)
    assert len(result.matching_entries) == 1
    assert result.matching_entries[0].memory_id == "ai://memory/2"


def test_cross_zone_wrong_capability_denied(sample_entries):
    req = MemoryRoutingQueryRequest(
        filter=MemoryQueryFilter(domain="engineering"),
        actor_id="agent-x",
        authority_ref="zone-x",
        capability={"capability_id": "wrong"},
    )
    result = sample_entries.query(req)
    assert len(result.matching_entries) == 0


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------


def test_deprecated_entries_not_returned(sample_entries):
    req = MemoryRoutingQueryRequest(
        filter=MemoryQueryFilter(),
        actor_id="agent-a",
        authority_ref="zone-a",
    )
    result = sample_entries.query(req)
    memories = {e.memory_id for e in result.matching_entries}
    assert "ai://memory/4" not in memories


def test_deactivate_entry(sample_entries):
    entry = sample_entries.get_entry(
        list(sample_entries._entries.keys())[0]
    )
    sample_entries.deactivate_entry(entry.entry_id, actor_id="agent-a", authority_ref="zone-a")
    assert sample_entries.get_entry(entry.entry_id).state == MemoryIndexState.DEPRECATED.value


def test_deactivate_not_found_raises(empty_index):
    with pytest.raises(EntryNotFoundError):
        empty_index.deactivate_entry("nonexistent")


def test_deactivate_wrong_state_raises(sample_entries):
    # Deactivate then deactivate again
    entry = sample_entries.get_entry(
        list(sample_entries._entries.keys())[0]
    )
    sample_entries.deactivate_entry(entry.entry_id, actor_id="agent-a", authority_ref="zone-a")
    # Deprecated -> deactivate should raise InvalidStateTransition (only REVOKED allowed)
    with pytest.raises(InvalidStateTransitionError):
        sample_entries.deactivate_entry(entry.entry_id, actor_id="agent-a", authority_ref="zone-a")


def test_revoke_entry(sample_entries):
    entry = sample_entries.get_entry(
        list(sample_entries._entries.keys())[0]
    )
    sample_entries.revoke_entry(entry.entry_id, actor_id="agent-a", authority_ref="zone-a")
    assert sample_entries.get_entry(entry.entry_id).state == MemoryIndexState.REVOKED.value


def test_revoke_already_revoked_raises(sample_entries):
    entry = sample_entries.get_entry(
        list(sample_entries._entries.keys())[0]
    )
    sample_entries.revoke_entry(entry.entry_id, actor_id="agent-a", authority_ref="zone-a")
    with pytest.raises(InvalidStateTransitionError):
        sample_entries.revoke_entry(entry.entry_id, actor_id="agent-a", authority_ref="zone-a")


def test_deactivate_cross_zone_denied(sample_entries):
    # entry 2 in zone-b, try to deactivate with zone-a authority but no capability
    entry2 = [e for e in sample_entries.entries() if e.trust_zone == "zone-b"][0]
    with pytest.raises(AuthorityDeniedError):
        sample_entries.deactivate_entry(
            entry2.entry_id, actor_id="agent-a", authority_ref="zone-a"
        )


def test_deactivate_cross_zone_with_capability_allowed(sample_entries):
    entry2 = [e for e in sample_entries.entries() if e.trust_zone == "zone-b"][0]
    sample_entries.deactivate_entry(
        entry2.entry_id,
        actor_id="admin",
        authority_ref="zone-a",
        capability={"capability_id": "cap-write"},
    )
    assert sample_entries.get_entry(entry2.entry_id).state == MemoryIndexState.DEPRECATED.value


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_entry_to_from_dict():
    entry = MemoryIndexEntry(
        memory_id="ai://memory/5",
        mission="m",
        object_refs=["ai://capsule/5"],
        proof_graph_refs=["pg5"],
        actor="a",
        policy_refs=["p5"],
        domain="d",
        semantic_tags=["t"],
        trust_zone="z",
        required_capability="c",
        metadata={"key": "val"},
    )
    data = entry.__class__.__dataclass_fields__  # use asdict
    from dataclasses import asdict
    raw = asdict(entry)
    recreated = MemoryIndexEntry(**raw)
    assert recreated == entry


def test_index_to_from_dict(sample_entries, ledger):
    d = sample_entries.to_dict()
    recreated = MemoryRoutingIndex.from_dict(d, causal_ledger=ledger)
    assert len(recreated.entries()) == len(sample_entries.entries())
    # Verify a specific entry
    for orig_entry in sample_entries.entries():
        recreated_entry = recreated.get_entry(orig_entry.entry_id)
        assert recreated_entry.memory_id == orig_entry.memory_id
        assert recreated_entry.state == orig_entry.state


# ---------------------------------------------------------------------------
# Edge case: empty filter, all active entries in same zone
# ---------------------------------------------------------------------------


def test_query_no_filter_returns_only_active_authorized(empty_index):
    idx = empty_index
    idx.add_entry(
        memory_id="ai://memory/6", mission="m", object_refs=[], proof_graph_refs=[],
        actor="a", policy_refs=[], domain="d", semantic_tags=[], trust_zone="z",
        actor_id="a", authority_ref="z",
    )
    idx.add_entry(
        memory_id="ai://memory/7", mission="m2", object_refs=[], proof_graph_refs=[],
        actor="b", policy_refs=[], domain="d2", semantic_tags=[], trust_zone="z",
        required_capability="need", actor_id="b", authority_ref="z",
    )
    dep = idx.add_entry(
        memory_id="ai://memory/8", mission="old", object_refs=[], proof_graph_refs=[],
        actor="c", policy_refs=[], domain="d3", semantic_tags=[], trust_zone="z",
        actor_id="c", authority_ref="z",
    )
    idx.deactivate_entry(dep.entry_id, actor_id="c", authority_ref="z")

    req = MemoryRoutingQueryRequest(
        filter=MemoryQueryFilter(),
        actor_id="admin",
        authority_ref="z",
    )
    result = idx.query(req)
    # Entries 6 and 7 are active; 7 needs no capability for same zone, so allowed
    assert len(result.matching_entries) == 2
    # deprecated not included
    assert not any(e.memory_id == "ai://memory/8" for e in result.matching_entries)


# ---------------------------------------------------------------------------
# Logging of state transitions via ledger
# ---------------------------------------------------------------------------


def test_state_transition_logged(index_with_ledger):
    idx = index_with_ledger
    entry = idx.add_entry(
        memory_id="ai://memory/9",
        mission="log",
        object_refs=[],
        proof_graph_refs=[],
        actor="a",
        policy_refs=[],
        domain="dom",
        semantic_tags=[],
        trust_zone="z",
        actor_id="a",
        authority_ref="z",
    )
    idx.deactivate_entry(entry.entry_id, actor_id="a", authority_ref="z")
    idx.revoke_entry(entry.entry_id, actor_id="a", authority_ref="z")
    events = idx._ledger.replay()
    event_types = [e.event_type for e in events]
    assert "memory_routing_index_add" in event_types
    assert "memory_routing_index_deprecated" in event_types
    assert "memory_routing_index_revoked" in event_types
