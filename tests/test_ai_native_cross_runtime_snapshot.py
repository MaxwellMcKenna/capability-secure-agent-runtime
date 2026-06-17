"""
Tests for cross-runtime snapshot capture and restore.
"""
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.cross_runtime_snapshot import (
    CrossRuntimeSnapshot,
    CrossRuntimeSnapshotStore,
    SnapshotData,
    SnapshotCapabilityDenied,
    SnapshotConflictError,
    SnapshotValidationError,
)

from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.instrument import InstrumentRegistry, InstrumentManifest
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph, Provenance, NodeType, EdgeType,
)
from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore, create_attestation
from agent_environment_lab.ai_native.proof_model import Proof, ProofState


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def intent_store():
    store = IntentCellStore(":memory:")
    store.create(owner="alice", goal="test intent", intent_id="int-1")
    store.create(owner="bob", goal="another intent", intent_id="int-2")
    return store


@pytest.fixture
def capsule_store():
    store = StateCapsuleStore(":memory:")
    c1 = store.create(owner="alice", title="doc-1", capsule_id="cap-1")
    c1 = store.attach_artifact("cap-1", "note", "value1")
    c2 = store.create(owner="bob", title="doc-2", capsule_id="cap-2")
    return store


@pytest.fixture
def policy_engine():
    eng = PolicyEngine(":memory:")
    eng.add_rule(
        domain="command",
        rule_name="deny_all",
        effect="deny",
        config={},
        rule_id="rule-1",
    )
    return eng


@pytest.fixture
def verifier_mesh():
    mesh = VerifierMesh(":memory:")
    mesh.register(VerifierSpec(verifier_id="v1", name="check-ok", verifier_type="static_check", check_data="yes"))
    return mesh


@pytest.fixture
def instrument_registry():
    reg = InstrumentRegistry(":memory:")
    reg.register(InstrumentManifest(
        instrument_id="ins-1",
        name="probe",
        version="0.1",
        description="test instrument",
        verifier="v1",
    ))
    return reg


@pytest.fixture
def causal_ledger():
    ledger = CausalLedger(":memory:")
    ledger.append(
        event_type="test",
        actor_id="alice",
        intent_id="int-1",
        object_ref="ai://capsule/cap-1",
        authority_ref="alice",
        evidence={"key": "value"},
        verifier="manual",
        passed=True,
    )
    return ledger


@pytest.fixture
def causal_memory_graph():
    g = CausalMemoryGraph()
    provenance = Provenance(source="test", event_id="ev-1", actor_id="alice", authority_ref="alice")
    n1 = g.add_node(NodeType.OBSERVATION, "obs1", {"meta": 1}, provenance)
    n2 = g.add_node(NodeType.BELIEF, "belief1", {"meta": 2}, provenance)
    g.add_edge(n1.node_id, n2.node_id, EdgeType.SUPPORTS, provenance, weight=0.9)
    return g


@pytest.fixture
def attestation_store():
    return VerifierAttestationStore(":memory:")


@pytest.fixture
def snapshot_store():
    return CrossRuntimeSnapshotStore(":memory:")


@pytest.fixture
def capability_checker():
    # grant all snapshot capabilities
    def _check(agent, cap, ctx):
        return cap.startswith("snapshot:")
    return _check


@pytest.fixture
def snapshot_service(
    intent_store,
    capsule_store,
    policy_engine,
    verifier_mesh,
    instrument_registry,
    causal_ledger,
    causal_memory_graph,
    attestation_store,
    snapshot_store,
    capability_checker,
):
    return CrossRuntimeSnapshot(
        intent_store=intent_store,
        capsule_store=capsule_store,
        policy_engine=policy_engine,
        verifier_mesh=verifier_mesh,
        instrument_registry=instrument_registry,
        causal_ledger=causal_ledger,
        causal_memory_graph=causal_memory_graph,
        attestation_store=attestation_store,
        snapshot_store=snapshot_store,
        capability_checker=capability_checker,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_snapshot_data_roundtrip():
    data = SnapshotData(
        intents=[{"intent_id": "a", "owner": "x"}],
        capsules=[{"capsule_id": "c1"}],
    )
    d = data.to_dict()
    restored = SnapshotData.from_dict(d)
    assert restored.snapshot_id == data.snapshot_id
    assert restored.intents == [{"intent_id": "a", "owner": "x"}]
    assert restored.capsules == [{"capsule_id": "c1"}]

    js = data.to_json()
    restored2 = SnapshotData.from_json(js)
    assert restored2.intents == data.intents


def test_capture_and_restore(snapshot_service, intent_store, capsule_store, policy_engine,
                             verifier_mesh, instrument_registry, causal_ledger, causal_memory_graph,
                             attestation_store):
    """Happy path: capture then restore into fresh stores."""
    # Capture
    snap = snapshot_service.capture(source_ref="alice", metadata={"purpose": "migration"})
    assert len(snap.intents) == 2
    assert len(snap.capsules) == 2
    assert len(snap.policies) == 1
    assert len(snap.verifiers) == 1
    assert len(snap.instruments) >= 1
    assert len(snap.causal_events) >= 1
    assert snap.memory_graph is not None

    # Restore into clean stores (simulate new environment)
    fresh_intents = IntentCellStore(":memory:")
    fresh_capsules = StateCapsuleStore(":memory:")
    fresh_policy = PolicyEngine(":memory:")
    fresh_verifiers = VerifierMesh(":memory:")
    fresh_instruments = InstrumentRegistry(":memory:")
    fresh_ledger = CausalLedger(":memory:")
    fresh_graph = CausalMemoryGraph()
    fresh_attestations = VerifierAttestationStore(":memory:")
    fresh_snapshot_store = CrossRuntimeSnapshotStore(":memory:")

    service2 = CrossRuntimeSnapshot(
        intent_store=fresh_intents,
        capsule_store=fresh_capsules,
        policy_engine=fresh_policy,
        verifier_mesh=fresh_verifiers,
        instrument_registry=fresh_instruments,
        causal_ledger=fresh_ledger,
        causal_memory_graph=fresh_graph,
        attestation_store=fresh_attestations,
        snapshot_store=fresh_snapshot_store,
        capability_checker=snapshot_service._capability_checker,
    )
    service2.restore(snap, dest_ref="bob")

    # Verify restored state
    intents = fresh_intents.list()
    assert len(intents) == 2
    assert {i.intent_id for i in intents} == {"int-1", "int-2"}

    capsules = fresh_capsules.list()
    assert len(capsules) == 2
    assert {c.capsule_id for c in capsules} == {"cap-1", "cap-2"}

    rules = fresh_policy.list_rules()
    assert len(rules) == 1
    assert rules[0].rule_id == "rule-1"

    verifs = fresh_verifiers.list()
    assert len(verifs) == 1
    assert verifs[0].verifier_id == "v1"

    instrs = fresh_instruments.list()
    assert len(instrs) == 1
    assert instrs[0].instrument_id == "ins-1"

    # Causal events are not restored, only captured for history
    # Memory graph should have been restored
    assert fresh_graph.node_count() == causal_memory_graph.node_count()
    assert fresh_graph.edge_count() == causal_memory_graph.edge_count()


def test_capability_denied(snapshot_service, capsule_store):
    # Replace checker with one that denies
    deny_checker = lambda a, c, ctx: False
    service = CrossRuntimeSnapshot(
        capsule_store=capsule_store,
        capability_checker=deny_checker,
    )
    with pytest.raises(SnapshotCapabilityDenied):
        service.capture(source_ref="alice")

    snap = SnapshotData()
    with pytest.raises(SnapshotCapabilityDenied):
        service.restore(snap, dest_ref="alice")


def test_restore_conflict_no_overwrite(snapshot_service, intent_store, capsule_store):
    """Restoring an already existing object without overwrite raises."""
    snap = snapshot_service.capture(source_ref="x")

    # Attempt restore into the SAME stores (where intents/capsules already exist)
    with pytest.raises(SnapshotConflictError):
        snapshot_service.restore(snap, dest_ref="x", overwrite=False)


def test_restore_idempotent_with_overwrite(snapshot_service, intent_store, capsule_store):
    """Restoring same snapshot twice with overwrite should not raise."""
    snap = snapshot_service.capture(source_ref="x")
    # First restore with overwrite
    snapshot_service.restore(snap, dest_ref="x", overwrite=True)
    # Second restore should succeed
    snapshot_service.restore(snap, dest_ref="x", overwrite=True)


def test_empty_snapshot_does_not_break(snapshot_service):
    empty = SnapshotData()
    # capture returns a snapshot based on stores, but restoring empty is allowed
    snapshot_service.restore(empty, dest_ref="x")


def test_snapshot_store_records_capture(snapshot_service, snapshot_store):
    snap = snapshot_service.capture(source_ref="test", metadata={"op": 1})
    events = snapshot_store.events_for_snapshot(snap.snapshot_id)
    assert len(events) >= 1
    assert events[0]["event_type"] == "capture"

def test_snapshot_store_records_restore(snapshot_service, snapshot_store):
    snap = snapshot_service.capture(source_ref="src")
    snapshot_service.restore(snap, dest_ref="dest")
    events = snapshot_store.events_for_snapshot(snap.snapshot_id)
    assert len(events) == 2
    types = {e["event_type"] for e in events}
    assert "capture" in types
    assert "restore" in types


def test_snapshot_serialization_large(snapshot_service):
    snap = snapshot_service.capture(source_ref="big")
    js = snap.to_json()
    assert isinstance(js, str)
    restored = SnapshotData.from_json(js)
    assert restored.intents == snap.intents
    assert restored.capsules == snap.capsules
    assert restored.policies == snap.policies
    assert restored.verifiers == snap.verifiers
    assert restored.instruments == snap.instruments
    assert restored.causal_events == snap.causal_events
    assert restored.memory_graph == snap.memory_graph


def test_capture_without_optional_stores(snapshot_service):
    # Create a minimal service without some stores
    service = CrossRuntimeSnapshot(
        intent_store=None,
        capsule_store=None,
        policy_engine=None,
        verifier_mesh=None,
        instrument_registry=None,
        causal_ledger=None,
        causal_memory_graph=None,
        attestation_store=None,
        snapshot_store=None,
        capability_checker=snapshot_service._capability_checker,
    )
    snap = service.capture(source_ref="min")
    assert snap.intents == []
    assert snap.capsules == []
    assert snap.policies == []
    assert snap.verifiers == []
    assert snap.instruments == []
    assert snap.memory_graph is None
    # should not raise
    service.restore(snap, dest_ref="min")


def test_restore_preserves_memory_graph(snapshot_service, causal_memory_graph, capsys):
    snap = snapshot_service.capture(source_ref="a")
    # Create new graph, check that after restore it is same
    new_graph = CausalMemoryGraph()
    service2 = CrossRuntimeSnapshot(
        causal_memory_graph=new_graph,
        capability_checker=snapshot_service._capability_checker,
    )
    service2.restore(snap, dest_ref="b")
    assert new_graph.node_count() == causal_memory_graph.node_count()
    assert new_graph.edge_count() == causal_memory_graph.edge_count()
    # verify node details
    old_nodes = causal_memory_graph.list_nodes()
    new_nodes = new_graph.list_nodes()
    assert len(new_nodes) == len(old_nodes)
    old_labels = {n.label for n in old_nodes}
    new_labels = {n.label for n in new_nodes}
    assert old_labels == new_labels
