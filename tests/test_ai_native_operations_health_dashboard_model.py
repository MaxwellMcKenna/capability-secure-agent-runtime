"""
Tests for operations health dashboard model.
"""

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pytest

from agent_environment_lab.ai_native.operations_health_dashboard_model import (
    OperationsHealthDashboard,
    OperationsHealthSnapshot,
    HealthCheckStatus,
    QueuesInfo,
    KeysInfo,
    KeySummary,
    ProofsInfo,
    ProofSummary,
    MeshInfo,
    StorageInfo,
    BudgetInfo,
    PolicyInfo,
    Incident,
    IncidentStatus,
    InvalidStateTransitionError,
    CapabilityDeniedError,
    _now_iso,
    _generate_id,
)

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.key_management import KeyManagementStore, KeyState
from agent_environment_lab.ai_native.proof_model import Proof
from agent_environment_lab.ai_native.attention_scheduler import AttentionScheduler, AttentionItem
from agent_environment_lab.models import Action
# Fake classes for tests where needed
# We'll mock authorize_action on CapabilityWallet.

# Helper to create a basic wallet mock
class FakeWallet:
    def authorize_action(self, grant_id, action, adapter_name):
        # By default allow
        from agent_environment_lab.capabilities import AuthorizationDecision
        return AuthorizationDecision(allowed=True)

class DenyWallet:
    def authorize_action(self, grant_id, action, adapter_name):
        from agent_environment_lab.capabilities import AuthorizationDecision
        return AuthorizationDecision(allowed=False, reason="denied")

@pytest.fixture
def key_store():
    store = KeyManagementStore()
    store.create_key(owner="agent-1", purpose="signing", key_id="key1")
    store.create_key(owner="agent-1", purpose="encryption", key_id="key2")
    return store

@pytest.fixture
def proofs():
    p1 = Proof(proof_id="proof1", claim="test claim", state="passed", confidence=0.95)
    p2 = Proof(proof_id="proof2", claim="fail claim", state="failed", confidence=0.0)
    return [p1, p2]

@pytest.fixture
def attention_scheduler():
    # Dummy AttentionScheduler with some items
    scheduler = object.__new__(AttentionScheduler)  # bypass init
    item1 = AttentionItem(item_id="i1", item_type="task", agent_id="agent-a")
    item2 = AttentionItem(item_id="i2", item_type="task", agent_id="agent-b")
    item3 = AttentionItem(item_id="i3", item_type="task", agent_id="agent-a")
    scheduler.list_items = lambda: [item1, item2, item3]
    return scheduler

def test_snapshot_success_empty_components():
    dashboard = OperationsHealthDashboard()
    snap = dashboard.snapshot()
    assert snap.snapshot_id
    assert snap.created_at
    assert snap.health_checks == []
    assert snap.queues is None
    assert snap.keys is None
    assert snap.proofs is None
    assert snap.mesh is None
    assert snap.storage is None
    assert snap.budget is None
    assert snap.policy is None
    assert snap.incidents == []

def test_snapshot_with_components(key_store, proofs, attention_scheduler):
    storage = StorageInfo(total_bytes=1000, used_bytes=800, free_bytes=200)
    dashboard = OperationsHealthDashboard(
        key_store=key_store,
        proof_store=proofs,
        attention_scheduler=attention_scheduler,
        storage_info=storage,
    )
    snap = dashboard.snapshot(health_checks=[HealthCheckStatus(name="check1", passed=True)])
    assert snap.health_checks[0].name == "check1"
    # queues
    assert snap.queues is not None
    assert snap.queues.agent_queue_depths == {"agent-a": 2, "agent-b": 1}
    # keys
    assert snap.keys is not None
    assert len(snap.keys.keys) == 2
    key_ids = {k.key_id for k in snap.keys.keys}
    assert key_ids == {"key1", "key2"}
    # proofs
    assert snap.proofs is not None
    assert len(snap.proofs.proofs) == 2
    # storage
    assert snap.storage is not None
    assert snap.storage.used_bytes == 800
    # others None
    assert snap.mesh is None
    assert snap.budget is None
    assert snap.policy is None

def test_snapshot_denied_without_grant_id():
    wallet = CapabilityWallet()
    dashboard = OperationsHealthDashboard(wallet=wallet)
    with pytest.raises(CapabilityDeniedError, match="grant_id is required"):
        dashboard.snapshot()

def test_snapshot_denied_by_policy(monkeypatch):
    # Use fake wallet that denies
    wallet = DenyWallet()
    dashboard = OperationsHealthDashboard(wallet=wallet)
    with pytest.raises(CapabilityDeniedError, match="denied"):
        dashboard.snapshot(grant_id="grant123")

def test_snapshot_serialization_roundtrip(key_store, proofs):
    dashboard = OperationsHealthDashboard(key_store=key_store, proof_store=proofs)
    snap = dashboard.snapshot()
    data = snap.to_dict()
    snap2 = OperationsHealthSnapshot.from_dict(data)
    assert snap2.snapshot_id == snap.snapshot_id
    assert snap2.queues is None
    assert snap2.keys is not None and len(snap2.keys.keys) == 2
    assert snap2.proofs is not None and len(snap2.proofs.proofs) == 2

def test_incident_lifecycle():
    dashboard = OperationsHealthDashboard()
    inc = dashboard.create_incident("disk full", "storage at 95%")
    assert inc.status == IncidentStatus.OPEN
    # invalid transition directly to resolved without acknowledge? Resolved allowed from open.
    dashboard.resolve_incident(inc.incident_id)
    assert inc.status == IncidentStatus.RESOLVED

    # test transition error
    inc2 = dashboard.create_incident("cpu spike")
    dashboard.acknowledge_incident(inc2.incident_id)
    assert inc2.status == IncidentStatus.ACKNOWLEDGED
    # can't acknowledge again
    with pytest.raises(InvalidStateTransitionError):
        dashboard.acknowledge_incident(inc2.incident_id)

def test_incident_invalid_transition():
    inc = Incident(status=IncidentStatus.RESOLVED)
    with pytest.raises(InvalidStateTransitionError):
        inc.transition(IncidentStatus.ACKNOWLEDGED)

def test_get_incident_unknown_raises():
    dashboard = OperationsHealthDashboard()
    with pytest.raises(KeyError):
        dashboard.get_incident("nonexistent")
