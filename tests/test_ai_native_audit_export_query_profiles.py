"""
Tests for audit export query profiles.

Covers: success, denial/failure, serialization, edge case (revoked profile).
"""

import json
import os
import tempfile
import uuid
from typing import Any, Dict, List

import pytest

from agent_environment_lab.ai_native.audit_export_query_profiles import (
    AuditExportQueryEngine,
    AuditExportQueryProfile,
    AuditExportQueryRequest,
    AuditExportQueryResult,
    AuditProfileKind,
    AuditProfileState,
    AuditProfileRegistry,
    create_default_profiles,
    ExportPolicyDeniedError,
    ExportSessionState,
    HumanApprovalRequiredError,
    InvalidProfileTransitionError,
    InvalidSessionTransitionError,
    ProfileNotFoundError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.proof_model import Proof
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _temp_db(name: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        return f.name


@pytest.fixture
def wallet_path():
    p = _temp_db("wallet")
    yield p
    os.unlink(p)


@pytest.fixture
def ledger_path():
    p = _temp_db("ledger")
    yield p
    os.unlink(p)


@pytest.fixture
def wallet(wallet_path) -> CapabilityWallet:
    # signing_key must be bytes, we use a fixed test key
    w = CapabilityWallet(wallet_path, signing_key=b"test-key-32-bytes-long!!")
    yield w
    w.close()


@pytest.fixture
def ledger(ledger_path) -> CausalLedger:
    l = CausalLedger(ledger_path)
    yield l
    l.close()


@pytest.fixture
def contract_store() -> ContractStore:
    # ContractStore uses an in-memory SQLite by default (":memory:")
    return ContractStore()


@pytest.fixture
def proof_sample() -> Proof:
    """Create a minimal proof that can be referenced as human-approval proof."""
    proof = Proof(
        proof_id="approval-proof-001",
        claim="Human approved audit export",
        state="confirmed",
        confidence=1.0,
    )
    return proof


@pytest.fixture
def registry_with_profiles() -> AuditProfileRegistry:
    reg = AuditProfileRegistry()
    for p in create_default_profiles().values():
        reg.register(p)
    return reg


@pytest.fixture
def engine(registry_with_profiles, wallet, ledger, contract_store, proof_sample):
    return AuditExportQueryEngine(
        profile_registry=registry_with_profiles,
        wallet=wallet,
        ledger=ledger,
        contract_store=contract_store,
        proofs=[proof_sample],
    )


@pytest.fixture
def active_grant(wallet):
    """Issue a grant that authorises the audit:export_query action."""
    grant = wallet.issue_for_intent(
        intent_id="intent-audit",
        subject="auditor",
        adapter="audit_export_query_profiles",
        allowed_actions=["audit:export_query"],
        ttl_seconds=3600,
    )
    return grant


# ---------------------------------------------------------------------------
# Tests: profile registry
# ---------------------------------------------------------------------------


def test_profile_registry_add_and_get(registry_with_profiles):
    profiles = registry_with_profiles.list()
    assert len(profiles) == 6  # one per kind
    sec = registry_with_profiles.list(AuditProfileKind.SECURITY)
    assert len(sec) == 1
    assert sec[0].kind == AuditProfileKind.SECURITY


def test_profile_state_transition(registry_with_profiles):
    sec = registry_with_profiles.list(AuditProfileKind.SECURITY)[0]
    assert sec.state == AuditProfileState.ACTIVE
    archived = registry_with_profiles.update_state(sec.profile_id, AuditProfileState.ARCHIVED)
    assert archived.state == AuditProfileState.ARCHIVED
    # reactivate
    active_again = registry_with_profiles.update_state(sec.profile_id, AuditProfileState.ACTIVE)
    assert active_again.state == AuditProfileState.ACTIVE


def test_invalid_profile_transition(registry_with_profiles):
    sec = registry_with_profiles.list(AuditProfileKind.SECURITY)[0]
    # Active -> draft should fail
    with pytest.raises(InvalidProfileTransitionError):
        registry_with_profiles.update_state(sec.profile_id, AuditProfileState.DRAFT)


def test_profile_not_found(registry_with_profiles):
    with pytest.raises(ProfileNotFoundError):
        registry_with_profiles.require("nonexistent")


# ---------------------------------------------------------------------------
# Tests: request state machine
# ---------------------------------------------------------------------------


def test_request_valid_transitions():
    req = AuditExportQueryRequest()
    assert req.state == ExportSessionState.PENDING
    req.transition_to(ExportSessionState.AUTHORIZED)
    assert req.state == ExportSessionState.AUTHORIZED
    req.transition_to(ExportSessionState.EXPORTING)
    assert req.state == ExportSessionState.EXPORTING
    req.transition_to(ExportSessionState.COMPLETED)
    assert req.state == ExportSessionState.COMPLETED


def test_request_invalid_transition():
    req = AuditExportQueryRequest()
    with pytest.raises(InvalidSessionTransitionError):
        req.transition_to(ExportSessionState.COMPLETED)  # cannot jump from pending to completed


# ---------------------------------------------------------------------------
# Tests: serialization
# ---------------------------------------------------------------------------


def test_profile_serialization_roundtrip():
    original = AuditExportQueryProfile(
        profile_id="p-1",
        kind=AuditProfileKind.SECURITY,
        name="Sec",
        description="desc",
        required_capabilities=("ai://capability/a",),
        allowed_export_types=("authority",),
        state=AuditProfileState.ACTIVE,
    )
    data = original.to_dict()
    restored = AuditExportQueryProfile.from_dict(data)
    assert restored == original


def test_request_serialization_roundtrip():
    original = AuditExportQueryRequest(
        request_id="r-1",
        profile_id="p-1",
        policy_ref="grant-1",
        requester="a",
        export_types=("authority",),
        state=ExportSessionState.PENDING,
    )
    data = original.to_dict()
    restored = AuditExportQueryRequest.from_dict(data)
    assert restored.request_id == original.request_id
    assert restored.state == original.state
    assert restored.export_types == original.export_types


# ---------------------------------------------------------------------------
# Tests: export execution (success & failure)
# ---------------------------------------------------------------------------


def test_export_success(engine, active_grant, registry_with_profiles):
    sec = registry_with_profiles.list(AuditProfileKind.SECURITY)[0]
    req = AuditExportQueryRequest(
        profile_id=sec.profile_id,
        policy_ref=active_grant.grant_id,
        requester="auditor",
        export_types=("authority", "events"),
    )
    result = engine.execute(req)
    assert result.status == "completed"
    assert "authority" in result.data
    assert "events" in result.data
    assert result.errors == {}


def test_export_denied_missing_grant(engine, registry_with_profiles):
    sec = registry_with_profiles.list(AuditProfileKind.SECURITY)[0]
    req = AuditExportQueryRequest(
        profile_id=sec.profile_id,
        policy_ref="nonexistent-grant",
        requester="auditor",
        export_types=("authority",),
    )
    with pytest.raises(ExportPolicyDeniedError):
        engine.execute(req)


def test_export_denied_inactive_profile(engine, active_grant, registry_with_profiles):
    sec = registry_with_profiles.list(AuditProfileKind.SECURITY)[0]
    # archive the profile
    registry_with_profiles.update_state(sec.profile_id, AuditProfileState.ARCHIVED)
    req = AuditExportQueryRequest(
        profile_id=sec.profile_id,
        policy_ref=active_grant.grant_id,
        requester="auditor",
        export_types=("authority",),
    )
    result = engine.execute(req)
    assert result.status == "denied"
    assert "profile" in result.errors


def test_export_human_approval_required_missing(engine, active_grant, registry_with_profiles):
    ha = registry_with_profiles.list(AuditProfileKind.HUMAN_APPROVAL)[0]
    req = AuditExportQueryRequest(
        profile_id=ha.profile_id,
        policy_ref=active_grant.grant_id,
        requester="auditor",
        export_types=("authority",),
        human_approval_proof_id=None,
    )
    result = engine.execute(req)
    assert result.status == "denied"
    assert "human_approval" in result.errors


def test_export_human_approval_success(engine, active_grant, registry_with_profiles, proof_sample):
    ha = registry_with_profiles.list(AuditProfileKind.HUMAN_APPROVAL)[0]
    req = AuditExportQueryRequest(
        profile_id=ha.profile_id,
        policy_ref=active_grant.grant_id,
        requester="auditor",
        export_types=("authority",),
        human_approval_proof_id=proof_sample.proof_id,
    )
    result = engine.execute(req)
    assert result.status == "completed"
    assert "authority" in result.data


def test_export_unsupported_types(engine, active_grant, registry_with_profiles):
    sec = registry_with_profiles.list(AuditProfileKind.SECURITY)[0]
    # security profile allows authority, events, proofs, lineage but not contracts
    req = AuditExportQueryRequest(
        profile_id=sec.profile_id,
        policy_ref=active_grant.grant_id,
        requester="auditor",
        export_types=("contracts",),
    )
    result = engine.execute(req)
    assert result.status == "denied"
    assert "export_types" in result.errors


# Edge case: revoked profile should deny
def test_profile_revoked_denies_export(engine, active_grant, registry_with_profiles):
    sec = registry_with_profiles.list(AuditProfileKind.SECURITY)[0]
    registry_with_profiles.update_state(sec.profile_id, AuditProfileState.REVOKED)
    req = AuditExportQueryRequest(
        profile_id=sec.profile_id,
        policy_ref=active_grant.grant_id,
        requester="auditor",
        export_types=("authority",),
    )
    result = engine.execute(req)
    assert result.status == "denied"


# ---------------------------------------------------------------------------
# Tests: causal ledger events emitted
# ---------------------------------------------------------------------------

def test_export_creates_causal_event(engine, active_grant, registry_with_profiles, ledger):
    sec = registry_with_profiles.list(AuditProfileKind.SECURITY)[0]
    req = AuditExportQueryRequest(
        profile_id=sec.profile_id,
        policy_ref=active_grant.grant_id,
        requester="auditor",
        export_types=("authority",),
    )
    engine.execute(req)
    events = ledger.list()
    audit_events = [e for e in events if e.event_type == "audit.export_query"]
    assert len(audit_events) > 0
