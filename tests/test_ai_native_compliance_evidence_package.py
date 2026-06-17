"""
Tests for the compliance evidence package module.
"""

import json
import os
import sqlite3
import tempfile
import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.contract import ContractStore, Contract
from agent_environment_lab.ai_native.proof_model import Proof
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner, MinedInsight
from agent_environment_lab.ai_native.compliance_evidence_package import (
    ComplianceEvidencePackager,
    ComplianceEvidencePackage,
    ComplianceEvidenceItem,
    MissingPolicyError,
    sign_package,
    verify_package,
    empty_package,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def wallet_path(tmp_path):
    return str(tmp_path / "wallet.db")


@pytest.fixture
def wallet(tmp_path):
    # Use in-memory wallet for simplicity; could use file-based
    from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
    return CapabilityWallet(":memory:")


@pytest.fixture
def ledger(tmp_path):
    return CausalLedger(":memory:")


@pytest.fixture
def contract_store(tmp_path):
    return ContractStore(str(tmp_path / "contract.db"))


@pytest.fixture
def proofs():
    # create a couple of Proof objects
    p1 = Proof(
        proof_id="proof-1",
        claim="Verify compliance",
        state="passed",
        confidence=0.95,
    )
    p2 = Proof(
        proof_id="proof-2",
        claim="Check authority",
        state="failed",
        confidence=0.0,
    )
    return [p1, p2]


@pytest.fixture
def miner_with_data(ledger):
    # Add some events to the ledger for the miner to analyze
    ledger.append(
        event_type="verifier.run",
        actor_id="agent-1",
        intent_id="intent-1",
        object_ref="ai://capsule/1",
        authority_ref="ai://capability/grant-1",
        evidence={"result": "ok"},
        verifier="v1",
        passed=True,
    )
    ledger.append(
        event_type="verifier.run",
        actor_id="agent-2",
        intent_id="intent-1",
        object_ref="ai://capsule/2",
        authority_ref="ai://capability/grant-2",
        evidence={"result": "fail"},
        verifier="v2",
        passed=False,
    )
    ledger.append(
        event_type="policy.deny",
        actor_id="agent-1",
        intent_id="intent-1",
        object_ref="ai://capsule/3",
        authority_ref="ai://capability/grant-1",
        evidence={"reason": "expired"},
        passed=False,
    )
    return CausalMemoryMiner(ledger)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_collect_authority_evidence_requires_policy_ref(wallet):
    packager = ComplianceEvidencePackager()
    with pytest.raises(MissingPolicyError):
        packager.collect_authority_evidence(wallet, "")


def test_collect_authority_evidence_success(wallet):
    # Issue a grant to have something to collect
    grant = wallet.issue_for_intent(
        intent_id="intent-1",
        subject="agent-1",
        adapter="shell",
        allowed_actions=["read", "exec"],
        granted_capabilities=("shell_access",),
        ttl_seconds=3600,
    )
    packager = ComplianceEvidencePackager()
    policy_ref = "ai://capability/compliance-read"
    items = packager.collect_authority_evidence(wallet, policy_ref)
    assert len(items) == 1
    item = items[0]
    assert item.category == "authority"
    assert item.source_ref == f"ai://capability/{grant.grant_id}"
    content = item.content
    assert content["grant_id"] == grant.grant_id
    assert content["intent_id"] == "intent-1"
    assert content["allowed_actions"] == ["read", "exec"]
    assert item.metadata["policy_ref"] == policy_ref


def test_collect_event_evidence_requires_policy_ref(ledger):
    packager = ComplianceEvidencePackager()
    with pytest.raises(MissingPolicyError):
        packager.collect_event_evidence(ledger, "")


def test_collect_event_evidence_success(ledger):
    # Append an event
    ledger.append(
        event_type="test.run",
        actor_id="actor-1",
        intent_id="intent-1",
        object_ref="ai://capsule/1",
        authority_ref="ai://capability/grant-1",
        evidence={"foo": "bar"},
        verifier="v1",
        passed=True,
    )
    packager = ComplianceEvidencePackager()
    policy_ref = "ai://capability/event-read"
    items = packager.collect_event_evidence(ledger, policy_ref)
    assert len(items) == 1
    item = items[0]
    assert item.category == "event"
    assert "event_id" in item.content
    assert item.content["event_type"] == "test.run"
    assert item.content["actor_id"] == "actor-1"
    assert item.metadata["policy_ref"] == policy_ref


def test_collect_contract_evidence_requires_policy_ref(contract_store):
    packager = ComplianceEvidencePackager()
    with pytest.raises(MissingPolicyError):
        packager.collect_contract_evidence(contract_store, "")


def test_collect_contract_evidence_success(contract_store):
    # Create a contract draft
    c = contract_store.create_draft(
        requester_id="req-1",
        provider_id="prov-1",
        task="audit compliance",
        price=100,
        authority_grant_id="ai://capability/grant-1",
        verifier="v1",
        deadline="2025-01-01T00:00:00Z",
    )
    contract_store.offer(c.contract_id)
    packager = ComplianceEvidencePackager()
    policy_ref = "ai://capability/contract-read"
    items = packager.collect_contract_evidence(contract_store, policy_ref, include_events=False)
    assert len(items) == 1
    item = items[0]
    assert item.category == "contract"
    assert item.source_ref == f"ai://contract/{c.contract_id}"
    content = item.content
    assert content["state"] == "offered"


def test_collect_proof_evidence_requires_policy_ref(proofs):
    packager = ComplianceEvidencePackager()
    with pytest.raises(MissingPolicyError):
        packager.collect_proof_evidence(proofs, "")


def test_collect_proof_evidence_success(proofs):
    packager = ComplianceEvidencePackager()
    policy_ref = "ai://capability/proof-read"
    items = packager.collect_proof_evidence(proofs, policy_ref)
    assert len(items) == 2
    categories = {item.category for item in items}
    assert categories == {"proof"}
    content_ids = {item.content["proof_id"] for item in items}
    assert content_ids == {"proof-1", "proof-2"}


def test_collect_memory_evidence_requires_policy_ref(miner_with_data):
    packager = ComplianceEvidencePackager()
    with pytest.raises(MissingPolicyError):
        packager.collect_memory_evidence(miner_with_data, "")


def test_collect_memory_evidence_success(miner_with_data):
    packager = ComplianceEvidencePackager()
    policy_ref = "ai://capability/memory-read"
    items = packager.collect_memory_evidence(miner_with_data, policy_ref)
    # Should have some insights
    assert len(items) > 0
    for item in items:
        assert item.category == "memory"
        assert "insight_type" in item.content


def test_collect_revocation_evidence_requires_policy_ref(wallet):
    packager = ComplianceEvidencePackager()
    with pytest.raises(MissingPolicyError):
        packager.collect_revocation_evidence(wallet, "")


def test_collect_revocation_evidence_success(wallet):
    # Issue and revoke a grant
    grant = wallet.issue_for_intent(
        intent_id="intent-1",
        subject="agent-1",
        adapter="shell",
        allowed_actions=["read"],
        ttl_seconds=3600,
    )
    wallet.revoke(grant.grant_id, reason="test")
    packager = ComplianceEvidencePackager()
    policy_ref = "ai://capability/revocation-read"
    items = packager.collect_revocation_evidence(wallet, policy_ref)
    assert len(items) == 1
    item = items[0]
    assert item.category == "revocation"
    assert item.content["status"] == "revoked"


def test_package_requires_policy_ref(wallet):
    packager = ComplianceEvidencePackager()
    packager.collect_authority_evidence(
        wallet, "ai://capability/user", intent_id="intent-1"
    )
    with pytest.raises(MissingPolicyError):
        packager.package(policy_ref="")


def test_package_signing_and_verification(wallet, ledger):
    # Prepare some evidence
    wallet.issue_for_intent(
        intent_id="intent-1",
        subject="agent-1",
        adapter="shell",
        allowed_actions=["read"],
        ttl_seconds=3600,
    )
    packager = ComplianceEvidencePackager()
    packager.collect_authority_evidence(wallet, "ai://capability/compliance")
    packager.collect_event_evidence(ledger, "ai://capability/compliance")
    secret = b"test-secret-key-32bytes-length!"  # At least 32 bytes for HMAC
    pkg = packager.package(policy_ref="ai://capability/compliance", secret=secret)
    assert pkg.signature != ""
    assert verify_package(pkg, secret) is True


def test_package_integrity_tampered(wallet, ledger):
    wallet.issue_for_intent(
        intent_id="intent-1",
        subject="agent-1",
        adapter="shell",
        allowed_actions=["read"],
        ttl_seconds=3600,
    )
    packager = ComplianceEvidencePackager()
    packager.collect_authority_evidence(wallet, "ai://capability/compliance")
    secret = b"test-secret-key-32bytes-length!"
    pkg = packager.package(policy_ref="ai://capability/compliance", secret=secret)

    # Tamper with evidence items via dict reconstruction
    items = list(pkg.evidence_items)
    tampered_item = ComplianceEvidenceItem(
        evidence_id=items[0].evidence_id,
        category="authority",
        source_ref="ai://capability/evil",
        content={"foo": "bar"},
        timestamp=items[0].timestamp,
        metadata=items[0].metadata,
    )
    tampered_pkg = ComplianceEvidencePackage(
        package_id=pkg.package_id,
        version=pkg.version,
        created_at=pkg.created_at,
        policy_ref=pkg.policy_ref,
        packager_identity=pkg.packager_identity,
        evidence_items=tuple([tampered_item]),
        content_hash=pkg.content_hash,
        signature=pkg.signature,
        metadata=pkg.metadata,
    )
    assert verify_package(tampered_pkg, secret) is False


def test_package_serialization_roundtrip(wallet, ledger):
    wallet.issue_for_intent(
        intent_id="intent-1",
        subject="agent-1",
        adapter="shell",
        allowed_actions=["read"],
        ttl_seconds=3600,
    )
    packager = ComplianceEvidencePackager()
    packager.collect_authority_evidence(wallet, "ai://capability/compliance")
    packager.collect_event_evidence(ledger, "ai://capability/compliance")
    secret = b"roundtrip-secret-key-32bytes!"
    pkg = packager.package(policy_ref="ai://capability/compliance", secret=secret)

    # Serialize
    json_str = pkg.json()
    # Deserialize
    loaded = ComplianceEvidencePackage.from_json(json_str)
    assert loaded.package_id == pkg.package_id
    assert len(loaded.evidence_items) == len(pkg.evidence_items)
    assert loaded.content_hash == pkg.content_hash
    assert loaded.signature == pkg.signature
    assert verify_package(loaded, secret) is True


def test_empty_package():
    secret = b"empty-package-secret-32bytes!"
    pkg = empty_package(
        policy_ref="ai://capability/empty",
        packager_identity="test",
        secret=secret,
    )
    assert len(pkg.evidence_items) == 0
    assert pkg.policy_ref == "ai://capability/empty"
    assert pkg.signature != ""
    assert verify_package(pkg, secret) is True


def test_multiple_collections_and_package(wallet, ledger, contract_store, proofs, miner_with_data):
    # Setup data
    grant = wallet.issue_for_intent(
        intent_id="intent-1",
        subject="agent-1",
        adapter="shell",
        allowed_actions=["read"],
        ttl_seconds=3600,
    )
    wallet.issue_for_intent(
        intent_id="intent-1",
        subject="agent-2",
        adapter="shell",
        allowed_actions=["exec"],
        ttl_seconds=3600,
    )
    ledger.append(
        event_type="audit.log",
        actor_id="actor-1",
        intent_id="intent-1",
        object_ref="ai://capsule/1",
        authority_ref="ai://capability/grant-1",
    )
    c = contract_store.create_draft(
        requester_id="req-1",
        provider_id="prov-1",
        task="compliance check",
        price=50,
        authority_grant_id="ai://capability/grant-1",
        verifier="v1",
        deadline="2025-02-01T00:00:00Z",
    )
    contract_store.offer(c.contract_id)

    packager = ComplianceEvidencePackager()
    policy = "ai://capability/compliance-all"
    packager.collect_authority_evidence(wallet, policy)
    packager.collect_event_evidence(ledger, policy)
    packager.collect_contract_evidence(contract_store, policy, include_events=False)
    packager.collect_proof_evidence(proofs, policy)
    packager.collect_memory_evidence(miner_with_data, policy)
    packager.collect_revocation_evidence(wallet, policy)

    secret = b"full-package-secret32bytes!!"
    pkg = packager.package(policy_ref=policy, secret=secret)
    assert all(isinstance(item, ComplianceEvidenceItem) for item in pkg.evidence_items)
    assert len(pkg.evidence_items) > 0
    assert verify_package(pkg, secret) is True
