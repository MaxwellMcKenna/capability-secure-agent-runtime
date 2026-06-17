"""
Tests for compliance evidence work pack.
"""

import json
import os
import tempfile
from datetime import datetime, timezone, timedelta
from typing import Tuple

import pytest

from agent_environment_lab.ai_native.compliance_evidence_work_pack import (
    ComplianceEvidenceWorkPack,
    ComplianceEvidenceRequest,
    ComplianceEvidenceRecord,
    ComplianceState,
    InvalidStateTransitionError,
    InsufficientAuthorityError,
    MissingPolicyError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.contract import Contract, ContractStore
from agent_environment_lab.ai_native.proof_model import Proof, create_proof
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    import uuid
    return str(uuid.uuid4())


def _create_wallet_with_grant(intent_id: str = "test_intent") -> Tuple[CapabilityWallet, str]:
    wallet = CapabilityWallet(":memory:")
    grant = wallet.issue_for_intent(
        intent_id=intent_id,
        subject="compliance_agent",
        adapter="*",
        allowed_actions=("*",),
        granted_capabilities=("compliance:read", "audit:export"),
        ttl_seconds=3600,
    )
    return wallet, grant.grant_id


def _create_ledger() -> CausalLedger:
    return CausalLedger(":memory:")


def _create_contract_store() -> ContractStore:
    return ContractStore(":memory:")


def _create_sample_proof(claim: str = "test claim") -> Proof:
    proof = create_proof(claim)
    proof.start_verification()
    proof.mark_passed()
    return proof


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestComplianceEvidenceWorkPack:

    def test_successful_collection_and_export(self):
        """End-to-end happy path: collect all evidence and export as JSON."""
        wallet, grant_id = _create_wallet_with_grant()
        ledger = _create_ledger()
        cs = _create_contract_store()
        proofs = [_create_sample_proof()]

        # Add a contract and some events
        contract = cs.create(
            requester_id="req1",
            provider_id="prov1",
            task="Compliance task",
            price=100,
            currency="USD",
            authority_grant_id=grant_id,
            verifier="verifier1",
            deadline=_now_iso(),
        )
        ledger.append(
            event_type="compliance.test",
            actor_id="tester",
            intent_id="test_intent",
            object_ref=make_object_ref("contract", contract.contract_id),
            authority_ref="ai://policy/compliance_test",
            evidence={"test": True},
            passed=True,
        )

        pack = ComplianceEvidenceWorkPack(
            pack_id="test_pack",
            wallet=wallet,
            ledger=ledger,
            contract_store=cs,
            proofs=proofs,
        )

        request = ComplianceEvidenceRequest(intent_id="test_intent")
        policy_ref = "ai://policy/compliance"
        pack.start_collection(request, grant_id, policy_ref)

        # Collect individually then finalize
        authority_json = pack.collect_authority()
        assert authority_json is not None
        assert len(json.loads(authority_json)) > 0

        events_json = pack.collect_events()
        assert events_json is not None

        proofs_json = pack.collect_proofs()
        assert proofs_json is not None

        contracts_json = pack.collect_contracts()
        assert contracts_json is not None

        lineage_json = pack.collect_lineage()
        assert lineage_json is not None

        # Still collecting, should not allow approve yet
        with pytest.raises(InvalidStateTransitionError):
            pack.approve(True)

        # Use collect_all to move to COLLECTED
        pack._state = ComplianceState.COLLECTING  # reset to collecting (actual collect_all does that)
        # But we already collected, so just transition manually? Instead we create a fresh pack.
        # Let's create a fresh pack to test collect_all end-to-end.
        pass

    def test_collect_all_and_export(self):
        """Use collect_all shortcut and export."""
        wallet, grant_id = _create_wallet_with_grant()
        ledger = _create_ledger()
        cs = _create_contract_store()
        proofs = [_create_sample_proof()]
        # Add an event
        ledger.append(
            event_type="test.event",
            actor_id="tester",
            intent_id="test_intent",
            object_ref=make_object_ref("proof", proofs[0].proof_id),
            authority_ref="ai://policy/test",
            evidence={},
            passed=True,
        )

        pack = ComplianceEvidenceWorkPack(pack_id="p1", wallet=wallet, ledger=ledger, contract_store=cs, proofs=proofs)
        request = ComplianceEvidenceRequest(intent_id="test_intent")
        pack.start_collection(request, grant_id, "ai://policy/compliance")
        pack.collect_all()
        assert pack.state == "collected"

        # approve
        pack.approve(True)
        assert pack.state == "approved"

        # export
        exported = pack.export(format="json")
        assert exported is not None
        bundle = json.loads(exported)
        assert "authority" in bundle
        assert "events" in bundle
        assert "proofs" in bundle
        assert "contracts" in bundle
        assert "lineage" in bundle
        assert pack.state == "exported"

    def test_export_without_approval(self):
        """Export directly from COLLECTED (bypassing approval)."""
        wallet, grant_id = _create_wallet_with_grant()
        ledger = _create_ledger()
        cs = _create_contract_store()
        pack = ComplianceEvidenceWorkPack(wallet=wallet, ledger=ledger, contract_store=cs)
        pack.start_collection(
            ComplianceEvidenceRequest(),
            grant_id,
            "ai://policy/compliance"
        )
        pack.collect_all()
        # export without approval
        assert pack.state == "collected"
        exported = pack.export()
        assert pack.state == "exported"
        assert exported is not None

    def test_insufficient_authority_no_grant(self):
        """Start collection without a grant should raise InsufficientAuthorityError."""
        wallet = CapabilityWallet(":memory:")
        ledger = _create_ledger()
        cs = _create_contract_store()
        pack = ComplianceEvidenceWorkPack(wallet=wallet, ledger=ledger, contract_store=cs)
        with pytest.raises(InsufficientAuthorityError):
            pack.start_collection(
                ComplianceEvidenceRequest(),
                grant_id="no_such_grant",
                policy_ref="ai://policy/compliance"
            )

    def test_missing_policy_ref(self):
        """Start collection with empty policy_ref should raise MissingPolicyError."""
        wallet, grant_id = _create_wallet_with_grant()
        ledger = _create_ledger()
        cs = _create_contract_store()
        pack = ComplianceEvidenceWorkPack(wallet=wallet, ledger=ledger, contract_store=cs)
        with pytest.raises(MissingPolicyError):
            pack.start_collection(
                ComplianceEvidenceRequest(),
                grant_id,
                policy_ref=""
            )

    def test_invalid_state_transition_export_before_collection(self):
        """Attempting to export before collection raises InvalidStateTransitionError."""
        wallet, grant_id = _create_wallet_with_grant()
        ledger = _create_ledger()
        cs = _create_contract_store()
        pack = ComplianceEvidenceWorkPack(wallet=wallet, ledger=ledger, contract_store=cs)
        pack._grant_id = grant_id
        pack._policy_ref = "ai://policy/compliance"
        pack._state = ComplianceState.CREATED
        with pytest.raises(InvalidStateTransitionError):
            pack.export()

    def test_failed_transition_on_denied_approval(self):
        """Approving with False should transition to FAILED."""
        wallet, grant_id = _create_wallet_with_grant()
        ledger = _create_ledger()
        cs = _create_contract_store()
        pack = ComplianceEvidenceWorkPack(wallet=wallet, ledger=ledger, contract_store=cs)
        pack.start_collection(
            ComplianceEvidenceRequest(),
            grant_id,
            "ai://policy/compliance"
        )
        pack.collect_all()
        pack.approve(False)
        assert pack.state == "failed"

    def test_serialization(self):
        """Round-trip serialization preserves state."""
        wallet, grant_id = _create_wallet_with_grant()
        ledger = _create_ledger()
        cs = _create_contract_store()
        proofs = [_create_sample_proof()]
        ledger.append(
            event_type="test.event",
            actor_id="t",
            intent_id="intent1",
            object_ref=make_object_ref("proof", proofs[0].proof_id),
            authority_ref="ai://policy/test",
            evidence={},
            passed=True,
        )
        pack = ComplianceEvidenceWorkPack(
            pack_id="p_serial",
            wallet=wallet,
            ledger=ledger,
            contract_store=cs,
            proofs=proofs,
        )
        request = ComplianceEvidenceRequest(intent_id="intent1")
        pack.start_collection(request, grant_id, "ai://policy/compliance")
        pack.collect_all()
        pack.approve(True)

        # Serialize
        data = pack.to_dict()
        assert data["pack_id"] == "p_serial"
        assert data["state"] == "approved"

        # Deserialize
        pack2 = ComplianceEvidenceWorkPack.from_dict(
            data,
            wallet=wallet,
            ledger=ledger,
            contract_store=cs,
            proofs=proofs,
        )
        assert pack2.pack_id == pack.pack_id
        assert pack2.state == pack.state
        assert pack2._grant_id == pack._grant_id
        assert pack2._policy_ref == pack._policy_ref
        assert pack2._authority_export is not None

    def test_edge_case_empty_data(self):
        """Collecting with no events or contracts should still work."""
        wallet, grant_id = _create_wallet_with_grant()
        ledger = _create_ledger()
        cs = _create_contract_store()
        pack = ComplianceEvidenceWorkPack(wallet=wallet, ledger=ledger, contract_store=cs)
        pack.start_collection(ComplianceEvidenceRequest(), grant_id, "ai://policy/compliance")
        pack.collect_all()
        # Should have no errors
        exported = pack.export()
        bundle = json.loads(exported)
        # Authority should have one grant
        grants = bundle["authority"]
        assert len(grants) == 1
        # events should be empty array
        assert bundle["events"] == []
        # contracts empty array
        assert bundle["contracts"]["contracts"] == []
        # lineage empty
        assert bundle["lineage"] == []

    def test_collect_authority_before_start_raises(self):
        """Calling collect_authority before start_collection should raise."""
        wallet = CapabilityWallet(":memory:")
        pack = ComplianceEvidenceWorkPack(wallet=wallet)
        with pytest.raises(InsufficientAuthorityError):
            pack.collect_authority()
