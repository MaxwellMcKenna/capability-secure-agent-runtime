"""
Tests for cross-peer proof and settlement bundle.
"""
import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore, sign_attestation, verify_attestation
from agent_environment_lab.ai_native.proof_model import Proof, create_proof, Evidence
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.cross_peer_proof_and_settlement_bundle import (
    CrossPeerSettlementBundle,
    CrossPeerPolicy,
    SettlementState,
    SettlementEvent,
    EscrowError,
    InvalidCapabilityError,
    SettlementStateError,
    ProofVerificationError,
)


def _temp_db() -> str:
    return tempfile.mktemp(suffix=".db")


class TestCrossPeerSettlementBundle(unittest.TestCase):
    def setUp(self):
        self.contract_store = ContractStore(_temp_db())
        self.escrow_ledger = EscrowLedger()
        self.verifier_mesh = VerifierMesh()
        self.attestation_store = VerifierAttestationStore()
        self.causal_ledger = CausalLedger(_temp_db())
        self.dispute_resolver = DisputeResolver()

        self.bundle = CrossPeerSettlementBundle(
            contract_store=self.contract_store,
            escrow_ledger=self.escrow_ledger,
            verifier_mesh=self.verifier_mesh,
            attestation_store=self.attestation_store,
            causal_ledger=self.causal_ledger,
            dispute_resolver=self.dispute_resolver,
        )
        # Setup accounts for buyer and seller
        self.escrow_ledger.create_account("buyer1", 100)
        self.escrow_ledger.create_account("seller1", 0)
        # Create a simple always-pass verifier
        self.verifier_mesh.register(
            VerifierSpec(
                verifier_id="pass_verifier",
                name="pass_verifier",
                verifier_type="static_check",
                check_data="true",
            )
        )
        self.policy = CrossPeerPolicy(
            required_capabilities=["basic_trade"],
            verifier_ids=["pass_verifier"],
            verifier_secrets={"pass_verifier": b"secret"},
            dispute_authority="disputer",
            resolve_authority="resolver",
        )

    def test_successful_flow(self):
        # propose
        contract = self.bundle.propose_contract(
            requester_id="buyer1",
            provider_id="seller1",
            task="deliver report",
            price=50.0,
            verifier_ids=self.policy.verifier_ids,
        )
        self.assertIsNotNone(contract)
        self.assertEqual(contract.state, "draft")
        self.assertEqual(self.bundle.get_settlement_state(contract.contract_id), SettlementState.PROPOSED)

        # accept and escrow
        hold = self.bundle.accept_and_escrow(
            contract.contract_id,
            policy=self.policy,
            buyer_capability="basic_trade",
            seller_capability="basic_trade",
        )
        self.assertIsNotNone(hold)
        self.assertEqual(hold.status, "held")
        self.assertEqual(self.bundle.get_settlement_state(contract.contract_id), SettlementState.ESCROWED)

        # create a proof
        proof = create_proof("work completed", scope_kind="settlement")
        evidence = Evidence(description="output hash", data={"hash": "abc123"})
        proof.add_evidence(evidence)
        proof.start_verification()

        self.bundle.submit_proof(contract.contract_id, proof)
        self.assertEqual(self.bundle.get_settlement_state(contract.contract_id), SettlementState.PROOFS_SUBMITTED)

        # verify
        attestations = self.bundle.verify_and_attest(contract.contract_id, self.policy)
        self.assertTrue(len(attestations) > 0)
        self.assertTrue(all(a.passed for a in attestations))
        self.assertEqual(self.bundle.get_settlement_state(contract.contract_id), SettlementState.VERIFIED)

        # settle
        released = self.bundle.settle(contract.contract_id)
        self.assertEqual(released.status, "released")
        self.assertEqual(self.bundle.get_settlement_state(contract.contract_id), SettlementState.SETTLED)
        # seller should have received money
        self.assertEqual(self.escrow_ledger.balance("seller1"), 50)

        # events
        events = self.bundle.get_events(contract.contract_id)
        self.assertEqual(len(events), 5)  # proposed -> escrowed -> proofs_submitted -> verified -> settled

    def test_insufficient_funds(self):
        # buyer2 with low balance
        self.escrow_ledger.create_account("buyer2", 10)
        self.escrow_ledger.create_account("seller2", 0)
        contract = self.bundle.propose_contract(
            requester_id="buyer2",
            provider_id="seller2",
            task="expensive task",
            price=100.0,
        )
        with self.assertRaises(EscrowError):
            self.bundle.accept_and_escrow(
                contract.contract_id,
                policy=self.policy,
                buyer_capability="basic_trade",
                seller_capability="basic_trade",
            )
        # state still PROPOSED
        self.assertEqual(self.bundle.get_settlement_state(contract.contract_id), SettlementState.PROPOSED)

    def test_missing_capability(self):
        contract = self.bundle.propose_contract(
            requester_id="buyer1",
            provider_id="seller1",
            task="task",
            price=10,
        )
        with self.assertRaises(InvalidCapabilityError):
            self.bundle.accept_and_escrow(
                contract.contract_id,
                policy=self.policy,
                buyer_capability="no_trade",
                seller_capability="no_trade",
            )

    def test_dispute_and_resolution(self):
        contract = self.bundle.propose_contract(
            requester_id="buyer1",
            provider_id="seller1",
            task="dispute prone task",
            price=30,
        )
        self.bundle.accept_and_escrow(
            contract.contract_id,
            policy=self.policy,
            buyer_capability="basic_trade",
        )
        proof = create_proof("incomplete work", scope_kind="settlement")
        self.bundle.submit_proof(contract.contract_id, proof)
        # verify fails because proof not really verified; but we can still dispute after proofs submitted
        # Let's raise dispute
        case = self.bundle.dispute(
            contract.contract_id,
            claim="work not done",
            claimant="buyer1",
            policy=self.policy,
        )
        self.assertIsNotNone(case)
        self.assertEqual(self.bundle.get_settlement_state(contract.contract_id), SettlementState.DISPUTED)

        # Resolve in favor of buyer (refund)
        resolution_id = self.bundle.resolve_dispute(
            contract.contract_id,
            outcome="claimant_wins",
            reason="verified",
            policy=self.policy,
        )
        self.assertIsNotNone(resolution_id)
        # Escrow should be refunded to buyer
        self.assertEqual(self.escrow_ledger.balance("buyer1"), 100)  # original balance after refund
        self.assertEqual(self.bundle.get_settlement_state(contract.contract_id), SettlementState.RESOLVED)

    def test_serialization_of_policy(self):
        # Ensure CrossPeerPolicy can be serialized
        p = CrossPeerPolicy(
            required_capabilities=["x"],
            verifier_ids=["v"],
            verifier_secrets={"v": b"123456"},
        )
        asdict = {
            "required_capabilities": ["x"],
            "verifier_ids": ["v"],
            "verifier_secrets": {"v": b"123456"},
            "dispute_authority": "",
            "resolve_authority": "",
            "additional_policy": {},
        }
        self.assertEqual(asdict, p.__dict__)

    def test_edge_case_double_verify(self):
        contract = self.bundle.propose_contract("buyer1", "seller1", "task", 10)
        self.bundle.accept_and_escrow(contract.contract_id, self.policy, "basic_trade")
        proof = create_proof("done")
        self.bundle.submit_proof(contract.contract_id, proof)
        self.bundle.verify_and_attest(contract.contract_id, self.policy)
        # Attempting to verify again should fail because state is now VERIFIED
        with self.assertRaises(SettlementStateError):
            self.bundle.verify_and_attest(contract.contract_id, self.policy)

    def tearDown(self):
        self.bundle.close()


if __name__ == "__main__":
    unittest.main()
