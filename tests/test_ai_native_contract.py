"""
Tests for Contract Runtime v0.
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native.contract import (
    Contract,
    ContractEvent,
    ContractProof,
    ContractStore,
    VALID_STATES,
    TRANSITIONS,
)


class TestContractStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmpdir, "test_contracts.db")
        self.store = ContractStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        os.rmdir(self.tmpdir)

    def _create_draft(self) -> Contract:
        return self.store.create_draft(
            requester_id="alice",
            provider_id="bob",
            task="compute pi",
            price=100.0,
            currency="USD",
            verifier="charlie",
            deadline="2025-12-31T23:59:59Z",
            metadata={"priority": "high"},
        )

    def test_create_draft(self) -> None:
        c = self._create_draft()
        self.assertEqual(c.state, "draft")
        self.assertEqual(c.requester_id, "alice")
        self.assertEqual(c.provider_id, "bob")
        self.assertEqual(c.task, "compute pi")
        self.assertEqual(c.price, 100.0)
        self.assertEqual(c.currency, "USD")
        self.assertEqual(c.verifier, "charlie")
        self.assertEqual(c.deadline, "2025-12-31T23:59:59Z")
        self.assertEqual(c.metadata, {"priority": "high"})
        self.assertTrue(len(c.contract_id) > 0)
        self.assertTrue(len(c.created_at) > 0)

    def test_create_draft_with_explicit_id(self) -> None:
        c = self.store.create_draft(
            requester_id="alice",
            provider_id="bob",
            task="test",
            contract_id="my-contract-1",
        )
        self.assertEqual(c.contract_id, "my-contract-1")

    def test_create_draft_duplicate_id_raises(self) -> None:
        self.store.create_draft(
            requester_id="alice",
            provider_id="bob",
            task="test",
            contract_id="dup",
        )
        with self.assertRaises(ValueError):
            self.store.create_draft(
                requester_id="alice",
                provider_id="bob",
                task="test",
                contract_id="dup",
            )

    def test_get_and_require(self) -> None:
        c = self._create_draft()
        fetched = self.store.get(c.contract_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.contract_id, c.contract_id)

        required = self.store.require(c.contract_id)
        self.assertEqual(required.contract_id, c.contract_id)

    def test_get_nonexistent(self) -> None:
        self.assertIsNone(self.store.get("nonexistent"))

    def test_require_nonexistent_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.store.require("nonexistent")

    def test_list(self) -> None:
        c1 = self._create_draft()
        c2 = self.store.create_draft(
            requester_id="alice", provider_id="carol", task="task2"
        )
        all_contracts = self.store.list()
        self.assertEqual(len(all_contracts), 2)

        drafts = self.store.list(state="draft")
        self.assertEqual(len(drafts), 2)

        offered = self.store.list(state="offered")
        self.assertEqual(len(offered), 0)

    def test_successful_lifecycle(self) -> None:
        c = self._create_draft()
        self.assertEqual(c.state, "draft")

        c = self.store.offer(c.contract_id)
        self.assertEqual(c.state, "offered")

        c = self.store.accept(c.contract_id)
        self.assertEqual(c.state, "accepted")

        c = self.store.start(c.contract_id)
        self.assertEqual(c.state, "running")

        c = self.store.submit_proof(c.contract_id, {"result": 3.14})
        self.assertEqual(c.state, "proof_submitted")

        c = self.store.mark_verified(c.contract_id)
        self.assertEqual(c.state, "verified")

        c = self.store.settle(c.contract_id)
        self.assertEqual(c.state, "settled")

    def test_invalid_transition_raises(self) -> None:
        c = self._create_draft()
        # Cannot go directly from draft to running
        with self.assertRaises(ValueError):
            self.store.start(c.contract_id)

    def test_invalid_transition_from_settled(self) -> None:
        c = self._create_draft()
        self.store.offer(c.contract_id)
        self.store.accept(c.contract_id)
        self.store.start(c.contract_id)
        self.store.submit_proof(c.contract_id, {"result": "ok"})
        self.store.mark_verified(c.contract_id)
        self.store.settle(c.contract_id)
        # Cannot transition from settled
        with self.assertRaises(ValueError):
            self.store.reject(c.contract_id)

    def test_reject_path(self) -> None:
        c = self._create_draft()
        c = self.store.reject(c.contract_id, reason="not needed")
        self.assertEqual(c.state, "rejected")
        evts = self.store.events(c.contract_id)
        reject_events = [e for e in evts if e.kind == "contract.rejected"]
        self.assertEqual(len(reject_events), 1)
        self.assertEqual(reject_events[0].data.get("reason"), "not needed")

    def test_revoke_path(self) -> None:
        c = self._create_draft()
        c = self.store.offer(c.contract_id)
        c = self.store.revoke(c.contract_id, reason="withdrawn")
        self.assertEqual(c.state, "revoked")

    def test_fail_path(self) -> None:
        c = self._create_draft()
        self.store.offer(c.contract_id)
        self.store.accept(c.contract_id)
        self.store.start(c.contract_id)
        c = self.store.fail(c.contract_id, reason="timeout")
        self.assertEqual(c.state, "failed")

    def test_dispute_path(self) -> None:
        c = self._create_draft()
        self.store.offer(c.contract_id)
        self.store.accept(c.contract_id)
        self.store.start(c.contract_id)
        c = self.store.dispute(c.contract_id, reason="disagreement")
        self.assertEqual(c.state, "disputed")

    def test_dispute_then_verified(self) -> None:
        c = self._create_draft()
        self.store.offer(c.contract_id)
        self.store.accept(c.contract_id)
        self.store.start(c.contract_id)
        self.store.submit_proof(c.contract_id, {"proof": "x"})
        self.store.dispute(c.contract_id, reason="challenge")
        c = self.store.mark_verified(c.contract_id)
        self.assertEqual(c.state, "verified")

    def test_dispute_then_failed(self) -> None:
        c = self._create_draft()
        self.store.offer(c.contract_id)
        self.store.accept(c.contract_id)
        self.store.start(c.contract_id)
        self.store.submit_proof(c.contract_id, {"proof": "x"})
        self.store.dispute(c.contract_id)
        c = self.store.fail(c.contract_id, reason="failed verification")
        self.assertEqual(c.state, "failed")

    def test_events_are_appended(self) -> None:
        c = self._create_draft()
        self.store.offer(c.contract_id)
        self.store.accept(c.contract_id)
        self.store.start(c.contract_id)
        self.store.submit_proof(c.contract_id, {"result": "ok"})
        self.store.mark_verified(c.contract_id)
        self.store.settle(c.contract_id)

        evts = self.store.events(c.contract_id)
        kinds = [e.kind for e in evts]
        self.assertIn("contract.created", kinds)
        self.assertIn("contract.offered", kinds)
        self.assertIn("contract.accepted", kinds)
        self.assertIn("contract.running", kinds)
        self.assertIn("contract.proof_submitted", kinds)
        self.assertIn("contract.verified", kinds)
        self.assertIn("contract.settled", kinds)

    def test_proofs_stored_and_retrieved(self) -> None:
        c = self._create_draft()
        self.store.offer(c.contract_id)
        self.store.accept(c.contract_id)
        self.store.start(c.contract_id)
        self.store.submit_proof(c.contract_id, {"result": 42}, passed=True)

        proofs = self.store.proofs(c.contract_id)
        self.assertEqual(len(proofs), 1)
        self.assertEqual(proofs[0].proof, {"result": 42})
        self.assertTrue(proofs[0].passed)

    def test_proof_without_passed(self) -> None:
        c = self._create_draft()
        self.store.offer(c.contract_id)
        self.store.accept(c.contract_id)
        self.store.start(c.contract_id)
        self.store.submit_proof(c.contract_id, {"data": "test"})

        proofs = self.store.proofs(c.contract_id)
        self.assertEqual(len(proofs), 1)
        self.assertIsNone(proofs[0].passed)

    def test_persistence_across_restart(self) -> None:
        c = self._create_draft()
        self.store.offer(c.contract_id)
        self.store.accept(c.contract_id)
        self.store.start(c.contract_id)
        self.store.submit_proof(c.contract_id, {"result": "ok"})
        self.store.mark_verified(c.contract_id)
        self.store.settle(c.contract_id)

        # Close and reopen store
        self.store.close()
        self.store = ContractStore(self.db_path)

        fetched = self.store.require(c.contract_id)
        self.assertEqual(fetched.state, "settled")

        evts = self.store.events(c.contract_id)
        self.assertGreater(len(evts), 0)

        proofs = self.store.proofs(c.contract_id)
        self.assertEqual(len(proofs), 1)

    def test_all_valid_states_covered(self) -> None:
        expected_states = {
            "draft", "offered", "accepted", "running", "proof_submitted",
            "verified", "settled", "rejected", "failed", "revoked", "disputed",
        }
        self.assertEqual(VALID_STATES, expected_states)

    def test_transition_map_completeness(self) -> None:
        # Every state except terminal ones should have at least one outgoing transition
        for state in VALID_STATES:
            if state in ("settled", "rejected", "failed", "revoked"):
                self.assertEqual(
                    TRANSITIONS[state], set(),
                    f"Terminal state '{state}' should have no outgoing transitions",
                )
            else:
                self.assertGreater(
                    len(TRANSITIONS[state]), 0,
                    f"Non-terminal state '{state}' should have at least one outgoing transition",
                )


if __name__ == "__main__":
    unittest.main()
