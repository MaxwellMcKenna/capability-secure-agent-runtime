"""
Tests for Agent Handshake Protocol v2.
"""
import json
import tempfile
import os
from typing import Optional
from unittest import TestCase

from agent_environment_lab.ai_native.agent_port import (
    AgentPort,
    InProcessAgentTransport,
)
from agent_environment_lab.ai_native.agent_handshake_protocol_v2 import (
    HandshakeEngine,
    HandshakeProposal,
    HandshakeRecord,
    HandshakeState,
    HandshakeNotFoundError,
    InvalidStateTransitionError,
    PolicyDeniedError,
    DuplicateHandshakeError,
    InvalidMessageError,
)


class TestAgentHandshakeProtocolV2(TestCase):
    def setUp(self):
        # Shared in-process transport so both engines can communicate
        self.transport = InProcessAgentTransport()
        self.port_a = AgentPort(transport=self.transport)
        self.port_b = AgentPort(transport=self.transport)

        # Register agents with secrets
        self.port_a.register_agent("alice", b"alice-secret-32bytes-key!**")
        self.port_b.register_agent("bob", b"bob-secret-32bytes-key!**!")

        # Cross-register secrets so each port can verify messages from the other
        self.port_b.register_agent("alice", b"alice-secret-32bytes-key!**")
        self.port_a.register_agent("bob", b"bob-secret-32bytes-key!**!")

        # Default policies: accept all
        self.engine_alice = HandshakeEngine(
            agent_id="alice",
            agent_port=self.port_a,
            db_path=":memory:",
        )
        self.engine_bob = HandshakeEngine(
            agent_id="bob",
            agent_port=self.port_b,
            db_path=":memory:",
        )

    # ------------------------------------------------------------------
    # Helper: process all pending messages for a given engine
    # ------------------------------------------------------------------

    def _process_engine(self, engine: HandshakeEngine) -> None:
        envelopes = engine._agent_port.receive_verified(engine.agent_id)
        for env in envelopes:
            engine.handle_message(env)
        # Clear after processing (optional)
        engine._agent_port._transport._mailboxes[engine.agent_id] = []

    def _deliver_all(self) -> None:
        self._process_engine(self.engine_alice)
        self._process_engine(self.engine_bob)

    # ------------------------------------------------------------------
    # Success cases
    # ------------------------------------------------------------------

    def test_successful_handshake(self):
        proposal = HandshakeProposal(
            initiator_id="alice",
            initiator_identity="ai://agent/alice",
            supported_protocols=["agent_port", "contract"],
            capabilities=["ai://capability/nlp"],
            policies=["ai://policy/deny-high-risk"],
            privacy_level="internal",
            proof_requirements=[{"type": "identity"}],
            cost_estimate=5.0,
            failure_handling="retry",
        )

        # Alice initiates
        rec = self.engine_alice.start_handshake("bob", proposal)
        self.assertEqual(rec.state, HandshakeState.PROPOSED.value)
        self.assertEqual(rec.initiator_id, "alice")
        self.assertEqual(rec.responder_id, "bob")
        self.assertIsNotNone(rec.proposal)

        # Messages are not delivered yet; now deliver to Bob
        self._deliver_all()

        # Bob should now have an ACCEPTED record
        bob_records = self.engine_bob.list_records(initiator_id="alice")
        self.assertEqual(len(bob_records), 1)
        bob_rec = bob_records[0]
        self.assertEqual(bob_rec.state, HandshakeState.ACCEPTED.value)
        self.assertIsNotNone(bob_rec.accepted_proposal)

        # Deliver Bob's response back to Alice
        self._process_engine(self.engine_alice)

        # Alice should now also be ACCEPTED
        alice_record = self.engine_alice.get_record(rec.handshake_id)
        self.assertEqual(alice_record.state, HandshakeState.ACCEPTED.value)
        self.assertIsNotNone(alice_record.accepted_proposal)

    # ------------------------------------------------------------------
    # Denial / rejection
    # ------------------------------------------------------------------

    def test_responder_rejection_due_to_policy(self):
        # Bob's policy always denies
        def deny_all(proposal, token, ctx):
            return False

        engine_bob_strict = HandshakeEngine(
            agent_id="bob",
            agent_port=self.port_b,
            policy_fn=deny_all,
            db_path=":memory:",
        )

        proposal = HandshakeProposal(
            initiator_id="alice",
            initiator_identity="ai://agent/alice",
            supported_protocols=["agent_port"],
        )

        rec = self.engine_alice.start_handshake("bob", proposal)
        self._process_engine(self.engine_alice)  # no effect (alice already sent)
        self._process_engine(engine_bob_strict)

        # Bob's record should be REJECTED
        bob_recs = engine_bob_strict.list_records(initiator_id="alice")
        self.assertEqual(len(bob_recs), 1)
        self.assertEqual(bob_recs[0].state, HandshakeState.REJECTED.value)

        # Alice should receive reject
        self._process_engine(self.engine_alice)
        alice_rec = self.engine_alice.get_record(rec.handshake_id)
        self.assertEqual(alice_rec.state, HandshakeState.REJECTED.value)
        self.assertIn("Policy", alice_rec.rejection_reason)

    def test_initiator_policy_blocks_send(self):
        # Alice's policy blocks the proposal from being sent
        def block_all(proposal, token, ctx):
            return False

        engine_alice_strict = HandshakeEngine(
            agent_id="alice",
            agent_port=self.port_a,
            policy_fn=block_all,
            db_path=":memory:",
        )

        proposal = HandshakeProposal(
            initiator_id="alice",
            initiator_identity="ai://agent/alice",
        )
        with self.assertRaises(PolicyDeniedError):
            engine_alice_strict.start_handshake("bob", proposal)

        # No record should exist
        self.assertEqual(
            len(engine_alice_strict.list_records()), 0
        )

    # ------------------------------------------------------------------
    # Idempotency / duplicate
    # ------------------------------------------------------------------

    def test_duplicate_propose_ignored(self):
        proposal = HandshakeProposal(
            initiator_id="alice",
            initiator_identity="ai://agent/alice",
        )
        rec = self.engine_alice.start_handshake("bob", proposal)

        # Simulate duplicate delivery: we manually call B's handle with same propose
        # First delivery
        self._deliver_all()
        bob_rec = self.engine_bob.list_records(initiator_id="alice")[0]
        self.assertEqual(bob_rec.state, HandshakeState.ACCEPTED.value)

        # Send a duplicate propose with the same handshake_id
        # Bob should just ignore it (no state change, no error)
        self.engine_bob.handle_message(
            self.port_a.send(  # send from alice again (simulate)
                sender_id="alice",
                recipient_id="bob",
                message_type="handshake_v2.propose",
                payload={
                    "handshake_id": rec.handshake_id,
                    "initiator_id": "alice",
                    "proposal": proposal.to_dict(),
                },
            )
        )
        bob_rec2 = self.engine_bob.get_record(rec.handshake_id)
        self.assertEqual(bob_rec2.state, HandshakeState.ACCEPTED.value)

    # ------------------------------------------------------------------
    # Unknown handshake ID
    # ------------------------------------------------------------------

    def test_unknown_handshake_response_ignored(self):
        # Send a random accept message for a handshake that doesn't exist
        self.engine_alice.handle_message(
            self.port_b.send(
                sender_id="bob",
                recipient_id="alice",
                message_type="handshake_v2.accept",
                payload={
                    "handshake_id": "does-not-exist",
                    "responder_id": "bob",
                    "accepted_proposal": {},
                },
            )
        )
        # Should not create any record
        self.assertEqual(
            len(self.engine_alice.list_records()), 0
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def test_record_to_dict_and_back(self):
        proposal = HandshakeProposal(
            initiator_id="alice",
            initiator_identity="ai://agent/alice",
            supported_protocols=["agent_port"],
            capabilities=["ai://capability/nlp"],
            policies=["ai://policy/p1"],
            privacy_level="public",
            proof_requirements=[{"type": "identity"}],
            cost_estimate=3.5,
            failure_handling="abort",
        )
        rec = self.engine_alice.start_handshake("bob", proposal)
        data = rec.to_dict()

        # Recreate
        restored = HandshakeRecord.from_dict(data)
        self.assertEqual(restored.handshake_id, rec.handshake_id)
        self.assertEqual(restored.initiator_id, "alice")
        self.assertEqual(restored.state, HandshakeState.PROPOSED.value)
        self.assertDictEqual(restored.proposal, proposal.to_dict())

    def test_proposal_to_dict_and_back(self):
        orig = HandshakeProposal(
            initiator_id="alice",
            initiator_identity="ai://agent/alice",
            supported_protocols=["p1", "p2"],
            capabilities=["c1"],
            policies=["pol1"],
            privacy_level="secret",
            proof_requirements=[{"type": "x", "level": 5}],
            cost_estimate=10.0,
            failure_handling="escalate",
        )
        data = orig.to_dict()
        restored = HandshakeProposal.from_dict(data)
        self.assertEqual(restored.capabilities, ["c1"])
        self.assertEqual(restored.privacy_level, "secret")

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_missing_handshake_id_in_propose_raises(self):
        with self.assertRaises(InvalidMessageError):
            self.engine_bob.handle_message(
                self.port_a.send(
                    sender_id="alice",
                    recipient_id="bob",
                    message_type="handshake_v2.propose",
                    payload={},  # no handshake_id
                )
            )

    def test_handshake_id_mismatch(self):
        # initiator_id in payload does not match sender
        with self.assertRaises(InvalidMessageError):
            self.engine_bob.handle_message(
                self.port_a.send(
                    sender_id="alice",
                    recipient_id="bob",
                    message_type="handshake_v2.propose",
                    payload={
                        "handshake_id": "hs1",
                        "initiator_id": "eve",  # wrong
                        "proposal": {"initiator_id": "eve"},
                    },
                )
            )

    def test_duplicate_handshake_id_creation(self):
        proposal = HandshakeProposal(
            initiator_id="alice",
            initiator_identity="ai://agent/alice",
        )
        self.engine_alice.start_handshake("bob", proposal, handshake_id="dup")
        with self.assertRaises(DuplicateHandshakeError):
            self.engine_alice.start_handshake("bob", proposal, handshake_id="dup")

    def test_invalid_state_transition_ignored_on_record_manually(self):
        rec = HandshakeRecord(
            handshake_id="t",
            initiator_id="a",
            responder_id="b",
            state=HandshakeState.ACCEPTED.value,
        )
        with self.assertRaises(InvalidStateTransitionError):
            rec.transition(HandshakeState.PROPOSED)

    def test_capability_token_passed_to_policy(self):
        captured_token = []

        def policy(proposal, token, ctx):
            captured_token.append(token)
            return True

        engine = HandshakeEngine(
            agent_id="bob",
            agent_port=self.port_b,
            policy_fn=policy,
        )
        # We'll send a propose that includes capability_token in payload
        self.engine_bob = engine  # use our test bob engine
        # Actually we need to simulate the propose with token in payload
        self.engine_alice.start_handshake(
            "bob",
            HandshakeProposal(initiator_id="alice", initiator_identity="ai://agent/alice"),
            capability_token="cap123",
        )
        self._deliver_all()
        self.assertIn("cap123", captured_token)

    def test_proof_context_passed_to_policy(self):
        ctx_capture = []

        def policy(proposal, token, ctx):
            ctx_capture.append(ctx)
            return True

        engine = HandshakeEngine(
            agent_id="bob",
            agent_port=self.port_b,
            policy_fn=policy,
        )
        self.engine_alice.start_handshake(
            "bob",
            HandshakeProposal(initiator_id="alice", initiator_identity="ai://agent/alice"),
            proof_context={"evidence": "proof123"},
        )
        self._process_engine(engine)
        self.assertEqual(ctx_capture[0].get("evidence"), "proof123")
