"""
Tests for sdk_interop_vectors and policy-gated SDK operations.
Uses unittest for compatibility with the conformance runner.
"""

import unittest
import json
import tempfile
import os

from agent_environment_lab.ai_native.sdk_interop_vectors import (
    get_object_ref_vectors,
    get_protocol_envelope_vector,
    get_bundle_vector,
    get_proof_vector,
    _INTEROP_SECRET,
    _FIXED_ENVELOPE_ID,
    _FIXED_BUNDLE_ID,
)
from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    is_object_ref,
    ObjectRef,
    InvalidObjectRefError,
    UnknownKindError,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
    create_envelope,
    InvalidReferenceError,
)
from agent_environment_lab.ai_native.bundle import (
    bundle_to_dict,
    bundle_from_dict,
    bundle_hash,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    InvalidStateTransitionError,
)
from agent_environment_lab.ai_native.python_sdk import (
    AgentSDK,
    AgentConfig,
    InstrumentSDK,
    InstrumentConfig,
    VerifierSDK,
    VerifierConfig,
    StoreSDK,
    ProofSDK,
    EventSDK,
    PolicyRequiredError,
    set_policy_enforcement,
)
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh


class TestObjectRefVectors(unittest.TestCase):
    def test_valid_creation(self):
        for v in get_object_ref_vectors():
            if "expected_ref" not in v:
                continue
            ref = make_object_ref(v["kind"], v["object_id"])
            self.assertEqual(ref, v["expected_ref"],
                             f"create {v['kind']}/{v['object_id']}")

    def test_valid_parsing(self):
        for v in get_object_ref_vectors():
            if "expected_kind" not in v:
                continue
            parsed = parse_object_ref(v["ref"])
            self.assertEqual(parsed.kind, v["expected_kind"],
                             f"parse {v['ref']}")
            self.assertEqual(parsed.object_id, v["expected_object_id"],
                             f"parse {v['ref']}")

    def test_creation_errors(self):
        for v in get_object_ref_vectors():
            if not v.get("expect_make_error"):
                continue
            with self.assertRaises((UnknownKindError, ValueError)):
                make_object_ref(v["kind"], v["object_id"])

    def test_parsing_errors(self):
        for v in get_object_ref_vectors():
            if not v.get("expect_parse_error"):
                continue
            with self.assertRaises(InvalidObjectRefError):
                parse_object_ref(v["ref"])

    def test_is_object_ref_consistency(self):
        for v in get_object_ref_vectors():
            if "ref" not in v:
                continue
            if v.get("expect_parse_error"):
                self.assertFalse(is_object_ref(v["ref"]),
                                 f"expected invalid: {v['ref']}")
            else:
                self.assertTrue(is_object_ref(v["ref"]),
                                f"expected valid: {v['ref']}")


class TestProtocolEnvelopeVector(unittest.TestCase):
    def test_signature_reproduction(self):
        vec = get_protocol_envelope_vector()
        env_data = vec["envelope"]
        secret = bytes.fromhex(vec["secret_hex"])
        envelope = ProtocolEnvelope(
            envelope_id=env_data["envelope_id"],
            protocol=env_data["protocol"],
            message_type=env_data["message_type"],
            sender_ref=env_data["sender_ref"],
            recipient_ref=env_data["recipient_ref"],
            body=env_data["body"],
            object_refs=env_data["object_refs"],
            nonce=env_data["nonce"],
            created_at=env_data["created_at"],
            signature="",
        )
        signed = sign_envelope(envelope, secret)
        self.assertEqual(signed.signature, vec["expected_signature"],
                         "signature mismatch")

    def test_verify_correct_and_wrong(self):
        vec = get_protocol_envelope_vector()
        secret = bytes.fromhex(vec["secret_hex"])
        env_data = vec["envelope"]
        envelope = ProtocolEnvelope(
            envelope_id=env_data["envelope_id"],
            protocol=env_data["protocol"],
            message_type=env_data["message_type"],
            sender_ref=env_data["sender_ref"],
            recipient_ref=env_data["recipient_ref"],
            body=env_data["body"],
            object_refs=env_data["object_refs"],
            nonce=env_data["nonce"],
            created_at=env_data["created_at"],
            signature=vec["expected_signature"],
        )
        self.assertTrue(verify_envelope(envelope, secret),
                        "should verify with correct key")
        self.assertFalse(verify_envelope(envelope, b"wrong-secret-32-bytes-long-for-hmac!"),
                         "should fail with wrong key")

    def test_roundtrip_dict(self):
        vec = get_protocol_envelope_vector()
        env_data = vec["envelope"]
        envelope = ProtocolEnvelope(
            envelope_id=env_data["envelope_id"],
            protocol=env_data["protocol"],
            message_type=env_data["message_type"],
            sender_ref=env_data["sender_ref"],
            recipient_ref=env_data["recipient_ref"],
            body=env_data["body"],
            object_refs=env_data["object_refs"],
            nonce=env_data["nonce"],
            created_at=env_data["created_at"],
            signature=vec["expected_signature"],
        )
        serialized = envelope_to_dict(envelope)
        restored = envelope_from_dict(serialized)
        self.assertEqual(restored.protocol, envelope.protocol)
        self.assertEqual(restored.body, envelope.body)
        self.assertEqual(restored.signature, envelope.signature)

    def test_invalid_object_refs(self):
        with self.assertRaises(InvalidReferenceError):
            create_envelope(
                protocol="agent_port",
                message_type="x",
                sender_ref="ai://agent/a",
                recipient_ref="ai://agent/b",
                body={},
                object_refs=["not a ref"],
            )


class TestBundleVector(unittest.TestCase):
    def test_hash(self):
        vec = get_bundle_vector()
        bundle = bundle_from_dict(vec["bundle"])
        computed_hash = bundle_hash(bundle)
        self.assertEqual(computed_hash, vec["expected_hash"])

    def test_objects_are_canonical(self):
        vec = get_bundle_vector()
        bundle = bundle_from_dict(vec["bundle"])
        from agent_environment_lab.ai_native.schemas import validate_object
        for ref, obj in bundle.objects.items():
            parsed = parse_object_ref(ref)
            # should not raise
            validate_object(parsed.kind, obj)


class TestProofVector(unittest.TestCase):
    def test_json_roundtrip(self):
        vec = get_proof_vector()
        proof = Proof.from_dict(vec["proof"])
        self.assertEqual(proof.to_json(), vec["expected_json"])

    def test_transitions(self):
        vec = get_proof_vector()
        proof = Proof.from_json(vec["expected_json"])
        self.assertEqual(proof.state, ProofState.PENDING.value)
        proof.start_verification()
        self.assertEqual(proof.state, vec["transitions"]["verifying"])
        proof.mark_passed()
        self.assertEqual(proof.state, vec["transitions"]["passed"])

        proof2 = Proof.from_json(vec["expected_json"])
        proof2.start_verification()
        proof2.mark_failed()
        self.assertEqual(proof2.state, vec["transitions"]["failed"])

    def test_invalid_transition(self):
        vec = get_proof_vector()
        proof = Proof.from_json(vec["expected_json"])
        with self.assertRaises(InvalidStateTransitionError):
            proof.mark_passed()


class TestPolicyEnforcement(unittest.TestCase):
    def setUp(self):
        # Enable mandatory policy checks for this test class
        set_policy_enforcement(True)
        self.agent_sdk = AgentSDK()
        self.db_fd, self.db_path = tempfile.mkstemp(suffix='.db')
        self.registry = InstrumentRegistry(self.db_path)
        self.mesh = VerifierMesh()

    def tearDown(self):
        # Restore the default (permissive) behaviour for other tests
        set_policy_enforcement(False)
        os.close(self.db_fd)
        os.unlink(self.db_path)

    # Agent operations

    def test_create_agent_policy_required(self):
        config = AgentConfig(agent_id="a1", secret=b"123456789012345678901234567890xx")
        with self.assertRaises(PolicyRequiredError) as cm:
            self.agent_sdk.create_agent(config, policy=None)
        self.assertIn("create_agent", str(cm.exception))

    def test_send_message_policy_required(self):
        self.agent_sdk.create_agent(
            AgentConfig(agent_id="sender", secret=b"123456789012345678901234567890xx"),
            policy="allow",
        )
        self.agent_sdk.create_agent(
            AgentConfig(agent_id="recipient", secret=b"123456789012345678901234567890yy"),
            policy="allow",
        )
        handle = self.agent_sdk.get_agent("sender")
        with self.assertRaises(PolicyRequiredError) as cm:
            handle.send_message("recipient", "ping", {}, policy=None)
        self.assertIn("send_message", str(cm.exception))

    def test_receive_messages_policy_required(self):
        handle = self.agent_sdk.get_agent("any")
        with self.assertRaises(PolicyRequiredError) as cm:
            handle.receive_messages(policy=None)
        self.assertIn("receive_messages", str(cm.exception))

    # Instrument operations

    def test_register_instrument_policy_required(self):
        sdk = InstrumentSDK(registry=self.registry)
        config = InstrumentConfig(name="test-instrument")
        with self.assertRaises(PolicyRequiredError) as cm:
            sdk.register_instrument(config, policy=None)
        self.assertIn("register_instrument", str(cm.exception))

    def test_record_run_policy_required(self):
        sdk = InstrumentSDK(registry=self.registry)
        handle = sdk.register_instrument(
            InstrumentConfig(instrument_id="inst1", name="inst"),
            policy="allow",
        )
        with self.assertRaises(PolicyRequiredError) as cm:
            handle.record_run("in", "out", True, policy=None)
        self.assertIn("record_run", str(cm.exception))

    # Verifier operations

    def test_register_verifier_policy_required(self):
        sdk = VerifierSDK(mesh=self.mesh)
        config = VerifierConfig(name="test-verifier")
        with self.assertRaises(PolicyRequiredError) as cm:
            sdk.register_verifier(config, policy=None)
        self.assertIn("register_verifier", str(cm.exception))

    def test_run_verifier_policy_required(self):
        sdk = VerifierSDK(mesh=self.mesh)
        handle = sdk.register_verifier(
            VerifierConfig(verifier_id="v1", name="v1", verifier_type="static_check"),
            policy="allow",
        )
        with self.assertRaises(PolicyRequiredError) as cm:
            handle.run(policy=None)
        self.assertIn("run_verifier", str(cm.exception))

    # Store operations

    def test_store_put_policy_required(self):
        store = StoreSDK()
        with self.assertRaises(PolicyRequiredError) as cm:
            store.put("k", {"x": 1}, policy=None)
        self.assertIn("store_put", str(cm.exception))

    def test_store_delete_policy_required(self):
        store = StoreSDK()
        store.put("k", {"x": 1}, policy="allow")
        with self.assertRaises(PolicyRequiredError) as cm:
            store.delete("k", policy=None)
        self.assertIn("store_delete", str(cm.exception))

    # Proof operations

    def test_create_proof_policy_required(self):
        sdk = ProofSDK()
        with self.assertRaises(PolicyRequiredError) as cm:
            sdk.create_proof("claim", policy=None)
        self.assertIn("create_proof", str(cm.exception))

    # Event operations

    def test_emit_event_policy_required(self):
        sdk = EventSDK()
        with self.assertRaises(PolicyRequiredError) as cm:
            sdk.emit_event(
                "test", "actor", "intent",
                "ai://capsule/c", "ai://capability/c", policy=None,
            )
        self.assertIn("emit_event", str(cm.exception))


class TestStoreOperations(unittest.TestCase):
    def test_put_with_policy(self):
        store = StoreSDK()
        entry = store.put("k", {"x": 1}, policy="allow")
        self.assertEqual(entry.key, "k")
        self.assertEqual(entry.value, {"x": 1})

    def test_get_without_policy(self):
        store = StoreSDK()
        store.put("k", {"x": 1}, policy="allow")
        entry = store.get("k")
        self.assertIsNotNone(entry)
        self.assertEqual(entry.value, {"x": 1})


if __name__ == "__main__":
    unittest.main()
