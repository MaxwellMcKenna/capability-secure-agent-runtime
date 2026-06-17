"""
Tests for the AI-native Python SDK wrappers.

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.python_sdk import (
    AINativeSDK,
    AgentSDK,
    AgentConfig,
    AgentHandle,
    InstrumentSDK,
    InstrumentConfig,
    InstrumentHandle,
    VerifierSDK,
    VerifierConfig,
    VerifierHandle,
    StoreSDK,
    StoreEntry,
    ProofSDK,
    EventSDK,
    PolicyRequiredError,
    AuthorizationError,
    SDKError,
)
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.protocol_envelope import create_envelope, sign_envelope, verify_envelope
from agent_environment_lab.ai_native.event_envelope import normalize_event, NormalizedEventEnvelope
from agent_environment_lab.ai_native.proof_model import Proof, ProofState


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def instrument_registry() -> InstrumentRegistry:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    registry = InstrumentRegistry(db_path)
    yield registry
    registry.close()
    Path(db_path).unlink(missing_ok=True)


@pytest.fixture
def verifier_mesh() -> VerifierMesh:
    return VerifierMesh(":memory:")


@pytest.fixture
def sdk(instrument_registry: InstrumentRegistry, verifier_mesh: VerifierMesh) -> AINativeSDK:
    return AINativeSDK.create(
        instrument_registry=instrument_registry,
        verifier_mesh=verifier_mesh,
    )


# ---------------------------------------------------------------------------
# Agent SDK Tests
# ---------------------------------------------------------------------------


class TestAgentSDK:
    def test_create_agent_success(self, sdk: AINativeSDK) -> None:
        """Success: create an agent with valid config and policy."""
        config = AgentConfig(agent_id="test-agent-1", display_name="Test Agent")
        handle = sdk.agents.create_agent(config, policy="admin")
        assert handle.agent_id == "test-agent-1"
        assert isinstance(handle, AgentHandle)

    def test_create_agent_no_policy_raises(self, sdk: AINativeSDK) -> None:
        """Denial: create agent without policy raises PolicyRequiredError."""
        config = AgentConfig(agent_id="test-agent-2")
        with pytest.raises(PolicyRequiredError, match="create_agent"):
            sdk.agents.create_agent(config, policy=None)

    def test_send_message_success(self, sdk: AINativeSDK) -> None:
        """Success: send a message between two agents."""
        config_a = AgentConfig(agent_id="alice")
        config_b = AgentConfig(agent_id="bob")
        alice = sdk.agents.create_agent(config_a, policy="admin")
        bob = sdk.agents.create_agent(config_b, policy="admin")

        envelope = alice.send_message(
            recipient_id="bob",
            message_type="greeting",
            payload={"text": "hello"},
            policy="allowed",
        )
        assert envelope.sender_id == "alice"
        assert envelope.recipient_id == "bob"
        assert envelope.message_type == "greeting"
        assert envelope.payload["text"] == "hello"

    def test_send_message_no_policy_raises(self, sdk: AINativeSDK) -> None:
        """Denial: send message without policy raises PolicyRequiredError."""
        config = AgentConfig(agent_id="alice")
        alice = sdk.agents.create_agent(config, policy="admin")
        with pytest.raises(PolicyRequiredError, match="send_message"):
            alice.send_message(
                recipient_id="bob",
                message_type="test",
                payload={},
                policy=None,
            )

    def test_receive_messages_success(self, sdk: AINativeSDK) -> None:
        """Success: receive messages after sending."""
        config_a = AgentConfig(agent_id="alice")
        config_b = AgentConfig(agent_id="bob")
        alice = sdk.agents.create_agent(config_a, policy="admin")
        bob = sdk.agents.create_agent(config_b, policy="admin")

        alice.send_message(
            recipient_id="bob",
            message_type="test",
            payload={"msg": "hi"},
            policy="allowed",
        )

        messages = bob.receive_messages(policy="allowed")
        assert len(messages) == 1
        assert messages[0].payload["msg"] == "hi"

    def test_receive_messages_no_policy_raises(self, sdk: AINativeSDK) -> None:
        """Denial: receive messages without policy raises."""
        config = AgentConfig(agent_id="alice")
        alice = sdk.agents.create_agent(config, policy="admin")
        with pytest.raises(PolicyRequiredError, match="receive_messages"):
            alice.receive_messages(policy=None)

    def test_send_protocol_envelope_success(self, sdk: AINativeSDK) -> None:
        """Success: send a protocol envelope with signing."""
        config = AgentConfig(agent_id="alice")
        alice = sdk.agents.create_agent(config, policy="admin")
        secret = b"test-secret-32-bytes-long-for-hmac!!"

        envelope = alice.send_protocol_envelope(
            recipient_ref="ai://agent/bob",
            protocol="agent_port",
            message_type="ping",
            body={"data": 42},
            secret=secret,
            policy="allowed",
        )
        assert envelope.protocol == "agent_port"
        assert envelope.message_type == "ping"
        assert envelope.body["data"] == 42
        assert verify_envelope(envelope, secret)

    def test_send_protocol_envelope_no_policy_raises(self, sdk: AINativeSDK) -> None:
        """Denial: protocol envelope without policy raises."""
        config = AgentConfig(agent_id="alice")
        alice = sdk.agents.create_agent(config, policy="admin")
        with pytest.raises(PolicyRequiredError, match="send_protocol_envelope"):
            alice.send_protocol_envelope(
                recipient_ref="ai://agent/bob",
                protocol="agent_port",
                message_type="ping",
                body={},
                secret=b"secret",
                policy=None,
            )

    def test_agent_serialization_roundtrip(self, sdk: AINativeSDK) -> None:
        """Serialization: agent handle to_dict/from_dict roundtrip."""
        config = AgentConfig(agent_id="serial-agent")
        handle = sdk.agents.create_agent(config, policy="admin")
        data = handle.to_dict()
        restored = AgentHandle.from_dict(data, sdk.agents._port)
        assert restored.agent_id == "serial-agent"

    def test_agent_sdk_serialization_roundtrip(self, sdk: AINativeSDK) -> None:
        """Serialization: AgentSDK to_dict/from_dict roundtrip."""
        data = sdk.agents.to_dict()
        restored = AgentSDK.from_dict(data)
        assert isinstance(restored, AgentSDK)


# ---------------------------------------------------------------------------
# Instrument SDK Tests
# ---------------------------------------------------------------------------


class TestInstrumentSDK:
    def test_register_instrument_success(self, sdk: AINativeSDK) -> None:
        """Success: register an instrument with valid config and policy."""
        config = InstrumentConfig(
            name="test-instrument",
            description="A test instrument",
            verifier="test_verifier",
        )
        handle = sdk.instruments.register_instrument(config, policy="admin")
        assert handle.instrument_id != ""
        manifest = handle.get_manifest()
        assert manifest.name == "test-instrument"
        assert manifest.verifier == "test_verifier"

    def test_register_instrument_no_policy_raises(self, sdk: AINativeSDK) -> None:
        """Denial: register instrument without policy raises."""
        config = InstrumentConfig(name="no-policy-instr")
        with pytest.raises(PolicyRequiredError, match="register_instrument"):
            sdk.instruments.register_instrument(config, policy=None)

    def test_record_run_success(self, sdk: AINativeSDK) -> None:
        """Success: record an instrument run."""
        config = InstrumentConfig(
            name="run-test",
            verifier="v1",
        )
        handle = sdk.instruments.register_instrument(config, policy="admin")
        run = handle.record_run(
            input_data='{"x": 1}',
            output_data='{"y": 2}',
            passed=True,
            cost=0.5,
            policy="allowed",
        )
        assert run.passed is True
        assert run.cost == 0.5
        assert run.instrument_id == handle.instrument_id

    def test_record_run_no_policy_raises(self, sdk: AINativeSDK) -> None:
        """Denial: record run without policy raises."""
        config = InstrumentConfig(name="run-fail", verifier="v1")
        handle = sdk.instruments.register_instrument(config, policy="admin")
        with pytest.raises(PolicyRequiredError, match="record_run"):
            handle.record_run(
                input_data="{}",
                output_data="{}",
                passed=True,
                policy=None,
            )

    def test_get_runs_empty(self, sdk: AINativeSDK) -> None:
        """Edge case: get runs for instrument with no runs."""
        config = InstrumentConfig(name="no-runs", verifier="v1")
        handle = sdk.instruments.register_instrument(config, policy="admin")
        runs = handle.get_runs()
        assert runs == []

    def test_list_instruments(self, sdk: AINativeSDK) -> None:
        """Success: list all registered instruments."""
        config_a = InstrumentConfig(name="a", verifier="v1")
        config_b = InstrumentConfig(name="b", verifier="v2")
        sdk.instruments.register_instrument(config_a, policy="admin")
        sdk.instruments.register_instrument(config_b, policy="admin")
        manifests = sdk.instruments.list_instruments()
        assert len(manifests) == 2

    def test_instrument_serialization_roundtrip(self, sdk: AINativeSDK) -> None:
        """Serialization: instrument handle to_dict/from_dict roundtrip."""
        config = InstrumentConfig(name="serial-instr", verifier="v1")
        handle = sdk.instruments.register_instrument(config, policy="admin")
        data = handle.to_dict()
        restored = InstrumentHandle.from_dict(data, sdk.instruments._registry)
        assert restored.instrument_id == handle.instrument_id

    def test_instrument_sdk_serialization_roundtrip(self, sdk: AINativeSDK) -> None:
        """Serialization: InstrumentSDK to_dict/from_dict roundtrip."""
        data = sdk.instruments.to_dict()
        restored = InstrumentSDK.from_dict(data, sdk.instruments._registry)
        assert isinstance(restored, InstrumentSDK)


# ---------------------------------------------------------------------------
# Verifier SDK Tests
# ---------------------------------------------------------------------------


class TestVerifierSDK:
    def test_register_verifier_success(self, sdk: AINativeSDK) -> None:
        """Success: register a verifier with valid config and policy."""
        config = VerifierConfig(
            name="test-verifier",
            verifier_type="static_check",
            check_data="ok",
        )
        handle = sdk.verifiers.register_verifier(config, policy="admin")
        assert handle.verifier_id != ""

    def test_register_verifier_no_policy_raises(self, sdk: AINativeSDK) -> None:
        """Denial: register verifier without policy raises."""
        config = VerifierConfig(name="no-policy-ver")
        with pytest.raises(PolicyRequiredError, match="register_verifier"):
            sdk.verifiers.register_verifier(config, policy=None)

    def test_run_verifier_success(self, sdk: AINativeSDK) -> None:
        """Success: run a static_check verifier."""
        config = VerifierConfig(
            name="pass-verifier",
            verifier_type="static_check",
            check_data="truthy",
        )
        handle = sdk.verifiers.register_verifier(config, policy="admin")
        run = handle.run(policy="allowed")
        assert run.passed is True
        assert run.returncode == 0

    def test_run_verifier_no_policy_raises(self, sdk: AINativeSDK) -> None:
        """Denial: run verifier without policy raises."""
        config = VerifierConfig(
            name="fail-verifier",
            verifier_type="static_check",
            check_data="ok",
        )
        handle = sdk.verifiers.register_verifier(config, policy="admin")
        with pytest.raises(PolicyRequiredError, match="run_verifier"):
            handle.run(policy=None)

    def test_run_verifier_failure(self, sdk: AINativeSDK) -> None:
        """Failure: static_check with empty check_data fails."""
        config = VerifierConfig(
            name="fail-verifier",
            verifier_type="static_check",
            check_data="",
        )
        handle = sdk.verifiers.register_verifier(config, policy="admin")
        run = handle.run(policy="allowed")
        assert run.passed is False
        assert run.returncode == 1

    def test_get_run_history_empty(self, sdk: AINativeSDK) -> None:
        """Edge case: get run history for verifier with no runs."""
        config = VerifierConfig(name="no-runs", verifier_type="static_check", check_data="ok")
        handle = sdk.verifiers.register_verifier(config, policy="admin")
        history = handle.get_run_history()
        assert history == []

    def test_list_verifiers(self, sdk: AINativeSDK) -> None:
        """Success: list all registered verifiers."""
        config_a = VerifierConfig(name="a", verifier_type="static_check", check_data="x")
        config_b = VerifierConfig(name="b", verifier_type="static_check", check_data="y")
        sdk.verifiers.register_verifier(config_a, policy="admin")
        sdk.verifiers.register_verifier(config_b, policy="admin")
        specs = sdk.verifiers.list_verifiers()
        assert len(specs) == 2

    def test_verifier_serialization_roundtrip(self, sdk: AINativeSDK) -> None:
        """Serialization: verifier handle to_dict/from_dict roundtrip."""
        config = VerifierConfig(name="serial-ver", verifier_type="static_check", check_data="ok")
        handle = sdk.verifiers.register_verifier(config, policy="admin")
        data = handle.to_dict()
        restored = VerifierHandle.from_dict(data, sdk.verifiers._mesh)
        assert restored.verifier_id == handle.verifier_id

    def test_verifier_sdk_serialization_roundtrip(self, sdk: AINativeSDK) -> None:
        """Serialization: VerifierSDK to_dict/from_dict roundtrip."""
        data = sdk.verifiers.to_dict()
        restored = VerifierSDK.from_dict(data, sdk.verifiers._mesh)
        assert isinstance(restored, VerifierSDK)


# ---------------------------------------------------------------------------
# Store SDK Tests
# ---------------------------------------------------------------------------


class TestStoreSDK:
    def test_put_get_success(self) -> None:
        """Success: put and get a store entry."""
        store = StoreSDK()
        entry = store.put("key1", {"value": 42}, policy="admin")
        assert entry.key == "key1"
        assert entry.value["value"] == 42

        retrieved = store.get("key1")
        assert retrieved is not None
        assert retrieved.value["value"] == 42

    def test_put_no_policy_raises(self) -> None:
        """Denial: put without policy raises."""
        store = StoreSDK()
        with pytest.raises(PolicyRequiredError, match="store_put"):
            store.put("key", {"v": 1}, policy=None)

    def test_delete_success(self) -> None:
        """Success: delete an existing entry."""
        store = StoreSDK()
        store.put("key1", {"v": 1}, policy="admin")
        assert store.delete("key1", policy="admin") is True
        assert store.get("key1") is None

    def test_delete_no_policy_raises(self) -> None:
        """Denial: delete without policy raises."""
        store = StoreSDK()
        with pytest.raises(PolicyRequiredError, match="store_delete"):
            store.delete("key", policy=None)

    def test_delete_nonexistent(self) -> None:
        """Edge case: delete a non-existent key returns False."""
        store = StoreSDK()
        assert store.delete("nonexistent", policy="admin") is False

    def test_list_keys(self) -> None:
        """Success: list keys after puts."""
        store = StoreSDK()
        store.put("a", {"v": 1}, policy="admin")
        store.put("b", {"v": 2}, policy="admin")
        keys = store.list_keys()
        assert sorted(keys) == ["a", "b"]

    def test_serialization_roundtrip(self) -> None:
        """Serialization: StoreSDK to_dict/from_dict roundtrip."""
        store = StoreSDK()
        store.put("k1", {"x": 1}, policy="admin")
        store.put("k2", {"y": 2}, policy="admin")
        data = store.to_dict()
        restored = StoreSDK.from_dict(data)
        assert restored.get("k1") is not None
        assert restored.get("k1").value["x"] == 1
        assert restored.get("k2").value["y"] == 2


# ---------------------------------------------------------------------------
# Proof SDK Tests
# ---------------------------------------------------------------------------


class TestProofSDK:
    def test_create_proof_success(self) -> None:
        """Success: create a proof with policy."""
        proof_sdk = ProofSDK()
        proof = proof_sdk.create_proof(
            claim="test claim",
            scope_kind="commit",
            policy="admin",
        )
        assert proof.claim == "test claim"
        assert proof.state == ProofState.PENDING.value
        assert proof.proof_id != ""

    def test_create_proof_no_policy_raises(self) -> None:
        """Denial: create proof without policy raises."""
        proof_sdk = ProofSDK()
        with pytest.raises(PolicyRequiredError, match="create_proof"):
            proof_sdk.create_proof(claim="test", policy=None)

    def test_get_proof_nonexistent(self) -> None:
        """Edge case: get a non-existent proof returns None."""
        proof_sdk = ProofSDK()
        assert proof_sdk.get_proof("nonexistent") is None

    def test_list_proofs(self) -> None:
        """Success: list all proofs."""
        proof_sdk = ProofSDK()
        proof_sdk.create_proof(claim="a", policy="admin")
        proof_sdk.create_proof(claim="b", policy="admin")
        assert len(proof_sdk.list_proofs()) == 2

    def test_serialization_roundtrip(self) -> None:
        """Serialization: ProofSDK to_dict/from_dict roundtrip."""
        proof_sdk = ProofSDK()
        p1 = proof_sdk.create_proof(claim="c1", policy="admin")
        p2 = proof_sdk.create_proof(claim="c2", policy="admin")
        data = proof_sdk.to_dict()
        restored = ProofSDK.from_dict(data)
        assert len(restored.list_proofs()) == 2
        assert restored.get_proof(p1.proof_id) is not None
        assert restored.get_proof(p2.proof_id) is not None


# ---------------------------------------------------------------------------
# Event SDK Tests
# ---------------------------------------------------------------------------


class TestEventSDK:
    def test_emit_event_success(self) -> None:
        """Success: emit an event with policy."""
        event_sdk = EventSDK()
        event = event_sdk.emit_event(
            event_type="test.event",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="ai://capsule/cap-1",
            authority_ref="ai://capability/cap-1",
            evidence={"result": "ok"},
            policy="admin",
        )
        assert event.event_type == "test.event"
        assert event.actor_id == "agent-1"
        assert event.correlation_id != ""

    def test_emit_event_no_policy_raises(self) -> None:
        """Denial: emit event without policy raises."""
        event_sdk = EventSDK()
        with pytest.raises(PolicyRequiredError, match="emit_event"):
            event_sdk.emit_event(
                event_type="test",
                actor_id="a",
                intent_id="i",
                object_ref="ai://capsule/c",
                authority_ref="ai://capability/c",
                policy=None,
            )

    def test_list_events_empty(self) -> None:
        """Edge case: list events when none emitted."""
        event_sdk = EventSDK()
        assert event_sdk.list_events() == []

    def test_list_events(self) -> None:
        """Success: list all emitted events."""
        event_sdk = EventSDK()
        event_sdk.emit_event(
            event_type="e1", actor_id="a", intent_id="i",
            object_ref="ai://capsule/c1", authority_ref="ai://capability/c",
            policy="admin",
        )
        event_sdk.emit_event(
            event_type="e2", actor_id="b", intent_id="i",
            object_ref="ai://capsule/c2", authority_ref="ai://capability/c",
            policy="admin",
        )
        assert len(event_sdk.list_events()) == 2

    def test_serialization_roundtrip(self) -> None:
        """Serialization: EventSDK to_dict/from_dict roundtrip."""
        event_sdk = EventSDK()
        e1 = event_sdk.emit_event(
            event_type="test", actor_id="a", intent_id="i",
            object_ref="ai://capsule/c", authority_ref="ai://capability/c",
            policy="admin",
        )
        data = event_sdk.to_dict()
        restored = EventSDK.from_dict(data)
        assert len(restored.list_events()) == 1
        assert restored.list_events()[0].event_id == e1.event_id


# ---------------------------------------------------------------------------
# Unified SDK Tests
# ---------------------------------------------------------------------------


class TestAINativeSDK:
    def test_create_sdk(self, instrument_registry: InstrumentRegistry, verifier_mesh: VerifierMesh) -> None:
        """Success: create a unified SDK instance."""
        sdk = AINativeSDK.create(
            instrument_registry=instrument_registry,
            verifier_mesh=verifier_mesh,
        )
        assert isinstance(sdk.agents, AgentSDK)
        assert isinstance(sdk.instruments, InstrumentSDK)
        assert isinstance(sdk.verifiers, VerifierSDK)
        assert isinstance(sdk.stores, StoreSDK)
        assert isinstance(sdk.proofs, ProofSDK)
        assert isinstance(sdk.events, EventSDK)

    def test_full_serialization_roundtrip(self, instrument_registry: InstrumentRegistry, verifier_mesh: VerifierMesh) -> None:
        """Serialization: full SDK to_dict/from_dict roundtrip."""
        sdk = AINativeSDK.create(
            instrument_registry=instrument_registry,
            verifier_mesh=verifier_mesh,
        )
        # Add some data
        sdk.agents.create_agent(AgentConfig(agent_id="test-agent"), policy="admin")
        sdk.instruments.register_instrument(InstrumentConfig(name="test-instr", verifier="v1"), policy="admin")
        sdk.verifiers.register_verifier(VerifierConfig(name="test-ver", verifier_type="static_check", check_data="ok"), policy="admin")
        sdk.stores.put("k", {"v": 1}, policy="admin")
        sdk.proofs.create_proof(claim="test", policy="admin")
        sdk.events.emit_event(
            event_type="test", actor_id="a", intent_id="i",
            object_ref="ai://capsule/c", authority_ref="ai://capability/c",
            policy="admin",
        )

        data = sdk.to_dict()
        restored = AINativeSDK.from_dict(data, instrument_registry, verifier_mesh)
        assert isinstance(restored.agents, AgentSDK)
        assert isinstance(restored.instruments, InstrumentSDK)
        assert isinstance(restored.verifiers, VerifierSDK)
        assert isinstance(restored.stores, StoreSDK)
        assert isinstance(restored.proofs, ProofSDK)
        assert isinstance(restored.events, EventSDK)
        # Verify data survived roundtrip
        assert restored.stores.get("k") is not None
        assert restored.stores.get("k").value["v"] == 1
        assert len(restored.proofs.list_proofs()) == 1
        assert len(restored.events.list_events()) == 1
