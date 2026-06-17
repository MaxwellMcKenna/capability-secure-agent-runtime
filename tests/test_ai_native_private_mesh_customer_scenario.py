"""Tests for private_mesh_customer_scenario module."""
import copy
import json
import uuid

import pytest

from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.data_flow_labels import UNTRUSTED_CONTENT
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.privacy_policy import PrivacyPolicyEngine
from agent_environment_lab.ai_native.private_mesh_customer_scenario import (
    CapsuleWorkState,
    MeshNode,
    MeshNodeState,
    MeshScenarioResult,
    PrivateMeshScenario,
)


def _mesh_fixture():
    """Return a tuple of (transport, mesh_secret, db_path)."""
    transport = InProcessAgentTransport()
    mesh_secret = b"private-mesh-secret-32-bytes-ok!"[:32]
    db_path = ":memory:"
    return transport, mesh_secret, db_path


def _node(node_id: str, transport, mesh_secret, db_path) -> MeshNode:
    wallet = CapabilityWallet(db_path=db_path)
    ledger = CausalLedger(db_path=db_path)
    port = AgentPort(transport=transport)
    registry = PeerRegistry(db_path=db_path, secret=mesh_secret)
    privacy = PrivacyPolicyEngine(db_path=db_path)
    return MeshNode(
        node_id=node_id,
        wallet=wallet,
        ledger=ledger,
        agent_port=port,
        peer_registry=registry,
        privacy_policy=privacy,
        mesh_secret=mesh_secret,
    )


# -------------------------------------------------------------------
# Success case
# -------------------------------------------------------------------

def test_full_private_mesh_scenario_succeeds():
    """Alice sends a work capsule to Bob via private mesh; Bob accepts and returns result."""
    scenario = PrivateMeshScenario()
    result = scenario.run(requester_id="alice", provider_id="bob")

    assert result.success, f"Scenario failed: {result.error}"
    assert result.final_states["alice"] == MeshNodeState.READY
    assert result.final_states["bob"] == MeshNodeState.READY
    assert any(
        e.event_type == "private_mesh.work_request.transition"
        and e.metadata.get("to_state") == CapsuleWorkState.SENT.value
        for e in result.ledger_entries
    )
    assert any(
        e.event_type == "private_mesh.work_request.transition"
        and e.metadata.get("to_state") == CapsuleWorkState.ACCEPTED.value
        for e in result.ledger_entries
    )


# -------------------------------------------------------------------
# Failure: missing capability grant
# -------------------------------------------------------------------

def test_work_request_fails_without_capability_grant():
    """Requesting work without a valid grant results in CAPABILITY_CHECK_FAILED."""
    transport, mesh_secret, db_path = _mesh_fixture()
    alice = _node("alice", transport, mesh_secret, db_path)
    bob = _node("bob", transport, mesh_secret, db_path)

    alice.discover_peers()
    bob.discover_peers()

    # Issue a grant with an action that does NOT include capsule:transfer
    wallet = alice._wallet
    grant = wallet.issue_for_intent(
        intent_id="test",
        subject="alice",
        allowed_actions=["mesh:some_other"],
        ttl_seconds=600,
    )

    request = alice.request_work(
        provider_node_id="bob",
        capsule_data={"test": 1},
        grant_id=grant.grant_id,
    )

    assert request.state == CapsuleWorkState.CAPABILITY_CHECK_FAILED.value
    assert "denied" in request.error.lower() or "not allowed" in request.error.lower()


# -------------------------------------------------------------------
# Failure: privacy policy blocks because of secret detection
# -------------------------------------------------------------------

def test_work_request_blocked_by_secret_detection():
    """Content containing an API-key-like string is blocked by privacy policy."""
    transport, mesh_secret, db_path = _mesh_fixture()
    alice = _node("alice", transport, mesh_secret, db_path)
    bob = _node("bob", transport, mesh_secret, db_path)

    alice.discover_peers()
    bob.discover_peers()

    wallet = alice._wallet
    grant = wallet.issue_for_intent(
        intent_id="test",
        subject="alice",
        allowed_actions=["capsule:transfer"],
        ttl_seconds=600,
    )

    # Insert a fake API key pattern
    capsule = {"api_key": "sk-abcdefghijklmnopqrstuvwxyz123456"}

    request = alice.request_work(
        provider_node_id="bob",
        capsule_data=capsule,
        grant_id=grant.grant_id,
    )

    assert request.state == CapsuleWorkState.PRIVACY_CHECK_FAILED.value
    assert "Secrets detected" in request.error or "secret" in request.error.lower()


# -------------------------------------------------------------------
# Failure: outside mesh node rejected (signature mismatch)
# -------------------------------------------------------------------

def test_non_mesh_node_cannot_send_work():
    """A node not registered with the mesh secret is rejected."""
    transport, mesh_secret, db_path = _mesh_fixture()
    bob = _node("bob", transport, mesh_secret, db_path)
    bob.discover_peers()

    # Create an agent port with WRONG secret for an attacker node
    from agent_environment_lab.ai_native.agent_port import AgentPort
    attacker_port = AgentPort(transport=transport)
    attacker_port.register_agent("eve", b"wrong-secret-32-bytes-long-ok!"[:32])

    # Build a malicious envelope directly and inject into transport
    env = attacker_port.send(
        sender_id="eve",
        recipient_id="bob",
        message_type="mesh.work_request",
        payload={"request_id": str(uuid.uuid4()), "capsule_data": {}, "label": "untrusted:content"},
    )
    # The transport now has the envelope in bob's mailbox, but bob's agent_port will reject it
    # because the signature uses the wrong secret.
    bob._state = MeshNodeState.READY
    result = bob.handle_work_request()
    # Bob's receive_verified will discard invalid envelopes, so nothing processed.
    assert result is None
    # Ensure bob's mailbox is empty after verification
    assert len(bob._agent_port.receive("bob")) == 0


# -------------------------------------------------------------------
# Serialization round-trip
# -------------------------------------------------------------------

def test_scenario_result_serialization():
    """MeshScenarioResult can be serialized to/from dict without loss."""
    scenario = PrivateMeshScenario()
    result = scenario.run(requester_id="alice", provider_id="bob")

    # Convert to dict manually
    data = {
        "scenario_id": result.scenario_id,
        "success": result.success,
        "error": result.error,
        "steps": result.steps,
        "ledger_entry_count": len(result.ledger_entries),
        "final_states": {k: v.value for k, v in result.final_states.items()},
    }
    serialized = json.dumps(data, default=str)
    loaded = json.loads(serialized)

    assert loaded["scenario_id"] == result.scenario_id
    assert loaded["success"] == result.success
    assert loaded["ledger_entry_count"] == len(result.ledger_entries)


# -------------------------------------------------------------------
# Edge case: duplicate request handling (idempotency)
# -------------------------------------------------------------------

def test_duplicate_request_is_deduplicated():
    """Bob should not process the same request twice if already seen."""
    transport, mesh_secret, db_path = _mesh_fixture()
    alice = _node("alice", transport, mesh_secret, db_path)
    bob = _node("bob", transport, mesh_secret, db_path)

    alice.discover_peers()
    bob.discover_peers()

    wallet = alice._wallet
    grant = wallet.issue_for_intent(
        intent_id="test",
        subject="alice",
        allowed_actions=["capsule:transfer"],
        ttl_seconds=600,
    )

    request = alice.request_work(
        provider_node_id="bob",
        capsule_data={"dedup": 1},
        grant_id=grant.grant_id,
    )

    assert request.state == CapsuleWorkState.SENT.value

    bob._state = MeshNodeState.WORKING
    first_result = bob.handle_work_request()
    assert first_result is not None
    assert first_result.state == CapsuleWorkState.ACCEPTED.value

    # Resend the same envelope (manually copy the original envelope)
    original_envs = bob._agent_port.receive("bob")
    if original_envs:
        transport.send(original_envs[0])  # inject again
    bob._state = MeshNodeState.WORKING
    second_result = bob.handle_work_request()

    # The node should now detect the duplicate request_id and skip processing
    assert second_result is None, "Expected idempotent deduplication"
