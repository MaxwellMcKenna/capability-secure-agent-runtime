"""
Tests for state teleportation hardening module.

Covers success, denial/failure, serialization roundtrip, and edge cases.
"""

import hmac
import hashlib
import time
from datetime import datetime, timedelta, timezone

import pytest
from agent_environment_lab.ai_native.state_teleportation_hardening import (
    WorkStatePacket,
    StateTeleporter,
    TransferRequirement,
    CapabilityDeniedError,
    PolicyViolationError,
    VerificationFailureError,
    ExpiredPacketError,
    SignatureVerificationError,
    InsufficientProvenanceError,
    InvalidPacketError,
)

from agent_environment_lab.ai_native.state_capsule import StateCapsule
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport


@pytest.fixture
def agent_port():
    return AgentPort(transport=InProcessAgentTransport())


@pytest.fixture
def source_agent_id():
    return "source_agent"


@pytest.fixture
def dest_agent_id():
    return "dest_agent"


@pytest.fixture
def source_secret():
    return b"super-secret-source-key-32bytes!"[:32]


@pytest.fixture
def dest_secret():
    return b"super-secret-dest-key-32bytes!"[:32]


@pytest.fixture
def registered_agent_port(agent_port, source_agent_id, dest_agent_id, source_secret):
    agent_port.register_agent(source_agent_id, source_secret)
    agent_port.register_agent(dest_agent_id, source_secret)  # same secret for simplicity
    return agent_port


@pytest.fixture
def capsule():
    return StateCapsule(
        capsule_id="cap-001",
        owner="source_agent",
        artifacts={"model.pkl": b"binary", "config.json": {"lr": 0.01}},
        provenance=["created"],
        constraints=["no_delete"],
        export_policy={"allow_export": True},
    )


@pytest.fixture
def teleporter(registered_agent_port):
    # Simple capability checker: allows if target contains "allow"
    def cap_check(agent_ref, action, context):
        # Always allow source -> dest for these tests
        return True

    def verifier_runner(verifier_id, proof_data):
        # Always pass for simplicity, unless we test failure
        return verifier_id != "fail_verifier"

    tele = StateTeleporter(
        agent_port=registered_agent_port,
        capability_checker=cap_check,
        verifier_runner=verifier_runner,
        max_packet_ttl_seconds=3600,
    )
    tele.register_agent_secret(source_agent_id, source_secret)
    tele.register_agent_secret(dest_agent_id, source_secret)
    return tele


# ------------------------------------------------------------------
# Basic success flow
# ------------------------------------------------------------------

def test_create_packet_and_sign(teleporter, capsule, source_agent_id):
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/dest_agent",
    )
    assert packet.capsule_id == "cap-001"
    assert packet.source_agent_ref == f"ai://agent/{source_agent_id}"
    assert packet.destination_agent_ref == "ai://agent/dest_agent"
    assert packet.state_blob["artifacts"]["model.pkl"] == b"binary"

    # Sign
    teleporter.sign_packet(packet, source_agent_id, source_secret)
    assert source_agent_id in packet.signatures
    assert len(packet.provenance) >= 1


def test_send_and_receive_packet(teleporter, capsule, source_agent_id, dest_agent_id):
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
    )
    teleporter.sign_packet(packet, source_agent_id, source_secret)

    teleporter.send_packet(packet, source_agent_id)

    received = teleporter.receive_packet(dest_agent_id)
    assert len(received) == 1
    assert received[0].packet_id == packet.packet_id


def test_verify_and_reconstitute(teleporter, capsule, source_agent_id, dest_agent_id):
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
    )
    teleporter.sign_packet(packet, source_agent_id, source_secret)

    assert teleporter.verify_received_packet(packet, dest_agent_id, source_secret)

    state = teleporter.reconstitute_state(packet)
    assert state["artifacts"]["model.pkl"] == b"binary"
    assert state["capsule_metadata"]["capsule_id"] == "cap-001"


# ------------------------------------------------------------------
# Denial / failure cases
# ------------------------------------------------------------------

def test_deny_missing_capability(teleporter, capsule, source_agent_id):
    # Create checker that always denies export
    teleporter._capability_checker = lambda agent_ref, action, ctx: False

    with pytest.raises(CapabilityDeniedError):
        teleporter.create_packet(
            capsule,
            source_agent_ref=f"ai://agent/{source_agent_id}",
            destination_agent_ref="ai://agent/dest_agent",
        )


def test_deny_invalid_source_signature(teleporter, capsule, source_agent_id, dest_agent_id):
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
    )
    # Sign with wrong secret
    teleporter.sign_packet(packet, source_agent_id, b"wrong-secret-32-bytes-key!!")
    with pytest.raises(SignatureVerificationError):
        teleporter.verify_received_packet(packet, dest_agent_id, source_secret)


def test_deny_missing_signature(teleporter, capsule, source_agent_id, dest_agent_id):
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
    )
    # Do not sign
    with pytest.raises(SignatureVerificationError):
        teleporter.verify_received_packet(packet, dest_agent_id, source_secret)


def test_deny_expired_packet(teleporter, capsule, source_agent_id, dest_agent_id):
    # Create packet with short TTL and wait
    teleporter._max_ttl = -1  # force immediate expiry
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
        expires_in_seconds=0,  # immediately expired
    )
    teleporter.sign_packet(packet, source_agent_id, source_secret)
    with pytest.raises(ExpiredPacketError):
        teleporter.verify_received_packet(packet, dest_agent_id, source_secret)


def test_deny_verifier_failure(teleporter, capsule, source_agent_id, dest_agent_id):
    # Add a verifier requirement that will fail
    req = TransferRequirement(requirement_type="verifier", target="fail_verifier")
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
        transfer_policy=[req],
    )
    teleporter.sign_packet(packet, source_agent_id, source_secret)
    with pytest.raises(VerificationFailureError):
        teleporter.verify_received_packet(packet, dest_agent_id, source_secret)


def test_deny_no_provenance_on_verify(teleporter, capsule, source_agent_id, dest_agent_id):
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
    )
    # Manually clear provenance
    packet.provenance = []
    teleporter.sign_packet(packet, source_agent_id, source_secret)
    # Signature is added but provenance still empty because add_provenance is called inside sign_packet
    # To test missing provenance, create a packet and manually set provenance to empty after signing,
    # but sign_packet adds an entry. We'll construct a packet manually.
    packet2 = WorkStatePacket(
        capsule_id="cap-001",
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
        state_blob={"artifacts": {}},
        transfer_policy=[],
        provenance=[],  # empty
    )
    teleporter.sign_packet(packet2, source_agent_id, source_secret)
    # But sign_packet adds provenance, so we'll modify after
    packet2.provenance = []
    with pytest.raises(InsufficientProvenanceError):
        teleporter.verify_received_packet(packet2, dest_agent_id, source_secret)


def test_deny_policy_violation_allowed_agent(teleporter, capsule, source_agent_id, dest_agent_id):
    req = TransferRequirement(
        requirement_type="allowed_agent",
        target="",
        params={"agent_refs": ["ai://agent/unrelated"]},
    )
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
        transfer_policy=[req],
    )
    teleporter.sign_packet(packet, source_agent_id, source_secret)
    with pytest.raises(PolicyViolationError):
        teleporter.verify_received_packet(packet, dest_agent_id, source_secret)


# ------------------------------------------------------------------
# Serialization roundtrip
# ------------------------------------------------------------------

def test_packet_serialization_roundtrip(capsule):
    packet = WorkStatePacket(
        capsule_id="cap-001",
        source_agent_ref="ai://agent/src",
        destination_agent_ref="ai://agent/dst",
        state_blob={"artifacts": {"a": 1}},
        transfer_policy=[asdict(TransferRequirement("capability", "cap-export"))],
        provenance=[{"agent": "src", "action": "hold"}],
        signatures={"src": "abcdef"},
        created_at="2025-01-01T00:00:00Z",
        expires_at="2025-01-02T00:00:00Z",
        metadata={"note": "test"},
    )
    d = packet.to_dict()
    assert d["capsule_id"] == "cap-001"
    assert d["signatures"]["src"] == "abcdef"

    restored = WorkStatePacket.from_dict(d)
    assert restored.packet_id == packet.packet_id
    assert restored.capsule_id == packet.capsule_id
    assert restored.signatures == packet.signatures

    # JSON roundtrip
    json_str = packet.to_json()
    restored2 = WorkStatePacket.from_json(json_str)
    assert restored2.state_blob == packet.state_blob


# ------------------------------------------------------------------
# Edge cases
# ------------------------------------------------------------------

def test_reconstitute_empty_state_blob_raises(teleporter, capsule, source_agent_id, dest_agent_id):
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
    )
    packet.state_blob = {}
    teleporter.sign_packet(packet, source_agent_id, source_secret)
    assert teleporter.verify_received_packet(packet, dest_agent_id, source_secret)
    with pytest.raises(InvalidPacketError):
        teleporter.reconstitute_state(packet)


def test_multiple_transfers_with_provenance(teleporter, capsule, source_agent_id, dest_agent_id, source_secret):
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
    )
    teleporter.sign_packet(packet, source_agent_id, source_secret)
    # Simulate a second transfer: another agent signs and records provenance
    packet.add_provenance({"agent_id": "verifier_1", "action": "verified", "timestamp": _now_iso()})
    # Still should verify successfully
    assert teleporter.verify_received_packet(packet, dest_agent_id, source_secret)


def test_packet_with_no_policy_passes(teleporter, capsule, source_agent_id, dest_agent_id):
    packet = teleporter.create_packet(
        capsule,
        source_agent_ref=f"ai://agent/{source_agent_id}",
        destination_agent_ref=f"ai://agent/{dest_agent_id}",
    )
    teleporter.sign_packet(packet, source_agent_id, source_secret)
    assert teleporter.verify_received_packet(packet, dest_agent_id, source_secret)


def test_receive_packet_skips_malformed(teleporter, capsule, source_agent_id, dest_agent_id, agent_port):
    # Manually inject a malformed envelope
    agent_port.send(
        sender_id=source_agent_id,
        recipient_id=dest_agent_id,
        message_type="state_teleport.packet",
        payload={"packet": {"packet_id": "bad", "capsule_id": None}},  # broken
    )
    received = teleporter.receive_packet(dest_agent_id)
    assert len(received) == 0  # skipped
