"""
Tests exercising the Ralph review findings for state teleportation vs export/import.

Covers:
- Success: true teleportation preserves runtime state and passes policy/verifier checks.
- Denial: missing capability, expired packet, tampered proof all fail closed.
- Serialization: key teleportation packets roundtrip through JSON.
- Edge case: empty state transfer, idempotent import, conflict detection.
"""

import json
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import pytest

from agent_environment_lab._vendored_ed25519 import public_key_from_seed
from agent_environment_lab.agent_identity import AgentIdentity, AgentIdentityStore
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.capsule_transfer import CapsuleTransferService
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.cross_runtime_snapshot import (
    CrossRuntimeSnapshot,
    SnapshotData,
    SnapshotCapabilityDenied,
    SnapshotConflictError,
)
from agent_environment_lab.ai_native.identity_continuity_proof import (
    ContinuityProof,
    ContinuityProofStore,
    IdentityContinuityProver,
    IdentityContinuityVerifier,
    ProofState,
    compute_resume_state_hash,
    SignatureVerificationError,
    IdentityNotFoundError,
)
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.machine_handoff_protocol import (
    HandoffSessionStore,
    MachineHandoffProtocol,
    HandoffDeniedError,
    HandoffState,
    HandoffStateError,
)
from agent_environment_lab.ai_native.portable_session_replacement import (
    PortableSessionManager,
    PortableSessionSnapshot,
    SessionSnapshotStore,
    SessionState,
    SessionExpiredError,
    CapabilityDeniedError as SessionCapabilityDeniedError,
    VerificationFailureError as SessionVerificationFailureError,
    TransferRequirement,
)
from agent_environment_lab.ai_native.resumable_capsule_migration import (
    ResumableCapsuleMigrationManager,
    ResumableCapsuleMigrationStore,
    TransferRequirement as MigrationTransferRequirement,
    CapabilityDeniedError as MigrationCapabilityDeniedError,
    VerificationFailureError as MigrationVerificationFailureError,
)
from agent_environment_lab.ai_native.selective_encrypted_sync import (
    SelectiveEncryptedSyncService,
    SyncPeerProfile,
    SyncPolicyRule,
    SyncAuthorizationDeniedError,
    SelectiveEncryptedExport,
    selective_export_to_dict,
    selective_export_from_dict,
)
from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore
from agent_environment_lab.ai_native.state_teleportation_hardening import (
    WorkStatePacket,
    StateTeleporter,
    CapabilityDeniedError as TeleportCapabilityDeniedError,
    ExpiredPacketError,
    SignatureVerificationError as TeleportSignatureVerificationError,
    VerificationFailureError as TeleportVerificationFailureError,
    PolicyViolationError as TeleportPolicyViolationError,
    TransferRequirement as TeleportTransferRequirement,
)
from agent_environment_lab.ai_native.teleport_conflict_policy import (
    TeleportConflictResolver,
    create_conflict,
    ResolutionState,
    InsufficientAuthorityError,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.models import Action
from agent_environment_lab.capabilities import CapabilityGate


# ---------------------------------------------------------------------------
# Minimal local GateDecision because agent_environment_lab.capabilities no longer
# exports it publicly.  All mock gates use this class.
# ---------------------------------------------------------------------------

class GateDecision:
    def __init__(self, allowed: bool, reason: str = ""):
        self.allowed = allowed
        self.reason = reason


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------

class _AlwaysAllowGate(CapabilityGate):
    def authorize_action(self, action, subject_id, context, capability_id):
        return GateDecision(allowed=True, reason="acceptance")


class _AlwaysDenyGate(CapabilityGate):
    def authorize_action(self, action, subject_id, context, capability_id):
        return GateDecision(allowed=False, reason="denied")


def _make_agent_identity(agent_id: str = "agent-1", with_private: bool = True):
    private = secrets.token_bytes(32)
    public = public_key_from_seed(private)
    return AgentIdentity(
        agent_id=agent_id,
        display_name=agent_id,
        public_key=public,
        private_key=private if with_private else b"",
        default_subject=agent_id,
    )


def _make_identity_store_with(identity: AgentIdentity) -> AgentIdentityStore:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
    tmp.close()
    store = AgentIdentityStore(tmp.name)
    store._agents[identity.agent_id] = identity
    store._append("upsert", identity.to_dict(), {"action": "identity:create", "agent_id": identity.agent_id})
    return store


def _always_allow_checker(agent_ref: str, capability: str, ctx: Dict[str, Any]) -> bool:
    return True


def _always_deny_checker(agent_ref: str, capability: str, ctx: Dict[str, Any]) -> bool:
    return False


# ---------------------------------------------------------------------------
# Test 1: True teleportation success — full session capture + restore
# ---------------------------------------------------------------------------

def test_full_portable_session_teleport():
    """Simulate capturing a session on machine A and restoring it on machine B."""
    # Machine A stores
    intent_store_a = IntentCellStore(":memory:")
    capsule_store_a = StateCapsuleStore(":memory:")
    ledger_a = CausalLedger(":memory:")

    intent_store_a.create(owner="alice", goal="review PR", intent_id="int-1")
    capsule_store_a.create(owner="alice", title="notes", capsule_id="cap-1")
    ledger_a.append(
        event_type="chat.message",
        actor_id="alice",
        intent_id="int-1",
        object_ref="ai://capsule/cap-1",
        authority_ref="alice",
        evidence={"text": "LGTM"},
        verifier="manual",
        passed=True,
    )

    mgr_a = PortableSessionManager(
        intent_store=intent_store_a,
        capsule_store=capsule_store_a,
        causal_ledger=ledger_a,
    )
    snap = mgr_a.capture_session(
        owner="alice",
        intent_ids=["int-1"],
        capsule_ids=["cap-1"],
        capability_checker=_always_allow_checker,
    )
    export = mgr_a.export_session(snap.session_id)

    # Machine B (fresh stores)
    intent_store_b = IntentCellStore(":memory:")
    capsule_store_b = StateCapsuleStore(":memory:")
    ledger_b = CausalLedger(":memory:")

    mgr_b = PortableSessionManager(
        intent_store=intent_store_b,
        capsule_store=capsule_store_b,
        causal_ledger=ledger_b,
    )
    restored = mgr_b.import_and_restore(
        export,
        capability_checker=_always_allow_checker,
        recipient="bob",
        overwrite=True,
    )

    assert restored.state == SessionState.RESTORED.value
    assert len(intent_store_b.list()) == 1
    assert len(capsule_store_b.list()) == 1
    # Chat history is carried in the snapshot (not re-logged), but the
    # snapshot itself includes the chat.
    assert len(restored.chat_history) >= 1


# ---------------------------------------------------------------------------
# Test 2: Denial — missing capability prevents session capture
# ---------------------------------------------------------------------------

def test_session_capture_denied():
    intent_store = IntentCellStore(":memory:")
    intent_store.create(owner="alice", goal="x", intent_id="int-1")
    capsule_store = StateCapsuleStore(":memory:")

    mgr = PortableSessionManager(intent_store=intent_store, capsule_store=capsule_store)

    with pytest.raises(SessionCapabilityDeniedError):
        mgr.capture_session(
            owner="alice",
            intent_ids=["int-1"],
            capability_checker=_always_deny_checker,
        )


# ---------------------------------------------------------------------------
# Test 3: Denial — expired packet is rejected
# ---------------------------------------------------------------------------

def test_expired_packet_rejected():
    capsule_store = StateCapsuleStore(":memory:")
    capsule = capsule_store.create(owner="s", title="old", capsule_id="c1")
    transport = InProcessAgentTransport()
    port = AgentPort(transport=transport)

    teleporter = StateTeleporter(
        agent_port=port,
        capability_checker=_always_allow_checker,
    )
    teleporter.register_agent_secret("agent-s", b"secret-s")
    teleporter.register_agent_secret("agent-d", b"secret-s")

    # Create a packet with immediate expiry (0 seconds TTL)
    packet = teleporter.create_packet(
        capsule=capsule,
        source_agent_ref="ai://agent/agent-s",
        destination_agent_ref="ai://agent/agent-d",
        expires_in_seconds=0,
    )
    packet = teleporter.sign_packet(packet, "agent-s", b"secret-s")

    # Manually advance clock? packet.expires_at is already in the past.
    time.sleep(0.001)  # ensure clock moves
    with pytest.raises(ExpiredPacketError):
        teleporter.verify_received_packet(packet, "agent-d", b"secret-s")


# ---------------------------------------------------------------------------
# Test 4: Denial — tampered proof rejected in selective sync
# ---------------------------------------------------------------------------

def test_tampered_proof_rejected():
    capsule_store = StateCapsuleStore(":memory:")
    capsule = capsule_store.create(owner="peer", title="secure")
    journal = CapsuleSyncJournal(":memory:")
    svc = SelectiveEncryptedSyncService(capsule_store, journal)
    svc.register_peer_profile(SyncPeerProfile(peer_id="peer-1", trust_domain="lab", clearance_level=5))
    svc.register_peer_secret("peer-1", b"secret")
    svc.set_capsule_metadata(capsule.capsule_id, {"sensitivity_level": 3})
    svc.add_rule(SyncPolicyRule("r1", "sensitivity_max", {"max_level": 5}))

    export: SelectiveEncryptedExport = svc.request_sync(capsule.capsule_id, "peer-1", "backup")
    # Tamper
    export.policy_proof["evaluations"][0]["allowed"] = False
    export.policy_proof["evaluations"][0]["reason"] = "tampered"

    with pytest.raises(SyncAuthorizationDeniedError, match="tampered"):
        svc.receive_sync(export, "peer-1", verify_proof=True)


# ---------------------------------------------------------------------------
# Test 5: Serialization — WorkStatePacket round‑trip
# ---------------------------------------------------------------------------

def test_work_state_packet_serialization():
    packet = WorkStatePacket(
        capsule_id="cap-1",
        source_agent_ref="ai://agent/alice",
        destination_agent_ref="ai://agent/bob",
        state_blob={"artifacts": {"doc": "content"}},
        transfer_policy=[],
        metadata={"version": 1},
    )
    js = packet.to_json()
    restored = WorkStatePacket.from_json(js)
    assert restored.packet_id == packet.packet_id
    assert restored.capsule_id == "cap-1"
    assert restored.state_blob == {"artifacts": {"doc": "content"}}


# ---------------------------------------------------------------------------
# Test 6: Serialization — SelectiveEncryptedExport round‑trip
# ---------------------------------------------------------------------------

def test_selective_encrypted_export_serialization():
    capsule_store = StateCapsuleStore(":memory:")
    cap = capsule_store.create(owner="o", title="t")
    journal = CapsuleSyncJournal(":memory:")
    svc = SelectiveEncryptedSyncService(capsule_store, journal)
    svc.register_peer_profile(SyncPeerProfile(peer_id="p1", trust_domain="td", clearance_level=9))
    svc.register_peer_secret("p1", b"secret")
    svc.set_capsule_metadata(cap.capsule_id, {"sensitivity_level": 1})
    svc.add_rule(SyncPolicyRule("r", "sensitivity_max", {"max_level": 5}))

    orig = svc.request_sync(cap.capsule_id, "p1", "migration")
    d = selective_export_to_dict(orig)
    restored = selective_export_from_dict(d)
    assert restored.encrypted_export.capsule_id == cap.capsule_id
    assert restored.policy_proof == orig.policy_proof


# ---------------------------------------------------------------------------
# Test 7: Edge case — empty snapshot restore is a no‑op
# ---------------------------------------------------------------------------

def test_empty_snapshot_restore_noop():
    service = CrossRuntimeSnapshot(
        intent_store=IntentCellStore(":memory:"),
        capsule_store=StateCapsuleStore(":memory:"),
        capability_checker=_always_allow_checker,
    )
    empty = SnapshotData()
    # Should not raise
    service.restore(empty, dest_ref="anyone")


# ---------------------------------------------------------------------------
# Test 8: Edge case — idempotent migration (export/import twice)
# ---------------------------------------------------------------------------

def test_idempotent_migration():
    capsule_store = StateCapsuleStore(":memory:")
    cap = capsule_store.create(owner="alice", title="dup")
    transport = InProcessAgentTransport()
    port = AgentPort(transport=transport)
    transfer_svc = CapsuleTransferService(capsule_store, port)
    migration_store = ResumableCapsuleMigrationStore(":memory:")
    verifier_mesh = VerifierMesh(":memory:")
    verifier_mesh.register(VerifierSpec(verifier_id="v1", name="pass", verifier_type="static_check", check_data="ok"))
    ledger = CausalLedger(":memory:")

    mgr = ResumableCapsuleMigrationManager(
        capsule_store=capsule_store,
        store=migration_store,
        capsule_transfer_service=transfer_svc,
        verifier_mesh=verifier_mesh,
        ledger=ledger,
        capability_checker=_always_allow_checker,
    )
    mig = mgr.prepare(cap.capsule_id, "ai://agent/a", "ai://agent/b")
    # Call export twice
    exports1 = mgr.export(mig.migration_id)
    exports2 = mgr.export(mig.migration_id)  # idempotent, same result
    assert exports1 == exports2

    # Call transfer twice
    mgr.transfer(mig.migration_id)
    mig_before = migration_store.require(mig.migration_id)
    mgr.transfer(mig.migration_id)
    mig_after = migration_store.require(mig.migration_id)
    assert mig_before.completed_steps == mig_after.completed_steps


# ---------------------------------------------------------------------------
# Test 9: Edge case — conflict resolution with insufficient authority
# ---------------------------------------------------------------------------

def test_conflict_resolution_insufficient_authority():
    def deny_cap(actor, action, ctx):
        return False
    resolver = TeleportConflictResolver(capability_checker=deny_cap)
    conflict = create_conflict(
        capsule_id="c1",
        existing_version="v1",
        incoming_version="v2",
        existing_data={"a": 1},
        incoming_data={"a": 2},
    )
    with pytest.raises(InsufficientAuthorityError):
        resolver.resolve(conflict, required_capabilities=["capsule:resolve"])


# ---------------------------------------------------------------------------
# Test 10: Edge case — identity continuity proof fails if agent missing
# ---------------------------------------------------------------------------

def test_identity_continuity_missing_agent():
    identity = _make_agent_identity("alice")
    id_store = _make_identity_store_with(identity)
    intent_store = IntentCellStore(":memory:")
    intent_store.create(owner="alice", goal="resume", intent_id="int-1")

    prover = IdentityContinuityProver(identity_store=id_store, intent_store=intent_store)
    proof = prover.create_proof(
        agent_ref="ai://agent/alice",
        intent_ref="ai://intent/int-1",
        resume_state_hash=compute_resume_state_hash({"a": 1}),
    )
    signed = prover.sign_proof(proof, identity)

    # Remove alice from store
    id_store._agents.clear()

    verifier = IdentityContinuityVerifier(
        identity_store=id_store,
        capability_gate=_AlwaysAllowGate(),
    )
    with pytest.raises(SignatureVerificationError):
        verifier.verify(signed)


# ---------------------------------------------------------------------------
# Test 11: Edge case — machine handoff rollback with missing capability
# ---------------------------------------------------------------------------

def test_handoff_rollback_missing_capability():
    src_store = StateCapsuleStore(":memory:")
    tgt_store = StateCapsuleStore(":memory:")
    cap = src_store.create(owner="src", title="handoff")
    journal = CapsuleSyncJournal(":memory:")
    session_store = HandoffSessionStore()
    protocol = MachineHandoffProtocol(session_store, src_store, journal)

    allowed = {("ai://agent/src", "capsule:export"), ("ai://agent/tgt", "capsule:import")}
    def checker(agent, cap_name, ctx):
        return (agent, cap_name) in allowed

    session = protocol.initiate_handoff(
        source_ref="ai://agent/src", target_ref="ai://agent/tgt",
        capsule_id=cap.capsule_id, capability_checker=checker,
    )
    export_data = protocol.prepare_export(session.session_id)
    protocol.receive_and_verify_handoff(session.session_id, export_data, tgt_store, checker)
    protocol.complete_handoff(session.session_id, tgt_store)

    # Rollback requires handoff:rollback, which is not in allowed
    with pytest.raises(HandoffDeniedError, match="rollback"):
        protocol.rollback_handoff(session.session_id, target_capsule_store=tgt_store, capability_checker=checker)


# ---------------------------------------------------------------------------
# Test 12: Edge case — state teleporter signature verification fails with wrong secret
# ---------------------------------------------------------------------------

def test_teleporter_signature_mismatch():
    capsule_store = StateCapsuleStore(":memory:")
    capsule = capsule_store.create(owner="a", title="x")
    transport = InProcessAgentTransport()
    port = AgentPort(transport=transport)

    teleporter = StateTeleporter(agent_port=port, capability_checker=_always_allow_checker)
    teleporter.register_agent_secret("agent-s", b"correct-secret")

    packet = teleporter.create_packet(capsule, "ai://agent/agent-s", "ai://agent/agent-d")
    packet = teleporter.sign_packet(packet, "agent-s", b"correct-secret")

    # Verify with wrong secret
    with pytest.raises(TeleportSignatureVerificationError):
        teleporter.verify_received_packet(packet, "agent-d", b"wrong-secret")


# ---------------------------------------------------------------------------
# Test 13: Edge case — resumable migration terminates on verifier failure
# ---------------------------------------------------------------------------

def test_migration_verifier_failure():
    capsule_store = StateCapsuleStore(":memory:")
    cap = capsule_store.create(owner="alice", title="m")
    transport = InProcessAgentTransport()
    port = AgentPort(transport=transport)
    transfer_svc = CapsuleTransferService(capsule_store, port)
    migration_store = ResumableCapsuleMigrationStore(":memory:")
    verifier_mesh = VerifierMesh(":memory:")
    verifier_mesh.register(VerifierSpec(verifier_id="always-fail", name="fail", verifier_type="static_check", check_data=""))

    mgr = ResumableCapsuleMigrationManager(
        capsule_store=capsule_store,
        store=migration_store,
        capsule_transfer_service=transfer_svc,
        verifier_mesh=verifier_mesh,
        capability_checker=_always_allow_checker,
    )
    mig = mgr.prepare(
        cap.capsule_id,
        source_agent_ref="ai://agent/a",
        dest_agent_ref="ai://agent/b",
        policy=[MigrationTransferRequirement(requirement_type="verifier", target="always-fail")],
    )
    mgr.export(mig.migration_id)
    mgr.transfer(mig.migration_id)
    mgr.import_capsule(mig.migration_id)

    with pytest.raises(MigrationVerificationFailureError):
        mgr.complete(mig.migration_id)


# ---------------------------------------------------------------------------
# Test 14: Edge case — cross‑runtime snapshot restore with overwrite=False fails on conflict
# ---------------------------------------------------------------------------

def test_cross_runtime_snapshot_conflict_no_overwrite():
    intent_store = IntentCellStore(":memory:")
    intent_store.create(owner="alice", goal="original", intent_id="int-1")
    capsule_store = StateCapsuleStore(":memory:")
    capsule_store.create(owner="alice", title="original", capsule_id="cap-1")

    service = CrossRuntimeSnapshot(
        intent_store=intent_store,
        capsule_store=capsule_store,
        capability_checker=_always_allow_checker,
    )
    snap = service.capture(source_ref="alice")

    # Restore into the same stores without overwrite
    with pytest.raises(SnapshotConflictError):
        service.restore(snap, dest_ref="alice", overwrite=False)


# ---------------------------------------------------------------------------
# Test 15: Edge case — idempotent receive on state teleporter
# ---------------------------------------------------------------------------

def test_teleporter_receive_idempotent():
    capsule_store = StateCapsuleStore(":memory:")
    capsule = capsule_store.create(owner="s", title="data")
    transport = InProcessAgentTransport()
    port = AgentPort(transport=transport)

    teleporter = StateTeleporter(agent_port=port, capability_checker=_always_allow_checker)
    teleporter.register_agent_secret("agent-s", b"shared")
    teleporter.register_agent_secret("agent-d", b"shared")

    packet1 = teleporter.create_packet(capsule, "ai://agent/agent-s", "ai://agent/agent-d")
    packet1 = teleporter.sign_packet(packet1, "agent-s", b"shared")
    teleporter.send_packet(packet1, "agent-s")

    packet2 = teleporter.create_packet(capsule, "ai://agent/agent-s", "ai://agent/agent-d")
    packet2 = teleporter.sign_packet(packet2, "agent-s", b"shared")
    teleporter.send_packet(packet2, "agent-s")

    received = teleporter.receive_packet("agent-d")
    assert len(received) == 2  # both are delivered
    assert teleporter.verify_received_packet(received[0], "agent-d", b"shared")
    assert teleporter.verify_received_packet(received[1], "agent-d", b"shared")


# ---------------------------------------------------------------------------
# Run acceptance suite integration test
# ---------------------------------------------------------------------------

def test_acceptance_suite_all_pass():
    """Ensure the acceptance suite from the review is still passing."""
    from agent_environment_lab.ai_native.state_continuity_acceptance_suite import (
        StateContinuityAcceptanceSuite,
    )
    suite = StateContinuityAcceptanceSuite()
    results = suite.run_full_acceptance()
    for name, result in results.items():
        assert result.passed, f"Acceptance scenario '{name}' failed: {result.errors}"
