"""
State continuity acceptance suite: exercisers for delta streams, resumable migration,
snapshots, identity continuity, encrypted sync, and conflict resolution.

Each acceptance method composes the relevant primitives into a focused,
deterministic scenario that passes or raises.  Authority, policy, and side
effects are gated by explicit capability/verifier inputs – the suite can be
parameterised with failing checkers to verify fail‑closed behaviour.

All state transitions are observable via the returned AcceptanceResult records.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from agent_environment_lab.ai_native.capsule_delta_stream import (
    CapsuleDeltaStream,
    DeltaEntry,
    compute_diff,
    hash_value,
    hash_capsule_state,
)
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.cross_runtime_snapshot import (
    CrossRuntimeSnapshot,
    SnapshotData,
)
from agent_environment_lab.ai_native.encrypted_capsule_sync import (
    EncryptedCapsuleSyncService,
)
from agent_environment_lab.ai_native.identity_continuity_proof import (
    ContinuityProof,
    ContinuityProofStore,
    IdentityContinuityProver,
    IdentityContinuityVerifier,
    ProofState,
    compute_resume_state_hash,
)
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.machine_handoff_protocol import (
    HandoffSession,
    HandoffSessionStore,
    MachineHandoffProtocol,
)
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.resumable_capsule_migration import (
    ResumableCapsuleMigrationManager,
    ResumableCapsuleMigrationStore,
    TransferRequirement as MigrationTransferRequirement,
)
from agent_environment_lab.ai_native.selective_encrypted_sync import (
    SelectiveEncryptedSyncService,
    SyncPeerProfile,
    SyncPolicyRule,
)
from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore
from agent_environment_lab.ai_native.teleport_conflict_policy import (
    TeleportConflict,
    TeleportConflictResolver,
    create_conflict,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.portable_session_replacement import (
    PortableSessionManager,
    PortableSessionSnapshot,
    SessionSnapshotStore,
    SessionState,
    TransferRequirement as SessionTransferRequirement,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.agent_port import InProcessAgentTransport, AgentPort
from agent_environment_lab.ai_native.capsule_transfer import CapsuleTransferService

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class AcceptanceResult:
    scenario: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_capability_checker(allowed: bool = True) -> Callable[[str, str, Dict[str, Any]], bool]:
    """Simple permissive or denying checker."""
    def _check(agent_ref: str, capability: str, context: Dict[str, Any]) -> bool:
        return allowed
    return _check


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------

class StateContinuityAcceptanceSuite:
    """
    Acceptance suite that can exercise the state-continuity primitives
    end‑to‑end or individually.

    Stores, verifiers, and capability checkers are created fresh for each
    call so that every test is deterministic and isolated.
    """

    def run_delta_stream_acceptance(self) -> AcceptanceResult:
        """Create two capsule states and verify correct delta stream."""
        try:
            store = StateCapsuleStore(":memory:")
            capsule1 = store.create(owner="a", title="v1")
            capsule2 = store.create(owner="a", title="v2")
            stream = CapsuleDeltaStream(capsule_store=store)
            deltas = stream.delta_between_ids(capsule2.capsule_id, capsule1.capsule_id)
            # Expect at least title modification
            has_title_mod = any(
                d.field_path == ("title",) and d.delta_type == "modify"
                for d in deltas
            )
            if not has_title_mod:
                raise AssertionError("Expected title delta missing")
            return AcceptanceResult("delta_stream", True, {"delta_count": len(deltas)})
        except Exception as e:
            return AcceptanceResult("delta_stream", False, errors=[str(e)])

    def run_resumable_migration_acceptance(self) -> AcceptanceResult:
        """Exercise full migration lifecycle with capability & verifier checks."""
        try:
            capsule_store = StateCapsuleStore(":memory:")
            cap = capsule_store.create(owner="alice", title="migrate-me")
            migration_store = ResumableCapsuleMigrationStore(":memory:")

            # Set up a minimal transfer service using in‑process transport
            transport = InProcessAgentTransport()
            agent_port = AgentPort(transport=transport)
            transfer_svc = CapsuleTransferService(capsule_store, agent_port)

            verifier_mesh = VerifierMesh(":memory:")
            verifier_mesh.register(VerifierSpec(
                verifier_id="v1", name="pass", verifier_type="static_check", check_data="ok",
            ))

            ledger = CausalLedger(":memory:")

            manager = ResumableCapsuleMigrationManager(
                capsule_store=capsule_store,
                store=migration_store,
                capsule_transfer_service=transfer_svc,
                verifier_mesh=verifier_mesh,
                ledger=ledger,
                capability_checker=_make_capability_checker(True),
            )

            mig = manager.prepare(
                cap.capsule_id,
                source_agent_ref="ai://agent/alice",
                dest_agent_ref="ai://agent/bob",
                policy=[MigrationTransferRequirement(requirement_type="verifier", target="v1")],
            )
            manager.export(mig.migration_id)
            manager.transfer(mig.migration_id)
            manager.import_capsule(mig.migration_id)
            completed = manager.complete(mig.migration_id)
            if completed.status != "completed":
                raise AssertionError(f"Migration not completed: {completed.status}")
            return AcceptanceResult("resumable_migration", True, {"migration_id": mig.migration_id})
        except Exception as e:
            return AcceptanceResult("resumable_migration", False, errors=[str(e)])

    def run_cross_runtime_snapshot_acceptance(self) -> AcceptanceResult:
        """Capture and restore a cross‑runtime snapshot with successful checks."""
        try:
            intent_store = IntentCellStore(":memory:")
            intent_store.create(owner="alice", goal="test", intent_id="int-1")
            capsule_store = StateCapsuleStore(":memory:")
            capsule_store.create(owner="alice", title="doc", capsule_id="cap-1")
            ledger = CausalLedger(":memory:")

            snapshot_service = CrossRuntimeSnapshot(
                intent_store=intent_store,
                capsule_store=capsule_store,
                causal_ledger=ledger,
                capability_checker=_make_capability_checker(True),
            )
            snap = snapshot_service.capture(source_ref="alice")
            assert len(snap.intents) == 1
            assert len(snap.capsules) == 1

            # Restore into fresh stores
            new_intents = IntentCellStore(":memory:")
            new_capsules = StateCapsuleStore(":memory:")
            restore_service = CrossRuntimeSnapshot(
                intent_store=new_intents,
                capsule_store=new_capsules,
                capability_checker=_make_capability_checker(True),
            )
            restore_service.restore(snap, dest_ref="bob")
            if len(new_intents.list()) != 1 or len(new_capsules.list()) != 1:
                raise AssertionError("Restore did not bring back objects")
            return AcceptanceResult("cross_runtime_snapshot", True, {"snapshot_id": snap.snapshot_id})
        except Exception as e:
            return AcceptanceResult("cross_runtime_snapshot", False, errors=[str(e)])

    def run_identity_continuity_acceptance(self) -> AcceptanceResult:
        """Create and verify an identity‑continuity proof."""
        try:
            from agent_environment_lab.agent_identity import (
                AgentIdentity,
                AgentIdentityStore,
            )
            import secrets
            from agent_environment_lab._vendored_ed25519 import public_key_from_seed

            # Build a minimal agent identity
            private = secrets.token_bytes(32)
            public = public_key_from_seed(private)
            identity = AgentIdentity(
                agent_id="alice",
                display_name="Alice",
                public_key=public,
                private_key=private,
                default_subject="alice",
            )
            # Store
            import tempfile
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
            tmp.close()
            id_store = AgentIdentityStore(tmp.name)
            id_store._agents[identity.agent_id] = identity

            intent_store = IntentCellStore(":memory:")
            intent_store.create(owner="alice", goal="resume", intent_id="int-1")

            prover = IdentityContinuityProver(
                identity_store=id_store,
                intent_store=intent_store,
            )
            proof = prover.create_proof(
                agent_ref="ai://agent/alice",
                intent_ref="ai://intent/int-1",
                resume_state_hash=compute_resume_state_hash({"phase": "mid"}),
            )
            signed = prover.sign_proof(proof, identity)

            # Verifier with capability gate (allow all)
            from agent_environment_lab.models import Action
            from agent_environment_lab.capabilities import CapabilityGate, GateDecision
            class AllowingGate(CapabilityGate):
                def authorize_action(self, action, subject_id, context, capability_id):
                    return GateDecision(allowed=True, reason="acceptance")
            verifier = IdentityContinuityVerifier(
                identity_store=id_store,
                capability_gate=AllowingGate(),
            )
            verified = verifier.verify(signed)
            if verified.state != ProofState.VERIFIED.value:
                raise AssertionError(f"Proof not verified: {verified.state}")
            return AcceptanceResult("identity_continuity", True, {"proof_id": proof.proof_id})
        except Exception as e:
            return AcceptanceResult("identity_continuity", False, errors=[str(e)])

    def run_encrypted_sync_acceptance(self) -> AcceptanceResult:
        """Selective encrypted sync with policy checks."""
        try:
            capsule_store = StateCapsuleStore(":memory:")
            cap = capsule_store.create(owner="agent", title="secret")
            journal = CapsuleSyncJournal(":memory:")
            sync_svc = SelectiveEncryptedSyncService(capsule_store, journal)

            # Configure peer profiles and secrets
            sync_svc.register_peer_profile(SyncPeerProfile(
                peer_id="peer-x", trust_domain="lab", clearance_level=5,
            ))
            sync_svc.register_peer_secret("peer-x", b"supersecret")
            sync_svc.set_capsule_metadata(cap.capsule_id, {
                "sensitivity_level": 3,
            })
            sync_svc.add_rule(SyncPolicyRule("r1", "sensitivity_max", {"max_level": 5}))

            selective_export = sync_svc.request_sync(cap.capsule_id, "peer-x", "backup")
            capsule_back = sync_svc.receive_sync(selective_export, "peer-x", verify_proof=True)
            if capsule_back.capsule_id != cap.capsule_id:
                raise AssertionError("Capsule ID mismatch after sync")
            return AcceptanceResult("encrypted_sync", True, {"capsule_id": cap.capsule_id})
        except Exception as e:
            return AcceptanceResult("encrypted_sync", False, errors=[str(e)])

    def run_conflict_acceptance(self) -> AcceptanceResult:
        """Resolve a teleport conflict using last‑writer‑wins."""
        try:
            resolver = TeleportConflictResolver()
            conflict = create_conflict(
                capsule_id="cap-1",
                existing_version="v1",
                incoming_version="v2",
                existing_data={"a": 1},
                incoming_data={"a": 2, "b": 3},
                metadata={"strategy": "last_writer_wins"},
            )
            decision = resolver.resolve(conflict)
            if decision.outcome != "resolved":
                raise AssertionError(f"Unexpected outcome: {decision.outcome}")
            if decision.resolved_data.get("a") != 2:
                raise AssertionError("Resolved data did not reflect incoming")
            return AcceptanceResult("conflict", True, {"conflict_id": conflict.conflict_id})
        except Exception as e:
            return AcceptanceResult("conflict", False, errors=[str(e)])

    def run_machine_handoff_acceptance(self) -> AcceptanceResult:
        """Full machine handoff from source to target."""
        try:
            src_store = StateCapsuleStore(":memory:")
            tgt_store = StateCapsuleStore(":memory:")
            cap = src_store.create(owner="agent-src", title="transfer")
            journal = CapsuleSyncJournal(":memory:")
            session_store = HandoffSessionStore()
            protocol = MachineHandoffProtocol(session_store, src_store, journal)

            allowed = {("ai://agent/src", "capsule:export"), ("ai://agent/tgt", "capsule:import"),
                       ("ai://agent/src", "handoff:rollback")}
            checker = _make_capability_checker(allowed)

            session = protocol.initiate_handoff(
                source_ref="ai://agent/src", target_ref="ai://agent/tgt",
                capsule_id=cap.capsule_id, capability_checker=checker,
            )
            export_data = protocol.prepare_export(session.session_id)
            protocol.receive_and_verify_handoff(
                session.session_id, export_data, tgt_store, checker,
            )
            protocol.complete_handoff(session.session_id, tgt_store)
            if tgt_store.get(cap.capsule_id) is None:
                raise AssertionError("Capsule not present in target")
            return AcceptanceResult("machine_handoff", True, {"session_id": session.session_id})
        except Exception as e:
            return AcceptanceResult("machine_handoff", False, errors=[str(e)])

    def run_portable_session_acceptance(self) -> AcceptanceResult:
        """Capture, export, import‑restore a session snapshot."""
        try:
            intent_store = IntentCellStore(":memory:")
            intent_store.create(owner="alice", goal="task", intent_id="i1")
            capsule_store = StateCapsuleStore(":memory:")
            capsule_store.create(owner="alice", title="notes", capsule_id="c1")
            ledger = CausalLedger(":memory:")
            ledger.append(event_type="chat.message", actor_id="alice", intent_id="i1",
                          object_ref="ai://capsule/c1", authority_ref="alice",
                          evidence={"text": "hello"}, verifier="manual", passed=True)
            mgr = PortableSessionManager(
                intent_store=intent_store,
                capsule_store=capsule_store,
                causal_ledger=ledger,
            )
            snap = mgr.capture_session(
                owner="alice",
                intent_ids=["i1"],
                capsule_ids=["c1"],
                capability_checker=_make_capability_checker(True),
            )
            export = mgr.export_session(snap.session_id)

            # restore into new stores
            new_intents = IntentCellStore(":memory:")
            new_capsules = StateCapsuleStore(":memory:")
            new_ledger = CausalLedger(":memory:")
            mgr2 = PortableSessionManager(
                intent_store=new_intents,
                capsule_store=new_capsules,
                causal_ledger=new_ledger,
            )
            mgr2.import_and_restore(
                export,
                capability_checker=_make_capability_checker(True),
                recipient="bob",
                overwrite=True,
            )
            if len(new_intents.list()) != 1 or len(new_capsules.list()) != 1:
                raise AssertionError("Session restore incomplete")
            return AcceptanceResult("portable_session", True, {"session_id": snap.session_id})
        except Exception as e:
            return AcceptanceResult("portable_session", False, errors=[str(e)])

    def run_authority_denied_acceptance(self) -> AcceptanceResult:
        """Verify that a failing capability checker prevents migration."""
        try:
            capsule_store = StateCapsuleStore(":memory:")
            cap = capsule_store.create(owner="alice", title="secret")
            migration_store = ResumableCapsuleMigrationStore(":memory:")
            manager = ResumableCapsuleMigrationManager(
                capsule_store=capsule_store,
                store=migration_store,
                capability_checker=_make_capability_checker(False),
            )
            manager.prepare(
                cap.capsule_id,
                source_agent_ref="ai://agent/alice",
                dest_agent_ref="ai://agent/mallory",
            )
            return AcceptanceResult("authority_denied", False, errors=["Expected CapabilityDeniedError was not raised"])
        except Exception as e:
            if "CapabilityDenied" in type(e).__name__ or "denied" in str(e).lower():
                return AcceptanceResult("authority_denied", True, {"error": str(e)})
            return AcceptanceResult("authority_denied", False, errors=[f"Wrong exception: {e}"])

    def run_full_acceptance(self) -> Dict[str, AcceptanceResult]:
        """Run every scenario and return named results."""
        results: Dict[str, AcceptanceResult] = {}
        for name, method in [
            ("delta_stream", self.run_delta_stream_acceptance),
            ("resumable_migration", self.run_resumable_migration_acceptance),
            ("cross_runtime_snapshot", self.run_cross_runtime_snapshot_acceptance),
            ("identity_continuity", self.run_identity_continuity_acceptance),
            ("encrypted_sync", self.run_encrypted_sync_acceptance),
            ("conflict", self.run_conflict_acceptance),
            ("machine_handoff", self.run_machine_handoff_acceptance),
            ("portable_session", self.run_portable_session_acceptance),
            ("authority_denied", self.run_authority_denied_acceptance),
        ]:
            results[name] = method()
        return results


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------

def run_acceptance_suite() -> List[AcceptanceResult]:
    """Run the full acceptance suite and return a flat list."""
    suite = StateContinuityAcceptanceSuite()
    results_map = suite.run_full_acceptance()
    return list(results_map.values())
