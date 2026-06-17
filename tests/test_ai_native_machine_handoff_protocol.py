"""
Tests for machine_handoff_protocol module.
"""

import pytest
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.encrypted_capsule_sync import EncryptedCapsuleSyncService
from agent_environment_lab.ai_native.machine_handoff_protocol import (
    HandoffState,
    HandoffSession,
    HandoffSessionStore,
    MachineHandoffProtocol,
    HandoffStateError,
    HandoffDeniedError,
    HandoffVerificationError,
    HandoffRollbackError,
    HandoffSessionNotFoundError,
    HandoffDuplicateError,
    SCHEMA_VERSION,
)


# Test helpers

def make_test_stores():
    """Create in-memory source and target capsule stores with a sample capsule."""
    source_store = StateCapsuleStore(":memory:")
    target_store = StateCapsuleStore(":memory:")
    capsule = source_store.create(owner="agent_src", title="test work")
    source_store.attach_artifact(capsule.capsule_id, "key", "value")
    return source_store, target_store, capsule.capsule_id


def dummy_cap_checker(allow_list=None):
    def checker(agent_ref, action, context):
        if allow_list and (agent_ref, action) in allow_list:
            return True
        return False
    return checker


def dummy_verifier(passed=True):
    def verifier(verifier_id, evidence):
        return passed
    return verifier


class TestHandoffSessionStore:
    def test_create_and_get(self):
        store = HandoffSessionStore()
        session = HandoffSession(source_ref="ai://agent/a", target_ref="ai://agent/b", capsule_id="c1")
        store.create(session)
        fetched = store.get(session.session_id)
        assert fetched.session_id == session.session_id
        assert fetched.state == HandoffState.INITIATED.value

    def test_duplicate_create_raises(self):
        store = HandoffSessionStore()
        s1 = HandoffSession()
        store.create(s1)
        with pytest.raises(HandoffDuplicateError):
            store.create(s1)

    def test_get_missing_raises(self):
        store = HandoffSessionStore()
        with pytest.raises(HandoffSessionNotFoundError):
            store.get("nonexistent")

    def test_state_transition_success(self):
        store = HandoffSessionStore()
        session = HandoffSession()
        store.create(session)
        updated = store.update_state(session.session_id, HandoffState.REQUESTED)
        assert updated.state == HandoffState.REQUESTED.value

    def test_invalid_transition_raises(self):
        store = HandoffSessionStore()
        session = HandoffSession()
        store.create(session)
        with pytest.raises(HandoffStateError):
            store.update_state(session.session_id, HandoffState.COMPLETED)  # cannot jump directly


class TestMachineHandoffProtocol:
    def test_successful_handoff_without_encryption(self):
        src_store, tgt_store, cap_id = make_test_stores()
        journal = CapsuleSyncJournal(":memory:")
        session_store = HandoffSessionStore()
        protocol = MachineHandoffProtocol(session_store, src_store, journal)

        # capability checker: allow export for source, import for target
        allowed = {("ai://agent/src", "capsule:export"), ("ai://agent/tgt", "capsule:import")}
        checker = dummy_cap_checker(allow_list=allowed)

        # initiate
        session = protocol.initiate_handoff(
            source_ref="ai://agent/src",
            target_ref="ai://agent/tgt",
            capsule_id=cap_id,
            capability_checker=checker,
        )
        assert session.state == HandoffState.INITIATED.value

        # prepare export
        export_data = protocol.prepare_export(session.session_id)
        assert export_data["type"] == "plain"
        # state should be REQUESTED
        assert session_store.get(session.session_id).state == HandoffState.REQUESTED.value

        # receive and verify on target side
        session = protocol.receive_and_verify_handoff(
            session_id=session.session_id,
            capsule_export=export_data,
            target_capsule_store=tgt_store,
            capability_checker=checker,
            verifier_runner=None,  # no verifiers required
        )
        assert session.state == HandoffState.TRANSFERRING.value

        # complete
        final = protocol.complete_handoff(session.session_id, target_capsule_store=tgt_store)
        assert final.state == HandoffState.COMPLETED.value
        # capsule should exist in target store
        assert tgt_store.get(cap_id) is not None

    def test_handoff_denied_missing_capability(self):
        src_store, tgt_store, cap_id = make_test_stores()
        journal = CapsuleSyncJournal(":memory:")
        session_store = HandoffSessionStore()
        protocol = MachineHandoffProtocol(session_store, src_store, journal)

        checker = dummy_cap_checker(allow_list=set())  # no capabilities

        with pytest.raises(HandoffDeniedError):
            protocol.initiate_handoff(
                source_ref="ai://agent/src",
                target_ref="ai://agent/tgt",
                capsule_id=cap_id,
                capability_checker=checker,
            )

    def test_handoff_denied_target_import_cap_fails(self):
        src_store, tgt_store, cap_id = make_test_stores()
        journal = CapsuleSyncJournal(":memory:")
        session_store = HandoffSessionStore()
        protocol = MachineHandoffProtocol(session_store, src_store, journal)

        # allow only export
        allowed = {("ai://agent/src", "capsule:export")}
        checker = dummy_cap_checker(allow_list=allowed)

        session = protocol.initiate_handoff(
            source_ref="ai://agent/src",
            target_ref="ai://agent/tgt",
            capsule_id=cap_id,
            capability_checker=checker,
        )
        export_data = protocol.prepare_export(session.session_id)

        with pytest.raises(HandoffDeniedError):
            protocol.receive_and_verify_handoff(
                session_id=session.session_id,
                capsule_export=export_data,
                target_capsule_store=tgt_store,
                capability_checker=checker,
            )
        # session should be FAILED
        s = session_store.get(session.session_id)
        assert s.state == HandoffState.FAILED.value

    def test_verification_failure(self):
        src_store, tgt_store, cap_id = make_test_stores()
        journal = CapsuleSyncJournal(":memory:")
        session_store = HandoffSessionStore()
        protocol = MachineHandoffProtocol(session_store, src_store, journal)

        # full capabilities
        allowed = {("ai://agent/src", "capsule:export"), ("ai://agent/tgt", "capsule:import")}
        checker = dummy_cap_checker(allow_list=allowed)
        # add a policy requirement with a verifier
        session = protocol.initiate_handoff(
            source_ref="ai://agent/src",
            target_ref="ai://agent/tgt",
            capsule_id=cap_id,
            capability_checker=checker,
            policy_requirements=[{"requirement_type": "verifier", "target": "verifier-1"}],
        )
        export_data = protocol.prepare_export(session.session_id)

        # verifier runner that always fails
        failing_verifier = dummy_verifier(passed=False)
        with pytest.raises(HandoffVerificationError):
            protocol.receive_and_verify_handoff(
                session_id=session.session_id,
                capsule_export=export_data,
                target_capsule_store=tgt_store,
                capability_checker=checker,
                verifier_runner=failing_verifier,
            )
        s = session_store.get(session.session_id)
        assert s.state == HandoffState.FAILED.value

    def test_rollback_success(self):
        src_store, tgt_store, cap_id = make_test_stores()
        journal = CapsuleSyncJournal(":memory:")
        session_store = HandoffSessionStore()
        protocol = MachineHandoffProtocol(session_store, src_store, journal)

        allowed = {("ai://agent/src", "capsule:export"), ("ai://agent/tgt", "capsule:import"),
                   ("ai://agent/src", "handoff:rollback")}
        checker = dummy_cap_checker(allow_list=allowed)

        # successful handoff up to COMPLETED
        session = protocol.initiate_handoff(
            source_ref="ai://agent/src", target_ref="ai://agent/tgt",
            capsule_id=cap_id, capability_checker=checker,
        )
        export_data = protocol.prepare_export(session.session_id)
        protocol.receive_and_verify_handoff(
            session.session_id, export_data, tgt_store, checker
        )
        protocol.complete_handoff(session.session_id, tgt_store)

        # Rollback
        rolled = protocol.rollback_handoff(
            session.session_id,
            target_capsule_store=tgt_store,
            capability_checker=checker,
            reason="test rollback",
        )
        assert rolled.state == HandoffState.ROLLED_BACK.value

    def test_rollback_requires_capability(self):
        src_store, tgt_store, cap_id = make_test_stores()
        journal = CapsuleSyncJournal(":memory:")
        session_store = HandoffSessionStore()
        protocol = MachineHandoffProtocol(session_store, src_store, journal)

        # no rollback capability granted
        allowed = {("ai://agent/src", "capsule:export"), ("ai://agent/tgt", "capsule:import")}
        checker = dummy_cap_checker(allow_list=allowed)

        session = protocol.initiate_handoff(
            source_ref="ai://agent/src", target_ref="ai://agent/tgt",
            capsule_id=cap_id, capability_checker=checker,
        )
        export_data = protocol.prepare_export(session.session_id)
        protocol.receive_and_verify_handoff(session.session_id, export_data, tgt_store, checker)
        protocol.complete_handoff(session.session_id, tgt_store)

        with pytest.raises(HandoffDeniedError):
            protocol.rollback_handoff(session.session_id, target_capsule_store=tgt_store,
                                      capability_checker=checker)

    def test_rollback_from_failed_state(self):
        src_store, tgt_store, cap_id = make_test_stores()
        journal = CapsuleSyncJournal(":memory:")
        session_store = HandoffSessionStore()
        protocol = MachineHandoffProtocol(session_store, src_store, journal)

        allowed = {("ai://agent/src", "capsule:export"),
                   ("ai://agent/src", "handoff:rollback")}
        checker = dummy_cap_checker(allow_list=allowed)

        session = protocol.initiate_handoff(
            source_ref="ai://agent/src", target_ref="ai://agent/tgt",
            capsule_id=cap_id, capability_checker=checker,
        )
        # force failure by bypassing receive (just set state)
        protocol.fail_handoff(session.session_id, reason="test failure")

        rolled = protocol.rollback_handoff(
            session.session_id, capability_checker=checker, reason="after failure"
        )
        assert rolled.state == HandoffState.ROLLED_BACK.value

    def test_invalid_transition_during_protocol(self):
        src_store, tgt_store, cap_id = make_test_stores()
        journal = CapsuleSyncJournal(":memory:")
        session_store = HandoffSessionStore()
        protocol = MachineHandoffProtocol(session_store, src_store, journal)

        allowed = {("ai://agent/src", "capsule:export")}
        checker = dummy_cap_checker(allow_list=allowed)
        session = protocol.initiate_handoff(
            source_ref="ai://agent/src", target_ref="ai://agent/tgt",
            capsule_id=cap_id, capability_checker=checker,
        )
        # attempt direct completion from INITIATED -> this should fail because protocol methods use update_state which enforces transitions
        with pytest.raises(HandoffStateError):
            protocol.complete_handoff(session.session_id)

    def test_serialization_roundtrip(self):
        session = HandoffSession(
            session_id="test-1",
            source_ref="ai://agent/a",
            target_ref="ai://agent/b",
            capsule_id="caps-1",
            state=HandoffState.INITIATED.value,
            proof_ids=["proof-1"],
            metadata={"key": "val"},
        )
        data = session.to_dict()
        restored = HandoffSession.from_dict(data)
        assert restored.session_id == "test-1"
        assert restored.source_ref == "ai://agent/a"
        assert restored.state == "initiated"
        assert restored.proof_ids == ["proof-1"]
        assert restored.metadata == {"key": "val"}
        assert restored.schema_version == SCHEMA_VERSION

    def test_cancel_handoff(self):
        src_store, tgt_store, cap_id = make_test_stores()
        journal = CapsuleSyncJournal(":memory:")
        session_store = HandoffSessionStore()
        protocol = MachineHandoffProtocol(session_store, src_store, journal)

        allowed = {("ai://agent/src", "capsule:export")}
        checker = dummy_cap_checker(allow_list=allowed)
        session = protocol.initiate_handoff(
            source_ref="ai://agent/src", target_ref="ai://agent/tgt",
            capsule_id=cap_id, capability_checker=checker,
        )
        cancelled = protocol.cancel_handoff(session.session_id)
        assert cancelled.state == HandoffState.CANCELLED.value
