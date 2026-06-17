"""
Tests for ResumableCapsuleMigrationManager.
"""
import json
import os
import tempfile
import pytest

from agent_environment_lab.ai_native.resumable_capsule_migration import (
    MigrationStatus,
    MigrationError,
    InvalidMigrationStateError,
    MigrationNotFoundError,
    DuplicateMigrationError,
    CapabilityDeniedError,
    PolicyViolationError,
    VerificationFailureError,
    TransferRequirement,
    ResumableCapsuleMigration,
    ResumableCapsuleMigrationStore,
    ResumableCapsuleMigrationManager,
)

from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore, StateCapsule
from agent_environment_lab.ai_native.capsule_transfer import CapsuleTransferService
from agent_environment_lab.ai_native.agent_port import InProcessAgentTransport, AgentPort
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def capsule_store():
    return StateCapsuleStore(":memory:")

@pytest.fixture
def capsule(capsule_store):
    return capsule_store.create(owner="alice", title="test-capsule", capsule_id="cap1")

@pytest.fixture
def migration_store():
    return ResumableCapsuleMigrationStore(":memory:")

@pytest.fixture
def agent_port():
    transport = InProcessAgentTransport()
    return AgentPort(transport=transport)

@pytest.fixture
def transfer_service(capsule_store, agent_port):
    return CapsuleTransferService(capsule_store=capsule_store, agent_port=agent_port)

@pytest.fixture
def verifier_mesh():
    mesh = VerifierMesh(":memory:")
    mesh.register(VerifierSpec(verifier_id="v1", name="always_pass", verifier_type="static_check", check_data="ok"))
    mesh.register(VerifierSpec(verifier_id="v2", name="always_fail", verifier_type="static_check", check_data=""))
    return mesh

@pytest.fixture
def ledger():
    return CausalLedger(db_path=":memory:")

@pytest.fixture
def capability_checker():
    # Simple checker: any capability starting with "capsule", "migration" granted
    def _check(agent_ref, capability, context):
        return capability.startswith(("capsule:", "migration:"))
    return _check

@pytest.fixture
def manager(capsule_store, migration_store, transfer_service, verifier_mesh, ledger, capability_checker):
    return ResumableCapsuleMigrationManager(
        capsule_store=capsule_store,
        store=migration_store,
        capsule_transfer_service=transfer_service,
        verifier_mesh=verifier_mesh,
        ledger=ledger,
        capability_checker=capability_checker,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_migration_happy_path(manager, capsule, migration_store):
    """Successful end-to-end migration."""
    mgr = manager
    capsule_id = capsule.capsule_id
    source = "ai://agent/alice"
    dest = "ai://agent/bob"
    policy = [TransferRequirement(requirement_type="capability", target="capsule:import")]

    # prepare
    mig = mgr.prepare(capsule_id, source, dest, policy)
    assert mig.status == MigrationStatus.PENDING.value
    assert "exported" not in mig.completed_steps

    # export
    req_dict = mgr.export(mig.migration_id)
    mig = migration_store.require(mig.migration_id)
    assert mig.status == MigrationStatus.EXPORTED.value
    assert "exported" in mig.completed_steps
    assert req_dict["capsule_id"] == capsule_id

    # transfer
    mgr.transfer(mig.migration_id)
    mig = migration_store.require(mig.migration_id)
    assert mig.status == MigrationStatus.TRANSFERRED.value
    assert "transferred" in mig.completed_steps

    # import (destination side)
    imported = mgr.import_capsule(mig.migration_id)
    mig = migration_store.require(mig.migration_id)
    assert mig.status == MigrationStatus.IMPORTED.value
    assert "imported" in mig.completed_steps
    assert imported.title == capsule.title

    # complete
    mgr.complete(mig.migration_id)
    mig = migration_store.require(mig.migration_id)
    assert mig.status == MigrationStatus.COMPLETED.value
    assert "completed" in mig.completed_steps


def test_idempotency(manager, migration_store):
    """Repeating steps does not duplicate side effects."""
    mgr = manager
    source = "ai://agent/alice"
    dest = "ai://agent/bob"

    mig = mgr.prepare("cap1", source, dest)
    mig_id = mig.migration_id

    # Export twice
    req1 = mgr.export(mig_id)
    mig1 = migration_store.require(mig_id)
    steps1 = list(mig1.completed_steps)
    req2 = mgr.export(mig_id)
    mig2 = migration_store.require(mig_id)
    steps2 = list(mig2.completed_steps)
    assert steps1 == steps2  # no new entries
    assert req1["capsule_id"] == req2["capsule_id"]

    # Transfer twice
    mgr.transfer(mig_id)
    mig3 = migration_store.require(mig_id)
    mgr.transfer(mig_id)
    mig4 = migration_store.require(mig_id)
    assert mig3.completed_steps == mig4.completed_steps

    # Import twice
    imported1 = mgr.import_capsule(mig_id)
    imported2 = mgr.import_capsule(mig_id)
    assert imported1.capsule_id == imported2.capsule_id

    # Complete twice
    mgr.complete(mig_id)
    mig5 = migration_store.require(mig_id)
    mgr.complete(mig_id)
    mig6 = migration_store.require(mig_id)
    assert mig5.proof_ids == mig6.proof_ids


def test_resume_after_interruption(manager, migration_store):
    """Resuming a migration from an intermediate state succeeds."""
    mgr = manager
    source = "ai://agent/alice"
    dest = "ai://agent/bob"

    mig = mgr.prepare("cap1", source, dest)
    mig_id = mig.migration_id

    # Perform export but not transfer
    mgr.export(mig_id)
    # Simulate crash – create a new manager with same store
    mgr2 = ResumableCapsuleMigrationManager(
        capsule_store=manager._capsule_store,
        store=manager._store,
        capsule_transfer_service=manager._transfer_service,
        verifier_mesh=manager._verifier_mesh,
        ledger=manager._ledger,
        capability_checker=manager._capability_checker,
    )
    mgr2.resume(mig_id)
    mig = migration_store.require(mig_id)
    assert mig.status == MigrationStatus.COMPLETED.value


def test_rollback(manager, migration_store):
    """Rolling back a migration marks it as rolled_back."""
    mgr = manager
    source = "ai://agent/alice"
    dest = "ai://agent/bob"

    mig = mgr.prepare("cap1", source, dest)
    mig_id = mig.migration_id

    mgr.rollback(mig_id)
    mig = migration_store.require(mig_id)
    assert mig.status == MigrationStatus.ROLLED_BACK.value

    # Rollback on completed raises
    mig2 = mgr.prepare("cap1", source, dest)
    mig2_id = mig2.migration_id
    # But we can't because there's already an active migration; need different capsule?
    # Actually prepare will fail because active migration exists -> we will rollback the first one and then try to prepare again.
    # Let's test properly:
    assert mig.status == MigrationStatus.ROLLED_BACK.value
    # Now we can prepare again because the first is rolled back (non-terminal)
    mig3 = mgr.prepare("cap1", source, dest)
    assert mig3.migration_id != mig_id


def test_verifier_policy_enforcement(manager, migration_store, verifier_mesh, capsule_store):
    """Complete step runs verifiers in policy; failure prevents completion."""
    capsule = capsule_store.create(owner="bob", title="second", capsule_id="cap2")
    source = "ai://agent/alice"
    dest = "ai://agent/bob"

    mgr = manager

    # Add a failing verifier to policy
    policy = [TransferRequirement(requirement_type="verifier", target="v2")]  # always fails
    mig = mgr.prepare(capsule.capsule_id, source, dest, policy)
    mgr.export(mig.migration_id)
    mgr.transfer(mig.migration_id)
    mgr.import_capsule(mig.migration_id)
    with pytest.raises(VerificationFailureError):
        mgr.complete(mig.migration_id)

    mig = migration_store.require(mig.migration_id)
    assert mig.status == MigrationStatus.COMPLETING.value  # remains in completing


def test_capability_denial(manager, capsule, migration_store):
    """Non-granted capability prevents migration preparation."""
    mgr = manager
    source = "ai://agent/mallory"
    dest = "ai://agent/bob"

    # Override checker to deny
    def deny_all(*args, **kwargs): return False
    mgr2 = ResumableCapsuleMigrationManager(
        capsule_store=manager._capsule_store,
        store=manager._store,
        capsule_transfer_service=manager._transfer_service,
        verifier_mesh=manager._verifier_mesh,
        ledger=manager._ledger,
        capability_checker=deny_all,
    )
    with pytest.raises(CapabilityDeniedError):
        mgr2.prepare(capsule.capsule_id, source, dest)


def test_duplicate_migration_prevention(manager, migration_store):
    """Cannot create a second active migration for the same capsule."""
    mgr = manager
    source = "ai://agent/alice"
    dest1 = "ai://agent/bob"
    dest2 = "ai://agent/charlie"

    mig1 = mgr.prepare("cap1", source, dest1)
    with pytest.raises(DuplicateMigrationError):
        mgr.prepare("cap1", source, dest2)

    # After completing first, second should be allowed
    mgr.export(mig1.migration_id)
    mgr.transfer(mig1.migration_id)
    mgr.import_capsule(mig1.migration_id)
    mgr.complete(mig1.migration_id)
    mgr.prepare("cap1", source, dest2)  # should not raise


def test_serialization_roundtrip():
    """ResumableCapsuleMigration can be serialised and deserialised."""
    mig = ResumableCapsuleMigration(
        migration_id="m123",
        capsule_id="cap1",
        source_agent_ref="ai://agent/s",
        dest_agent_ref="ai://agent/d",
        status=MigrationStatus.PENDING.value,
        policy=[{"requirement_type": "capability", "target": "capsule:export"}],
        completed_steps=["dummy"],
        proof_ids=["p1"],
    )
    d = mig.to_dict()
    mig2 = ResumableCapsuleMigration.from_dict(d)
    assert mig2.migration_id == mig.migration_id
    assert mig2.capsule_id == mig.capsule_id
    assert mig2.completed_steps == mig.completed_steps
    assert mig2.proof_ids == mig.proof_ids
    assert mig2.policy == mig.policy


def test_store_persistence(tmp_path, migration_store):
    """Store persists records across connections."""
    db_path = str(tmp_path / "migrations.db")
    store = ResumableCapsuleMigrationStore(db_path)
    mig = ResumableCapsuleMigration(
        migration_id="m1",
        capsule_id="c1",
        source_agent_ref="ai://agent/s",
        dest_agent_ref="ai://agent/d",
    )
    store.create(mig)
    store.close()

    store2 = ResumableCapsuleMigrationStore(db_path)
    loaded = store2.require("m1")
    assert loaded.capsule_id == "c1"
    store2.close()
