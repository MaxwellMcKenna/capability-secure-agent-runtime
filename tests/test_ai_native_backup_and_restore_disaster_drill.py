"""
Tests for backup and restore disaster drill.
"""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pytest

from agent_environment_lab.ai_native.backup_and_restore_disaster_drill import (
    DRILL_VERSION,
    AuthorityDeniedError,
    BackupFailedError,
    DisasterConfig,
    DisasterDrill,
    DisasterKind,
    DisasterSimulationError,
    DisasterSimulator,
    DrillPhase,
    DrillPhaseError,
    FullSnapshot,
    RestoreFailedError,
    StoreSnapshot,
    VerificationEntry,
    VerificationFailedError,
    VerificationReport,
    allowed_phases,
    collect_snapshot,
    make_capsule_store_accessor,
    make_contract_store_accessor,
    make_identity_store_accessor,
    make_intent_store_accessor,
    make_instrument_store_accessor,
    make_key_store_accessor,
    make_ledger_accessor,
    make_memory_store_accessor,
    make_mesh_state_accessor,
    make_namespace_accessor,
    make_proof_store_accessor,
    make_wallet_store_accessor,
    run_disaster_drill,
    verify_stores_against_snapshot,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.causal_memory_graph import CausalMemoryGraph, NodeType, Provenance
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.instrument import InstrumentRegistry, InstrumentManifest
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.key_management import KeyManagementStore
from agent_environment_lab.ai_native.namespace import NamespaceCatalog
from agent_environment_lab.ai_native.proof_model import Proof, create_proof
from agent_environment_lab.ai_native.signed_identity import SignedIdentityStore
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore


# ---------------------------------------------------------------------------
# Helpers for test setup
# ---------------------------------------------------------------------------


def _temp_db_path(prefix: str = "") -> str:
    return str(Path(tempfile.mkdtemp()) / f"{prefix or 'test'}.db")


# ---------------------------------------------------------------------------
# State machine tests
# ---------------------------------------------------------------------------


class TestPhaseTransitions:
    """Tests for phase state machine."""

    def test_valid_transitions(self):
        """Test that valid transitions are correctly defined."""
        assert DrillPhase.BACKUP in allowed_phases(DrillPhase.IDLE)
        assert DrillPhase.DISASTER in allowed_phases(DrillPhase.BACKUP)
        assert DrillPhase.FAILED in allowed_phases(DrillPhase.BACKUP)
        assert DrillPhase.RESTORE in allowed_phases(DrillPhase.DISASTER)
        assert DrillPhase.FAILED in allowed_phases(DrillPhase.DISASTER)
        assert DrillPhase.VERIFY in allowed_phases(DrillPhase.RESTORE)
        assert DrillPhase.FAILED in allowed_phases(DrillPhase.RESTORE)
        assert DrillPhase.COMPLETE in allowed_phases(DrillPhase.VERIFY)
        assert DrillPhase.FAILED in allowed_phases(DrillPhase.VERIFY)
        assert DrillPhase.IDLE in allowed_phases(DrillPhase.COMPLETE)
        assert DrillPhase.IDLE in allowed_phases(DrillPhase.FAILED)

    def test_invalid_transition_raises(self):
        """Test that invalid transitions raise DrillPhaseError."""
        drill = DisasterDrill(policy_token="test")
        # Can't verify without backup
        drill._phase = DrillPhase.IDLE
        with pytest.raises(DrillPhaseError):
            drill._transition(DrillPhase.VERIFY)
        # Can't go from backup to verify
        drill._phase = DrillPhase.BACKUP
        with pytest.raises(DrillPhaseError):
            drill._transition(DrillPhase.VERIFY)

    def test_transition_records_history(self):
        """Test that transitions record history."""
        drill = DisasterDrill(policy_token="test")
        drill._transition(DrillPhase.BACKUP)
        assert len(drill.phase_history) == 1
        assert drill.phase_history[0][0] == DrillPhase.BACKUP
        assert drill.phase == DrillPhase.BACKUP

    def test_reset_clears_state(self):
        """Test that reset clears all state."""
        drill = DisasterDrill(policy_token="test")
        drill._transition(DrillPhase.BACKUP)
        drill.reset()
        assert drill.phase == DrillPhase.IDLE
        assert len(drill.phase_history) == 0
        assert drill._snapshot is None


# ---------------------------------------------------------------------------
# Snapshot tests
# ---------------------------------------------------------------------------


class TestCollectSnapshot:
    """Tests for full snapshot collection."""

    def test_collect_snapshot_basic(self):
        """Test basic snapshot collection with simple accessors."""
        collected: Dict[str, Any] = {}

        def make_accessor(name: str, data: dict):
            def acc():
                serialized = json.dumps(data, sort_keys=True).encode("utf-8")
                import hashlib
                checksum = hashlib.sha256(serialized).hexdigest()
                return 1, checksum, data
            return acc

        accessors = {
            "store_a": make_accessor("a", {"key": "value_a"}),
            "store_b": make_accessor("b", {"key": "value_b"}),
        }

        snapshot = collect_snapshot(accessors, metadata={"test": True})
        assert isinstance(snapshot, FullSnapshot)
        assert snapshot.metadata == {"test": True}
        assert "store_a" in snapshot.stores
        assert "store_b" in snapshot.stores
        assert snapshot.stores["store_a"].record_count == 1
        assert snapshot.stores["store_b"].record_count == 1

    def test_collect_snapshot_handles_exceptions(self):
        """Test that snapshot collection handles exceptions gracefully."""
        def failing_accessor():
            raise RuntimeError("simulated failure")

        accessors = {
            "good_store": lambda: (1, "abc", {"ok": True}),
            "bad_store": failing_accessor,
        }
        snapshot = collect_snapshot(accessors)
        assert "good_store" in snapshot.stores
        assert "bad_store" in snapshot.stores
        assert snapshot.stores["good_store"].record_count == 1
        assert snapshot.stores["bad_store"].record_count == 0
        assert snapshot.stores["bad_store"].checksum == ""

    def test_collect_snapshot_is_deterministic(self):
        """Test that snapshot collection is deterministic."""
        accessors = {
            "store": lambda: (1, "abc123", {"x": 1}),
        }
        snap1 = collect_snapshot(accessors)
        snap2 = collect_snapshot(accessors)
        assert snap1.stores["store"].checksum == snap2.stores["store"].checksum


# ---------------------------------------------------------------------------
# Disaster simulation tests
# ---------------------------------------------------------------------------


class TestDisasterSimulator:
    """Tests for disaster simulation."""

    def test_corruption_disaster(self):
        """Test corruption simulation."""
        simulator = DisasterSimulator()
        stores = {"intents": "mock_intent_store", "capsules": "mock_capsule_store"}
        config = DisasterConfig(
            kind=DisasterKind.CORRUPTION,
            target_stores=("intents",),
            severity=0.8,
        )
        result = simulator.simulate(config, stores)
        assert result.kind == DisasterKind.CORRUPTION
        assert "intents" in result.affected_stores
        assert len(result.checksums_broken) > 0

    def test_deletion_disaster(self):
        """Test deletion simulation."""
        simulator = DisasterSimulator()
        stores = {"intents": "mock", "capsules": "mock"}
        config = DisasterConfig(
            kind=DisasterKind.DELETION,
            severity=0.8,
        )
        result = simulator.simulate(config, stores)
        assert result.kind == DisasterKind.DELETION
        assert len(result.affected_stores) == 2
        assert result.records_lost > 0

    def test_key_compromise_disaster(self):
        """Test key compromise simulation."""
        simulator = DisasterSimulator()
        stores = {"keys": "mock_keys", "identities": "mock_identities", "wallet": "mock_wallet"}
        config = DisasterConfig(
            kind=DisasterKind.KEY_COMPROMISE,
            severity=0.6,
        )
        result = simulator.simulate(config, stores)
        assert result.kind == DisasterKind.KEY_COMPROMISE
        # Should affect key-related stores
        affected = set(result.affected_stores)
        assert "keys" in affected

    def test_network_partition_disaster(self):
        """Test network partition simulation."""
        simulator = DisasterSimulator()
        stores = {"mesh": "mock_mesh", "peers": "mock_peers"}
        config = DisasterConfig(
            kind=DisasterKind.NETWORK_PARTITION,
            severity=0.5,
        )
        result = simulator.simulate(config, stores)
        assert result.kind == DisasterKind.NETWORK_PARTITION

    def test_full_loss_disaster(self):
        """Test full loss simulation."""
        simulator = DisasterSimulator()
        stores = {"intents": "mock", "capsules": "mock", "ledger": "mock"}
        config = DisasterConfig(
            kind=DisasterKind.FULL_LOSS,
            severity=1.0,
        )
        result = simulator.simulate(config, stores)
        assert result.kind == DisasterKind.FULL_LOSS
        assert len(result.affected_stores) == 3

    def test_simulator_tracks_history(self):
        """Test that simulator records applied actions."""
        simulator = DisasterSimulator()
        stores = {"store": "mock"}
        config = DisasterConfig(kind=DisasterKind.CORRUPTION, severity=0.3)
        simulator.simulate(config, stores)
        assert len(simulator.applied_actions) > 0


# ---------------------------------------------------------------------------
# Disaster drill tests
# ---------------------------------------------------------------------------


class TestDisasterDrill:
    """Tests for the full disaster drill engine."""

    def test_drill_requires_policy_token(self):
        """Test that drill execution requires a policy token."""
        drill = DisasterDrill()  # No policy token
        accessors = {"store": lambda: (0, "abc", {})}
        drill.configure_accessors(accessors)
        drill.configure_stores({"store": "mock"})
        config = DisasterConfig(kind=DisasterKind.CORRUPTION)
        with pytest.raises(AuthorityDeniedError):
            drill.execute(config)

    def test_drill_requires_accessors(self):
        """Test that backup fails without accessors configured."""
        drill = DisasterDrill(policy_token="test")
        with pytest.raises(BackupFailedError):
            drill.backup()

    def test_drill_success_flow_with_mock_stores(self):
        """Test the full drill flow with mock stores where restore matches backup."""
        store_data = {"x": 1, "y": [2, 3]}

        def accessor():
            serialized = json.dumps(store_data, sort_keys=True).encode("utf-8")
            import hashlib
            return 1, hashlib.sha256(serialized).hexdigest(), store_data

        drill = DisasterDrill(policy_token="test_token")
        drill.configure_accessors({"test_store": accessor})
        drill.configure_stores({"test_store": store_data})

        # Use same accessor for both backup and restore (simulated full match)
        config = DisasterConfig(
            kind=DisasterKind.CORRUPTION,
            target_stores=("test_store",),
            severity=0.1,
        )
        report = drill.execute(config)

        assert report.success is True
        assert report.snapshot is not None
        assert report.disaster is not None
        assert report.restore is not None
        assert report.verification is not None
        assert report.verification.verified is True
        assert DrillsPhase.BACKUP in report.phases_completed
        assert DrillsPhase.VERIFY in report.phases_completed
        assert DrillsPhase.COMPLETE in report.phases_completed

    def test_drill_verification_fails_on_mismatch(self):
        """Test that verification fails when restored state doesn't match snapshot."""
        data1 = {"v": 1}
        data2 = {"v": 2}

        def accessor1():
            import hashlib
            serialized = json.dumps(data1, sort_keys=True).encode("utf-8")
            return 1, hashlib.sha256(serialized).hexdigest(), data1

        def accessor2():
            import hashlib
            serialized = json.dumps(data2, sort_keys=True).encode("utf-8")
            return 1, hashlib.sha256(serialized).hexdigest(), data2

        drill = DisasterDrill(policy_token="test_token")
        drill.configure_accessors({"store": accessor1})
        drill.configure_stores({"store": data1})

        # Backup collects data1
        drill.backup()

        # Simulate disaster
        config = DisasterConfig(kind=DisasterKind.CORRUPTION, severity=0.1)
        drill.simulate_disaster(config)

        # Replace accessor to return different data after "restore"
        drill.configure_accessors({"store": accessor2})
        drill.restore()

        # Verification should fail
        with pytest.raises(VerificationFailedError):
            drill.verify()
        assert drill.phase == DrillPhase.FAILED

    def test_drill_verify_against_snapshot_function(self):
        """Test the standalone verify_stores_against_snapshot function."""
        data = {"a": 1}
        import hashlib
        serialized = json.dumps(data, sort_keys=True).encode("utf-8")
        checksum = hashlib.sha256(serialized).hexdigest()

        snapshot = FullSnapshot(
            snapshot_id="test-id",
            created_at="2024-01-01T00:00:00Z",
            stores={
                "store": StoreSnapshot(
                    store_name="store",
                    record_count=1,
                    checksum=checksum,
                    data=data,
                ),
            },
        )

        def accessor():
            return 1, checksum, data

        report = verify_stores_against_snapshot(snapshot, {"store": accessor})
        assert report.verified is True
        assert len(report.entries) == 1
        assert report.entries[0].matched is True

    def test_drill_verify_against_snapshot_detects_mismatch(self):
        """Test that verify_stores_against_snapshot detects mismatches."""
        import hashlib
        serialized1 = json.dumps({"a": 1}, sort_keys=True).encode("utf-8")
        cs1 = hashlib.sha256(serialized1).hexdigest()
        serialized2 = json.dumps({"a": 2}, sort_keys=True).encode("utf-8")
        cs2 = hashlib.sha256(serialized2).hexdigest()

        snapshot = FullSnapshot(
            snapshot_id="test-id",
            created_at="2024-01-01T00:00:00Z",
            stores={
                "store": StoreSnapshot(
                    store_name="store",
                    record_count=1,
                    checksum=cs1,
                    data={"a": 1},
                ),
            },
        )

        def accessor():
            return 1, cs2, {"a": 2}

        report = verify_stores_against_snapshot(snapshot, {"store": accessor})
        assert report.verified is False
        assert report.entries[0].matched is False

    def test_phase_history_tracks_complete_flow(self):
        """Test that phase history captures all transitions."""
        data = {"x": 1}
        import hashlib
        serialized = json.dumps(data, sort_keys=True).encode("utf-8")
        checksum = hashlib.sha256(serialized).hexdigest()

        def accessor():
            return 1, checksum, data

        drill = DisasterDrill(policy_token="test")
        drill.configure_accessors({"s": accessor})
        drill.configure_stores({"s": data})

        config = DisasterConfig(kind=DisasterKind.CORRUPTION, severity=0.0)
        drill.execute(config)

        history = drill.phase_history
        assert len(history) >= 5  # BACKUP, DISASTER, RESTORE, VERIFY, COMPLETE
        phases_in_order = [p for p, _ in history]
        assert DrillPhase.BACKUP in phases_in_order
        assert DrillPhase.DISASTER in phases_in_order
        assert DrillPhase.RESTORE in phases_in_order
        assert DrillPhase.VERIFY in phases_in_order
        assert DrillPhase.COMPLETE in phases_in_order


# ---------------------------------------------------------------------------
# Integration tests with real stores
# ---------------------------------------------------------------------------


class TestIntegrationWithRealStores:
    """Integration tests using real AI-native stores."""

    def test_backup_restore_intent_store(self):
        """Test snapshotting an IntentCellStore."""
        db_path = _temp_db_path("intents")
        store = IntentCellStore(db_path)
        cell = store.create(owner="test-owner", goal="test goal", budget={"credits": 100})

        accessor = make_intent_store_accessor(store)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0
        items = data.get("items", [])
        assert any(item["intent_id"] == cell.intent_id for item in items)

        # Verify determinism
        count2, checksum2, _ = accessor()
        assert count == count2
        assert checksum == checksum2

        store.close()

    def test_backup_restore_capsule_store(self):
        """Test snapshotting a StateCapsuleStore."""
        db_path = _temp_db_path("capsules")
        store = StateCapsuleStore(db_path)
        cap = store.create(owner="test-owner", title="test capsule")
        store.attach_artifact(cap.capsule_id, "key", "value")

        accessor = make_capsule_store_accessor(store)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0
        items = data.get("items", [])
        assert any(item["capsule_id"] == cap.capsule_id for item in items)

        store.close()

    def test_backup_restore_contract_store(self):
        """Test snapshotting a ContractStore."""
        db_path = _temp_db_path("contracts")
        store = ContractStore(db_path)
        contract = store.create_draft(
            requester_id="req",
            provider_id="prov",
            task="test task",
            price=10.0,
        )

        accessor = make_contract_store_accessor(store)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0

        store.close()

    def test_backup_restore_ledger(self):
        """Test snapshotting a CausalLedger."""
        db_path = _temp_db_path("ledger")
        ledger = CausalLedger(db_path)
        ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="ai://capsule/test",
            authority_ref="ai://capability/test",
            evidence={"key": "val"},
        )

        accessor = make_ledger_accessor(ledger)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0

        ledger.close()

    def test_backup_restore_namespace(self):
        """Test snapshotting a NamespaceCatalog."""
        catalog = NamespaceCatalog()
        catalog.register(
            path="/test/entry",
            object_type="intent",
            object_id="intent-123",
            title="Test Entry",
        )

        accessor = make_namespace_accessor(catalog)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0

    def test_backup_restore_identity_store(self):
        """Test snapshotting a SignedIdentityStore."""
        store = SignedIdentityStore()
        identity = store.create_identity(
            agent_id="agent-test-1",
            display_name="Test Agent",
            trust_domain="test",
        )

        accessor = make_identity_store_accessor(store)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0

    def test_backup_restore_instrument_store(self):
        """Test snapshotting an InstrumentRegistry."""
        db_path = _temp_db_path("instruments")
        registry = InstrumentRegistry(db_path)
        inst = registry.register(
            name="test-instrument",
            version="1.0.0",
            manifest={"type": "test"},
        )

        accessor = make_instrument_store_accessor(registry)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0

        registry.close()

    def test_backup_restore_wallet(self):
        """Test snapshotting a CapabilityWallet."""
        db_path = _temp_db_path("wallet")
        intent_db = _temp_db_path("intents_for_wallet")
        intent_store = IntentCellStore(intent_db)
        wallet = CapabilityWallet(db_path=db_path, intent_store=intent_store)
        grant = wallet.issue_for_intent(
            intent_id="intent-test",
            subject="agent-1",
            adapter="test_adapter",
            allowed_actions=("read", "write"),
        )

        accessor = make_wallet_store_accessor(wallet)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0

        wallet.close()
        intent_store.close()

    def test_backup_restore_keys(self):
        """Test snapshotting a KeyManagementStore."""
        store = KeyManagementStore()
        key = store.create_key(
            owner="test-owner",
            purpose="test-purpose",
        )

        accessor = make_key_store_accessor(store)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0

    def test_backup_restore_proofs(self):
        """Test snapshotting proofs."""
        proof = create_proof(claim="test claim")
        proof.start_verification()
        proof.mark_passed()
        proofs = [proof]

        accessor = make_proof_store_accessor(proofs)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0

    def test_backup_restore_memory(self):
        """Test snapshotting a CausalMemoryGraph."""
        graph = CausalMemoryGraph()
        provenance = Provenance(
            source="test",
            event_id="evt-1",
            actor_id="actor-1",
            authority_ref="ai://capability/test",
        )
        graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="test observation",
            content={"data": "test"},
            provenance=provenance,
        )

        accessor = make_memory_store_accessor(graph)
        count, checksum, data = accessor()
        assert count >= 1
        assert len(checksum) > 0

    def test_full_drill_with_real_stores(self):
        """Test a complete drill using real stores."""
        # Setup stores
        intent_db = _temp_db_path("drill_intents")
        capsule_db = _temp_db_path("drill_capsules")
        contract_db = _temp_db_path("drill_contracts")
        ledger_db = _temp_db_path("drill_ledger")
        instrument_db = _temp_db_path("drill_instruments")
        wallet_db = _temp_db_path("drill_wallet")

        intent_store = IntentCellStore(intent_db)
        capsule_store = StateCapsuleStore(capsule_db)
        contract_store = ContractStore(contract_db)
        ledger = CausalLedger(ledger_db)
        registry = InstrumentRegistry(instrument_db)
        catalog = NamespaceCatalog()
        identity_store = SignedIdentityStore()
        key_store = KeyManagementStore()
        wallet = CapabilityWallet(db_path=wallet_db, intent_store=intent_store)

        # Populate stores
        intent_store.create(owner="owner-1", goal="test goal")
        capsule_store.create(owner="owner-1", title="test capsule")
        contract_store.create_draft(requester_id="r1", provider_id="p1", task="task")
        ledger.append(
            event_type="test.event",
            actor_id="a1",
            intent_id="i1",
            object_ref="ai://capsule/test",
            authority_ref="ai://capability/test",
            evidence={"k": "v"},
        )
        catalog.register(path="/test", object_type="intent", object_id="i1", title="T")
        identity_store.create_identity(agent_id="agent-1", display_name="Agent 1")
        key_store.create_key(owner="owner-1", purpose="signing")
        wallet.issue_for_intent(intent_id="i1", subject="agent-1", adapter="test",
                                allowed_actions=("read",))
        registry.register(name="inst", version="1.0.0", manifest={"type": "test"})

        proof = create_proof(claim="drill proof")
        proof.start_verification()
        proof.mark_passed()

        # Create accessors
        accessors = {
            "intents": make_intent_store_accessor(intent_store),
            "capsules": make_capsule_store_accessor(capsule_store),
            "contracts": make_contract_store_accessor(contract_store),
            "ledger": make_ledger_accessor(ledger),
            "namespace": make_namespace_accessor(catalog),
            "identities": make_identity_store_accessor(identity_store),
            "keys": make_key_store_accessor(key_store),
            "instruments": make_instrument_store_accessor(registry),
            "wallet": make_wallet_store_accessor(wallet),
            "proofs": make_proof_store_accessor([proof]),
        }

        stores = {
            "intents": intent_store,
            "capsules": capsule_store,
            "contracts": contract_store,
            "ledger": ledger,
            "namespace": catalog,
            "identities": identity_store,
            "keys": key_store,
            "instruments": registry,
            "wallet": wallet,
        }

        drill = DisasterDrill(policy_token="drill-admin")
        drill.configure_accessors(accessors)
        drill.configure_stores(stores)

        # Run with minimal severity (no real damage in this test)
        config = DisasterConfig(
            kind=DisasterKind.CORRUPTION,
            target_stores=("intents",),
            severity=0.1,
        )

        report = drill.execute(config)
        assert report.success is True
        assert report.snapshot is not None
        assert report.disaster is not None
        assert report.restore is not None
        assert report.verification is not None
        assert report.verification.verified is True

        # Cleanup
        intent_store.close()
        capsule_store.close()
        contract_store.close()
        ledger.close()
        registry.close()
        wallet.close()

    def test_verify_stores_against_snapshot_with_real_stores(self):
        """Test standalone verification with real stores."""
        intent_db = _temp_db_path("verify_intents")
        store = IntentCellStore(intent_db)
        store.create(owner="o1", goal="g1")

        accessor = make_intent_store_accessor(store)
        _, checksum, data = accessor()

        snapshot = FullSnapshot(
            snapshot_id="snap-1",
            created_at="2024-01-01T00:00:00Z",
            stores={
                "intents": StoreSnapshot(
                    store_name="intents",
                    record_count=1,
                    checksum=checksum,
                    data=data,
                ),
            },
        )

        report = verify_stores_against_snapshot(snapshot, {"intents": accessor})
        assert report.verified is True
        assert report.entries[0].matched is True

        store.close()

    def test_convenience_function(self):
        """Test the convenience function run_disaster_drill."""
        intent_db = _temp_db_path("conv_intents")
        store = IntentCellStore(intent_db)
        store.create(owner="o1", goal="g1")

        accessor = make_intent_store_accessor(store)
        accessors = {"intents": accessor}
        stores = {"intents": store}

        config = DisasterConfig(kind=DisasterKind.CORRUPTION, severity=0.0)
        report = run_disaster_drill(
            accessors=accessors,
            stores=stores,
            disaster_config=config,
            policy_token="admin-token",
        )

        assert report is not None
        assert report.success is True
        assert report.snapshot is not None

        store.close()


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_accessors(self):
        """Test backup with empty accessors list."""
        drill = DisasterDrill(policy_token="test")
        drill.configure_accessors({})
        with pytest.raises(BackupFailedError):
            drill.backup()

    def test_verify_with_missing_accessor(self):
        """Test verification when a store's accessor is missing."""
        import hashlib

        snapshot = FullSnapshot(
            snapshot_id="s1",
            created_at="2024-01-01T00:00:00Z",
            stores={
                "missing_store": StoreSnapshot(
                    store_name="missing_store",
                    record_count=5,
                    checksum="abc",
                    data={},
                ),
            },
        )
        report = verify_stores_against_snapshot(snapshot, {})
        assert report.verified is False
        assert report.entries[0].matched is False
        assert "No accessor" in report.entries[0].details

    def test_serialization_of_drill_report(self):
        """Test that drill report can be serialized."""
        report = (
            DrillReport(
                drill_id="drill-1",
                phases_completed=(DrillPhase.BACKUP, DrillPhase.DISASTER,
                                  DrillPhase.RESTORE, DrillPhase.VERIFY,
                                  DrillPhase.COMPLETE),
                success=True,
                started_at="2024-01-01T00:00:00Z",
                completed_at="2024-01-01T00:01:00Z",
            )
        )
        # Should be serializable via dataclasses.asdict
        import dataclasses
        data = dataclasses.asdict(report)
        assert data["drill_id"] == "drill-1"
        assert data["success"] is True
        assert len(data["phases_completed"]) == 5

    def test_disaster_config_defaults(self):
        """Test disaster config default values."""
        config = DisasterConfig(kind=DisasterKind.CORRUPTION)
        assert config.target_stores == ()
        assert config.severity == 1.0
        assert config.metadata == {}

    def test_store_snapshot_immutability(self):
        """Test that StoreSnapshot is immutable."""
        snap = StoreSnapshot(store_name="test", record_count=1, checksum="abc", data={})
        assert snap.store_name == "test"
        with pytest.raises(Exception):
            snap.record_count = 2  # type: ignore

    def test_verify_empty_snapshot(self):
        """Test verification with an empty snapshot."""
        snapshot = FullSnapshot(
            snapshot_id="empty",
            created_at="2024-01-01T00:00:00Z",
            stores={},
        )
        report = verify_stores_against_snapshot(snapshot, {})
        assert report.verified is True
        assert len(report.entries) == 0
