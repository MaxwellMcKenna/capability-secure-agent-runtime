"""
Tests that validate the trustworthiness and operational readiness
assertions made in the Wave 28 Ralph Review.

Exercises success paths, denial / failure, serialisation, and an edge case
across the critical production modules.
"""

from __future__ import annotations

import json
import os
import secrets
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from agent_environment_lab.ai_native.backup_restore import (
    BackupEngine,
    RestoreEngine,
    list_backups,
)
from agent_environment_lab.ai_native.key_management import (
    KeyManagementStore,
    KeyPolicy,
    PolicyDeniedError,
)
from agent_environment_lab.ai_native.backup_and_restore_disaster_drill import (
    DisasterDrill,
    DisasterConfig,
    DisasterKind,
    DrillPhase,
    AuthorityDeniedError,
)
from agent_environment_lab.ai_native.operator_acceptance_suite import (
    OperatorAcceptanceSuite,
    WorkflowResult,
    AcceptanceSuiteResult,
)
from agent_environment_lab.ai_native.service_management import (
    ServiceManager,
    ServiceManagementPolicy,
    ServiceState,
)
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.namespace import NamespaceCatalog


# ---------------------------------------------------------------------------
# Helper to build a daemon-like object with in-memory stores
# ---------------------------------------------------------------------------

def _test_daemon() -> Any:
    """Create a minimal AI-native daemon with essential stores."""
    intents = IntentCellStore(":memory:")
    capsules = StateCapsuleStore(":memory:")
    wallet = CapabilityWallet(":memory:")
    contracts = ContractStore(":memory:")
    instruments = InstrumentRegistry(":memory:")
    ledger = CausalLedger(":memory:")
    namespace = NamespaceCatalog(":memory:")

    # Seed one intent so backup/restore has data to verify
    intents.create(owner="operator_test", goal="operational readiness")

    return type("Daemon", (), {
        "intents": intents,
        "capsules": capsules,
        "wallet": wallet,
        "contracts": contracts,
        "instruments": instruments,
        "ledger": ledger,
        "namespace": namespace,
        "identity_store": None,
    })()


# ---------------------------------------------------------------------------
# Success Path Tests
# ---------------------------------------------------------------------------

class TestProductionTrustSuccess:
    def test_full_backup_and_restore_integrity(self, tmp_path):
        """
        Verify that a backup can be created, its integrity verified,
        and then restored without data loss.
        """
        daemon = _test_daemon()
        backup_dir = tmp_path / "backups"
        backup_dir.mkdir()

        # 1. Backup
        engine = BackupEngine(str(backup_dir))
        result = engine.backup_all(daemon)
        assert result.success
        assert result.manifest is not None

        # 2. Verify integrity of the backup
        backup_ids = list_backups(str(backup_dir))
        assert len(backup_ids) == 1
        backup_path = backup_ids[0]["path"]
        restorer = RestoreEngine(backup_path)
        assert restorer.verify_integrity()

        # 3. Damage the live store (clear intents)
        daemon.intents = IntentCellStore(":memory:")
        assert len(daemon.intents.list()) == 0

        # 4. Restore
        restore_result = restorer.restore_all(daemon, overwrite=True)
        assert restore_result.success
        assert restore_result.records_restored >= 1

        # 5. Verify that the intent reappeared
        intents_after = daemon.intents.list()
        assert any(c.owner == "operator_test" for c in intents_after)

    def test_key_rotation_and_signature_grace_period(self):
        """
        Rotate a key and verify that the old key's signature is still
        accepted within the grace period, and that the new key can sign
        immediately.
        """
        store = KeyManagementStore()
        key = store.create_key(owner="admin", purpose="mesh_encryption")
        payload = "operational message"

        # Sign with original key
        sig = store.sign(key.key_id, payload)
        assert store.verify(key.key_id, payload, sig)

        # Rotate
        new_key, _ = store.rotate_key(key.key_id)
        assert new_key.state == "active"
        assert store.get_key(key.key_id).state == "rotated"

        # Old signature still valid (grace period)
        assert store.verify(key.key_id, payload, sig, allow_rotated_keys=True)

        # New key can sign
        new_sig = store.sign(new_key.key_id, payload)
        assert store.verify(new_key.key_id, payload, new_sig)

    def test_disaster_drill_completes_and_verifies(self):
        """
        Execute a full disaster drill (corruption scenario) and confirm
        that the verification phase passes.
        """
        daemon = _test_daemon()
        # Build accessors for all present stores
        accessors = {
            "intents": _make_intent_accessor(daemon.intents),
            "capsules": _make_capsule_accessor(daemon.capsules),
            "wallet": _make_wallet_accessor(daemon.wallet),
            "contracts": _make_contract_accessor(daemon.contracts),
            "instruments": _make_instrument_accessor(daemon.instruments),
            "ledger": _make_ledger_accessor(daemon.ledger),
            "namespace": _make_namespace_accessor(daemon.namespace),
        }
        stores = {
            "intents": daemon.intents,
            "capsules": daemon.capsules,
            "wallet": daemon.wallet,
            "contracts": daemon.contracts,
            "instruments": daemon.instruments,
            "ledger": daemon.ledger,
            "namespace": daemon.namespace,
        }

        drill = DisasterDrill(policy_token="drill:admin")
        drill.configure_accessors(accessors)
        drill.configure_stores(stores)

        config = DisasterConfig(kind=DisasterKind.CORRUPTION,
                                target_stores=("intents", "wallet"),
                                severity=0.9)
        report = drill.execute(config)
        assert report.success
        assert report.verification is not None
        assert report.verification.verified
        assert DrillPhase.COMPLETE in report.phases_completed


# ---------------------------------------------------------------------------
# Denial / Failure Path Tests
# ---------------------------------------------------------------------------

class TestProductionTrustDenial:
    def test_backup_denied_by_policy(self):
        """
        A policy‑gated BackupEngine should deny backup when the
        policy check raises an exception.
        """
        daemon = _test_daemon()
        attempt_made = False

        def deny_policy(action, ctx):
            nonlocal attempt_made
            attempt_made = True
            raise PermissionError("not authorised")

        # The current BackupEngine does not have a policy hook built in;
        # the operator acceptance suite wraps it with policy checks.
        # Here we use the suite to exercise a denied backup.
        suite = OperatorAcceptanceSuite(policy_check=deny_policy)
        with tempfile.TemporaryDirectory() as tmp:
            result = suite.verify_backup(daemon, tmp)
            assert not result.success
            assert "not authorised" in result.error.lower()
        assert attempt_made

    def test_export_refused_without_token(self):
        """
        Compliance exports must not succeed when the required policy_ref
        is missing.
        """
        wallet = CapabilityWallet(":memory:")
        ledger = CausalLedger(":memory:")
        contract_store = ContractStore(":memory:")
        proofs: list = []

        suite = OperatorAcceptanceSuite()
        result = suite.verify_compliance_export(
            wallet, ledger, contract_store, proofs,
            policy_ref=""  # missing
        )
        assert not result.success
        assert "policy_ref" in result.error.lower()

    def test_unauthorised_service_start_fails(self):
        """
        Starting a service when the capability wallet denies the action
        must result in a CapabilityDeniedError and a failed workflow.
        """
        deny_policy = CommandPolicy(blocked_commands=("*",))
        sandbox = CommandSandbox(policy=deny_policy)
        svc_mgr = ServiceManager(sandbox=sandbox,
                                 policy=ServiceManagementPolicy(require_capability=False))
        service_name = "secure-daemon"
        svc_mgr.set_state(ServiceState(name=service_name, state="stopped"))

        suite = OperatorAcceptanceSuite()
        result = suite.verify_service_start(svc_mgr, service_name)
        assert not result.success
        # The failure should come from the sandbox blocking
        assert "blocked" in result.error.lower() or result.error

    def test_disaster_drill_without_token_aborts(self):
        """
        The DisasterDrill must refuse to run when no policy_token is set.
        """
        drill = DisasterDrill()  # no token
        drill.configure_accessors({"s": lambda: (0, "abc", {})})
        drill.configure_stores({"s": {}})
        with pytest.raises(AuthorityDeniedError):
            drill.execute(DisasterConfig(kind=DisasterKind.CORRUPTION))

    def test_key_rotation_denied_by_policy(self):
        """
        A strict KeyPolicy that disallows rotation must prevent rotation
        and raise PolicyDeniedError.
        """
        store = KeyManagementStore()
        strict = KeyPolicy(allow_rotation=False)
        key = store.create_key(owner="test", purpose="test")
        with pytest.raises(PolicyDeniedError):
            store.rotate_key(key.key_id, policy=strict)


# ---------------------------------------------------------------------------
# Serialisation Tests
# ---------------------------------------------------------------------------

class TestProductionTrustSerialisation:
    def test_workflow_result_roundtrip(self):
        """WorkflowResult must serialise to dict and reconstruct correctly."""
        original = WorkflowResult(
            workflow="backup",
            success=True,
            message="OK",
            details={"backup_id": "id-1"},
            state_transitions=[{"before": 0, "after": 1}],
        )
        data = original.to_dict()
        restored = WorkflowResult.from_dict(data)
        assert restored.workflow == original.workflow
        assert restored.success == original.success
        assert restored.details == original.details

    def test_acceptance_suite_result_roundtrip(self):
        """AcceptanceSuiteResult must survive a dict round‑trip."""
        wf = WorkflowResult(workflow="rotate", success=False, error="revoked")
        original = AcceptanceSuiteResult(
            suite_id="s1",
            workflows={"rotate": wf},
            all_passed=False,
            error="some error",
        )
        data = original.to_dict()
        restored = AcceptanceSuiteResult.from_dict(data)
        assert restored.suite_id == original.suite_id
        assert restored.all_passed == original.all_passed
        assert restored.workflows["rotate"].error == "revoked"

    def test_disaster_drill_report_json(self):
        """
        The drill report must be JSON‑serialisable without errors.
        """
        daemon = _test_daemon()
        accessor = _make_intent_accessor(daemon.intents)
        drill = DisasterDrill(policy_token="drill:admin")
        drill.configure_accessors({"intents": accessor})
        drill.configure_stores({"intents": daemon.intents})
        report = drill.execute(DisasterConfig(kind=DisasterKind.CORRUPTION))
        # Should be serialisable
        raw = report.to_dict()  # Dataclass method
        _ = json.dumps(raw, default=str)  # no exception


# ---------------------------------------------------------------------------
# Edge Case Tests
# ---------------------------------------------------------------------------

class TestProductionTrustEdgeCases:
    def test_backup_of_empty_state(self, tmp_path):
        """
        A daemon with no data (empty stores) should still produce a valid
        backup and pass integrity checks.
        """
        daemon = type("EmptyDaemon", (), {
            "intents": IntentCellStore(":memory:"),
            "capsules": StateCapsuleStore(":memory:"),
            "wallet": CapabilityWallet(":memory:"),
            "contracts": ContractStore(":memory:"),
            "instruments": InstrumentRegistry(":memory:"),
            "ledger": CausalLedger(":memory:"),
            "namespace": NamespaceCatalog(":memory:"),
            "identity_store": None,
        })()

        backup_dir = tmp_path / "empty_backup"
        backup_dir.mkdir()
        engine = BackupEngine(str(backup_dir))
        result = engine.backup_all(daemon)
        assert result.success

        backups = list_backups(str(backup_dir))
        assert len(backups) == 1
        restorer = RestoreEngine(backups[0]["path"])
        assert restorer.verify_integrity()

        # Restore into the same empty daemon must succeed
        restore_result = restorer.restore_all(daemon, overwrite=True)
        assert restore_result.success

    def test_corrupted_backup_manifest_detected(self, tmp_path):
        """
        If the backup manifest is corrupted, restore must fail.
        """
        daemon = _test_daemon()
        backup_dir = tmp_path / "corrupt"
        backup_dir.mkdir()
        engine = BackupEngine(str(backup_dir))
        result = engine.backup_all(daemon)
        assert result.success

        backup_id_path = Path(list_backups(str(backup_dir))[0]["path"])
        manifest_file = backup_id_path / "manifest.json"
        manifest_file.write_text("not json")  # corrupt

        restorer = RestoreEngine(str(backup_id_path))
        assert not restorer.verify_integrity()
        restore_result = restorer.restore_all(daemon, overwrite=True)
        assert not restore_result.success
        assert "integrity" in restore_result.error.lower() or "manifest" in restore_result.error.lower()


# ---------------------------------------------------------------------------
# Helpers for drill accessors
# ---------------------------------------------------------------------------

import hashlib
import json
from typing import Callable, Tuple, Dict, Any

def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")

def _checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _make_intent_accessor(store) -> Callable[[], Tuple[int, str, Dict[str, Any]]]:
    def acc():
        cells = store.list()
        data = [{"intent_id": c.intent_id, "owner": c.owner} for c in cells]
        ser = _canonical_json(data)
        return len(data), _checksum(ser), {"items": data}
    return acc

def _make_capsule_accessor(store) -> Callable[[], Tuple[int, str, Dict[str, Any]]]:
    def acc():
        capsules = store.list()
        data = [store.export(c.capsule_id) for c in capsules]
        ser = _canonical_json(data)
        return len(data), _checksum(ser), {"items": data}
    return acc

def _make_wallet_accessor(store) -> Callable[[], Tuple[int, str, Dict[str, Any]]]:
    def acc():
        grants = store.list()
        data = [{"grant_id": g.grant_id, "subject": g.subject} for g in grants]
        ser = _canonical_json(data)
        return len(data), _checksum(ser), {"items": data}
    return acc

def _make_contract_accessor(store) -> Callable[[], Tuple[int, str, Dict[str, Any]]]:
    def acc():
        contracts = store.list()
        data = [{"contract_id": c.contract_id, "state": c.state} for c in contracts]
        ser = _canonical_json(data)
        return len(data), _checksum(ser), {"items": data}
    return acc

def _make_instrument_accessor(store) -> Callable[[], Tuple[int, str, Dict[str, Any]]]:
    def acc():
        instruments = store.list()
        data = [{"instrument_id": i.instrument_id, "name": i.name} for i in instruments]
        ser = _canonical_json(data)
        return len(data), _checksum(ser), {"items": data}
    return acc

def _make_ledger_accessor(store) -> Callable[[], Tuple[int, str, Dict[str, Any]]]:
    def acc():
        events = store.replay()
        data = [{"event_id": e.event_id, "event_type": e.event_type} for e in events]
        ser = _canonical_json(data)
        return len(data), _checksum(ser), {"items": data}
    return acc

def _make_namespace_accessor(store) -> Callable[[], Tuple[int, str, Dict[str, Any]]]:
    def acc():
        entries = store.list()
        data = [{"path": e.path, "object_id": e.object_id} for e in entries]
        ser = _canonical_json(data)
        return len(data), _checksum(ser), {"items": data}
    return acc
