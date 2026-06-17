"""
Tests for compatibility adapters (DS-058).

Tests conversion from DS-050 dataclasses/stores into canonical schema objects
and portable bundles.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native.bundle import (
    AINativeBundle,
    bundle_to_dict,
    validate_bundle,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.compat import (
    bundle_from_runtime_objects,
    capsule_to_object,
    contract_to_object,
    event_to_object,
    grant_to_object,
    intent_to_object,
    object_from_mapping,
)
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.schemas import (
    canonicalize_object,
    validate_object,
)
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore


class TestIntentToObject(unittest.TestCase):
    """Tests for intent_to_object."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test_intents.db")
        self._store = IntentCellStore(self._db_path)

    def tearDown(self) -> None:
        self._store.close()

    def test_from_dataclass(self) -> None:
        cell = self._store.create(
            owner="alice",
            goal="build a bridge",
            budget=100.0,
            metadata={"constraints": ["budget <= 200"], "delegated_to": "bob"},
        )
        obj = intent_to_object(cell)
        # Validate against schema
        validated = validate_object("intent", obj)
        self.assertEqual(validated["intent_id"], cell.intent_id)
        self.assertEqual(validated["owner"], "alice")
        self.assertEqual(validated["goal"], "build a bridge")
        self.assertEqual(validated["state"], "active")
        self.assertEqual(validated["priority"], 100.0)
        self.assertEqual(validated["constraints"], ["budget <= 200"])
        self.assertEqual(validated["delegated_to"], "bob")

    def test_from_mapping(self) -> None:
        mapping = {
            "intent_id": "int-001",
            "owner": "carol",
            "goal": "write a poem",
            "state": "paused",
            "priority": 2.0,
            "constraints": [],
            "capsule_refs": [],
        }
        obj = intent_to_object(mapping)
        validated = validate_object("intent", obj)
        self.assertEqual(validated["intent_id"], "int-001")
        self.assertEqual(validated["owner"], "carol")
        self.assertEqual(validated["goal"], "write a poem")
        self.assertEqual(validated["state"], "paused")

    def test_from_mapping_minimal(self) -> None:
        mapping = {
            "intent_id": "int-002",
            "owner": "dave",
            "goal": "learn rust",
        }
        obj = intent_to_object(mapping)
        validated = validate_object("intent", obj)
        self.assertEqual(validated["intent_id"], "int-002")
        self.assertEqual(validated["state"], "active")
        self.assertEqual(validated["priority"], 1.0)
        self.assertEqual(validated["constraints"], [])
        self.assertEqual(validated["capsule_refs"], [])


class TestCapsuleToObject(unittest.TestCase):
    """Tests for capsule_to_object."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test_capsules.db")
        self._store = StateCapsuleStore(self._db_path)

    def tearDown(self) -> None:
        self._store.close()

    def test_from_dataclass(self) -> None:
        capsule = self._store.create(
            owner="alice",
            title="research notes",
            metadata={"constraints": ["readonly"], "export_policy": {"allow": ["alice"]}},
        )
        self._store.attach_artifact(capsule.capsule_id, "note1", {"text": "hello"}, "text/plain")
        self._store.add_provenance(capsule.capsule_id, "source", "web")

        updated = self._store.require(capsule.capsule_id)
        obj = capsule_to_object(updated)
        validated = validate_object("capsule", obj)
        self.assertEqual(validated["capsule_id"], capsule.capsule_id)
        self.assertEqual(validated["owner"], "alice")
        self.assertIn("note1", validated["artifacts"])
        self.assertEqual(validated["constraints"], ["readonly"])
        self.assertEqual(validated["export_policy"], {"allow": ["alice"]})
        self.assertTrue(len(validated["provenance"]) > 0)

    def test_from_mapping(self) -> None:
        mapping = {
            "capsule_id": "cap-001",
            "owner": "bob",
            "artifacts": {"data": {"value": 42}},
            "provenance": [{"key": "created_by", "value": "bob"}],
            "constraints": [],
            "export_policy": {},
        }
        obj = capsule_to_object(mapping)
        validated = validate_object("capsule", obj)
        self.assertEqual(validated["capsule_id"], "cap-001")
        self.assertEqual(validated["owner"], "bob")
        self.assertEqual(validated["artifacts"]["data"]["value"], 42)

    def test_from_mapping_minimal(self) -> None:
        mapping = {
            "capsule_id": "cap-002",
            "owner": "carol",
            "artifacts": {},
        }
        obj = capsule_to_object(mapping)
        validated = validate_object("capsule", obj)
        self.assertEqual(validated["capsule_id"], "cap-002")
        self.assertEqual(validated["provenance"], [])
        self.assertEqual(validated["constraints"], [])
        self.assertEqual(validated["export_policy"], {})


class TestGrantToObject(unittest.TestCase):
    """Tests for grant_to_object."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test_wallet.db")
        self._wallet = CapabilityWallet(self._db_path)

    def tearDown(self) -> None:
        self._wallet.close()

    def test_from_dataclass(self) -> None:
        grant = self._wallet.issue_for_intent(
            intent_id="int-001",
            subject="alice",
            adapter="http",
            allowed_actions=["read", "write"],
            caveats=["rate_limit:10"],
            ttl_seconds=3600,
        )
        obj = grant_to_object(grant)
        validated = validate_object("capability", obj)
        self.assertEqual(validated["capability_id"], grant.token_id)
        self.assertEqual(validated["issuer"], "alice")
        self.assertEqual(validated["holder"], "int-001")
        self.assertEqual(validated["target"], "http")
        self.assertEqual(validated["action"], "read")
        self.assertEqual(validated["caveats"], ["rate_limit:10"])
        self.assertFalse(validated["revoked"])
        self.assertIn("expires_at", validated)

    def test_from_dataclass_revoked(self) -> None:
        grant = self._wallet.issue_for_intent(
            intent_id="int-002",
            subject="bob",
            adapter="db",
        )
        self._wallet.revoke(grant.grant_id)
        revoked_grant = self._wallet.require(grant.grant_id)
        obj = grant_to_object(revoked_grant)
        validated = validate_object("capability", obj)
        self.assertTrue(validated["revoked"])

    def test_from_mapping(self) -> None:
        mapping = {
            "capability_id": "tok-001",
            "issuer": "carol",
            "holder": "int-003",
            "target": "file",
            "action": "delete",
            "caveats": [],
            "revoked": False,
        }
        obj = grant_to_object(mapping)
        validated = validate_object("capability", obj)
        self.assertEqual(validated["capability_id"], "tok-001")
        self.assertEqual(validated["issuer"], "carol")
        self.assertEqual(validated["action"], "delete")

    def test_from_mapping_minimal(self) -> None:
        mapping = {
            "capability_id": "tok-002",
            "issuer": "dave",
            "holder": "int-004",
            "target": "api",
            "action": "read",
        }
        obj = grant_to_object(mapping)
        validated = validate_object("capability", obj)
        self.assertEqual(validated["caveats"], [])
        self.assertFalse(validated["revoked"])


class TestEventToObject(unittest.TestCase):
    """Tests for event_to_object."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test_ledger.db")
        self._ledger = CausalLedger(self._db_path)

    def tearDown(self) -> None:
        self._ledger.close()

    def test_from_dataclass(self) -> None:
        event = self._ledger.append(
            event_type="intent.created",
            actor_id="alice",
            intent_id="int-001",
            object_ref="intent://int-001",
            authority_ref="capability://tok-001",
            evidence={"reason": "user request"},
            before_state={},
            after_state={"status": "active"},
            verifier="system",
            passed=True,
            metadata={"causal_parents": ["evt-000"]},
        )
        obj = event_to_object(event)
        validated = validate_object("event", obj)
        self.assertEqual(validated["event_id"], event.event_id)
        self.assertEqual(validated["kind"], "intent.created")
        self.assertEqual(validated["source"], "alice")
        self.assertEqual(validated["timestamp"], event.created_at)
        self.assertEqual(validated["data"]["intent_id"], "int-001")
        self.assertEqual(validated["data"]["object_ref"], "intent://int-001")
        self.assertEqual(validated["data"]["authority_ref"], "capability://tok-001")
        self.assertEqual(validated["data"]["passed"], True)
        self.assertEqual(validated["causal_parents"], ["evt-000"])

    def test_from_mapping(self) -> None:
        mapping = {
            "event_id": "evt-001",
            "kind": "capsule.updated",
            "source": "bob",
            "timestamp": "2025-01-01T00:00:00Z",
            "data": {"note": "updated artifact"},
            "causal_parents": [],
        }
        obj = event_to_object(mapping)
        validated = validate_object("event", obj)
        self.assertEqual(validated["event_id"], "evt-001")
        self.assertEqual(validated["kind"], "capsule.updated")
        self.assertEqual(validated["source"], "bob")
        self.assertEqual(validated["data"]["note"], "updated artifact")

    def test_from_mapping_minimal(self) -> None:
        mapping = {
            "event_id": "evt-002",
            "kind": "test.event",
            "source": "carol",
            "timestamp": "2025-06-01T12:00:00Z",
            "data": {},
        }
        obj = event_to_object(mapping)
        validated = validate_object("event", obj)
        self.assertEqual(validated["causal_parents"], [])


class TestContractToObject(unittest.TestCase):
    """Tests for contract_to_object."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test_contracts.db")
        self._store = ContractStore(self._db_path)

    def tearDown(self) -> None:
        self._store.close()

    def test_from_dataclass(self) -> None:
        contract = self._store.create_draft(
            requester_id="alice",
            provider_id="bob",
            task="build a house",
            price=50000.0,
            currency="USD",
            verifier="inspector",
            deadline="2025-12-31",
            metadata={"proofs": [{"id": "proof-1", "status": "pending"}]},
        )
        obj = contract_to_object(contract)
        validated = validate_object("contract", obj)
        self.assertEqual(validated["contract_id"], contract.contract_id)
        self.assertEqual(validated["requester"], "alice")
        self.assertEqual(validated["provider"], "bob")
        self.assertEqual(validated["task"], "build a house")
        self.assertEqual(validated["price"]["amount"], 50000.0)
        self.assertEqual(validated["price"]["currency"], "USD")
        self.assertEqual(validated["deadline"], "2025-12-31")
        self.assertEqual(validated["state"], "draft")
        self.assertEqual(validated["verifier_refs"], ["inspector"])
        self.assertEqual(len(validated["proofs"]), 1)

    def test_from_mapping(self) -> None:
        mapping = {
            "contract_id": "ct-001",
            "requester": "carol",
            "provider": "dave",
            "task": "deliver pizza",
            "price": {"amount": 20.0, "currency": "USD"},
            "deadline": "2025-06-01",
            "state": "offered",
            "proofs": [],
            "verifier_refs": [],
        }
        obj = contract_to_object(mapping)
        validated = validate_object("contract", obj)
        self.assertEqual(validated["contract_id"], "ct-001")
        self.assertEqual(validated["state"], "offered")

    def test_from_mapping_price_as_number(self) -> None:
        mapping = {
            "contract_id": "ct-002",
            "requester": "eve",
            "provider": "frank",
            "task": "clean windows",
            "price": 100.0,
            "deadline": "2025-07-01",
            "state": "draft",
            "proofs": [],
            "verifier_refs": [],
        }
        obj = contract_to_object(mapping)
        validated = validate_object("contract", obj)
        self.assertEqual(validated["price"]["amount"], 100.0)
        self.assertEqual(validated["price"]["currency"], "USD")

    def test_from_mapping_minimal(self) -> None:
        mapping = {
            "contract_id": "ct-003",
            "requester": "grace",
            "provider": "heidi",
            "task": "write code",
            "price": {"amount": 0, "currency": "USD"},
            "deadline": "",
            "state": "draft",
        }
        obj = contract_to_object(mapping)
        validated = validate_object("contract", obj)
        self.assertEqual(validated["proofs"], [])
        self.assertEqual(validated["verifier_refs"], [])


class TestObjectFromMapping(unittest.TestCase):
    """Tests for object_from_mapping."""

    def test_intent(self) -> None:
        mapping = {
            "intent_id": "int-010",
            "owner": "alice",
            "goal": "test",
        }
        obj = object_from_mapping("intent", mapping)
        validate_object("intent", obj)

    def test_capsule(self) -> None:
        mapping = {
            "capsule_id": "cap-010",
            "owner": "bob",
            "artifacts": {},
        }
        obj = object_from_mapping("capsule", mapping)
        validate_object("capsule", obj)

    def test_capability(self) -> None:
        mapping = {
            "capability_id": "tok-010",
            "issuer": "carol",
            "holder": "int-010",
            "target": "svc",
            "action": "call",
        }
        obj = object_from_mapping("capability", mapping)
        validate_object("capability", obj)

    def test_event(self) -> None:
        mapping = {
            "event_id": "evt-010",
            "kind": "test",
            "source": "dave",
            "timestamp": "2025-01-01T00:00:00Z",
            "data": {},
        }
        obj = object_from_mapping("event", mapping)
        validate_object("event", obj)

    def test_contract(self) -> None:
        mapping = {
            "contract_id": "ct-010",
            "requester": "eve",
            "provider": "frank",
            "task": "work",
            "price": {"amount": 0, "currency": "USD"},
            "deadline": "",
            "state": "draft",
        }
        obj = object_from_mapping("contract", mapping)
        validate_object("contract", obj)

    def test_unknown_kind_falls_back(self) -> None:
        mapping = {
            "principal_id": "p-001",
            "kind": "user",
            "public_identity": {"name": "alice"},
            "trust_domain": "local",
            "policy_refs": [],
            "revoked": False,
        }
        obj = object_from_mapping("principal", mapping)
        validate_object("principal", obj)


class TestBundleFromRuntimeObjects(unittest.TestCase):
    """Tests for bundle_from_runtime_objects."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._intent_db = os.path.join(self._tmpdir, "intents.db")
        self._capsule_db = os.path.join(self._tmpdir, "capsules.db")
        self._wallet_db = os.path.join(self._tmpdir, "wallet.db")
        self._ledger_db = os.path.join(self._tmpdir, "ledger.db")
        self._contract_db = os.path.join(self._tmpdir, "contracts.db")

        self._intent_store = IntentCellStore(self._intent_db)
        self._capsule_store = StateCapsuleStore(self._capsule_db)
        self._wallet = CapabilityWallet(self._wallet_db)
        self._ledger = CausalLedger(self._ledger_db)
        self._contract_store = ContractStore(self._contract_db)

    def tearDown(self) -> None:
        self._intent_store.close()
        self._capsule_store.close()
        self._wallet.close()
        self._ledger.close()
        self._contract_store.close()

    def test_bundle_from_all_types(self) -> None:
        # Create real objects
        intent = self._intent_store.create(
            owner="alice",
            goal="explore mars",
            budget=500.0,
        )
        capsule = self._capsule_store.create(
            owner="alice",
            title="mars mission plan",
        )
        grant = self._wallet.issue_for_intent(
            intent_id=intent.intent_id,
            subject="alice",
            adapter="rover",
            allowed_actions=["drive", "scan"],
        )
        event = self._ledger.append(
            event_type="mission.started",
            actor_id="alice",
            intent_id=intent.intent_id,
            object_ref=f"intent://{intent.intent_id}",
            authority_ref=f"capability://{grant.token_id}",
        )
        contract = self._contract_store.create_draft(
            requester_id="alice",
            provider_id="nasa",
            task="launch rover",
            price=1000000.0,
        )

        # Build bundle
        objects = [
            ("intent", intent.intent_id, intent),
            ("capsule", capsule.capsule_id, capsule),
            ("capability", grant.token_id, grant),
            ("event", event.event_id, event),
            ("contract", contract.contract_id, contract),
        ]
        bundle = bundle_from_runtime_objects(objects)

        # Validate bundle
        report = validate_bundle(bundle)
        self.assertTrue(report["valid"], msg=f"Bundle validation errors: {report['errors']}")
        self.assertEqual(report["object_count"], 5)

        # Verify each object is present and valid
        for kind, obj_id, _ in objects:
            ref = f"ai://{kind}/{obj_id}"
            self.assertIn(ref, bundle.objects, f"Missing ref: {ref}")

    def test_bundle_from_mappings(self) -> None:
        objects = [
            ("intent", "int-100", {
                "intent_id": "int-100",
                "owner": "bob",
                "goal": "test bundle",
            }),
            ("capsule", "cap-100", {
                "capsule_id": "cap-100",
                "owner": "bob",
                "artifacts": {"note": {"value": "hello"}},
            }),
        ]
        bundle = bundle_from_runtime_objects(objects)
        report = validate_bundle(bundle)
        self.assertTrue(report["valid"])
        self.assertEqual(report["object_count"], 2)

    def test_bundle_unsupported_kind(self) -> None:
        with self.assertRaises(ValueError):
            bundle_from_runtime_objects([
                ("unknown_kind", "id-001", {"some": "data"}),
            ])

    def test_bundle_empty(self) -> None:
        bundle = bundle_from_runtime_objects([])
        report = validate_bundle(bundle)
        self.assertTrue(report["valid"])
        self.assertEqual(report["object_count"], 0)


if __name__ == "__main__":
    unittest.main()
