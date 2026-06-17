"""
Tests for the reference adapter interface module.

Provides mock implementations that exercise:
- Success paths for all adapter methods.
- Denial/failure when required PolicyInput is missing or insufficient.
- Serialisation round-trips for PolicyInput and PeerCard.
- Edge cases: empty keys, duplicate registrations, invalid states.
"""

from __future__ import annotations

import unittest
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.reference_adapter_interface import (
    AdapterError,
    AuthorizationError,
    DuplicateError,
    EconomyAdapter,
    InvalidStateTransitionError,
    NotFoundError,
    PeerCard,
    PolicyInput,
    PolicyRequiredError,
    StoreAdapter,
    AgentAdapter,
    AgentConfig,
    InstrumentAdapter,
    InstrumentConfig,
    VerifierAdapter,
    VerifierConfig,
    MeshPeerAdapter,
)


# ---------------------------------------------------------------------------
# Mock implementations
# ---------------------------------------------------------------------------

class MockStoreAdapter(StoreAdapter):
    """In‑memory store that requires a PolicyInput for writes."""

    def __init__(self) -> None:
        self._data: Dict[str, Dict[str, Any]] = {}

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self._data.get(key)

    def put(self, key: str, value: Dict[str, Any], policy: PolicyInput) -> None:
        if policy is None:
            raise PolicyRequiredError("put requires PolicyInput")
        if "store_write" not in policy.capabilities:
            raise AuthorizationError("missing capability store_write")
        self._data[key] = value

    def delete(self, key: str, policy: PolicyInput) -> bool:
        if policy is None:
            raise PolicyRequiredError("delete requires PolicyInput")
        if "store_delete" not in policy.capabilities:
            raise AuthorizationError("missing capability store_delete")
        return self._data.pop(key, None) is not None

    def list_keys(self) -> List[str]:
        return list(self._data.keys())


class MockAgentAdapter(AgentAdapter):
    def __init__(self) -> None:
        self._agents: Dict[str, AgentConfig] = {}
        self._messages: Dict[str, List[Dict[str, Any]]] = {}

    def register_agent(self, config: AgentConfig, policy: PolicyInput) -> None:
        if policy is None:
            raise PolicyRequiredError("register_agent requires PolicyInput")
        if "agent_register" not in policy.capabilities:
            raise AuthorizationError("missing capability agent_register")
        if config.agent_id in self._agents:
            raise DuplicateError(f"agent {config.agent_id} already exists")
        self._agents[config.agent_id] = config
        self._messages[config.agent_id] = []

    def send_message(
        self,
        sender_id: str,
        recipient_id: str,
        message_type: str,
        payload: Dict[str, Any],
        policy: PolicyInput,
    ) -> Dict[str, Any]:
        if policy is None:
            raise PolicyRequiredError("send_message requires PolicyInput")
        if "agent_send" not in policy.capabilities:
            raise AuthorizationError("missing capability agent_send")
        if sender_id not in self._agents:
            raise NotFoundError(f"sender {sender_id} not registered")
        if recipient_id not in self._agents:
            raise NotFoundError(f"recipient {recipient_id} not registered")
        envelope = {
            "envelope_id": f"env-{len(self._messages[recipient_id])+1}",
            "sender": sender_id,
            "recipient": recipient_id,
            "message_type": message_type,
            "payload": payload,
            "signature": "mock-sig",
        }
        self._messages[recipient_id].append(envelope)
        return envelope

    def receive_messages(
        self, agent_id: str, policy: PolicyInput
    ) -> List[Dict[str, Any]]:
        if policy is None:
            raise PolicyRequiredError("receive_messages requires PolicyInput")
        if "agent_receive" not in policy.capabilities:
            raise AuthorizationError("missing capability agent_receive")
        if agent_id not in self._agents:
            raise NotFoundError(f"agent {agent_id} not registered")
        msgs = self._messages.get(agent_id, [])
        self._messages[agent_id] = []  # drain after receive
        return msgs

    def get_agent_config(self, agent_id: str) -> Optional[AgentConfig]:
        return self._agents.get(agent_id)


class MockInstrumentAdapter(InstrumentAdapter):
    def __init__(self) -> None:
        self._instruments: Dict[str, InstrumentConfig] = {}
        self._runs: Dict[str, List[Dict[str, Any]]] = {}

    def register_instrument(self, config: InstrumentConfig, policy: PolicyInput) -> None:
        if policy is None:
            raise PolicyRequiredError("register_instrument requires PolicyInput")
        if "instrument_register" not in policy.capabilities:
            raise AuthorizationError("missing capability instrument_register")
        if config.instrument_id in self._instruments:
            raise DuplicateError(f"instrument {config.instrument_id} already exists")
        self._instruments[config.instrument_id] = config
        self._runs[config.instrument_id] = []

    def get_manifest(self, instrument_id: str) -> Optional[Dict[str, Any]]:
        cfg = self._instruments.get(instrument_id)
        if cfg is None:
            return None
        return {
            "instrument_id": cfg.instrument_id,
            "name": cfg.name,
            "version": cfg.version,
            "manifest": cfg.manifest,
            "required_capabilities": list(cfg.required_capabilities),
            "verifier_refs": list(cfg.verifier_refs),
        }

    def record_run(
        self,
        instrument_id: str,
        input_data: str,
        output_data: str,
        passed: bool,
        cost: float,
        policy: PolicyInput,
    ) -> str:
        if policy is None:
            raise PolicyRequiredError("record_run requires PolicyInput")
        if "instrument_record" not in policy.capabilities:
            raise AuthorizationError("missing capability instrument_record")
        if instrument_id not in self._instruments:
            raise NotFoundError(f"instrument {instrument_id} not registered")
        run_id = f"run-{len(self._runs[instrument_id])+1}"
        self._runs[instrument_id].append({
            "run_id": run_id,
            "input": input_data,
            "output": output_data,
            "passed": passed,
            "cost": cost,
        })
        return run_id

    def list_runs(self, instrument_id: str) -> List[Dict[str, Any]]:
        return self._runs.get(instrument_id, [])


class MockVerifierAdapter(VerifierAdapter):
    def __init__(self) -> None:
        self._verifiers: Dict[str, VerifierConfig] = {}
        self._runs: Dict[str, List[Dict[str, Any]]] = {}

    def register_verifier(self, config: VerifierConfig, policy: PolicyInput) -> None:
        if policy is None:
            raise PolicyRequiredError("register_verifier requires PolicyInput")
        if "verifier_register" not in policy.capabilities:
            raise AuthorizationError("missing capability verifier_register")
        if config.verifier_id in self._verifiers:
            raise DuplicateError(f"verifier {config.verifier_id} already exists")
        self._verifiers[config.verifier_id] = config
        self._runs[config.verifier_id] = []

    def get_spec(self, verifier_id: str) -> Optional[Dict[str, Any]]:
        cfg = self._verifiers.get(verifier_id)
        if cfg is None:
            return None
        return {
            "verifier_id": cfg.verifier_id,
            "name": cfg.name,
            "verifier_type": cfg.verifier_type,
            "command": list(cfg.command),
            "callable_name": cfg.callable_name,
            "check_data": cfg.check_data,
        }

    def run(
        self,
        verifier_id: str,
        cwd: Optional[str],
        input_data: Optional[str],
        policy: PolicyInput,
    ) -> Dict[str, Any]:
        if policy is None:
            raise PolicyRequiredError("run verifier requires PolicyInput")
        if "verifier_run" not in policy.capabilities:
            raise AuthorizationError("missing capability verifier_run")
        if verifier_id not in self._verifiers:
            raise NotFoundError(f"verifier {verifier_id} not registered")
        run_result = {
            "run_id": f"vrun-{len(self._runs[verifier_id])+1}",
            "passed": True,
            "stdout": "ok",
            "stderr": "",
            "returncode": 0,
        }
        self._runs[verifier_id].append(run_result)
        return run_result

    def get_run_history(self, verifier_id: str) -> List[Dict[str, Any]]:
        return self._runs.get(verifier_id, [])


class MockMeshPeerAdapter(MeshPeerAdapter):
    def __init__(self) -> None:
        self._peers: Dict[str, PeerCard] = {}
        self._reachability: Dict[str, bool] = {}

    def publish_peer(self, card: PeerCard, policy: PolicyInput) -> None:
        if policy is None:
            raise PolicyRequiredError("publish_peer requires PolicyInput")
        if "mesh_publish" not in policy.capabilities:
            raise AuthorizationError("missing capability mesh_publish")
        self._peers[card.agent_id] = card
        self._reachability[card.agent_id] = True

    def discover_peers(self, capability: str, policy: PolicyInput) -> List[PeerCard]:
        if policy is None:
            raise PolicyRequiredError("discover_peers requires PolicyInput")
        if "mesh_discover" not in policy.capabilities:
            raise AuthorizationError("missing capability mesh_discover")
        return [
            card
            for card in self._peers.values()
            if self._reachability.get(card.agent_id, True)
            and capability in card.capabilities
        ]

    def get_peer_card(self, agent_id: str) -> Optional[PeerCard]:
        return self._peers.get(agent_id)

    def update_reachability(self, agent_id: str, reachable: bool, policy: PolicyInput) -> None:
        if policy is None:
            raise PolicyRequiredError("update_reachability requires PolicyInput")
        if "mesh_update" not in policy.capabilities:
            raise AuthorizationError("missing capability mesh_update")
        if agent_id not in self._peers:
            raise NotFoundError(f"peer {agent_id} not found")
        self._reachability[agent_id] = reachable


class MockEconomyAdapter(EconomyAdapter):
    def __init__(self) -> None:
        self._accounts: Dict[str, int] = {}
        self._holds: Dict[int, dict] = {}
        self._next_hold_id = 1
        self._disputes: Dict[str, dict] = {}
        self._dispute_counter = 1

    def create_account(self, agent_id: str, initial_balance: int, policy: PolicyInput) -> None:
        if policy is None:
            raise PolicyRequiredError("create_account requires PolicyInput")
        if "eco_create" not in policy.capabilities:
            raise AuthorizationError("missing capability eco_create")
        if agent_id in self._accounts:
            raise DuplicateError(f"account {agent_id} already exists")
        self._accounts[agent_id] = initial_balance

    def get_balance(self, agent_id: str) -> int:
        return self._accounts.get(agent_id, 0)

    def hold_escrow(self, buyer: str, seller: str, amount: int, ref: str, policy: PolicyInput) -> int:
        if policy is None:
            raise PolicyRequiredError("hold_escrow requires PolicyInput")
        if "eco_hold" not in policy.capabilities:
            raise AuthorizationError("missing capability eco_hold")
        if self._accounts.get(buyer, 0) < amount:
            raise ValueError("insufficient balance")
        self._accounts[buyer] -= amount
        hold_id = self._next_hold_id
        self._next_hold_id += 1
        self._holds[hold_id] = {
            "buyer": buyer,
            "seller": seller,
            "amount": amount,
            "ref": ref,
            "status": "held",
        }
        return hold_id

    def release_escrow(self, hold_id: int, policy: PolicyInput) -> None:
        if policy is None:
            raise PolicyRequiredError("release_escrow requires PolicyInput")
        if "eco_release" not in policy.capabilities:
            raise AuthorizationError("missing capability eco_release")
        hold = self._holds.get(hold_id)
        if hold is None:
            raise NotFoundError(f"hold {hold_id} not found")
        if hold["status"] != "held":
            raise InvalidStateTransitionError(f"hold {hold_id} not in held state")
        hold["status"] = "released"
        self._accounts[hold["seller"]] += hold["amount"]

    def refund_escrow(self, hold_id: int, policy: PolicyInput) -> None:
        if policy is None:
            raise PolicyRequiredError("refund_escrow requires PolicyInput")
        if "eco_refund" not in policy.capabilities:
            raise AuthorizationError("missing capability eco_refund")
        hold = self._holds.get(hold_id)
        if hold is None:
            raise NotFoundError(f"hold {hold_id} not found")
        if hold["status"] != "held":
            raise InvalidStateTransitionError(f"hold {hold_id} not in held state")
        hold["status"] = "refunded"
        self._accounts[hold["buyer"]] += hold["amount"]

    def open_dispute(
        self,
        ref: str,
        claimant: str,
        respondent: str,
        claim: str,
        evidence: List[str],
        policy: PolicyInput,
    ) -> str:
        if policy is None:
            raise PolicyRequiredError("open_dispute requires PolicyInput")
        if "eco_dispute" not in policy.capabilities:
            raise AuthorizationError("missing capability eco_dispute")
        case_id = f"case-{self._dispute_counter}"
        self._dispute_counter += 1
        self._disputes[case_id] = {
            "ref": ref,
            "claimant": claimant,
            "respondent": respondent,
            "claim": claim,
            "evidence": evidence,
            "resolved": False,
        }
        return case_id

    def resolve_dispute(
        self,
        case_id: str,
        outcome: str,
        reason: str,
        release_to: Optional[str],
        policy: PolicyInput,
    ) -> None:
        if policy is None:
            raise PolicyRequiredError("resolve_dispute requires PolicyInput")
        if "eco_resolve" not in policy.capabilities:
            raise AuthorizationError("missing capability eco_resolve")
        case = self._disputes.get(case_id)
        if case is None:
            raise NotFoundError(f"dispute {case_id} not found")
        if case["resolved"]:
            raise InvalidStateTransitionError("dispute already resolved")
        case["resolved"] = True
        case["outcome"] = outcome
        case["reason"] = reason
        case["release_to"] = release_to


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

class TestPolicyInput(unittest.TestCase):

    def test_roundtrip(self):
        original = PolicyInput(
            capabilities=("cap1", "cap2"),
            proofs=("proof1",),
            authorities=("auth1",),
            metadata={"correlation": "abc"},
        )
        d = original.to_dict()
        restored = PolicyInput.from_dict(d)
        self.assertEqual(original, restored)

    def test_empty(self):
        pi = PolicyInput()
        self.assertEqual(pi.capabilities, ())
        self.assertEqual(pi.proofs, ())
        self.assertEqual(pi.authorities, ())
        self.assertEqual(pi.metadata, {})


class TestPeerCard(unittest.TestCase):

    def test_roundtrip(self):
        card = PeerCard(
            agent_id="agent-1",
            display_name="Test",
            endpoint="http://example.com",
            capabilities=("read", "write"),
        )
        d = card.to_dict()
        restored = PeerCard.from_dict(d)
        self.assertEqual(card, restored)

    def test_empty_capabilities(self):
        card = PeerCard(agent_id="a1", display_name="d", endpoint="e")
        self.assertEqual(card.capabilities, ())


class TestStoreAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = MockStoreAdapter()
        self.valid_policy = PolicyInput(capabilities=("store_write", "store_delete"))

    def test_put_and_get_success(self):
        self.adapter.put("k1", {"val": 1}, self.valid_policy)
        self.assertEqual(self.adapter.get("k1"), {"val": 1})

    def test_put_missing_policy_raises(self):
        with self.assertRaises(PolicyRequiredError):
            self.adapter.put("k1", {"val": 1}, None)  # type: ignore

    def test_put_insufficient_capability_raises(self):
        with self.assertRaises(AuthorizationError):
            self.adapter.put("k1", {"val": 1}, PolicyInput())

    def test_delete(self):
        self.adapter.put("k1", {"a": 1}, self.valid_policy)
        self.assertTrue(self.adapter.delete("k1", self.valid_policy))
        self.assertIsNone(self.adapter.get("k1"))

    def test_delete_nonexistent(self):
        self.assertFalse(self.adapter.delete("none", self.valid_policy))

    def test_list_keys(self):
        self.adapter.put("a", {}, self.valid_policy)
        self.adapter.put("b", {}, self.valid_policy)
        self.assertCountEqual(self.adapter.list_keys(), ["a", "b"])

    def test_no_policy_for_reads(self):
        self.adapter.put("x", {"data": 42}, self.valid_policy)
        # get does not require policy
        self.assertEqual(self.adapter.get("x"), {"data": 42})


class TestAgentAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = MockAgentAdapter()
        self.reg_policy = PolicyInput(capabilities=("agent_register",))
        self.send_policy = PolicyInput(capabilities=("agent_register", "agent_send", "agent_receive"))
        self.recv_policy = PolicyInput(capabilities=("agent_receive",))

    def test_register_agent(self):
        cfg = AgentConfig(agent_id="alice", public_identity={"key": "abc"})
        self.adapter.register_agent(cfg, self.reg_policy)
        self.assertIsNotNone(self.adapter.get_agent_config("alice"))

    def test_register_duplicate_raises(self):
        cfg = AgentConfig(agent_id="bob", public_identity={})
        self.adapter.register_agent(cfg, self.reg_policy)
        with self.assertRaises(DuplicateError):
            self.adapter.register_agent(cfg, self.reg_policy)

    def test_send_message(self):
        alice = AgentConfig(agent_id="alice", public_identity={})
        bob = AgentConfig(agent_id="bob", public_identity={})
        self.adapter.register_agent(alice, self.reg_policy)
        self.adapter.register_agent(bob, self.reg_policy)
        envelope = self.adapter.send_message(
            "alice", "bob", "ping", {}, self.send_policy
        )
        self.assertEqual(envelope["sender"], "alice")
        self.assertEqual(envelope["recipient"], "bob")

    def test_receive_messages(self):
        alice = AgentConfig(agent_id="alice", public_identity={})
        bob = AgentConfig(agent_id="bob", public_identity={})
        self.adapter.register_agent(alice, self.reg_policy)
        self.adapter.register_agent(bob, self.reg_policy)
        self.adapter.send_message("alice", "bob", "ping", {}, self.send_policy)
        msgs = self.adapter.receive_messages("bob", self.recv_policy)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["message_type"], "ping")
        # second receive should be empty
        msgs2 = self.adapter.receive_messages("bob", self.recv_policy)
        self.assertEqual(msgs2, [])

    def test_send_without_register_raises(self):
        with self.assertRaises(NotFoundError):
            self.adapter.send_message("alice", "bob", "x", {}, self.send_policy)

    def test_receive_without_policy_raises(self):
        alice = AgentConfig(agent_id="alice", public_identity={})
        self.adapter.register_agent(alice, self.reg_policy)
        with self.assertRaises(PolicyRequiredError):
            self.adapter.receive_messages("alice", None)  # type: ignore

    def test_receive_missing_capability_raises(self):
        alice = AgentConfig(agent_id="alice", public_identity={})
        self.adapter.register_agent(alice, self.reg_policy)
        with self.assertRaises(AuthorizationError):
            self.adapter.receive_messages("alice", PolicyInput())


class TestInstrumentAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = MockInstrumentAdapter()
        self.reg_policy = PolicyInput(capabilities=("instrument_register", "instrument_record"))
        self.rec_policy = PolicyInput(capabilities=("instrument_record",))

    def test_register_and_get_manifest(self):
        cfg = InstrumentConfig(
            instrument_id="inst-1",
            name="test",
            version="1.0",
            manifest={"op": "echo"},
        )
        self.adapter.register_instrument(cfg, self.reg_policy)
        manifest = self.adapter.get_manifest("inst-1")
        self.assertEqual(manifest["name"], "test")

    def test_record_run(self):
        cfg = InstrumentConfig(instrument_id="inst-1", name="x", version="1", manifest={})
        self.adapter.register_instrument(cfg, self.reg_policy)
        run_id = self.adapter.record_run("inst-1", "in", "out", True, 0.5, self.rec_policy)
        self.assertTrue(run_id.startswith("run-"))
        runs = self.adapter.list_runs("inst-1")
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["input"], "in")

    def test_record_run_without_policy_raises(self):
        cfg = InstrumentConfig(instrument_id="i1", name="x", version="1", manifest={})
        self.adapter.register_instrument(cfg, self.reg_policy)
        with self.assertRaises(PolicyRequiredError):
            self.adapter.record_run("i1", "in", "out", True, 0, None)  # type: ignore

    def test_record_run_nonexistent_instrument_raises(self):
        with self.assertRaises(NotFoundError):
            self.adapter.record_run("no-such", "in", "out", True, 0, self.rec_policy)

    def test_register_duplicate_raises(self):
        cfg = InstrumentConfig(instrument_id="i", name="a", version="1", manifest={})
        self.adapter.register_instrument(cfg, self.reg_policy)
        with self.assertRaises(DuplicateError):
            self.adapter.register_instrument(cfg, self.reg_policy)


class TestVerifierAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = MockVerifierAdapter()
        self.reg_policy = PolicyInput(capabilities=("verifier_register",))
        self.run_policy = PolicyInput(capabilities=("verifier_run",))

    def test_register_and_run(self):
        cfg = VerifierConfig(verifier_id="v1", name="check", check_data="pass")
        self.adapter.register_verifier(cfg, self.reg_policy)
        result = self.adapter.run("v1", None, None, self.run_policy)
        self.assertTrue(result["passed"])

    def test_run_without_policy_raises(self):
        cfg = VerifierConfig(verifier_id="v2")
        self.adapter.register_verifier(cfg, self.reg_policy)
        with self.assertRaises(PolicyRequiredError):
            self.adapter.run("v2", None, None, None)  # type: ignore

    def test_run_nonexistent_verifier_raises(self):
        with self.assertRaises(NotFoundError):
            self.adapter.run("ghost", None, None, self.run_policy)

    def test_register_duplicate_raises(self):
        cfg = VerifierConfig(verifier_id="v3")
        self.adapter.register_verifier(cfg, self.reg_policy)
        with self.assertRaises(DuplicateError):
            self.adapter.register_verifier(cfg, self.reg_policy)

    def test_get_spec_returns_none_for_unknown(self):
        self.assertIsNone(self.adapter.get_spec("missing"))


class TestMeshPeerAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = MockMeshPeerAdapter()
        self.pub_policy = PolicyInput(capabilities=("mesh_publish", "mesh_discover", "mesh_update"))

    def test_publish_and_discover(self):
        card = PeerCard(agent_id="p1", display_name="Peer1", endpoint="ep1", capabilities=("compute",))
        self.adapter.publish_peer(card, self.pub_policy)
        discovered = self.adapter.discover_peers("compute", self.pub_policy)
        self.assertEqual(len(discovered), 1)
        self.assertEqual(discovered[0].agent_id, "p1")

    def test_discover_requires_policy(self):
        with self.assertRaises(PolicyRequiredError):
            self.adapter.discover_peers("compute", None)  # type: ignore

    def test_update_reachability(self):
        card = PeerCard(agent_id="p2", display_name="P2", endpoint="ep2")
        self.adapter.publish_peer(card, self.pub_policy)
        self.adapter.update_reachability("p2", False, self.pub_policy)
        self.assertEqual(self.adapter.discover_peers("compute", self.pub_policy), [])
        self.adapter.update_reachability("p2", True, self.pub_policy)
        # still no capability match
        card2 = PeerCard(agent_id="p2", display_name="P2", endpoint="ep2", capabilities=("compute",))
        self.adapter.publish_peer(card2, self.pub_policy)  # overwrite
        self.assertEqual(len(self.adapter.discover_peers("compute", self.pub_policy)), 1)

    def test_get_peer_card_without_policy(self):
        card = PeerCard(agent_id="p3", display_name="P3", endpoint="ep3")
        self.adapter.publish_peer(card, self.pub_policy)
        # get_peer_card is read-only, no policy required
        self.assertIsNotNone(self.adapter.get_peer_card("p3"))
        self.assertIsNone(self.adapter.get_peer_card("none"))


class TestEconomyAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = MockEconomyAdapter()
        self.create_policy = PolicyInput(capabilities=("eco_create",))
        self.hold_policy = PolicyInput(capabilities=("eco_hold", "eco_release", "eco_refund"))
        self.release_policy = PolicyInput(capabilities=("eco_release",))
        self.refund_policy = PolicyInput(capabilities=("eco_refund",))
        self.dispute_policy = PolicyInput(capabilities=("eco_dispute", "eco_resolve"))

    def test_create_account_and_balance(self):
        self.adapter.create_account("a1", 100, self.create_policy)
        self.assertEqual(self.adapter.get_balance("a1"), 100)

    def test_hold_release_flow(self):
        self.adapter.create_account("buyer", 50, self.create_policy)
        self.adapter.create_account("seller", 0, self.create_policy)
        hid = self.adapter.hold_escrow("buyer", "seller", 30, "ref1", self.hold_policy)
        self.assertEqual(self.adapter.get_balance("buyer"), 20)
        self.adapter.release_escrow(hid, self.release_policy)
        self.assertEqual(self.adapter.get_balance("seller"), 30)

    def test_hold_refund_flow(self):
        self.adapter.create_account("buyer", 40, self.create_policy)
        self.adapter.create_account("seller", 0, self.create_policy)
        hid = self.adapter.hold_escrow("buyer", "seller", 20, "ref2", self.hold_policy)
        self.adapter.refund_escrow(hid, self.refund_policy)
        self.assertEqual(self.adapter.get_balance("buyer"), 40)
        self.assertEqual(self.adapter.get_balance("seller"), 0)

    def test_hold_insufficient_balance_raises(self):
        self.adapter.create_account("b", 5, self.create_policy)
        self.adapter.create_account("s", 0, self.create_policy)
        with self.assertRaises(ValueError):
            self.adapter.hold_escrow("b", "s", 10, "r", self.hold_policy)

    def test_release_nonexistent_hold_raises(self):
        with self.assertRaises(NotFoundError):
            self.adapter.release_escrow(999, self.release_policy)

    def test_release_already_released_raises(self):
        self.adapter.create_account("b", 10, self.create_policy)
        self.adapter.create_account("s", 0, self.create_policy)
        hid = self.adapter.hold_escrow("b", "s", 5, "r", self.hold_policy)
        self.adapter.release_escrow(hid, self.release_policy)
        with self.assertRaises(InvalidStateTransitionError):
            self.adapter.release_escrow(hid, self.release_policy)

    def test_dispute_lifecycle(self):
        cid = self.adapter.open_dispute("ref", "a", "b", "claim", ["ev1"], self.dispute_policy)
        self.assertIn("case-", cid)
        self.adapter.resolve_dispute(cid, "claimant_wins", "reason", "a", self.dispute_policy)
        # resolve again should fail
        with self.assertRaises(InvalidStateTransitionError):
            self.adapter.resolve_dispute(cid, "split", "again", None, self.dispute_policy)

    def test_create_account_missing_policy_raises(self):
        with self.assertRaises(PolicyRequiredError):
            self.adapter.create_account("x", 10, None)  # type: ignore

    def test_create_account_duplicate_raises(self):
        self.adapter.create_account("d", 5, self.create_policy)
        with self.assertRaises(DuplicateError):
            self.adapter.create_account("d", 5, self.create_policy)


if __name__ == "__main__":
    unittest.main()
