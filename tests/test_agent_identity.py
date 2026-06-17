from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.agent_identity import AgentIdentity, AgentIdentityStore, AttestationRecord, canonical_json, public_key_from_seed
from agent_environment_lab.agent_introduction import IntroductionRequest, IntroductionService
from agent_environment_lab.agent_wallet import MockWalletProvider, X402WalletProviderShim
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.mcpfs import Mcpfs, DirNode, McpfsPermissionDenied
from agent_environment_lab.mcpfs_identity import agents_dir, encode_agent_id
from agent_environment_lab.models import Action
from agent_environment_lab.v0_runtime import V0Runtime


SEED_A = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
SEED_B = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
SEED_C = bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")


def _gate():
    gate = CapabilityGate(signing_key=b"identity-test-signing-key-32!!")
    admin = gate.issue(
        subject="agent:admin",
        adapter="*",
        allowed_actions=("identity:create", "identity:rotate", "identity:attest", "identity:read", "wallet:read", "wallet:debit", "wallet:credit", "capability:read", "read", "write"),
    )
    return gate, admin.token_id


def _store(tmp_path: Path):
    gate, cap = _gate()
    store = AgentIdentityStore(tmp_path / "ids.jsonl", gate=gate, admin_capability_id=cap)
    principal = store.create_agent("agent:principal", "Principal", private_key=SEED_A)
    worker = store.create_agent("agent:worker", "Worker", private_key=SEED_B, wallet_address="mock:worker", default_audience="fixture")
    sub = store.create_agent("agent:sub", "Sub", private_key=SEED_C)
    return gate, cap, store, principal, worker, sub


def test_identity_create_and_lookup(tmp_path: Path) -> None:
    _, _, store, _, worker, _ = _store(tmp_path)
    found = store.lookup(worker.agent_id)
    assert found is not None
    assert found.display_name == "Worker"
    assert found.public_key == public_key_from_seed(SEED_B)


def test_store_reloads_jsonl(tmp_path: Path) -> None:
    gate, cap, store, _, worker, _ = _store(tmp_path)
    reloaded = AgentIdentityStore(tmp_path / "ids.jsonl", gate=gate, admin_capability_id=cap)
    assert reloaded.lookup(worker.agent_id).public_key == worker.public_key  # type: ignore[union-attr]
    assert len(reloaded.audit()) >= 3


def test_public_identity_never_exposes_private_key(tmp_path: Path) -> None:
    _, _, _, _, worker, _ = _store(tmp_path)
    assert "private_key" not in worker.public_dict()


def test_create_requires_capability(tmp_path: Path) -> None:
    gate = CapabilityGate()
    store = AgentIdentityStore(tmp_path / "ids.jsonl", gate=gate)
    try:
        store.create_agent("agent:nope", "Nope", private_key=SEED_A)
    except PermissionError as exc:
        assert "no capability" in str(exc)
        return
    raise AssertionError("expected capability denial")


def test_key_rotation_keeps_prior_key_in_history(tmp_path: Path) -> None:
    _, cap, store, _, worker, _ = _store(tmp_path)
    rotated = store.rotate_key(worker.agent_id, capability_id=cap, new_private_key=SEED_C)
    assert rotated.public_key == public_key_from_seed(SEED_C)
    assert rotated.key_history[-1].public_key == public_key_from_seed(SEED_B)
    assert public_key_from_seed(SEED_B) in store.verification_keys(worker.agent_id)


def test_rotation_requires_capability(tmp_path: Path) -> None:
    gate, _, store, _, worker, _ = _store(tmp_path)
    store.admin_capability_id = None
    try:
        store.rotate_key(worker.agent_id)
    except PermissionError:
        return
    raise AssertionError("expected capability denial")


def test_attestation_issue_and_verify(tmp_path: Path) -> None:
    _, cap, store, principal, worker, _ = _store(tmp_path)
    record = store.attest(principal.agent_id, worker.agent_id, "authorized_by", capability_id=cap)
    assert record.signature
    assert store.verify_attestation(record)


def test_attestation_tamper_fails(tmp_path: Path) -> None:
    _, cap, store, principal, worker, _ = _store(tmp_path)
    record = store.attest(principal.agent_id, worker.agent_id, "authorized_by", capability_id=cap)
    tampered = AttestationRecord(record.attester_id, record.attestee_id, "paid_by", record.valid_from, record.valid_to, record.signature, record.kid)
    assert not store.verify_attestation(tampered)


def test_attestation_expiry_fails(tmp_path: Path) -> None:
    _, cap, store, principal, worker, _ = _store(tmp_path)
    record = store.attest(principal.agent_id, worker.agent_id, "authorized_by", valid_to="2000-01-01T00:00:00Z", capability_id=cap)
    assert not store.verify_attestation(record)


def test_introduction_request_verifies(tmp_path: Path) -> None:
    gate, cap, store, principal, worker, _ = _store(tmp_path)
    store.attest(principal.agent_id, worker.agent_id, "authorized_by", capability_id=cap)
    service = IntroductionService(store, gate)
    request = service.make_request(worker.agent_id, {"adapter": "fixture", "allowed_actions": ["read"]})
    assert service.verify_request(request) == (True, "ok")


def test_introduction_request_replay_rejected(tmp_path: Path) -> None:
    gate, _, store, _, worker, _ = _store(tmp_path)
    service = IntroductionService(store, gate)
    request = service.make_request(worker.agent_id, {"adapter": "fixture"})
    assert service.verify_request(request)[0] is True
    assert service.verify_request(request)[1] == "nonce replayed"


def test_introduction_request_tamper_rejected(tmp_path: Path) -> None:
    gate, _, store, _, worker, _ = _store(tmp_path)
    service = IntroductionService(store, gate)
    request = service.make_request(worker.agent_id, {"adapter": "fixture"})
    bad = IntroductionRequest(request.agent_id, request.public_key, request.attestation_chain, {"adapter": "other"}, request.nonce, request.created_at, request.signature)
    assert service.verify_request(bad)[1] == "request signature invalid"


def test_introduction_response_verifies(tmp_path: Path) -> None:
    gate, _, store, principal, worker, _ = _store(tmp_path)
    service = IntroductionService(store, gate)
    response = service.respond(principal.agent_id, service.make_request(worker.agent_id, {"adapter": "fixture"}))
    assert service.verify_response(response) == (True, "ok")


def test_accepted_introduction_mints_capability(tmp_path: Path) -> None:
    gate, _, store, principal, worker, _ = _store(tmp_path)
    service = IntroductionService(store, gate)
    response = service.respond(principal.agent_id, service.make_request(worker.agent_id, {"adapter": "fixture", "allowed_actions": ["read"], "target_ids": ["doc"]}))
    assert response.accepted and response.capability_token is not None
    decision = gate.authorize_action(Action("read", "doc", {}, response.capability_token.token_id), "fixture", None, response.capability_token.token_id)
    assert decision.allowed
    assert response.capability_token.token_id in store.lookup(worker.agent_id).capability_bag  # type: ignore[union-attr]


def test_rejected_introduction_does_not_mint(tmp_path: Path) -> None:
    gate, _, store, principal, worker, _ = _store(tmp_path)
    service = IntroductionService(store, gate)
    response = service.respond(principal.agent_id, service.make_request(worker.agent_id, {"adapter": "fixture"}), accept=False, reason="policy")
    assert not response.accepted
    assert response.capability_token is None


def test_attenuation_to_subagent(tmp_path: Path) -> None:
    gate, _, store, principal, worker, sub = _store(tmp_path)
    service = IntroductionService(store, gate)
    response = service.respond(principal.agent_id, service.make_request(worker.agent_id, {"adapter": "fixture", "allowed_actions": ["read", "write"]}))
    token = service.attenuate_to_subagent(worker.agent_id, sub.agent_id, response.capability_token.token_id, allowed_actions=["read"])  # type: ignore[union-attr]
    assert token.subject == sub.agent_id
    assert token.allowed_actions == ("read",)


def test_wallet_credit_debit_balance(tmp_path: Path) -> None:
    gate, cap, _, _, worker, _ = _store(tmp_path)
    wallet = MockWalletProvider(tmp_path / "wallets.jsonl", gate=gate, capability_id=cap)
    wallet.create_wallet(worker.agent_id)
    wallet.credit(worker.agent_id, 100, "fund", cap)
    wallet.charge(worker.agent_id, 40, "spend", cap)
    assert wallet.balance(worker.agent_id, cap) == 60


def test_wallet_requires_capability(tmp_path: Path) -> None:
    gate = CapabilityGate()
    wallet = MockWalletProvider(tmp_path / "wallets.jsonl", gate=gate)
    try:
        wallet.balance("agent:x")
    except PermissionError:
        return
    raise AssertionError("expected wallet denial")


def test_wallet_reloads(tmp_path: Path) -> None:
    gate, cap, _, _, worker, _ = _store(tmp_path)
    path = tmp_path / "wallets.jsonl"
    wallet = MockWalletProvider(path, gate=gate, capability_id=cap)
    wallet.credit(worker.agent_id, 10, "fund", cap)
    assert MockWalletProvider(path, gate=gate, capability_id=cap).balance(worker.agent_id, cap) == 10


def test_x402_shim_boundary() -> None:
    try:
        X402WalletProviderShim().balance("agent:x")
    except NotImplementedError as exc:
        assert "x402" in str(exc)
        return
    raise AssertionError("expected NotImplementedError")


def test_mcpfs_agents_exposes_identity_without_private_key(tmp_path: Path) -> None:
    gate, cap, store, _, worker, _ = _store(tmp_path)
    fs = Mcpfs(DirNode(""))
    fs.root.add(agents_dir(store, None, gate))
    payload = json.loads(str(fs.cat(f"/agents/{encode_agent_id(worker.agent_id)}/identity", cap)))
    assert payload["agent_id"] == worker.agent_id
    assert "private_key" not in payload


def test_mcpfs_agents_keys_history_and_attestations(tmp_path: Path) -> None:
    gate, cap, store, principal, worker, _ = _store(tmp_path)
    store.attest(principal.agent_id, worker.agent_id, "managed_by", capability_id=cap)
    store.rotate_key(worker.agent_id, capability_id=cap)
    fs = Mcpfs(DirNode(""))
    fs.root.add(agents_dir(store, None, gate))
    base = f"/agents/{encode_agent_id(worker.agent_id)}"
    assert str(fs.cat(f"{base}/keys/current", cap)).strip()
    assert json.loads(str(fs.cat(f"{base}/keys/history", cap)))
    assert "0000.json" in fs.ls(f"{base}/attestations")


def test_mcpfs_wallet_and_capabilities(tmp_path: Path) -> None:
    gate, cap, store, principal, worker, _ = _store(tmp_path)
    wallet = MockWalletProvider(tmp_path / "wallets.jsonl", gate=gate, capability_id=cap)
    wallet.credit(worker.agent_id, 55, "fund", cap)
    service = IntroductionService(store, gate)
    response = service.respond(principal.agent_id, service.make_request(worker.agent_id, {"adapter": "fixture"}))
    fs = Mcpfs(DirNode(""))
    fs.root.add(agents_dir(store, wallet, gate))
    base = f"/agents/{encode_agent_id(worker.agent_id)}"
    assert str(fs.cat(f"{base}/wallet/balance", cap)).strip() == "55"
    assert response.capability_token.token_id in fs.ls(f"{base}/capabilities")  # type: ignore[union-attr]


def test_mcpfs_read_requires_capability(tmp_path: Path) -> None:
    gate, _, store, _, worker, _ = _store(tmp_path)
    fs = Mcpfs(DirNode(""))
    fs.root.add(agents_dir(store, None, gate))
    try:
        fs.cat(f"/agents/{encode_agent_id(worker.agent_id)}/identity")
    except McpfsPermissionDenied:
        return
    raise AssertionError("expected mcpfs denial")


def test_canonical_json_cross_language_fixture() -> None:
    raw = {"b": ["x", "y"], "a": None}
    assert canonical_json(raw).decode("utf-8") == '{"a":null,"b":["x","y"]}'


def test_identity_json_cross_language_shape(tmp_path: Path) -> None:
    _, _, _, _, worker, _ = _store(tmp_path)
    public = worker.public_dict()
    restored = AgentIdentity.from_dict({**public, "private_key": worker.private_key.hex()})
    assert restored.to_dict(include_private=False) == public


def test_typescript_demo_runs_when_deps_available() -> None:
    tsx = Path("typescript/node_modules/tsx/dist/cli.mjs")
    if not tsx.exists():
        return
    result = subprocess.run(["node", "--import", "tsx", "example/agent_identity_demo.ts"], cwd="typescript", check=True, capture_output=True, text=True)
    assert "PASS: TypeScript agent identity demo" in result.stdout


def test_v0_runtime_wires_identity_layer_when_enabled(tmp_path: Path) -> None:
    runtime = V0Runtime.boot({
        "__base_dir__": str(tmp_path),
        "identity": {"agent_id": "agent:runtime", "default_subject": "agent:runtime"},
        "identity_layer": {"enabled": True, "initial_balance": 123},
    })
    try:
        assert runtime.agent_identity_store is not None
        assert runtime.wallet_provider is not None
        assert runtime.agent_identity_store.lookup("agent:runtime") is not None
        assert "agent:runtime" in str(runtime.mcpfs.ls("/agents"))
        assert runtime.status()["identity_layer"]["enabled"] is True
    finally:
        runtime.shutdown()


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None) -> unittest.TestSuite:
    suite = unittest.TestSuite()
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue

        def case(fn=fn) -> None:
            if "tmp_path" in fn.__code__.co_varnames[: fn.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as tmp:
                    fn(Path(tmp))
            else:
                fn()

        suite.addTest(unittest.FunctionTestCase(case, description=name))
    return suite
