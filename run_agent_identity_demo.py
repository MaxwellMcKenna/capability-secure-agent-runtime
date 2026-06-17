from __future__ import annotations

import json
import shutil
from pathlib import Path

from agent_environment_lab.agent_identity import AgentIdentityStore
from agent_environment_lab.agent_introduction import IntroductionService
from agent_environment_lab.agent_wallet import MockWalletProvider
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.mcpfs import Mcpfs
from agent_environment_lab.mcpfs_identity import agents_dir, encode_agent_id


ROOT = Path("data/agent_identity_demo")


def main() -> None:
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True, exist_ok=True)

    gate = CapabilityGate(signing_key=b"agent-identity-demo-key-32-bytes")
    admin = gate.issue(
        subject="agent:lab/principal",
        adapter="*",
        allowed_actions=(
            "identity:create",
            "identity:rotate",
            "identity:attest",
            "identity:read",
            "wallet:read",
            "wallet:debit",
            "wallet:credit",
            "capability:read",
            "triage:read",
            "triage:write",
        ),
        granted_capabilities=("identity:read", "wallet:read"),
        ttl_seconds=3600,
    )

    store = AgentIdentityStore(ROOT / "identities.jsonl", gate=gate, admin_capability_id=admin.token_id)
    wallet = MockWalletProvider(ROOT / "wallets.jsonl", gate=gate, capability_id=admin.token_id)
    principal = store.create_agent("agent:lab/principal", "Principal", default_audience="identity", capability_id=admin.token_id)
    worker = store.create_agent("agent:lab/worker", "Triage Worker", wallet_address="mock:worker", default_audience="fixture", capability_id=admin.token_id)
    subagent = store.create_agent("agent:lab/subagent", "Worker Subagent", default_audience="fixture", capability_id=admin.token_id)
    wallet.create_wallet(worker.agent_id)
    wallet.credit(worker.agent_id, 250_000, "demo funding", admin.token_id)

    attestation = store.attest(principal.agent_id, worker.agent_id, "authorized_by", capability_id=admin.token_id)
    service = IntroductionService(store, gate)
    request = service.make_request(worker.agent_id, {"adapter": "fixture", "allowed_actions": ["triage:read", "triage:write"], "target_ids": ["case-001"]})
    response = service.respond(principal.agent_id, request)
    assert response.accepted and response.capability_token is not None
    wallet.hold_token(worker.agent_id, response.capability_token.token_id)

    delegated = service.attenuate_to_subagent(worker.agent_id, subagent.agent_id, response.capability_token.token_id, allowed_actions=["triage:read"], caveats=["max_actions:2"])
    wallet.hold_token(subagent.agent_id, delegated.token_id)

    old_public = worker.public_key.hex()
    old_token_id = response.capability_token.token_id
    store.rotate_key(worker.agent_id, capability_id=admin.token_id)
    old_token_decision = gate.authorize_action(
        action=__import__("agent_environment_lab.models", fromlist=["Action"]).Action(
            kind="triage:read", target_id="case-001", params={}, capability_id=old_token_id
        ),
        adapter_name="fixture",
        action_def=None,
        capability_id=old_token_id,
    )
    wallet.charge(worker.agent_id, 5_000, "attenuated capability mint", admin.token_id)

    fs = Mcpfs(__import__("agent_environment_lab.mcpfs", fromlist=["DirNode"]).DirNode(""))
    fs.root.add(agents_dir(store, wallet, gate))
    worker_path = f"/agents/{encode_agent_id(worker.agent_id)}"

    print("=== identities ===")
    print(json.dumps([agent.public_dict() for agent in store.list_agents()], indent=2, sort_keys=True))
    print("=== attestation verified ===")
    print(store.verify_attestation(attestation))
    print("=== introduction accepted ===")
    print(response.accepted, response.capability_token.token_id)
    print("=== delegated token ===")
    print(delegated.token_id)
    print("=== key rotation ===")
    print(json.dumps({"old_public": old_public, "new_public": store.lookup(worker.agent_id).public_key.hex(), "old_token_valid": old_token_decision.allowed}, sort_keys=True))  # type: ignore[union-attr]
    print("=== wallet ===")
    print(json.dumps(wallet.wallet(worker.agent_id, admin.token_id).to_dict(), indent=2, sort_keys=True))
    print("=== audit ===")
    print("".join(json.dumps(row, sort_keys=True) + "\n" for row in store.audit()).strip())
    print("=== namespace ===")
    print(json.dumps(fs.walk("/agents", max_depth=3), indent=2, sort_keys=True))
    print("=== worker identity path ===")
    print(fs.cat(f"{worker_path}/identity", admin.token_id).strip())
    print("PASS: agent identity demo")


if __name__ == "__main__":
    main()
