"""mcpfs /agents namespace backed by AgentIdentityStore and wallets."""
from __future__ import annotations

import json
from urllib.parse import quote, unquote

from agent_environment_lab.agent_identity import AgentIdentityStore
from agent_environment_lab.agent_wallet import MockWalletProvider
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.mcpfs import DirNode, DynamicDirNode, McpfsAuthRequirement, McpfsAuthorizer, VirtualFileNode, json_file


def encode_agent_id(agent_id: str) -> str:
    return quote(agent_id, safe=":")


def decode_agent_id(segment: str) -> str:
    return unquote(segment)


def agents_dir(
    store: AgentIdentityStore,
    wallet_provider: MockWalletProvider | None,
    gate: CapabilityGate | None,
) -> DynamicDirNode:
    authorizer = McpfsAuthorizer(gate)
    return DynamicDirNode("agents", lambda: _agent_children(store, wallet_provider, authorizer), authorizer=authorizer)


def _agent_children(
    store: AgentIdentityStore,
    wallet_provider: MockWalletProvider | None,
    authorizer: McpfsAuthorizer,
) -> dict[str, DirNode]:
    return {
        encode_agent_id(identity.agent_id): _agent_dir(identity.agent_id, store, wallet_provider, authorizer)
        for identity in store.list_agents()
    }


def _agent_dir(
    agent_id: str,
    store: AgentIdentityStore,
    wallet_provider: MockWalletProvider | None,
    authorizer: McpfsAuthorizer,
) -> DirNode:
    root = DirNode(encode_agent_id(agent_id), authorizer=authorizer)
    read_identity = McpfsAuthRequirement("identity:read", "identity")
    read_wallet = McpfsAuthRequirement("wallet:read", "wallet")
    read_cap = McpfsAuthRequirement("capability:read", "mcpfs")
    identity = store.lookup(agent_id)
    if identity is None:
        return root

    root.add(json_file("identity", identity.public_dict, read_requirement=read_identity, authorizer=authorizer))
    keys = DirNode("keys", authorizer=authorizer)
    keys.add(VirtualFileNode("current", lambda: identity.public_key.hex() + "\n", read_requirement=read_identity, authorizer=authorizer))
    keys.add(json_file("history", lambda: [entry.to_dict() for entry in store.lookup(agent_id).key_history], read_requirement=read_identity, authorizer=authorizer))  # type: ignore[union-attr]
    root.add(keys)

    root.add(DynamicDirNode("attestations", lambda: _attestation_nodes(agent_id, store, authorizer), authorizer=authorizer))
    root.add(DynamicDirNode("capabilities", lambda: _capability_nodes(agent_id, store, authorizer), authorizer=authorizer))

    wallet = DirNode("wallet", authorizer=authorizer)
    wallet.add(VirtualFileNode("balance", lambda: str(wallet_provider.balance(agent_id) if wallet_provider else 0) + "\n", read_requirement=read_wallet, authorizer=authorizer))
    wallet.add(json_file("payments", lambda: [] if wallet_provider is None else [item.to_dict() for item in wallet_provider.payments(agent_id)], read_requirement=read_wallet, authorizer=authorizer))
    root.add(wallet)

    root.add(DynamicDirNode("audit", lambda: _audit_nodes(agent_id, store, authorizer), authorizer=authorizer))
    return root


def _attestation_nodes(agent_id: str, store: AgentIdentityStore, authorizer: McpfsAuthorizer) -> dict[str, VirtualFileNode]:
    requirement = McpfsAuthRequirement("identity:read", "identity")
    out: dict[str, VirtualFileNode] = {}
    for index, record in enumerate(store.attestations_for(agent_id)):
        out[f"{index:04d}.json"] = VirtualFileNode(
            f"{index:04d}.json",
            lambda record=record: json.dumps(record.to_dict(), indent=2, sort_keys=True) + "\n",
            read_requirement=requirement,
            authorizer=authorizer,
        )
    return out


def _capability_nodes(agent_id: str, store: AgentIdentityStore, authorizer: McpfsAuthorizer) -> dict[str, VirtualFileNode]:
    requirement = McpfsAuthRequirement("capability:read", "mcpfs")
    identity = store.lookup(agent_id)
    out: dict[str, VirtualFileNode] = {}
    for token_id in sorted(identity.capability_bag if identity else []):
        out[token_id] = VirtualFileNode(token_id, lambda token_id=token_id: token_id + "\n", read_requirement=requirement, authorizer=authorizer)
    return out


def _audit_nodes(agent_id: str, store: AgentIdentityStore, authorizer: McpfsAuthorizer) -> dict[str, VirtualFileNode]:
    requirement = McpfsAuthRequirement("identity:read", "identity")
    return {
        "events.jsonl": VirtualFileNode(
            "events.jsonl",
            lambda: "".join(json.dumps(row, sort_keys=True) + "\n" for row in store.audit(agent_id)),
            read_requirement=requirement,
            authorizer=authorizer,
        )
    }

