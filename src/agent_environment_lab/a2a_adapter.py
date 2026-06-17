"""
A2A (Agent-to-Agent) discovery adapter.

Each agent publishes an Agent Card (capabilities, wallet, endpoint)
to a shared registry. Every poll(), the adapter reads all OTHER
agents' cards and emits them as agent_card entities into the world
state. The planner then uses capability overlap to match buyers'
jobs with sellers' skills.

Phase 4 implementation: filesystem registry (one JSON file per
agent in a shared directory). This is the simplest possible
shared registry and mirrors the structure of the Google A2A
protocol without requiring external services.

Phase 5+ can swap the filesystem registry for:
  - HTTP endpoint (real A2A protocol)
  - On-chain registry (a shared smart contract)
  - Decentralized registry (IPFS, libp2p, etc.)

Neither swap requires changes to the adapter's interface — just
the read_cards/write_card implementations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_environment_lab.models import Action, Entity
from agent_environment_lab.domains.marketplace.agent_card import (
    build_agent_card_entity, read_cards, write_card,
)


class A2ADiscoveryAdapter:
    """Publishes this agent's card and discovers others via a shared
    registry directory. Complements the marketplace adapter — one
    handles commerce entities, this handles identity/capability.
    """

    def __init__(
        self,
        registry_dir: Path,
        agent_id: str,
        display_name: str,
        role: str,
        capabilities: list[str],
        wallet_address: str | None = None,
        pricing_model: dict[str, Any] | None = None,
    ) -> None:
        self.name = f"a2a_{agent_id}"
        self._registry_dir = Path(registry_dir)
        self._agent_id = agent_id
        self._display_name = display_name
        self._role = role
        self._capabilities = capabilities
        self._wallet_address = wallet_address
        self._pricing_model = pricing_model or {"kind": "quote"}

        # Publish on init (and re-publish if you want to change later)
        self.publish()

    def publish(self) -> Path:
        """Publish or update this agent's card in the registry."""
        card = build_agent_card_entity(
            agent_id=self._agent_id,
            display_name=self._display_name,
            role=self._role,
            capabilities=self._capabilities,
            wallet_address=self._wallet_address,
            a2a_endpoint=str(self._registry_dir / f"{self._agent_id}.json"),
            pricing_model=self._pricing_model,
            reputation_ref=f"reputation_{self._agent_id}",
        )
        return write_card(card, self._registry_dir)

    def poll(self) -> list[Entity]:
        """Return all OTHER agents' cards from the registry.

        Does not include this agent's own card (the marketplace
        adapter already injects self-identity).
        """
        all_cards = read_cards(self._registry_dir)
        return [c for c in all_cards if c.attrs.get("agent_id") != self._agent_id]

    def commit(self, actions: list[Action]) -> list[str]:
        """A2A adapter is read-only: card updates happen via publish().
        Commits are no-ops (returned for compatibility with adapter
        protocol).
        """
        return [f"{self.name}:no-op:{a.kind}" for a in actions]

    def action_definitions(self) -> list:
        """A2A adapter contributes no action definitions.
        Capability-matching happens in policies, not actions.
        """
        return []

    def policy_rules(self) -> list[tuple[Any, Any]]:
        """Contribute the capability-matching policy."""
        from agent_environment_lab.domains.marketplace.capability_policies import (
            capability_matching_policies,
        )
        return capability_matching_policies()

    @property
    def agent_id(self) -> str:
        return self._agent_id
