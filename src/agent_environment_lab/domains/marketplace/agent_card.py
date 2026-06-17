"""
Agent Card — the standardized capability description for an agent.

Mirrors the Google A2A (Agent-to-Agent) protocol's Agent Card concept:
a JSON document describing what an agent can do, what it charges,
how to reach it, and what its track record is.

An Agent Card is serialized as an Entity with entity_type='agent_card'.
This way it flows through the existing state/policy/adapter machinery
without special cases.

Card fields:
  agent_id          — stable unique identifier
  display_name      — human-readable name
  role              — "buyer" | "seller" | "both"
  capabilities      — list of skill tags (e.g. ['web_development','seo'])
  wallet_address    — on-chain address for payments (Phase 5 integration)
  a2a_endpoint      — optional URL/filepath for discovery
  pricing_model     — "fixed" | "hourly" | "quote" (+ params)
  reputation_ref    — pointer to reputation entity (if any)
  published_at      — ISO timestamp
  version           — card schema version
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_environment_lab.models import Entity


CARD_SCHEMA_VERSION = "a2a.v1"


def build_agent_card_entity(
    agent_id: str,
    display_name: str,
    role: str,
    capabilities: list[str],
    wallet_address: str | None = None,
    a2a_endpoint: str | None = None,
    pricing_model: dict[str, Any] | None = None,
    reputation_ref: str | None = None,
) -> Entity:
    """Construct an agent_card Entity from structured fields."""
    attrs: dict[str, Any] = {
        "agent_id": agent_id,
        "display_name": display_name,
        "role": role,
        "capabilities": list(capabilities),
        "wallet_address": wallet_address,
        "a2a_endpoint": a2a_endpoint,
        "pricing_model": pricing_model or {"kind": "quote"},
        "reputation_ref": reputation_ref,
        "published_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": CARD_SCHEMA_VERSION,
    }
    return Entity(
        entity_id=f"agent_card_{agent_id}",
        entity_type="agent_card",
        attrs=attrs,
    )


def card_to_json(card: Entity) -> str:
    """Serialize an agent_card Entity to canonical JSON."""
    if card.entity_type != "agent_card":
        raise ValueError(f"Expected entity_type='agent_card', got {card.entity_type}")
    return json.dumps(card.attrs, indent=2, sort_keys=True)


def card_from_json(raw: str) -> Entity:
    """Deserialize a canonical JSON document into an agent_card Entity."""
    attrs = json.loads(raw)
    agent_id = attrs.get("agent_id")
    if not agent_id:
        raise ValueError("Agent card JSON missing required 'agent_id' field.")
    return Entity(
        entity_id=f"agent_card_{agent_id}",
        entity_type="agent_card",
        attrs=attrs,
    )


def capability_match_score(required: list[str], offered: list[str]) -> float:
    """Fraction of required capabilities present in offered.

    Returns 0.0 if required is empty (any agent matches) or 1.0 if
    all required capabilities are present. Partial matches are
    linearly scored.

    Used by the capability_matching policy to prefer proposals from
    agents whose declared capabilities cover the job's requirements.
    """
    if not required:
        return 1.0
    required_set = {c.strip().lower() for c in required}
    offered_set = {c.strip().lower() for c in (offered or [])}
    if not required_set:
        return 1.0
    return len(required_set & offered_set) / len(required_set)


def write_card(card: Entity, registry_dir: Path) -> Path:
    """Publish an agent card to a local filesystem registry.

    The registry_dir is a directory where each card lives as
    <agent_id>.json. This is the Phase 4 prototype; Phase 5 will
    optionally swap for an on-chain or HTTP registry.
    """
    registry_dir.mkdir(parents=True, exist_ok=True)
    agent_id = card.attrs["agent_id"]
    path = registry_dir / f"{agent_id}.json"
    path.write_text(card_to_json(card))
    return path


def read_cards(registry_dir: Path) -> list[Entity]:
    """Read all agent cards from a local filesystem registry."""
    if not registry_dir.exists():
        return []
    cards: list[Entity] = []
    for path in sorted(registry_dir.glob("*.json")):
        try:
            cards.append(card_from_json(path.read_text()))
        except (json.JSONDecodeError, ValueError):
            continue
    return cards
