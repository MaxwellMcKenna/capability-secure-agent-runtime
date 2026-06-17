"""
Work pack registry: catalog of work pack definitions by intent templates,
required authority, instruments, verifiers, risks, costs, and expected outputs.

Models explicit state transitions for the definitions themselves so that
later waves can inspect, replay, or verify how packs evolve.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_STATES = frozenset({"DRAFT", "ACTIVE", "DEPRECATED", "RETIRED"})

STATE_TRANSITIONS: dict[str, frozenset[str]] = {
    "DRAFT":       frozenset({"ACTIVE"}),
    "ACTIVE":      frozenset({"DEPRECATED"}),
    "DEPRECATED":  frozenset({"RETIRED", "ACTIVE"}),
    "RETIRED":     frozenset(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class WorkPackRegistryError(Exception):
    """Base exception for work pack registry errors."""
    pass


class WorkPackNotFoundError(WorkPackRegistryError):
    """Raised when a work pack is not found."""
    pass


class InvalidStateTransitionError(WorkPackRegistryError):
    """Raised when an invalid state transition is attempted."""
    pass


class AuthorityDeniedError(WorkPackRegistryError):
    """Raised when a required capability grant is denied."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class WorkPackDefinition:
    """Definition of a work pack registered in the catalogue."""

    pack_id: str = ""
    name: str = ""
    intent_template: str = ""          # name of the intent template
    required_authority: List[str] = field(default_factory=list)   # action kinds
    instruments: List[str] = field(default_factory=list)          # instrument ids
    verifiers: List[str] = field(default_factory=list)            # verifier ids
    risks: Dict[str, float] = field(default_factory=dict)         # risk category -> score
    cost: float = 0.0
    expected_outputs: Dict[str, Any] = field(default_factory=dict)
    state: str = "DRAFT"
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.pack_id:
            self.pack_id = str(uuid.uuid4())
        now = _now_iso()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now
        # Normalize state
        if self.state not in VALID_STATES:
            raise WorkPackRegistryError(f"Invalid state: {self.state!r}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _make_action(action_kind: str) -> Action:
    return Action(kind=action_kind, target_id="work_pack_registry", params={})


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class WorkPackRegistry:
    """
    In-memory registry for work pack definitions.

    Authority over registration and state transitions is enforced via an
    optional CapabilityWallet.  If no wallet is provided, all operations
    are permitted (useful for testing without a full authority setup).
    """

    def __init__(self, wallet: Optional[CapabilityWallet] = None) -> None:
        self._entries: Dict[str, WorkPackDefinition] = {}
        self._wallet = wallet

    # ------------------------------------------------------------------
    # Authority helpers
    # ------------------------------------------------------------------

    def _require_grant(
        self, grant_id: str, action_kind: str
    ) -> Optional[WalletGrant]:
        if self._wallet is None:
            return None   # no enforcement
        grant = self._wallet.require(grant_id)
        if grant.status != "active":
            raise AuthorityDeniedError(
                f"Grant '{grant_id}' is not active (status={grant.status})"
            )
        decision = self._wallet.authorize_action(
            grant_id=grant_id,
            action=_make_action(action_kind),
            adapter_name="work_pack_registry",
        )
        if not decision.allowed:
            raise AuthorityDeniedError(
                f"Grant '{grant_id}' denied action '{action_kind}': {decision.reason}"
            )
        return grant

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        definition: WorkPackDefinition,
        grant_id: str = "",
    ) -> WorkPackDefinition:
        """
        Register a new work pack definition.

        Requires the 'work_pack:register' grant if a wallet is configured.
        Raises WorkPackRegistryError if a pack with the same pack_id already exists.
        """
        self._require_grant(grant_id, "work_pack:register")

        if definition.pack_id in self._entries:
            raise WorkPackRegistryError(
                f"Work pack with id '{definition.pack_id}' already registered"
            )

        # Validate risk values
        for cat, score in definition.risks.items():
            if not (0.0 <= score <= 1.0):
                raise WorkPackRegistryError(
                    f"Risk score for '{cat}' must be between 0.0 and 1.0, got {score}"
                )

        self._entries[definition.pack_id] = definition
        return definition

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, pack_id: str) -> Optional[WorkPackDefinition]:
        """Retrieve a work pack definition by id, or None if not found."""
        return self._entries.get(pack_id)

    def require(self, pack_id: str) -> WorkPackDefinition:
        """Retrieve a work pack definition, raising WorkPackNotFoundError if missing."""
        entry = self._entries.get(pack_id)
        if entry is None:
            raise WorkPackNotFoundError(f"Work pack '{pack_id}' not found")
        return entry

    def list(self, state: Optional[str] = None) -> List[WorkPackDefinition]:
        """List all definitions, optionally filtered by state."""
        if state is not None and state not in VALID_STATES:
            raise WorkPackRegistryError(f"Invalid filter state: {state!r}")
        defs = self._entries.values()
        if state is not None:
            defs = (d for d in defs if d.state == state)
        return sorted(defs, key=lambda d: d.created_at)

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def transition(
        self,
        pack_id: str,
        new_state: str,
        grant_id: str = "",
    ) -> WorkPackDefinition:
        """
        Transition a pack definition to a new state.

        Requires the 'work_pack:transition' grant.
        Raises InvalidStateTransitionError if the transition is not allowed.
        """
        self._require_grant(grant_id, "work_pack:transition")

        if new_state not in VALID_STATES:
            raise WorkPackRegistryError(f"Invalid target state: {new_state!r}")

        entry = self.require(pack_id)
        current = entry.state
        allowed = STATE_TRANSITIONS.get(current, frozenset())
        if new_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition from '{current}' to '{new_state}'"
            )

        entry.state = new_state
        entry.updated_at = _now_iso()
        return entry

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def definition_to_dict(self, definition: WorkPackDefinition) -> Dict[str, Any]:
        """Serialize a definition to a JSON-compatible dict."""
        return asdict(definition)

    def definition_from_dict(self, data: Dict[str, Any]) -> WorkPackDefinition:
        """Reconstruct a definition from a dict."""
        return WorkPackDefinition(**data)

    def to_list(self) -> List[Dict[str, Any]]:
        """Export all definitions as a list of dicts."""
        return [self.definition_to_dict(d) for d in self.list()]

    @classmethod
    def from_list(
        cls,
        data: List[Dict[str, Any]],
        wallet: Optional[CapabilityWallet] = None,
    ) -> WorkPackRegistry:
        """Import definitions from a list of dicts (overwrites existing)."""
        registry = cls(wallet=wallet)
        for item in data:
            # Skip authority checks for bulk import; callers supply appropriate wallet
            definition = WorkPackDefinition(**item)
            registry._entries[definition.pack_id] = definition
        return registry

    def close(self) -> None:
        """No-op for in-memory store."""
        pass
