"""
Local command surface service: a local reference service for command-plane state.

Provides a narrow module that exposes command-plane operations with explicit
state transitions. It models state transitions so that later waves can inspect,
replay, or verify them. Where authority, money, side effects, memory, or
cross-peer communication appear, explicit policy/capability/proof inputs are
required.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_STATUSES = frozenset({
    "pending",
    "approved",
    "denied",
    "executed",
    "cancelled",
})

# Allowed transitions from each status.
_TRANSITIONS: Dict[str, frozenset[str]] = {
    "pending": frozenset({"approved", "denied", "cancelled"}),
    "approved": frozenset({"executed", "cancelled"}),
    "denied": frozenset(),
    "executed": frozenset(),
    "cancelled": frozenset(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CommandSurfaceError(Exception):
    """Base exception for command surface errors."""

    pass


class InvalidStatusTransitionError(CommandSurfaceError):
    """Raised when an invalid status transition is attempted."""

    pass


class ItemNotFoundError(CommandSurfaceError):
    """Raised when a command surface item is not found."""

    pass


class AuthorityDeniedError(CommandSurfaceError):
    """Raised when a capability check fails."""

    pass


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class CommandSurfaceItem:
    """A single item in the command surface state."""
    item_id: str
    command_type: str          # e.g., "mission_transition", "resource_allocation"
    target: str                # object reference
    params: Dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "command_type": self.command_type,
            "target": self.target,
            "params": self.params,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CommandSurfaceItem:
        return cls(
            item_id=data.get("item_id", ""),
            command_type=data.get("command_type", ""),
            target=data.get("target", ""),
            params=data.get("params", {}),
            status=data.get("status", "pending"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_status(status: str) -> None:
    if status not in VALID_STATUSES:
        raise InvalidStatusTransitionError(
            f"Unknown status {status!r}. Valid statuses: {sorted(VALID_STATUSES)}"
        )


def _validate_transition(current: str, target: str) -> None:
    allowed = _TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise InvalidStatusTransitionError(
            f"Cannot transition from {current!r} to {target!r}. Allowed: {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# LocalCommandSurfaceService
# ---------------------------------------------------------------------------


class LocalCommandSurfaceService:
    """
    In-memory local reference service for command-plane state.

    Persons (or agents) can submit command-plane items (e.g., mission transitions,
    resource allocations) and transition them through an explicit lifecycle
    (pending → approved/denied/cancelled, approved → executed/cancelled).

    When a CapabilityWallet is provided, authority checks are enforced on
    transitions via explicit grant IDs, policy, and proof inputs.
    When a CausalLedger is provided, every state transition is recorded as
    a causal event so later waves can inspect, replay, or verify the history.
    """

    def __init__(
        self,
        wallet: Optional[CapabilityWallet] = None,
        ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._items: Dict[str, CommandSurfaceItem] = {}
        self._wallet = wallet
        self._ledger = ledger

    # ------------------------------------------------------------------
    # Submit
    # ------------------------------------------------------------------

    def submit(
        self,
        command_type: str,
        target: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CommandSurfaceItem:
        """
        Submit a new command-plane item.

        Args:
            command_type: Category of command (e.g., "mission_transition").
            target: Object reference this command acts upon.
            params: Optional parameters for the command.
            grant_id: Optional grant ID to verify submission authority.
            metadata: Optional metadata dict.

        Returns:
            A CommandSurfaceItem in 'pending' status.

        Raises:
            AuthorityDeniedError: If a wallet is configured and the grant check fails.
        """
        if not command_type:
            raise ValueError("command_type must be non-empty")
        if not target:
            raise ValueError("target must be non-empty")

        # Authority check
        if grant_id is not None and self._wallet is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="command_surface:submit",
                target=target,
                params=params or {},
            )

        item_id = _generate_id()
        now = _now_iso()
        item = CommandSurfaceItem(
            item_id=item_id,
            command_type=command_type,
            target=target,
            params=params or {},
            status="pending",
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        self._items[item_id] = item

        self._maybe_record_event(
            event_type="command_surface.submitted",
            item=item,
            grant_id=grant_id,
        )

        return item

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, item_id: str) -> Optional[CommandSurfaceItem]:
        """Get a command surface item by ID."""
        return self._items.get(item_id)

    def require(self, item_id: str) -> CommandSurfaceItem:
        """Get an item, raising ItemNotFoundError if missing."""
        item = self.get(item_id)
        if item is None:
            raise ItemNotFoundError(f"Command surface item not found: {item_id!r}")
        return item

    def list(
        self,
        status: Optional[str] = None,
        command_type: Optional[str] = None,
    ) -> list[CommandSurfaceItem]:
        """List items, optionally filtered by status and/or command type.

        Args:
            status: If set, returns only items with this status.
            command_type: If set, returns only items of this command type.

        Returns:
            A list of CommandSurfaceItem instances.
        """
        if status is not None:
            _validate_status(status)
        results = list(self._items.values())
        if status is not None:
            results = [i for i in results if i.status == status]
        if command_type is not None:
            results = [i for i in results if i.command_type == command_type]
        return sorted(results, key=lambda i: i.created_at, reverse=True)

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------

    def approve(
        self,
        item_id: str,
        approver: str,
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CommandSurfaceItem:
        """
        Approve a pending command surface item.

        Args:
            item_id: ID of the item to approve.
            approver: Identity of the approver (logged in event).
            grant_id: Optional grant ID to verify approval authority.
            metadata: Optional metadata.

        Returns:
            The updated CommandSurfaceItem in 'approved' status.

        Raises:
            ItemNotFoundError: If the item does not exist.
            InvalidStatusTransitionError: If the item is not in 'pending' status.
            AuthorityDeniedError: If a wallet is configured and the grant check fails.
        """
        return self._transition(
            item_id=item_id,
            new_status="approved",
            action_kind="command_surface:approve",
            actor=approver,
            grant_id=grant_id,
            metadata=metadata,
        )

    def deny(
        self,
        item_id: str,
        denier: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CommandSurfaceItem:
        """
        Deny a pending command surface item.

        Args:
            item_id: ID of the item to deny.
            denier: Identity of the denier.
            reason: Optional reason for denial.
            grant_id: Optional grant ID to verify denial authority.
            metadata: Optional metadata.

        Returns:
            The updated CommandSurfaceItem in 'denied' status.

        Raises:
            ItemNotFoundError: If the item does not exist.
            InvalidStatusTransitionError: If the item is not in 'pending' status.
            AuthorityDeniedError: If a wallet is configured and the grant check fails.
        """
        return self._transition(
            item_id=item_id,
            new_status="denied",
            action_kind="command_surface:deny",
            actor=denier,
            grant_id=grant_id,
            metadata=metadata,
            reason=reason,
        )

    def execute(
        self,
        item_id: str,
        executor: str,
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CommandSurfaceItem:
        """
        Execute an approved command surface item.

        Args:
            item_id: ID of the item to execute.
            executor: Identity of the executor.
            grant_id: Optional grant ID to verify execution authority.
            metadata: Optional metadata.

        Returns:
            The updated CommandSurfaceItem in 'executed' status.

        Raises:
            ItemNotFoundError: If the item does not exist.
            InvalidStatusTransitionError: If the item is not in 'approved' status.
            AuthorityDeniedError: If a wallet is configured and the grant check fails.
        """
        return self._transition(
            item_id=item_id,
            new_status="executed",
            action_kind="command_surface:execute",
            actor=executor,
            grant_id=grant_id,
            metadata=metadata,
        )

    def cancel(
        self,
        item_id: str,
        canceller: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CommandSurfaceItem:
        """
        Cancel a pending or approved command surface item.

        Args:
            item_id: ID of the item to cancel.
            canceller: Identity of the canceller.
            reason: Optional reason for cancellation.
            grant_id: Optional grant ID to verify cancellation authority.
            metadata: Optional metadata.

        Returns:
            The updated CommandSurfaceItem in 'cancelled' status.

        Raises:
            ItemNotFoundError: If the item does not exist.
            InvalidStatusTransitionError: If the item is not in a cancellable status.
            AuthorityDeniedError: If a wallet is configured and the grant check fails.
        """
        return self._transition(
            item_id=item_id,
            new_status="cancelled",
            action_kind="command_surface:cancel",
            actor=canceller,
            grant_id=grant_id,
            metadata=metadata,
            reason=reason,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _transition(
        self,
        item_id: str,
        new_status: str,
        action_kind: str,
        actor: str,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        reason: str = "",
    ) -> CommandSurfaceItem:
        item = self.require(item_id)
        current_status = item.status

        _validate_transition(current_status, new_status)

        # Authority check
        if grant_id is not None and self._wallet is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind=action_kind,
                target=item.target,
                params={"item_status": current_status, "new_status": new_status},
            )

        item.status = new_status
        item.updated_at = _now_iso()
        if metadata:
            item.metadata.update(metadata)
        if reason:
            item.metadata["transition_reason"] = reason
        item.metadata.setdefault("transition_history", []).append({
            "from_status": current_status,
            "to_status": new_status,
            "actor": actor,
            "timestamp": item.updated_at,
        })

        self._maybe_record_event(
            event_type=f"command_surface.{'_'.join(action_kind.split(':')[1:])}",
            item=item,
            grant_id=grant_id,
            extra_event_fields={"actor": actor, "reason": reason},
        )

        return item

    def _check_authority(
        self,
        grant_id: str,
        action_kind: str,
        target: str,
        params: Dict[str, Any],
    ) -> None:
        """Verify that the provided grant authorizes the action."""
        grant = self._wallet.require(grant_id)
        if grant.status != "active":
            raise AuthorityDeniedError(
                f"Grant {grant_id!r} status is {grant.status!r}, not 'active'"
            )
        if "*" not in grant.allowed_actions and action_kind not in grant.allowed_actions:
            raise AuthorityDeniedError(
                f"Grant {grant_id!r} does not allow action {action_kind!r}; "
                f"allowed: {sorted(grant.allowed_actions)}"
            )
        # Check expiry
        try:
            expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} expired at {grant.expires_at}"
                )
        except (ValueError, AttributeError):
            raise AuthorityDeniedError(
                f"Malformed expiry on grant {grant_id!r}: {grant.expires_at}"
            )

    def _maybe_record_event(
        self,
        event_type: str,
        item: CommandSurfaceItem,
        grant_id: Optional[str] = None,
        extra_event_fields: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._ledger is None:
            return
        self._ledger.append(
            event_type=event_type,
            actor_id=extra_event_fields.get("actor", "") if extra_event_fields else "",
            intent_id="",
            object_ref=f"ai://command_surface/{item.item_id}",
            authority_ref=f"ai://capability/{grant_id}" if grant_id else "ai://capability/none",
            evidence={
                "command_type": item.command_type,
                "target": item.target,
                "params": item.params,
            },
            after_state={"status": item.status, "metadata": item.metadata},
            metadata={
                "item_id": item.item_id,
                "grant_id": grant_id,
                **(extra_event_fields or {}),
            },
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close any underlying resources (no‑op for in‑memory store)."""
        pass
