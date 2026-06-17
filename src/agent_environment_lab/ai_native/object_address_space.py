"""Object Address Space: stable local and cross-mesh addresses with lifecycle, ownership, and trust domains.

Provides typed addresses and a registry that enforces explicit authority for state transitions.
Uses a composable proof verifier to keep capability / policy checks explicit.
"""

from __future__ import annotations

import dataclasses
import enum
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from agent_environment_lab.ai_native.object_ref import ObjectRef, is_object_ref, parse_object_ref


# ---------------------------------------------------------------------------
# Lifecycle state machine
# ---------------------------------------------------------------------------

class LifecycleState(enum.Enum):
    """Allowed lifecycle states for an object address."""
    DRAFT = "draft"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    TERMINATED = "terminated"
    ARCHIVED = "archived"


# Valid transitions (from -> set of allowed next states)
_LIFECYCLE_TRANSITIONS: Dict[LifecycleState, frozenset[LifecycleState]] = {
    LifecycleState.DRAFT: frozenset({LifecycleState.ACTIVE}),
    LifecycleState.ACTIVE: frozenset({
        LifecycleState.SUSPENDED,
        LifecycleState.TERMINATED,
        LifecycleState.ARCHIVED,
    }),
    LifecycleState.SUSPENDED: frozenset({
        LifecycleState.ACTIVE,
        LifecycleState.TERMINATED,
        LifecycleState.ARCHIVED,
    }),
    LifecycleState.TERMINATED: frozenset({LifecycleState.ARCHIVED}),
    LifecycleState.ARCHIVED: frozenset(),  # final state
}


def allowed_transition(from_state: LifecycleState, to_state: LifecycleState) -> bool:
    """Return True if the lifecycle transition is permitted."""
    return to_state in _LIFECYCLE_TRANSITIONS.get(from_state, frozenset())


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------

class ObjectAddressSpaceError(Exception):
    """Base exception for the object address space."""


class AddressNotFoundError(ObjectAddressSpaceError):
    """Raised when an address is not found."""

    def __init__(self, local_id: str) -> None:
        self.local_id = local_id
        super().__init__(f"Address not found: {local_id!r}")


class DuplicateAddressError(ObjectAddressSpaceError):
    """Raised when attempting to register an address with an existing local_id."""

    def __init__(self, local_id: str) -> None:
        self.local_id = local_id
        super().__init__(f"Address already exists: {local_id!r}")


class InvalidLifecycleTransitionError(ObjectAddressSpaceError):
    """Raised when a lifecycle transition is not allowed."""

    def __init__(self, from_state: LifecycleState, to_state: LifecycleState) -> None:
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Invalid lifecycle transition from {from_state.value} to {to_state.value}"
        )


class UnauthorizedTransitionError(ObjectAddressSpaceError):
    """Raised when the actor lacks authority to perform the requested transition."""

    def __init__(self, local_id: str, actor: str, action: str) -> None:
        self.local_id = local_id
        self.actor = actor
        self.action = action
        super().__init__(
            f"Actor {actor!r} not authorized to {action} on address {local_id!r}"
        )


class InvalidOwnerReferenceError(ObjectAddressSpaceError):
    """Raised when an owner reference is not a valid object reference."""

    def __init__(self, owner: str) -> None:
        self.owner = owner
        super().__init__(f"Invalid owner reference: {owner!r}")


class InvalidObjectReferenceError(ObjectAddressSpaceError):
    """Raised when the object_ref is invalid."""

    def __init__(self, object_ref: str) -> None:
        self.object_ref = object_ref
        super().__init__(f"Invalid object reference: {object_ref!r}")


# ---------------------------------------------------------------------------
# Proof definition (explicit authority input)
# ---------------------------------------------------------------------------

# TransitionProof is an opaque container for the proof data.
# It can hold a capability token reference, attestation, or deferred verifier.
TransitionProof = Dict[str, Any]


# ---------------------------------------------------------------------------
# ObjectAddress dataclass
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ObjectAddress:
    """Stable address for an AI-native object, carrying version, owner, trust domain, lifecycle, and optional cross-mesh identity."""

    local_id: str
    object_ref: str
    version: str
    owner: str
    trust_domain: str
    lifecycle: LifecycleState
    mesh_id: Optional[str] = None
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.local_id:
            raise ValueError("local_id must be non-empty")
        if not self.object_ref:
            raise ValueError("object_ref must be non-empty")
        if not self.version:
            raise ValueError("version must be non-empty")
        if not self.owner:
            raise ValueError("owner must be non-empty")
        if not self.trust_domain:
            raise ValueError("trust_domain must be non-empty")
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "local_id": self.local_id,
            "object_ref": self.object_ref,
            "version": self.version,
            "owner": self.owner,
            "trust_domain": self.trust_domain,
            "lifecycle": self.lifecycle.value,
            "mesh_id": self.mesh_id,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ObjectAddress:
        """Deserialize from a dict."""
        lifecycle = LifecycleState(data.get("lifecycle", "draft"))
        return cls(
            local_id=data["local_id"],
            object_ref=data["object_ref"],
            version=data["version"],
            owner=data["owner"],
            trust_domain=data["trust_domain"],
            lifecycle=lifecycle,
            mesh_id=data.get("mesh_id"),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


# ---------------------------------------------------------------------------
# ObjectAddressSpace – registry with authority-gated lifecycle
# ---------------------------------------------------------------------------


class ObjectAddressSpace:
    """Registry of stable object addresses with lifecycle management.

    Every lifecycle mutation requires a TransitionProof and passes through an
    optional proof verifier that embodies the authority / capability policy.
    """

    def __init__(
        self,
        proof_verifier: Optional[
            Callable[[TransitionProof, ObjectAddress, str], bool]
        ] = None,
    ) -> None:
        """
        Args:
            proof_verifier: Optional callable that receives (proof, address, action)
                and returns True if the proof authorises the action. If None, only the
                explicit owner is authorised (no extra capability checks).
        """
        self._addresses: Dict[str, ObjectAddress] = {}
        self._proof_verifier = proof_verifier

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        local_id: str,
        object_ref: str,
        version: str,
        owner: str,
        trust_domain: str,
        lifecycle: LifecycleState = LifecycleState.DRAFT,
        mesh_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ObjectAddress:
        """Create and store a new object address.

        Args:
            local_id: Unique local identifier.
            object_ref: Canonical ai:// object reference.
            version: Object version string.
            owner: Principal reference (ai://principal/...).
            trust_domain: Trust domain identifier.
            lifecycle: Initial lifecycle state (default DRAFT).
            mesh_id: Optional cross-mesh identifier.
            metadata: Optional arbitrary metadata.

        Returns:
            The newly registered ObjectAddress.

        Raises:
            DuplicateAddressError: If local_id already exists.
            InvalidObjectReferenceError: If object_ref is not a valid ai:// reference.
            InvalidOwnerReferenceError: If owner is not a valid ai:// reference.
        """
        if local_id in self._addresses:
            raise DuplicateAddressError(local_id)
        if not is_object_ref(object_ref):
            raise InvalidObjectReferenceError(object_ref)
        if not is_object_ref(owner):
            raise InvalidOwnerReferenceError(owner)

        now = _now_iso()
        address = ObjectAddress(
            local_id=local_id,
            object_ref=object_ref,
            version=version,
            owner=owner,
            trust_domain=trust_domain,
            lifecycle=lifecycle,
            mesh_id=mesh_id,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )
        self._addresses[local_id] = address
        return address

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    def resolve(self, local_id: str) -> ObjectAddress:
        """Return the ObjectAddress for the given local_id.

        Raises:
            AddressNotFoundError: If local_id is not registered.
        """
        if local_id not in self._addresses:
            raise AddressNotFoundError(local_id)
        return self._addresses[local_id]

    def list_addresses(self) -> Dict[str, ObjectAddress]:
        """Return a shallow copy of all registered addresses."""
        return dict(self._addresses)

    # ------------------------------------------------------------------
    # Lifecycle management (authority-gated)
    # ------------------------------------------------------------------

    def update_lifecycle(
        self,
        local_id: str,
        new_state: LifecycleState,
        proof: TransitionProof,
        acting_principal: str,
    ) -> ObjectAddress:
        """Transition the address to a new lifecycle state.

        Requires explicit authority: the acting_principal must be the owner
        or the provided proof must be verified successfully.

        Args:
            local_id: The address to update.
            new_state: Target lifecycle state.
            proof: A TransitionProof dict carrying capability / attestation data.
            acting_principal: The identity requesting the change.

        Returns:
            The updated ObjectAddress.

        Raises:
            AddressNotFoundError: If local_id is not registered.
            InvalidLifecycleTransitionError: If the state transition is not allowed.
            UnauthorizedTransitionError: If acting_principal is not authorised.
        """
        address = self.resolve(local_id)
        old_state = address.lifecycle

        if not allowed_transition(old_state, new_state):
            raise InvalidLifecycleTransitionError(old_state, new_state)

        # Authorisation check
        authorised = acting_principal == address.owner
        if not authorised and self._proof_verifier is not None:
            authorised = self._proof_verifier(proof, address, "update_lifecycle")

        if not authorised:
            raise UnauthorizedTransitionError(local_id, acting_principal, "update_lifecycle")

        address.lifecycle = new_state
        address.updated_at = _now_iso()
        return address

    # ------------------------------------------------------------------
    # Cross-mesh identity
    # ------------------------------------------------------------------

    def set_mesh_id(
        self,
        local_id: str,
        mesh_id: str,
        proof: TransitionProof,
        acting_principal: str,
    ) -> ObjectAddress:
        """Assign or change the cross-mesh identifier for an address.

        Requires the same authority as lifecycle updates.

        Args:
            local_id: The address to update.
            mesh_id: The new mesh identifier.
            proof: TransitionProof for authority check.
            acting_principal: The identity requesting the change.

        Returns:
            The updated ObjectAddress.

        Raises:
            AddressNotFoundError: If local_id is not registered.
            UnauthorizedTransitionError: If acting_principal is not authorised.
        """
        address = self.resolve(local_id)

        authorised = acting_principal == address.owner
        if not authorised and self._proof_verifier is not None:
            authorised = self._proof_verifier(proof, address, "set_mesh_id")

        if not authorised:
            raise UnauthorizedTransitionError(local_id, acting_principal, "set_mesh_id")

        address.mesh_id = mesh_id
        address.updated_at = _now_iso()
        return address

    def clear_mesh_id(
        self,
        local_id: str,
        proof: TransitionProof,
        acting_principal: str,
    ) -> ObjectAddress:
        """Remove the cross-mesh identifier (set to None)."""
        # reuse set_mesh_id logic with None
        return self.set_mesh_id(local_id, None, proof, acting_principal)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the entire address space to a dict."""
        return {
            "addresses": {
                lid: addr.to_dict() for lid, addr in self._addresses.items()
            }
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        proof_verifier: Optional[Callable[[TransitionProof, ObjectAddress, str], bool]] = None,
    ) -> ObjectAddressSpace:
        """Create an ObjectAddressSpace from a serialized dict.

        Args:
            data: Dict with key "addresses" mapping local_id -> address dict.
            proof_verifier: Optional proof verifier to attach.
        """
        space = cls(proof_verifier=proof_verifier)
        for local_id, addr_dict in data.get("addresses", {}).items():
            space._addresses[local_id] = ObjectAddress.from_dict(addr_dict)
        return space


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
