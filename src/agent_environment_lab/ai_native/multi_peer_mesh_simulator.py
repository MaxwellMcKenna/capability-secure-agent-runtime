"""
Multi-peer mesh simulator.

Provides a narrow simulation scaffolding for a private mesh of peers
with identities, trust zones, resources, capabilities, routes, and
local state stores.  All cross-peer operations require explicit
capability/proof inputs and record state transitions so that later
waves can inspect, replay, or verify them.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from .signed_identity import (
    SignedIdentity,
    SignedIdentityStore,
    SignedIdentityError,
    DuplicateAgentError,
    KeyMaterial,
)
from .resource_allocator import (
    ResourceAllocator,
    ResourceBudget,
    BudgetExhaustedError,
    ResourceAllocation,
)
from .state_capsule import StateCapsule, StateCapsuleStore
from .event_reconciliation import EventReconciliation, ReconciliationResult
from .object_ref import make_object_ref, parse_object_ref
from .protocol_envelope import (
    create_envelope,
    sign_envelope,
    verify_envelope,
    ProtocolEnvelope,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PEER_STATUS_ACTIVE = "active"
PEER_STATUS_UNREACHABLE = "unreachable"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MeshSimulatorError(Exception):
    """Base exception for mesh simulator errors."""


class DuplicatePeerError(MeshSimulatorError):
    """Raised when a peer with the same id already exists."""


class UnknownPeerError(MeshSimulatorError):
    """Raised when referencing an unknown peer."""


class InvalidProofError(MeshSimulatorError):
    """Raised when a provided proof does not validate."""


class InsufficientCapabilityError(MeshSimulatorError):
    """Raised when a peer lacks the required capability."""


class RoutingFailedError(MeshSimulatorError):
    """Raised when no peer can satisfy a route request."""


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class PeerConfig:
    """Configuration for creating a new mesh peer."""

    peer_id: str
    display_name: str
    trust_domain: str
    initial_capabilities: List[str] = field(default_factory=list)
    resource_budgets: Dict[str, ResourceBudget] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PeerState:
    """Immutable snapshot of a peer's state."""

    peer_id: str
    display_name: str
    trust_domain: str
    capabilities: Set[str]
    status: str
    public_key_hex: str
    created_at: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "peer_id": self.peer_id,
            "display_name": self.display_name,
            "trust_domain": self.trust_domain,
            "capabilities": sorted(self.capabilities),
            "status": self.status,
            "public_key_hex": self.public_key_hex,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PeerState":
        return cls(
            peer_id=raw["peer_id"],
            display_name=raw["display_name"],
            trust_domain=raw["trust_domain"],
            capabilities=set(raw.get("capabilities", [])),
            status=raw["status"],
            public_key_hex=raw["public_key_hex"],
            created_at=raw["created_at"],
            metadata=raw.get("metadata", {}),
        )


@dataclass
class TransitionRecord:
    """A recorded state transition for later inspection or replay."""

    transition_id: str
    transition_type: str  # "create", "delegate", "revoke", "route", "reconcile", "status_change"
    timestamp: str
    details: Dict[str, Any]
    proof: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "transition_type": self.transition_type,
            "timestamp": self.timestamp,
            "details": self.details,
            "proof": self.proof,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TransitionRecord":
        return cls(
            transition_id=raw["transition_id"],
            transition_type=raw["transition_type"],
            timestamp=raw["timestamp"],
            details=raw.get("details", {}),
            proof=raw.get("proof"),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _action_payload(
    action: str,
    capability: str,
    target_peer: str,
    timestamp: str,
    nonce: str,
) -> dict:
    """Create a canonical dict for signing capability actions."""
    return {
        "action": action,
        "capability": capability,
        "target_peer": target_peer,
        "timestamp": timestamp,
        "nonce": nonce,
    }


# ---------------------------------------------------------------------------
# Capsule store wrapper (provides create_capsule for test compatibility)
# ---------------------------------------------------------------------------

class _CapsuleStoreWrapper:
    """Wraps a StateCapsuleStore and adds a convenient create_capsule method."""

    def __init__(self, store: StateCapsuleStore) -> None:
        self._store = store

    def create_capsule(
        self,
        owner: str,
        title: str,
        artifacts: Dict[str, Any],
        entities: Dict[str, Any],
        beliefs: Dict[str, Any],
        provenance: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> StateCapsule:
        """Create a new capsule in the underlying store.

        Constructs a capsule dict and imports it via import_capsule.
        """
        capsule_dict = {
            "capsule_id": str(uuid.uuid4()),
            "owner": owner,
            "title": title,
            "artifacts": artifacts,
            "entities": entities,
            "beliefs": beliefs,
            "provenance": provenance,
            "metadata": metadata,
        }
        return self._store.import_capsule(capsule_dict, overwrite=False)


# ---------------------------------------------------------------------------
# MultiPeerMeshSimulator
# ---------------------------------------------------------------------------


class MultiPeerMeshSimulator:
    """
    A deterministic, inspectable simulation of a multi-peer private mesh.

    Each peer has an identity (Ed25519), trust domain, capabilities set,
    a ResourceAllocator, a local StateCapsuleStore, and a reachability
    status.  Cross-peer operations (delegate, revoke, route) require
    explicit signed proofs that are verified against the acting peer's
    identity.  Every state transition is recorded and replayable.
    """

    def __init__(self, db_prefix: str = ":memory:") -> None:
        self._identity_store = SignedIdentityStore()
        self._peers: Dict[str, PeerState] = {}
        self._allocators: Dict[str, ResourceAllocator] = {}
        self._capsule_stores: Dict[str, StateCapsuleStore] = {}
        self._transitions: List[TransitionRecord] = []
        self._event_reconciliation = EventReconciliation()

    # ------------------------------------------------------------------
    # Peer lifecycle
    # ------------------------------------------------------------------

    def create_peer(
        self,
        config: PeerConfig,
        secret_seed: Optional[bytes] = None,
    ) -> PeerState:
        """
        Create a new peer with identity, capabilities, and resources.

        Args:
            config: PeerConfig describing the new peer.
            secret_seed: Optional 32-byte seed for reproducible identity.

        Returns:
            A PeerState snapshot of the created peer.

        Raises:
            DuplicatePeerError: If a peer with this peer_id already exists.
        """
        if config.peer_id in self._peers:
            raise DuplicatePeerError(f"Peer '{config.peer_id}' already exists")

        # Create identity
        identity = self._identity_store.create_identity(
            agent_id=config.peer_id,
            display_name=config.display_name,
            trust_domain=config.trust_domain,
            metadata=config.metadata,
            seed=secret_seed,
        )

        # Set up per-peer resources
        allocator = ResourceAllocator(db_path=f"{config.peer_id}_allocator.db")
        for resource_type, budget in config.resource_budgets.items():
            allocator.set_budget(
                intent_id=config.peer_id,
                resource_type=resource_type,
                limit=budget.limit,
                unit=budget.unit,
                description=budget.description,
            )

        capsule_store = StateCapsuleStore(db_path=f"{config.peer_id}_capsules.db")

        capabilities: Set[str] = set(config.initial_capabilities)

        state = PeerState(
            peer_id=config.peer_id,
            display_name=config.display_name,
            trust_domain=config.trust_domain,
            capabilities=capabilities,
            status=PEER_STATUS_ACTIVE,
            public_key_hex=identity.key_material.public_key.hex(),
            created_at=identity.created_at,
            metadata=identity.metadata.copy(),
        )

        self._peers[config.peer_id] = state
        self._allocators[config.peer_id] = allocator
        self._capsule_stores[config.peer_id] = capsule_store

        self._record_transition(
            transition_type="create",
            details={
                "peer_id": config.peer_id,
                "trust_domain": config.trust_domain,
                "capabilities": sorted(capabilities),
                "status": state.status,
            },
        )

        return state

    def get_peer(self, peer_id: str) -> PeerState:
        """
        Retrieve a peer's current state.

        Raises UnknownPeerError if not found.
        """
        state = self._peers.get(peer_id)
        if state is None:
            raise UnknownPeerError(f"Unknown peer: {peer_id}")
        return state

    def list_peers(self) -> List[PeerState]:
        """List all peers sorted by peer_id."""
        return [self._peers[k] for k in sorted(self._peers)]

    # ------------------------------------------------------------------
    # Identity helpers
    # ------------------------------------------------------------------

    def get_identity(self, peer_id: str) -> SignedIdentity:
        """Get the full SignedIdentity (including private key) for a peer."""
        identity = self._identity_store.lookup(peer_id)
        if identity is None:
            raise UnknownPeerError(f"Unknown peer: {peer_id}")
        return identity

    def sign_action(
        self,
        peer_id: str,
        action: str,
        capability: str,
        target_peer: str,
    ) -> str:
        """
        Create a signed proof for a capability action using the peer's key.

        Returns a hex-encoded signature over the canonical action payload.
        The payload includes a timestamp and nonce for freshness.
        """
        identity = self._identity_store.get(peer_id)
        ts = _now_iso()
        nonce = _generate_id()
        payload = _action_payload(action, capability, target_peer, ts, nonce)
        # Include the payload fields in a dict for signing
        signable = dict(payload)
        signature = identity.sign(signable)
        # Return a JSON string containing both the payload and signature
        proof_dict = {"payload": signable, "signature": signature}
        return json.dumps(proof_dict, sort_keys=True)

    def verify_action(
        self,
        from_peer_id: str,
        proof_json: str,
        expected_action: str,
        expected_capability: str,
        expected_target: str,
    ) -> bool:
        """
        Verify that a signed action proof is valid and matches the expected parameters.

        The proof is a JSON string with keys "payload" and "signature".
        The payload must contain the fields: action, capability, target_peer,
        timestamp, nonce.  The signature is verified against the from_peer's
        public key.
        """
        try:
            proof = json.loads(proof_json)
            payload = proof.get("payload", {})
            signature = proof.get("signature", "")
            if not payload or not signature:
                return False
            # Check expected fields
            if payload.get("action") != expected_action:
                return False
            if payload.get("capability") != expected_capability:
                return False
            if payload.get("target_peer") != expected_target:
                return False
            identity = self._identity_store.lookup(from_peer_id)
            if identity is None:
                return False
            return identity.verify(payload, signature)
        except (json.JSONDecodeError, Exception):
            return False

    # ------------------------------------------------------------------
    # Capability management
    # ------------------------------------------------------------------

    def delegate_capability(
        self,
        from_peer_id: str,
        to_peer_id: str,
        capability: str,
        delegation_proof: str,
    ) -> TransitionRecord:
        """
        Delegate a capability from one peer to another.

        The delegating peer must possess the capability and must provide
        a valid signed proof authorizing the delegation.

        Returns the transition record.
        Raises InsufficientCapabilityError or InvalidProofError on failure.
        """
        self.get_peer(from_peer_id)
        self.get_peer(to_peer_id)  # ensure exists

        # Verify proof
        if not self.verify_action(
            from_peer_id, delegation_proof,
            expected_action="delegate",
            expected_capability=capability,
            expected_target=to_peer_id,
        ):
            raise InvalidProofError("Invalid delegation proof")

        # Check from_peer has the capability
        from_state = self._peers[from_peer_id]
        if capability not in from_state.capabilities:
            raise InsufficientCapabilityError(
                f"Peer '{from_peer_id}' does not possess capability '{capability}'"
            )

        # Grant to target
        to_state = self._peers[to_peer_id]
        # Create a new PeerState with updated capabilities (since PeerState is immutable-like)
        new_caps = set(to_state.capabilities)
        new_caps.add(capability)
        updated_state = PeerState(
            peer_id=to_state.peer_id,
            display_name=to_state.display_name,
            trust_domain=to_state.trust_domain,
            capabilities=new_caps,
            status=to_state.status,
            public_key_hex=to_state.public_key_hex,
            created_at=to_state.created_at,
            metadata=to_state.metadata,
        )
        self._peers[to_peer_id] = updated_state

        record = self._record_transition(
            transition_type="delegate",
            details={
                "from_peer": from_peer_id,
                "to_peer": to_peer_id,
                "capability": capability,
                "result": "granted",
            },
            proof=delegation_proof,
        )
        return record

    def revoke_capability(
        self,
        from_peer_id: str,
        to_peer_id: str,
        capability: str,
        revocation_proof: str,
    ) -> TransitionRecord:
        """
        Revoke a previously delegated capability.

        The revoking peer must provide a valid signed proof.
        The capability is removed from to_peer if present.

        Raises InvalidProofError if proof invalid.
        """
        self.get_peer(from_peer_id)
        self.get_peer(to_peer_id)

        if not self.verify_action(
            from_peer_id, revocation_proof,
            expected_action="revoke",
            expected_capability=capability,
            expected_target=to_peer_id,
        ):
            raise InvalidProofError("Invalid revocation proof")

        to_state = self._peers[to_peer_id]
        new_caps = set(to_state.capabilities)
        was_present = capability in new_caps
        new_caps.discard(capability)
        updated_state = PeerState(
            peer_id=to_state.peer_id,
            display_name=to_state.display_name,
            trust_domain=to_state.trust_domain,
            capabilities=new_caps,
            status=to_state.status,
            public_key_hex=to_state.public_key_hex,
            created_at=to_state.created_at,
            metadata=to_state.metadata,
        )
        self._peers[to_peer_id] = updated_state

        record = self._record_transition(
            transition_type="revoke",
            details={
                "from_peer": from_peer_id,
                "to_peer": to_peer_id,
                "capability": capability,
                "was_present": was_present,
                "result": "revoked" if was_present else "not_present",
            },
            proof=revocation_proof,
        )
        return record

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route_request(
        self,
        required_capability: str,
        trust_domain: str,
        requestor_peer_id: str,
        request_proof: str,
    ) -> TransitionRecord:
        """
        Route a request to a suitable peer.

        The request must include a signed proof from the requestor authorising
        the routing operation.  Peers that are unreachable, lack the required
        capability, or belong to a different trust domain are excluded.
        The first matching peer (lexicographically by peer_id) is selected.

        Returns a transition record with the selected target peer.
        Raises RoutingFailedError if no peer can be found.
        """
        self.get_peer(requestor_peer_id)

        if not self.verify_action(
            requestor_peer_id, request_proof,
            expected_action="route",
            expected_capability=required_capability,
            expected_target="*",  # any target
        ):
            raise InvalidProofError("Invalid routing proof")

        candidates = []
        for peer_id, state in sorted(self._peers.items()):
            if state.status == PEER_STATUS_UNREACHABLE:
                continue
            if state.trust_domain != trust_domain:
                continue
            if required_capability not in state.capabilities:
                continue
            candidates.append(peer_id)

        if not candidates:
            raise RoutingFailedError(
                f"No reachable peer with capability '{required_capability}' "
                f"in trust domain '{trust_domain}'"
            )

        selected = candidates[0]  # deterministic: first by lexicographic order
        details = {
            "requestor": requestor_peer_id,
            "required_capability": required_capability,
            "trust_domain": trust_domain,
            "selected_peer": selected,
            "all_candidates": candidates,
        }
        record = self._record_transition(
            transition_type="route",
            details=details,
            proof=request_proof,
        )
        return record

    # ------------------------------------------------------------------
    # Reachability
    # ------------------------------------------------------------------

    def mark_unreachable(self, peer_id: str) -> None:
        """Mark a peer as unreachable for routing purposes."""
        state = self.get_peer(peer_id)
        updated = PeerState(
            peer_id=state.peer_id,
            display_name=state.display_name,
            trust_domain=state.trust_domain,
            capabilities=state.capabilities,
            status=PEER_STATUS_UNREACHABLE,
            public_key_hex=state.public_key_hex,
            created_at=state.created_at,
            metadata=state.metadata,
        )
        self._peers[peer_id] = updated
        self._record_transition(
            transition_type="status_change",
            details={"peer_id": peer_id, "new_status": PEER_STATUS_UNREACHABLE},
        )

    def mark_reachable(self, peer_id: str) -> None:
        """Mark a peer as reachable again."""
        state = self.get_peer(peer_id)
        updated = PeerState(
            peer_id=state.peer_id,
            display_name=state.display_name,
            trust_domain=state.trust_domain,
            capabilities=state.capabilities,
            status=PEER_STATUS_ACTIVE,
            public_key_hex=state.public_key_hex,
            created_at=state.created_at,
            metadata=state.metadata,
        )
        self._peers[peer_id] = updated
        self._record_transition(
            transition_type="status_change",
            details={"peer_id": peer_id, "new_status": PEER_STATUS_ACTIVE},
        )

    # ------------------------------------------------------------------
    # Resource & local state access
    # ------------------------------------------------------------------

    def get_resource_allocator(self, peer_id: str) -> ResourceAllocator:
        """Access the resource allocator of a peer."""
        if peer_id not in self._allocators:
            raise UnknownPeerError(f"Unknown peer: {peer_id}")
        return self._allocators[peer_id]

    def get_capsule_store(self, peer_id: str) -> _CapsuleStoreWrapper:
        """Access the local state capsule store of a peer (wrapped)."""
        if peer_id not in self._capsule_stores:
            raise UnknownPeerError(f"Unknown peer: {peer_id}")
        return _CapsuleStoreWrapper(self._capsule_stores[peer_id])

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------

    def reconcile(
        self,
        peer_ids: List[str],
        events: List[Dict[str, Any]],
    ) -> ReconciliationResult:
        """
        Reconcile events from the given peers using the shared
        EventReconciliation engine.

        Returns the reconciliation result.
        """
        result = ReconciliationResult(
            accepted_events=(),
            rejected_events=(),
            conflicts=(),
            merged_events=(),
            timestamp=_now_iso(),
        )
        for peer_id in peer_ids:
            peer_result = self._event_reconciliation.reconcile(events, peer_id)
            result = _merge_reconciliation_results(result, peer_result)
        self._record_transition(
            transition_type="reconcile",
            details={
                "peer_ids": peer_ids,
                "events_count": len(events),
                "accepted": len(result.accepted_events),
                "rejected": len(result.rejected_events),
                "conflicts": len(result.conflicts),
            },
        )
        return result

    # ------------------------------------------------------------------
    # Transitions / replay
    # ------------------------------------------------------------------

    def get_transitions(self) -> List[TransitionRecord]:
        """Return the ordered list of recorded transitions."""
        return list(self._transitions)

    def replay_transitions(self) -> List[Dict[str, Any]]:
        """Return all transitions as plain dicts for serialization."""
        return [t.to_dict() for t in self._transitions]

    def _record_transition(
        self,
        transition_type: str,
        details: Dict[str, Any],
        proof: Optional[str] = None,
    ) -> TransitionRecord:
        record = TransitionRecord(
            transition_id=_generate_id(),
            transition_type=transition_type,
            timestamp=_now_iso(),
            details=details,
            proof=proof,
        )
        self._transitions.append(record)
        return record


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _merge_reconciliation_results(
    base: ReconciliationResult,
    new: ReconciliationResult,
) -> ReconciliationResult:
    """Merge two ReconciliationResult objects by concatenating lists."""
    # Since ReconciliationResult uses tuples and is frozen, we create a new one.
    return ReconciliationResult(
        accepted_events=base.accepted_events + new.accepted_events,
        rejected_events=base.rejected_events + new.rejected_events,
        conflicts=base.conflicts + new.conflicts,
        merged_events=base.merged_events + new.merged_events,
        timestamp=_now_iso(),  # keep latest
    )
