"""
Private mesh bootstrap: create a private mesh from invitations, identity proofs,
trust zones, replication policy, and peer lifecycle state.

Provides explicit state transitions for later inspection, replay, or verification.
Where authority, side effects, or cross-peer communication appear, explicit
policy/capability/proof inputs are required.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.peer_discovery import (
    PeerRegistry,
    create_card,
    AgentCard,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState, create_proof


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MESH_BOOTSTRAP_VERSION = "1.0.0"
DEFAULT_TTL_SECONDS = 3600  # 1 hour

# Valid peer lifecycle states
VALID_PEER_STATES = frozenset({
    "invited",
    "joined",
    "active",
    "suspended",
    "removed",
})

# Valid invitation states
VALID_INVITATION_STATES = frozenset({
    "pending",
    "accepted",
    "rejected",
    "expired",
})

# Valid replication strategies
VALID_REPLICATION_STRATEGIES = frozenset({"full", "selective", "none"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MeshBootstrapError(Exception):
    """Base exception for mesh bootstrap errors."""
    pass


class InvitationNotFoundError(MeshBootstrapError):
    """Raised when an invitation is not found."""
    pass


class InvitationExpiredError(MeshBootstrapError):
    """Raised when attempting to accept/use an expired invitation."""
    pass


class ProofVerificationError(MeshBootstrapError):
    """Raised when required proofs are missing or invalid."""
    pass


class InvalidStateTransitionError(MeshBootstrapError):
    """Raised when a state transition is not allowed."""
    pass


class TrustZoneNotFoundError(MeshBootstrapError):
    """Raised when a trust zone is not found."""
    pass


class ReplicationPolicyNotFoundError(MeshBootstrapError):
    """Raised when a replication policy is not found."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrustZone:
    """A trust zone grouping peers with shared trust requirements."""
    zone_id: str
    name: str
    trust_level: str  # e.g., "high", "medium", "low"
    required_proof_types: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "created_at", self.created_at or _now_iso())
        object.__setattr__(self, "updated_at", self.updated_at or self.created_at)


@dataclass(frozen=True)
class ReplicationPolicy:
    """Policy governing how data is replicated across peers."""
    policy_id: str
    name: str
    strategy: str  # "full", "selective", "none"
    target_trust_zones: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if self.strategy not in VALID_REPLICATION_STRATEGIES:
            raise MeshBootstrapError(f"Invalid replication strategy: {self.strategy!r}")
        object.__setattr__(self, "created_at", self.created_at or _now_iso())
        object.__setattr__(self, "updated_at", self.updated_at or self.created_at)


@dataclass(frozen=True)
class MeshInvitation:
    """An invitation to join a private mesh."""
    invitation_id: str
    inviter_agent_id: str
    invitee_agent_id: str
    trust_zone: str
    required_proof_types: List[str] = field(default_factory=list)
    status: str = "pending"  # pending, accepted, rejected, expired
    expires_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "created_at", self.created_at or _now_iso())
        if not self.expires_at:
            expires = datetime.now(timezone.utc) + timedelta(seconds=DEFAULT_TTL_SECONDS)
            object.__setattr__(self, "expires_at", expires.strftime("%Y-%m-%dT%H:%M:%SZ"))


@dataclass(frozen=True)
class PeerLifecycleState:
    """Trackable peer lifecycle state within the mesh."""
    agent_id: str
    state: str  # one of VALID_PEER_STATES
    trust_zone: str
    replication_policy: Optional[str] = None
    joined_at: Optional[str] = None
    last_seen: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if self.state not in VALID_PEER_STATES:
            raise MeshBootstrapError(f"Invalid peer state: {self.state!r}")
        object.__setattr__(self, "created_at", self.created_at or _now_iso())


# ---------------------------------------------------------------------------
# PrivateMeshBootstrap
# ---------------------------------------------------------------------------


class PrivateMeshBootstrap:
    """
    Manages creation and lifecycle of a private mesh.

    Uses SQLite for state persistence and integrates with PeerRegistry
    and proof model for verification.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        peer_registry: Optional[PeerRegistry] = None,
    ) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._peer_registry = peer_registry or PeerRegistry(":memory:")
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS trust_zones (
                zone_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                trust_level TEXT NOT NULL,
                required_proof_types TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS replication_policies (
                policy_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                strategy TEXT NOT NULL,
                target_trust_zones TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS mesh_invitations (
                invitation_id TEXT PRIMARY KEY,
                inviter_agent_id TEXT NOT NULL,
                invitee_agent_id TEXT NOT NULL,
                trust_zone TEXT NOT NULL,
                required_proof_types TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'pending',
                expires_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS peer_lifecycle (
                agent_id TEXT PRIMARY KEY,
                state TEXT NOT NULL,
                trust_zone TEXT NOT NULL,
                replication_policy TEXT,
                joined_at TEXT,
                last_seen TEXT,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_invitations_status
            ON mesh_invitations(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_peer_lifecycle_state
            ON peer_lifecycle(state)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Trust zones
    # ------------------------------------------------------------------

    def create_trust_zone(
        self,
        name: str,
        trust_level: str,
        required_proof_types: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TrustZone:
        """Create a trust zone."""
        zone = TrustZone(
            zone_id=_generate_id(),
            name=name,
            trust_level=trust_level,
            required_proof_types=required_proof_types or [],
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO trust_zones
               (zone_id, name, trust_level, required_proof_types, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                zone.zone_id,
                zone.name,
                zone.trust_level,
                _to_json(zone.required_proof_types),
                _to_json(zone.metadata),
                zone.created_at,
                zone.updated_at,
            ),
        )
        self._conn.commit()
        return zone

    def get_trust_zone(self, zone_id: str) -> Optional[TrustZone]:
        """Retrieve a trust zone by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM trust_zones WHERE zone_id = ?", (zone_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return TrustZone(
            zone_id=row["zone_id"],
            name=row["name"],
            trust_level=row["trust_level"],
            required_proof_types=_from_json(row["required_proof_types"]),
            metadata=_from_json(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_trust_zones(self) -> List[TrustZone]:
        """List all trust zones."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM trust_zones ORDER BY created_at")
        rows = cur.fetchall()
        return [
            TrustZone(
                zone_id=row["zone_id"],
                name=row["name"],
                trust_level=row["trust_level"],
                required_proof_types=_from_json(row["required_proof_types"]),
                metadata=_from_json(row["metadata"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Replication policies
    # ------------------------------------------------------------------

    def create_replication_policy(
        self,
        name: str,
        strategy: str,
        target_trust_zones: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReplicationPolicy:
        """Create a replication policy."""
        pol = ReplicationPolicy(
            policy_id=_generate_id(),
            name=name,
            strategy=strategy,
            target_trust_zones=target_trust_zones or [],
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO replication_policies
               (policy_id, name, strategy, target_trust_zones, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                pol.policy_id,
                pol.name,
                pol.strategy,
                _to_json(pol.target_trust_zones),
                _to_json(pol.metadata),
                pol.created_at,
                pol.updated_at,
            ),
        )
        self._conn.commit()
        return pol

    def get_replication_policy(self, policy_id: str) -> Optional[ReplicationPolicy]:
        """Retrieve a replication policy by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM replication_policies WHERE policy_id = ?", (policy_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return ReplicationPolicy(
            policy_id=row["policy_id"],
            name=row["name"],
            strategy=row["strategy"],
            target_trust_zones=_from_json(row["target_trust_zones"]),
            metadata=_from_json(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_replication_policies(self) -> List[ReplicationPolicy]:
        """List all replication policies."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM replication_policies ORDER BY created_at")
        rows = cur.fetchall()
        return [
            ReplicationPolicy(
                policy_id=row["policy_id"],
                name=row["name"],
                strategy=row["strategy"],
                target_trust_zones=_from_json(row["target_trust_zones"]),
                metadata=_from_json(row["metadata"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Invitations
    # ------------------------------------------------------------------

    def create_invitation(
        self,
        inviter_agent_id: str,
        invitee_agent_id: str,
        trust_zone_id: str,
        required_proof_types: Optional[List[str]] = None,
        ttl_seconds: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MeshInvitation:
        """Create an invitation to join the mesh."""
        # Verify trust zone exists
        zone = self.get_trust_zone(trust_zone_id)
        if zone is None:
            raise TrustZoneNotFoundError(f"Trust zone '{trust_zone_id}' not found")

        ttl = ttl_seconds if ttl_seconds is not None else DEFAULT_TTL_SECONDS
        expires = datetime.now(timezone.utc) + timedelta(seconds=ttl)

        invitation = MeshInvitation(
            invitation_id=_generate_id(),
            inviter_agent_id=inviter_agent_id,
            invitee_agent_id=invitee_agent_id,
            trust_zone=trust_zone_id,
            required_proof_types=required_proof_types or zone.required_proof_types,
            expires_at=expires.strftime("%Y-%m-%dT%H:%M:%SZ"),
            metadata=metadata or {},
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO mesh_invitations
               (invitation_id, inviter_agent_id, invitee_agent_id, trust_zone,
                required_proof_types, status, expires_at, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                invitation.invitation_id,
                invitation.inviter_agent_id,
                invitation.invitee_agent_id,
                invitation.trust_zone,
                _to_json(invitation.required_proof_types),
                invitation.status,
                invitation.expires_at,
                _to_json(invitation.metadata),
                invitation.created_at,
            ),
        )
        self._conn.commit()
        return invitation

    def get_invitation(self, invitation_id: str) -> MeshInvitation:
        """Retrieve an invitation by ID.

        Raises InvitationNotFoundError if not found.
        """
        row = self._get_invitation_row(invitation_id)
        if row is None:
            raise InvitationNotFoundError(f"Invitation '{invitation_id}' not found")
        return self._row_to_invitation(row)

    def _get_invitation_row(self, invitation_id: str):
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM mesh_invitations WHERE invitation_id = ?", (invitation_id,))
        return cur.fetchone()

    def _row_to_invitation(self, row) -> MeshInvitation:
        return MeshInvitation(
            invitation_id=row["invitation_id"],
            inviter_agent_id=row["inviter_agent_id"],
            invitee_agent_id=row["invitee_agent_id"],
            trust_zone=row["trust_zone"],
            required_proof_types=_from_json(row["required_proof_types"]),
            status=row["status"],
            expires_at=row["expires_at"],
            metadata=_from_json(row["metadata"]),
            created_at=row["created_at"],
        )

    def list_invitations(
        self,
        status: Optional[str] = None,
        invitee_agent_id: Optional[str] = None,
    ) -> List[MeshInvitation]:
        """List invitations, optionally filtered."""
        cur = self._conn.cursor()
        query = "SELECT * FROM mesh_invitations"
        conditions: List[str] = []
        params: List[Any] = []
        if status is not None:
            conditions.append("status = ?")
            params.append(status)
        if invitee_agent_id is not None:
            conditions.append("invitee_agent_id = ?")
            params.append(invitee_agent_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC"
        cur.execute(query, params)
        return [self._row_to_invitation(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Invitation acceptance
    # ------------------------------------------------------------------

    def accept_invitation(
        self,
        invitation_id: str,
        proofs: List[Proof],
        agent_card_info: Optional[Dict[str, Any]] = None,
        replication_policy_id: Optional[str] = None,
    ) -> PeerLifecycleState:
        """
        Accept an invitation with provided proofs and create peer lifecycle state.

        Verifies that the proofs cover all required proof types and are in PASSED state.
        Creates or retrieves peer lifecycle state and transitions to 'joined', then 'active'.
        Publishes the peer's agent card to the PeerRegistry.
        """
        row = self._get_invitation_row(invitation_id)
        if row is None:
            raise InvitationNotFoundError(f"Invitation '{invitation_id}' not found")

        invitation = self._row_to_invitation(row)

        if invitation.status != "pending":
            raise InvalidStateTransitionError(
                f"Cannot accept invitation in state {invitation.status!r}"
            )

        # Check expiry
        if _parse_iso(invitation.expires_at) < datetime.now(timezone.utc):
            # Mark expired and raise
            self._update_invitation_status(invitation_id, "expired")
            raise InvitationExpiredError(f"Invitation '{invitation_id}' expired at {invitation.expires_at}")

        # Verify proofs
        self._verify_proofs(invitation.required_proof_types, proofs)

        # Update invitation status
        self._update_invitation_status(invitation_id, "accepted")

        # Create or update peer lifecycle state
        agent_id = invitation.invitee_agent_id
        existing = self.get_peer_lifecycle(agent_id)
        if existing is None:
            joined_at = _now_iso()
            peer_state = PeerLifecycleState(
                agent_id=agent_id,
                state="joined",
                trust_zone=invitation.trust_zone,
                replication_policy=replication_policy_id,
                joined_at=joined_at,
                last_seen=joined_at,
                metadata=invitation.metadata or {},
            )
            self._insert_peer_lifecycle(peer_state)
        else:
            if existing.state not in ("invited",):
                raise InvalidStateTransitionError(
                    f"Peer '{agent_id}' already in state {existing.state!r}"
                )
            joined_at = _now_iso()
            self._update_peer_lifecycle(agent_id, "joined", joined_at=joined_at)

        # Activate immediately
        self._activate_peer(agent_id)

        # Publish peer card via PeerRegistry if info provided
        if agent_card_info is not None:
            card = create_card(
                agent_id=agent_id,
                display_name=agent_card_info.get("display_name", agent_id),
                endpoint=agent_card_info.get("endpoint", ""),
                capabilities=agent_card_info.get("capabilities", []),
                public_metadata=agent_card_info.get("public_metadata", {}),
            )
            self._peer_registry.publish_card(card)

        return self.get_peer_lifecycle(agent_id)

    def reject_invitation(self, invitation_id: str) -> None:
        """Reject an invitation, marking it as rejected."""
        row = self._get_invitation_row(invitation_id)
        if row is None:
            raise InvitationNotFoundError(f"Invitation '{invitation_id}' not found")
        invitation = self._row_to_invitation(row)
        if invitation.status != "pending":
            raise InvalidStateTransitionError(
                f"Cannot reject invitation in state {invitation.status!r}"
            )
        self._update_invitation_status(invitation_id, "rejected")

    # ------------------------------------------------------------------
    # Peer lifecycle
    # ------------------------------------------------------------------

    def suspend_peer(self, agent_id: str) -> PeerLifecycleState:
        """Suspend an active peer."""
        state = self.get_peer_lifecycle(agent_id)
        if state is None:
            raise MeshBootstrapError(f"Peer '{agent_id}' not found")
        if state.state != "active":
            raise InvalidStateTransitionError(
                f"Cannot suspend peer in state {state.state!r}"
            )
        self._update_peer_state(agent_id, "suspended")
        return self.get_peer_lifecycle(agent_id)

    def activate_peer(self, agent_id: str) -> PeerLifecycleState:
        """Activate a joined or suspended peer."""
        state = self.get_peer_lifecycle(agent_id)
        if state is None:
            raise MeshBootstrapError(f"Peer '{agent_id}' not found")
        if state.state not in ("joined", "suspended"):
            raise InvalidStateTransitionError(
                f"Cannot activate peer in state {state.state!r}"
            )
        self._activate_peer(agent_id)
        return self.get_peer_lifecycle(agent_id)

    def _activate_peer(self, agent_id: str) -> None:
        """Internal activation: mark as active and update last_seen."""
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE peer_lifecycle
               SET state = 'active', last_seen = ?
               WHERE agent_id = ?""",
            (now, agent_id),
        )
        self._conn.commit()

    def remove_peer(self, agent_id: str) -> PeerLifecycleState:
        """Permanently remove a peer from the mesh."""
        state = self.get_peer_lifecycle(agent_id)
        if state is None:
            raise MeshBootstrapError(f"Peer '{agent_id}' not found")
        self._update_peer_state(agent_id, "removed")
        return self.get_peer_lifecycle(agent_id)

    def get_peer_lifecycle(self, agent_id: str) -> Optional[PeerLifecycleState]:
        """Retrieve the lifecycle state of a peer."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM peer_lifecycle WHERE agent_id = ?", (agent_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return PeerLifecycleState(
            agent_id=row["agent_id"],
            state=row["state"],
            trust_zone=row["trust_zone"],
            replication_policy=row["replication_policy"],
            joined_at=row["joined_at"],
            last_seen=row["last_seen"],
            metadata=_from_json(row["metadata"]),
            created_at=row["created_at"],
        )

    def list_peers(self, state: Optional[str] = None) -> List[PeerLifecycleState]:
        """List peers, optionally filtered by lifecycle state."""
        cur = self._conn.cursor()
        query = "SELECT * FROM peer_lifecycle"
        params: List[Any] = []
        if state is not None:
            query += " WHERE state = ?"
            params.append(state)
        query += " ORDER BY created_at"
        cur.execute(query, params)
        rows = cur.fetchall()
        return [
            PeerLifecycleState(
                agent_id=row["agent_id"],
                state=row["state"],
                trust_zone=row["trust_zone"],
                replication_policy=row["replication_policy"],
                joined_at=row["joined_at"],
                last_seen=row["last_seen"],
                metadata=_from_json(row["metadata"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Mesh state summary
    # ------------------------------------------------------------------

    def get_mesh_state(self) -> Dict[str, Any]:
        """Return a summary of the mesh state."""
        return {
            "trust_zones": [
                asdict(zone) for zone in self.list_trust_zones()
            ],
            "replication_policies": [
                asdict(pol) for pol in self.list_replication_policies()
            ],
            "invitations": [
                asdict(inv) for inv in self.list_invitations()
            ],
            "peers": [
                asdict(peer) for peer in self.list_peers()
            ],
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _verify_proofs(
        self,
        required_proof_types: List[str],
        proofs: List[Proof],
    ) -> None:
        """Verify that the provided proofs satisfy all required proof types."""
        present_types = set()
        for proof in proofs:
            if proof.state == ProofState.PASSED.value:
                # The proof's claim could be considered its type; or we can use metadata
                # Here we assume the proof's claim identifies the type, or use proof.scope
                # We'll check if any required type is substring of claim, or use a 'proof_type' field in proof.metadata.
                # For simplicity, require that each required type appears as a key in proofs by type.
                # We'll require that proof.metadata.get("proof_type") matches a required type.
                typ = proof.metadata.get("proof_type", "") or proof.scope.get("kind", "")
                if typ:
                    present_types.add(typ)
            # Also accept proof with a custom validator
            if proof.metadata.get("proof_type") in required_proof_types and proof.state == ProofState.PASSED.value:
                present_types.add(proof.metadata["proof_type"])

        missing = set(required_proof_types) - present_types
        if missing:
            raise ProofVerificationError(
                f"Missing proofs for required types: {sorted(missing)}"
            )

    def _update_invitation_status(self, invitation_id: str, status: str) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE mesh_invitations SET status = ? WHERE invitation_id = ?",
            (status, invitation_id),
        )
        self._conn.commit()

    def _insert_peer_lifecycle(self, state: PeerLifecycleState) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO peer_lifecycle
               (agent_id, state, trust_zone, replication_policy, joined_at, last_seen, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                state.agent_id,
                state.state,
                state.trust_zone,
                state.replication_policy,
                state.joined_at,
                state.last_seen,
                _to_json(state.metadata),
                state.created_at,
            ),
        )
        self._conn.commit()

    def _update_peer_lifecycle(self, agent_id: str, state: str, joined_at: Optional[str] = None) -> None:
        cur = self._conn.cursor()
        if joined_at:
            cur.execute(
                "UPDATE peer_lifecycle SET state = ?, joined_at = ?, last_seen = ? WHERE agent_id = ?",
                (state, joined_at, _now_iso(), agent_id),
            )
        else:
            cur.execute(
                "UPDATE peer_lifecycle SET state = ? WHERE agent_id = ?",
                (state, agent_id),
            )
        self._conn.commit()

    def _update_peer_state(self, agent_id: str, state: str) -> None:
        self._update_peer_lifecycle(agent_id, state)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _to_json(obj: Any) -> str:
    import json
    return json.dumps(obj, sort_keys=True, default=str)


def _from_json(data: str) -> Any:
    import json
    if not data:
        return None
    return json.loads(data)


def _parse_iso(timestamp: str) -> datetime:
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    "MESH_BOOTSTRAP_VERSION",
    "MeshBootstrapError",
    "InvitationNotFoundError",
    "InvitationExpiredError",
    "ProofVerificationError",
    "InvalidStateTransitionError",
    "TrustZoneNotFoundError",
    "ReplicationPolicyNotFoundError",
    "TrustZone",
    "ReplicationPolicy",
    "MeshInvitation",
    "PeerLifecycleState",
    "PrivateMeshBootstrap",
]
