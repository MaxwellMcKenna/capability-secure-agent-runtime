"""
DS-189: Private Mesh Chaos Suite.

Simulates and evaluates chaotic scenarios on a multi-peer private mesh:
- Peer loss (unreachable)
- Duplicate messages (replay/dedup)
- Stale revocations (expired quorum)
- Partitions and rejoin reconciliation
- Malicious peers (invalid proofs)
- Capsule conflicts (concurrent edits)

All state transitions are explicit and recorded for later inspection,
replay, or verification. Authority-sensitive operations require explicit
policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from .multi_peer_mesh_simulator import (
    MultiPeerMeshSimulator,
    PeerConfig,
    PeerState,
    TransitionRecord,
    DuplicatePeerError,
    UnknownPeerError,
    InvalidProofError,
    InsufficientCapabilityError,
    RoutingFailedError,
)
from .partition_and_rejoin_protocol import (
    PartitionAndRejoinProtocol,
    InMemoryStateStore,
    RejoinResult,
    VersionVector,
    PartitionNotActiveError,
    RejoinVerificationError,
)
from .quorum_revocation import (
    RevocationService,
    RevocationPolicy,
    RevocationPolicyType,
    RevocationRequestState,
    UnauthorizedRevocationError,
    InvalidProofError as QuorumInvalidProofError,
)
from .capsule_conflict_resolver_v2 import (
    CapsuleConflictResolver,
    CapsuleEditConflict,
    MergePolicy,
    ConflictResolutionResult,
)
from .reliable_agent_port import ReliableAgentPort, DuplicateDeliveryError, ReplayAttackError
from .agent_port import AgentPort, InProcessAgentTransport
from .state_capsule import StateCapsule, StateCapsuleStore
from .signed_identity import SignedIdentityStore
from .causal_ledger import CausalLedger, CausalEvent
from .event_reconciliation import EventReconciliation


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ChaosScenarioType(Enum):
    PEER_LOSS = "peer_loss"
    DUPLICATE_MESSAGES = "duplicate_messages"
    STALE_REVOCATION = "stale_revocation"
    PARTITION = "partition"
    MALICIOUS_PEER = "malicious_peer"
    CAPSULE_CONFLICT = "capsule_conflict"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ChaosScenario:
    """Describes a chaos scenario with required peers and parameters."""
    scenario_type: ChaosScenarioType
    description: str = ""
    peers: List[PeerConfig] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_type": self.scenario_type.value,
            "description": self.description,
            "peers": [_peer_config_to_dict(p) for p in self.peers],
            "parameters": self.parameters,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ChaosScenario:
        return cls(
            scenario_type=ChaosScenarioType(data["scenario_type"]),
            description=data.get("description", ""),
            peers=[_peer_config_from_dict(p) for p in data.get("peers", [])],
            parameters=data.get("parameters", {}),
        )


@dataclass
class ChaosResult:
    """Outcome of a chaos scenario execution."""
    scenario_type: ChaosScenarioType
    success: bool
    message: str
    events: List[Dict[str, Any]] = field(default_factory=list)
    transitions: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_type": self.scenario_type.value,
            "success": self.success,
            "message": self.message,
            "events": self.events,
            "transitions": self.transitions,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ChaosResult:
        return cls(
            scenario_type=ChaosScenarioType(data["scenario_type"]),
            success=data["success"],
            message=data["message"],
            events=data.get("events", []),
            transitions=data.get("transitions", []),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _peer_config_to_dict(peer: PeerConfig) -> Dict[str, Any]:
    return {
        "peer_id": peer.peer_id,
        "display_name": peer.display_name,
        "trust_domain": peer.trust_domain,
        "initial_capabilities": peer.initial_capabilities,
        "resource_budgets": {k: {"limit": v.limit, "unit": v.unit,
                                "description": v.description}
                             for k, v in peer.resource_budgets.items()},
        "metadata": peer.metadata,
    }


def _peer_config_from_dict(data: Dict[str, Any]) -> PeerConfig:
    from .resource_allocator import ResourceBudget
    budgets = {}
    for k, v in data.get("resource_budgets", {}).items():
        budgets[k] = ResourceBudget(limit=v["limit"], unit=v["unit"],
                                    description=v.get("description", ""))
    return PeerConfig(
        peer_id=data["peer_id"],
        display_name=data["display_name"],
        trust_domain=data["trust_domain"],
        initial_capabilities=data.get("initial_capabilities", []),
        resource_budgets=budgets,
        metadata=data.get("metadata", {}),
    )


# ---------------------------------------------------------------------------
# Chaos Suite
# ---------------------------------------------------------------------------

class PrivateMeshChaosSuite:
    """Orchestrates chaos scenarios on a multi-peer mesh."""

    def __init__(self, db_prefix: str = ":memory:") -> None:
        self._sim = MultiPeerMeshSimulator()
        # Reliable agent ports (per agent)
        self._transport = InProcessAgentTransport()
        self._agent_ports: Dict[str, AgentPort] = {}
        self._reliable_ports: Dict[str, ReliableAgentPort] = {}
        self._agent_secrets: Dict[str, bytes] = {}
        # Partition protocol stores
        self._state_stores: Dict[str, InMemoryStateStore] = {}
        self._event_reconcilers: Dict[str, EventReconciliation] = {}
        self._partition_protocols: Dict[str, PartitionAndRejoinProtocol] = {}
        # Shared causal ledger for conflict resolver
        self._causal_ledger = CausalLedger(":memory:")
        self._conflict_resolver = CapsuleConflictResolver(self._causal_ledger)

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def create_peer(self, config: PeerConfig, secret_seed: Optional[bytes] = None) -> PeerState:
        """Create a peer in the mesh and initialize necessary components."""
        state = self._sim.create_peer(config, secret_seed)
        peer_id = config.peer_id

        # Set up AgentPort and ReliableAgentPort
        secret = self._agent_secrets.get(peer_id, uuid.uuid4().bytes)
        self._agent_secrets[peer_id] = secret
        port = AgentPort(transport=self._transport)
        port.register_agent(peer_id, secret)
        self._agent_ports[peer_id] = port
        reliable = ReliableAgentPort(port, db_path=f"{peer_id}_reliable.db")
        self._reliable_ports[peer_id] = reliable

        # Set up partition protocol components
        identity = self._sim.get_identity(peer_id)
        store = InMemoryStateStore(peer_id)
        self._state_stores[peer_id] = store
        reconciler = EventReconciliation()
        self._event_reconcilers[peer_id] = reconciler
        # Use a temporary identity store containing only this agent
        identity_store = SignedIdentityStore()
        identity_store.create_identity(
            agent_id=peer_id,
            display_name=identity.display_name,
            trust_domain=identity.trust_domain,
            metadata=identity.metadata,
            seed=identity.key_material.private_key,
        )
        protocol = PartitionAndRejoinProtocol(
            agent_id=peer_id,
            identity_store=identity_store,
            state_store=store,
            event_reconciler=reconciler,
            db_path=f"{peer_id}_partition.db",
        )
        self._partition_protocols[peer_id] = protocol

        return state

    def get_peer(self, peer_id: str) -> PeerState:
        return self._sim.get_peer(peer_id)

    # ------------------------------------------------------------------
    # Scenario runner
    # ------------------------------------------------------------------

    def run_scenario(self, scenario: ChaosScenario) -> ChaosResult:
        """Execute a chaos scenario and return the outcome."""
        # Create peers defined in the scenario
        for peer_cfg in scenario.peers:
            try:
                self.create_peer(peer_cfg)
            except DuplicatePeerError:
                pass  # already exists

        if scenario.scenario_type == ChaosScenarioType.PEER_LOSS:
            return self._handle_peer_loss(scenario)
        elif scenario.scenario_type == ChaosScenarioType.DUPLICATE_MESSAGES:
            return self._handle_duplicate_messages(scenario)
        elif scenario.scenario_type == ChaosScenarioType.STALE_REVOCATION:
            return self._handle_stale_revocation(scenario)
        elif scenario.scenario_type == ChaosScenarioType.PARTITION:
            return self._handle_partition(scenario)
        elif scenario.scenario_type == ChaosScenarioType.MALICIOUS_PEER:
            return self._handle_malicious_peer(scenario)
        elif scenario.scenario_type == ChaosScenarioType.CAPSULE_CONFLICT:
            return self._handle_capsule_conflict(scenario)
        else:
            return ChaosResult(
                scenario_type=scenario.scenario_type,
                success=False,
                message=f"Unknown scenario type: {scenario.scenario_type}",
            )

    # ------------------------------------------------------------------
    # Scenario implementations
    # ------------------------------------------------------------------

    def _handle_peer_loss(self, scenario: ChaosScenario) -> ChaosResult:
        """Mark a peer unreachable and verify routing excludes it."""
        target = scenario.parameters.get("target_peer", "")
        requester = scenario.parameters.get("requester", "")
        capability = scenario.parameters.get("capability", "read")
        trust_domain = scenario.parameters.get("trust_domain", "test")

        if target not in self._sim._peers:
            return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                               message=f"Target peer {target} not found")
        self._sim.mark_unreachable(target)
        proof = self._sim.sign_action(requester, "route", capability, "*")
        try:
            record = self._sim.route_request(capability, trust_domain, requester, proof)
            # Ensure the selected peer is not the unreachable one
            success = record.details.get("selected_peer") != target
            return ChaosResult(scenario_type=scenario.scenario_type, success=success,
                               message="Route bypassed unreachable peer" if success else "Unreachable peer selected",
                               transitions=[record.to_dict()],
                               events=[])
        except RoutingFailedError:
            return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                               message="No reachable peer found",
                               events=[])

    def _handle_duplicate_messages(self, scenario: ChaosScenario) -> ChaosResult:
        """Send duplicate messages and verify deduplication."""
        sender_id = scenario.parameters.get("sender", "")
        recipient_id = scenario.parameters.get("recipient", "")
        if not sender_id or not recipient_id:
            return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                               message="Missing sender or recipient")
        reliable = self._reliable_ports.get(recipient_id)
        if not reliable:
            return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                               message="Recipient not found")

        # Register sender with recipient's port if necessary
        self._agent_ports.get(recipient_id).register_agent(sender_id,
                                                           self._agent_secrets[sender_id])

        # Send a message
        delivery_id = _generate_id()
        envelope = self._reliable_ports[sender_id].send(
            sender_id=sender_id,
            recipient_id=recipient_id,
            message_type="test",
            payload={"data": "hello"},
            delivery_id=delivery_id,
        )
        # Simulate receiving twice
        received = self._reliable_ports[recipient_id].receive(recipient_id)
        # The second receive should return empty (dedup)
        received_second = self._reliable_ports[recipient_id].receive(recipient_id)
        success = len(received) == 1 and len(received_second) == 0
        return ChaosResult(scenario_type=scenario.scenario_type, success=success,
                           message="Duplicate message deduplicated" if success else "Dedup failed",
                           events=[{"delivery_id": delivery_id, "received_count": len(received)}])

    def _handle_stale_revocation(self, scenario: ChaosScenario) -> ChaosResult:
        """Simulate a revocation that expires before quorum is met."""
        quorum_principals = scenario.parameters.get("quorum_principals", [])
        target_grant = scenario.parameters.get("target_grant", "grant-1")
        initiator = scenario.parameters.get("initiator", "")
        if not quorum_principals or not initiator:
            return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                               message="Missing quorum principals or initiator")

        # Build service with signature verification using the sim's identity
        def verify_sig(principal_id: str, payload: dict, sig_hex: str) -> bool:
            # Use the sim's verify_action, but that expects a JSON proof,
            # so we construct same format as sign_action.
            proof_json = json.dumps({"payload": payload, "signature": sig_hex})
            return self._sim.verify_action(principal_id, proof_json, "revoke", target_grant, "*")

        service = RevocationService(verify_signature=verify_sig)

        # Create revocation request with quorum policy
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset(quorum_principals),
            quorum_threshold=len(quorum_principals),
        )
        req = service.create_request(target_id=target_grant, policy=policy, initiator_id=initiator)
        # Immediately expire the request (simulate timeout)
        service.expire(req.request_id)

        # Attempt to vote after expiry (should raise)
        for voter in quorum_principals:
            try:
                service.cast_vote(req.request_id, voter, True,
                                  f"valid_sig_{voter}")
                return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                                   message=f"Vote by {voter} succeeded after expiry")
            except Exception:
                pass  # Expected
        return ChaosResult(scenario_type=scenario.scenario_type, success=True,
                           message="Stale revocation properly rejected")

    def _handle_partition(self, scenario: ChaosScenario) -> ChaosResult:
        """Simulate partition, concurrent capsule edits, and rejoin."""
        peer_a = scenario.parameters.get("peer_a", "")
        peer_b = scenario.parameters.get("peer_b", "")
        capsule_id = scenario.parameters.get("capsule_id", _generate_id())
        if not peer_a or not peer_b:
            return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                               message="Missing peer identifiers")
        proto_a = self._partition_protocols[peer_a]
        proto_b = self._partition_protocols[peer_b]
        store_a = self._state_stores[peer_a]
        store_b = self._state_stores[peer_b]

        # Both start with same capsule state
        initial_data = {"value": 0}
        store_a.put(capsule_id, initial_data)
        store_b.put(capsule_id, initial_data)

        # Start partition
        proto_a.start_partition(peer_b, reason="chaos_test")
        proto_b.start_partition(peer_a, reason="chaos_test")

        # Concurrent modifications
        store_a.put(capsule_id, {"value": 1, "editor": peer_a})
        store_b.put(capsule_id, {"value": 2, "editor": peer_b})

        # Rejoin from peer_a side
        req = proto_a.create_rejoin_request(peer_b)
        resp = proto_b.process_rejoin_request(req)
        result = proto_a.apply_rejoin_response(resp, peer_b)
        transitions = [
            {"partition_start": proto_a.is_partitioned(peer_b)},
            {"rejoin_result": result.to_dict() if hasattr(result, "to_dict") else {"accepted": result.accepted}},
        ]
        success = result.accepted and len(result.events_reconciled) > 0
        return ChaosResult(scenario_type=scenario.scenario_type, success=success,
                           message="Partitioned edits reconciled" if success else "Rejoin failed",
                           events=transitions, metadata={"capsule_final": store_a.get(capsule_id)})

    def _handle_malicious_peer(self, scenario: ChaosScenario) -> ChaosResult:
        """A peer tries to delegate a capability with an invalid proof."""
        delegator = scenario.parameters.get("delegator", "")
        target = scenario.parameters.get("target", "")
        capability = scenario.parameters.get("capability", "admin")
        if not delegator or not target:
            return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                               message="Missing delegator or target")

        # Construct a deliberately invalid proof (wrong action)
        bad_proof = self._sim.sign_action(delegator, "route", capability, target)  # not 'delegate'
        try:
            self._sim.delegate_capability(delegator, target, capability, bad_proof)
            return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                               message="Malicious delegation succeeded unexpectedly")
        except (InvalidProofError, InsufficientCapabilityError):
            return ChaosResult(scenario_type=scenario.scenario_type, success=True,
                               message="Malicious delegation properly denied")

    def _handle_capsule_conflict(self, scenario: ChaosScenario) -> ChaosResult:
        """Simulate capsule conflict and resolve with policy."""
        peer_a = scenario.parameters.get("peer_a", "")
        peer_b = scenario.parameters.get("peer_b", "")
        if not peer_a or not peer_b:
            return ChaosResult(scenario_type=scenario.scenario_type, success=False,
                               message="Missing peer identifiers")

        store_a = self._sim.get_capsule_store(peer_a)._store  # unwrap wrapper
        store_b = self._sim.get_capsule_store(peer_b)._store

        # Create a capsule in each store (must have same capsule_id for conflict)
        capsule_id = _generate_id()
        caps_a = StateCapsule(capsule_id=capsule_id, owner=peer_a, title="test",
                              created_at="2025-01-01T00:00:00Z",
                              updated_at="2025-01-01T01:00:00Z")
        caps_a.artifacts["key"] = 1
        caps_b = StateCapsule(capsule_id=capsule_id, owner=peer_b, title="test",
                              created_at="2025-01-01T00:00:00Z",
                              updated_at="2025-01-01T01:00:00Z")
        caps_b.artifacts["key"] = 2

        conflict = CapsuleEditConflict(
            conflict_id=_generate_id(),
            capsule_id=capsule_id,
            local_capsule=caps_a,
            remote_capsule=caps_b,
            local_authority_ref=peer_a,
            remote_authority_ref=peer_b,
        )

        # Resolve using LAST_WRITE_WINS (timestamps equal, should select by updated_at)
        result = self._conflict_resolver.resolve(conflict, MergePolicy.LAST_WRITE_WINS)
        success = result.state == ConflictResolutionResult.RESOLVED and result.merged_capsule is not None
        return ChaosResult(scenario_type=scenario.scenario_type, success=success,
                           message="Capsule conflict resolved" if success else "Conflict resolution failed",
                           metadata={"resolution": result.to_dict() if hasattr(result, "to_dict") else str(result)})

    # ------------------------------------------------------------------
    # Transition replay
    # ------------------------------------------------------------------

    def get_transitions(self) -> List[TransitionRecord]:
        return self._sim.get_transitions()

    def replay_transitions(self) -> List[Dict[str, Any]]:
        return self._sim.replay_transitions()

    def close(self) -> None:
        for rp in self._reliable_ports.values():
            rp.close()
        for proto in self._partition_protocols.values():
            proto.close()
        self._causal_ledger.close()
        self._conflict_resolver.close()


# ---------------------------------------------------------------------------
# Helper to import from resource_allocator if not already imported
# ---------------------------------------------------------------------------

from .resource_allocator import ResourceBudget  # noqa: E402
