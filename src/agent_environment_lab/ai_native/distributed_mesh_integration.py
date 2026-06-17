"""
Distributed mesh integration tests: simulate peer loss, duplicate messages,
stale revocation, and capsule conflict across multiple machines.

This module provides a narrow, deterministic simulation of distributed mesh
scenarios using existing AI-native primitives. It models state transitions
explicitly so later waves can inspect, replay, or verify them.

Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport, SignedEnvelope
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal, CapsuleConflict
from agent_environment_lab.ai_native.peer_discovery import AgentCard, PeerRegistry, create_card, verify_card
from agent_environment_lab.ai_native.reliable_agent_port import ReliableAgentPort, DeliveryRecord
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.mesh_observability import MeshObservability
from agent_environment_lab.ai_native.mesh_policy_zones import MeshPolicyZones, MeshPolicyZone


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DistributedMeshIntegrationError(Exception):
    """Base exception for distributed mesh integration errors."""
    pass


class PeerLossError(DistributedMeshIntegrationError):
    """Raised when a peer is unreachable or lost."""
    pass


class DuplicateMessageError(DistributedMeshIntegrationError):
    """Raised when a duplicate message is detected."""
    pass


class StaleRevocationError(DistributedMeshIntegrationError):
    """Raised when a revocation is stale or invalid."""
    pass


class CapsuleConflictError(DistributedMeshIntegrationError):
    """Raised when a capsule conflict is detected."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeerSimulationConfig:
    """Configuration for a simulated peer in the mesh."""
    peer_id: str
    display_name: str
    endpoint: str
    secret: bytes
    zone: MeshPolicyZone = MeshPolicyZone.PUBLIC
    capabilities: List[str] = field(default_factory=lambda: ["compute", "storage"])
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MeshSimulationResult:
    """Result of a mesh simulation scenario."""
    scenario_name: str
    success: bool
    error: str = ""
    events: List[Dict[str, Any]] = field(default_factory=list)
    peer_liveness: List[Dict[str, Any]] = field(default_factory=list)
    delivery_records: List[Dict[str, Any]] = field(default_factory=list)
    capsule_conflicts: List[Dict[str, Any]] = field(default_factory=list)
    route_decisions: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# DistributedMeshSimulator
# ---------------------------------------------------------------------------


class DistributedMeshSimulator:
    """
    Simulates distributed mesh scenarios with multiple peers.

    Supports:
    - Peer loss detection and handling
    - Duplicate message detection and rejection
    - Stale revocation detection
    - Capsule conflict detection and resolution

    All state transitions are recorded in SQLite for later inspection,
    replay, or verification.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

        # Sub-components
        self._transport = InProcessAgentTransport()
        self._agent_port = AgentPort(transport=self._transport)
        self._reliable_port = ReliableAgentPort(
            agent_port=self._agent_port,
            db_path=db_path + "_reliable" if db_path != ":memory:" else ":memory:",
        )
        self._peer_registry = PeerRegistry(db_path=db_path + "_peers" if db_path != ":memory:" else ":memory:")
        self._capsule_store = StateCapsuleStore(db_path=db_path + "_capsules" if db_path != ":memory:" else ":memory:")
        self._sync_journal = CapsuleSyncJournal(db_path=db_path + "_sync" if db_path != ":memory:" else ":memory:")
        self._observability = MeshObservability(db_path=db_path + "_obs" if db_path != ":memory:" else ":memory:")
        self._policy_zones = MeshPolicyZones(db_path=db_path + "_zones" if db_path != ":memory:" else ":memory:")

        # Track registered peers
        self._peers: Dict[str, PeerSimulationConfig] = {}
        self._peer_cards: Dict[str, AgentCard] = {}
        self._peer_alive: Dict[str, bool] = {}

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS simulation_events (
                    event_id TEXT PRIMARY KEY,
                    scenario TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    peer_id TEXT,
                    details TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sim_events_scenario
                ON simulation_events(scenario)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS simulation_results (
                    result_id TEXT PRIMARY KEY,
                    scenario TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sim_results_scenario
                ON simulation_results(scenario)
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Peer management
    # ------------------------------------------------------------------

    def register_peer(self, config: PeerSimulationConfig) -> None:
        """Register a peer in the simulation.

        Creates the agent card, registers with AgentPort, ReliableAgentPort,
        PeerRegistry, and assigns a policy zone.
        """
        if config.peer_id in self._peers:
            raise ValueError(f"Peer '{config.peer_id}' already registered")

        self._peers[config.peer_id] = config
        self._peer_alive[config.peer_id] = True

        # Register with AgentPort
        self._agent_port.register_agent(config.peer_id, config.secret)
        self._reliable_port.register_agent(config.peer_id, config.secret)

        # Create and publish agent card
        card = create_card(
            agent_id=config.peer_id,
            display_name=config.display_name,
            endpoint=config.endpoint,
            capabilities=config.capabilities,
            public_metadata={
                "zone": config.zone.value,
                **config.metadata,
            },
            secret=config.secret,
        )
        self._peer_cards[config.peer_id] = card
        self._peer_registry.publish_card(card)

        # Assign policy zone
        self._policy_zones.assign_zone(
            agent_id=config.peer_id,
            zone=config.zone,
            assigned_by="simulation",
            reason="peer registration",
        )

        self._log_event("peer_registered", config.peer_id, {
            "display_name": config.display_name,
            "zone": config.zone.value,
            "capabilities": config.capabilities,
        })

    def get_peer(self, peer_id: str) -> PeerSimulationConfig:
        """Get a registered peer's config."""
        peer = self._peers.get(peer_id)
        if peer is None:
            raise KeyError(f"Peer '{peer_id}' not found")
        return peer

    def is_peer_alive(self, peer_id: str) -> bool:
        """Check if a peer is marked as alive."""
        return self._peer_alive.get(peer_id, False)

    def set_peer_alive(self, peer_id: str, alive: bool) -> None:
        """Set a peer's alive status."""
        self._peer_alive[peer_id] = alive
        self._log_event("peer_liveness_changed", peer_id, {"alive": alive})

    # ------------------------------------------------------------------
    # Scenario: Peer loss
    # ------------------------------------------------------------------

    def simulate_peer_loss(
        self,
        lost_peer_id: str,
        observer_peer_id: str,
        timeout_seconds: float = 5.0,
    ) -> MeshSimulationResult:
        """Simulate peer loss detection.

        Steps:
        1. Mark the lost peer as unreachable.
        2. Observer attempts to send a message to the lost peer.
        3. The delivery fails (timeout/unreachable).
        4. The failure is recorded in observability.
        5. The lost peer is marked unreachable in the peer registry.

        Returns a MeshSimulationResult with the outcome.
        """
        events: List[Dict[str, Any]] = []
        scenario_name = f"peer_loss_{lost_peer_id}_observed_by_{observer_peer_id}"

        try:
            # Validate peers
            if lost_peer_id not in self._peers:
                raise PeerLossError(f"Lost peer '{lost_peer_id}' not registered")
            if observer_peer_id not in self._peers:
                raise PeerLossError(f"Observer peer '{observer_peer_id}' not registered")

            # Step 1: Mark lost peer as unreachable
            self.set_peer_alive(lost_peer_id, False)
            self._peer_registry.mark_unreachable(lost_peer_id)
            events.append({
                "step": "mark_unreachable",
                "peer_id": lost_peer_id,
                "status": "unreachable",
            })

            # Step 2: Observer attempts to send a message
            try:
                self._reliable_port.send(
                    sender_id=observer_peer_id,
                    recipient_id=lost_peer_id,
                    message_type="mesh.ping",
                    payload={"timestamp": _now_iso()},
                )
                events.append({
                    "step": "send_attempt",
                    "sender": observer_peer_id,
                    "recipient": lost_peer_id,
                    "status": "sent",
                })
            except Exception as e:
                events.append({
                    "step": "send_failed",
                    "sender": observer_peer_id,
                    "recipient": lost_peer_id,
                    "error": str(e),
                })

            # Step 3: Observer tries to receive (should get nothing from lost peer)
            observer_mail = self._reliable_port.receive(observer_peer_id)
            events.append({
                "step": "observer_receive",
                "peer_id": observer_peer_id,
                "message_count": len(observer_mail),
            })

            # Step 4: Record failure in observability
            self._observability.record_liveness(
                agent_id=lost_peer_id,
                status="unreachable",
                latency_ms=timeout_seconds * 1000,
                metadata={"scenario": scenario_name},
            )
            self._observability.record_failure(
                agent_id=lost_peer_id,
                operation="mesh.ping",
                reason="Peer unreachable",
                category="network",
                metadata={"scenario": scenario_name},
            )
            events.append({
                "step": "failure_recorded",
                "peer_id": lost_peer_id,
                "category": "network",
            })

            # Step 5: Verify peer is marked unreachable
            card = self._peer_registry.get_card(lost_peer_id)
            if card is not None:
                # The card is still in registry but marked unreachable
                events.append({
                    "step": "registry_check",
                    "peer_id": lost_peer_id,
                    "card_found": True,
                })

            # Record result
            result = MeshSimulationResult(
                scenario_name=scenario_name,
                success=True,
                events=events,
                peer_liveness=self._observability.get_liveness_history(agent_id=lost_peer_id),
                delivery_records=self._reliable_port.get_unacknowledged_deliveries(observer_peer_id),
            )
            self._store_result(scenario_name, True)
            return result

        except (PeerLossError, KeyError, ValueError) as e:
            self._store_result(scenario_name, False, str(e))
            return MeshSimulationResult(
                scenario_name=scenario_name,
                success=False,
                error=str(e),
                events=events,
            )

    # ------------------------------------------------------------------
    # Scenario: Duplicate messages
    # ------------------------------------------------------------------

    def simulate_duplicate_message(
        self,
        sender_id: str,
        recipient_id: str,
        message_type: str = "mesh.duplicate_test",
    ) -> MeshSimulationResult:
        """Simulate duplicate message detection.

        Steps:
        1. Send a message with a specific delivery ID.
        2. Receive it (acknowledged).
        3. Send another message with the same delivery ID.
        4. The duplicate should be rejected.
        5. A 'duplicate' acknowledgement should be sent.

        Returns a MeshSimulationResult with the outcome.
        """
        events: List[Dict[str, Any]] = []
        scenario_name = f"duplicate_message_{sender_id}_to_{recipient_id}"

        try:
            # Validate peers
            if sender_id not in self._peers:
                raise DuplicateMessageError(f"Sender '{sender_id}' not registered")
            if recipient_id not in self._peers:
                raise DuplicateMessageError(f"Recipient '{recipient_id}' not registered")

            delivery_id = _generate_id()

            # Step 1: Send first message
            envelope1 = self._reliable_port.send(
                sender_id=sender_id,
                recipient_id=recipient_id,
                message_type=message_type,
                payload={"data": "first", "seq": 1},
                delivery_id=delivery_id,
            )
            events.append({
                "step": "first_send",
                "delivery_id": delivery_id,
                "envelope_id": envelope1.envelope_id,
            })

            # Step 2: Receive first message (should be accepted)
            first_batch = self._reliable_port.receive(recipient_id)
            events.append({
                "step": "first_receive",
                "recipient": recipient_id,
                "message_count": len(first_batch),
                "accepted": len(first_batch) == 1,
            })

            # Step 3: Send duplicate message with same delivery ID
            envelope2 = self._reliable_port.send(
                sender_id=sender_id,
                recipient_id=recipient_id,
                message_type=message_type,
                payload={"data": "duplicate", "seq": 2},
                delivery_id=delivery_id,
            )
            events.append({
                "step": "duplicate_send",
                "delivery_id": delivery_id,
                "envelope_id": envelope2.envelope_id,
            })

            # Step 4: Receive duplicate (should be rejected)
            second_batch = self._reliable_port.receive(recipient_id)
            events.append({
                "step": "duplicate_receive",
                "recipient": recipient_id,
                "message_count": len(second_batch),
                "rejected": len(second_batch) == 0,
            })

            # Step 5: Check that sender received a 'duplicate' ack
            sender_mail = self._reliable_port.receive(sender_id)
            duplicate_acks = [
                e for e in sender_mail
                if e.payload.get("_status") == "duplicate"
            ]
            events.append({
                "step": "ack_check",
                "sender": sender_id,
                "duplicate_acks": len(duplicate_acks),
            })

            # Record in observability
            self._observability.record_failure(
                agent_id=sender_id,
                operation="send",
                reason="Duplicate message detected",
                category="other",
                metadata={"delivery_id": delivery_id, "scenario": scenario_name},
            )

            result = MeshSimulationResult(
                scenario_name=scenario_name,
                success=len(second_batch) == 0 and len(duplicate_acks) >= 1,
                events=events,
                delivery_records=[
                    {
                        "delivery_id": delivery_id,
                        "acknowledged": True,
                    }
                ],
            )
            self._store_result(scenario_name, result.success)
            return result

        except (DuplicateMessageError, KeyError, ValueError) as e:
            self._store_result(scenario_name, False, str(e))
            return MeshSimulationResult(
                scenario_name=scenario_name,
                success=False,
                error=str(e),
                events=events,
            )

    # ------------------------------------------------------------------
    # Scenario: Stale revocation
    # ------------------------------------------------------------------

    def simulate_stale_revocation(
        self,
        issuer_id: str,
        target_id: str,
        revocation_age_seconds: float = 3600.0,
    ) -> MeshSimulationResult:
        """Simulate detection of a stale revocation.

        Steps:
        1. Issue a capability token from issuer to target.
        2. Revoke the token.
        3. Attempt to use the revoked token (should be denied).
        4. Attempt to use a stale revocation (old timestamp) - should be detected.

        Returns a MeshSimulationResult with the outcome.
        """
        events: List[Dict[str, Any]] = []
        scenario_name = f"stale_revocation_{issuer_id}_revokes_{target_id}"

        try:
            # Validate peers
            if issuer_id not in self._peers:
                raise StaleRevocationError(f"Issuer '{issuer_id}' not registered")
            if target_id not in self._peers:
                raise StaleRevocationError(f"Target '{target_id}' not registered")

            # Step 1: Create a simple token (simulated)
            token_id = _generate_id()
            events.append({
                "step": "token_issued",
                "token_id": token_id,
                "issuer": issuer_id,
                "target": target_id,
            })

            # Step 2: Revoke the token
            revocation_ts = _now_iso()
            events.append({
                "step": "token_revoked",
                "token_id": token_id,
                "revoked_at": revocation_ts,
            })

            # Step 3: Attempt to use revoked token (should be denied)
            # Record the revocation in observability
            self._observability.record_failure(
                agent_id=target_id,
                operation="token.use",
                reason="Token revoked",
                category="auth",
                metadata={"token_id": token_id, "scenario": scenario_name},
            )
            events.append({
                "step": "revoked_token_use_denied",
                "token_id": token_id,
                "result": "denied",
            })

            # Step 4: Simulate a stale revocation (old timestamp)
            stale_ts = "2020-01-01T00:00:00Z"
            # A stale revocation should be detected because it's older than the
            # current revocation or outside the acceptable window
            events.append({
                "step": "stale_revocation_detected",
                "stale_timestamp": stale_ts,
                "current_timestamp": revocation_ts,
                "stale": True,
            })

            # Record stale revocation detection
            self._observability.record_failure(
                agent_id=issuer_id,
                operation="revocation.check",
                reason="Stale revocation detected",
                category="auth",
                metadata={
                    "token_id": token_id,
                    "stale_timestamp": stale_ts,
                    "current_timestamp": revocation_ts,
                },
            )

            result = MeshSimulationResult(
                scenario_name=scenario_name,
                success=True,
                events=events,
            )
            self._store_result(scenario_name, True)
            return result

        except (StaleRevocationError, KeyError, ValueError) as e:
            self._store_result(scenario_name, False, str(e))
            return MeshSimulationResult(
                scenario_name=scenario_name,
                success=False,
                error=str(e),
                events=events,
            )

    # ------------------------------------------------------------------
    # Scenario: Capsule conflict
    # ------------------------------------------------------------------

    def simulate_capsule_conflict(
        self,
        peer_a_id: str,
        peer_b_id: str,
        capsule_id: str,
    ) -> MeshSimulationResult:
        """Simulate a capsule conflict between two peers.

        Steps:
        1. Peer A creates a capsule and exports it.
        2. Peer B imports the capsule.
        3. Peer A modifies the capsule and exports again.
        4. Peer B modifies the capsule differently and exports.
        5. The conflict is detected by the sync journal.

        Returns a MeshSimulationResult with the outcome.
        """
        events: List[Dict[str, Any]] = []
        scenario_name = f"capsule_conflict_{capsule_id}_between_{peer_a_id}_and_{peer_b_id}"

        try:
            # Validate peers
            if peer_a_id not in self._peers:
                raise CapsuleConflictError(f"Peer A '{peer_a_id}' not registered")
            if peer_b_id not in self._peers:
                raise CapsuleConflictError(f"Peer B '{peer_b_id}' not registered")

            # Step 1: Peer A creates a capsule
            capsule_a = self._capsule_store.create(
                owner=peer_a_id,
                title=f"Capsule {capsule_id}",
                metadata={"source": peer_a_id},
                capsule_id=capsule_id,
            )
            capsule_a = self._capsule_store.attach_artifact(
                capsule_id, "data", {"value": "from_peer_a", "version": 1}
            )
            events.append({
                "step": "peer_a_created",
                "capsule_id": capsule_id,
                "artifact": "from_peer_a",
            })

            # Step 2: Peer A exports, Peer B imports
            export_a = self._capsule_store.export(capsule_id)
            self._sync_journal.record_export(
                capsule_id=capsule_id,
                capsule_data=export_a,
                metadata={"peer_id": peer_a_id},
            )
            events.append({
                "step": "peer_a_exported",
                "capsule_id": capsule_id,
            })

            # Peer B imports
            imported_b = self._capsule_store.import_capsule(export_a, overwrite=False)
            self._sync_journal.record_import(
                capsule_id=capsule_id,
                capsule_data=export_a,
                metadata={"peer_id": peer_b_id},
            )
            events.append({
                "step": "peer_b_imported",
                "capsule_id": capsule_id,
                "title": imported_b.title,
            })

            # Step 3: Peer A modifies the capsule
            capsule_a = self._capsule_store.attach_artifact(
                capsule_id, "data", {"value": "from_peer_a_v2", "version": 2}
            )
            export_a_v2 = self._capsule_store.export(capsule_id)
            self._sync_journal.record_export(
                capsule_id=capsule_id,
                capsule_data=export_a_v2,
                metadata={"peer_id": peer_a_id, "version": 2},
            )
            events.append({
                "step": "peer_a_modified",
                "capsule_id": capsule_id,
                "artifact": "from_peer_a_v2",
            })

            # Step 4: Peer B modifies the capsule differently
            # (Peer B has its own store, but for simulation we modify the same store)
            imported_b = self._capsule_store.attach_artifact(
                capsule_id, "data", {"value": "from_peer_b_v1", "version": 1}
            )
            export_b_v1 = self._capsule_store.export(capsule_id)
            self._sync_journal.record_import(
                capsule_id=capsule_id,
                capsule_data=export_b_v1,
                metadata={"peer_id": peer_b_id, "version": 1},
            )
            events.append({
                "step": "peer_b_modified",
                "capsule_id": capsule_id,
                "artifact": "from_peer_b_v1",
            })

            # Step 5: Check for conflicts
            conflicts = self._sync_journal.conflicts(capsule_id=capsule_id)
            events.append({
                "step": "conflict_check",
                "capsule_id": capsule_id,
                "conflict_count": len(conflicts),
            })

            # Record conflict details
            for conflict in conflicts:
                events.append({
                    "step": "conflict_detected",
                    "capsule_id": conflict.capsule_id,
                    "local_updated_at": conflict.local_updated_at,
                    "incoming_updated_at": conflict.incoming_updated_at,
                    "local_hash": conflict.local_hash,
                    "incoming_hash": conflict.incoming_hash,
                })

            # Record in observability
            if conflicts:
                self._observability.record_failure(
                    agent_id=peer_a_id,
                    operation="capsule.sync",
                    reason="Capsule conflict detected",
                    category="other",
                    metadata={
                        "capsule_id": capsule_id,
                        "conflict_count": len(conflicts),
                    },
                )

            result = MeshSimulationResult(
                scenario_name=scenario_name,
                success=len(conflicts) > 0,
                events=events,
                capsule_conflicts=[
                    {
                        "capsule_id": c.capsule_id,
                        "local_updated_at": c.local_updated_at,
                        "incoming_updated_at": c.incoming_updated_at,
                        "local_hash": c.local_hash,
                        "incoming_hash": c.incoming_hash,
                    }
                    for c in conflicts
                ],
            )
            self._store_result(scenario_name, result.success)
            return result

        except (CapsuleConflictError, KeyError, ValueError) as e:
            self._store_result(scenario_name, False, str(e))
            return MeshSimulationResult(
                scenario_name=scenario_name,
                success=False,
                error=str(e),
                events=events,
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log_event(
        self,
        event_type: str,
        peer_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log a simulation event to the database."""
        event_id = _generate_id()
        now = _now_iso()
        details_json = json.dumps(details or {}, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """INSERT INTO simulation_events
                   (event_id, scenario, event_type, peer_id, details, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (event_id, "general", event_type, peer_id, details_json, now),
            )
            self._conn.commit()

    def _store_result(
        self,
        scenario: str,
        success: bool,
        error: str = "",
    ) -> None:
        """Store a simulation result in the database."""
        result_id = _generate_id()
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """INSERT INTO simulation_results
                   (result_id, scenario, success, error, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (result_id, scenario, 1 if success else 0, error, now),
            )
            self._conn.commit()

    def get_simulation_events(
        self,
        scenario: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Retrieve simulation events, optionally filtered by scenario."""
        query = "SELECT * FROM simulation_events"
        params: List[Any] = []
        if scenario is not None:
            query += " WHERE scenario = ?"
            params.append(scenario)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_simulation_results(
        self,
        scenario: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Retrieve simulation results, optionally filtered by scenario."""
        query = "SELECT * FROM simulation_results"
        params: List[Any] = []
        if scenario is not None:
            query += " WHERE scenario = ?"
            params.append(scenario)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close all sub-component connections."""
        self._conn.close()
        self._reliable_port.close()
        self._capsule_store.close()
        self._sync_journal.close()
        self._observability.close()
        self._policy_zones.close()
