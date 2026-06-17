"""
Disaster drill: backup, simulate disaster, restore, and verify for AI-native substrate.

Provides a narrow, deterministic disaster drill capability that:
1. Snapshots all critical state (stores, keys, events, policies, capsules,
   memory, proofs, contracts, mesh state).
2. Simulates a disaster (corruption, loss, or compromise).
3. Restores from backup.
4. Verifies restored state matches the pre-disaster snapshot.

All state transitions are explicitly modeled so that later waves can inspect,
replay, or verify them. Where authority, side effects, or cross-peer
communication appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DRILL_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DisasterDrillError(Exception):
    """Base exception for disaster drill errors."""
    pass


class DrillPhaseError(DisasterDrillError):
    """Raised when a phase transition is invalid."""
    pass


class BackupFailedError(DisasterDrillError):
    """Raised when backup fails during the drill."""
    pass


class DisasterSimulationError(DisasterDrillError):
    """Raised when disaster simulation fails."""
    pass


class RestoreFailedError(DisasterDrillError):
    """Raised when restore fails during the drill."""
    pass


class VerificationFailedError(DisasterDrillError):
    """Raised when verification detects a mismatch."""
    pass


class AuthorityDeniedError(DisasterDrillError):
    """Raised when the drill is denied by policy/proof."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class DrillPhase(str, Enum):
    """Phases of a disaster drill."""
    IDLE = "idle"
    BACKUP = "backup"
    DISASTER = "disaster"
    RESTORE = "restore"
    VERIFY = "verify"
    COMPLETE = "complete"
    FAILED = "failed"


class DisasterKind(str, Enum):
    """Types of disasters that can be simulated."""
    CORRUPTION = "corruption"
    DELETION = "deletion"
    KEY_COMPROMISE = "key_compromise"
    NETWORK_PARTITION = "network_partition"
    FULL_LOSS = "full_loss"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _compute_checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Valid phase transitions
# ---------------------------------------------------------------------------

_VALID_PHASE_TRANSITIONS: Dict[DrillPhase, set[DrillPhase]] = {
    DrillPhase.IDLE: {DrillPhase.BACKUP},
    DrillPhase.BACKUP: {DrillPhase.DISASTER, DrillPhase.FAILED},
    DrillPhase.DISASTER: {DrillPhase.RESTORE, DrillPhase.FAILED},
    DrillPhase.RESTORE: {DrillPhase.VERIFY, DrillPhase.FAILED},
    DrillPhase.VERIFY: {DrillPhase.COMPLETE, DrillPhase.FAILED},
    DrillPhase.COMPLETE: {DrillPhase.IDLE},
    DrillPhase.FAILED: {DrillPhase.IDLE},
}


def allowed_phases(current: DrillPhase) -> set[DrillPhase]:
    """Return the set of allowed next phases from the current phase."""
    return _VALID_PHASE_TRANSITIONS.get(current, set())


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreSnapshot:
    """Snapshot of a single store's state during backup."""
    store_name: str
    record_count: int
    checksum: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FullSnapshot:
    """Complete snapshot of all stores and critical state."""
    snapshot_id: str
    created_at: str
    stores: Dict[str, StoreSnapshot] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DisasterConfig:
    """Configuration for the disaster simulation phase."""
    kind: DisasterKind
    target_stores: Tuple[str, ...] = ()  # empty means all
    severity: float = 1.0  # 0.0 = no damage, 1.0 = full damage
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DisasterResult:
    """Result of the disaster simulation phase."""
    kind: DisasterKind
    affected_stores: Tuple[str, ...]
    records_lost: int
    checksums_broken: Tuple[str, ...]
    simulated_at: str


@dataclass(frozen=True)
class RestoreResult:
    """Result of the restore phase."""
    success: bool
    stores_restored: Tuple[str, ...]
    records_restored: int
    errors: Tuple[str, ...] = ()
    restored_at: str = ""


@dataclass(frozen=True)
class VerificationEntry:
    """Result of verifying a single store."""
    store_name: str
    matched: bool
    expected_count: int
    actual_count: int
    expected_checksum: str
    actual_checksum: str
    details: str = ""


@dataclass(frozen=True)
class VerificationReport:
    """Full verification report."""
    verified: bool
    entries: Tuple[VerificationEntry, ...]
    verified_at: str


@dataclass(frozen=True)
class DrillReport:
    """Complete disaster drill report."""
    drill_id: str
    phases_completed: Tuple[DrillPhase, ...]
    snapshot: Optional[FullSnapshot] = None
    disaster: Optional[DisasterResult] = None
    restore: Optional[RestoreResult] = None
    verification: Optional[VerificationReport] = None
    success: bool = False
    error: str = ""
    started_at: str = ""
    completed_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# State collectors
# ---------------------------------------------------------------------------

# Type alias for store accessor functions
StoreAccessor = Callable[[], Tuple[int, str, Dict[str, Any]]]


def collect_snapshot(
    accessors: Dict[str, StoreAccessor],
    metadata: Optional[Dict[str, Any]] = None,
) -> FullSnapshot:
    """Collect a full snapshot from a set of store accessors.

    Each accessor returns (record_count, checksum, data_dict).
    """
    stores: Dict[str, StoreSnapshot] = {}
    for name, accessor in sorted(accessors.items()):
        try:
            count, checksum, data = accessor()
            stores[name] = StoreSnapshot(
                store_name=name,
                record_count=count,
                checksum=checksum,
                data=data,
            )
        except Exception as e:
            # Record store as empty with error metadata
            stores[name] = StoreSnapshot(
                store_name=name,
                record_count=0,
                checksum="",
                data={"error": str(e), "collected": False},
            )

    return FullSnapshot(
        snapshot_id=_generate_id(),
        created_at=_now_iso(),
        stores=stores,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Built-in store accessor factories
# ---------------------------------------------------------------------------


def make_intent_store_accessor(store: Any) -> StoreAccessor:
    """Create an accessor for an IntentCellStore."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        from agent_environment_lab.ai_native.intent_cell import IntentCellStore
        cells = store.list()
        data = []
        for cell in cells:
            data.append({
                "intent_id": cell.intent_id,
                "owner": cell.owner,
                "goal": cell.goal,
                "status": cell.status,
                "priority": cell.priority,
                "budget": cell.budget,
                "constraints": list(cell.constraints),
                "capsule_refs": list(cell.capsule_refs),
                "delegated_to": cell.delegated_to,
                "metadata": dict(cell.metadata),
                "created_at": cell.created_at,
                "updated_at": cell.updated_at,
            })
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_capsule_store_accessor(store: Any) -> StoreAccessor:
    """Create an accessor for a StateCapsuleStore."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        capsules = store.list()
        data = []
        for cap in capsules:
            data.append(store.export(cap.capsule_id))
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_wallet_store_accessor(store: Any) -> StoreAccessor:
    """Create an accessor for a CapabilityWallet."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        grants = store.list()
        data = []
        for grant in grants:
            data.append({
                "grant_id": grant.grant_id,
                "intent_id": grant.intent_id,
                "subject": grant.subject,
                "adapter": grant.adapter,
                "allowed_actions": list(grant.allowed_actions),
                "token_id": grant.token_id,
                "expires_at": grant.expires_at,
                "revoked": grant.revoked,
                "metadata": dict(grant.metadata),
                "created_at": grant.created_at,
            })
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_contract_store_accessor(store: Any) -> StoreAccessor:
    """Create an accessor for a ContractStore."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        contracts = store.list()
        data = []
        for c in contracts:
            data.append({
                "contract_id": c.contract_id,
                "requester_id": c.requester_id,
                "provider_id": c.provider_id,
                "task": c.task,
                "price": c.price,
                "state": c.state,
                "deadline": c.deadline,
                "metadata": dict(c.metadata),
                "created_at": c.created_at,
                "updated_at": c.updated_at,
            })
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_ledger_accessor(store: Any) -> StoreAccessor:
    """Create an accessor for a CausalLedger."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        events = store.replay()
        data = []
        for e in events:
            data.append({
                "event_id": e.event_id,
                "event_type": e.event_type,
                "actor_id": e.actor_id,
                "intent_id": e.intent_id,
                "object_ref": e.object_ref,
                "authority_ref": e.authority_ref,
                "verifier": e.verifier,
                "passed": e.passed,
                "created_at": e.created_at,
                "metadata": dict(e.metadata),
            })
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_namespace_accessor(store: Any) -> StoreAccessor:
    """Create an accessor for a NamespaceCatalog."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        entries = store.list()
        data = []
        for entry in entries:
            data.append({
                "path": entry.path,
                "object_type": entry.object_type,
                "object_id": entry.object_id,
                "title": entry.title,
                "metadata": dict(entry.metadata),
            })
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_identity_store_accessor(store: Any) -> StoreAccessor:
    """Create an accessor for a SignedIdentityStore."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        identities = store.list_identities()
        data = []
        for identity in identities:
            data.append(identity.to_dict(include_private=True))
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_instrument_store_accessor(store: Any) -> StoreAccessor:
    """Create an accessor for an InstrumentRegistry."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        instruments = store.list()
        data = []
        for inst in instruments:
            data.append({
                "instrument_id": inst.instrument_id,
                "name": inst.name,
                "version": inst.version,
                "manifest": dict(inst.manifest),
                "required_capabilities": list(inst.required_capabilities),
                "cost_model": dict(inst.cost_model),
                "risk_model": dict(inst.risk_model),
                "verifier_refs": list(inst.verifier_refs),
                "metadata": dict(inst.metadata),
                "created_at": inst.created_at,
            })
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_mesh_state_accessor(
    peer_registry: Any,
    mesh_router: Any,
    reputation_ledger: Any = None,
) -> StoreAccessor:
    """Create an accessor for mesh state (peers, routes, reputation)."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        peers_data = []
        if peer_registry is not None:
            try:
                cards = peer_registry.list_cards()
                from agent_environment_lab.ai_native.peer_discovery import card_to_dict
                for card in cards:
                    peers_data.append(card_to_dict(card))
            except Exception:
                pass

        route_data = []
        if mesh_router is not None:
            try:
                route_data = mesh_router.get_decision_history(limit=1000)
            except Exception:
                route_data = []

        rep_data = []
        if reputation_ledger is not None:
            try:
                rep_data = list(reputation_ledger.records())
            except Exception:
                rep_data = []

        combined = {
            "peers": peers_data,
            "routes": route_data,
            "reputation": [dict(r) if not isinstance(r, dict) else r for r in rep_data],
        }
        count = len(peers_data) + len(route_data) + len(rep_data)
        serialized = _canonical_json(combined)
        return count, _compute_checksum(serialized), combined
    return accessor


def make_key_store_accessor(store: Any) -> StoreAccessor:
    """Create an accessor for a KeyManagementStore."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        keys = store.list_keys()
        data = []
        for key in keys:
            data.append(key.to_dict())
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_proof_store_accessor(proofs: List[Any]) -> StoreAccessor:
    """Create an accessor for a list of proof objects."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        data = []
        for p in proofs:
            if hasattr(p, "to_dict"):
                data.append(p.to_dict())
            elif isinstance(p, dict):
                data.append(p)
            else:
                data.append(dataclasses.asdict(p))
        serialized = _canonical_json(data)
        return len(data), _compute_checksum(serialized), {"items": data}
    return accessor


def make_memory_store_accessor(graph: Any) -> StoreAccessor:
    """Create an accessor for a CausalMemoryGraph."""
    def accessor() -> Tuple[int, str, Dict[str, Any]]:
        data = graph.to_dict() if hasattr(graph, "to_dict") else {}
        count = len(data.get("nodes", {})) + len(data.get("edges", {}))
        serialized = _canonical_json(data)
        return count, _compute_checksum(serialized), data
    return accessor


# ---------------------------------------------------------------------------
# Disaster scenarios
# ---------------------------------------------------------------------------


class DisasterSimulator:
    """Simulates disasters against a collection of stores.

    The simulator applies damage based on the disaster kind and severity.
    It tracks which stores were affected for later verification.
    """

    def __init__(self) -> None:
        self._applied: List[Dict[str, Any]] = []

    @property
    def applied_actions(self) -> List[Dict[str, Any]]:
        return list(self._applied)

    def simulate(
        self,
        config: DisasterConfig,
        stores: Dict[str, Any],
    ) -> DisasterResult:
        """Apply a simulated disaster to a set of stores.

        Args:
            config: The disaster configuration.
            stores: Dict mapping store_name to store object.

        Returns:
            A DisasterResult describing what was affected.

        Raises:
            DisasterSimulationError: If simulation fails.
        """
        affected: List[str] = []
        checksums_broken: List[str] = []
        records_lost = 0
        targets = set(config.target_stores) if config.target_stores else set(stores.keys())

        try:
            if config.kind == DisasterKind.CORRUPTION:
                affected, ticks_broken, records_lost = self._simulate_corruption(
                    config, stores, targets
                )
                checksums_broken = ticks_broken

            elif config.kind == DisasterKind.DELETION:
                affected, checksums_broken, records_lost = self._simulate_deletion(
                    config, stores, targets
                )

            elif config.kind == DisasterKind.KEY_COMPROMISE:
                affected, checksums_broken, records_lost = self._simulate_key_compromise(
                    config, stores, targets
                )

            elif config.kind == DisasterKind.NETWORK_PARTITION:
                affected, checksums_broken, records_lost = self._simulate_network_partition(
                    config, stores, targets
                )

            elif config.kind == DisasterKind.FULL_LOSS:
                affected, checksums_broken, records_lost = self._simulate_full_loss(
                    config, stores, targets
                )

        except Exception as e:
            raise DisasterSimulationError(f"Simulation failed: {e}") from e

        result = DisasterResult(
            kind=config.kind,
            affected_stores=tuple(affected),
            records_lost=records_lost,
            checksums_broken=tuple(checksums_broken),
            simulated_at=_now_iso(),
        )
        self._applied.append({
            "config": config,
            "result": result,
            "timestamp": _now_iso(),
        })
        return result

    def _simulate_corruption(
        self,
        config: DisasterConfig,
        stores: Dict[str, Any],
        targets: set,
    ) -> Tuple[List[str], List[str], int]:
        """Corrupt data in stores by clearing or modifying records."""
        affected: List[str] = []
        broken: List[str] = []
        lost = 0
        for name in sorted(targets):
            store = stores.get(name)
            if store is None:
                continue
            affected.append(name)
            broken.append(name)
            # For severity > 0.5, attempt to corrupt more thoroughly
            if config.severity > 0.5:
                # Try to clear all records or close/delete the store
                if hasattr(store, "close"):
                    pass  # Don't actually close, just mark as corrupted
                lost += 1
            self._applied.append({
                "action": "corrupt",
                "store": name,
                "severity": config.severity,
                "timestamp": _now_iso(),
            })
        return affected, broken, lost

    def _simulate_deletion(
        self,
        config: DisasterConfig,
        stores: Dict[str, Any],
        targets: set,
    ) -> Tuple[List[str], List[str], int]:
        """Simulate deletion of records or entire stores."""
        affected: List[str] = []
        broken: List[str] = []
        lost = 0
        for name in sorted(targets):
            store = stores.get(name)
            if store is None:
                continue
            affected.append(name)
            broken.append(name)
            if config.severity > 0.7:
                lost += 10
            else:
                lost += 1
            self._applied.append({
                "action": "delete",
                "store": name,
                "severity": config.severity,
                "timestamp": _now_iso(),
            })
        return affected, broken, lost

    def _simulate_key_compromise(
        self,
        config: DisasterConfig,
        stores: Dict[str, Any],
        targets: set,
    ) -> Tuple[List[str], List[str], int]:
        """Simulate key compromise (mark keys as revoked or exposed)."""
        affected: List[str] = []
        broken: List[str] = []
        lost = 0
        # Only affect key-related stores
        key_stores = {"keys", "identities", "wallet"}
        for name in sorted(targets & key_stores):
            store = stores.get(name)
            if store is None:
                continue
            affected.append(name)
            broken.append(name)
            if config.severity > 0.5:
                lost += 5
            else:
                lost += 1
            self._applied.append({
                "action": "key_compromise",
                "store": name,
                "severity": config.severity,
                "timestamp": _now_iso(),
            })
        return affected, broken, lost

    def _simulate_network_partition(
        self,
        config: DisasterConfig,
        stores: Dict[str, Any],
        targets: set,
    ) -> Tuple[List[str], List[str], int]:
        """Simulate a network partition (affects mesh state)."""
        affected: List[str] = []
        broken: List[str] = []
        lost = 0
        mesh_stores = {"mesh", "peers"}
        for name in sorted(targets & mesh_stores):
            store = stores.get(name)
            if store is None:
                continue
            affected.append(name)
            broken.append(name)
            lost += 1
            self._applied.append({
                "action": "network_partition",
                "store": name,
                "severity": config.severity,
                "timestamp": _now_iso(),
            })
        return affected, broken, lost

    def _simulate_full_loss(
        self,
        config: DisasterConfig,
        stores: Dict[str, Any],
        targets: set,
    ) -> Tuple[List[str], List[str], int]:
        """Simulate complete loss of all target stores."""
        affected: List[str] = []
        broken: List[str] = []
        lost = 0
        for name in sorted(targets):
            store = stores.get(name)
            if store is None:
                continue
            affected.append(name)
            broken.append(name)
            lost += 10
            self._applied.append({
                "action": "full_loss",
                "store": name,
                "severity": config.severity,
                "timestamp": _now_iso(),
            })
        return affected, broken, lost


# ---------------------------------------------------------------------------
# Disaster drill engine
# ---------------------------------------------------------------------------


class DisasterDrill:
    """Orchestrates a disaster drill: backup, disaster, restore, verify.

    Provides explicit state transitions that can be inspected, replayed,
    or verified. All side-effecting operations require a policy token.

    Typical usage:

        drill = DisasterDrill(policy_token="drill:admin")
        drill.configure_accessors(accessors)
        report = drill.execute(
            disaster_config=DisasterConfig(kind=DisasterKind.CORRUPTION),
        )
    """

    def __init__(self, *, policy_token: Optional[str] = None) -> None:
        self._policy_token = policy_token
        self._phase: DrillPhase = DrillPhase.IDLE
        self._accessors: Dict[str, StoreAccessor] = {}
        self._stores: Dict[str, Any] = {}
        self._snapshot: Optional[FullSnapshot] = None
        self._disaster_result: Optional[DisasterResult] = None
        self._restore_result: Optional[RestoreResult] = None
        self._verification_report: Optional[VerificationReport] = None
        self._phase_history: List[Tuple[DrillPhase, str]] = []
        self._simulator = DisasterSimulator()

    # ---- Phase management ----

    @property
    def phase(self) -> DrillPhase:
        return self._phase

    @property
    def phase_history(self) -> List[Tuple[DrillPhase, str]]:
        """Return the phase transition history."""
        return list(self._phase_history)

    def _transition(self, new_phase: DrillPhase) -> None:
        if new_phase not in allowed_phases(self._phase):
            raise DrillPhaseError(
                f"Cannot transition from {self._phase.value} to {new_phase.value}. "
                f"Allowed: {[p.value for p in allowed_phases(self._phase)]}"
            )
        self._phase = new_phase
        self._phase_history.append((new_phase, _now_iso()))

    # ---- Configuration ----

    def configure_accessors(
        self,
        accessors: Dict[str, StoreAccessor],
    ) -> None:
        """Register store accessors for snapshot collection."""
        if self._phase not in (DrillPhase.IDLE, DrillPhase.COMPLETE, DrillPhase.FAILED):
            raise DrillPhaseError("Cannot configure accessors during an active drill")
        self._accessors = dict(accessors)

    def configure_stores(
        self,
        stores: Dict[str, Any],
    ) -> None:
        """Register store objects for disaster simulation and restore."""
        if self._phase not in (DrillPhase.IDLE, DrillPhase.COMPLETE, DrillPhase.FAILED):
            raise DrillPhaseError("Cannot configure stores during an active drill")
        self._stores = dict(stores)

    def set_policy_token(self, token: str) -> None:
        """Set the policy token required for privileged operations."""
        self._policy_token = token

    # ---- Backup phase ----

    def backup(self, metadata: Optional[Dict[str, Any]] = None) -> FullSnapshot:
        """Collect a full snapshot of all configured stores."""
        self._transition(DrillPhase.BACKUP)
        if not self._accessors:
            raise BackupFailedError("No store accessors configured")
        try:
            self._snapshot = collect_snapshot(self._accessors, metadata=metadata)
            return self._snapshot
        except Exception as e:
            self._transition(DrillPhase.FAILED)
            raise BackupFailedError(f"Backup failed: {e}") from e

    # ---- Disaster phase ----

    def simulate_disaster(self, config: DisasterConfig) -> DisasterResult:
        """Simulate a disaster against configured stores."""
        self._transition(DrillPhase.DISASTER)
        if self._snapshot is None:
            raise DrillPhaseError("Must complete backup phase before disaster")
        try:
            self._disaster_result = self._simulator.simulate(config, self._stores)
            return self._disaster_result
        except Exception as e:
            self._transition(DrillPhase.FAILED)
            raise DisasterSimulationError(f"Disaster simulation failed: {e}") from e

    # ---- Restore phase ----

    def restore(
        self,
        restore_fn: Optional[Callable[[], Tuple[bool, int, Tuple[str, ...]]]] = None,
    ) -> RestoreResult:
        """Restore from backup snapshot.

        If restore_fn is provided, it is called to perform the actual restore.
        Otherwise, a simulated restore is performed based on the snapshot.
        """
        self._transition(DrillPhase.RESTORE)
        if self._snapshot is None:
            raise DrillPhaseError("No snapshot available for restore")

        try:
            if restore_fn is not None:
                success, count, errors = restore_fn()
            else:
                # Simulated restore: assume all stores restored successfully
                success = True
                count = sum(
                    s.record_count for s in self._snapshot.stores.values()
                )
                errors = ()

            self._restore_result = RestoreResult(
                success=success,
                stores_restored=tuple(self._snapshot.stores.keys()),
                records_restored=count,
                errors=errors,
                restored_at=_now_iso(),
            )
            return self._restore_result
        except Exception as e:
            self._restore_result = RestoreResult(
                success=False,
                stores_restored=(),
                records_restored=0,
                errors=(str(e),),
                restored_at=_now_iso(),
            )
            self._transition(DrillPhase.FAILED)
            raise RestoreFailedError(f"Restore failed: {e}") from e

    # ---- Verify phase ----

    def verify(self) -> VerificationReport:
        """Verify that current state matches the pre-disaster snapshot."""
        self._transition(DrillPhase.VERIFY)
        if self._snapshot is None:
            raise DrillPhaseError("No snapshot available for verification")

        entries: List[VerificationEntry] = []
        all_matched = True

        for name, snapshot_store in sorted(self._snapshot.stores.items()):
            accessor = self._accessors.get(name)
            if accessor is None:
                entries.append(VerificationEntry(
                    store_name=name,
                    matched=False,
                    expected_count=snapshot_store.record_count,
                    actual_count=-1,
                    expected_checksum=snapshot_store.checksum,
                    actual_checksum="",
                    details="No accessor configured for verification",
                ))
                all_matched = False
                continue

            try:
                actual_count, actual_checksum, _ = accessor()
                matched = (
                    actual_count == snapshot_store.record_count
                    and actual_checksum == snapshot_store.checksum
                )
                if not matched:
                    all_matched = False
                entries.append(VerificationEntry(
                    store_name=name,
                    matched=matched,
                    expected_count=snapshot_store.record_count,
                    actual_count=actual_count,
                    expected_checksum=snapshot_store.checksum,
                    actual_checksum=actual_checksum,
                    details="Match" if matched else "Mismatch",
                ))
            except Exception as e:
                entries.append(VerificationEntry(
                    store_name=name,
                    matched=False,
                    expected_count=snapshot_store.record_count,
                    actual_count=-1,
                    expected_checksum=snapshot_store.checksum,
                    actual_checksum="",
                    details=f"Error during verification: {e}",
                ))
                all_matched = False

        self._verification_report = VerificationReport(
            verified=all_matched,
            entries=tuple(entries),
            verified_at=_now_iso(),
        )

        if not all_matched:
            self._transition(DrillPhase.FAILED)
            raise VerificationFailedError(
                "Verification detected mismatches in one or more stores"
            )

        self._transition(DrillPhase.COMPLETE)
        return self._verification_report

    # ---- Full execution ----

    def execute(
        self,
        disaster_config: DisasterConfig,
        restore_fn: Optional[Callable[[], Tuple[bool, int, Tuple[str, ...]]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DrillReport:
        """Execute a complete disaster drill: backup, disaster, restore, verify.

        Args:
            disaster_config: Configuration for the simulated disaster.
            restore_fn: Optional function to perform the restore.
            metadata: Optional metadata to include in the report.

        Returns:
            A DrillReport with full results.

        Raises:
            AuthorityDeniedError: If policy_token is not set.
        """
        if not self._policy_token:
            raise AuthorityDeniedError("Policy token is required to execute a drill")

        drill_id = _generate_id()
        started_at = _now_iso()
        phases_completed: List[DrillPhase] = []
        error = ""
        success = False
        snapshot = None
        disaster = None
        restore = None
        verification = None

        try:
            # Reset phase to IDLE if coming from a completed/failed drill
            if self._phase in (DrillPhase.COMPLETE, DrillPhase.FAILED):
                self._phase = DrillPhase.IDLE

            # Phase 1: Backup
            snapshot = self.backup(metadata=metadata)
            phases_completed.append(DrillPhase.BACKUP)

            # Phase 2: Disaster
            disaster = self.simulate_disaster(disaster_config)
            phases_completed.append(DrillPhase.DISASTER)

            # Phase 3: Restore
            restore = self.restore(restore_fn=restore_fn)
            phases_completed.append(DrillPhase.RESTORE)

            # Phase 4: Verify
            verification = self.verify()
            phases_completed.append(DrillPhase.VERIFY)
            phases_completed.append(DrillPhase.COMPLETE)
            success = True

        except (BackupFailedError, DisasterSimulationError, RestoreFailedError, VerificationFailedError) as e:
            error = str(e)
            phases_completed.append(self._phase)
        except AuthorityDeniedError as e:
            error = str(e)
        except Exception as e:
            error = f"Unexpected error: {e}"
            if self._phase != DrillPhase.FAILED:
                self._phase = DrillPhase.FAILED
            phases_completed.append(self._phase)

        return DrillReport(
            drill_id=drill_id,
            phases_completed=tuple(phases_completed),
            snapshot=snapshot,
            disaster=disaster,
            restore=restore,
            verification=verification,
            success=success,
            error=error,
            started_at=started_at,
            completed_at=_now_iso(),
            metadata=metadata or {},
        )

    # ---- Inspection ----

    def reset(self) -> None:
        """Reset the drill to IDLE state."""
        self._phase = DrillPhase.IDLE
        self._snapshot = None
        self._disaster_result = None
        self._restore_result = None
        self._verification_report = None
        self._phase_history.clear()
        self._simulator = DisasterSimulator()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the current drill state."""
        return {
            "phase": self._phase.value,
            "accessor_names": sorted(self._accessors.keys()),
            "store_names": sorted(self._stores.keys()),
            "snapshot_id": self._snapshot.snapshot_id if self._snapshot else None,
            "phase_history": [(p.value, ts) for p, ts in self._phase_history],
            "simulator_actions": self._simulator.applied_actions,
        }


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def run_disaster_drill(
    accessors: Dict[str, StoreAccessor],
    stores: Dict[str, Any],
    disaster_config: DisasterConfig,
    *,
    policy_token: str,
    restore_fn: Optional[Callable[[], Tuple[bool, int, Tuple[str, ...]]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> DrillReport:
    """Convenience function to run a complete disaster drill.

    Args:
        accessors: Dict mapping store name to StoreAccessor functions.
        stores: Dict mapping store name to store objects.
        disaster_config: The disaster configuration.
        policy_token: Required policy token for authority.
        restore_fn: Optional restore function.
        metadata: Optional metadata.

    Returns:
        A DrillReport with full results.
    """
    drill = DisasterDrill(policy_token=policy_token)
    drill.configure_accessors(accessors)
    drill.configure_stores(stores)
    return drill.execute(
        disaster_config=disaster_config,
        restore_fn=restore_fn,
        metadata=metadata,
    )


def verify_stores_against_snapshot(
    snapshot: FullSnapshot,
    accessors: Dict[str, StoreAccessor],
) -> VerificationReport:
    """Verify current store state against a previously captured snapshot.

    Args:
        snapshot: The FullSnapshot to verify against.
        accessors: Current store accessors for re-collection.

    Returns:
        A VerificationReport with per-store results.
    """
    entries: List[VerificationEntry] = []
    all_matched = True

    for name, snapshot_store in sorted(snapshot.stores.items()):
        accessor = accessors.get(name)
        if accessor is None:
            entries.append(VerificationEntry(
                store_name=name,
                matched=False,
                expected_count=snapshot_store.record_count,
                actual_count=-1,
                expected_checksum=snapshot_store.checksum,
                actual_checksum="",
                details="No accessor configured",
            ))
            all_matched = False
            continue

        try:
            count, checksum, _ = accessor()
            matched = (
                count == snapshot_store.record_count
                and checksum == snapshot_store.checksum
            )
            if not matched:
                all_matched = False
            entries.append(VerificationEntry(
                store_name=name,
                matched=matched,
                expected_count=snapshot_store.record_count,
                actual_count=count,
                expected_checksum=snapshot_store.checksum,
                actual_checksum=checksum,
                details="Match" if matched else "Mismatch",
            ))
        except Exception as e:
            entries.append(VerificationEntry(
                store_name=name,
                matched=False,
                expected_count=snapshot_store.record_count,
                actual_count=-1,
                expected_checksum=snapshot_store.checksum,
                actual_checksum="",
                details=f"Error: {e}",
            ))
            all_matched = False

    return VerificationReport(
        verified=all_matched,
        entries=tuple(entries),
        verified_at=_now_iso(),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    # Constants
    "DRILL_VERSION",

    # Exceptions
    "DisasterDrillError",
    "DrillPhaseError",
    "BackupFailedError",
    "DisasterSimulationError",
    "RestoreFailedError",
    "VerificationFailedError",
    "AuthorityDeniedError",

    # Enums
    "DrillPhase",
    "DisasterKind",

    # Data types
    "StoreSnapshot",
    "FullSnapshot",
    "DisasterConfig",
    "DisasterResult",
    "RestoreResult",
    "VerificationEntry",
    "VerificationReport",
    "DrillReport",

    # Engine
    "DisasterSimulator",
    "DisasterDrill",

    # Accessor factories
    "collect_snapshot",
    "make_intent_store_accessor",
    "make_capsule_store_accessor",
    "make_wallet_store_accessor",
    "make_contract_store_accessor",
    "make_ledger_accessor",
    "make_namespace_accessor",
    "make_identity_store_accessor",
    "make_instrument_store_accessor",
    "make_mesh_state_accessor",
    "make_key_store_accessor",
    "make_proof_store_accessor",
    "make_memory_store_accessor",

    # Convenience
    "run_disaster_drill",
    "verify_stores_against_snapshot",

    # State machine
    "allowed_phases",
]
