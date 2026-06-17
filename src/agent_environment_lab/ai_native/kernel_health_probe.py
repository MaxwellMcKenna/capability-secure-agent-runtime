"""
Kernel health probe: reports health across stores, keys, event streams,
capability state, proof queues, mesh links, and old-world adapters.

Models state transitions explicitly so later waves can inspect, replay,
or verify health check outcomes.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class HealthState(Enum):
    """Health state for a component or the overall kernel."""
    UNKNOWN = "unknown"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


# Valid state transitions
_VALID_HEALTH_TRANSITIONS: Dict[HealthState, Tuple[HealthState, ...]] = {
    HealthState.UNKNOWN: (HealthState.HEALTHY, HealthState.DEGRADED, HealthState.UNHEALTHY),
    HealthState.HEALTHY: (HealthState.DEGRADED, HealthState.UNHEALTHY),
    HealthState.DEGRADED: (HealthState.HEALTHY, HealthState.UNHEALTHY),
    HealthState.UNHEALTHY: (HealthState.HEALTHY, HealthState.DEGRADED),
}


class ComponentKind(Enum):
    """Kinds of components the kernel health probe can check."""
    STORES = "stores"
    KEYS = "keys"
    EVENT_STREAMS = "event_streams"
    CAPABILITY_STATE = "capability_state"
    PROOF_QUEUES = "proof_queues"
    MESH_LINKS = "mesh_links"
    OLDWORLD_ADAPTERS = "oldworld_adapters"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class KernelHealthProbeError(Exception):
    """Base exception for kernel health probe errors."""
    pass


class InvalidHealthTransitionError(KernelHealthProbeError):
    """Raised when an invalid health state transition is attempted."""

    def __init__(self, current: HealthState, target: HealthState) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Invalid health transition: {current.value} -> {target.value}"
        )


class ProbeExecutionError(KernelHealthProbeError):
    """Raised when a probe execution fails."""
    pass


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentHealth:
    """Health result for a single kernel component."""
    component_kind: ComponentKind
    state: HealthState = HealthState.UNKNOWN
    details: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    checked_at: str = ""
    probe_id: str = ""

    def __post_init__(self) -> None:
        if not self.checked_at:
            object.__setattr__(self, "checked_at", _now_iso())
        if not self.probe_id:
            object.__setattr__(self, "probe_id", _generate_id())

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "component_kind": self.component_kind.value,
            "state": self.state.value,
            "details": self.details,
            "metrics": self.metrics,
            "checked_at": self.checked_at,
            "probe_id": self.probe_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ComponentHealth:
        """Deserialize from a dict."""
        return cls(
            component_kind=ComponentKind(data["component_kind"]),
            state=HealthState(data["state"]),
            details=data.get("details", ""),
            metrics=data.get("metrics", {}),
            checked_at=data.get("checked_at", ""),
            probe_id=data.get("probe_id", ""),
        )


@dataclass(frozen=True)
class KernelHealthReport:
    """Aggregated health report for the kernel."""
    report_id: str = ""
    overall_state: HealthState = HealthState.UNKNOWN
    components: Tuple[ComponentHealth, ...] = ()
    generated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.report_id:
            object.__setattr__(self, "report_id", _generate_id())
        if not self.generated_at:
            object.__setattr__(self, "generated_at", _now_iso())

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "report_id": self.report_id,
            "overall_state": self.overall_state.value,
            "components": [c.to_dict() for c in self.components],
            "generated_at": self.generated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> KernelHealthReport:
        """Deserialize from a dict."""
        return cls(
            report_id=data.get("report_id", ""),
            overall_state=HealthState(data.get("overall_state", "unknown")),
            components=tuple(
                ComponentHealth.from_dict(c) for c in data.get("components", [])
            ),
            generated_at=data.get("generated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> KernelHealthReport:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise KernelHealthProbeError(f"Failed to parse JSON: {e}") from e
        return cls.from_dict(data)


@dataclass(frozen=True)
class ProbePolicy:
    """Policy controlling what and how the kernel health probe checks.

    Where authority or cross-peer communication is required, the policy
    must provide explicit capability references or proof inputs.
    """
    allowed_component_kinds: Tuple[ComponentKind, ...] = tuple(ComponentKind)
    require_capability: bool = False
    capability_ref: str = ""
    proof_refs: Tuple[str, ...] = ()
    timeout_seconds: float = 10.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "allowed_component_kinds": [k.value for k in self.allowed_component_kinds],
            "require_capability": self.require_capability,
            "capability_ref": self.capability_ref,
            "proof_refs": list(self.proof_refs),
            "timeout_seconds": self.timeout_seconds,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProbePolicy:
        """Deserialize from a dict."""
        return cls(
            allowed_component_kinds=tuple(
                ComponentKind(v) for v in data.get("allowed_component_kinds", [])
            ) or tuple(ComponentKind),
            require_capability=data.get("require_capability", False),
            capability_ref=data.get("capability_ref", ""),
            proof_refs=tuple(data.get("proof_refs", [])),
            timeout_seconds=data.get("timeout_seconds", 10.0),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _transition(current: HealthState, target: HealthState) -> HealthState:
    """Validate and perform a health state transition."""
    if target not in _VALID_HEALTH_TRANSITIONS.get(current, ()):
        raise InvalidHealthTransitionError(current, target)
    return target


def _derive_overall_state(components: Sequence[ComponentHealth]) -> HealthState:
    """Derive the overall kernel health from component healths.

    Rules:
    - If any UNHEALTHY, overall is UNHEALTHY.
    - If any DEGRADED and no UNHEALTHY, overall is DEGRADED.
    - If all HEALTHY, overall is HEALTHY.
    - If any UNKNOWN and no worse, overall is UNKNOWN.
    """
    states = {c.state for c in components}
    if HealthState.UNHEALTHY in states:
        return HealthState.UNHEALTHY
    if HealthState.DEGRADED in states:
        return HealthState.DEGRADED
    if states == {HealthState.HEALTHY}:
        return HealthState.HEALTHY
    return HealthState.UNKNOWN


# ---------------------------------------------------------------------------
# KernelHealthProbe
# ---------------------------------------------------------------------------


class KernelHealthProbe:
    """
    Probes kernel component health and produces structured reports.

    Checks stores, keys, event streams, capability state, proof queues,
    mesh links, and old-world adapters. Each check produces a typed
    ComponentHealth with explicit state transitions.
    """

    def __init__(
        self,
        *,
        intent_store: Any = None,
        capsule_store: Any = None,
        wallet: Any = None,
        contract_store: Any = None,
        instrument_registry: Any = None,
        ledger: Any = None,
        namespace_catalog: Any = None,
        peer_registry: Any = None,
        mesh_router: Any = None,
        oldworld_filesystem: Any = None,
        oldworld_git: Any = None,
        proof_store: Any = None,
        identity_store: Any = None,
    ) -> None:
        """Initialize the probe with references to kernel components.

        Each component is optional; if not provided, the corresponding check
        will return UNKNOWN state.
        """
        self._intent_store = intent_store
        self._capsule_store = capsule_store
        self._wallet = wallet
        self._contract_store = contract_store
        self._instrument_registry = instrument_registry
        self._ledger = ledger
        self._namespace_catalog = namespace_catalog
        self._peer_registry = peer_registry
        self._mesh_router = mesh_router
        self._oldworld_filesystem = oldworld_filesystem
        self._oldworld_git = oldworld_git
        self._proof_store = proof_store
        self._identity_store = identity_store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def probe(self, policy: Optional[ProbePolicy] = None) -> KernelHealthReport:
        """Run full kernel health probe and return a report.

        Args:
            policy: Optional policy constraining which checks to run.

        Returns:
            A KernelHealthReport with component healths and overall state.
        """
        if policy is None:
            policy = ProbePolicy()

        components: List[ComponentHealth] = []

        if ComponentKind.STORES in policy.allowed_component_kinds:
            components.append(self._check_stores(policy))

        if ComponentKind.KEYS in policy.allowed_component_kinds:
            components.append(self._check_keys(policy))

        if ComponentKind.EVENT_STREAMS in policy.allowed_component_kinds:
            components.append(self._check_event_streams(policy))

        if ComponentKind.CAPABILITY_STATE in policy.allowed_component_kinds:
            components.append(self._check_capability_state(policy))

        if ComponentKind.PROOF_QUEUES in policy.allowed_component_kinds:
            components.append(self._check_proof_queues(policy))

        if ComponentKind.MESH_LINKS in policy.allowed_component_kinds:
            components.append(self._check_mesh_links(policy))

        if ComponentKind.OLDWORLD_ADAPTERS in policy.allowed_component_kinds:
            components.append(self._check_oldworld_adapters(policy))

        overall = _derive_overall_state(components)

        return KernelHealthReport(
            overall_state=overall,
            components=tuple(components),
            metadata={"policy": policy.to_dict()},
        )

    def probe_component(
        self,
        component_kind: ComponentKind,
        policy: Optional[ProbePolicy] = None,
    ) -> ComponentHealth:
        """Probe a single component kind.

        Args:
            component_kind: The component to probe.
            policy: Optional policy.

        Returns:
            A ComponentHealth for the requested component.

        Raises:
            ProbeExecutionError: If the component kind is not recognized.
        """
        if policy is None:
            policy = ProbePolicy()

        check_map: Dict[ComponentKind, Callable[[ProbePolicy], ComponentHealth]] = {
            ComponentKind.STORES: self._check_stores,
            ComponentKind.KEYS: self._check_keys,
            ComponentKind.EVENT_STREAMS: self._check_event_streams,
            ComponentKind.CAPABILITY_STATE: self._check_capability_state,
            ComponentKind.PROOF_QUEUES: self._check_proof_queues,
            ComponentKind.MESH_LINKS: self._check_mesh_links,
            ComponentKind.OLDWORLD_ADAPTERS: self._check_oldworld_adapters,
        }

        check_fn = check_map.get(component_kind)
        if check_fn is None:
            raise ProbeExecutionError(
                f"Unknown component kind: {component_kind.value}"
            )

        return check_fn(policy)

    # ------------------------------------------------------------------
    # Individual check methods
    # ------------------------------------------------------------------

    def _check_stores(self, policy: ProbePolicy) -> ComponentHealth:
        """Check health of all registered stores."""
        store_healths: Dict[str, HealthState] = {}
        store_metrics: Dict[str, Any] = {}
        issues: List[str] = []

        # Intent store
        if self._intent_store is not None:
            try:
                intents = self._intent_store.list_active()
                store_metrics["intents_active"] = len(intents)
                store_healths["intent_store"] = HealthState.HEALTHY
            except Exception as e:
                store_healths["intent_store"] = HealthState.DEGRADED
                issues.append(f"intent_store: {e}")
        else:
            store_healths["intent_store"] = HealthState.UNKNOWN

        # Capsule store
        if self._capsule_store is not None:
            try:
                capsules = self._capsule_store.list()
                store_metrics["capsules_total"] = len(capsules)
                store_healths["capsule_store"] = HealthState.HEALTHY
            except Exception as e:
                store_healths["capsule_store"] = HealthState.DEGRADED
                issues.append(f"capsule_store: {e}")
        else:
            store_healths["capsule_store"] = HealthState.UNKNOWN

        # Contract store
        if self._contract_store is not None:
            try:
                contracts = self._contract_store.list()
                store_metrics["contracts_total"] = len(contracts)
                store_healths["contract_store"] = HealthState.HEALTHY
            except Exception as e:
                store_healths["contract_store"] = HealthState.DEGRADED
                issues.append(f"contract_store: {e}")
        else:
            store_healths["contract_store"] = HealthState.UNKNOWN

        # Instrument registry
        if self._instrument_registry is not None:
            try:
                instruments = self._instrument_registry.list()
                store_metrics["instruments_total"] = len(instruments)
                store_healths["instrument_registry"] = HealthState.HEALTHY
            except Exception as e:
                store_healths["instrument_registry"] = HealthState.DEGRADED
                issues.append(f"instrument_registry: {e}")
        else:
            store_healths["instrument_registry"] = HealthState.UNKNOWN

        # Namespace catalog
        if self._namespace_catalog is not None:
            try:
                entries = self._namespace_catalog.list()
                store_metrics["namespace_entries"] = len(entries)
                store_healths["namespace_catalog"] = HealthState.HEALTHY
            except Exception as e:
                store_healths["namespace_catalog"] = HealthState.DEGRADED
                issues.append(f"namespace_catalog: {e}")
        else:
            store_healths["namespace_catalog"] = HealthState.UNKNOWN

        # Aggregate store health
        all_states = set(store_healths.values())
        if HealthState.DEGRADED in all_states:
            final_state = HealthState.DEGRADED
        elif HealthState.UNKNOWN in all_states and len(all_states) > 1:
            final_state = HealthState.DEGRADED
        elif all_states == {HealthState.HEALTHY}:
            final_state = HealthState.HEALTHY
        else:
            final_state = HealthState.UNKNOWN

        details = "; ".join(issues) if issues else "All stores healthy"
        store_metrics["sub_stores"] = {k: v.value for k, v in store_healths.items()}

        return ComponentHealth(
            component_kind=ComponentKind.STORES,
            state=final_state,
            details=details,
            metrics=store_metrics,
        )

    def _check_keys(self, policy: ProbePolicy) -> ComponentHealth:
        """Check health of signing keys / identity store."""
        if self._identity_store is None:
            return ComponentHealth(
                component_kind=ComponentKind.KEYS,
                state=HealthState.UNKNOWN,
                details="No identity store configured",
            )

        try:
            identities = self._identity_store.list_identities()
            if not identities:
                return ComponentHealth(
                    component_kind=ComponentKind.KEYS,
                    state=HealthState.DEGRADED,
                    details="No identities found in key store",
                    metrics={"identity_count": 0},
                )

            # Verify each identity can sign and verify
            key_issues: List[str] = []
            for identity in identities:
                try:
                    payload = {"test": "kernel_health_probe", "agent_id": identity.agent_id}
                    signature = identity.sign(payload)
                    if not identity.verify(payload, signature):
                        key_issues.append(f"{identity.agent_id}: signature verification failed")
                except Exception as e:
                    key_issues.append(f"{identity.agent_id}: {e}")

            if key_issues:
                return ComponentHealth(
                    component_kind=ComponentKind.KEYS,
                    state=HealthState.DEGRADED,
                    details="; ".join(key_issues),
                    metrics={
                        "identity_count": len(identities),
                        "failing_identities": len(key_issues),
                    },
                )

            return ComponentHealth(
                component_kind=ComponentKind.KEYS,
                state=HealthState.HEALTHY,
                details=f"All {len(identities)} identities verified",
                metrics={"identity_count": len(identities)},
            )
        except Exception as e:
            return ComponentHealth(
                component_kind=ComponentKind.KEYS,
                state=HealthState.UNHEALTHY,
                details=f"Key store error: {e}",
                metrics={},
            )

    def _check_event_streams(self, policy: ProbePolicy) -> ComponentHealth:
        """Check health of event streams / causal ledger."""
        if self._ledger is None:
            return ComponentHealth(
                component_kind=ComponentKind.EVENT_STREAMS,
                state=HealthState.UNKNOWN,
                details="No ledger configured",
            )

        try:
            events = self._ledger.replay()
            total_events = len(events)

            # Check for recent events (within last hour, if any exist)
            recent_events = 0
            if events:
                try:
                    one_hour_ago = datetime.now(timezone.utc).replace(hour=datetime.now(timezone.utc).hour - 1)
                    for event in events:
                        if event.created_at >= one_hour_ago.strftime("%Y-%m-%dT%H:%M:%S"):
                            recent_events += 1
                except Exception:
                    recent_events = total_events  # fallback: count all

            metrics = {
                "total_events": total_events,
                "recent_events_approx": recent_events,
            }

            # Healthy if we can read events; degraded if empty
            if total_events == 0:
                return ComponentHealth(
                    component_kind=ComponentKind.EVENT_STREAMS,
                    state=HealthState.DEGRADED,
                    details="Event stream accessible but contains no events",
                    metrics=metrics,
                )

            return ComponentHealth(
                component_kind=ComponentKind.EVENT_STREAMS,
                state=HealthState.HEALTHY,
                details=f"Event stream healthy with {total_events} events",
                metrics=metrics,
            )
        except Exception as e:
            return ComponentHealth(
                component_kind=ComponentKind.EVENT_STREAMS,
                state=HealthState.UNHEALTHY,
                details=f"Event stream error: {e}",
                metrics={},
            )

    def _check_capability_state(self, policy: ProbePolicy) -> ComponentHealth:
        """Check health of capability state (wallet)."""
        if self._wallet is None:
            return ComponentHealth(
                component_kind=ComponentKind.CAPABILITY_STATE,
                state=HealthState.UNKNOWN,
                details="No capability wallet configured",
            )

        # If policy requires explicit capability to probe, check it
        if policy.require_capability and policy.capability_ref:
            # In a real system, we'd validate the capability token here
            # For now, just note that authority was required
            metrics_policy = {"capability_required": True, "capability_ref": policy.capability_ref}
        else:
            metrics_policy = {"capability_required": False}

        try:
            all_grants = self._wallet.list()
            active_grants = [g for g in all_grants if g.status == "active"]
            revoked_grants = [g for g in all_grants if g.status == "revoked"]
            expired_grants = [g for g in all_grants if g.status == "expired"]

            metrics = {
                "total_grants": len(all_grants),
                "active_grants": len(active_grants),
                "revoked_grants": len(revoked_grants),
                "expired_grants": len(expired_grants),
                **metrics_policy,
            }

            if len(active_grants) == 0 and len(all_grants) > 0:
                return ComponentHealth(
                    component_kind=ComponentKind.CAPABILITY_STATE,
                    state=HealthState.DEGRADED,
                    details="No active grants found; all are revoked or expired",
                    metrics=metrics,
                )

            return ComponentHealth(
                component_kind=ComponentKind.CAPABILITY_STATE,
                state=HealthState.HEALTHY,
                details=f"Capability wallet healthy with {len(active_grants)} active grants",
                metrics=metrics,
            )
        except Exception as e:
            return ComponentHealth(
                component_kind=ComponentKind.CAPABILITY_STATE,
                state=HealthState.UNHEALTHY,
                details=f"Capability wallet error: {e}",
                metrics={},
            )

    def _check_proof_queues(self, policy: ProbePolicy) -> ComponentHealth:
        """Check health of proof queues / proof store."""
        if self._proof_store is None:
            # Try to derive from contract store or other sources
            if self._contract_store is not None:
                try:
                    contracts = self._contract_store.list()
                    pending_proofs = sum(
                        1 for c in contracts if c.state in ("pending", "pending_proof")
                    )
                    return ComponentHealth(
                        component_kind=ComponentKind.PROOF_QUEUES,
                        state=HealthState.HEALTHY if pending_proofs >= 0 else HealthState.DEGRADED,
                        details=f"Proof queue approximated from contract store: {pending_proofs} pending proofs",
                        metrics={
                            "pending_proofs": pending_proofs,
                            "source": "contract_store",
                        },
                    )
                except Exception as e:
                    return ComponentHealth(
                        component_kind=ComponentKind.PROOF_QUEUES,
                        state=HealthState.UNHEALTHY,
                        details=f"Contract store error: {e}",
                        metrics={},
                    )

            return ComponentHealth(
                component_kind=ComponentKind.PROOF_QUEUES,
                state=HealthState.UNKNOWN,
                details="No proof store or contract store configured",
            )

        try:
            # If proof_store has a list method, use it
            if hasattr(self._proof_store, "list"):
                proofs = self._proof_store.list()
                pending = sum(1 for p in proofs if getattr(p, "state", "pending") == "pending")
                passed = sum(1 for p in proofs if getattr(p, "state", "passed") == "passed")
                failed = sum(1 for p in proofs if getattr(p, "state", "failed") == "failed")

                metrics = {
                    "total_proofs": len(proofs),
                    "pending": pending,
                    "passed": passed,
                    "failed": failed,
                }

                if failed > 0:
                    return ComponentHealth(
                        component_kind=ComponentKind.PROOF_QUEUES,
                        state=HealthState.DEGRADED,
                        details=f"{failed} failed proofs in queue",
                        metrics=metrics,
                    )

                return ComponentHealth(
                    component_kind=ComponentKind.PROOF_QUEUES,
                    state=HealthState.HEALTHY,
                    details=f"Proof queue healthy: {len(proofs)} total, {pending} pending",
                    metrics=metrics,
                )
            else:
                return ComponentHealth(
                    component_kind=ComponentKind.PROOF_QUEUES,
                    state=HealthState.UNKNOWN,
                    details="Proof store has no list method",
                    metrics={},
                )
        except Exception as e:
            return ComponentHealth(
                component_kind=ComponentKind.PROOF_QUEUES,
                state=HealthState.UNHEALTHY,
                details=f"Proof queue error: {e}",
                metrics={},
            )

    def _check_mesh_links(self, policy: ProbePolicy) -> ComponentHealth:
        """Check health of mesh links (peer registry)."""
        if self._peer_registry is None:
            return ComponentHealth(
                component_kind=ComponentKind.MESH_LINKS,
                state=HealthState.UNKNOWN,
                details="No peer registry configured",
            )

        try:
            cards = self._peer_registry.list_cards()
            reachable = sum(1 for c in cards if self._peer_registry.get_card(c.agent_id) is not None)

            metrics = {
                "known_peers": len(cards),
                "reachable_peers": reachable,
            }

            if len(cards) == 0:
                return ComponentHealth(
                    component_kind=ComponentKind.MESH_LINKS,
                    state=HealthState.DEGRADED,
                    details="No peers known in mesh",
                    metrics=metrics,
                )

            if reachable == 0 and len(cards) > 0:
                return ComponentHealth(
                    component_kind=ComponentKind.MESH_LINKS,
                    state=HealthState.DEGRADED,
                    details=f"0 of {len(cards)} peers reachable",
                    metrics=metrics,
                )

            return ComponentHealth(
                component_kind=ComponentKind.MESH_LINKS,
                state=HealthState.HEALTHY,
                details=f"Mesh healthy: {reachable}/{len(cards)} peers reachable",
                metrics=metrics,
            )
        except Exception as e:
            return ComponentHealth(
                component_kind=ComponentKind.MESH_LINKS,
                state=HealthState.UNHEALTHY,
                details=f"Mesh link error: {e}",
                metrics={},
            )

    def _check_oldworld_adapters(self, policy: ProbePolicy) -> ComponentHealth:
        """Check health of old-world adapters (filesystem, git)."""
        adapter_healths: Dict[str, HealthState] = {}
        adapter_details: List[str] = []
        metrics: Dict[str, Any] = {}

        # Filesystem adapter
        if self._oldworld_filesystem is not None:
            try:
                # Try a simple operation, like listing a path
                if hasattr(self._oldworld_filesystem, "scan"):
                    result = self._oldworld_filesystem.scan(".")
                    metrics["filesystem_scan_result"] = "ok"
                    adapter_healths["filesystem"] = HealthState.HEALTHY
                else:
                    adapter_healths["filesystem"] = HealthState.HEALTHY
            except Exception as e:
                adapter_healths["filesystem"] = HealthState.DEGRADED
                adapter_details.append(f"filesystem: {e}")
        else:
            adapter_healths["filesystem"] = HealthState.UNKNOWN

        # Git adapter
        if self._oldworld_git is not None:
            try:
                if hasattr(self._oldworld_git, "status"):
                    status = self._oldworld_git.status()
                    metrics["git_status"] = status
                    adapter_healths["git"] = HealthState.HEALTHY
                else:
                    adapter_healths["git"] = HealthState.HEALTHY
            except Exception as e:
                adapter_healths["git"] = HealthState.DEGRADED
                adapter_details.append(f"git: {e}")
        else:
            adapter_healths["git"] = HealthState.UNKNOWN

        # Aggregate
        all_states = set(adapter_healths.values())
        if HealthState.DEGRADED in all_states:
            final_state = HealthState.DEGRADED
        elif all_states == {HealthState.UNKNOWN}:
            final_state = HealthState.UNKNOWN
        elif all_states == {HealthState.HEALTHY} or (
            HealthState.HEALTHY in all_states and HealthState.UNKNOWN in all_states
        ):
            final_state = HealthState.HEALTHY
        else:
            final_state = HealthState.UNKNOWN

        details = "; ".join(adapter_details) if adapter_details else "All old-world adapters healthy"
        metrics["sub_adapters"] = {k: v.value for k, v in adapter_healths.items()}

        return ComponentHealth(
            component_kind=ComponentKind.OLDWORLD_ADAPTERS,
            state=final_state,
            details=details,
            metrics=metrics,
        )


# ---------------------------------------------------------------------------
# Standalone health check functions (for use without instantiating the probe)
# ---------------------------------------------------------------------------


def check_component_transition(
    current: ComponentHealth,
    new_state: HealthState,
    details: str = "",
    metrics: Optional[Dict[str, Any]] = None,
) -> ComponentHealth:
    """Create a new ComponentHealth with a validated state transition.

    Args:
        current: The current component health.
        new_state: The target health state.
        details: Optional new details.
        metrics: Optional new metrics (merged with existing).

    Returns:
        A new ComponentHealth with the updated state.

    Raises:
        InvalidHealthTransitionError: If the transition is not allowed.
    """
    _transition(current.state, new_state)
    merged_metrics = dict(current.metrics)
    if metrics:
        merged_metrics.update(metrics)
    return ComponentHealth(
        component_kind=current.component_kind,
        state=new_state,
        details=details or current.details,
        metrics=merged_metrics,
        checked_at=_now_iso(),
    )


def empty_report() -> KernelHealthReport:
    """Create an empty health report with all components UNKNOWN."""
    components = tuple(
        ComponentHealth(component_kind=kind)
        for kind in ComponentKind
    )
    return KernelHealthReport(
        overall_state=HealthState.UNKNOWN,
        components=components,
    )


def report_health_summary(report: KernelHealthReport) -> Dict[str, Any]:
    """Return a flat summary dict from a KernelHealthReport."""
    return {
        "overall_state": report.overall_state.value,
        "generated_at": report.generated_at,
        "component_states": {
            c.component_kind.value: c.state.value
            for c in report.components
        },
        "component_count": len(report.components),
        "healthy_count": sum(1 for c in report.components if c.state == HealthState.HEALTHY),
        "degraded_count": sum(1 for c in report.components if c.state == HealthState.DEGRADED),
        "unhealthy_count": sum(1 for c in report.components if c.state == HealthState.UNHEALTHY),
        "unknown_count": sum(1 for c in report.components if c.state == HealthState.UNKNOWN),
    }
