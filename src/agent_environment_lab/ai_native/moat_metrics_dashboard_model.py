"""
Moat metrics dashboard model for the AI-native substrate.

Tracks conformance count, verified history, reputation graph density,
protocol coverage, deployment depth, and ecosystem readiness.

Exposes a narrow compute interface with explicit authority/capability inputs
for any operation that accesses event history, reputation graph, or peer data.
State transitions (dashboard snapshots) are recorded in the causal ledger for
later inspection, replay, or verification.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.protocol_envelope import VALID_PROTOCOLS
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.schema_conformance import run_schema_conformance


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DashboardError(Exception):
    """Base exception for dashboard errors."""


class AuthorityDeniedError(DashboardError):
    """Raised when the required authority grant is missing or invalid."""


# ---------------------------------------------------------------------------
# Action stub for authority check
# ---------------------------------------------------------------------------


@dataclass
class Action:
    kind: str
    target_id: str


# ---------------------------------------------------------------------------
# Dashboard metrics dataclass
# ---------------------------------------------------------------------------


@dataclass
class MoatMetrics:
    """Snapshot of moat metrics computed at a point in time."""
    metric_id: str = ""
    conformance_count: int = 0
    verified_history_count: int = 0
    reputation_graph_density: float = 0.0
    protocol_coverage: Dict[str, bool] = field(default_factory=dict)
    deployment_depth: int = 0
    ecosystem_readiness: float = 0.0
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.metric_id:
            self.metric_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MoatMetrics:
        return cls(
            metric_id=data.get("metric_id", ""),
            conformance_count=int(data.get("conformance_count", 0)),
            verified_history_count=int(data.get("verified_history_count", 0)),
            reputation_graph_density=float(data.get("reputation_graph_density", 0.0)),
            protocol_coverage=data.get("protocol_coverage", {}),
            deployment_depth=int(data.get("deployment_depth", 0)),
            ecosystem_readiness=float(data.get("ecosystem_readiness", 0.0)),
            created_at=data.get("created_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    import uuid
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Dashboard model
# ---------------------------------------------------------------------------


class MoatMetricsDashboard:
    """
    Computes moat metrics from live AI-native subsystems.

    Requires an explicit capability grant (action ``moat_metrics:compute``)
    because the computation reads reputation, event history, and peer data.
    All computed metrics are recorded as a causal event for traceability.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        reputation_graph: ReputationGraph,
        peer_registry: PeerRegistry,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._reputation_graph = reputation_graph
        self._peer_registry = peer_registry

    def compute(self, grant_id: str) -> MoatMetrics:
        """
        Compute the current moat metrics.

        Args:
            grant_id: Active grant ID that must authorise ``moat_metrics:compute``.

        Returns:
            A MoatMetrics snapshot.

        Raises:
            AuthorityDeniedError: If the grant does not authorize the compute action.
        """
        self._require_authority(grant_id, "moat_metrics:compute", "dashboard")

        # 1. Conformance – passed schema conformance checks
        conformance = run_schema_conformance()
        conformance_count = conformance["passed"]  # deterministic

        # 2. Verified history – events with a verifier that passed
        events = list(self._ledger.replay())
        verified_history_count = sum(
            1 for e in events if e.passed and e.verifier
        )

        # 3. Reputation graph density
        density = self._compute_graph_density()

        # 4. Protocol coverage – protocols represented in event metadata
        protocol_coverage = self._compute_protocol_coverage(events)

        # 5. Deployment depth – number of registered peers
        deployment_depth = len(self._peer_registry.list_cards())

        # 6. Ecosystem readiness (weighted composite)
        conformance_ratio = conformance_count / max(conformance.get("total", 1), 1)
        protocol_ratio = sum(1 for v in protocol_coverage.values() if v) / max(len(VALID_PROTOCOLS), 1)
        history_norm = min(verified_history_count / 100.0, 1.0)
        depth_norm = min(deployment_depth / 10.0, 1.0)
        ecosystem_readiness = (
            0.2 * conformance_ratio
            + 0.2 * history_norm
            + 0.2 * density
            + 0.2 * protocol_ratio
            + 0.2 * depth_norm
        )

        metrics = MoatMetrics(
            conformance_count=conformance_count,
            verified_history_count=verified_history_count,
            reputation_graph_density=density,
            protocol_coverage=protocol_coverage,
            deployment_depth=deployment_depth,
            ecosystem_readiness=ecosystem_readiness,
        )

        # Record the snapshot as a causal event
        self._ledger.append(
            event_type="moat_metrics.dashboard_computed",
            actor_id="dashboard",
            intent_id="",
            object_ref=f"ai://metrics/{metrics.metric_id}",
            authority_ref=grant_id,
            evidence=metrics.to_dict(),
            before_state={},
            after_state={"computed": True},
            verifier="moat_metrics_dashboard",
            passed=True,
            metadata={"grant_id": grant_id},
        )

        return metrics

    def _compute_graph_density(self) -> float:
        """Compute directed graph density from the reputation graph."""
        nodes = self._reputation_graph.list_nodes()
        n = len(nodes)
        if n <= 1:
            return 0.0
        edges = self._reputation_graph.get_edges()
        e = len(edges)
        max_edges = n * (n - 1)  # directed, no self-loops
        return e / max_edges

    def _compute_protocol_coverage(self, events: List[CausalEvent]) -> Dict[str, bool]:
        """Check which canonical protocols appear in event metadata."""
        used: Set[str] = set()
        for event in events:
            protocol = event.metadata.get("protocol")
            if protocol and protocol in VALID_PROTOCOLS:
                used.add(protocol)
        return {proto: proto in used for proto in sorted(VALID_PROTOCOLS)}

    def _require_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        """Verify that the grant allows the requested action."""
        try:
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=Action(kind=action_kind, target_id=target),
                adapter_name="moat_metrics_dashboard",
            )
            if not decision.allowed:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} denied action {action_kind!r}: {decision.reason}"
                )
        except KeyError:
            raise AuthorityDeniedError(f"Grant {grant_id!r} not found")

    def close(self) -> None:
        """Release resources (no-op – ownership lies with the caller)."""
        pass
