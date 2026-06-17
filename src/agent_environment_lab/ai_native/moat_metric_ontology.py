"""
Moat metric ontology for the AI-native substrate.

Defines typed metric definitions and computation functions for:
- verified work
- protocol coverage
- conformance
- reputation
- deployment depth
- work packs
- verifier diversity
- switching cost

Every metric computation requires an explicit capability grant, and
state transitions are modeled explicitly for later inspection, replay,
or verification.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.peer_discovery import AgentCard, PeerRegistry
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.schema_conformance import run_schema_conformance


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MoatMetricError(Exception):
    """Base exception for moat metric errors."""


class AuthorityDeniedError(MoatMetricError):
    """Raised when authority is denied for a metric computation."""


class ComputationError(MoatMetricError):
    """Raised when a state transition or computation is invalid."""


# ---------------------------------------------------------------------------
# Metric computation state machine
# ---------------------------------------------------------------------------


class MetricComputationState(Enum):
    IDLE = "idle"
    IN_PROGRESS = "in_progress"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DENIED = "denied"


VALID_COMPUTATION_TRANSITIONS = {
    MetricComputationState.IDLE: {
        MetricComputationState.IN_PROGRESS,
        MetricComputationState.DENIED,
    },
    MetricComputationState.IN_PROGRESS: {
        MetricComputationState.SUCCEEDED,
        MetricComputationState.FAILED,
        MetricComputationState.DENIED,
    },
    MetricComputationState.SUCCEEDED: set(),
    MetricComputationState.FAILED: set(),
    MetricComputationState.DENIED: set(),
}


@dataclass
class MetricComputation:
    """Explicit state machine for a single metric computation."""

    metric_name: str
    state: MetricComputationState = MetricComputationState.IDLE
    value: Optional[float] = None
    unit: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    computation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(default_factory=lambda: _now_iso())
    updated_at: str = field(default_factory=lambda: _now_iso())

    def transition_to(self, new_state: MetricComputationState) -> None:
        if new_state not in VALID_COMPUTATION_TRANSITIONS.get(self.state, set()):
            raise ComputationError(
                f"Cannot transition from {self.state.value} to {new_state.value} "
                f"for metric {self.metric_name!r}"
            )
        self.state = new_state
        self.updated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["state"] = self.state.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MetricComputation:
        import copy
        d = copy.deepcopy(data)
        d["state"] = MetricComputationState(d["state"])
        return cls(**d)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _check_authority(wallet: CapabilityWallet, grant_id: str, action_kind: str) -> None:
    """Check that the grant authorizes the requested action.  Fails closed on
    any missing grant, denial, or KeyError."""
    grant = wallet.require(grant_id)
    # Minimal action object matching the wallet's authorize_action signature.
    # We use a simple dataclass-like approach.
    class _Action:
        kind: str
        target_id: str
        payload: Dict[str, Any] = {}
    decision = wallet.authorize_action(
        grant_id=grant_id,
        action=_Action(kind=action_kind, target_id="moat_ontology"),
        adapter_name="moat_metric_ontology",
    )
    if not decision.allowed:
        raise AuthorityDeniedError(
            f"Grant {grant_id!r} denied action {action_kind!r}: {decision.reason}"
        )


# ---------------------------------------------------------------------------
# Metric computation functions
# ---------------------------------------------------------------------------


def compute_verified_work(
    ledger: CausalLedger,
    wallet: CapabilityWallet,
    grant_id: str,
) -> MetricComputation:
    """Number of events that passed and have a verifier."""
    comp = MetricComputation(metric_name="verified_work")
    try:
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        _check_authority(wallet, grant_id, "moat_ontology:compute_verified_work")

        events = list(ledger.replay())
        count = sum(1 for e in events if e.passed and e.verifier)
        comp.value = float(count)
        comp.unit = "count"
        comp.metadata = {"total_events": len(events), "passed_verifier_events": count}
        comp.transition_to(MetricComputationState.SUCCEEDED)
    except AuthorityDeniedError:
        comp.error = "Authority denied"
        comp.state = MetricComputationState.DENIED
        comp.updated_at = _now_iso()
    except Exception as e:
        comp.error = str(e)
        comp.transition_to(MetricComputationState.FAILED)
    return comp


def compute_protocol_coverage(
    ledger: CausalLedger,
    wallet: CapabilityWallet,
    grant_id: str,
) -> MetricComputation:
    """Fraction of canonical protocol names observed in event metadata."""
    comp = MetricComputation(metric_name="protocol_coverage")
    try:
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        _check_authority(wallet, grant_id, "moat_ontology:compute_protocol_coverage")

        from agent_environment_lab.ai_native.protocol_envelope import VALID_PROTOCOLS
        events = list(ledger.replay())
        used: Set[str] = set()
        for e in events:
            protocol = e.metadata.get("protocol")
            if protocol and protocol in VALID_PROTOCOLS:
                used.add(protocol)
        coverage = len(used) / len(VALID_PROTOCOLS) if VALID_PROTOCOLS else 0.0
        comp.value = coverage
        comp.unit = "fraction"
        comp.metadata = {
            "protocols_used": sorted(used),
            "total_protocols": len(VALID_PROTOCOLS),
        }
        comp.transition_to(MetricComputationState.SUCCEEDED)
    except AuthorityDeniedError:
        comp.error = "Authority denied"
        comp.state = MetricComputationState.DENIED
        comp.updated_at = _now_iso()
    except Exception as e:
        comp.error = str(e)
        comp.transition_to(MetricComputationState.FAILED)
    return comp


def compute_conformance(
    wallet: CapabilityWallet,
    grant_id: str,
) -> MetricComputation:
    """Fraction of schema kinds that pass conformance validation."""
    comp = MetricComputation(metric_name="conformance")
    try:
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        _check_authority(wallet, grant_id, "moat_ontology:compute_conformance")

        conformance = run_schema_conformance()
        total = conformance["total"]
        passed = conformance["passed"]
        comp.value = passed / total if total > 0 else 0.0
        comp.unit = "fraction"
        comp.metadata = conformance
        comp.transition_to(MetricComputationState.SUCCEEDED)
    except AuthorityDeniedError:
        comp.error = "Authority denied"
        comp.state = MetricComputationState.DENIED
        comp.updated_at = _now_iso()
    except Exception as e:
        comp.error = str(e)
        comp.transition_to(MetricComputationState.FAILED)
    return comp


def compute_reputation(
    reputation_ledger: ReputationLedger,
    wallet: CapabilityWallet,
    grant_id: str,
    agent_ids: Optional[List[str]] = None,
) -> MetricComputation:
    """Average reputation score across a set of agents.  If no agent IDs are
    provided the average is 0.0 (no agents)."""
    comp = MetricComputation(metric_name="reputation")
    try:
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        _check_authority(wallet, grant_id, "moat_ontology:compute_reputation")

        if not agent_ids:
            comp.value = 0.0
            comp.unit = "score"
            comp.metadata = {"agents_considered": 0}
            comp.transition_to(MetricComputationState.SUCCEEDED)
            return comp

        scores = []
        for aid in agent_ids:
            scores.append(reputation_ledger.score(aid))
        avg = sum(scores) / len(scores) if scores else 0.0
        comp.value = avg
        comp.unit = "score"
        comp.metadata = {"agents_considered": len(scores), "agent_ids": agent_ids}
        comp.transition_to(MetricComputationState.SUCCEEDED)
    except AuthorityDeniedError:
        comp.error = "Authority denied"
        comp.state = MetricComputationState.DENIED
        comp.updated_at = _now_iso()
    except Exception as e:
        comp.error = str(e)
        comp.transition_to(MetricComputationState.FAILED)
    return comp


def compute_deployment_depth(
    peer_registry: PeerRegistry,
    wallet: CapabilityWallet,
    grant_id: str,
) -> MetricComputation:
    """Number of registered peers (deployment breadth)."""
    comp = MetricComputation(metric_name="deployment_depth")
    try:
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        _check_authority(wallet, grant_id, "moat_ontology:compute_deployment_depth")

        cards = peer_registry.list_cards()
        depth = len(cards)
        comp.value = float(depth)
        comp.unit = "count"
        comp.metadata = {"peer_count": depth}
        comp.transition_to(MetricComputationState.SUCCEEDED)
    except AuthorityDeniedError:
        comp.error = "Authority denied"
        comp.state = MetricComputationState.DENIED
        comp.updated_at = _now_iso()
    except Exception as e:
        comp.error = str(e)
        comp.transition_to(MetricComputationState.FAILED)
    return comp


def compute_work_packs(
    ledger: CausalLedger,
    wallet: CapabilityWallet,
    grant_id: str,
) -> MetricComputation:
    """Count of events that carry a work_pack_id in metadata (proxy for
    work pack completions)."""
    comp = MetricComputation(metric_name="work_packs")
    try:
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        _check_authority(wallet, grant_id, "moat_ontology:compute_work_packs")

        events = list(ledger.replay())
        pack_events = [e for e in events if "work_pack_id" in e.metadata]
        comp.value = float(len(pack_events))
        comp.unit = "count"
        comp.metadata = {"work_pack_event_count": len(pack_events)}
        comp.transition_to(MetricComputationState.SUCCEEDED)
    except AuthorityDeniedError:
        comp.error = "Authority denied"
        comp.state = MetricComputationState.DENIED
        comp.updated_at = _now_iso()
    except Exception as e:
        comp.error = str(e)
        comp.transition_to(MetricComputationState.FAILED)
    return comp


def compute_verifier_diversity(
    ledger: CausalLedger,
    wallet: CapabilityWallet,
    grant_id: str,
) -> MetricComputation:
    """Number of distinct verifier identifiers observed in the causal event stream."""
    comp = MetricComputation(metric_name="verifier_diversity")
    try:
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        _check_authority(wallet, grant_id, "moat_ontology:compute_verifier_diversity")

        events = list(ledger.replay())
        verifiers = set()
        for e in events:
            if e.verifier:
                verifiers.add(e.verifier)
        comp.value = float(len(verifiers))
        comp.unit = "count"
        comp.metadata = {"distinct_verifiers": sorted(verifiers), "total_events": len(events)}
        comp.transition_to(MetricComputationState.SUCCEEDED)
    except AuthorityDeniedError:
        comp.error = "Authority denied"
        comp.state = MetricComputationState.DENIED
        comp.updated_at = _now_iso()
    except Exception as e:
        comp.error = str(e)
        comp.transition_to(MetricComputationState.FAILED)
    return comp


def compute_switching_cost(
    peer_registry: PeerRegistry,
    wallet: CapabilityWallet,
    grant_id: str,
) -> MetricComputation:
    """Normalised switching cost modelled as average capabilities per agent
    divided by a reference maximum (10)."""
    comp = MetricComputation(metric_name="switching_cost")
    try:
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        _check_authority(wallet, grant_id, "moat_ontology:compute_switching_cost")

        cards = peer_registry.list_cards()
        if not cards:
            comp.value = 0.0
            comp.unit = "cost_ratio"
            comp.metadata = {"agent_count": 0}
            comp.transition_to(MetricComputationState.SUCCEEDED)
            return comp

        total_caps = sum(len(card.capabilities) for card in cards)
        avg_caps = total_caps / len(cards)
        # Reference max is 10 capabilities, capped at 1.0
        switching = min(avg_caps / 10.0, 1.0)
        comp.value = switching
        comp.unit = "cost_ratio"
        comp.metadata = {
            "agent_count": len(cards),
            "average_capabilities": avg_caps,
            "reference_max": 10,
        }
        comp.transition_to(MetricComputationState.SUCCEEDED)
    except AuthorityDeniedError:
        comp.error = "Authority denied"
        comp.state = MetricComputationState.DENIED
        comp.updated_at = _now_iso()
    except Exception as e:
        comp.error = str(e)
        comp.transition_to(MetricComputationState.FAILED)
    return comp


# ---------------------------------------------------------------------------
# Aggregation helper
# ---------------------------------------------------------------------------


class MoatMetricOntology:
    """Convenience class that holds injected dependencies and provides
    simplified entry points for each moat metric."""

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        reputation_ledger: Optional[ReputationLedger] = None,
        peer_registry: Optional[PeerRegistry] = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._reputation_ledger = reputation_ledger
        self._peer_registry = peer_registry

    def verified_work(self, grant_id: str) -> MetricComputation:
        return compute_verified_work(self._ledger, self._wallet, grant_id)

    def protocol_coverage(self, grant_id: str) -> MetricComputation:
        return compute_protocol_coverage(self._ledger, self._wallet, grant_id)

    def conformance(self, grant_id: str) -> MetricComputation:
        return compute_conformance(self._wallet, grant_id)

    def reputation(self, grant_id: str, agent_ids: Optional[List[str]] = None) -> MetricComputation:
        if self._reputation_ledger is None:
            raise ValueError("ReputationLedger not provided")
        return compute_reputation(self._reputation_ledger, self._wallet, grant_id, agent_ids)

    def deployment_depth(self, grant_id: str) -> MetricComputation:
        if self._peer_registry is None:
            raise ValueError("PeerRegistry not provided")
        return compute_deployment_depth(self._peer_registry, self._wallet, grant_id)

    def work_packs(self, grant_id: str) -> MetricComputation:
        return compute_work_packs(self._ledger, self._wallet, grant_id)

    def verifier_diversity(self, grant_id: str) -> MetricComputation:
        return compute_verifier_diversity(self._ledger, self._wallet, grant_id)

    def switching_cost(self, grant_id: str) -> MetricComputation:
        if self._peer_registry is None:
            raise ValueError("PeerRegistry not provided")
        return compute_switching_cost(self._peer_registry, self._wallet, grant_id)
