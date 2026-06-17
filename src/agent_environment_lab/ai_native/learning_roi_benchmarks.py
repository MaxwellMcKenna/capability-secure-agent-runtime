"""
Learning ROI benchmarks: measure whether memory, routing, and instrument evolution
improve future outcomes after costs and failures.

Provides LearningROIBenchmark, LearningDomain, LearningROIResult, and helpers
that compute return-on-investment from causal ledger events.  State transitions
are explicit and serializable for later inspection, replay, or verification.

Market / authority / side-effect aware: when evaluating profitable learning,
optional policy/capability/proof inputs are required and checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from .causal_ledger import CausalEvent, CausalLedger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


class LearningDomain(str, Enum):
    MEMORY = "memory"
    ROUTING = "routing"
    INSTRUMENT_EVOLUTION = "instrument_evolution"


# Default event type filters per domain.
_DEFAULT_INVESTMENT_TYPES: Dict[LearningDomain, FrozenSet[str]] = {
    LearningDomain.MEMORY: frozenset({
        "causal_memory_mine",
        "memory_write",
        "memory_query_plan",
    }),
    LearningDomain.ROUTING: frozenset({
        "route_decision",
        "route_request",
    }),
    LearningDomain.INSTRUMENT_EVOLUTION: frozenset({
        "evolution_run",
        "instrument_rollback",
        "instrument_variant_evaluated",
    }),
}

_DEFAULT_OUTCOME_TYPES: Dict[LearningDomain, FrozenSet[str]] = {
    LearningDomain.MEMORY: frozenset({
        "instrument_run",
        "contract_completed",
    }),
    LearningDomain.ROUTING: frozenset({
        "route_resolved",
        "contract_completed",
    }),
    LearningDomain.INSTRUMENT_EVOLUTION: frozenset({
        "instrument_run",
    }),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LearningROIError(Exception):
    """Base for learning ROI benchmark errors."""


class PolicyDeniedError(LearningROIError):
    """Raised when a required policy check fails."""


class InsufficientAuthorityError(LearningROIError):
    """Raised when authority proof is missing but required."""


class InvalidDomainError(LearningROIError):
    """Raised for an unknown learning domain."""


# ---------------------------------------------------------------------------
# Default benefit / cost extractors
# ---------------------------------------------------------------------------


def default_cost_fn(event: CausalEvent) -> float:
    """Extract cost from event evidence or metadata; defaults to 1.0."""
    # Try evidence first
    evidence = getattr(event, "evidence", {})
    if isinstance(evidence, dict):
        cost = evidence.get("cost")
        if isinstance(cost, (int, float)):
            return float(cost)
    # Fall back to metadata
    metadata = getattr(event, "metadata", {})
    if isinstance(metadata, dict):
        cost = metadata.get("cost")
        if isinstance(cost, (int, float)):
            return float(cost)
    return 1.0


def default_benefit_fn(event: CausalEvent) -> float:
    """Derive benefit from event.passed field; True -> 1.0, False -> 0.0."""
    passed = getattr(event, "passed", None)
    if passed is True:
        return 1.0
    if passed is False:
        return 0.0
    # Unknown outcome: treat as neutral (0.5) or zero? We'll use 0.0 to be conservative.
    return 0.0


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class LearningROIResult:
    """A single ROI computation for one learning domain."""
    domain: str
    total_investment_cost: float = 0.0
    total_outcome_benefit: float = 0.0
    investment_count: int = 0
    outcome_count: int = 0
    roi: float = 0.0  # (benefit - cost) / cost if cost > 0 else 0
    computed_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.computed_at:
            self.computed_at = _now_iso()
        if self.total_investment_cost > 0:
            self.roi = (
                self.total_outcome_benefit - self.total_investment_cost
            ) / self.total_investment_cost
        else:
            self.roi = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "total_investment_cost": self.total_investment_cost,
            "total_outcome_benefit": self.total_outcome_benefit,
            "investment_count": self.investment_count,
            "outcome_count": self.outcome_count,
            "roi": self.roi,
            "computed_at": self.computed_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LearningROIResult:
        return cls(
            domain=data.get("domain", ""),
            total_investment_cost=float(data.get("total_investment_cost", 0.0)),
            total_outcome_benefit=float(data.get("total_outcome_benefit", 0.0)),
            investment_count=int(data.get("investment_count", 0)),
            outcome_count=int(data.get("outcome_count", 0)),
            roi=float(data.get("roi", 0.0)),
            computed_at=data.get("computed_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Benchmark engine
# ---------------------------------------------------------------------------


class LearningROIBenchmark:
    """
    Compute return-on-investment for learning domains from a causal ledger.

    Optional policy checks can be attached to gate authority-heavy computations.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        *,
        cost_fn: Optional[Callable[[CausalEvent], float]] = None,
        benefit_fn: Optional[Callable[[CausalEvent], float]] = None,
    ) -> None:
        self._ledger = ledger
        self._cost_fn = cost_fn or default_cost_fn
        self._benefit_fn = benefit_fn or default_benefit_fn
        self._policy_checks: List[Callable[[str, Dict[str, Any]], None]] = []

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------

    def add_policy_check(
        self, check: Callable[[str, Dict[str, Any]], None]
    ) -> None:
        """Register a policy check called before every compute_roi.

        The callable receives the domain name and the metadata dict and
        must raise PolicyDeniedError or InsufficientAuthorityError if
        the request is not allowed.
        """
        self._policy_checks.append(check)

    def clear_policy_checks(self) -> None:
        self._policy_checks.clear()

    def _run_policy_checks(
        self, domain: str, metadata: Dict[str, Any]
    ) -> None:
        for check in self._policy_checks:
            check(domain, metadata)

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute_roi(
        self,
        domain: str,
        *,
        start_timestamp: Optional[str] = None,
        end_timestamp: Optional[str] = None,
        investment_event_types: Optional[FrozenSet[str]] = None,
        outcome_event_types: Optional[FrozenSet[str]] = None,
        require_authority_proof: Optional[str] = None,
        require_capability_proof: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LearningROIResult:
        """Compute ROI for a learning domain over a time window.

        Parameters
        ----------
        domain: 'memory', 'routing', or 'instrument_evolution'
        start_timestamp: ISO-8601 lower bound (inclusive)
        end_timestamp:   ISO-8601 upper bound (inclusive)
        investment_event_types: explicit set of event types counted as learning costs.
                                Defaults to domain-specific set.
        outcome_event_types: explicit set of event types counted as benefits.
                             Defaults to domain-specific set.
        require_authority_proof: if supplied, must be a non-empty string proving authority.
        require_capability_proof: if supplied, must be a non-empty string proving capability.
        metadata: optional metadata stored on the result.

        Returns
        -------
        LearningROIResult describing cost, benefit, and ROI.

        Raises
        ------
        InvalidDomainError     if domain is unknown.
        PolicyDeniedError      if a registered policy check denies the computation.
        InsufficientAuthorityError if required proofs are missing.
        """
        # Validate domain
        try:
            domain_enum = LearningDomain(domain)
        except ValueError:
            raise InvalidDomainError(
                f"Unknown domain: {domain!r}. Must be one of {[d.value for d in LearningDomain]}"
            )

        meta = metadata or {}
        self._run_policy_checks(domain, meta)

        # Authority / capability checks
        if require_authority_proof is not None and not require_authority_proof:
            raise InsufficientAuthorityError("authority_proof must be non-empty")
        if require_capability_proof is not None and not require_capability_proof:
            raise InsufficientAuthorityError("capability_proof must be non-empty")

        # Determine event type filters
        if investment_event_types is None:
            investment_event_types = _DEFAULT_INVESTMENT_TYPES[domain_enum]
        if outcome_event_types is None:
            outcome_event_types = _DEFAULT_OUTCOME_TYPES[domain_enum]

        # Replay ledger
        events = self._ledger.replay()

        # Filter by time window
        filtered: List[CausalEvent] = []
        for ev in events:
            ts = getattr(ev, "timestamp", "")
            if start_timestamp and ts < start_timestamp:
                continue
            if end_timestamp and ts > end_timestamp:
                continue
            filtered.append(ev)

        # Separate investments and outcomes
        investments: List[CausalEvent] = []
        outcomes: List[CausalEvent] = []
        for ev in filtered:
            et = getattr(ev, "event_type", "")
            if et in investment_event_types:
                investments.append(ev)
            if et in outcome_event_types:
                outcomes.append(ev)

        # For ROI we consider outcomes that occur *after* the first investment
        # (the learning must precede the benefit).  If there are no investments,
        # we still sum all outcomes but treat cost = 0.
        first_investment_ts: Optional[str] = None
        if investments:
            # use earliest investment timestamp
            first_investment_ts = min(
                getattr(ev, "timestamp", "9999") for ev in investments
            )

        # Compute totals
        total_cost = sum(self._cost_fn(ev) for ev in investments)
        total_benefit = 0.0
        for ev in outcomes:
            if first_investment_ts is not None and getattr(
                ev, "timestamp", ""
            ) < first_investment_ts:
                # outcome happened before any learning – exclude from ROI
                continue
            total_benefit += self._benefit_fn(ev)

        return LearningROIResult(
            domain=domain,
            total_investment_cost=total_cost,
            total_outcome_benefit=total_benefit,
            investment_count=len(investments),
            outcome_count=len(outcomes),
            metadata={
                "start_timestamp": start_timestamp or "",
                "end_timestamp": end_timestamp or "",
                "investment_event_types": sorted(investment_event_types),
                "outcome_event_types": sorted(outcome_event_types),
                "first_investment_ts": first_investment_ts or "",
                **meta,
            },
        )

    def benchmark_all(
        self,
        *,
        start_timestamp: Optional[str] = None,
        end_timestamp: Optional[str] = None,
        require_authority_proof: Optional[str] = None,
        require_capability_proof: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, LearningROIResult]:
        """Compute ROI for all three standard domains at once."""
        results: Dict[str, LearningROIResult] = {}
        for domain in LearningDomain:
            results[domain.value] = self.compute_roi(
                domain.value,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                require_authority_proof=require_authority_proof,
                require_capability_proof=require_capability_proof,
                metadata=metadata,
            )
        return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


__all__ = [
    "LearningDomain",
    "LearningROIResult",
    "LearningROIBenchmark",
    "default_cost_fn",
    "default_benefit_fn",
    "LearningROIError",
    "PolicyDeniedError",
    "InsufficientAuthorityError",
    "InvalidDomainError",
]
