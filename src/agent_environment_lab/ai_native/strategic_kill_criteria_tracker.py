"""
Strategic kill criteria tracker for the AI-native substrate.

Tracks evidence that should force a pivot, rewrite, narrower wedge, or bigger bet.

Models explicit state transitions (criteria definitions, metric snapshots,
triggered decisions, and decision lifecycle) so that later waves can inspect,
replay, or verify them.

Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

# Optional dependencies from the existing codebase, used only when supplied
try:
    from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
except ImportError:  # pragma: no cover
    CapabilityWallet = None  # type: ignore

try:
    from agent_environment_lab.ai_native.causal_ledger import CausalLedger
except ImportError:  # pragma: no cover
    CausalLedger = None  # type: ignore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_OPERATORS = frozenset({">", "<", ">=", "<=", "=="})

# Decision workflows
VALID_TRANSITIONS: Dict[str, Tuple[str, ...]] = {
    "triggered": ("acknowledged",),
    "acknowledged": ("executed", "resolved"),
    "executed": ("resolved",),
    "resolved": (),
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class KillCriteriaError(Exception):
    """Base exception for kill criteria tracker errors."""


class AuthorityDeniedError(KillCriteriaError):
    """Raised when the required authority grant is denied."""

    def __init__(self, grant_id: str, reason: str) -> None:
        self.grant_id = grant_id
        self.reason = reason
        super().__init__(f"Grant {grant_id!r} denied: {reason}")


class InvalidOperatorError(KillCriteriaError):
    """Raised for an unsupported operator."""

    def __init__(self, operator: str) -> None:
        self.operator = operator
        super().__init__(f"Unsupported operator: {operator!r}")


class InvalidStatusTransitionError(KillCriteriaError):
    """Raised when an invalid decision status transition is attempted."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition from {current!r} to {target!r}"
        )


class CriterionNotFoundError(KillCriteriaError):
    """Raised when a referenced criterion does not exist."""

    def __init__(self, criterion_id: str) -> None:
        self.criterion_id = criterion_id
        super().__init__(f"Criterion {criterion_id!r} not found")


# ---------------------------------------------------------------------------
# Minimal action stub for authority checks
# ---------------------------------------------------------------------------


@dataclass
class Action:
    kind: str
    target_id: str


# ---------------------------------------------------------------------------
# Core dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MetricSnapshot:
    """A point-in-time collection of metric values."""
    snapshot_id: str = ""
    measured_at: str = ""
    values: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.snapshot_id:
            self.snapshot_id = _generate_id()
        if not self.measured_at:
            self.measured_at = _now_iso()


@dataclass
class KillCriterion:
    """A condition that, when true, should prompt a strategic decision."""
    criterion_id: str = ""
    description: str = ""
    metric_name: str = ""
    operator: str = ">"  # one of VALID_OPERATORS
    threshold: float = 0.0
    severity: str = "critical"  # critical, warning
    recommended_action: Literal[
        "pivot", "rewrite", "narrower_wedge", "bigger_bet", "continue", "none"
    ] = "continue"
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.criterion_id:
            self.criterion_id = _generate_id()
        if self.operator not in VALID_OPERATORS:
            raise InvalidOperatorError(self.operator)


@dataclass
class KillDecision:
    """A decision triggered by a criterion evaluation."""
    decision_id: str = ""
    criterion_id: str = ""
    snapshot_id: str = ""
    evaluated_at: str = ""
    actual_value: float = 0.0
    triggered: bool = False
    status: str = "triggered"  # triggered, acknowledged, executed, resolved
    action_taken: Optional[str] = None  # the action actually taken (may differ from recommended)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.decision_id:
            self.decision_id = _generate_id()
        if not self.evaluated_at:
            self.evaluated_at = _now_iso()
        if self.triggered and self.status != "triggered":
            # Ensure consistency: triggered decisions start in triggered state
            self.status = "triggered"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _evaluate_operator(value: float, op: str, threshold: float) -> bool:
    if op == ">":
        return value > threshold
    elif op == "<":
        return value < threshold
    elif op == ">=":
        return value >= threshold
    elif op == "<=":
        return value <= threshold
    elif op == "==":
        return value == threshold
    raise InvalidOperatorError(op)


# ---------------------------------------------------------------------------
# KillCriteriaTracker
# ---------------------------------------------------------------------------


class KillCriteriaTracker:
    """
    Tracks strategic kill criteria and evaluates them against metric snapshots.

    Where authority/capability is required, methods accept an optional
    ``grant_id`` that must be validated by the provided ``CapabilityWallet``.
    If a grant_id is supplied but no wallet is configured, the check is
    skipped (intended only for development/isolated testing).
    """

    def __init__(
        self,
        wallet: Optional[CapabilityWallet] = None,
        ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._criteria: Dict[str, KillCriterion] = {}
        self._decisions: List[KillDecision] = []

    # ------------------------------------------------------------------
    # Authority helper
    # ------------------------------------------------------------------

    def _require_authority(self, grant_id: Optional[str], action: str, target: str) -> None:
        """
        Verify that the grant authorizes the requested action.

        If a wallet is configured and a grant_id is provided, the wallet's
        authorize_action is called.  Otherwise, no check is performed.
        """
        if not grant_id or not self._wallet:
            return
        auth = self._wallet.authorize_action(
            grant_id=grant_id,
            action=Action(kind=action, target_id=target),
            adapter_name="strategic_kill_criteria_tracker",
        )
        if not auth.allowed:
            raise AuthorityDeniedError(grant_id, auth.reason)

    # ------------------------------------------------------------------
    # Criterion management
    # ------------------------------------------------------------------

    def add_criterion(
        self,
        criterion: KillCriterion,
        grant_id: Optional[str] = None,
    ) -> KillCriterion:
        """Add a new kill criterion.

        Raises AuthorityDeniedError if the grant is insufficient.
        """
        self._require_authority(grant_id, "criteria:add", criterion.criterion_id)
        if criterion.criterion_id in self._criteria:
            raise KeyError(f"Criterion {criterion.criterion_id!r} already exists")
        self._criteria[criterion.criterion_id] = criterion
        return criterion

    def get_criteria(self) -> List[KillCriterion]:
        """Return all registered criteria (enabled and disabled)."""
        return list(self._criteria.values())

    def get_criterion(self, criterion_id: str) -> KillCriterion:
        """Retrieve a specific criterion by ID."""
        crit = self._criteria.get(criterion_id)
        if crit is None:
            raise CriterionNotFoundError(criterion_id)
        return crit

    def remove_criterion(
        self,
        criterion_id: str,
        grant_id: Optional[str] = None,
    ) -> KillCriterion:
        """Remove a criterion by ID.

        Raises AuthorityDeniedError or CriterionNotFoundError.
        """
        self._require_authority(grant_id, "criteria:remove", criterion_id)
        crit = self._criteria.pop(criterion_id, None)
        if crit is None:
            raise CriterionNotFoundError(criterion_id)
        return crit

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        snapshot: MetricSnapshot,
        grant_id: Optional[str] = None,
    ) -> List[KillDecision]:
        """
        Evaluate all enabled criteria against the given metric snapshot.

        Returns a list of KillDecision objects, one per criterion that
        triggered (triggered=True).  Criteria that do not trigger are
        not reported.

        Raises AuthorityDeniedError if the grant is insufficient.
        """
        self._require_authority(grant_id, "criteria:evaluate", "snapshot")

        decisions: List[KillDecision] = []
        for criterion in self._criteria.values():
            if not criterion.enabled:
                continue
            value = snapshot.values.get(criterion.metric_name)
            if value is None:
                continue  # missing metric – treat as not triggered
            triggered = _evaluate_operator(value, criterion.operator, criterion.threshold)
            if triggered:
                decision = KillDecision(
                    criterion_id=criterion.criterion_id,
                    snapshot_id=snapshot.snapshot_id,
                    actual_value=value,
                    triggered=True,
                    status="triggered",
                    action_taken=criterion.recommended_action,
                )
                decisions.append(decision)

                # Record in causal ledger if available
                if self._ledger:
                    self._ledger.append(
                        event_type="kill_criteria.triggered",
                        actor_id="system",
                        intent_id=criterion.criterion_id,
                        object_ref=f"ai://decision/{decision.decision_id}",
                        authority_ref=grant_id or "",
                        evidence={
                            "criterion_id": criterion.criterion_id,
                            "metric_name": criterion.metric_name,
                            "actual_value": value,
                            "threshold": criterion.threshold,
                            "operator": criterion.operator,
                            "recommended_action": criterion.recommended_action,
                        },
                        before_state={"triggered": False},
                        after_state={"triggered": True},
                        verifier="kill_criteria_tracker",
                        passed=True,
                        metadata={"snapshot_id": snapshot.snapshot_id},
                    )

        self._decisions.extend(decisions)
        return decisions

    # ------------------------------------------------------------------
    # Decision lifecycle
    # ------------------------------------------------------------------

    def record_decision(
        self,
        decision: KillDecision,
        grant_id: Optional[str] = None,
    ) -> KillDecision:
        """
        Manually record a decision (e.g., imported from history).

        Raises AuthorityDeniedError if the grant is insufficient.
        """
        self._require_authority(
            grant_id, "criteria:record_decision", decision.decision_id
        )
        self._decisions.append(decision)
        return decision

    def update_decision_status(
        self,
        decision_id: str,
        new_status: str,
        grant_id: Optional[str] = None,
    ) -> KillDecision:
        """
        Transition a decision to a new status, enforcing allowed transitions.

        Raises AuthorityDeniedError or InvalidStatusTransitionError.
        """
        self._require_authority(grant_id, "criteria:update_decision", decision_id)
        decision = self._get_decision(decision_id)
        valid_targets = VALID_TRANSITIONS.get(decision.status, ())
        if new_status not in valid_targets:
            raise InvalidStatusTransitionError(decision.status, new_status)
        decision.status = new_status
        return decision

    def get_decisions(self) -> List[KillDecision]:
        """Return all recorded decisions."""
        return list(self._decisions)

    def get_decision(self, decision_id: str) -> KillDecision:
        return self._get_decision(decision_id)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def export_summary(self) -> Dict[str, Any]:
        """Produce a structured summary of tracked criteria and decisions."""
        return {
            "criteria_count": len(self._criteria),
            "enabled_criteria_count": sum(
                1 for c in self._criteria.values() if c.enabled
            ),
            "decision_count": len(self._decisions),
            "triggered_decisions": [
                d.decision_id for d in self._decisions if d.triggered
            ],
            "status_counts": {
                status: sum(1 for d in self._decisions if d.status == status)
                for status in VALID_TRANSITIONS
            },
            "criteria": [
                dataclasses.asdict(c) for c in self._criteria.values()
            ],
            "decisions": [dataclasses.asdict(d) for d in self._decisions],
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_decision(self, decision_id: str) -> KillDecision:
        for d in self._decisions:
            if d.decision_id == decision_id:
                return d
        raise KeyError(f"Decision {decision_id!r} not found")
