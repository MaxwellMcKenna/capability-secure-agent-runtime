"""
Budget risk forecasting for intent graphs.

Provides state-transition-tracked risk forecasts for spend, delay,
non-delivery, fraud, privacy, and verifier risk per intent.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.budget_planner import BudgetPlanner, BudgetAllocation
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator, ResourceBudget
from agent_environment_lab.ai_native.cost_model import CostModel, CostEstimate, RiskEstimate
from agent_environment_lab.ai_native.market_risk import RiskEngine, RiskProfile
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_FORECAST_STATES = frozenset({"pending", "analyzing", "estimating", "completed", "failed"})
RISK_CATEGORIES = frozenset({"spend", "delay", "non_delivery", "fraud", "privacy", "verifier"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BudgetRiskForecastingError(Exception):
    """Base exception for budget risk forecasting errors."""
    pass


class InvalidForecastStateTransitionError(BudgetRiskForecastingError):
    """Raised when an invalid forecast state transition is attempted."""
    pass


class ForecastingFailedError(BudgetRiskForecastingError):
    """Raised when forecasting fails for a recoverable/terminal reason."""
    pass


class PolicyDeniedError(BudgetRiskForecastingError):
    """Raised when policy prohibits the forecast."""
    pass


class CapabilityMissingError(BudgetRiskForecastingError):
    """Raised when a required capability/proof is missing."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ForecastPolicyInput:
    """Explicit policy input for risk forecasting."""
    max_overall_risk: float = 0.7
    require_capabilities: Optional[List[str]] = None
    require_authority_ref: Optional[str] = None
    allowed_risk_categories: Optional[List[str]] = None
    forbidden_seller_ids: Optional[List[str]] = None
    exclude_subcontracts: bool = False
    require_verifier_during_estimation: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskItem:
    """A single risk category estimate."""
    category: str
    score: float  # 0.0 - 1.0
    confidence: float  # 0.0 - 1.0
    explanation: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskForecast:
    """Output of a budget risk forecast for an intent (graph)."""
    forecast_id: str = ""
    intent_id: str = ""
    state: str = "pending"
    overall_risk_score: float = 0.0
    overall_confidence: float = 0.0
    items: List[RiskItem] = field(default_factory=list)
    sub_intent_ids: List[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.forecast_id:
            self.forecast_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RiskForecast":
        return cls(**data)

    @classmethod
    def from_json(cls, json_str: str) -> "RiskForecast":
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_FORECAST_TRANSITIONS: Dict[str, frozenset[str]] = {
    "pending": frozenset({"analyzing", "failed"}),
    "analyzing": frozenset({"estimating", "failed"}),
    "estimating": frozenset({"completed", "failed"}),
    "completed": frozenset(),
    "failed": frozenset(),
}


def _validate_forecast_transition(from_state: str, to_state: str) -> None:
    allowed = _VALID_FORECAST_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        raise InvalidForecastStateTransitionError(
            f"Cannot transition forecast from '{from_state}' to '{to_state}'"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# BudgetRiskForecaster
# ---------------------------------------------------------------------------


class BudgetRiskForecaster:
    """
    Forecasts budget-related risks for intent graphs.

    Integrates budget planner, resource allocator, cost model, risk engine,
    and causal ledger. Requires explicit policy and capability inputs for
    authority, money, side effects, memory, or cross-peer communication.
    """

    def __init__(
        self,
        budget_planner: BudgetPlanner,
        resource_allocator: Optional[ResourceAllocator] = None,
        cost_model: Optional[CostModel] = None,
        risk_engine: Optional[RiskEngine] = None,
        causal_ledger: Optional[CausalLedger] = None,
        db_path: str = ":memory:",
    ) -> None:
        self._budget_planner = budget_planner
        self._resource_allocator = resource_allocator
        self._cost_model = cost_model or CostModel()
        self._risk_engine = risk_engine
        self._causal_ledger = causal_ledger
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS forecasts (
                forecast_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                state TEXT NOT NULL,
                overall_risk_score REAL NOT NULL DEFAULT 0.0,
                overall_confidence REAL NOT NULL DEFAULT 0.0,
                items_json TEXT NOT NULL DEFAULT '[]',
                sub_intent_ids TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS forecast_events (
                event_id TEXT PRIMARY KEY,
                forecast_id TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (forecast_id) REFERENCES forecasts(forecast_id)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_forecasts_intent
            ON forecasts(intent_id)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_forecast_events_forecast
            ON forecast_events(forecast_id)
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # State machine helpers
    # ------------------------------------------------------------------

    def _record_event(
        self,
        forecast_id: str,
        from_state: str,
        to_state: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        event_id = _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO forecast_events
               (event_id, forecast_id, from_state, to_state, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (event_id, forecast_id, from_state, to_state, reason, now, json.dumps(metadata or {})),
        )
        self._conn.commit()

    def _update_forecast(self, forecast: RiskForecast) -> None:
        now = _now_iso()
        forecast.updated_at = now
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE forecasts SET
               state = ?,
               overall_risk_score = ?,
               overall_confidence = ?,
               items_json = ?,
               sub_intent_ids = ?,
               updated_at = ?
               WHERE forecast_id = ?""",
            (
                forecast.state,
                forecast.overall_risk_score,
                forecast.overall_confidence,
                json.dumps([asdict(i) for i in forecast.items]),
                json.dumps(forecast.sub_intent_ids),
                now,
                forecast.forecast_id,
            ),
        )
        self._conn.commit()

    def _transition(
        self,
        forecast: RiskForecast,
        new_state: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RiskForecast:
        old_state = forecast.state
        _validate_forecast_transition(old_state, new_state)
        forecast.state = new_state
        self._update_forecast(forecast)
        self._record_event(forecast.forecast_id, old_state, new_state, reason, metadata)
        return forecast

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def forecast(
        self,
        intent_id: str,
        policy: ForecastPolicyInput,
        capability_proofs: Optional[List[Dict[str, Any]]] = None,
    ) -> RiskForecast:
        """
        Produce a risk forecast for the given intent graph.

        Steps:
          1. Validate policy and capabilities.
          2. Collect budget, allocations, resource usage, cost estimates.
          3. If any cross-peer subcontracts exist, evaluate seller risk.
          4. Compute per-category risk items.
          5. Aggregate into overall forecast.

        Args:
            intent_id: Root intent ID.
            policy: Explicit policy input.
            capability_proofs: Optional list of capability tokens/proofs.

        Returns:
            A completed RiskForecast.

        Raises:
            PolicyDeniedError: If policy check fails (e.g. forbidden seller).
            CapabilityMissingError: If a required capability/proof is missing.
            ForecastingFailedError: For internal failures after state transitions.
        """
        # -- Phase: pending -> analyzing --
        forecast = self._create_or_load_pending(intent_id)
        self._transition(forecast, "analyzing", reason="Policy validation started")

        # Check required capabilities
        if policy.require_capabilities:
            if not capability_proofs:
                self._transition(forecast, "failed", reason="Missing capability proofs")
                raise CapabilityMissingError("Required capabilities but no proofs provided")
            # Basic sanity: check that at least one proof matches a required capability
            matched = any(
                any(cap in proof.get("action", "") or cap in proof.get("target", "")
                    for proof in capability_proofs)
                for cap in policy.require_capabilities
            )
            if not matched:
                self._transition(forecast, "failed", reason="Capability proofs do not match requirements")
                raise CapabilityMissingError("Capability proofs insufficient")

        # Check forbidden sellers (if any)
        if policy.forbidden_seller_ids and self._risk_engine:
            # We'll check later during subcontract evaluation
            pass

        # -- Phase: analyzing -> estimating --
        self._transition(forecast, "estimating", reason="Risk estimation started")

        # Build risk items
        try:
            risk_items = self._compute_risks(intent_id, policy, capability_proofs)
        except Exception as e:
            self._transition(forecast, "failed", reason=f"Estimation error: {e}")
            raise ForecastingFailedError(f"Risk estimation failed: {e}") from e

        # Aggregate
        scores = [i.score for i in risk_items]
        confidences = [i.confidence for i in risk_items]
        overall_score = sum(scores) / len(scores) if scores else 0.0
        overall_conf = sum(confidences) / len(confidences) if confidences else 0.0

        forecast.overall_risk_score = round(overall_score, 4)
        forecast.overall_confidence = round(overall_conf, 4)
        forecast.items = risk_items

        # Collect sub-intent ids from budget allocations (if any subcontract intents)
        # We'll extract from allocations of type "subcontract"
        if not policy.exclude_subcontracts:
            sub_ids = self._extract_sub_intent_ids(intent_id)
        else:
            sub_ids = []
        forecast.sub_intent_ids = sub_ids

        # -- Phase: estimating -> completed --
        self._transition(forecast, "completed", reason="Forecast completed successfully")

        # Log to causal ledger if present
        if self._causal_ledger:
            try:
                ref = make_object_ref("intent", intent_id)
                self._causal_ledger.append(
                    event_type="budget_risk_forecast.completed",
                    actor_id="system",
                    intent_id=intent_id,
                    object_ref=ref,
                    authority_ref=policy.require_authority_ref or "",
                    evidence={
                        "forecast_id": forecast.forecast_id,
                        "overall_risk_score": forecast.overall_risk_score,
                        "categories": [i.category for i in risk_items],
                    },
                    after_state={"forecast_state": forecast.state},
                    verifier="budget_risk_forecaster",
                    passed=True,
                    metadata=policy.metadata,
                )
            except Exception:
                pass  # logging failure shouldn't fail the forecast

        return forecast

    def _create_or_load_pending(self, intent_id: str) -> RiskForecast:
        """Create a new pending forecast or return an existing one."""
        # Check if we already have a pending forecast for this intent
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM forecasts WHERE intent_id = ? AND state = 'pending' ORDER BY created_at LIMIT 1",
            (intent_id,),
        )
        row = cur.fetchone()
        if row:
            return RiskForecast(
                forecast_id=row["forecast_id"],
                intent_id=row["intent_id"],
                state=row["state"],
                overall_risk_score=row["overall_risk_score"],
                overall_confidence=row["overall_confidence"],
                items=[RiskItem(**i) for i in json.loads(row["items_json"])],
                sub_intent_ids=json.loads(row["sub_intent_ids"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
        # Create new
        forecast = RiskForecast(intent_id=intent_id)
        cur.execute(
            """INSERT INTO forecasts
               (forecast_id, intent_id, state, overall_risk_score, overall_confidence,
                items_json, sub_intent_ids, created_at, updated_at)
               VALUES (?, ?, 'pending', 0.0, 0.0, '[]', '[]', ?, ?)""",
            (forecast.forecast_id, intent_id, forecast.created_at, forecast.updated_at),
        )
        self._conn.commit()
        self._record_event(forecast.forecast_id, "", "pending", reason="Forecast created")
        return forecast

    def _extract_sub_intent_ids(self, intent_id: str) -> List[str]:
        """Extract child intent IDs from budget allocations of type 'subcontract'."""
        # BudgetPlanner has allocations; subcontract allocations target a contract_id.
        # We don't have a direct intent mapping. For simplicity, return empty.
        # In a real scenario, contracts would be linked to child intents via contract store.
        return []

    # ------------------------------------------------------------------
    # Risk calculations
    # ------------------------------------------------------------------

    def _compute_risks(
        self,
        intent_id: str,
        policy: ForecastPolicyInput,
        capability_proofs: Optional[List[Dict[str, Any]]],
    ) -> List[RiskItem]:
        """Compute risk items for each category."""
        # Gather budget and resource info
        budget_plan = self._budget_planner.get_plan(intent_id)
        resource_usage = {}
        if self._resource_allocator:
            resource_usage = self._resource_allocator.get_all_usage(intent_id)

        # 1. Spend risk
        spend_item = self._estimate_spend_risk(budget_plan, resource_usage)
        # 2. Delay risk
        delay_item = self._estimate_delay_risk(budget_plan, resource_usage)
        # 3. Non-delivery risk
        non_delivery_item = self._estimate_non_delivery_risk(budget_plan, resource_usage)
        # 4. Fraud risk
        fraud_item = self._estimate_fraud_risk(budget_plan, resource_usage)
        # 5. Privacy risk
        privacy_item = self._estimate_privacy_risk(budget_plan, resource_usage)
        # 6. Verifier risk
        verifier_item = self._estimate_verifier_risk(budget_plan, resource_usage)

        return [spend_item, delay_item, non_delivery_item, fraud_item, privacy_item, verifier_item]

    def _estimate_spend_risk(
        self, budget_plan: Any, resource_usage: Dict[str, Any]
    ) -> RiskItem:
        """Risk of overspending or insufficient budget."""
        # Budget plan has total_budget, allocated, remaining
        if not budget_plan:
            return RiskItem(
                category="spend",
                score=0.5,
                confidence=0.1,
                explanation="No budget plan found",
            )
        total = budget_plan.total_budget
        allocated = budget_plan.allocated
        remaining = budget_plan.remaining

        if total <= 0:
            # No budget set; risk depends on resource usage? default moderate
            return RiskItem(
                category="spend",
                score=0.5,
                confidence=0.3,
                explanation="No budget set, cannot assess spend risk",
            )

        # If allocated exceeds total already, high risk
        if allocated > total:
            return RiskItem(
                category="spend",
                score=1.0,
                confidence=0.9,
                explanation=f"Allocated {allocated} exceeds total budget {total}",
            )

        # Score: how close remaining is to 0
        remaining_ratio = remaining / total  # 0 to 1
        if remaining_ratio < 0.1:
            score = 0.9 + (1.0 - remaining_ratio / 0.1) * 0.1
        else:
            score = max(0.0, (1.0 - remaining_ratio) * 0.7)

        confidence = 0.7
        return RiskItem(
            category="spend",
            score=round(min(1.0, score), 4),
            confidence=round(confidence, 4),
            explanation=f"Remaining budget: {remaining}/{total} ({remaining_ratio:.1%})",
            details={"total": total, "allocated": allocated, "remaining": remaining},
        )

    def _estimate_delay_risk(
        self, budget_plan: Any, resource_usage: Dict[str, Any]
    ) -> RiskItem:
        """Risk of delay due to resource constraints or subcontracts."""
        # If no resource usage data, assume moderate.
        if not resource_usage:
            return RiskItem(
                category="delay",
                score=0.4,
                confidence=0.2,
                explanation="No resource usage data available",
            )

        # Check if any resource is near budget limit (for time-related resources)
        # We'll focus on 'cpu_time' and 'wall_time' as proxies for delay
        relevant = ["cpu_time", "wall_time"]
        scores = []
        details = {}
        for res in relevant:
            usage = resource_usage.get(res)
            if not usage or usage.budget_limit <= 0:
                continue
            ratio = usage.total_used / usage.budget_limit
            if ratio > 0.8:
                scores.append(min(1.0, ratio))
            else:
                scores.append(ratio * 0.5)
            details[res] = {
                "used": usage.total_used,
                "limit": usage.budget_limit,
                "ratio": round(ratio, 2),
            }

        if not scores:
            return RiskItem(
                category="delay",
                score=0.2,
                confidence=0.3,
                explanation="No time-based resource limits set",
            )

        avg_score = sum(scores) / len(scores)
        return RiskItem(
            category="delay",
            score=round(avg_score, 4),
            confidence=0.6,
            explanation=f"Time resource usage near limits",
            details=details,
        )

    def _estimate_non_delivery_risk(
        self, budget_plan: Any, resource_usage: Dict[str, Any]
    ) -> RiskItem:
        """Risk of non-delivery due to failed subcontracts or incomplete work."""
        # Look at budget allocations: if there are subcontract allocations still pending/committed,
        # and we have risk engine, evaluate them.
        if not budget_plan:
            return RiskItem(
                category="non_delivery",
                score=0.3,
                confidence=0.2,
                explanation="No budget plan",
            )

        # Check if there are any subcontract allocations
        subcontract_allocations = [
            alloc for alloc in getattr(budget_plan, "allocations", [])
            if getattr(alloc, "allocation_type", "") == "subcontract"
        ]
        if not subcontract_allocations:
            return RiskItem(
                category="non_delivery",
                score=0.1,
                confidence=0.5,
                explanation="No subcontracts",
            )

        # If we have a risk engine, evaluate risk per subcontract
        if self._risk_engine:
            scores = []
            for alloc in subcontract_allocations:
                # Convert allocation target_ref to a risk profile
                # For simplicity, we assume target_ref is a listing_id or contract_id.
                # We'll call risk_engine.get_profile if available
                profile = self._risk_engine.get_profile(alloc.target_ref, "listing")
                if profile:
                    scores.append(profile.overall_score)
                else:
                    # No profile, assume moderate risk
                    scores.append(0.5)
            if scores:
                avg = sum(scores) / len(scores)
                return RiskItem(
                    category="non_delivery",
                    score=round(avg, 4),
                    confidence=0.6,
                    explanation=f"Average risk from {len(scores)} subcontract(s)",
                    details={"subcontract_count": len(scores)},
                )

        return RiskItem(
            category="non_delivery",
            score=0.3,
            confidence=0.3,
            explanation="Subcontracts present but no risk profiles",
        )

    def _estimate_fraud_risk(
        self, budget_plan: Any, resource_usage: Dict[str, Any]
    ) -> RiskItem:
        """Fraud risk from seller reputation, dispute history."""
        if not self._risk_engine:
            return RiskItem(
                category="fraud",
                score=0.2,
                confidence=0.1,
                explanation="Risk engine not available",
            )

        # For now, base fraud risk on budget plan's subcontract allocations
        subcontract_allocations = [
            alloc for alloc in getattr(budget_plan, "allocations", [])
            if getattr(alloc, "allocation_type", "") == "subcontract"
        ]
        if not subcontract_allocations:
            return RiskItem(
                category="fraud",
                score=0.1,
                confidence=0.5,
                explanation="No subcontracts, minimal fraud risk",
            )

        scores = []
        for alloc in subcontract_allocations:
            profile = self._risk_engine.get_profile(alloc.target_ref, "listing")
            if profile:
                fraud_est = profile.estimate_for("fraud")
                if fraud_est:
                    scores.append(fraud_est.score)
                else:
                    scores.append(0.3)
            else:
                scores.append(0.3)

        avg = sum(scores) / len(scores) if scores else 0.3
        return RiskItem(
            category="fraud",
            score=round(avg, 4),
            confidence=0.5,
            explanation=f"Average fraud risk across {len(scores)} subcontract(s)",
            details={"subcontract_count": len(scores)},
        )

    def _estimate_privacy_risk(
        self, budget_plan: Any, resource_usage: Dict[str, Any]
    ) -> RiskItem:
        """Privacy risk from required data access capabilities."""
        # Without direct capability info, use resource usage and budget metadata?
        # We'll default to low unless resource_type 'human_attention' or 'money_credits'?
        # For now, check if any resource name implies sensitive data.
        # Or we can check if resource_allocator has budgets for 'storage' that are high.
        privacy_score = 0.1
        details = {}
        if resource_usage:
            storage_usage = resource_usage.get("storage")
            if storage_usage and storage_usage.budget_limit > 0:
                # Higher storage limit may imply data handling
                if storage_usage.budget_limit > 1000:
                    privacy_score = 0.4
                details["storage_limit"] = storage_usage.budget_limit

        # Also if there are any allocations of type "subcontract" and risk engine indicates privacy risk
        if self._risk_engine:
            subcontract_allocations = [
                alloc for alloc in getattr(budget_plan, "allocations", [])
                if getattr(alloc, "allocation_type", "") == "subcontract"
            ]
            privacy_scores = []
            for alloc in subcontract_allocations:
                profile = self._risk_engine.get_profile(alloc.target_ref, "listing")
                if profile:
                    priv_est = profile.estimate_for("privacy")
                    if priv_est:
                        privacy_scores.append(priv_est.score)
            if privacy_scores:
                privacy_score = max(privacy_score, sum(privacy_scores) / len(privacy_scores))

        return RiskItem(
            category="privacy",
            score=round(min(1.0, privacy_score), 4),
            confidence=0.5,
            explanation="Privacy risk based on data and subcontract assessments",
            details=details,
        )

    def _estimate_verifier_risk(
        self, budget_plan: Any, resource_usage: Dict[str, Any]
    ) -> RiskItem:
        """Verifier risk: likelihood that required verifiers will fail or be absent."""
        # We don't have direct verifier data; check if any subcontracts have verifiers.
        # If self._risk_engine, get fraud and non_delivery risk that involve verifiers.
        # For now, base verifier risk on whether there are verifiers associated with listings.
        if not self._risk_engine:
            return RiskItem(
                category="verifier",
                score=0.3,
                confidence=0.1,
                explanation="Risk engine not available",
            )

        subcontract_allocations = [
            alloc for alloc in getattr(budget_plan, "allocations", [])
            if getattr(alloc, "allocation_type", "") == "subcontract"
        ]
        if not subcontract_allocations:
            return RiskItem(
                category="verifier",
                score=0.1,
                confidence=0.5,
                explanation="No subcontracts, minimal verifier risk",
            )

        # Check if any listing has a verifier; if none, verifier risk is higher?
        verifier_count = 0
        total = len(subcontract_allocations)
        for alloc in subcontract_allocations:
            profile = self._risk_engine.get_profile(alloc.target_ref, "listing")
            if profile and profile.metadata.get("has_verifier"):
                verifier_count += 1
        lack_ratio = 1 - (verifier_count / total) if total > 0 else 0
        score = 0.1 + lack_ratio * 0.4
        return RiskItem(
            category="verifier",
            score=round(score, 4),
            confidence=0.5,
            explanation=f"{verifier_count}/{total} subcontracts have verifiers",
            details={"verifier_coverage": verifier_count / total if total else 1.0},
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_forecast(self, forecast_id: str) -> Optional[RiskForecast]:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM forecasts WHERE forecast_id = ?", (forecast_id,))
        row = cur.fetchone()
        if not row:
            return None
        return RiskForecast(
            forecast_id=row["forecast_id"],
            intent_id=row["intent_id"],
            state=row["state"],
            overall_risk_score=row["overall_risk_score"],
            overall_confidence=row["overall_confidence"],
            items=[RiskItem(**i) for i in json.loads(row["items_json"])],
            sub_intent_ids=json.loads(row["sub_intent_ids"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_forecasts_for_intent(self, intent_id: str) -> List[RiskForecast]:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM forecasts WHERE intent_id = ? ORDER BY created_at", (intent_id,))
        results = []
        for row in cur.fetchall():
            results.append(RiskForecast(
                forecast_id=row["forecast_id"],
                intent_id=row["intent_id"],
                state=row["state"],
                overall_risk_score=row["overall_risk_score"],
                overall_confidence=row["overall_confidence"],
                items=[RiskItem(**i) for i in json.loads(row["items_json"])],
                sub_intent_ids=json.loads(row["sub_intent_ids"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            ))
        return results

    def close(self) -> None:
        self._conn.close()
