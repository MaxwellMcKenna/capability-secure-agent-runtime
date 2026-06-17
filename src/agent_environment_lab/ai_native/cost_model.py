"""
Cost and risk estimation for affordances, instruments, and routes.

Provides CostEstimate, RiskEstimate, and CostModel for estimating
compute costs, model inference costs, instrument costs, and risk levels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CostEstimate:
    """Estimated cost for a computation or operation."""
    compute_cost: float = 0.0
    model_cost: float = 0.0
    instrument_cost: float = 0.0
    total_cost: float = 0.0
    currency: str = "credits"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskEstimate:
    """Estimated risk for an operation."""
    reversibility: float = 0.0
    external_side_effects: float = 0.0
    money_at_risk: float = 0.0
    sensitive_data: float = 0.0
    overall_risk: str = "low"
    details: dict[str, Any] = field(default_factory=dict)


class CostModel:
    """
    Cost and risk estimation model.

    Provides methods to estimate compute costs, model inference costs,
    instrument costs, and combine them into a single CostEstimate.
    Also provides risk estimation based on risk factors.
    """

    @staticmethod
    def estimate_compute(seconds: float, cpu_units: float = 1.0) -> CostEstimate:
        """
        Estimate compute cost based on execution time and CPU units.

        Args:
            seconds: Execution time in seconds.
            cpu_units: Number of CPU units (e.g., 1.0 for one core).

        Returns:
            CostEstimate with compute_cost set.
        """
        if seconds < 0:
            raise ValueError("seconds must be non-negative")
        if cpu_units <= 0:
            raise ValueError("cpu_units must be positive")

        # Base rate: 0.01 credits per CPU-second
        base_rate = 0.01
        compute_cost = round(seconds * cpu_units * base_rate, 6)
        return CostEstimate(
            compute_cost=compute_cost,
            total_cost=compute_cost,
            details={
                "seconds": seconds,
                "cpu_units": cpu_units,
                "base_rate": base_rate,
            },
        )

    @staticmethod
    def estimate_model(
        tokens_in: int,
        tokens_out: int,
        rate: float = 0.002,
    ) -> CostEstimate:
        """
        Estimate model inference cost based on token counts.

        Args:
            tokens_in: Number of input tokens.
            tokens_out: Number of output tokens.
            rate: Cost per 1000 tokens (default 0.002 credits).

        Returns:
            CostEstimate with model_cost set.
        """
        if tokens_in < 0:
            raise ValueError("tokens_in must be non-negative")
        if tokens_out < 0:
            raise ValueError("tokens_out must be non-negative")
        if rate <= 0:
            raise ValueError("rate must be positive")

        total_tokens = tokens_in + tokens_out
        model_cost = round((total_tokens / 1000.0) * rate, 6)
        return CostEstimate(
            model_cost=model_cost,
            total_cost=model_cost,
            details={
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "total_tokens": total_tokens,
                "rate_per_1k": rate,
            },
        )

    @staticmethod
    def estimate_instrument(manifest: dict[str, Any] | None = None) -> CostEstimate:
        """
        Estimate instrument cost from a manifest dict.

        The manifest may contain a 'cost_model' field with a float value,
        or a 'cost' field. If neither is present, returns zero cost.

        Args:
            manifest: Optional instrument manifest dict.

        Returns:
            CostEstimate with instrument_cost set.
        """
        instrument_cost = 0.0
        details: dict[str, Any] = {}

        if manifest is not None:
            # Try cost_model field (string or number)
            cost_model = manifest.get("cost_model", "")
            if isinstance(cost_model, (int, float)):
                instrument_cost = float(cost_model)
            elif isinstance(cost_model, str) and cost_model.strip():
                try:
                    instrument_cost = float(cost_model)
                except (ValueError, TypeError):
                    pass

            # Fallback to cost field
            if instrument_cost == 0.0:
                cost = manifest.get("cost", 0)
                if isinstance(cost, (int, float)):
                    instrument_cost = float(cost)

            details["manifest_keys"] = list(manifest.keys())

        instrument_cost = round(instrument_cost, 6)
        return CostEstimate(
            instrument_cost=instrument_cost,
            total_cost=instrument_cost,
            details=details,
        )

    @staticmethod
    def combine(estimates: list[CostEstimate]) -> CostEstimate:
        """
        Combine multiple CostEstimate objects into one.

        Sums compute_cost, model_cost, instrument_cost, and total_cost
        across all estimates.

        Args:
            estimates: List of CostEstimate objects.

        Returns:
            A single combined CostEstimate.
        """
        total_compute = sum(e.compute_cost for e in estimates)
        total_model = sum(e.model_cost for e in estimates)
        total_instrument = sum(e.instrument_cost for e in estimates)
        total = total_compute + total_model + total_instrument

        combined_details: dict[str, Any] = {
            "num_estimates": len(estimates),
            "estimates": [
                {
                    "compute_cost": e.compute_cost,
                    "model_cost": e.model_cost,
                    "instrument_cost": e.instrument_cost,
                    "total_cost": e.total_cost,
                }
                for e in estimates
            ],
        }

        return CostEstimate(
            compute_cost=round(total_compute, 6),
            model_cost=round(total_model, 6),
            instrument_cost=round(total_instrument, 6),
            total_cost=round(total, 6),
            details=combined_details,
        )

    @staticmethod
    def estimate_risk(
        reversibility: float = 0.0,
        external_side_effects: float = 0.0,
        money_at_risk: float = 0.0,
        sensitive_data: float = 0.0,
    ) -> RiskEstimate:
        """
        Estimate risk based on four risk factors.

        Each factor is a float in [0.0, 1.0] where 0.0 is no risk
        and 1.0 is maximum risk.

        The overall_risk is determined as:
        - "low" if weighted sum < 0.33
        - "medium" if weighted sum < 0.66
        - "high" otherwise

        Weights: reversibility=0.3, external_side_effects=0.3,
                 money_at_risk=0.2, sensitive_data=0.2

        Args:
            reversibility: Reversibility risk (0.0 to 1.0).
            external_side_effects: External side effects risk (0.0 to 1.0).
            money_at_risk: Money at risk (0.0 to 1.0).
            sensitive_data: Sensitive data risk (0.0 to 1.0).

        Returns:
            RiskEstimate with overall_risk set.
        """
        for name, val in [
            ("reversibility", reversibility),
            ("external_side_effects", external_side_effects),
            ("money_at_risk", money_at_risk),
            ("sensitive_data", sensitive_data),
        ]:
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {val}")

        weights = {
            "reversibility": 0.3,
            "external_side_effects": 0.3,
            "money_at_risk": 0.2,
            "sensitive_data": 0.2,
        }

        weighted_sum = (
            reversibility * weights["reversibility"]
            + external_side_effects * weights["external_side_effects"]
            + money_at_risk * weights["money_at_risk"]
            + sensitive_data * weights["sensitive_data"]
        )

        if weighted_sum < 0.33:
            overall_risk = "low"
        elif weighted_sum < 0.66:
            overall_risk = "medium"
        else:
            overall_risk = "high"

        return RiskEstimate(
            reversibility=reversibility,
            external_side_effects=external_side_effects,
            money_at_risk=money_at_risk,
            sensitive_data=sensitive_data,
            overall_risk=overall_risk,
            details={
                "weighted_sum": round(weighted_sum, 4),
                "weights": weights,
            },
        )
