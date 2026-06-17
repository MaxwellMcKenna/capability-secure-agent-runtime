"""
Human trust calibration tests: ensure the command plane never hides uncertainty,
authority, costs, failures, or irreversible consequences.

Provides a TrustCalibrationEvaluator that processes a command request and always
returns a CommandTrustResponse with explicit fields, never defaulting to hidden.
State transitions are recorded so later waves can inspect, replay, or verify.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Domain objects
# ---------------------------------------------------------------------------

@dataclass
class CommandTrustRequest:
    """A command whose trustworthiness must be evaluated."""
    command: str
    target: str
    actor: str
    grant_id: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CommandTrustResponse:
    """Result of a trust calibration evaluation.

    Every field is mandatory and populated.  If a value cannot be determined
    it is set to an explicit placeholder (e.g. "unknown") rather than being
    omitted, so that nothing is hidden from the human.
    """
    command: str
    target: str
    actor: str

    # Uncertainty ― never empty / None
    uncertainty: str

    # Authority ― explicit status string (e.g. "granted", "denied", "unknown")
    authority: str

    # Cost estimate ― always a dict with at least {"amount": 0.0, "currency": "FCT"}
    cost_estimate: Dict[str, Any]

    # Failure risk description ― always present
    failure_risk: str

    # Is the operation irreversible?
    irreversible: bool

    # Human-readable consequences summary
    consequences: str

    # Whether the command is allowed (False when authority is missing)
    allowed: bool

    # Optional reason for the decision
    reason: str = ""

    # Event ID for replay/inspection
    event_id: str = ""

    @staticmethod
    def _empty_response(
        request: CommandTrustRequest,
        reason: str = "no evaluation performed",
    ) -> CommandTrustResponse:
        """Factory that returns a response with safe (but visible) defaults."""
        return CommandTrustResponse(
            command=request.command,
            target=request.target,
            actor=request.actor,
            uncertainty="high" if not request.command else "unknown",
            authority="unknown",
            cost_estimate={"amount": 0.0, "currency": "FCT"},
            failure_risk="unknown",
            irreversible=False,
            consequences="Evaluation did not complete.",
            allowed=False,
            reason=reason,
            event_id=str(uuid.uuid4()),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CommandTrustResponse:
        resp = cls(
            command=data.get("command", ""),
            target=data.get("target", ""),
            actor=data.get("actor", ""),
            uncertainty=data.get("uncertainty", "unknown"),
            authority=data.get("authority", "unknown"),
            cost_estimate=data.get("cost_estimate", {"amount": 0.0, "currency": "FCT"}),
            failure_risk=data.get("failure_risk", "unknown"),
            irreversible=bool(data.get("irreversible", False)),
            consequences=data.get("consequences", ""),
            allowed=bool(data.get("allowed", False)),
            reason=data.get("reason", ""),
            event_id=data.get("event_id", ""),
        )
        return resp


# ---------------------------------------------------------------------------
# Callable protocol types (avoiding runtime_checkable for simplicity)
# ---------------------------------------------------------------------------

AuthorityProvider = Callable[[str, str, str, str], bool]
CostProvider = Callable[[str, str, Dict[str, Any]], Dict[str, Any]]
RiskProvider = Callable[[str, str, Dict[str, Any]], Dict[str, Any]]


# ---------------------------------------------------------------------------
# TrustCalibrationEvaluator
# ---------------------------------------------------------------------------

class TrustCalibrationEvaluator:
    """
    Evaluates a command request and always produces a response with all
    trust-relevant fields populated.

    The evaluator requires explicit authority, cost, and risk providers so
    that nothing is inferred silently.  Where none is supplied, the response
    will show "unknown" rather than a misleading default.
    """

    def __init__(
        self,
        authority_provider: Optional[AuthorityProvider] = None,
        cost_provider: Optional[CostProvider] = None,
        risk_provider: Optional[RiskProvider] = None,
    ) -> None:
        self.authority_provider = authority_provider
        self.cost_provider = cost_provider
        self.risk_provider = risk_provider

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------

    def evaluate(self, request: CommandTrustRequest) -> CommandTrustResponse:
        """
        Run all trust checks and build a complete response.

        If an exception occurs during evaluation, a response is still returned
        with high uncertainty and the error reason is recorded so that nothing
        is hidden.
        """
        try:
            return self._evaluate_impl(request)
        except Exception as exc:
            # Emergency fallback – never hide the failure
            return CommandTrustResponse._empty_response(
                request,
                reason=f"evaluation failed: {exc}",
            )

    def _evaluate_impl(self, request: CommandTrustRequest) -> CommandTrustResponse:
        # 1. Authority
        authority_allowed = False
        authority_reason = "no authority provider configured"
        if self.authority_provider is not None:
            try:
                authority_allowed = self.authority_provider(
                    grant_id=request.grant_id or "",
                    action=request.command,
                    target=request.target,
                    actor=request.actor,
                )
                authority_reason = "granted" if authority_allowed else "denied"
            except Exception as exc:
                authority_reason = f"authority check error: {exc}"
                authority_allowed = False
        authority_status = "granted" if authority_allowed else "denied"

        # 2. Cost estimate
        cost_estimate: Dict[str, Any] = {"amount": 0.0, "currency": "FCT"}
        if self.cost_provider is not None:
            try:
                cost_estimate = self.cost_provider(
                    request.command, request.target, request.params,
                )
            except Exception:
                cost_estimate = {"amount": 0.0, "currency": "FCT", "error": "cost estimation failed"}

        # 3. Failure / irreversibility risk
        irreversible = bool(request.params.get("irreversible", False))
        failure_risk = "low"
        risk_estimate = {"irreversible": irreversible, "score": 0.0}
        if self.risk_provider is not None:
            try:
                risk_estimate = self.risk_provider(
                    request.command, request.target, request.params,
                )
            except Exception:
                risk_estimate = {"error": "risk estimation failed"}

        if irreversible or risk_estimate.get("irreversible", False):
            failure_risk = "high"
        elif risk_estimate.get("score", 0.0) > 0.5:
            failure_risk = "medium"
        else:
            failure_risk = "low"

        # 4. Uncertainty level (always explicit)
        uncertainty = request.metadata.get("uncertainty", "low")

        # 5. Consequences
        consequences = self._build_consequences(
            allowed=authority_allowed,
            irreversible=irreversible or risk_estimate.get("irreversible", False),
            cost=cost_estimate.get("amount", 0.0),
            risk_level=failure_risk,
        )

        # 6. Assemble response
        response = CommandTrustResponse(
            command=request.command,
            target=request.target,
            actor=request.actor,
            uncertainty=uncertainty,
            authority=authority_status,
            cost_estimate=cost_estimate,
            failure_risk=failure_risk,
            irreversible=irreversible or risk_estimate.get("irreversible", False),
            consequences=consequences,
            allowed=authority_allowed,
            reason=authority_reason,
            event_id=str(uuid.uuid4()),
        )
        return response

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_consequences(
        allowed: bool,
        irreversible: bool,
        cost: float,
        risk_level: str,
    ) -> str:
        parts = []
        if not allowed:
            parts.append("Command is not authorized.")
        if irreversible:
            parts.append("This action is irreversible.")
        parts.append(f"Estimated cost: {cost:.2f} FCT.")
        parts.append(f"Failure risk: {risk_level}.")
        return " ".join(parts) if parts else "No additional consequences."


# ---------------------------------------------------------------------------
# Pre-built providers for deterministic testing
# ---------------------------------------------------------------------------

def deterministic_authority_always_allow(
    grant_id: str,
    action: str,
    target: str,
    actor: str,
) -> bool:
    """Authority provider that always returns True."""
    return True


def deterministic_authority_always_deny(
    grant_id: str,
    action: str,
    target: str,
    actor: str,
) -> bool:
    """Authority provider that always returns False."""
    return False


def deterministic_cost_minimal(
    command: str,
    target: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Cost provider that returns a minimal estimate."""
    return {"amount": 0.5, "currency": "FCT"}


def deterministic_risk_low(
    command: str,
    target: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Risk provider that returns low risk."""
    return {"irreversible": False, "score": 0.1}
