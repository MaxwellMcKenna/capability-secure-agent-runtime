"""
Approval Consequence Compiler.

Compiles a ConsequenceSummary for a proposed action by aggregating:
- Authority status (explicit capability input required)
- Side effects (explicit side-effect result input)
- Cost estimate (explicit cost estimate input)
- Privacy impact classification
- Reversibility classification
- Stale approval flag

All fields that touch authority, money, side effects, or proof require
explicit policy/capability/proof parameters; the compiler never infers or
defaults them silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Any

from agent_environment_lab.ai_native.approval_queue import ConsequenceSummary
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.cost_model import CostEstimate, RiskEstimate
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectResult
from agent_environment_lab.models import Action

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class ApprovalConsequenceCompiler:
    """
    Compiles a ConsequenceSummary for a single action.

    Requires an explicit CapabilityWallet (authority input) and accepts
    explicit cost, risk, side-effect, privacy, reversibility, and stale
    approval inputs.
    """

    def __init__(self, wallet: CapabilityWallet) -> None:
        """
        Args:
            wallet: The CapabilityWallet used to check authority grants.
        """
        self._wallet = wallet

    def compile(
        self,
        *,
        intent_id: str,
        action_type: str,
        target: str,
        requester: str,
        grant_id: str,
        action_adapter: str = "*",
        description: str = "",
        cost_estimate: Optional[CostEstimate] = None,
        risk_estimate: Optional[RiskEstimate] = None,
        side_effects: Optional[SideEffectResult] = None,
        privacy_impact: str = "unknown",
        reversibility: str = "unknown",
        stale_approval: bool = False,
        affected_resources: Optional[list[str]] = None,
        affected_agents: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ConsequenceSummary:
        """
        Compile a consequence summary.

        All inputs that could involve authority, money, side effects, memory,
        or cross-peer communication are required as explicit parameters.

        Args:
            intent_id: The owning intent ID.
            action_type: The type of action to be approved.
            target: The target identifier of the action.
            requester: The actor requesting approval.
            grant_id: The grant ID to check for authority authorization.
            action_adapter: The adapter name for the action (default "*").
            description: Optional human-readable description; if empty one is generated.
            cost_estimate: An explicit cost estimate (can be None).
            risk_estimate: An explicit risk estimate (can be None).
            side_effects: An explicit side-effect result (can be None).
            privacy_impact: Privacy classification, e.g., "low", "medium", "high", "critical".
            reversibility: Reversibility classification, e.g., "reversible", "partially_reversible", "irreversible".
            stale_approval: True if the approval request is stale.
            affected_resources: List of affected resource identifiers.
            affected_agents: List of affected agent identifiers.
            metadata: Optional additional metadata.

        Returns:
            A ConsequenceSummary suitable for insertion into an ApprovalRequest.
        """
        # ---- Authority check ---------------------------------------------------
        authority_allowed, authority_reason = self._check_authority(
            grant_id=grant_id,
            action_type=action_type,
            target=target,
            adapter=action_adapter,
        )

        # ---- Risk level --------------------------------------------------------
        risk_level = self._compute_risk_level(
            authority_allowed=authority_allowed,
            side_effects=side_effects,
            risk_estimate=risk_estimate,
            stale=stale_approval,
        )

        # ---- Description -------------------------------------------------------
        if not description:
            description = (
                f"{action_type} on {target} "
                + (f"(authorized)" if authority_allowed else "(UNAUTHORIZED)")
            )

        # ---- Build summary -----------------------------------------------------
        details: dict[str, Any] = dict(metadata) if metadata is not None else {}
        details.update({
            "authority_allowed": authority_allowed,
            "authority_reason": authority_reason,
            "privacy_impact": privacy_impact,
            "stale_approval": stale_approval,
        })
        if side_effects is not None:
            details["side_effects"] = {
                "allowed": side_effects.allowed,
                "reason": side_effects.reason,
                "risk": side_effects.risk if hasattr(side_effects, "risk") else "unknown",
            }

        return ConsequenceSummary(
            description=description,
            risk_level=risk_level,
            affected_resources=affected_resources or [],
            affected_agents=affected_agents or [],
            cost_estimate=cost_estimate.total_cost if cost_estimate else None,
            irreversibility=reversibility,
            details=details,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_authority(
        self,
        grant_id: str,
        action_type: str,
        target: str,
        adapter: str,
    ) -> tuple[bool, str]:
        """Check if the given grant authorizes the action.

        Returns (allowed, reason).
        """
        try:
            grant = self._wallet.require(grant_id)
        except KeyError:
            return False, f"Grant '{grant_id}' not found"

        # Use the wallet's authorize_action method for a precise check
        action = Action(kind=action_type, target_id=target, params={})
        decision = self._wallet.authorize_action(
            grant_id=grant_id,
            action=action,
            adapter_name=adapter,
        )
        return decision.allowed, decision.reason

    @staticmethod
    def _compute_risk_level(
        *,
        authority_allowed: bool,
        side_effects: Optional[SideEffectResult] = None,
        risk_estimate: Optional[RiskEstimate] = None,
        stale: bool = False,
    ) -> str:
        """
        Derive an overall risk level string from the inputs.

        The logic is intentionally simple and deterministic so that
        later waves can inspect or override it.
        """
        score = 0.0
        if not authority_allowed:
            score += 0.4
        if side_effects is not None and not side_effects.allowed:
            score += 0.3
        if risk_estimate is not None:
            score += risk_estimate.overall_risk * 0.8
        if stale:
            score += 0.1

        if score < 0.25:
            return "low"
        elif score < 0.5:
            return "medium"
        elif score < 0.75:
            return "high"
        else:
            return "critical"
