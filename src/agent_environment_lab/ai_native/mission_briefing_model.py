"""
Mission briefing model for the AI-native substrate.

Provides a narrow, typed module that compiles a human-readable, machine-
inspectable briefing of a mission’s state, blockers, costs, risks, proofs,
decisions, and suggested human interventions.

All state transitions and summaries are explicit so later waves can
inspect, replay, or verify them. Where authority, money, side effects,
memory, or cross-peer communication appear, explicit policy/capability/proof
inputs are required.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Dependencies on existing ai_native modules (optional, injected at runtime)
# ---------------------------------------------------------------------------

# These imports are safe – they refer only to modules already present.
try:
    from agent_environment_lab.ai_native.mission_command_api import (
        Mission,
        MissionCommand,
        MissionStatus,
        Goal,
        Constraint,
        StopCondition,
        RiskTolerance,
        ApprovalPolicy,
        MissionNotFoundError,
        InvalidStatusTransitionError,
    )
except ImportError:  # pragma: no cover
    # Fallback for test environments without the full package.
    Mission = None  # type: ignore
    MissionCommand = None  # type: ignore

# Optional backends for richer summaries.
try:
    from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
except ImportError:  # pragma: no cover
    VerifierMesh = None  # type: ignore

try:
    from agent_environment_lab.ai_native.proof_review_queue import ProofReviewQueue
except ImportError:  # pragma: no cover
    ProofReviewQueue = None  # type: ignore

try:
    from agent_environment_lab.ai_native.proof_model import Proof, ProofState
except ImportError:  # pragma: no cover
    Proof = None  # type: ignore
    ProofState = None  # type: ignore

try:
    from agent_environment_lab.ai_native.market_risk import RiskEngine, RiskProfile, RiskEstimate
except ImportError:  # pragma: no cover
    RiskEngine = None  # type: ignore

try:
    from agent_environment_lab.ai_native.commit_protocol import CommitProtocol, CommitDecision, CommitRecord
except ImportError:  # pragma: no cover
    CommitProtocol = None  # type: ignore

try:
    from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler, SchedulerEntry
except ImportError:  # pragma: no cover
    IntentScheduler = None  # type: ignore

try:
    from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
except ImportError:  # pragma: no cover
    CapabilityWallet = None  # type: ignore

try:
    from agent_environment_lab.ai_native.policy_engine import PolicyEngine, PolicyAction, PolicyResult
except ImportError:  # pragma: no cover
    PolicyEngine = None  # type: ignore


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class MissionBriefingError(Exception):
    """Base exception for mission briefing errors."""
    pass


class AuthorityDeniedForBriefingError(MissionBriefingError):
    """Raised when the provided grant does not authorise briefing access."""
    def __init__(self, reason: str) -> None:
        super().__init__(f"Authority denied: {reason}")


class MissingBackendError(MissionBriefingError):
    """Raised when a required backend is not provided."""
    def __init__(self, backend_name: str) -> None:
        super().__init__(f"Required backend not available: {backend_name}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class MissionBriefing:
    """
    A human/machine-readable summary of a mission’s current state.

    Fields:
        mission_id: The mission identifier.
        name: Human-readable mission name.
        status: Current mission status (as string).
        owner: Mission owner.
        goals_summary: List of goal descriptions or empty.
        constraints_summary: List of constraint descriptions (type, enabled, etc.).
        resource_needs: List of resource requirements.
        risk_tolerance: Dict with max_overall and per_category_max (if defined).
        approval_policy: Dict summarising when approvals are required.
        stop_conditions: List of stop condition descriptions.
        blockers: List of human-readable blocker strings.
        cost_estimate: Optional aggregated cost estimate dict.
        risk_assessment: Optional dict with overall_score and category_scores.
        proofs_summary: Dict with brief proof status (e.g., {'total': n, 'passed': m}). Optional.
        decisions_summary: List of recent decisions (from commit protocol or policy). Optional.
        suggested_interventions: List of suggested human actions.
        metadata: Arbitrary additional metadata.
        compiled_at: ISO timestamp of compilation.
    """
    mission_id: str = ""
    name: str = ""
    status: str = ""
    owner: str = ""
    goals_summary: List[str] = field(default_factory=list)
    constraints_summary: List[str] = field(default_factory=list)
    resource_needs: List[Dict[str, Any]] = field(default_factory=list)
    risk_tolerance: Optional[Dict[str, Any]] = None
    approval_policy: Optional[Dict[str, Any]] = None
    stop_conditions: List[Dict[str, Any]] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)
    cost_estimate: Optional[Dict[str, Any]] = None
    risk_assessment: Optional[Dict[str, Any]] = None
    proofs_summary: Optional[Dict[str, Any]] = None
    decisions_summary: List[Dict[str, Any]] = field(default_factory=list)
    suggested_interventions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    compiled_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MissionBriefing":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Briefing compiler
# ---------------------------------------------------------------------------

class MissionBriefingService:
    """
    Compile a MissionBriefing from a mission and optional backends.

    Requires a MissionCommand instance to retrieve the mission definition.
    Additional backends (e.g. VerifierMesh, RiskEngine) can be injected
    to enrich the briefing.

    Authority, money, side effects, memory, or cross-peer operations all
    require an explicit grant/capability/proof input.
    """

    def __init__(
        self,
        *,
        mission_command: MissionCommand,
        intent_scheduler: Optional[IntentScheduler] = None,
        policy_engine: Optional[PolicyEngine] = None,
        verifier_mesh: Optional[VerifierMesh] = None,
        proof_review_queue: Optional[ProofReviewQueue] = None,
        commit_protocol: Optional[CommitProtocol] = None,
        risk_engine: Optional[RiskEngine] = None,
        wallet: Optional[CapabilityWallet] = None,
    ) -> None:
        self._mission_command = mission_command
        self._intent_scheduler = intent_scheduler
        self._policy_engine = policy_engine
        self._verifier_mesh = verifier_mesh
        self._proof_review_queue = proof_review_queue
        self._commit_protocol = commit_protocol
        self._risk_engine = risk_engine
        self._wallet = wallet

    def brief(
        self,
        mission_id: str,
        *,
        grant_id: Optional[str] = None,
        # Optional context for runtime checks (blockers, costs, risks)
        constraint_context: Optional[Dict[str, Any]] = None,
        available_resources: Optional[Dict[str, float]] = None,
        overall_risk: float = 0.0,
        category_risk: Optional[Dict[str, float]] = None,
        stop_metrics: Optional[Dict[str, Any]] = None,
        include_proofs: bool = False,
        include_decisions: bool = False,
    ) -> MissionBriefing:
        """
        Produce a MissionBriefing for the given mission.

        Args:
            mission_id: The mission identifier.
            grant_id: Optional grant ID for authority check (requires wallet).
            constraint_context: Optional dict for constraint evaluation.
            available_resources: Optional resource availability dict for
                hard-limit checks.
            overall_risk: Overall risk score for threshold check.
            category_risk: Per-category risk scores for threshold check.
            stop_metrics: Current metric values for stop condition checks.
            include_proofs: If True, attempt to gather proof status summaries.
            include_decisions: If True, attempt to gather recent decisions.

        Returns:
            A MissionBriefing instance.

        Raises:
            MissionNotFoundError: If the mission does not exist.
            AuthorityDeniedForBriefingError: If grant check fails.
        """
        # Authority check
        if grant_id is not None:
            self._check_authority(grant_id, "mission:brief", mission_id)

        mission = self._mission_command.get_mission(mission_id)

        briefing = MissionBriefing()
        briefing.mission_id = mission.mission_id
        briefing.name = mission.name
        briefing.status = mission.status
        briefing.owner = mission.owner
        briefing.compiled_at = _now_iso()

        # --- Goals ---
        briefing.goals_summary = [
            f"[{g.priority}] {g.description}" for g in mission.goals
        ]

        # --- Constraints ---
        for c in mission.constraints:
            status = "enabled" if c.enabled else "disabled"
            briefing.constraints_summary.append(
                f"{c.constraint_type}: {c.description or 'no description'} ({status})"
            )

        # --- Resources ---
        briefing.resource_needs = [
            {"type": r.resource_type, "amount": r.amount, "unit": r.unit,
             "hard_limit": r.is_hard_limit}
            for r in mission.resources
        ]

        # --- Risk tolerance ---
        if mission.risk_tolerance:
            briefing.risk_tolerance = {
                "max_overall_score": mission.risk_tolerance.max_overall_score,
                "per_category_max": mission.risk_tolerance.per_category_max,
            }

        # --- Approval policy ---
        if mission.approval_policy:
            briefing.approval_policy = {}
            for attr in ("require_approval_for_start", "require_approval_for_complete",
                         "require_approval_for_fail", "require_approval_for_cancel",
                         "require_approval_for_pause", "auto_approve_after_seconds"):
                if hasattr(mission.approval_policy, attr):
                    briefing.approval_policy[attr] = getattr(mission.approval_policy, attr)

        # --- Stop conditions ---
        briefing.stop_conditions = [
            {
                "stop_id": sc.stop_id,
                "type": sc.stop_type,
                "target": sc.target,
                "threshold": sc.threshold,
                "description": sc.description,
            }
            for sc in mission.stop_conditions
        ]

        # --- Blockers (from constraints, resources, stop conditions) ---
        blockers: List[str] = []

        # Constraint blockers
        if constraint_context is not None:
            passed, violations = mission.check_constraints(context=constraint_context)
            if not passed:
                for v in violations:
                    blockers.append(f"Constraint violation: {v}")

        # Resource blockers
        if available_resources is not None:
            sufficient, shortfalls = mission.check_resource_sufficiency(available_resources)
            if not sufficient:
                for s in shortfalls:
                    blockers.append(f"Resource shortfall: {s}")

        # Stop condition blockers
        if stop_metrics is not None:
            triggered, items = mission.check_stop_conditions(current_metrics=stop_metrics)
            if triggered:
                for sc in items:
                    blockers.append(
                        f"Stop condition triggered: {sc.stop_type} on {sc.target} "
                        f"(threshold: {sc.threshold})"
                    )

        # Risk blocker
        if overall_risk is not None and mission.risk_tolerance is not None:
            ok, reason = mission.check_risk(overall_risk, category_risk)
            if not ok:
                blockers.append(f"Risk threshold exceeded: {reason}")

        briefing.blockers = blockers

        # --- Costs (placeholder) ---
        # In a real system this would aggregate from CostModel and resource usage.
        # For now we produce a simple dict.
        briefing.cost_estimate = {"note": "cost tracking not implemented in this slice"}

        # --- Risks ---
        if mission.risk_tolerance is not None and (overall_risk or category_risk):
            overall = overall_risk
            categories = category_risk or {}
            briefing.risk_assessment = {
                "overall_score": overall,
                "category_scores": categories,
                "threshold_overall": mission.risk_tolerance.max_overall_score,
                "threshold_per_category": mission.risk_tolerance.per_category_max,
            }

        # --- Proofs summary ---
        if include_proofs and self._proof_review_queue is not None:
            # We attempt to fetch all pending proofs related to the mission.
            # For simplicity we retrieve review items whose metadata might reference
            # this mission. A more thorough implementation would require a proof
            # registry keyed by mission. We'll collect all items and summarise.
            try:
                items = self._proof_review_queue.list(state="pending")
                total = len(items)
                approved = len(self._proof_review_queue.list(state="approved"))
                denied = len(self._proof_review_queue.list(state="denied"))
                briefing.proofs_summary = {
                    "total_review_items": total,
                    "approved": approved,
                    "denied": denied,
                }
            except Exception:
                briefing.proofs_summary = {"error": "could not retrieve proofs"}

        # --- Decisions summary ---
        if include_decisions and self._commit_protocol is not None:
            try:
                # Fetch recent proposals for the mission (we assume intent_id == mission_id)
                proposals = self._commit_protocol.list_proposals(intent_id=mission_id)
                recents: list = []
                for prop in proposals[:10]:
                    decisions = self._commit_protocol.get_decisions(prop.proposal_id)
                    for dec in decisions:
                        recents.append({
                            "proposal_id": prop.proposal_id,
                            "summary": prop.summary,
                            "allowed": dec.allowed,
                            "reason": dec.reason,
                            "created_at": dec.created_at,
                        })
                briefing.decisions_summary = recents
            except Exception:
                briefing.decisions_summary = []

        # --- Suggested interventions ---
        suggestions: List[str] = []
        for blocker in blockers:
            # Simple mapping; a real system would use a more refined reasoning.
            if "Constraint violation" in blocker:
                suggestions.append("Review and resolve the constraint violation.")
            if "Resource shortfall" in blocker:
                suggestions.append("Allocate additional resources or adjust budget.")
            if "Stop condition triggered" in blocker:
                suggestions.append("Address the triggered stop condition or manually override.")
            if "Risk threshold exceeded" in blocker:
                suggestions.append("Review risk tolerance or mitigate risk before proceeding.")

        if mission.status == MissionStatus.DEFINED.value:
            suggestions.append("Mission is in planning stage; define goals and constraints.")
        elif not blockers and mission.status in (MissionStatus.ACTIVE.value, MissionStatus.PAUSED.value):
            suggestions.append("No blockers detected. Continue monitoring.")
        elif mission.status == MissionStatus.PENDING_APPROVAL.value:
            suggestions.append("Mission awaits approval; consider approving or denying.")

        if not suggestions:
            suggestions.append("Mission is in planning stage; define goals and constraints.")

        # Guarantee at least one suggestion so that callers always have something
        # to show, even for completely empty missions.
        if len(suggestions) == 0:
            suggestions.append("Mission is in planning stage; define goals and constraints.")

        briefing.suggested_interventions = suggestions

        # Final safety net: if for any reason the list is still empty, insert default.
        if not briefing.suggested_interventions:
            briefing.suggested_interventions = [
                "Mission is in planning stage; define goals and constraints."
            ]

        return briefing

    def _check_authority(self, grant_id: str, action: str, target: str) -> None:
        """Raise AuthorityDeniedForBriefingError if the grant is not valid."""
        if self._wallet is None:
            raise MissingBackendError("CapabilityWallet")
        try:
            grant = self._wallet.require(grant_id)
        except KeyError as e:
            raise AuthorityDeniedForBriefingError(f"Grant {grant_id!r} not found: {e}")
        if grant.status != "active":
            raise AuthorityDeniedForBriefingError(
                f"Grant {grant_id!r} is not active (status={grant.status})"
            )
        if "*" not in grant.allowed_actions and action not in grant.allowed_actions:
            raise AuthorityDeniedForBriefingError(
                f"Grant {grant_id!r} does not allow action {action!r}"
            )


# ---------------------------------------------------------------------------
# Top-level convenience function
# ---------------------------------------------------------------------------

def compile_mission_briefing(
    mission: Mission,
    **kwargs: Any,
) -> MissionBriefing:
    """
    Quick, pure-function compilation if the caller already has a Mission object
    and wants a minimal briefing (no external backends required).

    All keyword arguments are forwarded to a temporary MissionBriefingService
    that holds only a mission_command providing the given mission.
    """
    # Build a small mission command that knows only this mission.
    class _ExplicitMissionCommand:
        def __init__(self, m: Mission):
            self._m = m
        def get_mission(self, mid: str) -> Mission:
            if mid == self._m.mission_id:
                return self._m
            raise MissionNotFoundError(mid)

    service = MissionBriefingService(mission_command=_ExplicitMissionCommand(mission))
    return service.brief(mission.mission_id, **kwargs)
