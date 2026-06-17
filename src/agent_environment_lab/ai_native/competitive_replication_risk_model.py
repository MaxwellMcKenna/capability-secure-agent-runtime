"""
Competitive replication risk model.

Evaluates how difficult it is to replicate a given capability, based on:
- verified history (causal ledger events with verifiers)
- protocol adoption (peer registry)
- reputation (trust)
- private deployments (work packs and stickiness)
- work packs

State transitions are explicitly modelled so later waves can inspect,
replay, or verify them.

Authority, money, side effects, memory, and cross-peer communication
require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.reputation import ReputationLedger


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ReplicationRiskError(Exception):
    """Base exception for replication risk model errors."""


class AuthorityDeniedError(ReplicationRiskError):
    """Raised when the required authority grant is missing or invalid."""


class InvalidAssessmentTransitionError(ReplicationRiskError):
    """Raised when an invalid state transition is attempted."""


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

class AssessmentState(Enum):
    IDLE = "idle"
    IN_PROGRESS = "in_progress"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DENIED = "denied"


VALID_ASSESSMENT_TRANSITIONS = {
    AssessmentState.IDLE: {AssessmentState.IN_PROGRESS, AssessmentState.DENIED},
    AssessmentState.IN_PROGRESS: {AssessmentState.SUCCEEDED, AssessmentState.FAILED, AssessmentState.DENIED},
    AssessmentState.SUCCEEDED: set(),
    AssessmentState.FAILED: set(),
    AssessmentState.DENIED: set(),
}


# ---------------------------------------------------------------------------
# Difficulty categories
# ---------------------------------------------------------------------------

DIFFICULTY_CATEGORIES = frozenset({"Easy", "Moderate", "Hard", "Very Hard"})


def _score_to_category(score: float) -> str:
    if score < 0.3:
        return "Easy"
    elif score < 0.6:
        return "Moderate"
    elif score < 0.9:
        return "Hard"
    else:
        return "Very Hard"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ReplicationRiskAssessment:
    """Result of replicability analysis for a capability."""
    assessment_id: str = ""
    capability: str = ""
    difficulty_score: float = 0.0          # 0 (trivial to clone) to 1 (nearly impossible)
    difficulty_category: str = "Easy"       # Easy, Moderate, Hard, Very Hard
    factors_breakdown: Dict[str, float] = field(default_factory=dict)
    evidence: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    state: str = AssessmentState.IDLE.value      # state machine final state

    def __post_init__(self) -> None:
        if not self.assessment_id:
            self.assessment_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def transition_to(self, new_state: AssessmentState) -> None:
        current = AssessmentState(self.state)
        if new_state not in VALID_ASSESSMENT_TRANSITIONS.get(current, set()):
            raise InvalidAssessmentTransitionError(
                f"Cannot transition assessment from {self.state} to {new_state.value}"
            )
        self.state = new_state.value

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["state"] = self.state
        return data

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ReplicationRiskAssessment:
        return cls(
            assessment_id=d.get("assessment_id", ""),
            capability=d.get("capability", ""),
            difficulty_score=d.get("difficulty_score", 0.0),
            difficulty_category=d.get("difficulty_category", "Easy"),
            factors_breakdown=d.get("factors_breakdown", {}),
            evidence=d.get("evidence", {}),
            created_at=d.get("created_at", ""),
            state=d.get("state", AssessmentState.IDLE.value),
        )


# ---------------------------------------------------------------------------
# Action stub for authority check
# ---------------------------------------------------------------------------

@dataclass
class Action:
    kind: str
    target_id: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# CompetitiveReplicationRiskModel
# ---------------------------------------------------------------------------

class CompetitiveReplicationRiskModel:
    """
    Determines how hard it is to replicate a capability, using live
    ecosystem data (ledger, peer registry, reputation).

    Every data access is guarded by an explicit authority grant.
    All assessments are recorded in the causal ledger.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        peer_registry: PeerRegistry,
        reputation_ledger: Optional[ReputationLedger] = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._peer_registry = peer_registry
        self._reputation_ledger = reputation_ledger

    # ------------------------------------------------------------------
    # Authority helper
    # ------------------------------------------------------------------

    def _require_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        try:
            action = Action(kind=action_kind, target_id=target)
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=action,
                adapter_name="competitive_replication_risk",
            )
            if not decision.allowed:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} denied action {action_kind!r}: {decision.reason}"
                )
        except KeyError:
            raise AuthorityDeniedError(f"Grant {grant_id!r} not found")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate_replication_risk(
        self,
        capability: str,
        grant_id: str,
    ) -> ReplicationRiskAssessment:
        """
        Assess replication difficulty for a capability.

        Requires grant with action ``replication_risk:evaluate``.

        Returns an assessment with state SUCCEEDED (or FAILED/DENIED).
        """
        assessment = ReplicationRiskAssessment(capability=capability, state=AssessmentState.IDLE.value)

        # Check authority (may set DENIED state)
        try:
            self._require_authority(grant_id, "replication_risk:evaluate", capability)
        except AuthorityDeniedError as e:
            assessment.transition_to(AssessmentState.DENIED)
            assessment.evidence = {"error": str(e)}
            self._record_ledger_event(grant_id, assessment, passed=False)
            return assessment

        assessment.transition_to(AssessmentState.IN_PROGRESS)

        try:
            score, breakdown, evidence = self._calculate_risk(capability)
            assessment.difficulty_score = score
            assessment.difficulty_category = _score_to_category(score)
            assessment.factors_breakdown = breakdown
            assessment.evidence = evidence
            assessment.transition_to(AssessmentState.SUCCEEDED)
        except Exception as e:
            assessment.difficulty_score = 0.0
            assessment.factors_breakdown = {}
            assessment.evidence = {"error": str(e)}
            assessment.transition_to(AssessmentState.FAILED)

        # Record into causal ledger
        self._record_ledger_event(grant_id, assessment, passed=(assessment.state == AssessmentState.SUCCEEDED.value))

        return assessment

    # ------------------------------------------------------------------
    # Internal calculation
    # ------------------------------------------------------------------

    def _calculate_risk(self, capability: str) -> tuple[float, Dict[str, float], Dict[str, Any]]:
        """
        Compute replication difficulty score (0-1) and contribution breakdown.

        Factors:
        - history_score: number of ledger events related to capability that have a verifier and passed.
        - adoption_score: how many peers offer the capability.
        - reputation_score: average reputation of agents offering it.
        - work_pack_score: number of work packs related to the capability.

        Each sub-score normalised to [0,1] with a soft cap and then weighted.
        Default weights: history=0.35, adoption=0.25, reputation=0.2, work_packs=0.2.
        """
        # --- history ---
        events = list(self._ledger.replay())
        # filtering: we consider an event related if capability appears in metadata['capability'] or object_ref
        related_events = []
        for e in events:
            if e.metadata.get("capability") == capability or f"ai://{capability}" in str(e.object_ref):
                related_events.append(e)

        verifier_events = [e for e in related_events if e.verifier and e.passed]
        history_count = len(verifier_events)
        # Soft cap: 0 means no history -> 0; 10+ -> 1.0
        history_score = min(history_count / 10.0, 1.0)

        # --- adoption ---
        cards = self._peer_registry.list_cards()
        agents_with_cap = [card for card in cards if capability in card.capabilities]
        adoption_count = len(agents_with_cap)
        # Soft cap: 5+ peers -> 1.0
        adoption_score = min(adoption_count / 5.0, 1.0)

        # --- reputation ---
        rep_scores = []
        if self._reputation_ledger is not None:
            for card in agents_with_cap:
                rep_scores.append(self._reputation_ledger.score(card.agent_id))
        if rep_scores:
            avg_rep = sum(rep_scores) / len(rep_scores)
            # Normalise: assume reputation range [-10, 10]; map to [0,1]
            reputation_score = max(0.0, min(1.0, (avg_rep + 10) / 20.0))
        else:
            reputation_score = 0.0

        # --- work packs ---
        work_pack_events = [e for e in events if "work_pack_id" in e.metadata and capability in e.metadata.get("capability", "")]
        wp_count = len(work_pack_events)
        wp_score = min(wp_count / 5.0, 1.0)

        # weights
        weights = {
            "history": 0.35,
            "adoption": 0.25,
            "reputation": 0.20,
            "work_packs": 0.20,
        }

        breakdown = {
            "history": history_score * weights["history"],
            "adoption": adoption_score * weights["adoption"],
            "reputation": reputation_score * weights["reputation"],
            "work_packs": wp_score * weights["work_packs"],
        }
        total_score = sum(breakdown.values())
        total_score = max(0.0, min(1.0, total_score))

        evidence = {
            "related_events_count": len(related_events),
            "verifier_events_count": history_count,
            "adoption_peers_count": adoption_count,
            "avg_reputation": sum(rep_scores)/len(rep_scores) if rep_scores else 0.0,
            "work_pack_count": wp_count,
        }

        return total_score, breakdown, evidence

    def _record_ledger_event(self, grant_id: str, assessment: ReplicationRiskAssessment, passed: bool) -> None:
        self._ledger.append(
            event_type="replication_risk.evaluated",
            actor_id="competitive_replication_risk_model",
            intent_id=assessment.capability,
            object_ref=f"ai://assessment/{assessment.assessment_id}",
            authority_ref=grant_id,
            evidence=assessment.to_dict(),
            before_state={},
            after_state={"state": assessment.state, "score": assessment.difficulty_score},
            verifier="competitive_replication_risk",
            passed=passed,
            metadata={"grant_id": grant_id, "capability": assessment.capability},
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        pass
