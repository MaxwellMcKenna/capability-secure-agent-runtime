"""
Next-wedge recommender for the AI-native substrate.

Selects the highest-leverage next wedge to build, based on proof,
usefulness, moat, difficulty, cost, and remaining gaps.

The recommendation is authority-gated: a valid capability grant with
action ``wedge_recommend:compute`` is required.  The recommendation is
recorded in the causal ledger for inspection, replay, and verification.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, List, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LEVERAGE_EPSILON = 0.01  # prevent division by zero

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class WedgeRecommenderError(Exception):
    """Base exception for wedge recommender errors."""


class NoWedgesError(WedgeRecommenderError):
    """Raised when no wedges are provided for evaluation."""


class AuthorityDeniedError(WedgeRecommenderError):
    """Raised when the caller lacks authority to compute a recommendation."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# WedgeOption
# ---------------------------------------------------------------------------


@dataclass
class WedgeOption:
    """A candidate wedge (area of work) with scores on key dimensions.

    Scores are in [0.0, 1.0]:
        proof_score:      How well proven/tested the wedge already is.
        usefulness_score:   Expected business/user value if built.
        moat_score:       Contribution to competitive moat.
        difficulty_score:  Implementation difficulty (higher = harder / more risky).
        cost_score:       Resource cost (higher = more expensive).
    """
    wedge_id: str = ""
    name: str = ""
    description: str = ""
    proof_score: float = 0.0
    usefulness_score: float = 0.0
    moat_score: float = 0.0
    difficulty_score: float = 0.5
    cost_score: float = 0.5
    remaining_gaps: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.wedge_id:
            self.wedge_id = _generate_id()
        self._clamp_scores()

    def _clamp_scores(self) -> None:
        self.proof_score = max(0.0, min(1.0, self.proof_score))
        self.usefulness_score = max(0.0, min(1.0, self.usefulness_score))
        self.moat_score = max(0.0, min(1.0, self.moat_score))
        self.difficulty_score = max(0.0, min(1.0, self.difficulty_score))
        self.cost_score = max(0.0, min(1.0, self.cost_score))


# ---------------------------------------------------------------------------
# WedgeRecommendation
# ---------------------------------------------------------------------------


@dataclass
class WedgeRecommendation:
    """Result of a next-wedge evaluation."""
    chosen_wedge_id: str
    reason: str
    leverage_scores: dict  # wedge_id -> float
    recommendation_id: str = ""
    metadata: dict = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.recommendation_id:
            self.recommendation_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> WedgeRecommendation:
        return cls(
            recommendation_id=data.get("recommendation_id", ""),
            chosen_wedge_id=data["chosen_wedge_id"],
            reason=data["reason"],
            leverage_scores=data.get("leverage_scores", {}),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
        )


# ---------------------------------------------------------------------------
# NextWedgeRecommender
# ---------------------------------------------------------------------------


class NextWedgeRecommender:
    """
    Recommends the highest-leverage wedge to build next.

    Requires explicit authority (``wedge_recommend:compute`` action) because
    the recommendation influences resource allocation and roadmap priority,
    which are side-effectful decisions.
    """

    def __init__(self, ledger: Optional[CausalLedger] = None) -> None:
        self._ledger = ledger

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        wedge_options: List[WedgeOption],
        grant_id: str,
        wallet: CapabilityWallet,
    ) -> WedgeRecommendation:
        """
        Select the highest-leverage wedge from the given options.

        Args:
            wedge_options: Candidate wedges with dimensions scored.
            grant_id: A valid grant ID that must authorise ``wedge_recommend:compute``.
            wallet: The capability wallet used to check authorisation.

        Returns:
            A WedgeRecommendation naming the chosen wedge and all leverage scores.

        Raises:
            NoWedgesError: If wedge_options is empty.
            AuthorityDeniedError: If the grant does not allow the compute action.
        """
        if not wedge_options:
            raise NoWedgesError("No wedge options provided")

        self._require_authority(grant_id, wallet)

        scores: dict[str, float] = {}
        for opt in wedge_options:
            scores[opt.wedge_id] = self._compute_leverage(opt)

        # Select the wedge with the highest leverage score.
        best_id = max(scores, key=scores.get)
        best_score = scores[best_id]

        chosen = next((o for o in wedge_options if o.wedge_id == best_id), None)
        if chosen is None:
            # Should never happen
            raise NoWedgesError("Selected wedge not found in options")

        reason = (
            f"Highest leverage score ({best_score:.4f}): "
            f"proof={chosen.proof_score:.2f} usefulness={chosen.usefulness_score:.2f} "
            f"moat={chosen.moat_score:.2f} difficulty={chosen.difficulty_score:.2f} "
            f"cost={chosen.cost_score:.2f}"
        )

        recommendation = WedgeRecommendation(
            chosen_wedge_id=best_id,
            reason=reason,
            leverage_scores=scores,
        )

        self._record_event(recommendation, grant_id, wallet)

        return recommendation

    @staticmethod
    def _compute_leverage(option: WedgeOption) -> float:
        """
        Compute a leverage score where higher is better.

        Leverage = (proof + usefulness + moat) / (difficulty + cost + epsilon)
        """
        numerator = option.proof_score + option.usefulness_score + option.moat_score
        denominator = option.difficulty_score + option.cost_score + LEVERAGE_EPSILON
        return numerator / denominator

    # ------------------------------------------------------------------
    # Authority
    # ------------------------------------------------------------------

    @staticmethod
    def _require_authority(grant_id: str, wallet: CapabilityWallet) -> None:
        """Verify that the grant authorises ``wedge_recommend:compute``."""
        # First ensure the grant exists.
        try:
            wallet.require(grant_id)
        except Exception as e:
            raise AuthorityDeniedError(f"Grant {grant_id!r} not valid: {e}") from e

        # Then check the specific action.
        decision = wallet.authorize_action(
            grant_id=grant_id,
            action=_make_action("wedge_recommend:compute", "next_wedge_recommender"),
            adapter_name="next_wedge_recommender",
        )
        if not decision.allowed:
            raise AuthorityDeniedError(
                f"Grant {grant_id!r} denied wedge recommendation: {decision.reason}"
            )

    # ------------------------------------------------------------------
    # Causal event recording
    # ------------------------------------------------------------------

    def _record_event(
        self,
        recommendation: WedgeRecommendation,
        grant_id: str,
        wallet: CapabilityWallet,
    ) -> None:
        if self._ledger is None:
            return
        self._ledger.append(
            event_type="next_wedge.recommended",
            actor_id="next_wedge_recommender",
            intent_id="",
            object_ref=f"ai://wedge_recommendation/{recommendation.recommendation_id}",
            authority_ref=grant_id,
            evidence=recommendation.to_dict(),
            before_state={},
            after_state={"chosen_wedge_id": recommendation.chosen_wedge_id},
            verifier="next_wedge_recommender",
            passed=True,
            metadata={"grant_id": grant_id},
        )

    # ------------------------------------------------------------------
    # Gap report → wedge options conversion
    # ------------------------------------------------------------------

    @staticmethod
    def from_gap_report(
        gap_report: Any,  # expected to be GapReport from m1_grand_demo_and_failure_report
        score_overrides: Optional[dict[str, dict[str, float]]] = None,
    ) -> List[WedgeOption]:
        """
        Convert a M1 gap report into a list of WedgeOption instances.

        Each GapArea in the report becomes a candidate wedge.  Scores are
        derived from the gap's severity and description using built-in
        heuristics unless overridden via *score_overrides*.

        *score_overrides* maps ``gap.area`` (str) to a dict with one or more
        of ``proof_score``, ``usefulness_score``, ``moat_score``,
        ``difficulty_score``, ``cost_score``.
        """
        wedges: list[WedgeOption] = []
        overrides = score_overrides or {}

        # Avoid a heavy import at module level; we rely on the caller
        # passing an object with a .gaps attribute (list of dicts/GapArea).
        for gap in getattr(gap_report, "gaps", []):
            # The gap may be a dict (from serialised report) or a GapArea dataclass.
            if isinstance(gap, dict):
                area = gap.get("area", "")
                description = gap.get("description", "")
                severity = gap.get("severity", "medium")
            else:
                area = getattr(gap, "area", "")
                description = getattr(gap, "description", "")
                severity = getattr(gap, "severity", "medium")

            if not area:
                continue

            # Default score mapping based on severity and area keywords
            scores = NextWedgeRecommender._default_gap_scores(area, severity, description)

            # Apply overrides
            override = overrides.get(area, {})
            for key in ("proof_score", "usefulness_score", "moat_score",
                        "difficulty_score", "cost_score"):
                if key in override:
                    scores[key] = override[key]

            wedge = WedgeOption(
                name=area,
                description=description,
                proof_score=scores.get("proof_score", 0.2),
                usefulness_score=scores.get("usefulness_score", 0.5),
                moat_score=scores.get("moat_score", 0.5),
                difficulty_score=scores.get("difficulty_score", 0.5),
                cost_score=scores.get("cost_score", 0.5),
                remaining_gaps=[description],
            )
            wedges.append(wedge)

        return wedges

    @staticmethod
    def _default_gap_scores(
        area: str,
        severity: str,
        description: str,
    ) -> dict[str, float]:
        """Heuristic default scores for a gap area.

        - High severity → high usefulness, high moat (fixing it yields big leverage).
        - "acceptance", "mission", "teleportation", "real_model_inference",
          "cross_peer_replay_verification", "recovery_and_cleanup" are
          especially moat-worthy.
        - Proof typically low because the area is currently a gap.
        - Difficulty and cost are moderate by default, but some keywords
          indicate higher complexity.
        """
        # Base scores by severity
        severity_map = {
            "critical": (0.9, 0.9, 0.9),  # usefulness, moat, (proof still low)
            "high": (0.8, 0.8, 0.7),
            "medium": (0.6, 0.6, 0.6),
            "low": (0.4, 0.4, 0.4),
        }
        usefulness, moat, _ = severity_map.get(severity, (0.5, 0.5, 0.5))
        proof = 0.2  # default low because it's a gap

        # Adjust moat upward for areas known to be AI‑native computer moat
        moat_keywords = [
            "state_teleportation", "cross_peer_replay", "real_model_inference",
            "recovery_and_cleanup", "enterprise_mesh", "third_party",
            "security_scor", "moat_metrics", "authority_integrity",
        ]
        for kw in moat_keywords:
            if kw in area:
                moat = max(moat, 0.85)
                break

        # Some areas are more complex
        hard_keywords = [
            "real_model_inference", "cross_peer_replay_verification",
            "economic_incentive_alignment", "enterprise_mesh",
        ]
        difficulty = 0.7 if any(kw in area for kw in hard_keywords) else 0.5
        cost = difficulty  # rough match

        return {
            "proof_score": proof,
            "usefulness_score": usefulness,
            "moat_score": moat,
            "difficulty_score": difficulty,
            "cost_score": cost,
        }


# ---------------------------------------------------------------------------
# Action stub for wallet authorization
# ---------------------------------------------------------------------------


@dataclass
class _Action:
    kind: str
    target_id: str


def _make_action(kind: str, target_id: str) -> _Action:
    return _Action(kind=kind, target_id=target_id)
