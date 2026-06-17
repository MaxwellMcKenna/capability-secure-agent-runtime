"""
Platform neutrality scorecard for the AI-native substrate.

Scores whether the substrate avoids dependency on one LLM, cloud, app store,
OS, browser, API provider, or payment rail. Models explicit state transitions
via the CausalLedger and requires CapabilityWallet authority for computation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CATEGORIES = frozenset({
    "llm",
    "cloud",
    "app_store",
    "os",
    "browser",
    "api_provider",
    "payment_rail",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PlatformNeutralityError(Exception):
    """Base exception for platform neutrality scorecard errors."""


class AuthorityDeniedError(PlatformNeutralityError):
    """Raised when the required authority grant is missing or denied."""


class InvalidDependenciesError(PlatformNeutralityError):
    """Raised when the dependencies format is invalid."""


# ---------------------------------------------------------------------------
# Action stub (avoids import of models)
# ---------------------------------------------------------------------------


@dataclass
class Action:
    kind: str
    target_id: str


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class PlatformNeutralityScore:
    """Record of a platform neutrality scoring run."""
    score_id: str = ""
    category_scores: Dict[str, float] = field(default_factory=dict)
    overall_score: float = 0.0
    computed_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PlatformNeutralityScore:
        return cls(
            score_id=data.get("score_id", ""),
            category_scores=data.get("category_scores", {}),
            overall_score=float(data.get("overall_score", 0.0)),
            computed_at=data.get("computed_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    import uuid
    return str(uuid.uuid4())


def _score_category(providers: List[str]) -> float:
    """
    Compute neutrality score for a single category based on the number
    of distinct providers used.

    - Empty list means no dependency → score 1.0.
    - List with 1 provider → score 0.0 (locked-in).
    - More providers increase the score, asymptotically approaching 1.0.
    """
    if not providers:
        return 1.0
    n = len(providers)
    if n == 1:
        return 0.0
    return (n - 1) / n


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------


class PlatformNeutralityScorecard:
    """
    Computes platform neutrality scores and records them in a causal ledger.

    Requires explicit authority via a CapabilityWallet grant for the action
    ``platform_neutrality:compute``.

    State transitions (score computations) are modelled as events in the
    causal ledger, enabling later inspection, replay, or verification.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._scores: List[PlatformNeutralityScore] = []

    def compute(
        self,
        grant_id: str,
        dependencies: Dict[str, List[str]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PlatformNeutralityScore:
        """
        Compute a platform neutrality score.

        Args:
            grant_id: Active grant that must authorise ``platform_neutrality:compute``.
            dependencies: Mapping from category (str) to list of provider identifiers
                          used (e.g., cloud → ["aws", "gcp"]).
            metadata: Optional metadata to attach to the score record.

        Returns:
            A PlatformNeutralityScore with per-category and overall scores.

        Raises:
            AuthorityDeniedError: If the grant is missing or does not authorise.
            InvalidDependenciesError: If dependencies format is invalid.
        """
        self._check_authority(grant_id, "platform_neutrality:compute")

        # Validate dependencies
        if not isinstance(dependencies, dict):
            raise InvalidDependenciesError("dependencies must be a dict")
        for category, providers in dependencies.items():
            if category not in CATEGORIES:
                raise InvalidDependenciesError(f"Unknown category {category!r}")
            if not isinstance(providers, list):
                raise InvalidDependenciesError(
                    f"Providers for {category!r} must be a list"
                )
            if not all(isinstance(p, str) for p in providers):
                raise InvalidDependenciesError(
                    f"All providers for {category!r} must be strings"
                )

        # Compute per-category scores
        category_scores: Dict[str, float] = {}
        for category in CATEGORIES:
            providers = dependencies.get(category, [])
            category_scores[category] = _score_category(providers)

        # Overall score = average over categories
        overall = sum(category_scores.values()) / len(CATEGORIES)

        score = PlatformNeutralityScore(
            score_id=_generate_id(),
            category_scores=category_scores,
            overall_score=overall,
            computed_at=_now_iso(),
            metadata=metadata or {},
        )

        # Record in causal ledger
        self._ledger.append(
            event_type="platform_neutrality.score_computed",
            actor_id="platform_neutrality_scorecard",
            intent_id="",
            object_ref=f"ai://platform_neutrality_score/{score.score_id}",
            authority_ref=grant_id,
            evidence={
                "dependencies": dependencies,
                "score": score.to_dict(),
            },
            before_state={},
            after_state={"score_computed": True},
            verifier="platform_neutrality_scorecard",
            passed=True,
            metadata={"grant_id": grant_id, **score.metadata},
        )

        self._scores.append(score)
        return score

    def latest_score(self) -> Optional[PlatformNeutralityScore]:
        """Return the most recently computed score, if any."""
        if not self._scores:
            return None
        return self._scores[-1]

    def history(self) -> List[PlatformNeutralityScore]:
        """Return all computed scores in order."""
        return list(self._scores)

    def replay_from_ledger(self) -> List[PlatformNeutralityScore]:
        """
        Reconstruct score history from the causal ledger.
        Extracts scores from all completed ``platform_neutrality.score_computed`` events.
        """
        events = self._ledger.replay()
        scores: List[PlatformNeutralityScore] = []
        for event in events:
            if event.event_type == "platform_neutrality.score_computed":
                evidence = event.evidence
                if isinstance(evidence, dict) and "score" in evidence:
                    score_data = evidence["score"]
                    scores.append(PlatformNeutralityScore.from_dict(score_data))
        return scores

    def _check_authority(self, grant_id: str, action_kind: str) -> None:
        """
        Verify the grant authorises the action.

        Uses the wallet's ``authorize_action``.  This implementation mirrors the
        authority-check pattern used elsewhere in the ai_native package.
        """
        try:
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=Action(kind=action_kind, target_id="platform_neutrality_scorecard"),
                adapter_name="platform_neutrality_scorecard",
            )
            if not decision.allowed:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} denied action {action_kind!r}: {decision.reason}"
                )
        except KeyError:
            raise AuthorityDeniedError(f"Grant {grant_id!r} not found")

    def close(self) -> None:
        """Release resources (no-op – ownership lies with the caller)."""
        pass
