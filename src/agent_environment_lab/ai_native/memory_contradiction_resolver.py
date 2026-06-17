"""
Memory Contradiction Resolver: detect conflicting claims in memory and resolve them
by evidence, confidence, recency, trust domain, or human review.

Models state transitions explicitly so later waves can inspect, replay, or verify.

Part of DS-274 (Memory As Operating Substrate wave).
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .causal_memory_graph import CausalMemoryGraph, MemoryNode, Provenance


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ContradictionDetectionError(Exception):
    """Base exception for contradiction detection errors."""
    pass

class ContradictionResolutionError(Exception):
    """Base exception for contradiction resolution errors."""
    pass

class NoContradictionsFoundError(ContradictionDetectionError):
    """Raised when no contradictions are detected (kept for compatibility, but not raised internally)."""
    pass

class ResolutionStrategyNotFoundError(ContradictionResolutionError):
    """Raised when an unknown resolution strategy is used."""
    pass

class ResolutionDeferredError(ContradictionResolutionError):
    """Raised when resolution is deferred to human review."""
    def __init__(self, contradiction_id: str, reason: str):
        self.contradiction_id = contradiction_id
        super().__init__(f"Resolution deferred for contradiction {contradiction_id}: {reason}")

class InsufficientEvidenceError(ContradictionResolutionError):
    """Raised when evidence is insufficient to resolve."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ResolutionStrategy(str, Enum):
    """Strategies for resolving a contradiction between two memory nodes."""
    HIGHEST_CONFIDENCE = "highest_confidence"   # choose the node with higher confidence
    MOST_RECENT = "most_recent"                 # choose the node with later created_at
    TRUST_DOMAIN = "trust_domain"               # choose based on trust weights of authority domains
    EVIDENCE = "evidence"                        # choose based on evidence weight (from metadata)
    HUMAN_REVIEW = "human_review"               # always defer to human review
    AUTO_RESOLVE = "auto_resolve"               # attempt sequential resolution automatically


class ResolutionOutcomeKind(str, Enum):
    """Kind of resolution outcome."""
    RESOLVED = "resolved"           # contradiction resolved, chosen node returned
    DEFERRED = "deferred"           # require human review
    AMBIGUOUS = "ambiguous"         # multiple candidates with equal strength
    NO_OP = "no_op"                 # no action taken (e.g., no contradiction)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class Contradiction:
    """A detected contradiction between two memory nodes."""
    contradiction_id: str
    subject: str                    # the claim key that identifies the fact
    node_a: MemoryNode
    node_b: MemoryNode
    claim_a: Any                    # the value in node_a for the subject
    claim_b: Any                    # the value in node_b for the subject
    confidence_a: float
    confidence_b: float
    detected_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.detected_at:
            self.detected_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contradiction_id": self.contradiction_id,
            "subject": self.subject,
            "node_a_id": self.node_a.node_id,
            "node_b_id": self.node_b.node_id,
            "claim_a": self.claim_a,
            "claim_b": self.claim_b,
            "confidence_a": self.confidence_a,
            "confidence_b": self.confidence_b,
            "detected_at": self.detected_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], nodes: Dict[str, MemoryNode]) -> Contradiction:
        """Reconstruct a Contradiction from a dict, needing the original MemoryNode objects."""
        node_a = nodes[data["node_a_id"]]
        node_b = nodes[data["node_b_id"]]
        return cls(
            contradiction_id=data["contradiction_id"],
            subject=data["subject"],
            node_a=node_a,
            node_b=node_b,
            claim_a=data["claim_a"],
            claim_b=data["claim_b"],
            confidence_a=data["confidence_a"],
            confidence_b=data["confidence_b"],
            detected_at=data["detected_at"],
            metadata=data["metadata"],
        )


@dataclass
class ResolutionOutcome:
    """Result of resolving a contradiction."""
    outcome: ResolutionOutcomeKind
    contradiction_id: str
    chosen_node: Optional[MemoryNode] = None
    reason: str = ""
    deferred_reason: Optional[str] = None
    strategy_used: Optional[str] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def requires_human_review(self) -> bool:
        return self.outcome == ResolutionOutcomeKind.DEFERRED

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "outcome": self.outcome.value,
            "contradiction_id": self.contradiction_id,
            "reason": self.reason,
            "deferred_reason": self.deferred_reason,
            "strategy_used": self.strategy_used,
            "evidence": self.evidence,
        }
        if self.chosen_node:
            result["chosen_node_id"] = self.chosen_node.node_id
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any], nodes: Optional[Dict[str, MemoryNode]] = None) -> ResolutionOutcome:
        """Reconstruct from dict, optionally resolving node objects if available."""
        node = None
        if data.get("chosen_node_id") and nodes:
            node = nodes.get(data["chosen_node_id"])
        return cls(
            outcome=ResolutionOutcomeKind(data["outcome"]),
            contradiction_id=data["contradiction_id"],
            chosen_node=node,
            reason=data.get("reason", ""),
            deferred_reason=data.get("deferred_reason"),
            strategy_used=data.get("strategy_used"),
            evidence=data.get("evidence", {}),
        )


@dataclass
class ResolutionPolicy:
    """Policy configuration for contradiction resolution."""
    confidence_threshold: float = 0.5                # minimum confidence to consider for contradictions
    auto_resolve_strategies: List[ResolutionStrategy] = field(default_factory=lambda: [
        ResolutionStrategy.HIGHEST_CONFIDENCE,
        ResolutionStrategy.MOST_RECENT,
    ])
    trust_weights: Dict[str, float] = field(default_factory=dict)  # authority_ref -> weight
    evidence_weight_key: str = "evidence_score"      # key in evidence to compare evidence-based resolution
    require_capability_for_auto_resolve: bool = False  # if True, auto-resolve needs a capability proof
    default_subject_key: str = "subject"             # key in memory node content to identify claim subject

    def to_dict(self) -> Dict[str, Any]:
        return {
            "confidence_threshold": self.confidence_threshold,
            "auto_resolve_strategies": [s.value for s in self.auto_resolve_strategies],
            "trust_weights": self.trust_weights,
            "evidence_weight_key": self.evidence_weight_key,
            "require_capability_for_auto_resolve": self.require_capability_for_auto_resolve,
            "default_subject_key": self.default_subject_key,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ResolutionPolicy:
        strategies_raw = data.get("auto_resolve_strategies", [])
        strategies = [ResolutionStrategy(s) for s in strategies_raw]
        return cls(
            confidence_threshold=data.get("confidence_threshold", 0.5),
            auto_resolve_strategies=strategies,
            trust_weights=data.get("trust_weights", {}),
            evidence_weight_key=data.get("evidence_weight_key", "evidence_score"),
            require_capability_for_auto_resolve=data.get("require_capability_for_auto_resolve", False),
            default_subject_key=data.get("default_subject_key", "subject"),
        )


# ---------------------------------------------------------------------------
# Contradiction Resolver
# ---------------------------------------------------------------------------


class MemoryContradictionResolver:
    """
    Detect and resolve conflicting claims in a CausalMemoryGraph.

    State transitions:
        1. Detect contradictions by grouping nodes with the same subject claim key
           and different values, both with confidence >= threshold.
        2. Resolve each contradiction using a defined strategy (or auto-resolve sequence)
           producing a ResolutionOutcome that selects one node or defers to human review.
        3. The outcome is logged and can be inspected, replayed, or verified.
    """

    def __init__(
        self,
        memory_graph: CausalMemoryGraph,
        policy: Optional[ResolutionPolicy] = None,
    ) -> None:
        self._graph = memory_graph
        self._policy = policy or ResolutionPolicy()

    def detect_contradictions(
        self,
        subject_key: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> List[Contradiction]:
        """
        Find all pairs of memory nodes that claim conflicting values for the same subject.

        Args:
            subject_key: The content key identifying the claim subject.
                         Defaults to policy.default_subject_key.
            confidence_threshold: Minimum confidence required for both nodes.
                                  Defaults to policy.confidence_threshold.

        Returns:
            List of Contradiction objects (empty if none).

        Raises:
            ContradictionDetectionError: If detection fails due to a configuration problem.
        """
        key = subject_key or self._policy.default_subject_key
        threshold = confidence_threshold or self._policy.confidence_threshold

        nodes = self._graph.list_nodes()
        if not nodes:
            return []   # empty graph, no contradictions

        # Group nodes by subject claim
        subjects: Dict[str, List[MemoryNode]] = {}
        for node in nodes:
            if node.confidence < threshold:
                continue
            subject = node.content.get(key)
            if subject is not None:
                subjects.setdefault(subject, []).append(node)

        contradictions: List[Contradiction] = []
        for subject, node_list in subjects.items():
            # Compare each pair
            for i in range(len(node_list)):
                for j in range(i + 1, len(node_list)):
                    node_a = node_list[i]
                    node_b = node_list[j]
                    # Values must differ to be a contradiction
                    val_a = node_a.content.get(key)
                    val_b = node_b.content.get(key)
                    # Also check that the overall content differs (not just the subject)
                    if _content_differs(node_a.content, node_b.content, key):
                        c = Contradiction(
                            contradiction_id=_generate_id(),
                            subject=subject,
                            node_a=node_a,
                            node_b=node_b,
                            claim_a=val_a,
                            claim_b=val_b,
                            confidence_a=node_a.confidence,
                            confidence_b=node_b.confidence,
                        )
                        contradictions.append(c)

        return contradictions

    def resolve(
        self,
        contradiction: Contradiction,
        strategy: ResolutionStrategy,
        *,
        trust_weights: Optional[Dict[str, float]] = None,
        evidence: Optional[Dict[str, Any]] = None,
        capability: Optional[Dict[str, Any]] = None,
    ) -> ResolutionOutcome:
        """
        Resolve a contradiction using a specific strategy.

        Args:
            contradiction: The contradiction to resolve.
            strategy: The resolution strategy to apply.
            trust_weights: Optional mapping of authority_ref to weight for TRUST_DOMAIN strategy.
            evidence: Optional additional evidence for EVIDENCE strategy.
            capability: Optional capability proof required if policy mandates it.

        Returns:
            ResolutionOutcome indicating the chosen node or deferral.

        Raises:
            ContradictionResolutionError: If the strategy fails or cannot produce a result.
        """
        # Check capability requirement if auto-resolving
        if self._policy.require_capability_for_auto_resolve and strategy != ResolutionStrategy.HUMAN_REVIEW:
            if not capability:
                return ResolutionOutcome(
                    outcome=ResolutionOutcomeKind.DEFERRED,
                    contradiction_id=contradiction.contradiction_id,
                    reason="Auto-resolve requires capability proof but none provided",
                    strategy_used=strategy.value,
                )

        if strategy == ResolutionStrategy.HIGHEST_CONFIDENCE:
            return self._resolve_by_confidence(contradiction)
        elif strategy == ResolutionStrategy.MOST_RECENT:
            return self._resolve_by_recency(contradiction)
        elif strategy == ResolutionStrategy.TRUST_DOMAIN:
            if not trust_weights:
                trust_weights = self._policy.trust_weights
            return self._resolve_by_trust(contradiction, trust_weights)
        elif strategy == ResolutionStrategy.EVIDENCE:
            return self._resolve_by_evidence(contradiction, evidence)
        elif strategy == ResolutionStrategy.HUMAN_REVIEW:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.DEFERRED,
                contradiction_id=contradiction.contradiction_id,
                reason="Explicitly deferred to human review",
                strategy_used=strategy.value,
            )
        elif strategy == ResolutionStrategy.AUTO_RESOLVE:
            return self._auto_resolve(contradiction, trust_weights, capability)
        else:
            raise ResolutionStrategyNotFoundError(f"Unknown strategy: {strategy}")

    def resolve_all(
        self,
        contradictions: List[Contradiction],
        strategy: ResolutionStrategy = ResolutionStrategy.AUTO_RESOLVE,
        **kwargs,
    ) -> List[ResolutionOutcome]:
        """Resolve a list of contradictions, returning outcomes for each."""
        return [self.resolve(c, strategy, **kwargs) for c in contradictions]

    # -----------------------------------------------------------------------
    # Internal resolution methods
    # -----------------------------------------------------------------------

    def _resolve_by_confidence(self, c: Contradiction) -> ResolutionOutcome:
        if c.confidence_a > c.confidence_b:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.RESOLVED,
                contradiction_id=c.contradiction_id,
                chosen_node=c.node_a,
                reason=f"Higher confidence: {c.confidence_a} > {c.confidence_b}",
                strategy_used=ResolutionStrategy.HIGHEST_CONFIDENCE.value,
            )
        elif c.confidence_b > c.confidence_a:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.RESOLVED,
                contradiction_id=c.contradiction_id,
                chosen_node=c.node_b,
                reason=f"Higher confidence: {c.confidence_b} > {c.confidence_a}",
                strategy_used=ResolutionStrategy.HIGHEST_CONFIDENCE.value,
            )
        else:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.AMBIGUOUS,
                contradiction_id=c.contradiction_id,
                reason="Equal confidence, cannot resolve by confidence",
                strategy_used=ResolutionStrategy.HIGHEST_CONFIDENCE.value,
            )

    def _resolve_by_recency(self, c: Contradiction) -> ResolutionOutcome:
        def _parse_dt(dt_str: str) -> datetime:
            try:
                return datetime.fromisoformat(dt_str)
            except ValueError:
                return datetime.min.replace(tzinfo=timezone.utc)

        t_a = _parse_dt(c.node_a.created_at)
        t_b = _parse_dt(c.node_b.created_at)
        if t_a > t_b:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.RESOLVED,
                contradiction_id=c.contradiction_id,
                chosen_node=c.node_a,
                reason=f"More recent: {c.node_a.created_at} > {c.node_b.created_at}",
                strategy_used=ResolutionStrategy.MOST_RECENT.value,
            )
        elif t_b > t_a:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.RESOLVED,
                contradiction_id=c.contradiction_id,
                chosen_node=c.node_b,
                reason=f"More recent: {c.node_b.created_at} > {c.node_a.created_at}",
                strategy_used=ResolutionStrategy.MOST_RECENT.value,
            )
        else:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.AMBIGUOUS,
                contradiction_id=c.contradiction_id,
                reason="Equal recency, cannot resolve",
                strategy_used=ResolutionStrategy.MOST_RECENT.value,
            )

    def _resolve_by_trust(
        self,
        c: Contradiction,
        weights: Dict[str, float],
    ) -> ResolutionOutcome:
        """
        Resolve by trust domain weight using provenance.authority_ref.
        Higher weight wins.
        """
        trust_a = weights.get(c.node_a.provenance.authority_ref, 0.0)
        trust_b = weights.get(c.node_b.provenance.authority_ref, 0.0)
        if trust_a > trust_b:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.RESOLVED,
                contradiction_id=c.contradiction_id,
                chosen_node=c.node_a,
                reason=f"Higher trust weight: {trust_a} > {trust_b}",
                strategy_used=ResolutionStrategy.TRUST_DOMAIN.value,
            )
        elif trust_b > trust_a:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.RESOLVED,
                contradiction_id=c.contradiction_id,
                chosen_node=c.node_b,
                reason=f"Higher trust weight: {trust_b} > {trust_a}",
                strategy_used=ResolutionStrategy.TRUST_DOMAIN.value,
            )
        else:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.AMBIGUOUS,
                contradiction_id=c.contradiction_id,
                reason="Equal trust weights, cannot resolve",
                strategy_used=ResolutionStrategy.TRUST_DOMAIN.value,
            )

    def _resolve_by_evidence(
        self,
        c: Contradiction,
        extra_evidence: Optional[Dict[str, Any]] = None,
    ) -> ResolutionOutcome:
        """Resolve by comparing evidence scores from provenance.metadata or extra evidence."""
        key = self._policy.evidence_weight_key
        score_a = 0.0
        score_b = 0.0
        # Look in node provenance metadata
        score_a = float(c.node_a.provenance.metadata.get(key, 0.0))
        score_b = float(c.node_b.provenance.metadata.get(key, 0.0))
        # If extra evidence provided, maybe override
        if extra_evidence:
            if "evidence_score" in extra_evidence:
                # simple override; could be per-node in real impl
                pass  # placeholder

        if score_a > score_b:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.RESOLVED,
                contradiction_id=c.contradiction_id,
                chosen_node=c.node_a,
                reason=f"Stronger evidence: {score_a} > {score_b}",
                strategy_used=ResolutionStrategy.EVIDENCE.value,
                evidence={"score_a": score_a, "score_b": score_b},
            )
        elif score_b > score_a:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.RESOLVED,
                contradiction_id=c.contradiction_id,
                chosen_node=c.node_b,
                reason=f"Stronger evidence: {score_b} > {score_a}",
                strategy_used=ResolutionStrategy.EVIDENCE.value,
                evidence={"score_a": score_a, "score_b": score_b},
            )
        else:
            return ResolutionOutcome(
                outcome=ResolutionOutcomeKind.AMBIGUOUS,
                contradiction_id=c.contradiction_id,
                reason="Equal evidence scores, cannot resolve",
                strategy_used=ResolutionStrategy.EVIDENCE.value,
                evidence={"score_a": score_a, "score_b": score_b},
            )

    def _auto_resolve(
        self,
        contradiction: Contradiction,
        trust_weights: Optional[Dict[str, float]] = None,
        capability: Optional[Dict[str, Any]] = None,
    ) -> ResolutionOutcome:
        """
        Attempt sequential resolution using strategies from policy.auto_resolve_strategies.
        If any strategy yields a definitive result, use it; otherwise defer to human review.
        """
        strategies = self._policy.auto_resolve_strategies
        last_outcome: Optional[ResolutionOutcome] = None
        for strategy in strategies:
            if strategy == ResolutionStrategy.HUMAN_REVIEW or strategy == ResolutionStrategy.AUTO_RESOLVE:
                continue
            try:
                outcome = self.resolve(
                    contradiction,
                    strategy,
                    trust_weights=trust_weights,
                    capability=capability,
                )
                if outcome.outcome == ResolutionOutcomeKind.RESOLVED:
                    # Successfully resolved
                    return outcome
                # Track ambiguous outcomes for later
                last_outcome = outcome
            except ContradictionResolutionError:
                continue

        # If we reached here, no strategy resolved definitively; defer to human review
        return ResolutionOutcome(
            outcome=ResolutionOutcomeKind.DEFERRED,
            contradiction_id=contradiction.contradiction_id,
            reason="Auto-resolve fell through all strategies, deferred to human review",
            strategy_used="auto_resolve",
            evidence={
                "attempted_strategies": [s.value for s in strategies if s != ResolutionStrategy.HUMAN_REVIEW],
                "last_ambiguous": last_outcome.reason if last_outcome else None,
            },
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _content_differs(content_a: Dict[str, Any], content_b: Dict[str, Any], subject_key: str) -> bool:
    """Check if two content dicts differ ignoring timestamps and metadata keys, but keep subject.

    Simplistic: compare the dicts after removing known meta keys like 'timestamp', 'created', etc.
    This can be extended.
    """
    meta_keys = {"timestamp", "created", "created_at", "updated_at", "metadata"}
    a_stripped = {k: v for k, v in content_a.items() if k not in meta_keys}
    b_stripped = {k: v for k, v in content_b.items() if k not in meta_keys}
    return a_stripped != b_stripped


__all__ = [
    "Contradiction",
    "ResolutionOutcome",
    "ResolutionOutcomeKind",
    "ResolutionPolicy",
    "ResolutionStrategy",
    "ContradictionDetectionError",
    "ContradictionResolutionError",
    "NoContradictionsFoundError",
    "ResolutionStrategyNotFoundError",
    "ResolutionDeferredError",
    "InsufficientEvidenceError",
    "MemoryContradictionResolver",
]
