"""
Tests for the memory contradiction resolver.
"""

import pytest
from datetime import datetime, timezone

from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    MemoryNode,
    NodeType,
    Provenance,
)
from agent_environment_lab.ai_native.memory_contradiction_resolver import (
    MemoryContradictionResolver,
    ResolutionPolicy,
    ResolutionStrategy,
    ResolutionOutcomeKind,
    NoContradictionsFoundError,
    Contradiction,
    ResolutionOutcome,
)


def _make_provenance(source="test", authority="test_authority"):
    return Provenance(
        source=source,
        event_id="evt-1",
        actor_id="actor-1",
        authority_ref=authority,
    )


def _make_node(node_id, content, confidence=0.9, authority="trust_a", created_at=None):
    if created_at is None:
        created_at = "2024-01-01T00:00:00Z"
    return MemoryNode(
        node_id=node_id,
        node_type=NodeType.BELIEF,
        label=f"Claim {node_id}",
        content=content,
        provenance=Provenance(
            source="test",
            event_id=f"evt-{node_id}",
            actor_id="actor-1",
            authority_ref=authority,
        ),
        confidence=confidence,
        created_at=created_at,
    )


class TestMemoryContradictionResolver:

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def test_detect_contradictions_basic(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, confidence=0.8)
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, confidence=0.9)
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)

        contradictions = resolver.detect_contradictions()
        assert len(contradictions) == 1
        c = contradictions[0]
        assert c.subject == "color"
        assert c.node_a.node_id in ("a", "b")
        assert c.node_b.node_id in ("a", "b")

    def test_no_contradiction_if_same_value(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"})
        node_b = _make_node("b", {"subject": "color", "value": "red"})
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)

        contradictions = resolver.detect_contradictions()
        assert contradictions == []

    def test_no_contradiction_below_threshold(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, confidence=0.4)
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, confidence=0.3)
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)

        contradictions = resolver.detect_contradictions(confidence_threshold=0.6)
        assert contradictions == []

    def test_empty_graph_returns_empty(self):
        graph = CausalMemoryGraph()
        resolver = MemoryContradictionResolver(graph)
        contradictions = resolver.detect_contradictions()
        assert contradictions == []

    def test_multiple_contradictions_different_subjects(self):
        graph = CausalMemoryGraph()
        nodes = [
            _make_node("a1", {"subject": "color", "value": "red"}, confidence=0.8),
            _make_node("a2", {"subject": "color", "value": "blue"}, confidence=0.9),
            _make_node("b1", {"subject": "size", "value": 10}, confidence=0.7),
            _make_node("b2", {"subject": "size", "value": 20}, confidence=0.8),
        ]
        for n in nodes:
            graph.add_node(*_args_from_node(n))
        resolver = MemoryContradictionResolver(graph)
        contradictions = resolver.detect_contradictions()
        assert len(contradictions) == 2
        subjects = {c.subject for c in contradictions}
        assert subjects == {"color", "size"}

    def test_three_nodes_same_subject_multiple_pairs(self):
        graph = CausalMemoryGraph()
        nodes = [
            _make_node("a", {"subject": "color", "value": "red"}, confidence=0.8),
            _make_node("b", {"subject": "color", "value": "blue"}, confidence=0.9),
            _make_node("c", {"subject": "color", "value": "green"}, confidence=0.7),
        ]
        for n in nodes:
            graph.add_node(*_args_from_node(n))
        resolver = MemoryContradictionResolver(graph)
        contradictions = resolver.detect_contradictions()
        # Should be 3 pairs: a-b, a-c, b-c
        assert len(contradictions) == 3

    # ------------------------------------------------------------------
    # Resolution by confidence
    # ------------------------------------------------------------------

    def test_resolve_by_confidence_chooses_higher(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, confidence=0.8)
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, confidence=0.9)
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)
        contradiction = resolver.detect_contradictions()[0]
        outcome = resolver.resolve(contradiction, ResolutionStrategy.HIGHEST_CONFIDENCE)
        assert outcome.outcome == ResolutionOutcomeKind.RESOLVED
        assert outcome.chosen_node.node_id == "b"

    def test_resolve_by_confidence_equal(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, confidence=0.8)
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, confidence=0.8)
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)
        contradiction = resolver.detect_contradictions()[0]
        outcome = resolver.resolve(contradiction, ResolutionStrategy.HIGHEST_CONFIDENCE)
        assert outcome.outcome == ResolutionOutcomeKind.AMBIGUOUS

    # ------------------------------------------------------------------
    # Resolution by recency
    # ------------------------------------------------------------------

    def test_resolve_by_recency_chooses_newer(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, created_at="2024-01-01T00:00:00Z")
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, created_at="2024-01-02T00:00:00Z")
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)
        contradiction = resolver.detect_contradictions()[0]
        outcome = resolver.resolve(contradiction, ResolutionStrategy.MOST_RECENT)
        assert outcome.outcome == ResolutionOutcomeKind.RESOLVED
        assert outcome.chosen_node.node_id == "b"

    def test_resolve_by_recency_equal(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, created_at="2024-01-01T00:00:00Z")
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, created_at="2024-01-01T00:00:00Z")
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)
        contradiction = resolver.detect_contradictions()[0]
        outcome = resolver.resolve(contradiction, ResolutionStrategy.MOST_RECENT)
        assert outcome.outcome == ResolutionOutcomeKind.AMBIGUOUS

    # ------------------------------------------------------------------
    # Resolution by trust domain
    # ------------------------------------------------------------------

    def test_resolve_by_trust_domain(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, authority="high_trust")
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, authority="low_trust")
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)
        contradiction = resolver.detect_contradictions()[0]
        weights = {"high_trust": 10.0, "low_trust": 1.0}
        outcome = resolver.resolve(contradiction, ResolutionStrategy.TRUST_DOMAIN, trust_weights=weights)
        assert outcome.outcome == ResolutionOutcomeKind.RESOLVED
        assert outcome.chosen_node.node_id == "a"

    def test_resolve_by_trust_equal(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, authority="same")
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, authority="same")
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)
        contradiction = resolver.detect_contradictions()[0]
        weights = {"same": 5.0}
        outcome = resolver.resolve(contradiction, ResolutionStrategy.TRUST_DOMAIN, trust_weights=weights)
        assert outcome.outcome == ResolutionOutcomeKind.AMBIGUOUS

    # ------------------------------------------------------------------
    # Human review
    # ------------------------------------------------------------------

    def test_human_review_strategy(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"})
        node_b = _make_node("b", {"subject": "color", "value": "blue"})
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)
        contradiction = resolver.detect_contradictions()[0]
        outcome = resolver.resolve(contradiction, ResolutionStrategy.HUMAN_REVIEW)
        assert outcome.outcome == ResolutionOutcomeKind.DEFERRED

    # ------------------------------------------------------------------
    # Auto-resolve
    # ------------------------------------------------------------------

    def test_auto_resolve_falls_back_to_human_if_all_ambiguous(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, confidence=0.5, created_at="2024-01-01T00:00:00Z", authority="same")
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, confidence=0.5, created_at="2024-01-01T00:00:00Z", authority="same")
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph, ResolutionPolicy(
            auto_resolve_strategies=[
                ResolutionStrategy.HIGHEST_CONFIDENCE,
                ResolutionStrategy.MOST_RECENT,
            ]
        ))
        contradiction = resolver.detect_contradictions()[0]
        outcome = resolver.resolve(contradiction, ResolutionStrategy.AUTO_RESOLVE)
        assert outcome.outcome == ResolutionOutcomeKind.DEFERRED

    def test_auto_resolve_uses_confidence_first(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, confidence=0.9)
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, confidence=0.7)
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph, ResolutionPolicy(
            auto_resolve_strategies=[ResolutionStrategy.HIGHEST_CONFIDENCE]
        ))
        contradiction = resolver.detect_contradictions()[0]
        outcome = resolver.resolve(contradiction, ResolutionStrategy.AUTO_RESOLVE)
        assert outcome.outcome == ResolutionOutcomeKind.RESOLVED
        assert outcome.chosen_node.node_id == "a"

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def test_contradiction_to_from_dict(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"})
        node_b = _make_node("b", {"subject": "color", "value": "blue"})
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)
        contradictions = resolver.detect_contradictions()
        c = contradictions[0]
        data = c.to_dict()
        # Reconstruct with nodes dict
        nodes = {"a": node_a, "b": node_b}
        c2 = Contradiction.from_dict(data, nodes)
        assert c2.contradiction_id == c.contradiction_id
        assert c2.subject == c.subject
        assert c2.node_a.node_id == c.node_a.node_id
        assert c2.node_b.node_id == c.node_b.node_id

    def test_resolution_outcome_to_from_dict(self):
        outcome = ResolutionOutcome(
            outcome=ResolutionOutcomeKind.RESOLVED,
            contradiction_id="c1",
            chosen_node=_make_node("a", {"subject": "color", "value": "red"}),
            reason="test",
            strategy_used="highest_confidence",
        )
        data = outcome.to_dict()
        # Reconstruct without node lookup
        o2 = ResolutionOutcome.from_dict(data)
        assert o2.outcome == outcome.outcome
        assert o2.reason == outcome.reason
        assert o2.strategy_used == outcome.strategy_used

    def test_policy_to_from_dict(self):
        policy = ResolutionPolicy(
            confidence_threshold=0.7,
            auto_resolve_strategies=[ResolutionStrategy.HIGHEST_CONFIDENCE, ResolutionStrategy.TRUST_DOMAIN],
            trust_weights={"a": 5.0},
            evidence_weight_key="score",
        )
        data = policy.to_dict()
        p2 = ResolutionPolicy.from_dict(data)
        assert p2.confidence_threshold == policy.confidence_threshold
        assert p2.auto_resolve_strategies == policy.auto_resolve_strategies
        assert p2.trust_weights == policy.trust_weights
        assert p2.evidence_weight_key == policy.evidence_weight_key

    # ------------------------------------------------------------------
    # Edge case: capability required for auto-resolve
    # ------------------------------------------------------------------

    def test_auto_resolve_requires_capability_denies(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"}, confidence=0.9)
        node_b = _make_node("b", {"subject": "color", "value": "blue"}, confidence=0.7)
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        policy = ResolutionPolicy(require_capability_for_auto_resolve=True)
        resolver = MemoryContradictionResolver(graph, policy)
        contradiction = resolver.detect_contradictions()[0]
        # Without capability, should defer
        outcome = resolver.resolve(contradiction, ResolutionStrategy.AUTO_RESOLVE)
        assert outcome.outcome == ResolutionOutcomeKind.DEFERRED
        # With capability (even dummy) should allow
        outcome2 = resolver.resolve(contradiction, ResolutionStrategy.AUTO_RESOLVE, capability={"proof": "ok"})
        assert outcome2.outcome == ResolutionOutcomeKind.RESOLVED

    # ------------------------------------------------------------------
    # Edge case: evidence resolution
    # ------------------------------------------------------------------

    def test_resolve_by_evidence(self):
        graph = CausalMemoryGraph()
        node_a = _make_node("a", {"subject": "color", "value": "red"})
        # Modify provenance metadata to include evidence_score
        node_a.provenance.metadata["evidence_score"] = 10
        node_b = _make_node("b", {"subject": "color", "value": "blue"})
        node_b.provenance.metadata["evidence_score"] = 5
        graph.add_node(*_args_from_node(node_a))
        graph.add_node(*_args_from_node(node_b))
        resolver = MemoryContradictionResolver(graph)
        contradiction = resolver.detect_contradictions()[0]
        outcome = resolver.resolve(contradiction, ResolutionStrategy.EVIDENCE)
        assert outcome.outcome == ResolutionOutcomeKind.RESOLVED
        assert outcome.chosen_node.node_id == "a"


# ------------------------------------------------------------------
# Helpers for node creation
# ------------------------------------------------------------------

def _args_from_node(node: MemoryNode):
    """Return tuple of args for graph.add_node from an existing node."""
    return (
        node.node_type,
        node.label,
        node.content,
        node.provenance,
        node.confidence,
        node.node_id,
        node.metadata,
    )
