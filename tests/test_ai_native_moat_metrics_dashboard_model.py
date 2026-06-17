"""
Tests for the moat metrics dashboard model.

Covers success path with populated subsystems, authority denial,
empty-state edge cases, and serialisation roundtrip.
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.moat_metrics_dashboard_model import (
    MoatMetricsDashboard,
    MoatMetrics,
    AuthorityDeniedError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph, ReputationNode


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def wallet() -> CapabilityWallet:
    return CapabilityWallet(db_path=":memory:")


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def reputation_graph() -> ReputationGraph:
    return ReputationGraph(db_path=":memory:")


@pytest.fixture
def peer_registry() -> PeerRegistry:
    return PeerRegistry(db_path=":memory:")


@pytest.fixture
def dashboard(wallet, ledger, reputation_graph, peer_registry) -> MoatMetricsDashboard:
    return MoatMetricsDashboard(
        wallet=wallet,
        ledger=ledger,
        reputation_graph=reputation_graph,
        peer_registry=peer_registry,
    )


@pytest.fixture
def valid_grant(wallet) -> str:
    grant = wallet.issue_for_intent(
        intent_id="test-intent",
        subject="dashboard-user",
        allowed_actions=["moat_metrics:compute"],
        ttl_seconds=3600,
    )
    return grant.grant_id


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMoatMetricsDashboard:
    def test_compute_returns_initial_metrics(self, dashboard, valid_grant):
        metrics = dashboard.compute(grant_id=valid_grant)
        assert isinstance(metrics, MoatMetrics)
        assert metrics.conformance_count > 0  # schema conformance always has passes
        assert metrics.verified_history_count == 0
        assert metrics.reputation_graph_density == 0.0
        assert isinstance(metrics.protocol_coverage, dict)
        assert metrics.deployment_depth == 0
        assert 0.0 <= metrics.ecosystem_readiness <= 1.0
        assert metrics.metric_id != ""

    def test_compute_denied_without_grant(self, dashboard):
        with pytest.raises(AuthorityDeniedError):
            dashboard.compute(grant_id="nonexistent")

    def test_compute_denied_if_grant_missing_action(self, dashboard, wallet):
        grant = wallet.issue_for_intent(
            intent_id="limited",
            subject="user",
            allowed_actions=["intent:read"],
            ttl_seconds=60,
        )
        with pytest.raises(AuthorityDeniedError):
            dashboard.compute(grant_id=grant.grant_id)

    def test_populated_subsystems_affect_metrics(self, dashboard, valid_grant, ledger, reputation_graph, peer_registry):
        # Add verified events
        for i in range(15):
            ledger.append(
                event_type="test.verified",
                actor_id="agent-1",
                intent_id="intent-1",
                object_ref=f"ai://event/test-{i}",
                authority_ref="ai://capability/grant",
                evidence={},
                before_state={},
                after_state={"ok": True},
                verifier="verifier-1",
                passed=True,
                metadata={"protocol": "agent_port"},
            )
        # Add nodes and edges to reputation graph
        reputation_graph.add_node(ReputationNode(node_id="a", node_type="agent", label="Agent A"))
        reputation_graph.add_node(ReputationNode(node_id="b", node_type="agent", label="Agent B"))
        reputation_graph.record_success(source_id="a", target_id="b", weight=1.0)
        # Register peers
        peer_registry.register(
            agent_id="peer-1",
            display_name="Peer One",
            endpoint="host:1",
            capabilities=["cap-x"],
        )
        peer_registry.register(
            agent_id="peer-2",
            display_name="Peer Two",
            endpoint="host:2",
            capabilities=["cap-y"],
        )

        metrics = dashboard.compute(grant_id=valid_grant)

        assert metrics.verified_history_count >= 15
        assert metrics.reputation_graph_density > 0.0  # 2 nodes, 1 edge => 1/(2*1)=0.5
        assert metrics.protocol_coverage.get("agent_port", False) is True
        assert metrics.deployment_depth == 2
        assert metrics.ecosystem_readiness > 0.0

    def test_empty_graph_density_zero(self, dashboard, valid_grant):
        metrics = dashboard.compute(grant_id=valid_grant)
        assert metrics.reputation_graph_density == 0.0

    def test_serialization_roundtrip(self, dashboard, valid_grant):
        metrics = dashboard.compute(grant_id=valid_grant)
        data = metrics.to_dict()
        restored = MoatMetrics.from_dict(data)

        assert restored.metric_id == metrics.metric_id
        assert restored.conformance_count == metrics.conformance_count
        assert restored.verified_history_count == metrics.verified_history_count
        assert abs(restored.reputation_graph_density - metrics.reputation_graph_density) < 1e-9
        assert restored.protocol_coverage == metrics.protocol_coverage
        assert restored.deployment_depth == metrics.deployment_depth
        assert abs(restored.ecosystem_readiness - metrics.ecosystem_readiness) < 1e-9
        assert restored.created_at == metrics.created_at

    def test_compute_records_event_in_ledger(self, dashboard, valid_grant, ledger):
        metrics = dashboard.compute(grant_id=valid_grant)
        events = list(ledger.replay())
        assert any(
            e.event_type == "moat_metrics.dashboard_computed"
            for e in events
        )

