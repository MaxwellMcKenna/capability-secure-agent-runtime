"""
Tests for the moat metric ontology.

Covers:
- Successful computation of each metric
- Authority denial when grant is missing or not authorised
- Serialisation roundtrip of MetricComputation
- Edge cases (empty ledger, no peers, missing optional dependencies)
"""

from __future__ import annotations

import json
import uuid

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.moat_metric_ontology import (
    MoatMetricError,
    AuthorityDeniedError,
    MetricComputation,
    MetricComputationState,
    compute_verified_work,
    compute_protocol_coverage,
    compute_conformance,
    compute_reputation,
    compute_deployment_depth,
    compute_work_packs,
    compute_verifier_diversity,
    compute_switching_cost,
    MoatMetricOntology,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def wallet():
    return CapabilityWallet(db_path=":memory:")


@pytest.fixture
def ledger():
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def peer_registry():
    return PeerRegistry(db_path=":memory:")


@pytest.fixture
def reputation_ledger():
    return ReputationLedger(db_path=":memory:")


@pytest.fixture
def valid_grant_id(wallet):
    grant = wallet.issue_for_intent(
        intent_id="test-intent",
        subject="test-agent",
        allowed_actions=["moat_ontology:*"],
        ttl_seconds=3600,
    )
    return grant.grant_id


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _seed_events(ledger, count=5, with_verifier=True, with_work_pack=False, protocol="intent"):
    """Seed a few events in the ledger for metric testing."""
    for i in range(count):
        metadata = {"protocol": protocol}
        if with_work_pack:
            metadata["work_pack_id"] = f"wp-{i}"
        ledger.append(
            event_type="test.event",
            actor_id="a1",
            intent_id="i1",
            object_ref="ai://intent/i1",
            authority_ref="ai://capability/c1",
            evidence={},
            before_state={},
            after_state={},
            verifier="v1" if with_verifier else "",
            passed=with_verifier,
            metadata=metadata,
        )


# ---------------------------------------------------------------------------
# Tests: MetricComputation state machine
# ---------------------------------------------------------------------------

class TestMetricComputation:
    def test_valid_transitions(self):
        comp = MetricComputation(metric_name="test")
        assert comp.state == MetricComputationState.IDLE
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        assert comp.state == MetricComputationState.IN_PROGRESS
        comp.transition_to(MetricComputationState.SUCCEEDED)
        assert comp.state == MetricComputationState.SUCCEEDED

    def test_invalid_transition_raises(self):
        comp = MetricComputation(metric_name="test")
        with pytest.raises(ComputationError):
            comp.transition_to(MetricComputationState.SUCCEEDED)  # skip IN_PROGRESS

    def test_denied_from_idle(self):
        comp = MetricComputation(metric_name="test")
        comp.transition_to(MetricComputationState.DENIED)
        assert comp.state == MetricComputationState.DENIED

    def test_serialisation_roundtrip(self):
        comp = MetricComputation(
            metric_name="roundtrip",
            value=0.8,
            unit="fraction",
            metadata={"k": "v"},
        )
        comp.transition_to(MetricComputationState.IN_PROGRESS)
        comp.transition_to(MetricComputationState.SUCCEEDED)
        data = comp.to_dict()
        restored = MetricComputation.from_dict(data)
        assert restored.metric_name == comp.metric_name
        assert restored.value == comp.value
        assert restored.state == comp.state
        assert restored.metadata == comp.metadata


# ---------------------------------------------------------------------------
# Tests: Verified work
# ---------------------------------------------------------------------------

class TestVerifiedWork:
    def test_success(self, ledger, wallet, valid_grant_id):
        _seed_events(ledger, 3, with_verifier=True)
        _seed_events(ledger, 2, with_verifier=False)  # not passed
        result = compute_verified_work(ledger, wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        assert result.value == 3.0

    def test_denied(self, ledger, wallet):
        result = compute_verified_work(ledger, wallet, "nonexistent-grant")
        assert result.state == MetricComputationState.DENIED
        assert result.error == "Authority denied"

    def test_empty_ledger(self, ledger, wallet, valid_grant_id):
        result = compute_verified_work(ledger, wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        assert result.value == 0.0


# ---------------------------------------------------------------------------
# Tests: Protocol coverage
# ---------------------------------------------------------------------------

class TestProtocolCoverage:
    def test_success(self, ledger, wallet, valid_grant_id):
        _seed_events(ledger, 2, protocol="intent")
        _seed_events(ledger, 1, protocol="capability")
        result = compute_protocol_coverage(ledger, wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        assert 0.0 <= result.value <= 1.0
        assert "intent" in result.metadata["protocols_used"]

    def test_empty(self, ledger, wallet, valid_grant_id):
        result = compute_protocol_coverage(ledger, wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        assert result.value == 0.0

    def test_denied(self, ledger, wallet):
        result = compute_protocol_coverage(ledger, wallet, "bad-grant")
        assert result.state == MetricComputationState.DENIED


# ---------------------------------------------------------------------------
# Tests: Conformance
# ---------------------------------------------------------------------------

class TestConformance:
    def test_success(self, wallet, valid_grant_id):
        result = compute_conformance(wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        assert 0.0 <= result.value <= 1.0
        assert "total" in result.metadata

    def test_denied(self, wallet):
        result = compute_conformance(wallet, "no-grant")
        assert result.state == MetricComputationState.DENIED


# ---------------------------------------------------------------------------
# Tests: Reputation
# ---------------------------------------------------------------------------

class TestReputation:
    def test_success(self, reputation_ledger, wallet, valid_grant_id):
        reputation_ledger.record("a1", "work", score_delta=5.0, evidence="test")
        reputation_ledger.record("a2", "work", score_delta=3.0, evidence="test")
        result = compute_reputation(
            reputation_ledger, wallet, valid_grant_id, agent_ids=["a1", "a2"]
        )
        assert result.state == MetricComputationState.SUCCEEDED
        assert result.value == pytest.approx(4.0)

    def test_no_agents(self, reputation_ledger, wallet, valid_grant_id):
        result = compute_reputation(reputation_ledger, wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        assert result.value == 0.0

    def test_denied(self, reputation_ledger, wallet):
        result = compute_reputation(reputation_ledger, wallet, "bad", agent_ids=["a1"])
        assert result.state == MetricComputationState.DENIED


# ---------------------------------------------------------------------------
# Tests: Deployment depth
# ---------------------------------------------------------------------------

class TestDeploymentDepth:
    def test_success(self, peer_registry, wallet, valid_grant_id):
        create_card("p1", "Peer1", "http://p1", ["cap1"], peer_registry=peer_registry)
        create_card("p2", "Peer2", "http://p2", ["cap2"], peer_registry=peer_registry)
        result = compute_deployment_depth(peer_registry, wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        assert result.value == 2.0

    def test_empty(self, peer_registry, wallet, valid_grant_id):
        result = compute_deployment_depth(peer_registry, wallet, valid_grant_id)
        assert result.value == 0.0

    def test_denied(self, peer_registry, wallet):
        result = compute_deployment_depth(peer_registry, wallet, "bad")
        assert result.state == MetricComputationState.DENIED


# ---------------------------------------------------------------------------
# Tests: Work packs
# ---------------------------------------------------------------------------

class TestWorkPacks:
    def test_success(self, ledger, wallet, valid_grant_id):
        _seed_events(ledger, 3, with_work_pack=True)
        _seed_events(ledger, 1, with_work_pack=False)
        result = compute_work_packs(ledger, wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        assert result.value == 3.0

    def test_empty(self, ledger, wallet, valid_grant_id):
        result = compute_work_packs(ledger, wallet, valid_grant_id)
        assert result.value == 0.0


# ---------------------------------------------------------------------------
# Tests: Verifier diversity
# ---------------------------------------------------------------------------

class TestVerifierDiversity:
    def test_success(self, ledger, wallet, valid_grant_id):
        ledger.append(
            event_type="e", actor_id="a", intent_id="i",
            object_ref="ai://intent/i", authority_ref="ai://cap/c",
            evidence={}, before_state={}, after_state={},
            verifier="v1", passed=True,
            metadata={},
        )
        ledger.append(
            event_type="e", actor_id="a", intent_id="i",
            object_ref="ai://intent/i", authority_ref="ai://cap/c",
            evidence={}, before_state={}, after_state={},
            verifier="v2", passed=True,
            metadata={},
        )
        result = compute_verifier_diversity(ledger, wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        assert result.value == 2.0

    def test_empty(self, ledger, wallet, valid_grant_id):
        result = compute_verifier_diversity(ledger, wallet, valid_grant_id)
        assert result.value == 0.0


# ---------------------------------------------------------------------------
# Tests: Switching cost
# ---------------------------------------------------------------------------

class TestSwitchingCost:
    def test_success(self, peer_registry, wallet, valid_grant_id):
        create_card("p1", "P1", "http://p1", ["c1", "c2", "c3"], peer_registry=peer_registry)
        create_card("p2", "P2", "http://p2", ["c4"], peer_registry=peer_registry)
        result = compute_switching_cost(peer_registry, wallet, valid_grant_id)
        assert result.state == MetricComputationState.SUCCEEDED
        # avg caps = 2.0, /10 = 0.2
        assert result.value == pytest.approx(0.2)

    def test_empty(self, peer_registry, wallet, valid_grant_id):
        result = compute_switching_cost(peer_registry, wallet, valid_grant_id)
        assert result.value == 0.0


# ---------------------------------------------------------------------------
# Tests: MoatMetricOntology convenience class
# ---------------------------------------------------------------------------

class TestMoatMetricOntology:

    def test_all_metrics(self, wallet, ledger, peer_registry, reputation_ledger, valid_grant_id):
        # Prepare minimal data
        _seed_events(ledger, 2, with_verifier=True, protocol="intent")
        create_card("p1", "Peer1", "http://p1", ["c1"], peer_registry=peer_registry)
        reputation_ledger.record("a1", "work", 5.0, "test")

        onto = MoatMetricOntology(
            wallet=wallet,
            ledger=ledger,
            reputation_ledger=reputation_ledger,
            peer_registry=peer_registry,
        )

        vw = onto.verified_work(valid_grant_id)
        assert vw.value == 2.0

        pc = onto.protocol_coverage(valid_grant_id)
        assert pc.state == MetricComputationState.SUCCEEDED

        conf = onto.conformance(valid_grant_id)
        assert conf.value > 0.0

        rep = onto.reputation(valid_grant_id, agent_ids=["a1"])
        assert rep.value == 5.0

        depth = onto.deployment_depth(valid_grant_id)
        assert depth.value == 1.0

        wp = onto.work_packs(valid_grant_id)
        assert wp.value == 0.0

        vdiv = onto.verifier_diversity(valid_grant_id)
        assert vdiv.value == 1.0

        sc = onto.switching_cost(valid_grant_id)
        assert sc.value == pytest.approx(0.1)

    def test_missing_dependency_raises(self, wallet, ledger, valid_grant_id):
        onto = MoatMetricOntology(wallet=wallet, ledger=ledger)
        with pytest.raises(ValueError):
            onto.deployment_depth(valid_grant_id)
        with pytest.raises(ValueError):
            onto.reputation(valid_grant_id)
