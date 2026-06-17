"""Tests for the Wave 41 production mesh review.

Demonstrates that the private mesh acceptance suite passes, and that
components relevant to the deployment-moat argument work correctly.
Includes success, denial, serialization, and an edge case.
"""

import json
import pytest

from agent_environment_lab.ai_native.production_mesh_acceptance_suite import (
    ProductionMeshAcceptanceSuite,
    AcceptanceScenarioResult,
    AcceptanceSuiteReport,
)
from agent_environment_lab.ai_native.mesh_incident_simulation import (
    MeshIncidentSimulator,
    IncidentRecord,
    IncidentState,
    INCIDENT_COMPROMISED_PEER,
)
from agent_environment_lab.ai_native.multi_peer_mesh_simulator import (
    MultiPeerMeshSimulator,
    PeerConfig,
    DuplicatePeerError,
    ResourceBudget,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def acceptance_suite():
    """Create one shared suite instance."""
    return ProductionMeshAcceptanceSuite()


@pytest.fixture
def mesh_sim():
    """Provide a fresh mesh simulator for incident tests."""
    sim = MultiPeerMeshSimulator()
    peer_cfg = PeerConfig(
        peer_id="peer-a",
        display_name="Alice",
        trust_domain="test",
        initial_capabilities=["admin", "read"],
        resource_budgets={"compute": ResourceBudget(limit=100, unit="units", description="CPU")},
    )
    sim.create_peer(peer_cfg)
    return sim


# ---------------------------------------------------------------------------
# Acceptance Suite – full run
# ---------------------------------------------------------------------------

def test_full_suite_all_pass(acceptance_suite):
    """The production mesh acceptance suite must pass every scenario."""
    report = acceptance_suite.run_all()
    assert report.overall_passed, (
        f"Acceptance suite did not pass all scenarios. "
        f"Results: {json.dumps(report.to_dict(), indent=2)}"
    )
    # Verify each individual scenario passed
    for result in report.results:
        assert result.passed, (
            f"Scenario '{result.scenario_name}' failed: {result.details}"
        )


def test_suite_report_serialization(acceptance_suite):
    """Report can be round‑tripped through dict."""
    report = acceptance_suite.run_all()
    data = report.to_dict()
    restored = AcceptanceSuiteReport.from_dict(data)
    assert restored.suite_name == report.suite_name
    assert restored.overall_passed == report.overall_passed
    assert len(restored.results) == len(report.results)
    for orig, rest in zip(report.results, restored.results):
        assert rest.scenario_name == orig.scenario_name
        assert rest.passed == orig.passed
        assert rest.details == orig.details


def test_scenario_result_roundtrip():
    """AcceptanceScenarioResult serialization is lossless."""
    result = AcceptanceScenarioResult(
        scenario_name="example",
        passed=True,
        details="all good",
        transitions=[{"k": "v"}],
        metadata={"version": 1},
    )
    data = result.to_dict()
    restored = AcceptanceScenarioResult.from_dict(data)
    assert restored.scenario_name == "example"
    assert restored.passed is True
    assert restored.details == "all good"
    assert restored.transitions == [{"k": "v"}]
    assert restored.metadata == {"version": 1}


# ---------------------------------------------------------------------------
# Edge case: duplicate peer creation
# ---------------------------------------------------------------------------

def test_duplicate_peer_raises_error():
    """Creating a duplicate peer must raise DuplicatePeerError."""
    mesh = MultiPeerMeshSimulator()
    cfg = PeerConfig(peer_id="dup", display_name="duplicate", trust_domain="test")
    mesh.create_peer(cfg)
    with pytest.raises(DuplicatePeerError):
        mesh.create_peer(cfg)


# ---------------------------------------------------------------------------
# Incident simulation – compromised peer
# ---------------------------------------------------------------------------

def test_compromised_peer_contained(mesh_sim):
    """Simulate a compromised peer and assert it is contained."""
    sim = MeshIncidentSimulator(mesh_sim=mesh_sim)
    record = sim.simulate_compromised_peer(
        peer_id="peer-a",
        attacker_id="attacker",
        capability="admin",
    )
    assert record.incident_type == INCIDENT_COMPROMISED_PEER
    assert record.state == IncidentState.CONTAINED, (
        f"Expected CONTained but got {record.state.value}"
    )


def test_compromised_peer_record_serialization(mesh_sim):
    """IncidentRecord can be serialized and replayed."""
    sim = MeshIncidentSimulator(mesh_sim=mesh_sim)
    record = sim.simulate_compromised_peer("peer-a", "attacker")
    data = record.to_dict()
    restored = IncidentRecord.from_dict(data)
    assert restored.incident_id == record.incident_id
    assert restored.state == record.state
    assert restored.affected_peers == record.affected_peers
    # Verify transitions are preserved
    assert len(restored.transitions) == len(record.transitions)
    for orig_t, rest_t in zip(record.transitions, restored.transitions):
        assert rest_t.transition_type == orig_t.transition_type


# ---------------------------------------------------------------------------
# Denial / failure scenarios – missing proof in bridge (replication policy)
# ---------------------------------------------------------------------------

def test_replication_denied_without_required_capability():
    """Replication must be denied when the rule requires a capability that is absent."""
    from agent_environment_lab.ai_native.mesh_replication_policy import (
        MeshReplicationPolicy,
        ReplicationItem,
        ReplicationRequest,
        ReplicationPolicyRule,
    )
    from agent_environment_lab.ai_native.trust_domain_topology import DomainType

    engine = MeshReplicationPolicy(":memory:")
    rule = ReplicationPolicyRule(
        rule_id="require-cap",
        source_domain=DomainType.PERSONAL.value,
        target_domain=DomainType.TEAM.value,
        purpose="backup",
        allowed=True,
        required_capability_id="ai://capability/backup-cap",
    )
    engine.add_rule(rule)

    request = ReplicationRequest(
        source_domain=DomainType.PERSONAL.value,
        target_domain=DomainType.TEAM.value,
        purpose="backup",
        items=(ReplicationItem(item_type="capsule", item_ref="ai://capsule/test"),),
        authorization={},  # no capability provided
    )

    decision = engine.evaluate(request)
    assert not decision.allowed, "Replication was allowed but should have been denied"
    assert "capability" in decision.reason.lower()


# ---------------------------------------------------------------------------
# Scalability / deterministic behaviour note
# ---------------------------------------------------------------------------

def test_governance_proposal_approval_deterministic():
    """Determine that a quorum‑met proposal always transitions to APPROVED."""
    from agent_environment_lab.ai_native.mesh_governance_votes import (
        GovernanceVoteService,
        GovernanceProposalType,
        GovernanceProposalState,
    )

    def always_pass(principal, payload, sig):
        return True

    service = GovernanceVoteService(verify_signature=always_pass)
    voters = frozenset(["a", "b", "c"])
    proposal = service.create_proposal(
        proposal_type=GovernanceProposalType.POLICY_CHANGE,
        title="Test",
        description="",
        author_id="a",
        allowed_voters=voters,
        required_approvals=2,
    )
    service.cast_vote(proposal.proposal_id, "a", True, "sig")
    service.cast_vote(proposal.proposal_id, "b", True, "sig")
    final = service.get_proposal(proposal.proposal_id)
    assert final.state == GovernanceProposalState.APPROVED
