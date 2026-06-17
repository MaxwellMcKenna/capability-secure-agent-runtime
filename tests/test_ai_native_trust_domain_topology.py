"""
Tests for trust domain topology module.
"""

import pytest
from agent_environment_lab.ai_native.trust_domain_topology import (
    DomainType,
    TrustDomainNode,
    TrustDomainTopology,
    DelegationPolicy,
    CrossDomainDelegation,
    DelegationState,
    DelegationStore,
    InvalidTransitionError,
    UnknownDomainError,
    DelegationDeniedError,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def default_topology() -> TrustDomainTopology:
    return TrustDomainTopology()


# ---------------------------------------------------------------------------
# DomainType
# ---------------------------------------------------------------------------

class TestDomainType:
    def test_known_domains_exist(self):
        assert DomainType.LOCAL.value == "local"
        assert DomainType.PERSONAL.value == "personal"
        assert DomainType.TEAM.value == "team"
        assert DomainType.ENTERPRISE.value == "enterprise"
        assert DomainType.VERIFIER.value == "verifier"
        assert DomainType.CONTRACTOR.value == "contractor"
        assert DomainType.PUBLIC.value == "public"

    def test_parse_from_string(self):
        assert DomainType("local") == DomainType.LOCAL
        assert DomainType("public") == DomainType.PUBLIC
        with pytest.raises(ValueError):
            DomainType("unknown")


# ---------------------------------------------------------------------------
# Topology basic queries
# ---------------------------------------------------------------------------

class TestTrustDomainTopology:
    def test_default_topology_has_seven_domains(self, default_topology):
        domains = default_topology.list_domains()
        assert len(domains) == 7

    def test_trust_levels(self, default_topology):
        assert default_topology.trust_level(DomainType.PUBLIC) == 0
        assert default_topology.trust_level(DomainType.LOCAL) == 1
        assert default_topology.trust_level(DomainType.PERSONAL) == 2
        assert default_topology.trust_level(DomainType.CONTRACTOR) == 2
        assert default_topology.trust_level(DomainType.TEAM) == 4
        assert default_topology.trust_level(DomainType.ENTERPRISE) == 6
        assert default_topology.trust_level(DomainType.VERIFIER) == 8

    def test_is_subdomain_hierarchy(self, default_topology):
        # PERSONAL is subdomain of LOCAL (parent chain)
        assert default_topology.is_subdomain(DomainType.PERSONAL, DomainType.LOCAL)
        assert default_topology.is_subdomain(DomainType.TEAM, DomainType.LOCAL)
        assert default_topology.is_subdomain(DomainType.ENTERPRISE, DomainType.LOCAL)
        # LOCAL is not subdomain of anything
        assert not default_topology.is_subdomain(DomainType.LOCAL, DomainType.PERSONAL)
        # VERIFIER, CONTRACTOR, PUBLIC are standalone (no parent)
        assert not default_topology.is_subdomain(DomainType.VERIFIER, DomainType.LOCAL)
        assert not default_topology.is_subdomain(DomainType.CONTRACTOR, DomainType.LOCAL)
        assert not default_topology.is_subdomain(DomainType.PUBLIC, DomainType.LOCAL)

    def test_is_subdomain_self(self, default_topology):
        for dt in DomainType:
            assert default_topology.is_subdomain(dt, dt)

    def test_get_unknown_domain_raises(self):
        topology = TrustDomainTopology(domains={})  # empty
        with pytest.raises(UnknownDomainError):
            topology.get(DomainType.LOCAL)

    def test_serialization_roundtrip(self, default_topology):
        data = default_topology.to_dict()
        restored = TrustDomainTopology.from_dict(data)
        for dt in DomainType:
            original = default_topology.get(dt)
            restored_node = restored.get(dt)
            assert original.domain == restored_node.domain
            assert original.parent == restored_node.parent
            assert original.allowed_delegation_targets == restored_node.allowed_delegation_targets
            assert original.trust_level == restored_node.trust_level


# ---------------------------------------------------------------------------
# Delegation with policy
# ---------------------------------------------------------------------------

class TestDelegation:
    @pytest.fixture
    def minimal_policy(self):
        return DelegationPolicy()

    @pytest.fixture
    def strict_policy(self):
        return DelegationPolicy(
            required_proof_refs=frozenset({"ai://proof/domain-proof"}),
            required_capability_refs=frozenset({"ai://capability/delegate"}),
            min_trust_level=2,
            allow_chain_delegation=False,
        )

    def test_direct_delegation_allowed(self, default_topology, minimal_policy):
        # LOCAL -> PERSONAL is allowed directly
        assert default_topology.can_delegate(DomainType.LOCAL, DomainType.PERSONAL, minimal_policy)

    def test_direct_delegation_not_allowed(self, default_topology, minimal_policy):
        # PUBLIC cannot delegate to anyone
        assert not default_topology.can_delegate(DomainType.PUBLIC, DomainType.PERSONAL, minimal_policy)

    def test_trust_level_blocked(self, default_topology, strict_policy):
        # LOCAL trust level 1 < min 2
        assert not default_topology.can_delegate(DomainType.LOCAL, DomainType.PERSONAL, strict_policy)

    def test_chain_delegation_disallowed_by_policy(self, default_topology):
        policy_no_chain = DelegationPolicy(allow_chain_delegation=False)
        # LOCAL -> TEAM not directly allowed, only via PERSONAL
        assert not default_topology.can_delegate(DomainType.LOCAL, DomainType.TEAM, policy_no_chain)

    def test_chain_delegation_allowed_by_policy(self, default_topology):
        policy_chain = DelegationPolicy(allow_chain_delegation=True)
        # LOCAL -> TEAM via PERSONAL
        assert default_topology.can_delegate(DomainType.LOCAL, DomainType.TEAM, policy_chain)

    def test_verifier_can_delegate_to_enterprise(self, default_topology, minimal_policy):
        assert default_topology.can_delegate(DomainType.VERIFIER, DomainType.ENTERPRISE, minimal_policy)

    def test_verifier_can_delegate_to_team(self, default_topology, minimal_policy):
        assert default_topology.can_delegate(DomainType.VERIFIER, DomainType.TEAM, minimal_policy)

    def test_contractor_to_team_allowed(self, default_topology, minimal_policy):
        assert default_topology.can_delegate(DomainType.CONTRACTOR, DomainType.TEAM, minimal_policy)

    def test_contractor_to_enterprise_not_allowed(self, default_topology, minimal_policy):
        assert not default_topology.can_delegate(DomainType.CONTRACTOR, DomainType.ENTERPRISE, minimal_policy)

    def test_delegation_policy_serialization(self):
        policy = DelegationPolicy(
            required_proof_refs=frozenset({"a"}),
            min_trust_level=3,
            allow_chain_delegation=True,
        )
        d = policy.to_dict()
        policy2 = DelegationPolicy.from_dict(d)
        assert policy2.required_proof_refs == policy.required_proof_refs
        assert policy2.min_trust_level == 3
        assert policy2.allow_chain_delegation is True


# ---------------------------------------------------------------------------
# CrossDomainDelegation state machine
# ---------------------------------------------------------------------------

class TestCrossDomainDelegation:
    def test_create_pending_delegation(self):
        rec = CrossDomainDelegation(
            source_domain=DomainType.LOCAL,
            target_domain=DomainType.PERSONAL,
            principal_id="agent-1",
        )
        assert rec.state == DelegationState.PENDING
        assert rec.delegation_id

    def test_serialization_roundtrip(self):
        rec = CrossDomainDelegation(
            source_domain=DomainType.TEAM,
            target_domain=DomainType.ENTERPRISE,
            principal_id="agent-2",
            policy=DelegationPolicy(min_trust_level=2),
            state=DelegationState.PENDING,
        )
        d = rec.to_dict()
        rec2 = CrossDomainDelegation.from_dict(d)
        assert rec2.delegation_id == rec.delegation_id
        assert rec2.source_domain == rec.source_domain
        assert rec2.state == DelegationState.PENDING
        assert rec2.policy.min_trust_level == 2

    def test_delegation_store_create(self):
        store = DelegationStore()
        rec = store.create_delegation(DomainType.PERSONAL, DomainType.TEAM, "agent-3")
        assert rec.state == DelegationState.PENDING
        assert store.get(rec.delegation_id) is not None

    def test_approve_pending(self):
        store = DelegationStore()
        rec = store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-4")
        approved = store.approve(rec.delegation_id)
        assert approved.state == DelegationState.APPROVED
        assert approved.approved_at is not None

    def test_reject_pending(self):
        store = DelegationStore()
        rec = store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-5")
        rejected = store.reject(rec.delegation_id)
        assert rejected.state == DelegationState.REJECTED

    def test_revoke_approved(self):
        store = DelegationStore()
        rec = store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-6")
        approved = store.approve(rec.delegation_id)
        revoked = store.revoke(rec.delegation_id)
        assert revoked.state == DelegationState.REVOKED

    def test_invalid_approve_from_approved(self):
        store = DelegationStore()
        rec = store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-7")
        store.approve(rec.delegation_id)
        with pytest.raises(InvalidTransitionError):
            store.approve(rec.delegation_id)

    def test_invalid_revoke_from_pending(self):
        store = DelegationStore()
        rec = store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-8")
        with pytest.raises(InvalidTransitionError):
            store.revoke(rec.delegation_id)

    def test_rejected_terminal(self):
        store = DelegationStore()
        rec = store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-9")
        store.reject(rec.delegation_id)
        # cannot re-approve
        with pytest.raises(InvalidTransitionError):
            store.approve(rec.delegation_id)

    def test_duplicate_id_creation_fails(self):
        store = DelegationStore()
        rec1 = store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-10", delegation_id="dup")
        with pytest.raises(ValueError):
            store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-11", delegation_id="dup")

    def test_list_by_domain(self):
        store = DelegationStore()
        store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-12")
        store.create_delegation(DomainType.LOCAL, DomainType.PERSONAL, "agent-13")
        store.create_delegation(DomainType.TEAM, DomainType.ENTERPRISE, "agent-14")
        local_dels = store.list_by_domain(DomainType.LOCAL)
        assert len(local_dels) == 2
        team_dels = store.list_by_domain(DomainType.TEAM)
        assert len(team_dels) == 1
