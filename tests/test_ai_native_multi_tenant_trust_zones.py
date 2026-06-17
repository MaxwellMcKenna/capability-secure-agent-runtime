"""Tests for the multi-tenant trust zones module."""

import pytest

from agent_environment_lab.ai_native.multi_tenant_trust_zones import (
    Zone,
    AccessDimension,
    ZoneAccessRule,
    MultiTenantPolicy,
    default_multi_tenant_policy,
    AccessRequest,
    AccessDecision,
    MultiTenantTrustZones,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def default_policy():
    return default_multi_tenant_policy()


@pytest.fixture
def trust_zones(default_policy):
    return MultiTenantTrustZones(default_policy)


@pytest.fixture
def request_id():
    """Predictable request id for tests."""
    return "req-1"


# ---------------------------------------------------------------------------
# Default policy tests – identity dimension
# ---------------------------------------------------------------------------

def test_personal_to_personal_identity_allowed(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.PERSONAL,
        target_zone=Zone.PERSONAL,
        dimension=AccessDimension.IDENTITY,
    )
    dec = zones.check_access(req)
    assert dec.allowed is True
    assert dec.reason == "allowed by policy"


def test_personal_to_enterprise_identity_denied(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.PERSONAL,
        target_zone=Zone.ENTERPRISE,
        dimension=AccessDimension.IDENTITY,
    )
    dec = zones.check_access(req)
    assert dec.allowed is False


def test_team_to_personal_identity_allowed(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.TEAM,
        target_zone=Zone.PERSONAL,
        dimension=AccessDimension.IDENTITY,
    )
    dec = zones.check_access(req)
    assert dec.allowed is True


def test_enterprise_to_contractor_identity_denied(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.ENTERPRISE,
        target_zone=Zone.CONTRACTOR,
        dimension=AccessDimension.IDENTITY,
    )
    dec = zones.check_access(req)
    assert dec.allowed is False


def test_verifier_to_any_identity_allowed(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    for target in Zone:
        req = AccessRequest(
            request_id=request_id,
            source_zone=Zone.VERIFIER,
            target_zone=target,
            dimension=AccessDimension.IDENTITY,
        )
        dec = zones.check_access(req)
        assert dec.allowed is True


def test_public_to_public_identity_allowed(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.PUBLIC,
        target_zone=Zone.PUBLIC,
        dimension=AccessDimension.IDENTITY,
    )
    dec = zones.check_access(req)
    assert dec.allowed is True


def test_public_to_enterprise_identity_denied(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.PUBLIC,
        target_zone=Zone.ENTERPRISE,
        dimension=AccessDimension.IDENTITY,
    )
    dec = zones.check_access(req)
    assert dec.allowed is False


# ---------------------------------------------------------------------------
# Memory dimension
# ---------------------------------------------------------------------------

def test_enterprise_to_personal_memory_allowed(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.ENTERPRISE,
        target_zone=Zone.PERSONAL,
        dimension=AccessDimension.MEMORY,
    )
    dec = zones.check_access(req)
    assert dec.allowed is True


def test_contractor_to_team_memory_denied(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.CONTRACTOR,
        target_zone=Zone.TEAM,
        dimension=AccessDimension.MEMORY,
    )
    dec = zones.check_access(req)
    assert dec.allowed is False


# ---------------------------------------------------------------------------
# Work dimension
# ---------------------------------------------------------------------------

def test_team_to_team_work_allowed(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.TEAM,
        target_zone=Zone.TEAM,
        dimension=AccessDimension.WORK,
    )
    dec = zones.check_access(req)
    assert dec.allowed is True


# ---------------------------------------------------------------------------
# Routing dimension
# ---------------------------------------------------------------------------

def test_contractor_to_public_routing_allowed(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.CONTRACTOR,
        target_zone=Zone.PUBLIC,
        dimension=AccessDimension.ROUTING,
    )
    dec = zones.check_access(req)
    assert dec.allowed is True


def test_personal_to_public_routing_denied(default_policy, request_id):
    zones = MultiTenantTrustZones(default_policy)
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.PERSONAL,
        target_zone=Zone.PUBLIC,
        dimension=AccessDimension.ROUTING,
    )
    dec = zones.check_access(req)
    assert dec.allowed is False


# ---------------------------------------------------------------------------
# Capability requirement
# ---------------------------------------------------------------------------

def test_rule_with_required_capability(request_id):
    policy = MultiTenantPolicy()
    cap_ref = "ai://capability/cap-1"
    rule = ZoneAccessRule(
        source_zone=Zone.TEAM,
        target_zone=Zone.ENTERPRISE,
        dimension=AccessDimension.MEMORY,
        allowed=True,
        required_capability_ref=cap_ref,
    )
    policy.add_rule(rule)

    zones = MultiTenantTrustZones(policy)

    # Without capability, denied
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.TEAM,
        target_zone=Zone.ENTERPRISE,
        dimension=AccessDimension.MEMORY,
    )
    dec = zones.check_access(req)
    assert dec.allowed is False

    # With correct capability, allowed
    req2 = AccessRequest(
        request_id=request_id + "-2",
        source_zone=Zone.TEAM,
        target_zone=Zone.ENTERPRISE,
        dimension=AccessDimension.MEMORY,
        capability_ref=cap_ref,
    )
    dec2 = zones.check_access(req2)
    assert dec2.allowed is True

    # With wrong capability, denied
    req3 = AccessRequest(
        request_id=request_id + "-3",
        source_zone=Zone.TEAM,
        target_zone=Zone.ENTERPRISE,
        dimension=AccessDimension.MEMORY,
        capability_ref="ai://capability/other",
    )
    dec3 = zones.check_access(req3)
    assert dec3.allowed is False


# ---------------------------------------------------------------------------
# Decision recording (state transitions)
# ---------------------------------------------------------------------------

def test_decisions_are_recorded(default_policy):
    zones = MultiTenantTrustZones(default_policy)
    req1 = AccessRequest(
        request_id="r1",
        source_zone=Zone.PERSONAL,
        target_zone=Zone.PERSONAL,
        dimension=AccessDimension.IDENTITY,
    )
    req2 = AccessRequest(
        request_id="r2",
        source_zone=Zone.PUBLIC,
        target_zone=Zone.ENTERPRISE,
        dimension=AccessDimension.WORK,
    )
    zones.check_access(req1)
    zones.check_access(req2)

    decisions = zones.get_decisions()
    assert len(decisions) == 2
    assert decisions[0].allowed is True
    assert decisions[1].allowed is False
    # Verify that decision ids are distinct
    assert decisions[0].decision_id != decisions[1].decision_id


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

def test_policy_roundtrip(default_policy):
    data = default_policy.to_dict()
    policy2 = MultiTenantPolicy.from_dict(data)
    # Test a few representative lookups
    assert policy2.is_allowed(Zone.TEAM, Zone.PERSONAL, AccessDimension.IDENTITY) is True
    assert policy2.is_allowed(Zone.CONTRACTOR, Zone.TEAM, AccessDimension.WORK) is False


def test_rule_roundtrip():
    rule = ZoneAccessRule(
        source_zone=Zone.ENTERPRISE,
        target_zone=Zone.TEAM,
        dimension=AccessDimension.ROUTING,
        allowed=False,
        required_capability_ref="ai://capability/abc",
    )
    data = rule.to_dict()
    rule2 = ZoneAccessRule.from_dict(data)
    assert rule2 == rule


def test_access_request_roundtrip():
    req = AccessRequest(
        request_id="r-x",
        source_zone=Zone.PUBLIC,
        target_zone=Zone.CONTRACTOR,
        dimension=AccessDimension.MEMORY,
        capability_ref="ai://capability/read",
    )
    data = req.to_dict()
    req2 = AccessRequest.from_dict(data)
    assert req2 == req


def test_access_decision_roundtrip():
    dec = AccessDecision(
        decision_id="d-1",
        request_id="r-1",
        allowed=True,
        reason="test",
        timestamp="2025-01-01T00:00:00",
    )
    data = dec.to_dict()
    dec2 = AccessDecision.from_dict(data)
    assert dec2 == dec


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_unregistered_rule_denies(default_policy, request_id):
    # The default policy does NOT contain a rule for TEAM->CONTRACTOR, so deny.
    req = AccessRequest(
        request_id=request_id,
        source_zone=Zone.TEAM,
        target_zone=Zone.CONTRACTOR,
        dimension=AccessDimension.IDENTITY,
    )
    zones = MultiTenantTrustZones(default_policy)
    dec = zones.check_access(req)
    assert dec.allowed is False


def test_unknown_zone_raises_on_from_dict():
    # Trying to deserialize an invalid zone string should raise ValueError
    data = {
        "source_zone": "invalid",
        "target_zone": "personal",
        "dimension": "identity",
        "allowed": True,
    }
    with pytest.raises(ValueError):
        ZoneAccessRule.from_dict(data)
