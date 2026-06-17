"""Tests for memory read authority gate."""

import pytest
from datetime import datetime, timedelta, timezone
from agent_environment_lab.ai_native.memory_read_authority_gate import (
    MemoryReadAuthorityGate,
    create_memory_read_request,
    create_access_capability,
    SensitivityLevel,
    DecisionOutcome,
    InvalidReadRequestError,
    read_request_to_dict,
    read_decision_to_dict,
    AccessCapability,
    MemoryReadRequest,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def gate() -> MemoryReadAuthorityGate:
    return MemoryReadAuthorityGate()


# ---------------------------------------------------------------------------
## Successful public read with no capability
# ---------------------------------------------------------------------------

def test_public_memory_read_no_capability_allowed(gate):
    req = create_memory_read_request(
        memory_id="mem-1",
        trust_zone="zone-a",
        sensitivity="public",
        mission="",
        actor_id="agent-1",
        purpose="reasoning",
    )
    decision = gate.evaluate(req)
    assert decision.allowed
    assert decision.outcome == DecisionOutcome.ALLOWED
    for check in decision.checks:
        assert check["passed"] is True


# ---------------------------------------------------------------------------
## Denial due to capability missing for confidential
# ---------------------------------------------------------------------------

def test_confidential_memory_denied_without_capability(gate):
    req = create_memory_read_request(
        memory_id="mem-2",
        trust_zone="zone-a",
        sensitivity="confidential",
        mission="",
        actor_id="agent-1",
        purpose="reasoning",
    )
    decision = gate.evaluate(req)
    assert not decision.allowed
    assert any("Capability required" in c["reason"] for c in decision.checks if not c["passed"])


# ---------------------------------------------------------------------------
## Success with valid capability for confidential
# ---------------------------------------------------------------------------

def test_confidential_memory_allowed_with_capability(gate):
    cap = create_access_capability(
        capability_id="cap-1",
        issuer="issuer",
        actions=("read_confidential",),
        trust_zones=("zone-a",),
    )
    req = create_memory_read_request(
        memory_id="mem-3",
        trust_zone="zone-a",
        sensitivity="confidential",
        mission="",
        actor_id="agent-1",
        purpose="reasoning",
        capability=cap,
    )
    decision = gate.evaluate(req)
    assert decision.allowed


# ---------------------------------------------------------------------------
## Denial due to expired memory
# ---------------------------------------------------------------------------

def test_expired_memory_denied(gate):
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    req = create_memory_read_request(
        memory_id="mem-4",
        trust_zone="zone-a",
        sensitivity="public",
        mission="",
        actor_id="agent-1",
        purpose="reasoning",
        expiry=past,
    )
    decision = gate.evaluate(req)
    assert not decision.allowed
    assert any("expired" in c["reason"] for c in decision.checks if not c["passed"])


# ---------------------------------------------------------------------------
## Denial due to trust zone not in allowlist
# ---------------------------------------------------------------------------

def test_trust_zone_denied_by_allowlist():
    gate = MemoryReadAuthorityGate(trust_zone_allowlist=["zone-a", "zone-b"])
    req = create_memory_read_request(
        memory_id="mem-5",
        trust_zone="zone-c",
        sensitivity="public",
        mission="",
        actor_id="agent-1",
        purpose="reasoning",
    )
    decision = gate.evaluate(req)
    assert not decision.allowed
    assert any("not in allowlist" in c["reason"] for c in decision.checks if not c["passed"])


# ---------------------------------------------------------------------------
## Public memory still allowed even with a trust zone allowlist if zone permitted
# ---------------------------------------------------------------------------

def test_trust_zone_allowed_when_in_allowlist():
    gate = MemoryReadAuthorityGate(trust_zone_allowlist=["zone-a"])
    req = create_memory_read_request(
        memory_id="mem-6",
        trust_zone="zone-a",
        sensitivity="public",
        mission="",
        actor_id="agent-1",
        purpose="reasoning",
    )
    decision = gate.evaluate(req)
    assert decision.allowed


# ---------------------------------------------------------------------------
## Denial due to invalid purpose
# ---------------------------------------------------------------------------

def test_invalid_purpose_denied(gate):
    req = create_memory_read_request(
        memory_id="mem-7",
        trust_zone="zone-a",
        sensitivity="public",
        mission="",
        actor_id="agent-1",
        purpose="spy",
    )
    decision = gate.evaluate(req)
    assert not decision.allowed
    assert any("Purpose" in c["reason"] for c in decision.checks if not c["passed"])


# ---------------------------------------------------------------------------
## Denial due to mission constraint without appropriate purpose
# ---------------------------------------------------------------------------

def test_mission_mismatch_denied(gate):
    req = create_memory_read_request(
        memory_id="mem-8",
        trust_zone="zone-a",
        sensitivity="public",
        mission="spec-ops",
        actor_id="agent-1",
        purpose="debug",   # not in allowed purposes for mission
    )
    decision = gate.evaluate(req)
    assert not decision.allowed
    assert any("mission" in c["check"] and not c["passed"] for c in decision.checks)


# ---------------------------------------------------------------------------
## Expired capability denied even if memory is public
# ---------------------------------------------------------------------------

def test_expired_capability_denies_confidential(gate):
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    cap = create_access_capability(
        capability_id="cap-2",
        issuer="issuer",
        actions=("read_confidential",),
        trust_zones=("zone-a",),
        expires_at=past,
    )
    req = create_memory_read_request(
        memory_id="mem-9",
        trust_zone="zone-a",
        sensitivity="confidential",
        mission="",
        actor_id="agent-1",
        purpose="reasoning",
        capability=cap,
    )
    decision = gate.evaluate(req)
    assert not decision.allowed
    assert any("Capability expired" in c["reason"] for c in decision.checks if not c["passed"])


# ---------------------------------------------------------------------------
## Restrict internal sensitivity without capability (gate default no-cap required)
# ---------------------------------------------------------------------------

def test_internal_sensitivity_no_capability_allowed(gate):
    req = create_memory_read_request(
        memory_id="mem-10",
        trust_zone="zone-a",
        sensitivity="internal",
        mission="",
        actor_id="agent-1",
        purpose="reasoning",
    )
    decision = gate.evaluate(req)
    # By default internal does not require capability
    assert decision.allowed


# ---------------------------------------------------------------------------
## Override require capability for internal
# ---------------------------------------------------------------------------

def test_override_require_capability_for_internal():
    gate = MemoryReadAuthorityGate(
        require_capability_for_sensitivity={SensitivityLevel.INTERNAL: True}
    )
    req = create_memory_read_request(
        memory_id="mem-11",
        trust_zone="zone-a",
        sensitivity="internal",
        mission="",
        actor_id="agent-1",
        purpose="reasoning",
    )
    decision = gate.evaluate(req)
    assert not decision.allowed
    assert any("Capability required" in c["reason"] for c in decision.checks if not c["passed"])


# ---------------------------------------------------------------------------
## Edge case: request with missing sensitivity raises InvalidReadRequestError
# ---------------------------------------------------------------------------

def test_invalid_sensitivity_raises():
    with pytest.raises(InvalidReadRequestError):
        create_memory_read_request(
            memory_id="mem-12",
            trust_zone="zone-a",
            sensitivity="ultra",
            mission="",
            actor_id="agent-1",
            purpose="reasoning",
        )


# ---------------------------------------------------------------------------
## Serialization round-trip (to_dict, then reconstruct)
# ---------------------------------------------------------------------------

def test_serialization_roundtrip(gate):
    cap = create_access_capability(
        capability_id="cap-x",
        issuer="issuer",
        actions=("read_confidential",),
        trust_zones=("zone-a",),
    )
    req = create_memory_read_request(
        memory_id="mem-x",
        trust_zone="zone-a",
        sensitivity="confidential",
        mission="mission-x",
        actor_id="actor-x",
        purpose="reasoning",
        expiry=None,
        capability=cap,
        memory_metadata={"key": "val"},
    )
    req_dict = read_request_to_dict(req)
    decision = gate.evaluate(req)
    dec_dict = read_decision_to_dict(decision)
    assert dec_dict["request_id"] == req.request_id
    assert dec_dict["outcome"] == "allowed"
    # Verify checks are serializable
    assert isinstance(dec_dict["checks"], list)
    assert all("check" in c for c in dec_dict["checks"])


# ---------------------------------------------------------------------------
## State transitions: audit log records decisions
# ---------------------------------------------------------------------------

def test_audit_log_records_decisions(gate):
    req1 = create_memory_read_request(
        memory_id="mem-1", trust_zone="a", sensitivity="public", mission="",
        actor_id="a", purpose="reasoning"
    )
    req2 = create_memory_read_request(
        memory_id="mem-2", trust_zone="a", sensitivity="confidential", mission="",
        actor_id="a", purpose="reasoning"
    )
    d1 = gate.evaluate(req1)
    d2 = gate.evaluate(req2)
    decisions = gate.get_decisions()
    assert len(decisions) == 2
    assert decisions[0].request_id == req1.request_id
    assert decisions[1].request_id == req2.request_id
    assert decisions[0].allowed
    assert not decisions[1].allowed

    gate.clear_audit_log()
    assert gate.get_decisions() == []


# ---------------------------------------------------------------------------
## Inspect gate configuration
# ---------------------------------------------------------------------------

def test_inspect(gate):
    info = gate.inspect()
    assert info["allow_public_no_cap"] is True
    assert "required_capability_for" in info
    assert info["total_decisions"] == 0
