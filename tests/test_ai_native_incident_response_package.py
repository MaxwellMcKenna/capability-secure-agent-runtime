"""Tests for the incident response package."""

import pytest
from agent_environment_lab.ai_native.incident_response_package import (
    IncidentResponder,
    IncidentRecord,
    IncidentEvent,
    IncidentType,
    IncidentStatus,
    IncidentResponseError,
    InvalidIncidentTypeError,
    InvalidStateTransitionError,
    IncidentNotFoundError,
    PolicyRequiredError,
    create_incident,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def responder():
    return IncidentResponder()


@pytest.fixture
def sample_incident(responder):
    return responder.report(
        incident_type="compromised_key",
        description="Key leak detected",
        reported_by="agent-1",
        policy_ref="ai://capability/grant-1",
        authority_proof={"proof": "valid"},
        evidence={"log": "line1"},
    )


# ---------------------------------------------------------------------------
# Unit: IncidentRecord construction and basic fields
# ---------------------------------------------------------------------------


def test_report_incident_basic_fields(responder):
    rec = responder.report(
        incident_type="bad_memory",
        description="Memory corruption",
        reported_by="agent-2",
        policy_ref="ai://capability/grant-2",
        authority_proof={"proof": "test"},
    )
    assert rec.incident_id is not None
    assert rec.incident_type == IncidentType.BAD_MEMORY
    assert rec.status == IncidentStatus.REPORTED
    assert rec.policy_ref == "ai://capability/grant-2"
    assert rec.authority_proof == {"proof": "test"}
    assert len(rec.timeline) == 0  # no state transition events yet


def test_report_incident_default_evidence_and_metadata(responder):
    rec = responder.report(
        incident_type="bad_verifier",
        description="Verifier malfunction",
        reported_by="agent-3",
        policy_ref="ai://capability/grant-3",
        authority_proof={"proof": "test"},
    )
    assert rec.evidence == {}
    assert rec.metadata == {}


def test_report_incident_custom_id(responder):
    rec = responder.report(
        incident_type="failed_migration",
        description="Migration rollback",
        reported_by="agent-4",
        policy_ref="ai://capability/grant-4",
        authority_proof={"proof": "test"},
        incident_id="inc-001",
    )
    assert rec.incident_id == "inc-001"


# ---------------------------------------------------------------------------
# Unit: State transitions - success cases
# ---------------------------------------------------------------------------


def test_full_lifecycle(responder, sample_incident):
    rec = sample_incident
    rec = responder.investigate(
        rec.incident_id,
        actor="investigator-1",
        policy_ref="ai://capability/investigate",
        authority_proof={"proof": "investigating"},
    )
    assert rec.status == IncidentStatus.INVESTIGATING
    assert len(rec.timeline) == 1
    assert rec.timeline[0].event_type == "investigate"

    rec = responder.resolve(
        rec.incident_id,
        resolution="Key rotated",
        actor="admin-1",
        policy_ref="ai://capability/resolve",
        authority_proof={"proof": "resolving"},
    )
    assert rec.status == IncidentStatus.RESOLVED
    assert rec.resolution == "Key rotated"
    assert rec.resolved_at is not None
    assert len(rec.timeline) == 2

    rec = responder.close(
        rec.incident_id,
        actor="admin-1",
        policy_ref="ai://capability/close",
        authority_proof={"proof": "closing"},
    )
    assert rec.status == IncidentStatus.CLOSED
    assert rec.closed_at is not None
    assert len(rec.timeline) == 3


def test_reject_from_reported(responder, sample_incident):
    rec = sample_incident
    rec = responder.reject(
        rec.incident_id,
        reason="Not valid",
        actor="admin-1",
        policy_ref="ai://capability/reject",
        authority_proof={"proof": "rejecting"},
    )
    assert rec.status == IncidentStatus.REJECTED
    assert rec.resolution == "Not valid"
    assert len(rec.timeline) == 1


def test_close_from_investigating(responder, sample_incident):
    rec = responder.investigate(
        sample_incident.incident_id,
        actor="inv-1",
        policy_ref="ai://capability/investigate",
        authority_proof={"proof": "x"},
    )
    rec = responder.close(
        rec.incident_id,
        actor="admin-1",
        policy_ref="ai://capability/close",
        authority_proof={"proof": "closing"},
    )
    assert rec.status == IncidentStatus.CLOSED


# ---------------------------------------------------------------------------
# Unit: Transition denials
# ---------------------------------------------------------------------------


def test_invalid_transition_from_reported_to_resolved(responder, sample_incident):
    with pytest.raises(InvalidStateTransitionError):
        responder.resolve(
            sample_incident.incident_id,
            resolution="bad",
            actor="inv",
            policy_ref="ai://x",
            authority_proof={"proof": "x"},
        )


def test_invalid_transition_from_closed(responder, sample_incident):
    rec = responder.investigate(
        sample_incident.incident_id,
        actor="inv-1",
        policy_ref="ai://x",
        authority_proof={"proof": "x"},
    )
    rec = responder.close(
        rec.incident_id,
        actor="admin-1",
        policy_ref="ai://x",
        authority_proof={"proof": "x"},
    )
    with pytest.raises(InvalidStateTransitionError):
        responder.resolve(
            rec.incident_id,
            resolution="try",
            actor="inv",
            policy_ref="ai://x",
            authority_proof={"proof": "x"},
        )


def test_unknown_incident_id(responder):
    with pytest.raises(IncidentNotFoundError):
        responder.investigate(
            "nonexistent",
            actor="a",
            policy_ref="ai://x",
            authority_proof={"proof": "x"},
        )


def test_report_invalid_type(responder):
    with pytest.raises(InvalidIncidentTypeError):
        responder.report(
            incident_type="weird",
            description="desc",
            reported_by="a",
            policy_ref="ai://x",
            authority_proof={"proof": "x"},
        )


# ---------------------------------------------------------------------------
# Unit: Policy/proof enforcement
# ---------------------------------------------------------------------------


def test_report_requires_policy_ref(responder):
    with pytest.raises(PolicyRequiredError):
        responder.report(
            incident_type="compromised_key",
            description="desc",
            reported_by="a",
            policy_ref="",  # empty
            authority_proof={"proof": "x"},
        )


def test_report_requires_authority_proof(responder):
    with pytest.raises(PolicyRequiredError):
        responder.report(
            incident_type="compromised_key",
            description="desc",
            reported_by="a",
            policy_ref="ai://x",
            authority_proof={},  # empty
        )


def test_investigate_requires_policy_ref(responder, sample_incident):
    with pytest.raises(PolicyRequiredError):
        responder.investigate(
            sample_incident.incident_id,
            actor="a",
            policy_ref="",
            authority_proof={"proof": "x"},
        )


def test_resolve_requires_policy_ref(responder, sample_incident):
    rec = responder.investigate(
        sample_incident.incident_id,
        actor="a",
        policy_ref="ai://x",
        authority_proof={"proof": "x"},
    )
    with pytest.raises(PolicyRequiredError):
        responder.resolve(
            rec.incident_id,
            resolution="r",
            actor="a",
            policy_ref="",
            authority_proof={"proof": "x"},
        )


# ---------------------------------------------------------------------------
# Unit: Serialization round-trip
# ---------------------------------------------------------------------------


def test_serialization_round_trip(responder):
    rec = responder.report(
        incident_type="unauthorized_side_effect",
        description="Side effect detected",
        reported_by="agent-5",
        policy_ref="ai://capability/grant-5",
        authority_proof={"sig": "abc"},
        evidence={"trace": "123"},
        metadata={"priority": "high"},
    )
    rec = responder.investigate(
        rec.incident_id,
        actor="inv-1",
        policy_ref="ai://x",
        authority_proof={"proof": "x"},
    )
    rec = responder.resolve(
        rec.incident_id,
        resolution="Blocked action",
        actor="admin-1",
        policy_ref="ai://x",
        authority_proof={"proof": "x"},
    )

    # Export full responder state
    data = responder.to_dict()
    new_responder = IncidentResponder.from_dict(data)
    restored = new_responder.get(rec.incident_id)
    assert restored is not None
    assert restored.incident_id == rec.incident_id
    assert restored.incident_type == rec.incident_type
    assert restored.status == rec.status
    assert restored.policy_ref == rec.policy_ref
    assert restored.authority_proof == rec.authority_proof
    assert restored.evidence == rec.evidence
    assert restored.resolution == rec.resolution
    assert restored.metadata == rec.metadata
    assert len(restored.timeline) == len(rec.timeline)
    for orig_ev, rest_ev in zip(rec.timeline, restored.timeline):
        assert orig_ev.event_type == rest_ev.event_type
        assert orig_ev.actor == rest_ev.actor
        assert orig_ev.details == rest_ev.details


# ---------------------------------------------------------------------------
# Unit: Export timeline
# ---------------------------------------------------------------------------


def test_export_timeline(responder, sample_incident):
    rec = responder.investigate(
        sample_incident.incident_id,
        actor="a",
        policy_ref="x",
        authority_proof={"proof": "x"},
    )
    timeline = responder.export_timeline(rec.incident_id)
    assert isinstance(timeline, list)
    assert len(timeline) == 1
    assert timeline[0]["event_type"] == "investigate"
    assert timeline[0]["actor"] == "a"


# ---------------------------------------------------------------------------
# Unit: Edge case - multiple reports of same incident ID
# ---------------------------------------------------------------------------


def test_duplicate_incident_id(responder):
    rec1 = responder.report(
        incident_type="compromised_key",
        description="first",
        reported_by="a",
        policy_ref="ai://x",
        authority_proof={"proof": "x"},
        incident_id="dup-id",
    )
    # Reporting with the same ID should succeed (it's allowed by the responder, no collision check)
    rec2 = responder.report(
        incident_type="bad_memory",
        description="second",
        reported_by="b",
        policy_ref="ai://y",
        authority_proof={"proof": "y"},
        incident_id="dup-id",
    )
    assert rec2.incident_id == "dup-id"
    assert rec2.incident_type == IncidentType.BAD_MEMORY
    # The first one is overwritten (store uses dict). This is acceptable; no explicit duplicate-prevention rule.
    # But ensure both records can be retrieved (only the latest exists).
    retrieved = responder.get("dup-id")
    assert retrieved is not None
    assert retrieved.description == "second"


# ---------------------------------------------------------------------------
# Unit: Convenience function create_incident
# ---------------------------------------------------------------------------


def test_create_incident_convenience():
    rec = create_incident(
        incident_type="disputed_settlement",
        description="Settlement discrepancy",
        reported_by="agent-X",
        policy_ref="ai://x",
        authority_proof={"proof": "x"},
        evidence={"doc": "a"},
        metadata={"priority": "low"},
    )
    assert rec.incident_type == IncidentType.DISPUTED_SETTLEMENT
    assert rec.status == IncidentStatus.REPORTED
    assert rec.policy_ref == "ai://x"


# ---------------------------------------------------------------------------
# Unit: Timeline ordering
# ---------------------------------------------------------------------------


def test_timeline_ordering(responder, sample_incident):
    rec = responder.investigate(sample_incident.incident_id, actor="a", policy_ref="p", authority_proof={"proof": "p"})
    rec = responder.resolve(rec.incident_id, resolution="res", actor="b", policy_ref="p", authority_proof={"proof": "p"})
    rec = responder.close(rec.incident_id, actor="c", policy_ref="p", authority_proof={"proof": "p"})
    events = rec.timeline
    assert len(events) == 3
    assert events[0].event_type == "investigate"
    assert events[1].event_type == "resolve"
    assert events[2].event_type == "close"
    # Timestamps should be non-decreasing (ISO format)
    ts = [e.timestamp for e in events]
    assert ts == sorted(ts)
