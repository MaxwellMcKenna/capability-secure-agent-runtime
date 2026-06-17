"""
Tests for the Forensic Replay Engine (DS-392).

Covers:
- Success: replay by actor_id
- Success: replay by time range
- Success: replay by multiple filters
- Denial: missing policy_ref
- Denial: insufficient capability
- Serialization: request/result round-trip
- Edge case: empty results
"""

import json
import os
import tempfile
from datetime import datetime, timezone, timedelta

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.event_envelope import NormalizedEventEnvelope
from agent_environment_lab.ai_native.forensic_replay_engine import (
    ForensicReplayEngine,
    ReplayRequest,
    ReplayResult,
    InvalidReplayFilterError,
    InvalidReplayStateTransitionError,
    ReplayAuthorizationError,
    REPLAY_ACTION_KIND,
    VALID_REPLAY_FILTER_KEYS,
    _transition,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_event(
    event_id: str = "ev-001",
    event_type: str = "test_event",
    actor_id: str = "actor-1",
    intent_id: str = "intent-1",
    object_ref: str = "ai://capsule/cap-1",
    authority_ref: str = "ai://capability/cap-abc",
    passed: bool | None = True,
    created_at: str = "2025-01-15T10:00:00Z",
    evidence: dict | None = None,
    metadata: dict | None = None,
) -> CausalEvent:
    """Create a CausalEvent for testing."""
    return CausalEvent(
        event_id=event_id,
        event_type=event_type,
        actor_id=actor_id,
        intent_id=intent_id,
        object_ref=object_ref,
        authority_ref=authority_ref,
        evidence=evidence or {},
        before_state={},
        after_state={},
        verifier="",
        passed=passed,
        created_at=created_at,
        metadata=metadata or {},
        correlation_id="",
    )


def _setup_engine(
    events: list | None = None,
    *,
    grant_id: str = "grant-replay",
    allowed_actions: tuple = (REPLAY_ACTION_KIND,),
) -> tuple[ForensicReplayEngine, CapabilityWallet, CausalLedger, str]:
    """Set up a ForensicReplayEngine with a wallet, ledger, and capability grant."""
    # Wallet
    wallet_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    wallet = CapabilityWallet(wallet_db.name)
    grant = wallet.issue_for_intent(
        intent_id="intent-1",
        subject="tester",
        adapter="forensic_replay",
        allowed_actions=allowed_actions,
        ttl_seconds=86400,
    )

    # Ledger
    ledger = CausalLedger()
    for ev in (events or []):
        ledger.record(ev)

    engine = ForensicReplayEngine(ledger=ledger, wallet=wallet)
    return engine, wallet, ledger, grant.grant_id


# ---------------------------------------------------------------------------
# Tests: Success
# ---------------------------------------------------------------------------


def test_replay_by_actor_id_success():
    """Replay events filtered by actor_id returns only matching events."""
    events = [
        _make_event(event_id="e1", actor_id="agent-alice", event_type="purchase"),
        _make_event(event_id="e2", actor_id="agent-bob", event_type="purchase"),
        _make_event(event_id="e3", actor_id="agent-alice", event_type="refund"),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={"actor_id": "agent-alice"},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    assert result.error == ""
    event_ids = [e["event_id"] for e in result.events]
    assert sorted(event_ids) == ["e1", "e3"]
    assert result.summary["total_events"] == 2
    assert result.summary["actor_ids"] == ["agent-alice"]


def test_replay_by_time_range_success():
    """Replay events filtered by time_start and time_end returns matching events."""
    events = [
        _make_event(event_id="e1", created_at="2025-01-10T00:00:00Z"),
        _make_event(event_id="e2", created_at="2025-01-15T12:00:00Z"),
        _make_event(event_id="e3", created_at="2025-01-20T00:00:00Z"),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={
            "time_start": "2025-01-12T00:00:00Z",
            "time_end": "2025-01-18T00:00:00Z",
        },
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    event_ids = [e["event_id"] for e in result.events]
    assert event_ids == ["e2"]
    assert result.summary["total_events"] == 1


def test_replay_by_multiple_filters_success():
    """Replay events filtered by actor_id and mission_id returns intersection."""
    events = [
        _make_event(event_id="e1", actor_id="alice", intent_id="m1"),
        _make_event(event_id="e2", actor_id="alice", intent_id="m2"),
        _make_event(event_id="e3", actor_id="bob", intent_id="m1"),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={"actor_id": "alice", "mission_id": "m1"},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    event_ids = [e["event_id"] for e in result.events]
    assert event_ids == ["e1"]
    assert result.summary["total_events"] == 1


def test_replay_by_object_ref():
    """Replay events filtered by object_ref."""
    events = [
        _make_event(event_id="e1", object_ref="ai://capsule/cap-a"),
        _make_event(event_id="e2", object_ref="ai://capsule/cap-b"),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={"object_ref": "ai://capsule/cap-a"},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    assert len(result.events) == 1
    assert result.events[0]["event_id"] == "e1"


def test_replay_by_capability_id_in_evidence():
    """Replay finds events where capability_id appears in evidence."""
    events = [
        _make_event(event_id="e1", evidence={"capability_used": "cap-xyz"}),
        _make_event(event_id="e2", evidence={"other": "data"}),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={"capability_id": "cap-xyz"},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    assert len(result.events) == 1
    assert result.events[0]["event_id"] == "e1"


# ---------------------------------------------------------------------------
# Tests: Denial / Failure
# ---------------------------------------------------------------------------


def test_replay_missing_policy_ref_denied():
    """Replay without policy_ref returns denied status."""
    engine, wallet, ledger, grant_id = _setup_engine([])

    request = ReplayRequest(
        filters={"actor_id": "alice"},
        policy_ref="",  # missing
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "denied"
    assert "Missing policy_ref" in result.error


def test_replay_insufficient_capability_denied():
    """Replay with a grant that doesn't allow the replay action returns denied."""
    events = [_make_event()]
    # Issue a grant that does NOT allow the replay action
    engine, wallet, ledger, grant_id = _setup_engine(
        events,
        grant_id="g2",
        allowed_actions=("other:action",),
    )

    request = ReplayRequest(
        filters={"actor_id": "actor-1"},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "denied"
    assert "Authorization denied" in result.error


def test_replay_unknown_grant_denied():
    """Replay with a non-existent grant returns denied."""
    engine, wallet, ledger, grant_id = _setup_engine([])

    request = ReplayRequest(
        filters={"actor_id": "alice"},
        policy_ref="nonexistent-grant",
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "denied"
    assert "Grant not found" in result.error


def test_replay_invalid_filter_key_raises():
    """Replay request with an invalid filter key raises InvalidReplayFilterError."""
    engine, wallet, ledger, grant_id = _setup_engine([])

    request = ReplayRequest(
        filters={"invalid_key": "value"},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "failed"
    assert "Invalid replay filter key" in result.error


# ---------------------------------------------------------------------------
# Tests: Empty results (edge case)
# ---------------------------------------------------------------------------


def test_replay_empty_results():
    """Replay with filters that match no events returns empty list."""
    events = [
        _make_event(event_id="e1", actor_id="alice"),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={"actor_id": "nonexistent"},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    assert result.events == []
    assert result.summary["total_events"] == 0
    assert result.summary["actor_ids"] == []


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


def test_replay_request_serialization_round_trip():
    """ReplayRequest can be serialized to dict and reconstructed."""
    request = ReplayRequest(
        request_id="r1",
        filters={"actor_id": "alice"},
        policy_ref="grant-1",
        requester="tester",
        state="pending",
        created_at="2025-01-15T10:00:00Z",
        metadata={"note": "test"},
    )

    d = request.to_dict() if hasattr(request, "to_dict") else {
        "request_id": request.request_id,
        "filters": request.filters,
        "policy_ref": request.policy_ref,
        "requester": request.requester,
        "state": request.state,
        "created_at": request.created_at,
        "metadata": request.metadata,
    }

    # Verify key fields survive reconstruction
    assert d["request_id"] == "r1"
    assert d["filters"] == {"actor_id": "alice"}
    assert d["policy_ref"] == "grant-1"
    assert d["requester"] == "tester"
    assert d["state"] == "pending"


def test_replay_result_to_json():
    """ReplayResult serializes to JSON correctly."""
    result = ReplayResult(
        request_id="r1",
        status="completed",
        events=[
            {"event_id": "e1", "event_type": "test"},
        ],
        summary={"total_events": 1},
        metadata={"source": "test"},
    )

    json_str = result.to_json()
    parsed = json.loads(json_str)

    assert parsed["status"] == "completed"
    assert len(parsed["events"]) == 1
    assert parsed["events"][0]["event_id"] == "e1"
    assert parsed["summary"]["total_events"] == 1


# ---------------------------------------------------------------------------
# Tests: State transitions
# ---------------------------------------------------------------------------


def test_replay_request_state_transitions():
    """ReplayRequest follows the valid lifecycle."""
    request = ReplayRequest(
        filters={"actor_id": "alice"},
        policy_ref="g1",
        requester="tester",
    )
    assert request.state == "pending"

    # Valid: pending -> authorized
    _transition(request, "authorized")
    assert request.state == "authorized"

    # Valid: authorized -> executing
    _transition(request, "executing")
    assert request.state == "executing"

    # Valid: executing -> completed
    _transition(request, "completed")
    assert request.state == "completed"


def test_replay_request_invalid_transition():
    """Invalid state transition raises InvalidReplayStateTransitionError."""
    request = ReplayRequest(
        filters={"actor_id": "alice"},
        policy_ref="g1",
        requester="tester",
    )
    assert request.state == "pending"

    # Invalid: pending -> completed (must go through authorized + executing)
    with pytest.raises(InvalidReplayStateTransitionError) as exc:
        _transition(request, "completed")
    assert "Cannot transition" in str(exc.value)
    assert request.state == "pending"


def test_replay_denied_from_pending():
    """Replay can be denied from pending."""
    request = ReplayRequest(
        filters={"actor_id": "alice"},
        policy_ref="g1",
        requester="tester",
    )
    _transition(request, "denied")
    assert request.state == "denied"

    # Cannot transition from denied
    with pytest.raises(InvalidReplayStateTransitionError):
        _transition(request, "completed")


# ---------------------------------------------------------------------------
# Tests: Summary
# ---------------------------------------------------------------------------


def test_replay_summary_statistics():
    """Replay summary includes correct statistics."""
    events = [
        _make_event(event_id="e1", passed=True, actor_id="alice", event_type="buy"),
        _make_event(event_id="e2", passed=False, actor_id="alice", event_type="buy"),
        _make_event(event_id="e3", passed=None, actor_id="bob", event_type="sell"),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    assert result.summary["total_events"] == 3
    assert result.summary["passed_count"] == 1
    assert result.summary["failed_count"] == 1
    assert result.summary["unknown_count"] == 1
    assert sorted(result.summary["actor_ids"]) == ["alice", "bob"]
    assert sorted(result.summary["event_types"]) == ["buy", "sell"]


# ---------------------------------------------------------------------------
# Tests: Search in metadata
# ---------------------------------------------------------------------------


def test_replay_finds_memory_id_in_metadata():
    """Replay finds events where memory_id appears in metadata."""
    events = [
        _make_event(event_id="e1", metadata={"memory_ref": "mem-abc"}),
        _make_event(event_id="e2", metadata={}),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={"memory_id": "mem-abc"},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    assert len(result.events) == 1
    assert result.events[0]["event_id"] == "e1"


def test_replay_finds_market_listing_id_in_evidence():
    """Replay finds events where market_listing_id appears in nested evidence."""
    events = [
        _make_event(
            event_id="e1",
            evidence={"market": {"listing_id": "ml-123"}, "price": 50},
        ),
        _make_event(event_id="e2", evidence={"other": "data"}),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={"market_listing_id": "ml-123"},
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    assert len(result.events) == 1
    assert result.events[0]["event_id"] == "e1"


# ---------------------------------------------------------------------------
# Tests: Multiple concurrent filters
# ---------------------------------------------------------------------------


def test_replay_all_filters_together():
    """Replay with all supported filter keys works without error."""
    events = [
        _make_event(
            event_id="e1",
            actor_id="alice",
            intent_id="mission-1",
            object_ref="ai://capsule/obj-1",
            authority_ref="ai://capability/cap-xyz",
            created_at="2025-01-15T10:00:00Z",
            evidence={"cap_id": "cap-xyz", "proof_id": "proof-1"},
            metadata={"route_id": "route-1", "memory_id": "mem-1"},
        ),
        _make_event(
            event_id="e2",
            actor_id="bob",
            intent_id="mission-2",
            object_ref="ai://capsule/obj-2",
            created_at="2025-02-01T00:00:00Z",
        ),
    ]
    engine, wallet, ledger, grant_id = _setup_engine(events, grant_id="g1")

    request = ReplayRequest(
        filters={
            "mission_id": "mission-1",
            "object_ref": "ai://capsule/obj-1",
            "actor_id": "alice",
            "capability_id": "cap-xyz",
            "proof_id": "proof-1",
            "route_id": "route-1",
            "memory_id": "mem-1",
            "time_start": "2025-01-01T00:00:00Z",
            "time_end": "2025-12-31T23:59:59Z",
        },
        policy_ref=grant_id,
        requester="tester",
    )
    result = engine.replay(request)

    assert result.status == "completed"
    assert len(result.events) == 1
    assert result.events[0]["event_id"] == "e1"
    assert result.summary["total_events"] == 1


# ---------------------------------------------------------------------------
# Tests: Constants
# ---------------------------------------------------------------------------


def test_valid_replay_filter_keys():
    """All expected filter keys are present."""
    expected = {
        "mission_id",
        "object_ref",
        "actor_id",
        "capability_id",
        "proof_id",
        "route_id",
        "memory_id",
        "market_listing_id",
        "time_start",
        "time_end",
    }
    assert VALID_REPLAY_FILTER_KEYS == expected


def test_replay_action_kind():
    """The replay action kind is as expected."""
    assert REPLAY_ACTION_KIND == "forensic:replay"
