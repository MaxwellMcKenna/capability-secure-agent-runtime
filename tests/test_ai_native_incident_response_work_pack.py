"""
Tests for the incident response work pack module.
"""

import json
import uuid

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.incident_response_work_pack import (
    IncidentResponseWorkPack,
    IncidentResponseSpec,
    IncidentResponseRecord,
    IncidentStateEvent,
    InvalidIncidentStateError,
    MissingGrantError,
    IncidentNotFoundError,
)
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_wallet_with_grant(allowed_actions=("incident:contain",)):
    wallet = CapabilityWallet(":memory:")
    grant = wallet.issue(
        principal="alice",
        allowed_actions=allowed_actions,
        adapter="incident_response_work_pack",
        tenant="test",
        expires_in_seconds=3600,
    )
    return wallet, grant.grant_id


def _create_ledger():
    return CausalLedger()


def _create_intent_store():
    return IntentCellStore()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestIncidentResponseWorkPack:
    def test_create_and_record(self):
        """Create an incident and verify the record and intent cell events."""
        intent_store = _create_intent_store()
        ledger = _create_ledger()
        wallet, _ = _create_wallet_with_grant()
        pack = IncidentResponseWorkPack(intent_store, wallet, ledger)

        spec = IncidentResponseSpec(
            incident_id="inc-001",
            description="Test incident",
            affected_system="example",
            reported_by="tester",
            severity="high",
        )
        record = pack.create_incident(spec)

        assert record.incident_id == "inc-001"
        assert record.state == "DETECTING"
        assert record.intent_id != ""

        # Check intent cell was created with correct metadata
        intent = intent_store.require(record.intent_id)
        assert intent.goal.startswith("Respond to incident inc-001")

        # Check that an initial transition event was recorded
        events = pack.get_events("inc-001")
        assert len(events) == 1
        assert events[0].from_state == ""
        assert events[0].to_state == "DETECTING"

    def test_successful_flow(self):
        """Transition through all states with valid grants."""
        intent_store = _create_intent_store()
        ledger = _create_ledger()
        wallet = CapabilityWallet(":memory:")

        # Issue separate grants for each required action
        actions = [
            "incident:contain",
            "incident:gather_evidence",
            "incident:revoke",
            "incident:rollback",
            "incident:recover",
            "incident:report",
        ]
        grant_ids = {}
        for action in actions:
            grant = wallet.issue(
                principal="alice",
                allowed_actions=(action,),
                adapter="incident_response_work_pack",
                tenant="test",
                expires_in_seconds=3600,
            )
            grant_ids[action] = grant.grant_id

        pack = IncidentResponseWorkPack(intent_store, wallet, ledger)

        spec = IncidentResponseSpec(
            incident_id="inc-002",
            description="Full flow",
            affected_system="example",
            reported_by="tester",
        )
        record = pack.create_incident(spec)

        # DETECTING -> CONTAINING
        record = pack.transition(
            "inc-002", "CONTAINING", grant_id=grant_ids["incident:contain"],
            reason="Contain the incident",
        )
        assert record.state == "CONTAINING"

        # CONTAINING -> GATHERING_EVIDENCE
        record = pack.transition(
            "inc-002", "GATHERING_EVIDENCE", grant_id=grant_ids["incident:gather_evidence"],
            reason="Collect evidence",
        )
        assert record.state == "GATHERING_EVIDENCE"

        # GATHERING_EVIDENCE -> REVOKING
        record = pack.transition(
            "inc-002", "REVOKING", grant_id=grant_ids["incident:revoke"],
            reason="Revoke compromised credentials",
        )
        assert record.state == "REVOKING"

        # REVOKING -> ROLLING_BACK
        record = pack.transition(
            "inc-002", "ROLLING_BACK", grant_id=grant_ids["incident:rollback"],
            reason="Rollback changes",
        )
        assert record.state == "ROLLING_BACK"

        # ROLLING_BACK -> RECOVERING
        record = pack.transition(
            "inc-002", "RECOVERING", grant_id=grant_ids["incident:recover"],
            reason="Recover service",
        )
        assert record.state == "RECOVERING"

        # RECOVERING -> GENERATING_REPORT
        record = pack.transition(
            "inc-002", "GENERATING_REPORT", grant_id=grant_ids["incident:report"],
            reason="Generate report",
        )
        assert record.state == "GENERATING_REPORT"

        # GENERATING_REPORT -> COMPLETED  (no grant required)
        record = pack.transition(
            "inc-002", "COMPLETED", grant_id="any",  # any string, no grant checked
            reason="Done",
        )
        assert record.state == "COMPLETED"

        # Verify all events recorded (initial + 7 transitions = 8)
        events = pack.get_events("inc-002")
        assert len(events) == 8
        state_sequence = [e.to_state for e in events]
        assert state_sequence == [
            "DETECTING", "CONTAINING", "GATHERING_EVIDENCE", "REVOKING",
            "ROLLING_BACK", "RECOVERING", "GENERATING_REPORT", "COMPLETED",
        ]

    def test_missing_grant_fails(self):
        """Attempting a transition without the correct grant should raise MissingGrantError."""
        intent_store = _create_intent_store()
        ledger = _create_ledger()
        wallet = CapabilityWallet(":memory:")
        # Grant that does NOT contain 'incident:revoke'
        grant = wallet.issue(
            principal="bob",
            allowed_actions=("incident:contain",),
            adapter="incident_response_work_pack",
            tenant="test",
        )
        pack = IncidentResponseWorkPack(intent_store, wallet, ledger)

        spec = IncidentResponseSpec(
            incident_id="inc-003",
            description="Fail fast",
            affected_system="example",
            reported_by="tester",
        )
        record = pack.create_incident(spec)

        # Successfully move to CONTAINING (grant covers contain)
        record = pack.transition(
            "inc-003", "CONTAINING", grant_id=grant.grant_id, reason="ok"
        )

        # Try to move to REVOKING (requires 'incident:revoke', which the grant lacks)
        with pytest.raises(MissingGrantError):
            pack.transition(
                "inc-003", "REVOKING", grant_id=grant.grant_id, reason="should fail"
            )

        # State should remain CONTAINING
        assert record.state == "CONTAINING"

    def test_invalid_transition_raises(self):
        """Attempting to skip a state should raise InvalidIncidentStateError."""
        intent_store = _create_intent_store()
        ledger = _create_ledger()
        wallet = CapabilityWallet(":memory:")
        grant = wallet.issue(
            principal="alice",
            allowed_actions=("incident:revoke",),
            adapter="incident_response_work_pack",
            tenant="test",
        )
        pack = IncidentResponseWorkPack(intent_store, wallet, ledger)

        spec = IncidentResponseSpec(
            incident_id="inc-004",
            description="Skip state",
            affected_system="example",
            reported_by="tester",
        )
        record = pack.create_incident(spec)

        with pytest.raises(InvalidIncidentStateError):
            pack.transition(
                "inc-004", "REVOKING", grant_id=grant.grant_id,
                reason="should not work",
            )

    def test_serialization_roundtrip(self):
        """IncidentResponseRecord can be serialized and deserialized."""
        record = IncidentResponseRecord(
            incident_id="inc-005",
            intent_id="int-123",
            state="CONTAINING",
            description="test",
            affected_system="x",
            reported_by="y",
            severity="critical",
        )
        as_dict = record.to_dict()
        restored = IncidentResponseRecord.from_dict(as_dict)
        assert restored.incident_id == record.incident_id
        assert restored.state == record.state
        assert restored.intent_id == record.intent_id

        # JSON roundtrip
        from src.agent_environment_lab.ai_native.incident_response_work_pack import (
            record_to_json, record_from_json,
        )
        json_str = record_to_json(record)
        restored2 = record_from_json(json_str)
        assert restored2.to_dict() == restored.to_dict()

    def test_edge_case_double_transition_to_same_terminal(self):
        """Cannot transition from COMPLETED."""
        intent_store = _create_intent_store()
        ledger = _create_ledger()
        wallet = CapabilityWallet(":memory:")
        # Grant for all needed, but we'll only move to COMPLETED directly? No, we need full flow
        # Simpler: create incident, bypass grants with a valid grant for each step up to COMPLETED
        grant = wallet.issue(
            principal="alice",
            allowed_actions=("incident:contain", "incident:gather_evidence",
                             "incident:revoke", "incident:rollback",
                             "incident:recover", "incident:report"),
            adapter="incident_response_work_pack",
            tenant="test",
        )
        pack = IncidentResponseWorkPack(intent_store, wallet, ledger)

        spec = IncidentResponseSpec(
            incident_id="inc-006",
            description="Terminal test",
            affected_system="example",
            reported_by="tester",
        )
        record = pack.create_incident(spec)

        for next_state in (
            "CONTAINING",
            "GATHERING_EVIDENCE",
            "REVOKING",
            "ROLLING_BACK",
            "RECOVERING",
            "GENERATING_REPORT",
            "COMPLETED",
        ):
            record = pack.transition(
                "inc-006", next_state, grant_id=grant.grant_id,
            )

        assert record.state == "COMPLETED"
        with pytest.raises(InvalidIncidentStateError):
            pack.transition("inc-006", "FAILED", grant_id=grant.grant_id)
