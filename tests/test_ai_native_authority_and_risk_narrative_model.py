"""Tests for the authority and risk narrative model."""

import os
import sys
import tempfile
import uuid

import pytest

# Ensure the source tree is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agent_environment_lab.ai_native.authority_and_risk_narrative_model import (
    NarrativeService,
    NarrativeRequest,
    NarrativeRecord,
    NarrativeError,
    AuthorityDeniedError,
    PolicyDeniedError,
    StopTriggeredError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.emergency_stop import EmergencyStop
from agent_environment_lab.ai_native.policy_engine import (
    PolicyEngine,
    PolicyAction,
    ConstraintContext,
)
from agent_environment_lab.ai_native.constraint_field import ConstraintField


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_wallet() -> CapabilityWallet:
    return CapabilityWallet(":memory:")


def _make_policy_engine() -> PolicyEngine:
    return PolicyEngine(":memory:")


def _make_causal_ledger() -> CausalLedger:
    return CausalLedger(":memory:")


def _make_emergency_stop() -> EmergencyStop:
    return EmergencyStop(":memory:")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestNarrativeServiceSuccess:
    def test_submit_and_authorize_succeeds(self):
        wallet = _make_wallet()
        policy_engine = _make_policy_engine()
        ledger = _make_causal_ledger()
        estop = _make_emergency_stop()

        svc = NarrativeService(
            db_path=":memory:",
            wallet=wallet,
            policy_engine=policy_engine,
            causal_ledger=ledger,
            emergency_stop=estop,
        )

        # Issue a grant that covers the desired action
        actor = "agent-1"
        intent = "intent-1"
        grant = wallet.issue_for_intent(
            intent_id=intent,
            subject=actor,
            allowed_actions=["execute", "*"],
            ttl_seconds=3600,
        )

        # Add a permissive policy rule (default is allow if no rules match,
        # but to be explicit we add an allow-all rule)
        policy_engine.add_rule(
            domain="command",
            rule_name="allow_all",
            effect="allow",
            config={},
        )

        narrative_id = _generate_id()
        request = NarrativeRequest(
            narrative_id=narrative_id,
            actor_id=actor,
            intent_id=intent,
            action_type="execute",
            target="target-1",
            reason="test",
            expires_at="2099-01-01T00:00:00Z",
            rollback_plan={"steps": ["revoke grant"]},
        )

        record = svc.submit(request)
        assert record.status == "pending"

        # Authorize
        authorized = svc.authorize(narrative_id, grant.grant_id)
        assert authorized.status == "authorized"
        assert authorized.grant_id == grant.grant_id

        # Verify record in DB
        fetched = svc.get(narrative_id)
        assert fetched is not None
        assert fetched.status == "authorized"

        # Verify event recorded
        events = svc.events(narrative_id)
        assert len(events) == 2  # submit + authorize
        assert events[-1].to_status == "authorized"

    def test_rollback_succeeds(self):
        wallet = _make_wallet()
        svc = NarrativeService(db_path=":memory:", wallet=wallet)
        actor = "agent-2"
        intent = "intent-2"
        grant = wallet.issue_for_intent(
            intent_id=intent,
            subject=actor,
            allowed_actions=["*"],
            ttl_seconds=3600,
        )

        narrative_id = _generate_id()
        request = NarrativeRequest(
            narrative_id=narrative_id,
            actor_id=actor,
            intent_id=intent,
            action_type="read",
            target="target-2",
            expires_at="2099-01-01T00:00:00Z",
            rollback_plan={"steps": []},
        )
        svc.submit(request)
        svc.authorize(narrative_id, grant.grant_id)

        # Rollback
        record = svc.rollback(narrative_id, reason="no longer needed")
        assert record.status == "revoked"

        # Grant should be revoked
        updated_grant = wallet.get(grant.grant_id)
        assert updated_grant is not None
        assert updated_grant.status == "revoked"


class TestNarrativeServiceDenial:
    def test_authorize_fails_wrong_action(self):
        wallet = _make_wallet()
        svc = NarrativeService(db_path=":memory:", wallet=wallet)
        grant = wallet.issue_for_intent(
            intent_id="i1",
            subject="a1",
            allowed_actions=["read"],  # only read
            ttl_seconds=3600,
        )

        nid = _generate_id()
        request = NarrativeRequest(
            narrative_id=nid,
            actor_id="a1",
            intent_id="i1",
            action_type="write",  # not allowed
            target="t",
            expires_at="2099-01-01T00:00:00Z",
        )
        svc.submit(request)
        with pytest.raises(AuthorityDeniedError):
            svc.authorize(nid, grant.grant_id)

    def test_authorize_fails_expired_grant(self):
        wallet = _make_wallet()
        svc = NarrativeService(db_path=":memory:", wallet=wallet)
        # Grant that has already expired (set TTL to 0/ past)
        grant = wallet.issue_for_intent(
            intent_id="i1",
            subject="a1",
            allowed_actions=["*"],
            ttl_seconds=0,  # immediately expired
        )

        nid = _generate_id()
        request = NarrativeRequest(
            narrative_id=nid,
            actor_id="a1",
            intent_id="i1",
            action_type="read",
            target="t",
            expires_at="2099-01-01T00:00:00Z",
        )
        svc.submit(request)
        with pytest.raises(AuthorityDeniedError):
            svc.authorize(nid, grant.grant_id)

    def test_authorize_fails_policy_deny(self):
        wallet = _make_wallet()
        policy_engine = _make_policy_engine()
        policy_engine.add_rule(
            domain="command",
            rule_name="deny_all",
            effect="deny",
            config={},
        )
        svc = NarrativeService(db_path=":memory:", wallet=wallet, policy_engine=policy_engine)

        grant = wallet.issue_for_intent(
            intent_id="i1",
            subject="a1",
            allowed_actions=["*"],
            ttl_seconds=3600,
        )
        nid = _generate_id()
        request = NarrativeRequest(
            narrative_id=nid,
            actor_id="a1",
            intent_id="i1",
            action_type="read",
            target="t",
            expires_at="2099-01-01T00:00:00Z",
        )
        svc.submit(request)
        with pytest.raises(PolicyDeniedError):
            svc.authorize(nid, grant.grant_id)

    def test_authorize_fails_emergency_stop(self):
        wallet = _make_wallet()
        estop = _make_emergency_stop()
        # Activate a global stop
        stop = estop.activate(scope="global", reason="shutdown")
        assert stop.scope == "global"

        svc = NarrativeService(db_path=":memory:", wallet=wallet, emergency_stop=estop)

        grant = wallet.issue_for_intent(
            intent_id="i1",
            subject="a1",
            allowed_actions=["*"],
            ttl_seconds=3600,
        )
        nid = _generate_id()
        request = NarrativeRequest(
            narrative_id=nid,
            actor_id="a1",
            intent_id="i1",
            action_type="read",
            target="t",
            expires_at="2099-01-01T00:00:00Z",
        )
        svc.submit(request)
        with pytest.raises(StopTriggeredError):
            svc.authorize(nid, grant.grant_id)

    def test_check_dry_run(self):
        wallet = _make_wallet()
        svc = NarrativeService(db_path=":memory:", wallet=wallet)
        grant = wallet.issue_for_intent(
            intent_id="i1",
            subject="a1",
            allowed_actions=["read"],
            ttl_seconds=3600,
        )

        nid = _generate_id()
        request = NarrativeRequest(
            narrative_id=nid,
            actor_id="a1",
            intent_id="i1",
            action_type="write",  # not allowed
            target="t",
            expires_at="2099-01-01T00:00:00Z",
        )
        allowed, reason = svc.check(request, grant.grant_id)
        assert not allowed
        assert "write" in reason

        # Good case
        request.action_type = "read"
        allowed, reason = svc.check(request, grant.grant_id)
        assert allowed

    def test_cannot_authorize_non_pending(self):
        wallet = _make_wallet()
        svc = NarrativeService(db_path=":memory:", wallet=wallet)
        grant = wallet.issue_for_intent(
            intent_id="i1",
            subject="a1",
            allowed_actions=["*"],
            ttl_seconds=3600,
        )
        nid = _generate_id()
        request = NarrativeRequest(
            narrative_id=nid,
            actor_id="a1",
            intent_id="i1",
            action_type="read",
            target="t",
            expires_at="2099-01-01T00:00:00Z",
        )
        svc.submit(request)
        svc.authorize(nid, grant.grant_id)

        # Trying to authorize again should fail
        with pytest.raises(Exception):  # InvalidStatusTransitionError
            svc.authorize(nid, grant.grant_id)

    def test_rollback_non_authorized(self):
        wallet = _make_wallet()
        svc = NarrativeService(db_path=":memory:", wallet=wallet)
        nid = _generate_id()
        request = NarrativeRequest(
            narrative_id=nid,
            actor_id="a1",
            intent_id="i1",
            action_type="read",
            target="t",
            expires_at="2099-01-01T00:00:00Z",
        )
        svc.submit(request)
        # Rollback a pending narrative should raise RollbackError
        with pytest.raises(Exception):
            svc.rollback(nid, reason="test")


class TestNarrativeSerialization:
    def test_serialize_deserialize(self):
        wallet = _make_wallet()
        svc = NarrativeService(db_path=":memory:", wallet=wallet)
        grant = wallet.issue_for_intent(
            intent_id="i1",
            subject="a1",
            allowed_actions=["read"],
            ttl_seconds=3600,
        )
        nid = _generate_id()
        request = NarrativeRequest(
            narrative_id=nid,
            actor_id="a1",
            intent_id="i1",
            action_type="read",
            target="t",
            reason="test",
            expires_at="2099-01-01T00:00:00Z",
            policy_refs=["pol-1"],
            rollback_plan={"steps": ["step1"]},
            metadata={"key": "value"},
        )
        svc.submit(request)
        record = svc.get(nid)
        d = record.to_dict()
        restored = NarrativeRecord.from_dict(d)
        assert restored.narrative_id == record.narrative_id
        assert restored.status == record.status
        assert restored.rollback_plan == record.rollback_plan
        assert restored.metadata == record.metadata
        assert restored.policy_refs == record.policy_refs


class TestNarrativeEvents:
    def test_event_chain(self):
        wallet = _make_wallet()
        svc = NarrativeService(db_path=":memory:", wallet=wallet)
        grant = wallet.issue_for_intent(
            intent_id="i1",
            subject="a1",
            allowed_actions=["read"],
            ttl_seconds=3600,
        )
        nid = _generate_id()
        request = NarrativeRequest(
            narrative_id=nid,
            actor_id="a1",
            intent_id="i1",
            action_type="read",
            target="t",
            expires_at="2099-01-01T00:00:00Z",
        )
        svc.submit(request)
        svc.authorize(nid, grant.grant_id)
        svc.rollback(nid, reason="test")
        events = svc.events(nid)
        assert len(events) == 3
        assert events[0].to_status == "pending"
        assert events[1].to_status == "authorized"
        assert events[2].to_status == "revoked"
