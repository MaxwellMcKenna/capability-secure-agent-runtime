"""
Tests for intent_preemption_model module.

Covers:
  - Evaluation of decisions based on context (emergency stop, stale authority,
    budget exhausted, high risk, low priority, normal).
  - Applying a decision and verifying state transitions and events.
  - Serialization (via to_dict-like functionality – we'll test PreemptionState
    and PreemptionEvent dict representations manually).
  - Denial/failure: attempting to transition from terminal state.
  - Edge case: invalid decision type.
"""

import json
import os
import tempfile
from datetime import datetime, timezone

import pytest

from agent_environment_lab.ai_native.intent_preemption_model import (
    DECISION_TYPES,
    PREEMPTION_STATUSES,
    PreemptionContext,
    PreemptionDecision,
    PreemptionState,
    PreemptionEvent,
    InvalidPreemptionDecisionError,
    InvalidPreemptionTransitionError,
    PreemptionStateNotFoundError,
    PreemptionStateStore,
    PreemptionModel,
    _now_iso,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dictable_state(state: PreemptionState) -> dict:
    return {
        "intent_id": state.intent_id,
        "status": state.status,
        "last_decision": state.last_decision,
        "reason": state.reason,
        "updated_at": state.updated_at,
        "metadata": state.metadata,
    }


def _dictable_event(event: PreemptionEvent) -> dict:
    return {
        "event_id": event.event_id,
        "intent_id": event.intent_id,
        "from_status": event.from_status,
        "to_status": event.to_status,
        "decision": event.decision,
        "reason": event.reason,
        "timestamp": event.timestamp,
        "metadata": event.metadata,
    }


# ---------------------------------------------------------------------------
# Tests for PreemptionStateStore
# ---------------------------------------------------------------------------


class TestPreemptionStateStore:
    def test_ensure_state_creates_active(self):
        db = tempfile.mktemp(suffix=".db")
        try:
            store = PreemptionStateStore(db)
            state = store.ensure_state("intent-1")
            assert state.intent_id == "intent-1"
            assert state.status == "active"
            assert state.last_decision == ""
            # Calling again returns same
            state2 = store.ensure_state("intent-1")
            assert state2.intent_id == "intent-1"
            assert state2.status == "active"
            store.close()
        finally:
            if os.path.exists(db):
                os.unlink(db)

    def test_get_state_returns_none_if_not_found(self):
        db = tempfile.mktemp(suffix=".db")
        try:
            store = PreemptionStateStore(db)
            assert store.get_state("nonexistent") is None
            store.close()
        finally:
            if os.path.exists(db):
                os.unlink(db)

    def test_require_state_raises(self):
        db = tempfile.mktemp(suffix=".db")
        try:
            store = PreemptionStateStore(db)
            with pytest.raises(PreemptionStateNotFoundError):
                store.require_state("missing")
            store.close()
        finally:
            if os.path.exists(db):
                os.unlink(db)

    def test_transition_and_events(self):
        db = tempfile.mktemp(suffix=".db")
        try:
            store = PreemptionStateStore(db)
            # Ensure initial active state
            store.ensure_state("intent-1")
            # Transition to paused
            state = store.transition(
                "intent-1", "paused", "pause", "budget exhausted",
                metadata={"key": "val"}
            )
            assert state.status == "paused"
            assert state.last_decision == "pause"
            assert state.reason == "budget exhausted"
            assert state.metadata == {"key": "val"}

            events = store.events("intent-1")
            assert len(events) == 1
            ev = events[0]
            assert ev.intent_id == "intent-1"
            assert ev.from_status == "active"
            assert ev.to_status == "paused"
            assert ev.decision == "pause"
            assert ev.reason == "budget exhausted"

            store.close()
        finally:
            if os.path.exists(db):
                os.unlink(db)

    def test_cannot_transition_from_terminal(self):
        db = tempfile.mktemp(suffix=".db")
        try:
            store = PreemptionStateStore(db)
            store.ensure_state("intent-1")
            store.transition("intent-1", "cancelled", "cancel", "test")
            with pytest.raises(InvalidPreemptionTransitionError):
                store.transition("intent-1", "active", "noop", "try resume")
            store.close()
        finally:
            if os.path.exists(db):
                os.unlink(db)


# ---------------------------------------------------------------------------
# Tests for PreemptionModel evaluation
# ---------------------------------------------------------------------------


class TestPreemptionModelEvaluate:
    def setup_method(self):
        self.store = PreemptionStateStore(":memory:")
        self.model = PreemptionModel(self.store)

    def teardown_method(self):
        self.model.close()

    def test_emergency_stop_dominates(self):
        ctx = PreemptionContext(
            intent_id="intent-1",
            emergency_stop=True,
            budget_remaining=100.0,
            risk_score=0.1,
            priority=100,
            authority_valid=True,
        )
        decision = self.model.evaluate(ctx)
        assert decision.decision_type == "emergency_stop"

    def test_stale_authority(self):
        ctx = PreemptionContext(
            intent_id="intent-1",
            authority_valid=False,
            budget_remaining=100.0,
            risk_score=0.1,
            priority=100,
        )
        decision = self.model.evaluate(ctx)
        assert decision.decision_type == "cancel"

    def test_budget_exhausted(self):
        ctx = PreemptionContext(
            intent_id="intent-1",
            budget_remaining=0.0,
            risk_score=0.1,
            priority=100,
            authority_valid=True,
        )
        decision = self.model.evaluate(ctx)
        assert decision.decision_type == "pause"

    def test_high_risk(self):
        ctx = PreemptionContext(
            intent_id="intent-1",
            risk_score=0.9,
            budget_remaining=100.0,
            priority=100,
            authority_valid=True,
        )
        decision = self.model.evaluate(ctx)
        assert decision.decision_type == "pause"

    def test_low_priority(self):
        ctx = PreemptionContext(
            intent_id="intent-1",
            priority=-10,
            budget_remaining=100.0,
            risk_score=0.1,
            authority_valid=True,
        )
        decision = self.model.evaluate(ctx)
        assert decision.decision_type == "preempt"

    def test_normal_no_preemption(self):
        ctx = PreemptionContext(
            intent_id="intent-1",
            budget_remaining=100.0,
            risk_score=0.1,
            priority=50,
            authority_valid=True,
        )
        decision = self.model.evaluate(ctx)
        assert decision.decision_type == "noop"

    def test_custom_actions(self):
        store = PreemptionStateStore(":memory:")
        model = PreemptionModel(
            store,
            stale_authority_action="preempt",
            budget_exhausted_action="defer",
        )
        try:
            # stale authority
            ctx = PreemptionContext(intent_id="i1", authority_valid=False)
            assert model.evaluate(ctx).decision_type == "preempt"
            # budget exhausted
            ctx = PreemptionContext(intent_id="i2", budget_remaining=0, authority_valid=True)
            assert model.evaluate(ctx).decision_type == "defer"
        finally:
            model.close()


# ---------------------------------------------------------------------------
# Tests for PreemptionModel apply
# ---------------------------------------------------------------------------


class TestPreemptionModelApply:
    def setup_method(self):
        self.store = PreemptionStateStore(":memory:")
        self.model = PreemptionModel(self.store)

    def teardown_method(self):
        self.model.close()

    def test_apply_noop_no_state_change(self):
        decision = PreemptionDecision(decision_type="noop", reason="all good")
        state = self.model.apply("intent-1", decision)
        assert state.status == "active"
        events = self.model.get_events("intent-1")
        assert len(events) == 0  # no event for noop

    def test_apply_preempt_records_event(self):
        decision = PreemptionDecision(decision_type="preempt", reason="low priority")
        state = self.model.apply("intent-1", decision, metadata={"source": "test"})
        assert state.status == "preempted"
        assert state.last_decision == "preempt"
        assert state.reason == "low priority"
        events = self.model.get_events("intent-1")
        assert len(events) == 1
        ev = events[0]
        assert ev.from_status == "active"
        assert ev.to_status == "preempted"
        assert ev.decision == "preempt"
        assert ev.reason == "low priority"
        assert ev.metadata == {"source": "test"}

    def test_apply_to_terminal_raises(self):
        # transition to cancelled first
        decision = PreemptionDecision(decision_type="cancel", reason="stale authority")
        self.model.apply("intent-1", decision)
        # try another
        with pytest.raises(InvalidPreemptionTransitionError):
            self.model.apply("intent-1", PreemptionDecision(decision_type="pause", reason="budget"))


# ---------------------------------------------------------------------------
# Tests for invalid decision type
# ---------------------------------------------------------------------------


class TestInvalidDecision:
    def test_invalid_decision_type_raises(self):
        with pytest.raises(InvalidPreemptionDecisionError):
            PreemptionDecision(decision_type="invalid", reason="test")


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_preemption_state_to_dict(self):
        state = PreemptionState(
            intent_id="i1",
            status="active",
            last_decision="",
            reason="",
            metadata={"a": 1},
        )
        d = _dictable_state(state)
        assert d["intent_id"] == "i1"
        assert d["status"] == "active"
        assert d["metadata"] == {"a": 1}

    def test_preemption_event_to_dict(self):
        event = PreemptionEvent(
            event_id="e1",
            intent_id="i1",
            from_status="active",
            to_status="paused",
            decision="pause",
            reason="budget",
            timestamp="2025-01-01T00:00:00Z",
            metadata={"extra": True},
        )
        d = _dictable_event(event)
        assert d["intent_id"] == "i1"
        assert d["from_status"] == "active"
        assert d["metadata"] == {"extra": True}


# ---------------------------------------------------------------------------
# Edge case: context with missing fields yields normal decision
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_missing_budget_and_risk_dont_preempt(self):
        store = PreemptionStateStore(":memory:")
        model = PreemptionModel(store)
        try:
            ctx = PreemptionContext(
                intent_id="i1",
                authority_valid=True,
                priority=5,
            )
            decision = model.evaluate(ctx)
            # priority >= min_priority (0) so ok
            assert decision.decision_type == "noop"
        finally:
            model.close()

    def test_negative_budget_is_exhausted(self):
        store = PreemptionStateStore(":memory:")
        model = PreemptionModel(store)
        try:
            ctx = PreemptionContext(
                intent_id="i1",
                budget_remaining=-1.0,
                authority_valid=True,
                risk_score=0.1,
                priority=5,
            )
            decision = model.evaluate(ctx)
            assert decision.decision_type == "pause"
        finally:
            model.close()
