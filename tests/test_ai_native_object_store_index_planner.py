"""Tests for object store index planner."""

import pytest

from agent_environment_lab.ai_native.object_store_index_planner import (
    ObjectStoreIndexPlanner,
    IndexPlan,
    IndexSpec,
    PlanState,
    AuthorizationError,
    InvalidRefsError,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref


VALID_PROOF = {"capabilities": ["object_store.index_planner"]}
INVALID_PROOF = {"capabilities": ["something_else"]}


@pytest.fixture
def planner():
    return ObjectStoreIndexPlanner(db_path=":memory:")


class TestPlanIndexes:
    def test_empty_refs(self, planner):
        plan = planner.plan_indexes([], capability_proof=VALID_PROOF)
        assert plan.state == PlanState.PLANNED.value
        assert len(plan.entries) == 0

    def test_single_intent(self, planner):
        refs = [make_object_ref("intent", "test-1")]
        plan = planner.plan_indexes(refs, capability_proof=VALID_PROOF)
        assert plan.state == PlanState.PLANNED.value
        fields = {(e.object_kind, e.field) for e in plan.entries}
        assert ("intent", "intent_id") in fields
        assert ("intent", "state") in fields
        assert len(plan.entries) == 2

    def test_multiple_kinds(self, planner):
        refs = [
            make_object_ref("intent", "i1"),
            make_object_ref("contract", "c1"),
            make_object_ref("event", "e1"),
        ]
        plan = planner.plan_indexes(refs, capability_proof=VALID_PROOF)
        assert plan.state == PlanState.PLANNED.value
        fields = {(e.object_kind, e.field) for e in plan.entries}
        # refs category entries
        assert ("intent", "intent_id") in fields
        assert ("contract", "contract_id") in fields
        assert ("event", "event_id") in fields
        # lifecycle
        assert ("intent", "state") in fields
        assert ("contract", "state") in fields
        assert ("event", "kind") in fields
        # events-specific
        assert ("event", "event_type") in fields
        assert ("event", "timestamp") in fields
        # ensure no entries for missing kinds
        for entry in plan.entries:
            assert entry.object_kind != "principal"

    def test_state_events_recorded(self, planner):
        refs = [make_object_ref("intent", "i1")]
        plan = planner.plan_indexes(refs, capability_proof=VALID_PROOF)
        events = planner.get_events(plan.plan_id)
        assert len(events) >= 1
        states = [(e.from_state, e.to_state) for e in events]
        assert ("", "created") in states
        assert ("created", "analyzing") in states
        assert ("analyzing", "planned") in states

    def test_serialization(self, planner):
        refs = [make_object_ref("intent", "i1")]
        plan = planner.plan_indexes(refs, capability_proof=VALID_PROOF)
        reloaded = planner.get_plan(plan.plan_id)
        assert reloaded is not None
        assert reloaded.plan_id == plan.plan_id
        assert reloaded.state == plan.state
        assert len(reloaded.entries) == len(plan.entries)
        reloaded_fields = {(e.category, e.object_kind, e.field) for e in reloaded.entries}
        original_fields = {(e.category, e.object_kind, e.field) for e in plan.entries}
        assert reloaded_fields == original_fields

    def test_authorization_denied_no_proof(self, planner):
        with pytest.raises(AuthorizationError, match="No capability proof"):
            planner.plan_indexes([], capability_proof=None)

    def test_authorization_denied_insufficient(self, planner):
        with pytest.raises(AuthorizationError, match="missing required capability"):
            planner.plan_indexes([], capability_proof=INVALID_PROOF)

    def test_invalid_ref_raises(self, planner):
        with pytest.raises(InvalidRefsError):
            planner.plan_indexes(["not_a_ref"], capability_proof=VALID_PROOF)

    def test_unknown_kind_skipped(self, planner):
        refs = [make_object_ref("intent", "i1"), "ai://foobar/someid"]
        plan = planner.plan_indexes(refs, capability_proof=VALID_PROOF)
        # The unknown kind should not affect the plan; only intent entries should appear
        for entry in plan.entries:
            assert entry.object_kind == "intent"
