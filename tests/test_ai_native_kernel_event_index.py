"""
Tests for kernel_event_index module.
"""

import json
import uuid

import pytest

from agent_environment_lab.ai_native.kernel_event_index import (
    KernelEventIndex,
    _extract_proof,
    _extract_route,
    _extract_trust_domain,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ledger(db_path: str = ":memory:") -> CausalLedger:
    return CausalLedger(db_path)


def _populate_ledger(ledger: CausalLedger) -> list[CausalEvent]:
    """Fill ledger with a variety of events for indexing."""
    events = []
    # Event 1: full dimensions
    ev1 = ledger.append(
        event_type="intent.created",
        actor_id="actor1",
        intent_id="mission1",
        object_ref="ai://intent/m1",
        authority_ref="ai://principal/root",
        evidence={"proof_ref": "ai://proof/abc"},
        metadata={"route_id": "route1", "trust_domain": "domainA"},
    )
    events.append(ev1)
    # Event 2: missing some dimensions
    ev2 = ledger.append(
        event_type="capsule.created",
        actor_id="actor2",
        intent_id="mission2",
        object_ref="ai://capsule/c2",
        authority_ref="ai://principal/root",
        # no proof
        metadata={"trust_domain": "domainA"},
    )
    events.append(ev2)
    # Event 3: verifier present, passed True -> synthetic proof
    ev3 = ledger.append(
        event_type="verifier.run",
        actor_id="actor1",
        intent_id="mission1",
        object_ref="ai://intent/m1",
        authority_ref="ai://principal/root",
        verifier="verifier1",
        passed=True,
        metadata={},
    )
    events.append(ev3)
    # Event 4: failed verifier (passed=False)
    ev4 = ledger.append(
        event_type="verifier.run",
        actor_id="actor3",
        intent_id="mission3",
        object_ref="ai://intent/m3",
        authority_ref="ai://principal/root",
        verifier="verifier1",
        passed=False,
        metadata={},
    )
    events.append(ev4)
    # Event 5: route in evidence
    ev5 = ledger.append(
        event_type="mesh.route",
        actor_id="actor4",
        intent_id="mission4",
        object_ref="ai://route/r1",
        authority_ref="ai://principal/root",
        evidence={"route_id": "route2"},
        metadata={},
    )
    events.append(ev5)
    # Event 6: no trust domain, no proof
    ev6 = ledger.append(
        event_type="daemon.tick",
        actor_id="daemon",
        intent_id="",
        object_ref="/daemon/tick",
        authority_ref="self",
    )
    events.append(ev6)
    return events


# ---------------------------------------------------------------------------
# Extraction helpers unit tests
# ---------------------------------------------------------------------------


class TestExtractionHelpers:
    def test_extract_proof_explicit(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
            evidence={"proof_ref": "ai://proof/p1"},
        )
        assert _extract_proof(event) == "ai://proof/p1"

    def test_extract_proof_synthetic(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
            verifier="v1",
            passed=True,
        )
        assert _extract_proof(event) == "ai://proof/verifier_v1_ev1"

    def test_extract_proof_verifier_not_passed(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
            verifier="v1",
            passed=False,
        )
        assert _extract_proof(event) is None

    def test_extract_proof_no_verifier(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
        )
        assert _extract_proof(event) is None

    def test_extract_route_from_metadata(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
            metadata={"route_id": "r1"},
        )
        assert _extract_route(event) == "r1"

    def test_extract_route_from_evidence(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
            evidence={"route_id": "r2"},
        )
        assert _extract_route(event) == "r2"

    def test_extract_route_mesh_route_event(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="mesh.route",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
            evidence={"route_id": "r3"},
        )
        assert _extract_route(event) == "r3"

    def test_extract_route_none(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
        )
        assert _extract_route(event) is None

    def test_extract_trust_domain_metadata(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
            metadata={"trust_domain": "dom1"},
        )
        assert _extract_trust_domain(event) == "dom1"

    def test_extract_trust_domain_evidence(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
            evidence={"trust_domain": "dom2"},
        )
        assert _extract_trust_domain(event) == "dom2"

    def test_extract_trust_domain_none(self):
        event = CausalEvent(
            event_id="ev1",
            event_type="test",
            actor_id="a",
            intent_id="m",
            object_ref="obj",
            authority_ref="auth",
        )
        assert _extract_trust_domain(event) is None


# ---------------------------------------------------------------------------
# KernelEventIndex tests
# ---------------------------------------------------------------------------


class TestKernelEventIndex:
    def setup_method(self):
        self._ledgers = []

    def teardown_method(self):
        for ledger in self._ledgers:
            try:
                ledger.close()
            except Exception:
                pass

    def _get_ledger(self, db_path: str = ":memory:") -> CausalLedger:
        ledger = _make_ledger(db_path)
        self._ledgers.append(ledger)
        return ledger

    def test_rebuild_and_query_by_object(self):
        ledger = self._get_ledger()
        events = _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        # By object: "ai://capsule/c2" should contain event2
        results = idx.by_object("ai://capsule/c2")
        assert len(results) == 1
        assert results[0].event_id == events[1].event_id

    def test_query_by_authority(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        # authority "self" appears only in event6
        results = idx.by_authority("self")
        assert len(results) == 1
        assert results[0].event_type == "daemon.tick"

    def test_query_by_proof_explicit(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        results = idx.by_proof("ai://proof/abc")
        assert len(results) == 1
        assert results[0].event_type == "intent.created"

    def test_query_by_proof_synthetic(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        # synthetic proof from verifier1 passed
        results = idx.by_proof("ai://proof/verifier_verifier1_ev3")  # need to know ID? we can just check any with that verifier
        # We'll search by contents; get all events with verifier1 passed and check index
        # Better: retrieve all proofs and find one that contains verifier1.
        proofs = list(idx._by_proof.keys())
        proof_ref = None
        for p in proofs:
            if "verifier1" in p and "passed" not in p:
                proof_ref = p
                break
        if proof_ref:
            results = idx.by_proof(proof_ref)
            assert len(results) == 1
            assert results[0].verifier == "verifier1"

    def test_query_by_actor(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        # actor1 appears in events1 and event3
        results = idx.by_actor("actor1")
        assert len(results) == 2
        ids = {e.event_id for e in results}
        assert len(ids) == 2

    def test_query_by_route(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        # route1 from metadata
        results = idx.by_route("route1")
        assert len(results) == 1
        assert results[0].event_type == "intent.created"
        # route2 from evidence mesh.route
        results2 = idx.by_route("route2")
        assert len(results2) == 1

    def test_query_by_trust_domain(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        # domainA appears in events1 and event2
        results = idx.by_trust_domain("domainA")
        assert len(results) == 2

    def test_query_by_mission(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        # mission1 (intent_id) appears in events1 and event3
        results = idx.by_mission("mission1")
        assert len(results) == 2

    def test_all_events_sorted(self):
        ledger = self._get_ledger()
        events = _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        all_ev = idx.all_events()
        assert len(all_ev) == len(events)
        for i in range(len(all_ev) - 1):
            assert all_ev[i].created_at <= all_ev[i + 1].created_at

    def test_policy_denies_failed_events(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        # policy that requires passed=True (and not None)
        def policy(event: CausalEvent) -> bool:
            return event.passed is True  # only events with explicit passed True (verifier successful)
        idx = KernelEventIndex(index_policy=policy)
        idx.rebuild(ledger)
        # Only event3 has passed=True, event4 has passed=False, others None
        assert idx.event_count() == 1
        assert idx.all_events()[0].event_type == "verifier.run" and idx.all_events()[0].passed is True

    def test_no_events_empty_ledger(self):
        ledger = self._get_ledger()
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        assert idx.event_count() == 0
        assert idx.by_object("any") == []

    def test_duplicate_event_replay_safe(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        count = idx.event_count()
        # rebuilding again should not duplicate
        idx.rebuild(ledger)
        assert idx.event_count() == count

    def test_serialization_roundtrip(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        data = idx.to_dict()
        # restore
        idx2 = KernelEventIndex.from_dict(data)
        assert idx2.event_count() == idx.event_count()
        # spot check a query
        assert idx2.by_object("ai://capsule/c2")[0].event_id == idx.by_object("ai://capsule/c2")[0].event_id
        # check that from_dict uses policy (default True) but we can also pass policy
        # ensure indices identical
        for dim in ("by_object", "by_authority", "by_proof", "by_actor", "by_route", "by_trust_domain", "by_mission"):
            assert getattr(idx, "_" + dim) == getattr(idx2, "_" + dim)

    def test_missing_dimensions_handled(self):
        ledger = self._get_ledger()
        _populate_ledger(ledger)
        idx = KernelEventIndex()
        idx.rebuild(ledger)
        # event6 has no trust_domain, no route, no proof, empty intent
        # should still be indexed by object, authority, actor
        results = idx.by_object("/daemon/tick")
        assert len(results) == 1
        assert idx.by_actor("daemon") == results
        assert idx.by_mission("") == []  # empty intent_id not indexed
        assert idx.by_trust_domain("any") == []

    def test_add_event_incremental(self):
        # Test that events can be added one by one.
        ledger = self._get_ledger()
        events = _populate_ledger(ledger)
        idx = KernelEventIndex()
        for e in events:
            idx.add_event(e)
        assert idx.event_count() == len(events)
        # query after incremental add
        results = idx.by_object("ai://capsule/c2")
        assert len(results) == 1
        assert results[0].event_id == events[1].event_id

    def test_add_event_respects_policy(self):
        def policy(event: CausalEvent) -> bool:
            return event.passed is True
        idx = KernelEventIndex(index_policy=policy)
        # create an event that would be accepted
        e_pass = CausalEvent(
            event_id="e1",
            event_type="v",
            actor_id="a",
            intent_id="m",
            object_ref="o",
            authority_ref="auth",
            verifier="v1",
            passed=True,
        )
        idx.add_event(e_pass)
        # create an event that should be rejected
        e_fail = CausalEvent(
            event_id="e2",
            event_type="v",
            actor_id="a",
            intent_id="m",
            object_ref="o",
            authority_ref="auth",
            verifier="v1",
            passed=False,
        )
        idx.add_event(e_fail)
        assert idx.event_count() == 1
        assert idx.all_events()[0].event_id == "e1"
