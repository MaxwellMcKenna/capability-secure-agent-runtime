"""
Tests for the decision trace query language module.

Covers success, denial, serialization, and edge cases.
"""

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import pytest

from agent_environment_lab.ai_native.decision_trace_query_language import (
    DecisionTraceQuery,
    DecisionTraceResult,
    DecisionTraceEngine,
    AuthorizationNode,
    EvidenceItem,
    AlternativeDecision,
    DecisionTraceAuthorizationError,
    DecisionTraceTransitionError,
)


# ---------------------------------------------------------------------------
# Test stubs
# ---------------------------------------------------------------------------

@dataclass
class StubEvent:
    event_id: str
    event_type: str = ""
    actor_id: str = ""
    intent_id: str = ""
    object_ref: str = ""
    authority_ref: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    before_state: Dict[str, Any] = field(default_factory=dict)
    after_state: Dict[str, Any] = field(default_factory=dict)
    verifier: str = ""
    passed: Optional[bool] = None
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class StubEventStore:
    """Simple in-memory event store for testing."""
    def __init__(self, events: List[StubEvent] = None):
        self._events = events or []

    def list(
        self,
        event_type: Optional[str] = None,
        actor_id: Optional[str] = None,
        intent_id: Optional[str] = None,
        object_ref: Optional[str] = None,
    ) -> List[StubEvent]:
        result = []
        for e in self._events:
            if event_type is not None and e.event_type != event_type:
                continue
            if actor_id is not None and e.actor_id != actor_id:
                continue
            if intent_id is not None and e.intent_id != intent_id:
                continue
            if object_ref is not None and e.object_ref != object_ref:
                continue
            result.append(e)
        return result


@dataclass
class StubGrant:
    grant_id: str
    intent_id: str
    subject: str
    adapter: str
    allowed_actions: Set[str] = field(default_factory=set)
    caveats: List[str] = field(default_factory=list)
    parent_grant_id: Optional[str] = None
    status: str = "active"
    expires_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class StubAuthorityDecision:
    allowed: bool


class StubAuthorityStore:
    """Simple authority store for testing."""
    def __init__(self, grants: List[StubGrant] = None, allowed: bool = True):
        self._grants = {g.grant_id: g for g in (grants or [])}
        self._allowed = allowed

    def require(self, grant_id: str) -> StubGrant:
        if grant_id not in self._grants:
            raise KeyError(grant_id)
        return self._grants[grant_id]

    def authorize_action(self, grant_id: str, action: Any, adapter_name: str) -> StubAuthorityDecision:
        dec = StubAuthorityDecision()
        dec.allowed = self._allowed
        return dec


@dataclass
class StubConstraintDecision:
    decision_id: str
    intent_id: str = ""
    object_ref: str = ""
    action: str = ""
    constraint_id: str = ""
    allowed: bool = False
    reason: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class StubConstraintStore:
    def __init__(self, decisions: List[StubConstraintDecision] = None):
        self._decisions = decisions or []

    def list_decisions(
        self, intent_id: Optional[str] = None, object_ref: Optional[str] = None
    ) -> List[StubConstraintDecision]:
        result = []
        for d in self._decisions:
            if intent_id is not None and d.intent_id != intent_id:
                continue
            if object_ref is not None and d.object_ref != object_ref:
                continue
            result.append(d)
        return result


@dataclass
class StubProof:
    proof_id: str
    claim: str = ""
    state: str = ""
    confidence: Optional[float] = None
    evidence: List[Any] = field(default_factory=list)
    witnesses: List[Any] = field(default_factory=list)
    created_at: str = ""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_query_execution_success():
    intent_id = "intent-1"
    object_ref = "ai://capsule/capsule-1"
    event_id = "event-1"
    grant_id = "grant-1"
    parent_grant_id = "grant-parent-1"

    # Setup event store
    event = StubEvent(
        event_id=event_id,
        event_type="capsule.transfer",
        intent_id=intent_id,
        object_ref=object_ref,
        authority_ref=grant_id,
        evidence={"signed_by": "alice"},
        created_at="2024-01-01T00:00:00Z",
    )
    event_store = StubEventStore([event])

    # Setup grants
    parent_grant = StubGrant(
        grant_id=parent_grant_id,
        intent_id=intent_id,
        subject="root",
        adapter="*",
        allowed_actions={"*"},
    )
    grant = StubGrant(
        grant_id=grant_id,
        intent_id=intent_id,
        subject="alice",
        adapter="capsule",
        allowed_actions={"transfer"},
        parent_grant_id=parent_grant_id,
        caveats=["amount<100"],
    )
    authority_store = StubAuthorityStore([parent_grant, grant], allowed=True)

    # Constraint decisions: one rejected alternative
    denied_decision = StubConstraintDecision(
        decision_id="dec-1",
        intent_id=intent_id,
        object_ref="ai://capsule/capsule-2",
        action="capsule.transfer",
        constraint_id="c-1",
        allowed=False,
        reason="budget exceeded",
    )
    allowed_decision = StubConstraintDecision(
        decision_id="dec-2",
        intent_id=intent_id,
        object_ref=object_ref,
        action="capsule.transfer",
        constraint_id="c-2",
        allowed=True,
    )
    constraint_store = StubConstraintStore([denied_decision, allowed_decision])

    # Proof
    proof = StubProof(
        proof_id="proof-1",
        claim="capsule-1 transfer approved",
        state="valid",
        confidence=0.95,
        created_at="2024-01-01T00:00:01Z",
    )
    engine = DecisionTraceEngine(
        event_store=event_store,
        authority_store=authority_store,
        constraint_store=constraint_store,
        proofs=[proof],
    )

    query = DecisionTraceQuery(
        intent_id=intent_id,
        event_id=event_id,
        object_ref=object_ref,
        action_type="capsule.transfer",
        include_authorization_chain=True,
        include_evidence=True,
        include_rejected_alternatives=True,
        policy_ref=grant_id,  # same grant used for authorization
        requester="alice",
    )

    result = engine.execute(query)

    assert result.status == "completed"
    # Authorization chain: should contain both grant and parent
    chain = result.authorization_chain
    assert len(chain) == 2
    chain_ids = {node.grant_id for node in chain}
    assert grant_id in chain_ids
    assert parent_grant_id in chain_ids

    # Evidence: event evidence + proof
    assert len(result.evidence) >= 2
    ev_sources = {e.source_id for e in result.evidence}
    assert event_id in ev_sources
    assert proof.proof_id in ev_sources  # because claim contains object_ref?

    # Rejected alternatives: only the denied one
    assert len(result.rejected_alternatives) == 1
    alt = result.rejected_alternatives[0]
    assert alt.alternative_id == "dec-1"
    assert alt.action == "capsule.transfer"
    assert alt.reason == "budget exceeded"


def test_query_authorization_denied():
    intent_id = "intent-2"
    event_store = StubEventStore([
        StubEvent(event_id="ev-1", intent_id=intent_id, authority_ref="grant-2")
    ])
    # Grant exists but authorization decision returns denied
    grant = StubGrant(grant_id="grant-2", intent_id=intent_id, subject="bob", adapter="*", allowed_actions={"query"})
    authority_store = StubAuthorityStore([grant], allowed=False)  # deny

    engine = DecisionTraceEngine(
        event_store=event_store,
        authority_store=authority_store,
    )

    query = DecisionTraceQuery(
        intent_id=intent_id,
        policy_ref="grant-2",
        requester="bob",
    )

    result = engine.execute(query)
    assert result.status == "denied"
    assert "Action not allowed" in result.errors.get("authorization", "")


def test_query_serialization():
    result = DecisionTraceResult(
        query_id="q1",
        status="completed",
        authorization_chain=[
            AuthorizationNode(grant_id="g1", intent_id="i1", subject="s1", adapter="a1"),
        ],
        evidence=[
            EvidenceItem(source_id="e1", type="event_evidence", data={"k": "v"}, timestamp="t1"),
        ],
        rejected_alternatives=[
            AlternativeDecision(
                alternative_id="d1", intent_id="i1", object_ref="o1", action="act", constraint_id="c1",
            )
        ],
    )
    d = result.to_dict()
    assert d["status"] == "completed"
    assert len(d["authorization_chain"]) == 1
    assert d["evidence"][0]["source_id"] == "e1"
    assert len(d["rejected_alternatives"]) == 1

    # to_json
    j = result.to_json()
    parsed = json.loads(j)
    assert parsed["status"] == "completed"


def test_query_no_events_matching():
    event_store = StubEventStore([])  # empty
    grant = StubGrant(grant_id="g", intent_id="i", subject="s", adapter="a", allowed_actions={"*"})
    authority_store = StubAuthorityStore([grant], allowed=True)

    engine = DecisionTraceEngine(event_store=event_store, authority_store=authority_store)
    query = DecisionTraceQuery(
        event_id="nonexistent",
        policy_ref="g",
    )
    result = engine.execute(query)
    assert result.status == "completed"
    assert result.authorization_chain == []
    assert result.evidence == []
    assert result.rejected_alternatives == []


def test_invalid_state_transition():
    # Manually manipulate state to trigger transition error
    query = DecisionTraceQuery()
    query.state = "completed"
    engine = DecisionTraceEngine(None, None)
    with pytest.raises(DecisionTraceTransitionError):
        engine._transition(query, "authorized")


def test_missing_policy_ref():
    engine = DecisionTraceEngine(StubEventStore(), StubAuthorityStore([], allowed=True))
    query = DecisionTraceQuery(policy_ref="")  # no ref
    # execute will try to authorize and fail
    result = engine.execute(query)
    assert result.status == "denied"
    assert "Missing policy_ref" in result.errors.get("authorization", "")
