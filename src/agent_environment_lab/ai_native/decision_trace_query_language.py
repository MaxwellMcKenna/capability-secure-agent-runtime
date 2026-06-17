"""
Decision trace query language for AI-native substrate observability.

Reconstruct why an action happened, who authorized it, what evidence
existed, and what alternatives were rejected, using events, proofs,
policies, and authority.

All queries require explicit policy/capability proofs. State transitions
are explicit and can be inspected, replayed, or verified.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol, Set

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

QUERY_ACTION_KIND = "decision_trace:query"
ADAPTER_NAME = "decision_trace_language"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DecisionTraceError(Exception):
    """Base exception for decision trace query language errors."""
    pass


class DecisionTraceAuthorizationError(DecisionTraceError):
    """Raised when query authorization is denied."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Query denied: {reason}")


class DecisionTraceTransitionError(DecisionTraceError):
    """Raised for invalid state transitions."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition from '{current}' to '{target}'"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Domain data types
# ---------------------------------------------------------------------------


@dataclass
class AuthorizationNode:
    """A single node in the authorization chain."""
    grant_id: str
    intent_id: str
    subject: str
    adapter: str
    allowed_actions: Set[str] = field(default_factory=set)
    caveats: List[str] = field(default_factory=list)
    parent_grant_id: Optional[str] = None
    expires_at: str = ""
    status: str = "active"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "intent_id": self.intent_id,
            "subject": self.subject,
            "adapter": self.adapter,
            "allowed_actions": sorted(self.allowed_actions),
            "caveats": self.caveats,
            "parent_grant_id": self.parent_grant_id,
            "expires_at": self.expires_at,
            "status": self.status,
            "metadata": self.metadata,
        }


@dataclass
class EvidenceItem:
    """A piece of evidence supporting a decision."""
    source_id: str  # event_id, proof_id, etc.
    type: str  # "event_evidence", "proof", "contract_proof", etc.
    data: Dict[str, Any] = field(default_factory=dict)
    confidence: Optional[float] = None
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "type": self.type,
            "data": self.data,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
        }


@dataclass
class AlternativeDecision:
    """An alternative action that was considered and rejected."""
    alternative_id: str  # decision_id
    intent_id: str
    object_ref: str
    action: str
    constraint_id: str
    reason: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alternative_id": self.alternative_id,
            "intent_id": self.intent_id,
            "object_ref": self.object_ref,
            "action": self.action,
            "constraint_id": self.constraint_id,
            "reason": self.reason,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Query request
# ---------------------------------------------------------------------------

# Valid state transitions
_TRANSITIONS: Dict[str, frozenset] = {
    "pending": frozenset({"authorized", "denied"}),
    "authorized": frozenset({"executing", "denied"}),
    "executing": frozenset({"completed", "failed"}),
    "completed": frozenset(),
    "denied": frozenset(),
    "failed": frozenset(),
}


@dataclass
class DecisionTraceQuery:
    """A query to reconstruct the decision trace for an action."""
    query_id: str = ""
    intent_id: Optional[str] = None
    event_id: Optional[str] = None
    object_ref: Optional[str] = None
    action_type: Optional[str] = None
    include_authorization_chain: bool = True
    include_evidence: bool = True
    include_rejected_alternatives: bool = True
    policy_ref: str = ""  # grant_id authorizing this query
    requester: str = ""
    state: str = "pending"
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.query_id:
            self.query_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["include_authorization_chain"] = self.include_authorization_chain
        d["include_evidence"] = self.include_evidence
        d["include_rejected_alternatives"] = self.include_rejected_alternatives
        return d


# ---------------------------------------------------------------------------
# Query result
# ---------------------------------------------------------------------------


@dataclass
class DecisionTraceResult:
    """Result of a decision trace query."""
    query_id: str
    status: str  # completed, denied, failed
    authorization_chain: List[AuthorizationNode] = field(default_factory=list)
    evidence: List[EvidenceItem] = field(default_factory=list)
    rejected_alternatives: List[AlternativeDecision] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)
    executed_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "status": self.status,
            "authorization_chain": [node.to_dict() for node in self.authorization_chain],
            "evidence": [item.to_dict() for item in self.evidence],
            "rejected_alternatives": [alt.to_dict() for alt in self.rejected_alternatives],
            "errors": self.errors,
            "executed_at": self.executed_at,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        import json
        return json.dumps(self.to_dict(), default=str, sort_keys=True)


# ---------------------------------------------------------------------------
# Store interfaces (for dependency injection)
# ---------------------------------------------------------------------------


class EventStore(Protocol):
    def list(
        self,
        event_type: Optional[str] = None,
        actor_id: Optional[str] = None,
        intent_id: Optional[str] = None,
        object_ref: Optional[str] = None,
    ) -> List[Any]:
        ...


class AuthorityStore(Protocol):
    def require(self, grant_id: str) -> Any:
        ...
    def authorize_action(self, grant_id: str, action: Any, adapter_name: str) -> Any:
        ...


class ConstraintDecisionStore(Protocol):
    def list_decisions(
        self, intent_id: Optional[str] = None, object_ref: Optional[str] = None
    ) -> List[Any]:
        ...


class CommitStore(Protocol):
    def list_commits(
        self, intent_id: Optional[str] = None, object_ref: Optional[str] = None
    ) -> List[Any]:
        ...


# ---------------------------------------------------------------------------
# DecisionTraceEngine
# ---------------------------------------------------------------------------


class DecisionTraceEngine:
    """Executes DecisionTraceQuery against the provided stores."""

    def __init__(
        self,
        event_store: EventStore,
        authority_store: AuthorityStore,
        constraint_store: Optional[ConstraintDecisionStore] = None,
        commit_store: Optional[CommitStore] = None,
        proofs: Optional[List] = None,
    ) -> None:
        self._event_store = event_store
        self._authority_store = authority_store
        self._constraint_store = constraint_store
        self._commit_store = commit_store
        self._proofs = proofs or []

    def execute(self, request: DecisionTraceQuery) -> DecisionTraceResult:
        """Execute a decision trace query.

        Follows explicit state transitions and returns a result.
        """
        # Transition to authorized
        self._transition(request, "authorized")
        # Check authorization
        try:
            self._authorize_request(request)
        except DecisionTraceAuthorizationError as e:
            self._transition(request, "denied")
            return DecisionTraceResult(
                query_id=request.query_id,
                status="denied",
                errors={"authorization": str(e)},
            )

        # Transition to executing
        self._transition(request, "executing")

        try:
            # Gather data
            authorization_chain: List[AuthorizationNode] = []
            evidence_items: List[EvidenceItem] = []
            alternatives: List[AlternativeDecision] = []

            if request.include_authorization_chain:
                authorization_chain = self._build_authorization_chain(request)

            if request.include_evidence:
                evidence_items = self._gather_evidence(request)

            if request.include_rejected_alternatives:
                alternatives = self._gather_rejected_alternatives(request)

            # Transition to completed
            self._transition(request, "completed")
            return DecisionTraceResult(
                query_id=request.query_id,
                status="completed",
                authorization_chain=authorization_chain,
                evidence=evidence_items,
                rejected_alternatives=alternatives,
                executed_at=_now_iso(),
            )

        except Exception as e:
            self._transition(request, "failed")
            return DecisionTraceResult(
                query_id=request.query_id,
                status="failed",
                errors={"error": str(e)},
            )

    # ------------------------------------------------------------------
    # Authorization
    # ------------------------------------------------------------------

    def _authorize_request(self, request: DecisionTraceQuery) -> None:
        if not request.policy_ref:
            raise DecisionTraceAuthorizationError("Missing policy_ref")
        try:
            grant = self._authority_store.require(request.policy_ref)
        except Exception:
            raise DecisionTraceAuthorizationError(
                f"Grant not found: {request.policy_ref}"
            )
        # Define the action
        action = self._make_action(request)
        decision = self._authority_store.authorize_action(
            grant_id=request.policy_ref,
            action=action,
            adapter_name=ADAPTER_NAME,
        )
        if not decision.allowed:
            raise DecisionTraceAuthorizationError(
                "Action not allowed by policy"
        )

    @staticmethod
    def _make_action(request: DecisionTraceQuery) -> Any:
        """Create an action object for authorization."""
        class Action:
            kind = QUERY_ACTION_KIND
            target_id = "decision_trace_language"
            params = {
                "intent_id": request.intent_id,
                "event_id": request.event_id,
                "object_ref": request.object_ref,
            }
        return Action()

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, request: DecisionTraceQuery, new_state: str) -> None:
        allowed = _TRANSITIONS.get(request.state, frozenset())
        if new_state not in allowed:
            raise DecisionTraceTransitionError(request.state, new_state)
        request.state = new_state

    # ------------------------------------------------------------------
    # Data gathering methods
    # ------------------------------------------------------------------

    def _build_authorization_chain(self, request: DecisionTraceQuery) -> List[AuthorizationNode]:
        # Retrieve relevant events
        events = self._event_store.list(
            event_type=request.action_type,
            intent_id=request.intent_id,
            object_ref=request.object_ref,
        )
        if request.event_id:
            events = [e for e in events if getattr(e, "event_id", None) == request.event_id]
        if not events:
            return []

        # Collect unique authority_refs from events
        refs: Set[str] = set()
        for event in events:
            auth_ref = getattr(event, "authority_ref", "")
            if auth_ref:
                refs.add(auth_ref)

        # Build chain for each unique grant
        nodes: Dict[str, AuthorizationNode] = {}
        for ref in refs:
            # ref is likely the grant_id
            try:
                chain = self._resolve_grant_chain(ref)
                for node in chain:
                    if node.grant_id not in nodes:
                        nodes[node.grant_id] = node
            except Exception:
                # skip if grant not found
                continue

        return list(nodes.values())

    def _resolve_grant_chain(self, grant_id: str) -> List[AuthorizationNode]:
        """Resolve a grant and its parent chain recursively."""
        visited: Set[str] = set()
        result: List[AuthorizationNode] = []
        current_id = grant_id
        while current_id and current_id not in visited:
            try:
                grant = self._authority_store.require(current_id)
            except Exception:
                break
            visited.add(current_id)
            node = self._grant_to_node(grant)
            result.append(node)
            current_id = getattr(grant, "parent_grant_id", None)
        return result

    @staticmethod
    def _grant_to_node(grant: Any) -> AuthorizationNode:
        """Convert a grant object to an AuthorizationNode."""
        return AuthorizationNode(
            grant_id=getattr(grant, "grant_id", ""),
            intent_id=getattr(grant, "intent_id", ""),
            subject=getattr(grant, "subject", ""),
            adapter=getattr(grant, "adapter", ""),
            allowed_actions=set(getattr(grant, "allowed_actions", [])),
            caveats=list(getattr(grant, "caveats", [])),
            parent_grant_id=getattr(grant, "parent_grant_id", None),
            expires_at=getattr(grant, "expires_at", ""),
            status=getattr(grant, "status", "active"),
            metadata=getattr(grant, "metadata", {}) or {},
        )

    def _gather_evidence(self, request: DecisionTraceQuery) -> List[EvidenceItem]:
        evidence: List[EvidenceItem] = []
        events = self._event_store.list(
            event_type=request.action_type,
            intent_id=request.intent_id,
            object_ref=request.object_ref,
        )
        if request.event_id:
            events = [e for e in events if getattr(e, "event_id", None) == request.event_id]

        for event in events:
            event_evidence = getattr(event, "evidence", None)
            if event_evidence:
                evidence.append(EvidenceItem(
                    source_id=event.event_id,
                    type="event_evidence",
                    data=dict(event_evidence),
                    timestamp=getattr(event, "created_at", ""),
                ))
            # Add related proofs where proof_id appears in evidence metadata or matches
            event_id = getattr(event, "event_id", "")
            object_ref = getattr(event, "object_ref", "")
            for proof in self._proofs:
                claim = getattr(proof, "claim", "")
                if claim and (event_id in claim or object_ref in claim):
                    evidence.append(EvidenceItem(
                        source_id=proof.proof_id,
                        type="proof",
                        data={
                            "claim": claim,
                            "state": getattr(proof, "state", ""),
                            "confidence": getattr(proof, "confidence", None),
                            "evidence": getattr(proof, "evidence", []),
                            "witnesses": getattr(proof, "witnesses", []),
                        },
                        confidence=getattr(proof, "confidence", None),
                        timestamp=getattr(proof, "created_at", ""),
                    ))

        return evidence

    def _gather_rejected_alternatives(self, request: DecisionTraceQuery) -> List[AlternativeDecision]:
        alternatives: List[AlternativeDecision] = []
        if self._constraint_store is None:
            return alternatives
        decisions = self._constraint_store.list_decisions(
            intent_id=request.intent_id,
            object_ref=request.object_ref,
        )
        for dec in decisions:
            if not getattr(dec, "allowed", True):
                # Rejected alternative
                alternatives.append(AlternativeDecision(
                    alternative_id=getattr(dec, "decision_id", ""),
                    intent_id=getattr(dec, "intent_id", ""),
                    object_ref=getattr(dec, "object_ref", ""),
                    action=getattr(dec, "action", ""),
                    constraint_id=getattr(dec, "constraint_id", ""),
                    reason=getattr(dec, "reason", ""),
                    timestamp=getattr(dec, "timestamp", ""),
                    metadata=getattr(dec, "metadata", {}),
                ))
        # Optionally look at commit store
        if self._commit_store is not None:
            commits = self._commit_store.list_commits(
                intent_id=request.intent_id,
                object_ref=request.object_ref,
            )
            for commit in commits:
                if not getattr(commit, "accepted", True):
                    alternatives.append(AlternativeDecision(
                        alternative_id=getattr(commit, "commit_id", ""),
                        intent_id=getattr(commit, "intent_id", ""),
                        object_ref=getattr(commit, "object_ref", ""),
                        action="commit",
                        constraint_id="",
                        reason="Commit not accepted",
                        timestamp=getattr(commit, "timestamp", ""),
                        metadata={},
                    ))
        return alternatives
