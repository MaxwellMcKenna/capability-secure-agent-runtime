"""Governance simulation replay: policy proposals, votes, emergency actions, appeals, rollbacks.

Models state transitions explicitly for replay, inspection, and verification.
All authority checks require explicit policy/capability inputs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Protocol, Set, Tuple, Type, Union

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GovernanceError(Exception):
    """Base exception for governance errors."""


class InvalidEventError(GovernanceError):
    """Raised when an event is malformed or invalid in context."""


class IllegalStateError(GovernanceError):
    """Raised when a state transition is not allowed."""


class AuthorizationError(GovernanceError):
    """Raised when an action is not authorized by policy."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Governance Events
# ---------------------------------------------------------------------------


@dataclass
class GovernanceEvent:
    """Base class for governance events."""
    event_id: str = field(default_factory=_generate_id)
    event_type: str = "governance.unknown"
    timestamp: str = field(default_factory=_now_iso)
    actor: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "event_type": self.event_type,
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "actor": self.actor,
            "metadata": self.metadata,
        }
        for field_info in self.__dataclass_fields__.values():
            if field_info.name not in d:
                d[field_info.name] = getattr(self, field_info.name)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GovernanceEvent":
        # Dispatch to subclass based on event_type
        event_type = data.pop("event_type", None)
        subclass = _EVENT_TYPE_MAP.get(event_type, GovernanceEvent)
        # Remove base fields from data to avoid duplicate __init__ args,
        # but some subclasses may have fields with same names.
        base_fields = {"event_id", "timestamp", "actor", "metadata"}
        kwargs = {k: v for k, v in data.items() if k not in base_fields}
        # Merge base fields
        kwargs["event_id"] = data.get("event_id", kwargs.get("event_id", _generate_id()))
        kwargs["timestamp"] = data.get("timestamp", kwargs.get("timestamp", _now_iso()))
        kwargs["actor"] = data.get("actor", kwargs.get("actor", ""))
        kwargs["metadata"] = data.get("metadata", kwargs.get("metadata", {}))
        return subclass(**kwargs)


@dataclass
class ProposalCreated(GovernanceEvent):
    """Event indicating a new proposal was created."""
    event_type: str = "proposal.created"
    proposal_id: str = ""
    title: str = ""
    description: str = ""
    proposed_by: str = ""


@dataclass
class VoteCast(GovernanceEvent):
    """Event indicating a vote was cast on a proposal."""
    event_type: str = "vote.cast"
    proposal_id: str = ""
    vote: str = ""  # "for" or "against"
    voter: str = ""
    weight: int = 1
    comment: str = ""


@dataclass
class ProposalStatusChange(GovernanceEvent):
    """Event indicating a proposal status transition."""
    event_type: str = "proposal.status_change"
    proposal_id: str = ""
    new_status: str = ""


@dataclass
class EmergencyAction(GovernanceEvent):
    """An emergency action executed without normal voting."""
    event_type: str = "emergency.action"
    reason: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AppealFiled(GovernanceEvent):
    """An appeal filed against a rejected proposal."""
    event_type: str = "appeal.filed"
    target_proposal_id: str = ""
    appeal_reason: str = ""
    filed_by: str = ""


@dataclass
class RollbackInitiated(GovernanceEvent):
    """Initiation of a rollback for a previously accepted/executed proposal."""
    event_type: str = "rollback.initiated"
    target_proposal_id: str = ""
    rollback_reason: str = ""
    initiated_by: str = ""


# Registry for event reconstruction
_EVENT_TYPE_MAP: Dict[str, Type[GovernanceEvent]] = {
    "proposal.created": ProposalCreated,
    "vote.cast": VoteCast,
    "proposal.status_change": ProposalStatusChange,
    "emergency.action": EmergencyAction,
    "appeal.filed": AppealFiled,
    "rollback.initiated": RollbackInitiated,
}


# ---------------------------------------------------------------------------
# GovernanceState
# ---------------------------------------------------------------------------


@dataclass
class GovernanceState:
    """Snapshot of governance state after replaying events."""
    proposals: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    votes: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    emergency_actions: List[Dict[str, Any]] = field(default_factory=list)
    appeals: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    rollbacks: List[Dict[str, Any]] = field(default_factory=list)
    event_log: List[GovernanceEvent] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposals": self.proposals,
            "votes": self.votes,
            "emergency_actions": self.emergency_actions,
            "appeals": self.appeals,
            "rollbacks": self.rollbacks,
            "event_log": [e.to_dict() for e in self.event_log],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GovernanceState":
        event_log = [GovernanceEvent.from_dict(e) for e in data.get("event_log", [])]
        return cls(
            proposals=data.get("proposals", {}),
            votes=data.get("votes", {}),
            emergency_actions=data.get("emergency_actions", []),
            appeals=data.get("appeals", {}),
            rollbacks=data.get("rollbacks", []),
            event_log=event_log,
        )


# ---------------------------------------------------------------------------
# Policy checker protocol
# ---------------------------------------------------------------------------


class GovernancePolicyChecker(Protocol):
    """Protocol for checking governance action authorization."""
    def authorize(self, actor: str, action: str, target: str, metadata: Dict[str, Any]) -> bool:
        ...


# ---------------------------------------------------------------------------
# GovernanceReplayEngine
# ---------------------------------------------------------------------------


class GovernanceReplayEngine:
    """Event-sourced governance state machine with policy checks.

    Replays a sequence of GovernanceEvents to reconstruct the current
    state deterministically.  Authority checks are performed via an
    optional policy checker that must be provided for production use;
    without one, all actions are allowed.
    """

    def __init__(self, policy_checker: Optional[GovernancePolicyChecker] = None):
        self._state = GovernanceState()
        self._policy_checker = policy_checker

    def replay(self, events: List[GovernanceEvent]) -> GovernanceState:
        """Replay a sequence of events to reconstruct governance state.

        This method is deterministic: replaying the same list of
        properly-ordered events always produces the same state.
        """
        self._state = GovernanceState()
        for event in events:
            self._apply_event(event)
        return self._state

    def get_state(self) -> GovernanceState:
        """Return the current governance state."""
        return self._state

    def _apply_event(self, event: GovernanceEvent) -> None:
        self._state.event_log.append(event)
        if isinstance(event, ProposalCreated):
            self._handle_proposal_created(event)
        elif isinstance(event, VoteCast):
            self._handle_vote_cast(event)
        elif isinstance(event, ProposalStatusChange):
            self._handle_status_change(event)
        elif isinstance(event, EmergencyAction):
            self._handle_emergency(event)
        elif isinstance(event, AppealFiled):
            self._handle_appeal(event)
        elif isinstance(event, RollbackInitiated):
            self._handle_rollback(event)
        # Unknown event types are ignored for forward compatibility.

    def _authorize(self, actor: str, action: str, target: str, metadata: Dict[str, Any]) -> None:
        if self._policy_checker and not self._policy_checker.authorize(actor, action, target, metadata):
            raise AuthorizationError(
                f"Action '{action}' on '{target}' not authorized for actor '{actor}'"
            )

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _handle_proposal_created(self, event: ProposalCreated) -> None:
        self._authorize(event.proposed_by, "propose", event.proposal_id, event.metadata)
        if event.proposal_id in self._state.proposals:
            raise InvalidEventError(f"Proposal {event.proposal_id} already exists")
        self._state.proposals[event.proposal_id] = {
            "proposal_id": event.proposal_id,
            "title": event.title,
            "description": event.description,
            "proposed_by": event.proposed_by,
            "status": "proposed",
            "created_at": event.timestamp,
            "metadata": event.metadata,
        }
        self._state.votes[event.proposal_id] = []

    def _handle_vote_cast(self, event: VoteCast) -> None:
        self._authorize(event.voter, "vote", event.proposal_id, event.metadata)
        proposal = self._state.proposals.get(event.proposal_id)
        if proposal is None:
            raise InvalidEventError(f"Proposal {event.proposal_id} not found for vote")
        if proposal["status"] not in ("proposed", "voting"):
            raise IllegalStateError(
                f"Proposal {event.proposal_id} is in state '{proposal['status']}', cannot vote"
            )
        # Transition from 'proposed' to 'voting' implicitly on first vote
        if proposal["status"] == "proposed":
            proposal["status"] = "voting"
        # Record the vote
        self._state.votes[event.proposal_id].append({
            "voter": event.voter,
            "vote": event.vote,
            "weight": event.weight,
            "timestamp": event.timestamp,
            "comment": event.comment,
        })

    def _handle_status_change(self, event: ProposalStatusChange) -> None:
        self._authorize(event.actor, "transition", event.proposal_id, event.metadata)
        proposal = self._state.proposals.get(event.proposal_id)
        if proposal is None:
            raise InvalidEventError(f"Proposal {event.proposal_id} not found")
        # Valid transitions
        valid_transitions: Dict[str, Set[str]] = {
            "proposed": {"voting"},
            "voting": {"accepted", "rejected"},
            "accepted": {"executed", "rolled_back"},
            "rejected": {"appealed"},
            "executed": {"rolled_back"},
        }
        current = proposal["status"]
        new = event.new_status
        allowed = valid_transitions.get(current, set())
        if new not in allowed:
            raise IllegalStateError(
                f"Cannot transition proposal {event.proposal_id} from '{current}' to '{new}'"
            )
        proposal["status"] = new

    def _handle_emergency(self, event: EmergencyAction) -> None:
        self._authorize(event.actor, "emergency", "system", event.metadata)
        self._state.emergency_actions.append({
            "event_id": event.event_id,
            "reason": event.reason,
            "parameters": event.parameters,
            "actor": event.actor,
            "timestamp": event.timestamp,
        })

    def _handle_appeal(self, event: AppealFiled) -> None:
        self._authorize(event.filed_by, "appeal", event.target_proposal_id, event.metadata)
        proposal = self._state.proposals.get(event.target_proposal_id)
        if proposal is None:
            raise InvalidEventError(f"Target proposal {event.target_proposal_id} not found")
        if proposal["status"] != "rejected":
            raise IllegalStateError(
                f"Cannot appeal proposal in state '{proposal['status']}'; must be 'rejected'"
            )
        proposal["status"] = "appealed"
        appeal_id = _generate_id()
        self._state.appeals[appeal_id] = {
            "appeal_id": appeal_id,
            "target_proposal_id": event.target_proposal_id,
            "appeal_reason": event.appeal_reason,
            "filed_by": event.filed_by,
            "timestamp": event.timestamp,
        }

    def _handle_rollback(self, event: RollbackInitiated) -> None:
        self._authorize(event.initiated_by, "rollback", event.target_proposal_id, event.metadata)
        proposal = self._state.proposals.get(event.target_proposal_id)
        if proposal is None:
            raise InvalidEventError(f"Target proposal {event.target_proposal_id} not found")
        if proposal["status"] not in ("accepted", "executed"):
            raise IllegalStateError(
                f"Cannot rollback proposal in state '{proposal['status']}'; must be 'accepted' or 'executed'"
            )
        proposal["status"] = "rolled_back"
        self._state.rollbacks.append({
            "target_proposal_id": event.target_proposal_id,
            "reason": event.rollback_reason,
            "initiated_by": event.initiated_by,
            "timestamp": event.timestamp,
        })


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def governance_events_to_json(events: List[GovernanceEvent]) -> str:
    """Serialize a list of governance events to JSON."""
    return json.dumps([e.to_dict() for e in events], indent=2, sort_keys=True)


def governance_events_from_json(data: str) -> List[GovernanceEvent]:
    """Deserialize a JSON string to a list of governance events."""
    raw = json.loads(data)
    return [GovernanceEvent.from_dict(e) for e in raw]


def governance_state_to_json(state: GovernanceState) -> str:
    """Serialize a GovernanceState to JSON."""
    return json.dumps(state.to_dict(), indent=2, sort_keys=True)


def governance_state_from_json(data: str) -> GovernanceState:
    """Deserialize a JSON string to a GovernanceState."""
    raw = json.loads(data)
    return GovernanceState.from_dict(raw)


def governance_events_to_jsonl(events: List[GovernanceEvent]) -> str:
    """Serialize a list of governance events to newline-delimited JSON (JSONL)."""
    return "\n".join(json.dumps(e.to_dict(), sort_keys=True) for e in events)


def governance_events_from_jsonl(data: str) -> List[GovernanceEvent]:
    """Deserialize a JSONL string to a list of governance events."""
    events = []
    for line in data.strip().split("\n"):
        if line.strip():
            events.append(GovernanceEvent.from_dict(json.loads(line)))
    return events
