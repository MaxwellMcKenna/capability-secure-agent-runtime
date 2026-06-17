"""
Incident response work pack: detection, containment, evidence, revocation,
rollback, recovery, and report generation.

Models state transitions explicitly for replay and verification.  Every
phase requires an explicit capability grant, and proof inputs are
recorded in the causal ledger.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.models import Action

from .capability_wallet import CapabilityWallet, WalletGrant
from .causal_ledger import CausalLedger
from .intent_cell import IntentCellStore, IntentCell

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_INCIDENT_STATES = frozenset({
    "DETECTING",
    "CONTAINING",
    "GATHERING_EVIDENCE",
    "REVOKING",
    "ROLLING_BACK",
    "RECOVERING",
    "GENERATING_REPORT",
    "COMPLETED",
    "FAILED",
})

# Allowed transitions (current -> set of next states)
_INCIDENT_STATE_TRANSITIONS: Dict[str, frozenset[str]] = {
    "DETECTING":            frozenset({"CONTAINING", "FAILED"}),
    "CONTAINING":           frozenset({"GATHERING_EVIDENCE", "FAILED"}),
    "GATHERING_EVIDENCE":   frozenset({"REVOKING", "FAILED"}),
    "REVOKING":             frozenset({"ROLLING_BACK", "FAILED"}),
    "ROLLING_BACK":         frozenset({"RECOVERING", "FAILED"}),
    "RECOVERING":           frozenset({"GENERATING_REPORT", "FAILED"}),
    "GENERATING_REPORT":    frozenset({"COMPLETED", "FAILED"}),
    "COMPLETED":            frozenset(),
    "FAILED":               frozenset(),
}

# Mapping from target state to the capability action required to enter it.
_REQUIRED_ACTION_FOR_STATE: Dict[str, str] = {
    "CONTAINING":           "incident:contain",
    "GATHERING_EVIDENCE":   "incident:gather_evidence",
    "REVOKING":             "incident:revoke",
    "ROLLING_BACK":         "incident:rollback",
    "RECOVERING":           "incident:recover",
    "GENERATING_REPORT":    "incident:report",
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class IncidentResponseError(Exception):
    """Base exception for incident response work pack errors."""
    pass


class InvalidIncidentStateError(IncidentResponseError):
    """Raised when an invalid state transition is attempted."""
    pass


class MissingGrantError(IncidentResponseError):
    """Raised when a required capability grant is missing or inactive."""
    pass


class IncidentNotFoundError(IncidentResponseError):
    """Raised when an incident record cannot be found."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_state_transition(current: str, next_state: str) -> None:
    allowed = _INCIDENT_STATE_TRANSITIONS.get(current)
    if allowed is None:
        raise InvalidIncidentStateError(f"Unknown current state: {current!r}")
    if next_state not in allowed:
        raise InvalidIncidentStateError(
            f"Cannot transition from {current!r} to {next_state!r}. "
            f"Allowed: {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class IncidentResponseSpec:
    """Input specification for starting an incident response."""
    incident_id: str
    description: str
    affected_system: str
    reported_by: str
    severity: str = "medium"  # low, medium, high, critical
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IncidentResponseRecord:
    """Persistent record of an incident response work pack."""
    incident_id: str
    intent_id: str = ""
    state: str = "DETECTING"
    description: str = ""
    affected_system: str = ""
    reported_by: str = ""
    severity: str = "medium"
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IncidentResponseRecord:
        return cls(
            incident_id=data["incident_id"],
            intent_id=data.get("intent_id", ""),
            state=data.get("state", "DETECTING"),
            description=data.get("description", ""),
            affected_system=data.get("affected_system", ""),
            reported_by=data.get("reported_by", ""),
            severity=data.get("severity", "medium"),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


@dataclass
class IncidentStateEvent:
    """Recorded state transition in the incident lifecycle."""
    event_id: str = ""
    incident_id: str = ""
    from_state: str = ""
    to_state: str = ""
    reason: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()


# ---------------------------------------------------------------------------
# IncidentResponseWorkPack
# ---------------------------------------------------------------------------


class IncidentResponseWorkPack:
    """
    Orchestrates an incident response workflow using substrate primitives.

    Requires explicit capability grants for each phase (containment,
    evidence gathering, revocation, rollback, recovery, report generation).
    Every state transition is recorded as an intent event and in the
    causal ledger.
    """

    def __init__(
        self,
        intent_store: IntentCellStore,
        wallet: CapabilityWallet,
        ledger: CrisisLedger,  # actually CausalLedger, but we'll use correct name
    ) -> None:
        self._intent_store = intent_store
        self._wallet = wallet
        self._ledger = ledger
        self._incidents: Dict[str, IncidentResponseRecord] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_incident(self, spec: IncidentResponseSpec) -> IncidentResponseRecord:
        """
        Start an incident response, creating an intent cell and initial record.

        Args:
            spec: The incident specification.

        Returns:
            The created IncidentResponseRecord.
        """
        # Create a parent intent for the whole incident response
        intent_cell = self._intent_store.create(
            owner=spec.reported_by,
            goal=f"Respond to incident {spec.incident_id}: {spec.description}",
            budget=None,
            metadata={
                "incident_id": spec.incident_id,
                "severity": spec.severity,
                "spec": asdict(spec),
            },
        )

        record = IncidentResponseRecord(
            incident_id=spec.incident_id,
            intent_id=intent_cell.intent_id,
            state="DETECTING",
            description=spec.description,
            affected_system=spec.affected_system,
            reported_by=spec.reported_by,
            severity=spec.severity,
            metadata=spec.metadata,
        )
        self._incidents[spec.incident_id] = record
        self._record_state_event(record, from_state="", to_state="DETECTING")
        return record

    def transition(
        self,
        incident_id: str,
        next_state: str,
        grant_id: str,
        reason: str = "",
        evidence: Optional[Dict[str, Any]] = None,
    ) -> IncidentResponseRecord:
        """
        Advance the incident to the next state using an explicit grant.

        Args:
            incident_id: The incident to transition.
            next_state: The target state (must be reachable).
            grant_id: A wallet grant that authorises the required action.
            reason: Human-readable reason for the transition.
            evidence: Supporting evidence to attach.

        Returns:
            The updated IncidentResponseRecord.

        Raises:
            IncidentNotFoundError: If no record exists for incident_id.
            InvalidIncidentStateError: If the transition is invalid.
            MissingGrantError: If the grant does not authorise the required action.
        """
        record = self._get_record(incident_id)
        if next_state not in VALID_INCIDENT_STATES:
            raise InvalidIncidentStateError(f"Unknown state: {next_state!r}")

        current_state = record.state
        _validate_state_transition(current_state, next_state)

        # Determine required capability action for the new state
        required_action = _REQUIRED_ACTION_FOR_STATE.get(next_state)
        if required_action is not None:
            self._require_grant_for_action(grant_id, required_action)

        # Transition
        old_state = record.state
        record.state = next_state
        record.updated_at = _now_iso()
        self._record_state_event(record, from_state=old_state, to_state=next_state, reason=reason, evidence=evidence)
        return record

    def get_record(self, incident_id: str) -> IncidentResponseRecord:
        """Retrieve the current record for an incident."""
        return self._get_record(incident_id)

    def get_events(self, incident_id: str) -> List[IncidentStateEvent]:
        """
        Return all state events for an incident by scanning the intent's events.

        Relies on the intent store to have recorded the events we appended.
        """
        record = self._get_record(incident_id)
        events = self._intent_store.events(record.intent_id)
        incident_events: List[IncidentStateEvent] = []
        for ev in events:
            if ev.kind == "incident.state_transition":
                data = ev.data
                incident_events.append(IncidentStateEvent(
                    event_id=ev.event_id,
                    incident_id=record.incident_id,
                    from_state=data.get("from_state", ""),
                    to_state=data.get("to_state", ""),
                    reason=data.get("reason", ""),
                    evidence=data.get("evidence", {}),
                    timestamp=ev.ts,
                ))
        return incident_events

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_record(self, incident_id: str) -> IncidentResponseRecord:
        if incident_id not in self._incidents:
            raise IncidentNotFoundError(f"No incident record for {incident_id!r}")
        return self._incidents[incident_id]

    def _require_grant_for_action(self, grant_id: str, action_kind: str) -> WalletGrant:
        grant = self._wallet.require(grant_id)
        if grant.status != "active":
            raise MissingGrantError(
                f"Grant '{grant_id}' is not active (status: {grant.status})"
            )
        decision = self._wallet.authorize_action(
            grant_id=grant_id,
            action=Action(kind=action_kind, target_id="incident_response", params={}),
            adapter_name="incident_response_work_pack",
        )
        if not decision.allowed:
            raise MissingGrantError(
                f"Grant '{grant_id}' denied action '{action_kind}': {decision.reason}"
            )
        return grant

    def _record_state_event(
        self,
        record: IncidentResponseRecord,
        from_state: str,
        to_state: str,
        reason: str = "",
        evidence: Optional[Dict[str, Any]] = None,
    ) -> None:
        # Record in intent cell events
        self._intent_store.append_event(
            record.intent_id,
            "incident.state_transition",
            {
                "incident_id": record.incident_id,
                "from_state": from_state,
                "to_state": to_state,
                "reason": reason,
                "evidence": evidence or {},
            },
        )

        # Also record in causal ledger if available
        if self._ledger is not None:
            self._ledger.append(
                event_type="incident_response.state_transition",
                actor_id=record.reported_by,
                intent_id=record.intent_id,
                object_ref=f"ai://incident/{record.incident_id}",
                authority_ref=f"ai://incident_response/{record.incident_id}",
                evidence={
                    "from_state": from_state,
                    "to_state": to_state,
                    "reason": reason,
                    "evidence": evidence or {},
                },
                metadata={"incident_id": record.incident_id},
            )


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def record_to_json(record: IncidentResponseRecord, indent: int = 2) -> str:
    return json.dumps(record.to_dict(), indent=indent, sort_keys=True, default=str)


def record_from_json(data: str) -> IncidentResponseRecord:
    return IncidentResponseRecord.from_dict(json.loads(data))
