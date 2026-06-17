"""
Incident response package for AI-native substrate.

Provides narrow, typed dataclasses and functions for handling incident types:
- Compromised key
- Bad memory
- Bad verifier
- Failed migration
- Unauthorized side effect
- Disputed settlement

All state transitions are explicit and validated. Authority, money, side effects,
memory, and cross-peer communication require explicit policy/capability/proof inputs.
Every incident carries a timeline of events for later inspection, replay, or verification.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class IncidentResponseError(Exception):
    """Base exception for incident response errors."""
    pass


class InvalidIncidentTypeError(IncidentResponseError):
    """Raised when an invalid incident type is used."""
    pass


class InvalidIncidentStatusError(IncidentResponseError):
    """Raised when an invalid status is used."""
    pass


class InvalidStateTransitionError(IncidentResponseError):
    """Raised when an invalid state transition is attempted."""
    pass


class IncidentNotFoundError(IncidentResponseError):
    """Raised when an incident is not found."""
    pass


class PolicyRequiredError(IncidentResponseError):
    """Raised when a required policy/capability/proof input is missing."""
    pass


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class IncidentType(Enum):
    """Types of incidents supported by this package."""
    COMPROMISED_KEY = "compromised_key"
    BAD_MEMORY = "bad_memory"
    BAD_VERIFIER = "bad_verifier"
    FAILED_MIGRATION = "failed_migration"
    UNAUTHORIZED_SIDE_EFFECT = "unauthorized_side_effect"
    DISPUTED_SETTLEMENT = "disputed_settlement"


class IncidentStatus(Enum):
    """Possible states of an incident record."""
    REPORTED = "reported"
    INVESTIGATING = "investigating"
    RESOLVED = "resolved"
    CLOSED = "closed"
    REJECTED = "rejected"


# Legal state transitions: current -> allowed next states
_TRANSITIONS: Dict[IncidentStatus, set[IncidentStatus]] = {
    IncidentStatus.REPORTED: {IncidentStatus.INVESTIGATING, IncidentStatus.REJECTED},
    IncidentStatus.INVESTIGATING: {IncidentStatus.RESOLVED, IncidentStatus.CLOSED},
    IncidentStatus.RESOLVED: {IncidentStatus.CLOSED},
    IncidentStatus.CLOSED: set(),
    IncidentStatus.REJECTED: set(),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Event record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IncidentEvent:
    """A timestamped event in an incident's timeline."""
    event_id: str
    incident_id: str
    event_type: str
    actor: str
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            object.__setattr__(self, "timestamp", _now_iso())


# ---------------------------------------------------------------------------
# Incident record
# ---------------------------------------------------------------------------


@dataclass(frozen=False)
class IncidentRecord:
    """A single incident record with explicit state transitions."""
    incident_id: str
    incident_type: IncidentType
    description: str
    reported_by: str
    reported_at: str
    status: IncidentStatus
    policy_ref: str  # ai:// capability reference required for authority
    authority_proof: Dict[str, Any] = field(default_factory=dict)
    evidence: Dict[str, Any] = field(default_factory=dict)
    resolution: Optional[str] = None
    resolved_at: Optional[str] = None
    closed_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timeline: List[IncidentEvent] = field(default_factory=list)

    def _transition(self, new_status: IncidentStatus, actor: str, event_type: str, details: Optional[Dict[str, Any]] = None) -> None:
        allowed = _TRANSITIONS.get(self.status, set())
        if new_status not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition from '{self.status.value}' to '{new_status.value}'"
            )
        self.status = new_status
        self.timeline.append(IncidentEvent(
            event_id=_generate_id(),
            incident_id=self.incident_id,
            event_type=event_type,
            actor=actor,
            details=details or {},
        ))
        if new_status == IncidentStatus.RESOLVED:
            self.resolved_at = _now_iso()
        elif new_status == IncidentStatus.CLOSED:
            self.closed_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "incident_id": self.incident_id,
            "incident_type": self.incident_type.value,
            "description": self.description,
            "reported_by": self.reported_by,
            "reported_at": self.reported_at,
            "status": self.status.value,
            "policy_ref": self.policy_ref,
            "authority_proof": self.authority_proof,
            "evidence": self.evidence,
            "resolution": self.resolution,
            "resolved_at": self.resolved_at,
            "closed_at": self.closed_at,
            "metadata": dict(self.metadata),
            "timeline": [
                {
                    "event_id": e.event_id,
                    "incident_id": e.incident_id,
                    "event_type": e.event_type,
                    "actor": e.actor,
                    "details": e.details,
                    "timestamp": e.timestamp,
                }
                for e in self.timeline
            ],
            "schema_version": SCHEMA_VERSION,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IncidentRecord:
        """Deserialise from a dict produced by to_dict()."""
        timeline = []
        for edata in data.get("timeline", []):
            timeline.append(IncidentEvent(
                event_id=edata["event_id"],
                incident_id=edata["incident_id"],
                event_type=edata["event_type"],
                actor=edata["actor"],
                details=edata.get("details", {}),
                timestamp=edata.get("timestamp", ""),
            ))
        return cls(
            incident_id=data["incident_id"],
            incident_type=IncidentType(data["incident_type"]),
            description=data.get("description", ""),
            reported_by=data.get("reported_by", ""),
            reported_at=data.get("reported_at", ""),
            status=IncidentStatus(data["status"]),
            policy_ref=data.get("policy_ref", ""),
            authority_proof=data.get("authority_proof", {}),
            evidence=data.get("evidence", {}),
            resolution=data.get("resolution"),
            resolved_at=data.get("resolved_at"),
            closed_at=data.get("closed_at"),
            metadata=data.get("metadata", {}),
            timeline=timeline,
        )


# ---------------------------------------------------------------------------
# Incident Response Store
# ---------------------------------------------------------------------------


class IncidentResponder:
    """Manage incident records and enforce state transitions with policy checks.

    Requires explicit policy/capability/proof inputs for every authority-
    sensitive operation.
    """

    def __init__(self) -> None:
        self._incidents: Dict[str, IncidentRecord] = {}

    def report(
        self,
        incident_type: str,
        description: str,
        reported_by: str,
        policy_ref: str,
        authority_proof: Dict[str, Any],
        evidence: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        incident_id: Optional[str] = None,
    ) -> IncidentRecord:
        """Report a new incident.

        Args:
            incident_type: Must be a valid IncidentType value.
            description: Human-readable description.
            reported_by: Agent/principal ID reporting the incident.
            policy_ref: ai:// capability reference for authority.
            authority_proof: Proof of authority to report.
            evidence: Optional evidence dict.
            metadata: Optional metadata.
            incident_id: Optional explicit ID; auto-generated if not given.

        Returns:
            The newly created IncidentRecord.

        Raises:
            InvalidIncidentTypeError: If incident_type is not known.
            PolicyRequiredError: If policy_ref or authority_proof are missing.
        """
        if not policy_ref:
            raise PolicyRequiredError("policy_ref is required to report an incident")
        if not authority_proof:
            raise PolicyRequiredError("authority_proof is required to report an incident")
        try:
            itype = IncidentType(incident_type)
        except ValueError:
            raise InvalidIncidentTypeError(f"Unknown incident type: {incident_type!r}")

        rec = IncidentRecord(
            incident_id=incident_id or _generate_id(),
            incident_type=itype,
            description=description,
            reported_by=reported_by,
            reported_at=_now_iso(),
            status=IncidentStatus.REPORTED,
            policy_ref=policy_ref,
            authority_proof=authority_proof,
            evidence=evidence or {},
            metadata=metadata or {},
        )
        self._incidents[rec.incident_id] = rec
        return rec

    def investigate(
        self,
        incident_id: str,
        actor: str,
        policy_ref: str,
        authority_proof: Dict[str, Any],
    ) -> IncidentRecord:
        """Transition an incident from REPORTED to INVESTIGATING.

        Requires explicit policy/capability/proof inputs.

        Args:
            incident_id: The incident to update.
            actor: Who is performing the transition.
            policy_ref: ai:// capability reference.
            authority_proof: Proof of authority to investigate.

        Returns:
            The updated IncidentRecord.

        Raises:
            IncidentNotFoundError: If incident_id is unknown.
            InvalidStateTransitionError: If current state is not REPORTED.
            PolicyRequiredError: If policy_ref or authority_proof are missing.
        """
        if not policy_ref:
            raise PolicyRequiredError("policy_ref is required to investigate an incident")
        if not authority_proof:
            raise PolicyRequiredError("authority_proof is required to investigate an incident")
        rec = self._require(incident_id)
        rec._transition(IncidentStatus.INVESTIGATING, actor, "investigate", {"policy_ref": policy_ref})
        return rec

    def resolve(
        self,
        incident_id: str,
        resolution: str,
        actor: str,
        policy_ref: str,
        authority_proof: Dict[str, Any],
    ) -> IncidentRecord:
        """Transition an incident from INVESTIGATING to RESOLVED.

        Requires explicit policy/capability/proof inputs.

        Args:
            incident_id: The incident to resolve.
            resolution: Description of the resolution.
            actor: Who is resolving the incident.
            policy_ref: ai:// capability reference.
            authority_proof: Proof of authority to resolve.

        Returns:
            The updated IncidentRecord.

        Raises:
            IncidentNotFoundError: If incident_id is unknown.
            InvalidStateTransitionError: If current state is not INVESTIGATING.
            PolicyRequiredError: If policy_ref or authority_proof are missing.
        """
        if not policy_ref:
            raise PolicyRequiredError("policy_ref is required to resolve an incident")
        if not authority_proof:
            raise PolicyRequiredError("authority_proof is required to resolve an incident")
        rec = self._require(incident_id)
        rec.resolution = resolution
        rec._transition(IncidentStatus.RESOLVED, actor, "resolve", {"resolution": resolution, "policy_ref": policy_ref})
        return rec

    def close(
        self,
        incident_id: str,
        actor: str,
        policy_ref: str,
        authority_proof: Dict[str, Any],
    ) -> IncidentRecord:
        """Transition an incident to CLOSED (from INVESTIGATING or RESOLVED).

        Requires explicit policy/capability/proof inputs.

        Args:
            incident_id: The incident to close.
            actor: Who is closing the incident.
            policy_ref: ai:// capability reference.
            authority_proof: Proof of authority to close.

        Returns:
            The updated IncidentRecord.

        Raises:
            IncidentNotFoundError: If incident_id is unknown.
            InvalidStateTransitionError: If current state is not INVESTIGATING or RESOLVED.
            PolicyRequiredError: If policy_ref or authority_proof are missing.
        """
        if not policy_ref:
            raise PolicyRequiredError("policy_ref is required to close an incident")
        if not authority_proof:
            raise PolicyRequiredError("authority_proof is required to close an incident")
        rec = self._require(incident_id)
        rec._transition(IncidentStatus.CLOSED, actor, "close", {"policy_ref": policy_ref})
        return rec

    def reject(
        self,
        incident_id: str,
        reason: str,
        actor: str,
        policy_ref: str,
        authority_proof: Dict[str, Any],
    ) -> IncidentRecord:
        """Transition an incident from REPORTED to REJECTED.

        Requires explicit policy/capability/proof inputs.

        Args:
            incident_id: The incident to reject.
            reason: Reason for rejection.
            actor: Who is rejecting the incident.
            policy_ref: ai:// capability reference.
            authority_proof: Proof of authority to reject.

        Returns:
            The updated IncidentRecord.

        Raises:
            IncidentNotFoundError: If incident_id is unknown.
            InvalidStateTransitionError: If current state is not REPORTED.
            PolicyRequiredError: If policy_ref or authority_proof are missing.
        """
        if not policy_ref:
            raise PolicyRequiredError("policy_ref is required to reject an incident")
        if not authority_proof:
            raise PolicyRequiredError("authority_proof is required to reject an incident")
        rec = self._require(incident_id)
        rec.resolution = reason
        rec._transition(IncidentStatus.REJECTED, actor, "reject", {"reason": reason, "policy_ref": policy_ref})
        return rec

    def get(self, incident_id: str) -> Optional[IncidentRecord]:
        """Retrieve an incident by ID."""
        return self._incidents.get(incident_id)

    def _require(self, incident_id: str) -> IncidentRecord:
        rec = self.get(incident_id)
        if rec is None:
            raise IncidentNotFoundError(f"Incident '{incident_id}' not found")
        return rec

    def list_by_status(self, status: Optional[str] = None) -> List[IncidentRecord]:
        """List incidents, optionally filtered by status."""
        if status is None:
            return list(self._incidents.values())
        try:
            istatus = IncidentStatus(status)
        except ValueError:
            raise InvalidIncidentStatusError(f"Unknown status: {status!r}")
        return [rec for rec in self._incidents.values() if rec.status == istatus]

    def export_timeline(self, incident_id: str) -> List[Dict[str, Any]]:
        """Export the full timeline of an incident as list of dicts."""
        rec = self._require(incident_id)
        return [
            {
                "event_id": e.event_id,
                "event_type": e.event_type,
                "actor": e.actor,
                "details": e.details,
                "timestamp": e.timestamp,
            }
            for e in rec.timeline
        ]

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the full responder state to a dict."""
        return {
            "incidents": {iid: rec.to_dict() for iid, rec in self._incidents.items()},
            "schema_version": SCHEMA_VERSION,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IncidentResponder:
        """Deserialise from a dict produced by to_dict()."""
        responder = cls()
        for iid, rec_data in data.get("incidents", {}).items():
            responder._incidents[iid] = IncidentRecord.from_dict(rec_data)
        return responder


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_incident(
    incident_type: str,
    description: str,
    reported_by: str,
    policy_ref: str,
    authority_proof: Dict[str, Any],
    evidence: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> IncidentRecord:
    """Create a single incident record without a persistent store.

    This function returns an IncidentRecord but does not store it anywhere.
    Useful for standalone incident creation.
    """
    responder = IncidentResponder()
    return responder.report(
        incident_type=incident_type,
        description=description,
        reported_by=reported_by,
        policy_ref=policy_ref,
        authority_proof=authority_proof,
        evidence=evidence,
        metadata=metadata,
    )
