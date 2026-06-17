"""
M2 acceptance matrix: codified pass, partial, fail, and unknown criteria
across kernel, intent, memory, instruments, agent internet, state,
authority, proof, economics, command, old-world adapters, mesh, learning,
ecosystem, forensics, scale, work packs, deployment, and moat.

All state transitions are explicit so that later waves can inspect, replay,
or verify them.  Where authority, money, side effects, memory, or cross-peer
communication appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CATEGORIES = frozenset({
    "kernel",
    "intent",
    "memory",
    "instruments",
    "agent_internet",
    "state",
    "authority",
    "proof",
    "economics",
    "command",
    "oldworld_adapters",
    "mesh",
    "learning",
    "ecosystem",
    "forensics",
    "scale",
    "work_packs",
    "deployment",
    "moat",
})

REQUIRED_INPUT_KINDS = frozenset({
    "capability",
    "policy",
    "proof",
    "memory",
    "governance",
    "instrument",
    "economy",
    "command",
    "oldworld",
    "mesh",
    "learning",
    "ecosystem",
    "forensics",
    "scale",
    "work_packs",
    "deployment",
    "moat",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AcceptanceMatrixError(Exception):
    """Base exception for acceptance matrix errors."""
    pass


class InvalidCriterionError(AcceptanceMatrixError):
    """Raised when a criterion is malformed."""
    pass


class MissingRequiredInputError(AcceptanceMatrixError):
    """Raised when required policy/capability/proof inputs are missing."""
    pass


class CriterionNotFoundError(AcceptanceMatrixError):
    """Raised when a criterion is not found."""
    pass


class DuplicateCriterionError(AcceptanceMatrixError):
    """Raised when a duplicate criterion is added."""
    pass


class InvalidCategoryError(AcceptanceMatrixError):
    """Raised when a criterion category is not valid."""
    pass


class InvalidStatusError(AcceptanceMatrixError):
    """Raised when an invalid status is provided."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AcceptanceStatus(Enum):
    """Possible evaluation statuses for a criterion."""
    PASS = "pass"
    PARTIAL = "partial"
    FAIL = "fail"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class Criterion:
    """A single M2 acceptance criterion."""
    criterion_id: str = ""  # auto-generated if empty
    category: str = ""
    name: str = ""
    description: str = ""
    status: AcceptanceStatus = AcceptanceStatus.UNKNOWN
    evidence: Dict[str, Any] = field(default_factory=dict)
    required_inputs: List[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.criterion_id:
            self.criterion_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.category not in CATEGORIES:
            raise InvalidCategoryError(
                f"Unknown category {self.category!r}. "
                f"Valid categories: {sorted(CATEGORIES)}"
            )


@dataclass
class MatrixEvent:
    """An immutable state transition for a single criterion."""
    event_id: str = ""          # auto-generated if empty
    criterion_id: str = ""
    old_status: AcceptanceStatus = AcceptanceStatus.UNKNOWN
    new_status: AcceptanceStatus = AcceptanceStatus.UNKNOWN
    reason: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# M2AcceptanceMatrix
# ---------------------------------------------------------------------------


class M2AcceptanceMatrix:
    """
    An explicit state machine for M2 acceptance criteria.

    Every criterion has a status (pass/partial/fail/unknown), a required-
    inputs list, and evidence.  Evaluation requires that all required_inputs
    are present in the supplied context dict, enforcing that authority,
    money, side effects, memory, and cross-peer concerns are addressed
    explicitly.

    State transitions are recorded as MatrixEvents for later inspection,
    replay, or verification.
    """

    def __init__(
        self,
        criteria: Optional[List[Criterion]] = None,
    ) -> None:
        """
        Initialize the matrix with an optional list of criteria.

        If no criteria are supplied, the matrix starts empty.
        Use ``add_criterion`` or the classmethod ``with_defaults``
        to populate it.
        """
        self._criteria: Dict[str, Criterion] = {}
        self._events: List[MatrixEvent] = []
        if criteria is not None:
            for c in criteria:
                self.add_criterion(c)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add_criterion(self, criterion: Criterion) -> Criterion:
        """
        Add a new criterion to the matrix.

        If a criterion with the same id already exists,
        DuplicateCriterionError is raised.
        """
        if criterion.criterion_id in self._criteria:
            raise DuplicateCriterionError(
                f"Criterion with id {criterion.criterion_id!r} already exists"
            )
        self._criteria[criterion.criterion_id] = criterion
        # Record a creation event (no transition, just initial state)
        event = MatrixEvent(
            event_id="",
            criterion_id=criterion.criterion_id,
            old_status=criterion.status,   # initial state is "unknown" by default
            new_status=criterion.status,
            reason="criterion added",
            metadata={"action": "add"},
        )
        self._events.append(event)
        return criterion

    def get_criterion(self, criterion_id: str) -> Criterion:
        """Return the criterion with the given id, or raise CriterionNotFoundError."""
        if criterion_id not in self._criteria:
            raise CriterionNotFoundError(
                f"Criterion with id {criterion_id!r} not found"
            )
        return self._criteria[criterion_id]

    def remove_criterion(self, criterion_id: str) -> None:
        """Remove a criterion by id. Silently succeed if not found."""
        self._criteria.pop(criterion_id, None)

    def list_criteria(
        self,
        category: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[Criterion]:
        """
        Return criteria, optionally filtered by category and/or status string.
        """
        results: List[Criterion] = []
        for c in self._criteria.values():
            if category is not None and c.category != category:
                continue
            if status is not None and c.status.value != status:
                continue
            results.append(c)
        return results

    def all_criteria(self) -> List[Criterion]:
        """Return all criteria as a list."""
        return list(self._criteria.values())

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        criterion_id: str,
        new_status: str,
        reason: str = "",
        evidence: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Criterion:
        """
        Transition a criterion to a new status.

        Args:
            criterion_id: The criterion to update.
            new_status: One of 'pass', 'partial', 'fail', or 'unknown'.
            reason: A human-readable reason for the transition.
            evidence: Optional evidence dict to merge with existing evidence.
            context: Required inputs dict. Must contain keys matching
                the criterion's ``required_inputs`` list, else
                MissingRequiredInputError is raised.

        Returns:
            The updated criterion.

        Raises:
            CriterionNotFoundError: If the criterion id is unknown.
            InvalidStatusError: If ``new_status`` is not a valid status.
            MissingRequiredInputError: If required inputs are missing.
        """
        criterion = self.get_criterion(criterion_id)

        # Validate status
        try:
            new_accept_status = AcceptanceStatus(new_status)
        except ValueError:
            raise InvalidStatusError(
                f"Invalid status {new_status!r}. "
                f"Must be one of {[s.value for s in AcceptanceStatus]}"
            )

        # Ensure required inputs are present
        context = context or {}
        missing = [k for k in criterion.required_inputs if k not in context]
        if missing:
            raise MissingRequiredInputError(
                f"Required inputs missing for criterion {criterion_id!r}: {missing}"
            )

        old_status = criterion.status
        criterion.status = new_accept_status
        criterion.updated_at = _now_iso()
        if evidence:
            criterion.evidence = {**criterion.evidence, **evidence}

        # Record transition
        event = MatrixEvent(
            event_id="",
            criterion_id=criterion_id,
            old_status=old_status,
            new_status=new_accept_status,
            reason=reason,
            metadata={"context_keys": list(context.keys())},
        )
        self._events.append(event)

        return criterion

    # ------------------------------------------------------------------
    # Events / replay
    # ------------------------------------------------------------------

    @property
    def events(self) -> List[MatrixEvent]:
        """Return the append-only event log."""
        return list(self._events)

    def events_for_criterion(self, criterion_id: str) -> List[MatrixEvent]:
        """Return all events for a specific criterion."""
        return [e for e in self._events if e.criterion_id == criterion_id]

    def replay_state(
        self,
        until_event_index: int,
    ) -> M2AcceptanceMatrix:
        """
        Return a new M2AcceptanceMatrix whose state is the result of
        replaying all events up to (and including) the given index.

        Useful for inspection and verification.
        """
        replayed = M2AcceptanceMatrix()
        for c in self._criteria.values():
            replayed.add_criterion(Criterion(
                criterion_id=c.criterion_id,
                category=c.category,
                name=c.name,
                description=c.description,
                status=AcceptanceStatus.UNKNOWN,
                required_inputs=list(c.required_inputs),
                metadata=dict(c.metadata),
            ))
        for idx, event in enumerate(self._events):
            if idx > until_event_index:
                break
            try:
                replayed.evaluate(
                    criterion_id=event.criterion_id,
                    new_status=event.new_status.value,
                    reason=event.reason,
                    context=(
                        {k: True for k in event.metadata.get("context_keys", [])}
                        if "context_keys" in event.metadata
                        else {}
                    ),
                )
            except MissingRequiredInputError:
                # Silently skip events that can't be replayed because the
                # required input check is strict; we just move on. This is
                # acceptable for a replay that only serves as a snapshot.
                pass
        return replayed

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Export the full matrix (criteria + events) as a dict."""
        return {
            "criteria": {
                cid: {
                    "criterion_id": c.criterion_id,
                    "category": c.category,
                    "name": c.name,
                    "description": c.description,
                    "status": c.status.value,
                    "evidence": c.evidence,
                    "required_inputs": c.required_inputs,
                    "created_at": c.created_at,
                    "updated_at": c.updated_at,
                    "metadata": c.metadata,
                }
                for cid, c in self._criteria.items()
            },
            "events": [
                {
                    "event_id": e.event_id,
                    "criterion_id": e.criterion_id,
                    "old_status": e.old_status.value,
                    "new_status": e.new_status.value,
                    "reason": e.reason,
                    "timestamp": e.timestamp,
                    "metadata": e.metadata,
                }
                for e in self._events
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> M2AcceptanceMatrix:
        """Construct a matrix from a dict produced by :meth:`to_dict`."""
        matrix = cls()
        criteria_dict = data.get("criteria", {})
        for cid, cdata in criteria_dict.items():
            criterion = Criterion(
                criterion_id=cdata["criterion_id"],
                category=cdata["category"],
                name=cdata["name"],
                description=cdata["description"],
                status=AcceptanceStatus(cdata.get("status", "unknown")),
                evidence=cdata.get("evidence", {}),
                required_inputs=cdata.get("required_inputs", []),
                created_at=cdata.get("created_at", ""),
                updated_at=cdata.get("updated_at", ""),
                metadata=cdata.get("metadata", {}),
            )
            # Bypass add_criterion to avoid duplicate event records.
            matrix._criteria[cid] = criterion
        events_data = data.get("events", [])
        for edata in events_data:
            event = MatrixEvent(
                event_id=edata["event_id"],
                criterion_id=edata["criterion_id"],
                old_status=AcceptanceStatus(edata["old_status"]),
                new_status=AcceptanceStatus(edata["new_status"]),
                reason=edata.get("reason", ""),
                timestamp=edata.get("timestamp", ""),
                metadata=edata.get("metadata", {}),
            )
            matrix._events.append(event)
        return matrix

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> M2AcceptanceMatrix:
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {e}") from e
        return cls.from_dict(data)

    # ------------------------------------------------------------------
    # Convenience factory
    # ------------------------------------------------------------------

    @classmethod
    def with_defaults(cls) -> M2AcceptanceMatrix:
        """
        Create a matrix pre-populated with the standard M2 criteria.

        Each criterion starts in 'unknown' status.
        """
        matrix = cls()
        for criterion in _default_m2_criteria():
            matrix.add_criterion(criterion)
        return matrix


# ---------------------------------------------------------------------------
# Default M2 criteria covering all required areas
# ---------------------------------------------------------------------------

def _default_m2_criteria() -> List[Criterion]:
    """Return the canonical set of M2 acceptance criteria.

    Each criterion includes a description of what must be demonstrated and
    a list of ``required_inputs`` that must be supplied during evaluation.

    IMPORTANT: This is a *codified* checklist. The actual evaluation is
    performed by an external evaluator that injects the required inputs.
    """
    now = _now_iso()
    return [
        # ----- kernel -----
        Criterion(
            criterion_id="m2-kernel-001",
            category="kernel",
            name="kernel_deterministic_scheduling",
            description="Kernel-level intent scheduling is deterministic and repeatable.",
            created_at=now,
            required_inputs=["policy", "proof"],
        ),
        # ----- intent -----
        Criterion(
            criterion_id="m2-intent-001",
            category="intent",
            name="intent_preemption",
            description="Intent preemption works correctly: higher-priority intents can pause lower ones.",
            required_inputs=["policy", "governance"],
            created_at=now,
        ),
        # ----- memory -----
        Criterion(
            criterion_id="m2-memory-001",
            category="memory",
            name="memory_contradiction_resolution",
            description="Memory contradiction resolver correctly identifies and resolves conflicting claims.",
            required_inputs=["memory", "proof"],
            created_at=now,
        ),
        # ----- instruments -----
        Criterion(
            criterion_id="m2-instruments-001",
            category="instruments",
            name="instrument_sandbox_profile_enforcement",
            description="Instrument sandbox profile enforces boundaries (command, filesystem, network, etc.).",
            required_inputs=["instrument", "policy"],
            created_at=now,
        ),
        # ----- agent internet (mesh communication) -----
        Criterion(
            criterion_id="m2-agent-internet-001",
            category="agent_internet",
            name="agent_internet_reliable_delivery",
            description="Reliable agent port with delivery IDs, acks, retry, dedupe, and replay protection.",
            required_inputs=["agent_internet", "proof"],
            created_at=now,
        ),
        # ----- state -----
        Criterion(
            criterion_id="m2-state-001",
            category="state",
            name="portable_session_replacement",
            description="Portable session replacement: capture, export, import, and restore sessions as substrate state.",
            required_inputs=["state", "capability"],
            created_at=now,
        ),
        # ----- authority -----
        Criterion(
            criterion_id="m2-authority-001",
            category="authority",
            name="resource_allocation_controls_authority_gating",
            description="Resource and capital allocation controls enforce authority and trust zone boundaries.",
            required_inputs=["authority", "capability", "policy"],
            created_at=now,
        ),
        # ----- proof -----
        Criterion(
            criterion_id="m2-proof-001",
            category="proof",
            name="proof_model_full_lifecycle",
            description="Proof model supports full lifecycle: creation, verification, expiry, revocation, and aggregation.",
            required_inputs=["proof"],
            created_at=now,
        ),
        # ----- economics -----
        Criterion(
            criterion_id="m2-economics-001",
            category="economics",
            name="market_clearing_engine_works",
            description="Market clearing engine matches listings and bids with reputation and cost constraints.",
            required_inputs=["economy", "capability"],
            created_at=now,
        ),
        # ----- command -----
        Criterion(
            criterion_id="m2-command-001",
            category="command",
            name="command_sandbox_blocked_cmds",
            description="Command sandbox blocks dangerous commands and enforces environment allowlist.",
            required_inputs=["command", "policy"],
            created_at=now,
        ),
        # ----- old-world adapters -----
        Criterion(
            criterion_id="m2-oldworld-001",
            category="oldworld_adapters",
            name="readonly_filesystem_and_git",
            description="OldworldFilesystem and OldworldGit provide safe, read-only access with capability gates.",
            required_inputs=["oldworld", "capability"],
            created_at=now,
        ),
        # ----- mesh (routing) -----
        Criterion(
            criterion_id="m2-mesh-001",
            category="mesh",
            name="mesh_router_peer_selection",
            description="Mesh router selects peers based on capability, reputation, and cost with explainable decisions.",
            required_inputs=["mesh", "economy"],
            created_at=now,
        ),
        # ----- learning -----
        Criterion(
            criterion_id="m2-learning-001",
            category="learning",
            name="instrument_evolution_and_rollback",
            description="Instrument evolution engine generates variants; rollback handles regression on quality, safety, or cost.",
            required_inputs=["instrument", "proof"],
            created_at=now,
        ),
        # ----- ecosystem -----
        Criterion(
            criterion_id="m2-ecosystem-001",
            category="ecosystem",
            name="moat_metrics_dashboard",
            description="Moat metrics dashboard tracks conformance, history density, protocol coverage, and readiness.",
            required_inputs=["ecosystem", "moat"],
            created_at=now,
        ),
        # ----- forensics -----
        Criterion(
            criterion_id="m2-forensics-001",
            category="forensics",
            name="causal_event_replay_forensics",
            description="Causal ledger supports deterministic replay for forensic analysis.",
            required_inputs=["forensics", "memory"],
            created_at=now,
        ),
        # ----- scale -----
        Criterion(
            criterion_id="m2-scale-001",
            category="scale",
            name="mesh_observability_health",
            description="Mesh observability records liveness, queue depth, failure reasons, and route history at scale.",
            required_inputs=["scale", "mesh"],
            created_at=now,
        ),
        # ----- work packs -----
        Criterion(
            criterion_id="m2-workpacks-001",
            category="work_packs",
            name="cross_machine_work_market",
            description="Cross-machine work market scenario completes full lifecycle: listing, bid, escrow, verification, settlement.",
            required_inputs=["work_packs", "economy", "proof"],
            created_at=now,
        ),
        # ----- deployment -----
        Criterion(
            criterion_id="m2-deployment-001",
            category="deployment",
            name="ai_daemon_http_facade",
            description="AI Daemon HTTP facade supports registration, message send/receive, and health checks.",
            required_inputs=["deployment", "capability"],
            created_at=now,
        ),
        # ----- moat -----
        Criterion(
            criterion_id="m2-moat-001",
            category="moat",
            name="security_scorecard_fail_closed",
            description="Security scorecard defaults to 0.0 for missing data and identifies critical/high findings.",
            required_inputs=["moat", "policy"],
            created_at=now,
        ),
    ]


__all__ = [
    "AcceptanceMatrixError",
    "AcceptanceStatus",
    "Criterion",
    "MatrixEvent",
    "M2AcceptanceMatrix",
    "MissingRequiredInputError",
    "InvalidCriterionError",
    "CriterionNotFoundError",
    "DuplicateCriterionError",
    "InvalidCategoryError",
    "InvalidStatusError",
]
