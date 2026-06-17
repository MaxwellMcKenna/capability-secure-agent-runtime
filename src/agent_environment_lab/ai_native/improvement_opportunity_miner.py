"""
Improvement Opportunity Miner: mine failures, slow routes, costly proofs,
repeated tasks, disputes, and human interventions for improvement candidates.

Part of the AI-native substrate's self-improvement loop. Models state transitions
explicitly for later inspection, replay, or verification. Where authority, money,
side effects, memory, or cross-peer communication appear, explicit policy/capability/proof
inputs are required.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, List, Optional

from .object_ref import is_object_ref
from .verifier_mesh import VerifierMesh
from .causal_ledger import CausalLedger, CausalEvent
from .dispute import DisputeResolver, DisputeCase
from .instrument import InstrumentRegistry, InstrumentRun
from .attention_scheduler import AttentionScheduler, AttentionItem
from .mesh_router import MeshRouter


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ImprovementMinerError(Exception):
    """Base exception for improvement opportunity miner errors."""
    pass


class AuthorizationError(ImprovementMinerError):
    """Raised when mining authorization fails."""
    pass


class MiningStateError(ImprovementMinerError):
    """Raised when an invalid state transition is attempted."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ImprovementCategory(str, Enum):
    """Categories of improvement opportunities."""
    FAILURE = "failure"
    SLOW_ROUTE = "slow_route"
    COSTLY_PROOF = "costly_proof"
    REPEATED_TASK = "repeated_task"
    DISPUTE = "dispute"
    HUMAN_INTERVENTION = "human_intervention"


class MiningState(str, Enum):
    """States of a mining run."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Valid transitions
# ---------------------------------------------------------------------------

_VALID_MINING_TRANSITIONS = {
    MiningState.PENDING: {MiningState.RUNNING},
    MiningState.RUNNING: {MiningState.COMPLETED, MiningState.FAILED},
    MiningState.COMPLETED: set(),
    MiningState.FAILED: set(),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ImprovementCandidate:
    """An improvement opportunity mined from system state."""
    candidate_id: str
    category: str
    severity: str  # low, medium, high, critical
    description: str
    source_refs: List[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "category": self.category,
            "severity": self.severity,
            "description": self.description,
            "source_refs": self.source_refs,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImprovementCandidate:
        return cls(
            candidate_id=data["candidate_id"],
            category=data["category"],
            severity=data["severity"],
            description=data["description"],
            source_refs=data.get("source_refs", []),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
        )


@dataclass
class MiningAuthorization:
    """Explicit policy/capability/proof inputs for mining operation.

    Validation is performed by the miner at mine() time.
    """
    authority_ref: str  # must be a valid ai:// reference
    proof_ref: str = ""
    capability_ref: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MiningRun:
    """A single mining run recording state and results."""
    run_id: str
    state: str = MiningState.PENDING.value
    candidates: List[ImprovementCandidate] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = str(uuid.uuid4())

    def transition_to(self, new_state: MiningState) -> None:
        current = MiningState(self.state)
        if new_state not in _VALID_MINING_TRANSITIONS.get(current, set()):
            raise MiningStateError(f"Invalid transition from {current.value} to {new_state.value}")
        self.state = new_state.value
        if new_state in (MiningState.COMPLETED, MiningState.FAILED):
            self.finished_at = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "state": self.state,
            "candidates": [c.to_dict() for c in self.candidates],
            "errors": self.errors,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MiningRun:
        run = cls(
            run_id=data["run_id"],
            state=data["state"],
            errors=data.get("errors", []),
            started_at=data.get("started_at", ""),
            finished_at=data.get("finished_at", ""),
            metadata=data.get("metadata", {}),
        )
        run.candidates = [
            ImprovementCandidate.from_dict(c) for c in data.get("candidates", [])
        ]
        return run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_candidate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Miner
# ---------------------------------------------------------------------------


class ImprovementOpportunityMiner:
    """Mines failures, slow routes, costly proofs, repeated tasks, disputes,
    and human interventions for improvement candidates.

    Receives optional data sources; each detector runs only if its data source
    is available.  Requires explicit MiningAuthorization with a valid
    authority_ref.
    """

    def __init__(
        self,
        *,
        verifier_mesh: Optional[VerifierMesh] = None,
        causal_ledger: Optional[CausalLedger] = None,
        dispute_resolver: Optional[DisputeResolver] = None,
        mesh_router: Optional[MeshRouter] = None,
        instrument_registry: Optional[InstrumentRegistry] = None,
        attention_scheduler: Optional[AttentionScheduler] = None,
    ) -> None:
        self._verifier_mesh = verifier_mesh
        self._causal_ledger = causal_ledger
        self._dispute_resolver = dispute_resolver
        self._mesh_router = mesh_router
        self._instrument_registry = instrument_registry
        self._attention_scheduler = attention_scheduler

    # ------------------------------------------------------------------
    # Public mining entry point
    # ------------------------------------------------------------------

    def mine(self, authorization: MiningAuthorization) -> MiningRun:
        """Run all configured detectors and return a MiningRun.

        Authorization is checked before any data is accessed.  If
        authorization fails, the run is placed in FAILED state and no
        candidates are produced.
        """
        run = MiningRun(state=MiningState.PENDING.value)
        try:
            self._authorize(authorization)
        except AuthorizationError as e:
            run.transition_to(MiningState.FAILED)
            run.errors.append(str(e))
            return run

        run.transition_to(MiningState.RUNNING)
        run.started_at = _now_iso()

        detectors = [
            (self._detect_failures, self._verifier_mesh, "verifier_mesh"),
            (self._detect_slow_routes, self._mesh_router, "mesh_router"),
            (self._detect_costly_proofs, self._causal_ledger, "causal_ledger"),
            (self._detect_repeated_tasks, self._instrument_registry, "instrument_registry"),
            (self._detect_disputes, self._dispute_resolver, "dispute_resolver"),
            (self._detect_human_interventions, self._attention_scheduler, "attention_scheduler"),
        ]

        for detector_func, source, source_name in detectors:
            if source is None:
                continue
            try:
                candidates = detector_func(source)
                run.candidates.extend(candidates)
            except Exception as e:
                run.errors.append(f"Detector '{source_name}' failed: {e}")

        run.transition_to(MiningState.COMPLETED)
        return run

    # ------------------------------------------------------------------
    # Authorization
    # ------------------------------------------------------------------

    def _authorize(self, authorization: MiningAuthorization) -> None:
        """Check that the provided authorization is sufficient.

        Current policy: the authority_ref must be a valid object reference.
        Enforces fail-closed.
        """
        if not authorization.authority_ref:
            raise AuthorizationError("Mining requires an authority_ref")
        if not is_object_ref(authorization.authority_ref):
            raise AuthorizationError(
                f"authority_ref is not a valid ai:// reference: "
                f"{authorization.authority_ref!r}"
            )
        # Additional proof/capability checks can be inserted here by
        # later governance integration.

    # ------------------------------------------------------------------
    # Detectors
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_failures(verifier_mesh: VerifierMesh) -> List[ImprovementCandidate]:
        """Detect improvement opportunities from failed verifier runs."""
        candidates: List[ImprovementCandidate] = []
        for spec in verifier_mesh.list():
            runs = verifier_mesh.get_run_history(spec.verifier_id)
            for run in runs:
                if not run.passed:
                    candidate = ImprovementCandidate(
                        candidate_id=_generate_candidate_id(),
                        category=ImprovementCategory.FAILURE.value,
                        severity="high",
                        description=(
                            f"Verifier '{spec.name}' failed: "
                            f"{run.stderr.strip() or 'No output'} "
                            f"(returncode={run.returncode})"
                        ),
                        source_refs=[f"ai://verifier/{spec.verifier_id}"],
                        metadata={
                            "verifier_id": spec.verifier_id,
                            "run_id": run.run_id,
                            "duration": run.duration,
                        },
                        created_at=_now_iso(),
                    )
                    candidates.append(candidate)
        return candidates

    @staticmethod
    def _detect_slow_routes(mesh_router: MeshRouter) -> List[ImprovementCandidate]:
        """Detect improvement opportunities from rejected routing decisions."""
        candidates: List[ImprovementCandidate] = []
        try:
            decisions = mesh_router.get_decision_history(limit=100)
        except Exception:
            return candidates
        for dec in decisions:
            if not dec.get("accepted"):
                candidate = ImprovementCandidate(
                    candidate_id=_generate_candidate_id(),
                    category=ImprovementCategory.SLOW_ROUTE.value,
                    severity="medium",
                    description=(
                        f"Route request '{dec.get('request_id', '?')}' was not accepted: "
                        f"{dec.get('reason', 'unknown')}"
                    ),
                    source_refs=[f"ai://route/{dec.get('decision_id', '')}"],
                    metadata={
                        "request_id": dec.get("request_id"),
                        "reason": dec.get("reason"),
                    },
                    created_at=_now_iso(),
                )
                candidates.append(candidate)
        return candidates

    @staticmethod
    def _detect_costly_proofs(causal_ledger: CausalLedger) -> List[ImprovementCandidate]:
        """Detect improvement opportunities from costly or failed proofs."""
        candidates: List[ImprovementCandidate] = []
        try:
            events = causal_ledger.replay()
        except Exception:
            return candidates
        for event in events:
            event_type = getattr(event, "event_type", "")
            if "proof" in event_type and "failed" in event_type:
                candidate = ImprovementCandidate(
                    candidate_id=_generate_candidate_id(),
                    category=ImprovementCategory.COSTLY_PROOF.value,
                    severity="high",
                    description=(
                        f"Proof event '{event_type}' indicates failure: "
                        f"{getattr(event, 'evidence', {})}"
                    ),
                    source_refs=[getattr(event, "object_ref", "")],
                    metadata={
                        "event_id": getattr(event, "event_id", ""),
                        "event_type": event_type,
                    },
                    created_at=_now_iso(),
                )
                candidates.append(candidate)
        return candidates

    @staticmethod
    def _detect_repeated_tasks(instrument_registry: InstrumentRegistry) -> List[ImprovementCandidate]:
        """Detect improvement opportunities from frequently failing instruments."""
        candidates: List[ImprovementCandidate] = []
        try:
            instruments = instrument_registry.list()
        except Exception:
            return candidates
        for inst in instruments:
            try:
                runs = instrument_registry.get_run_history(inst.instrument_id)
            except Exception:
                continue
            if not runs:
                continue
            failure_count = sum(1 for r in runs if not getattr(r, "passed", True))
            total = len(runs)
            if total > 5 and failure_count / total > 0.5:
                candidate = ImprovementCandidate(
                    candidate_id=_generate_candidate_id(),
                    category=ImprovementCategory.REPEATED_TASK.value,
                    severity="medium",
                    description=(
                        f"Instrument '{inst.name}' has high failure rate: "
                        f"{failure_count}/{total} runs failed"
                    ),
                    source_refs=[f"ai://instrument/{inst.instrument_id}"],
                    metadata={
                        "instrument_id": inst.instrument_id,
                        "failure_rate": failure_count / total,
                    },
                    created_at=_now_iso(),
                )
                candidates.append(candidate)
        return candidates

    @staticmethod
    def _detect_disputes(dispute_resolver: DisputeResolver) -> List[ImprovementCandidate]:
        """Detect improvement opportunities from unresolved disputes."""
        candidates: List[ImprovementCandidate] = []
        # Prefer public list_cases if available; otherwise skip.
        if hasattr(dispute_resolver, "list_cases"):
            try:
                cases = dispute_resolver.list_cases()
            except Exception:
                return candidates
            for case in cases:
                if not getattr(case, "resolved", False):
                    candidate = ImprovementCandidate(
                        candidate_id=_generate_candidate_id(),
                        category=ImprovementCategory.DISPUTE.value,
                        severity="medium",
                        description=(
                            f"Unresolved dispute case '{getattr(case, 'case_id', '?')}'"
                            f" between {getattr(case, 'claimant', '?')} and "
                            f"{getattr(case, 'respondent', '?')}"
                        ),
                        source_refs=[f"ai://dispute/{getattr(case, 'case_id', '')}"],
                        metadata={
                            "case_id": getattr(case, "case_id", ""),
                            "claim": getattr(case, "claim", ""),
                        },
                        created_at=_now_iso(),
                    )
                    candidates.append(candidate)
        return candidates

    @staticmethod
    def _detect_human_interventions(
        attention_scheduler: AttentionScheduler,
    ) -> List[ImprovementCandidate]:
        """Detect improvement opportunities from pending human interventions."""
        candidates: List[ImprovementCandidate] = []
        try:
            items = attention_scheduler.list_items(state="pending")
        except Exception:
            return candidates
        for item in items:
            if getattr(item, "requires_human", False):
                candidate = ImprovementCandidate(
                    candidate_id=_generate_candidate_id(),
                    category=ImprovementCategory.HUMAN_INTERVENTION.value,
                    severity="low",
                    description=(
                        f"Human attention required for item "
                        f"'{getattr(item, 'item_id', '?')}'"
                    ),
                    source_refs=[f"ai://attention/{getattr(item, 'item_id', '')}"],
                    metadata={
                        "item_id": getattr(item, "item_id", ""),
                        "item_data": getattr(item, "data", {}),
                    },
                    created_at=_now_iso(),
                )
                candidates.append(candidate)
        return candidates
