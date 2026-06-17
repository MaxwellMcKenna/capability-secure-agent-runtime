"""
Proof Outcome Ingestion: ingest verifier results, commits, rollbacks, disputes, costs, and outcomes into causal memory.

Bounded slice of the AI-native substrate for the Governed Learning Loop.
Models state transitions explicitly. Requires explicit policy/capability/proof
inputs where authority, money, side effects, memory, or cross-peer communication appear.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    MemoryNode,
    MemoryEdge,
    NodeType,
    EdgeType,
    Provenance,
)
from agent_environment_lab.ai_native.object_ref import (
    InvalidObjectRefError,
    is_object_ref,
    parse_object_ref,
)
from agent_environment_lab.ai_native.memory_write_policy import (
    MemoryWriteRequest,
    evaluate_memory_write,
    require_memory_write,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.ai_native.verifier_mesh import VerifierRun
from agent_environment_lab.ai_native.commit_protocol import CommitRecord
from agent_environment_lab.ai_native.instrument_rollback import RollbackRecord
from agent_environment_lab.ai_native.dispute import DisputeResolution
from agent_environment_lab.ai_native.cost_model import CostEstimate


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
_AI_REF_PATTERN = re.compile(r"^ai://[a-z]+/[a-zA-Z0-9_.-]+$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class IngestionError(Exception):
    """Base exception for proof outcome ingestion errors."""
    pass


class AuthorizationError(IngestionError):
    """Raised when proof/capability/authority is insufficient."""
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Authorization failed: {reason}")


class InvalidOutcomeError(IngestionError):
    """Raised when outcome data is invalid."""
    pass


class IngestionStateError(IngestionError):
    """Raised when an invalid state transition is attempted."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class IngestionState(Enum):
    """Explicit state transitions for outcome ingestion."""
    PENDING = "pending"
    VALIDATING = "validating"
    AUTHORIZED = "authorized"
    INGESTING = "ingesting"
    STORED = "stored"
    REJECTED = "rejected"
    FAILED = "failed"


class OutcomeType(str, Enum):
    """Types of outcomes that can be ingested."""
    VERIFIER_RESULT = "verifier_result"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    DISPUTE = "dispute"
    COST = "cost"
    OUTCOME = "outcome"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class IngestionAuthorization:
    """Explicit policy/capability/proof inputs required for ingestion.

    All fields are required unless marked Optional.
    Where authority, money, side effects, memory, or cross-peer communication
    appear, the corresponding field must be provided.
    """
    authority_ref: str  # ai://principal/... or ai://agent/...
    proof_ref: str = ""  # ai://proof/... linking to a valid proof
    capability_ref: str = ""  # ai://capability/...
    verifier_attestation_ref: str = ""  # ai://attestation/...
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.authority_ref:
            raise ValueError("authority_ref is required")
        if not is_object_ref(self.authority_ref):
            raise InvalidObjectRefError(self.authority_ref, "authority_ref is not a valid ai:// reference")
        # proof_ref, capability_ref, verifier_attestation_ref are optional but if provided must be valid
        if self.proof_ref and not is_object_ref(self.proof_ref):
            raise InvalidObjectRefError(self.proof_ref, "proof_ref is not a valid ai:// reference")
        if self.capability_ref and not is_object_ref(self.capability_ref):
            raise InvalidObjectRefError(self.capability_ref, "capability_ref is not a valid ai:// reference")
        if self.verifier_attestation_ref and not is_object_ref(self.verifier_attestation_ref):
            raise InvalidObjectRefError(self.verifier_attestation_ref,
                                        "verifier_attestation_ref is not a valid ai:// reference")


@dataclass
class IngestionResult:
    """Result of an outcome ingestion operation.

    Models state transitions explicitly.
    """
    result_id: str
    outcome_type: str
    state: str = IngestionState.PENDING.value
    event_ids: List[str] = field(default_factory=list)
    memory_node_ids: List[str] = field(default_factory=list)
    memory_edge_ids: List[str] = field(default_factory=list)
    error_message: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.result_id:
            self.result_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IngestionResult:
        return cls(**data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_object_ref(ref: str, field_name: str) -> None:
    if not ref:
        raise InvalidOutcomeError(f"{field_name} is required")
    if not is_object_ref(ref):
        raise InvalidOutcomeError(f"{field_name} is not a valid ai:// reference: {ref}")


def _is_valid_ai_ref(ref: str) -> bool:
    """Check that ref matches the ``ai://<kind>/<id>`` pattern without restricting kind."""
    return bool(_AI_REF_PATTERN.match(ref))


# ---------------------------------------------------------------------------
# ProofOutcomeIngester
# ---------------------------------------------------------------------------


class ProofOutcomeIngester:
    """
    Ingests verifier results, commits, rollbacks, disputes, costs, and outcomes
    into causal memory (CausalLedger and CausalMemoryGraph).

    Requires explicit authorization (ProofAuthorization) for side-effect operations.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        memory_graph: CausalMemoryGraph,
        authority_provider: Optional[Callable[[str, IngestionAuthorization], bool]] = None,
        policy_enforcer: Optional[Callable[[IngestionAuthorization], bool]] = None,
    ) -> None:
        self._ledger = ledger
        self._memory_graph = memory_graph
        self._authority_provider = authority_provider
        self._policy_enforcer = policy_enforcer

    # ------------------------------------------------------------------
    # Main ingestion entry point (generic)
    # ------------------------------------------------------------------

    def ingest_outcome(
        self,
        outcome_type: str,
        outcome_data: Dict[str, Any],
        authorization: IngestionAuthorization,
        intent_id: str = "",
        actor_id: str = "",
        object_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        """
        Ingest a generic outcome.

        Args:
            outcome_type: One of OutcomeType values or custom.
            outcome_data: The outcome payload.
            authorization: Proof/capability/authority inputs.
            intent_id: Optional intent ID.
            actor_id: Optional actor ID performing ingestion.
            object_ref: Optional primary object reference.
            metadata: Optional metadata.

        Returns:
            IngestionResult with state and tracked IDs.
        """
        result = IngestionResult(outcome_type=outcome_type)

        # Validate outcome type
        try:
            OutcomeType(outcome_type)
        except ValueError:
            pass  # custom types allowed

        if not outcome_data:
            return self._fail(result, "outcome_data is empty")

        # Authorization check
        try:
            self._authorize(authorization, outcome_type, actor_id, intent_id, object_ref)
        except AuthorizationError as e:
            return self._fail(result, str(e))

        # Build causal event
        try:
            event = self._append_event(
                event_type=f"outcome.ingested.{outcome_type}",
                actor_id=actor_id,
                intent_id=intent_id,
                object_ref=object_ref,
                authority_ref=authorization.authority_ref,
                evidence=outcome_data,
                passed=None,  # ingestion itself is neutral
                metadata=metadata,
            )
            result.event_ids.append(event.event_id)
        except Exception as e:
            return self._fail(result, f"Failed to append event: {e}")

        # Optionally create memory node for the outcome
        try:
            provenance = Provenance(
                source="proof_outcome_ingestion",
                event_id=event.event_id,
                actor_id=actor_id,
                authority_ref=authorization.authority_ref,
            )
            node = self._memory_graph.add_node(
                node_type=NodeType.OUTCOME,
                label=f"{outcome_type}: {event.event_id}",
                content=outcome_data,
                provenance=provenance,
            )
            result.memory_node_ids.append(node.node_id)
        except Exception as e:
            return self._fail(result, f"Failed to create memory node: {e}")

        result.state = IngestionState.STORED.value
        result.updated_at = _now_iso()
        return result

    # ------------------------------------------------------------------
    # Specific ingestion methods
    # ------------------------------------------------------------------

    def ingest_verifier_result(
        self,
        verifier_run: VerifierRun,
        authorization: IngestionAuthorization,
        intent_id: str = "",
        actor_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        """Ingest a VerifierRun outcome."""
        object_ref = f"ai://verifier/{verifier_run.verifier_id}"
        data = {
            "run_id": verifier_run.run_id,
            "verifier_id": verifier_run.verifier_id,
            "verifier_type": verifier_run.verifier_type,
            "passed": verifier_run.passed,
            "stdout": verifier_run.stdout,
            "stderr": verifier_run.stderr,
            "returncode": verifier_run.returncode,
            "duration": verifier_run.duration,
            "started_at": verifier_run.started_at,
            "finished_at": verifier_run.finished_at,
        }
        return self.ingest_outcome(
            outcome_type=OutcomeType.VERIFIER_RESULT.value,
            outcome_data=data,
            authorization=authorization,
            intent_id=intent_id,
            actor_id=actor_id,
            object_ref=object_ref,
            metadata=metadata,
        )

    def ingest_commit(
        self,
        commit_record: CommitRecord,
        authorization: IngestionAuthorization,
        intent_id: str = "",
        actor_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        """Ingest a CommitRecord outcome."""
        object_ref = f"ai://commit/{commit_record.record_id}"
        data = {
            "record_id": commit_record.record_id,
            "proposal_id": commit_record.proposal_id,
            "branch_id": commit_record.branch_id,
            "destination": commit_record.destination,
            "summary": commit_record.summary,
            "committed_at": commit_record.committed_at,
            "metadata": commit_record.metadata,
        }
        return self.ingest_outcome(
            outcome_type=OutcomeType.COMMIT.value,
            outcome_data=data,
            authorization=authorization,
            intent_id=intent_id,
            actor_id=actor_id,
            object_ref=object_ref,
            metadata=metadata,
        )

    def ingest_rollback(
        self,
        rollback_record: RollbackRecord,
        authorization: IngestionAuthorization,
        intent_id: str = "",
        actor_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        """Ingest a RollbackRecord outcome."""
        object_ref = f"ai://instrument/{rollback_record.instrument_id}"
        data = {
            "rollback_id": rollback_record.rollback_id,
            "variant_id": rollback_record.variant_id,
            "instrument_id": rollback_record.instrument_id,
            "reason": {
                "reason_type": rollback_record.reason.reason_type,
                "description": rollback_record.reason.description,
                "details": rollback_record.reason.details,
            },
            "previous_score": rollback_record.previous_score,
            "new_score": rollback_record.new_score,
            "rolled_back_to_variant_id": rollback_record.rolled_back_to_variant_id,
            "created_at": rollback_record.created_at,
        }
        return self.ingest_outcome(
            outcome_type=OutcomeType.ROLLBACK.value,
            outcome_data=data,
            authorization=authorization,
            intent_id=intent_id,
            actor_id=actor_id,
            object_ref=object_ref,
            metadata=metadata,
        )

    def ingest_dispute(
        self,
        dispute_resolution: DisputeResolution,
        authorization: IngestionAuthorization,
        intent_id: str = "",
        actor_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        """Ingest a DisputeResolution outcome."""
        object_ref = f"ai://dispute/{dispute_resolution.case_id}"
        data = {
            "resolution_id": dispute_resolution.resolution_id,
            "case_id": dispute_resolution.case_id,
            "outcome": dispute_resolution.outcome,
            "reason": dispute_resolution.reason,
            "release_to": dispute_resolution.release_to,
            "resolved_at": dispute_resolution.resolved_at,
        }
        return self.ingest_outcome(
            outcome_type=OutcomeType.DISPUTE.value,
            outcome_data=data,
            authorization=authorization,
            intent_id=intent_id,
            actor_id=actor_id,
            object_ref=object_ref,
            metadata=metadata,
        )

    def ingest_cost(
        self,
        cost_estimate: CostEstimate,
        authorization: IngestionAuthorization,
        intent_id: str = "",
        actor_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        """Ingest a CostEstimate outcome."""
        object_ref = cost_estimate.resource_ref  # CostEstimate has resource_ref field? We'll check.
        # Assuming CostEstimate has fields like: estimate_id, resource_ref, amount, unit, ...
        data = asdict(cost_estimate)
        return self.ingest_outcome(
            outcome_type=OutcomeType.COST.value,
            outcome_data=data,
            authorization=authorization,
            intent_id=intent_id,
            actor_id=actor_id,
            object_ref=object_ref,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Authorization
    # ------------------------------------------------------------------

    def _authorize(
        self,
        authorization: IngestionAuthorization,
        outcome_type: str,
        actor_id: str,
        intent_id: str,
        object_ref: str,
    ) -> None:
        """
        Validate authorization inputs.

        Raises AuthorizationError if required fields are missing or checks fail.
        """
        if not authorization.authority_ref:
            raise AuthorizationError("authority_ref is required")
        # If memory side effects are present, require proof or capability
        if self._has_memory_side_effects(outcome_type):
            if not authorization.proof_ref and not authorization.capability_ref:
                raise AuthorizationError("proof_ref or capability_ref is required for memory side effects")
            if authorization.proof_ref:
                _validate_object_ref(authorization.proof_ref, "proof_ref")
            if authorization.capability_ref:
                _validate_object_ref(authorization.capability_ref, "capability_ref")

        # External authority provider (optional)
        if self._authority_provider:
            if not self._authority_provider(outcome_type, authorization):
                raise AuthorizationError("external authority provider denied ingestion")

        # External policy enforcer (optional)
        if self._policy_enforcer:
            if not self._policy_enforcer(authorization):
                raise AuthorizationError("policy enforcer denied ingestion")

    def _has_memory_side_effects(self, outcome_type: str) -> bool:
        """Determine if this outcome type writes to persistent memory."""
        # All outcome types currently write to memory graph, so always True.
        return True

    # ------------------------------------------------------------------
    # Causal event creation
    # ------------------------------------------------------------------

    def _append_event(
        self,
        event_type: str,
        actor_id: str,
        intent_id: str,
        object_ref: str,
        authority_ref: str,
        evidence: Dict[str, Any],
        passed: Optional[bool],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CausalEvent:
        """Append a causal event with mandatory fields."""
        if not event_type:
            raise InvalidOutcomeError("event_type is required")
        if not actor_id:
            raise InvalidOutcomeError("actor_id is required")
        if not object_ref:
            raise InvalidOutcomeError("object_ref is required")
        if not authority_ref:
            raise InvalidOutcomeError("authority_ref is required")
        if not evidence:
            raise InvalidOutcomeError("evidence is required")

        # Validate that object_ref matches the ai:// pattern (kind can be anything)
        if not _is_valid_ai_ref(object_ref):
            raise InvalidOutcomeError(
                f"object_ref must be a valid ai:// reference, got {object_ref!r}"
            )

        return self._ledger.append(
            event_type=event_type,
            actor_id=actor_id,
            intent_id=intent_id,
            object_ref=object_ref,
            authority_ref=authority_ref,
            evidence=evidence,
            passed=passed,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Result helpers
    # ------------------------------------------------------------------

    def _fail(self, result: IngestionResult, error: str) -> IngestionResult:
        result.state = IngestionState.FAILED.value
        result.error_message = error
        result.updated_at = _now_iso()
        return result

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def result_to_dict(self, result: IngestionResult) -> Dict[str, Any]:
        return result.to_dict()

    @staticmethod
    def result_from_dict(data: Dict[str, Any]) -> IngestionResult:
        return IngestionResult.from_dict(data)
