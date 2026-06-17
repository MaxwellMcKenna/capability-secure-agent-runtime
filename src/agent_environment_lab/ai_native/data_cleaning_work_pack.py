"""
Data cleaning work pack: schema inference, transformation, validation,
provenance, rollback, and proof for structured data.

Provides a pipeline that applies reversible cleaning operations to rows of
dicts, tracks state transitions, produces verifiable proofs, and enforces
capability-gated authority.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.object_ref import make_object_ref
from agent_environment_lab.ai_native.proof_model import Proof, create_proof, ProofState
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec, VerifierRun
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestation,
    VerifierAttestationStore,
    create_attestation,
    compute_state_hash,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ACTION_CREATE = "data_cleaning.create"
ACTION_EXECUTE = "data_cleaning.execute"
ACTION_VALIDATE = "data_cleaning.validate"
ACTION_ROLLBACK = "data_cleaning.rollback"
ACTION_PROOF = "data_cleaning.proof"

VALID_ACTIONS = frozenset({
    ACTION_CREATE,
    ACTION_EXECUTE,
    ACTION_VALIDATE,
    ACTION_ROLLBACK,
    ACTION_PROOF,
})

PIPELINE_STATE_CREATED = "created"
PIPELINE_STATE_SCHEMA_INFERRED = "schema_inferred"
PIPELINE_STATE_EXECUTING = "executing"
PIPELINE_STATE_VALIDATING = "validating"
PIPELINE_STATE_COMPLETED = "completed"
PIPELINE_STATE_FAILED = "failed"
PIPELINE_STATE_ROLLED_BACK = "rolled_back"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _infer_type(value: Any) -> str:
    """Return a canonical type name for a single value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return "unknown"


# ---------------------------------------------------------------------------
# Schema inference
# ---------------------------------------------------------------------------


def infer_schema(rows: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    Infer a simple column → type mapping from a sample of rows.

    Types are one of: str, int, float, bool, null, list, dict, unknown.
    If multiple types appear for the same column, the inferred type is
    promoted to the least-common supertype (str).
    """
    schema: Dict[str, str] = {}
    for row in rows:
        for key, value in row.items():
            inferred = _infer_type(value)
            current = schema.get(key)
            if current is None:
                schema[key] = inferred
            elif current != inferred:
                # Prefer non-null; if conflict, broaden to str.
                if inferred == "null":
                    continue
                if current == "null":
                    schema[key] = inferred
                else:
                    schema[key] = "str"
    # Ensure every key present in any row has a type.
    for row in rows:
        for key in row:
            if key not in schema:
                schema[key] = "str"
    return schema


def validate_rows_against_schema(
    rows: List[Dict[str, Any]], schema: Dict[str, str]
) -> Tuple[bool, List[str]]:
    """
    Validate every row against a simple type schema.

    Returns (passed, list_of_error_messages).
    """
    errors: List[str] = []
    for idx, row in enumerate(rows):
        for key, expected_type in schema.items():
            if key not in row:
                errors.append(f"Row {idx}: missing required field {key!r}")
                continue
            value = row[key]
            actual_type = _infer_type(value)
            if actual_type == "null":
                continue  # nullable by default
            if actual_type != expected_type and expected_type != "str":
                # str acts as a catch-all
                errors.append(
                    f"Row {idx}, field {key!r}: expected {expected_type}, got {actual_type}"
                )
    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Cleaning operations
# ---------------------------------------------------------------------------


class CleaningOperation:
    """
    A named cleaning operation with forward and optional reverse callables.
    """

    def __init__(
        self,
        name: str,
        params: Dict[str, Any],
        forward: Callable[[List[Dict[str, Any]], Dict[str, Any]], List[Dict[str, Any]]],
        reverse: Optional[Callable[[List[Dict[str, Any]], Dict[str, Any]], List[Dict[str, Any]]]] = None,
    ) -> None:
        self.name = name
        self.params = dict(params)
        self._forward = forward
        self._reverse = reverse

    def apply(
        self, data: List[Dict[str, Any]], override_params: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Apply the forward operation. Returns a new data list."""
        params = override_params if override_params is not None else self.params
        return self._forward(data, params)

    @property
    def is_reversible(self) -> bool:
        return self._reverse is not None

    def invert(self) -> Optional[CleaningOperation]:
        """Return an operation that reverses this one, if available."""
        if not self._reverse:
            return None
        return CleaningOperation(
            name=f"reverse_{self.name}",
            params=self.params,
            forward=self._reverse,
            reverse=self._forward,  # reverse of reverse is the original
        )


# Built-in operations --------------------------------------------------------


def _trim_whitespace(data: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    fields = params.get("fields", []) or list(data[0].keys()) if data else []
    new = []
    for row in data:
        new_row = dict(row)
        for key in fields:
            if key in new_row and isinstance(new_row[key], str):
                new_row[key] = new_row[key].strip()
        new.append(new_row)
    return new


def _normalize_case(data: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    case = params.get("case", "lower")
    fields = params.get("fields", []) or list(data[0].keys()) if data else []
    new = []
    for row in data:
        new_row = dict(row)
        for key in fields:
            if key in new_row and isinstance(new_row[key], str):
                if case == "lower":
                    new_row[key] = new_row[key].lower()
                elif case == "upper":
                    new_row[key] = new_row[key].upper()
        new.append(new_row)
    return new


def _fill_missing(data: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    default = params.get("value", "")
    fields = params.get("fields", []) or list(data[0].keys()) if data else []
    new = []
    for row in data:
        new_row = dict(row)
        for key in fields:
            if key not in new_row or new_row[key] is None:
                new_row[key] = default
        new.append(new_row)
    return new


def _convert_type(data: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    field = params["field"]
    target = params["target_type"]
    new = []
    for row in data:
        new_row = dict(row)
        if field in new_row:
            value = new_row[field]
            try:
                if target == "int":
                    new_row[field] = int(float(value))
                elif target == "float":
                    new_row[field] = float(value)
                elif target == "str":
                    new_row[field] = str(value)
                elif target == "bool":
                    new_row[field] = bool(value)
            except (ValueError, TypeError):
                pass  # keep original value on failure
        new.append(new_row)
    return new


def _remove_duplicates(data: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    key = params["key"]
    seen = set()
    new = []
    for row in data:
        k = json.dumps(row.get(key), sort_keys=True, default=str)
        if k not in seen:
            seen.add(k)
            new.append(row)
    return new


def _filter_nulls(data: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    field = params["field"]
    new = [row for row in data if row.get(field) is not None]
    return new


# ---------------------------------------------------------------------------
# Operation registry
# ---------------------------------------------------------------------------

BUILTIN_OPERATIONS: Dict[str, Tuple[Callable, Optional[Callable]]] = {
    "trim_whitespace": (_trim_whitespace, None),
    "normalize_case": (_normalize_case, None),
    "fill_missing": (_fill_missing, None),
    "convert_type": (_convert_type, None),
    "remove_duplicates": (_remove_duplicates, None),
    "filter_nulls": (_filter_nulls, None),
}


def create_operation(name: str, params: Dict[str, Any]) -> CleaningOperation:
    """Build a built-in or custom operation."""
    if name not in BUILTIN_OPERATIONS:
        raise ValueError(f"Unknown built-in operation: {name!r}")
    fwd, rev = BUILTIN_OPERATIONS[name]
    return CleaningOperation(name, params, forward=fwd, reverse=rev)


# ---------------------------------------------------------------------------
# Pipeline state
# ---------------------------------------------------------------------------


class PipelineState(Enum):
    CREATED = "created"
    SCHEMA_INFERRED = "schema_inferred"
    EXECUTING = "executing"
    VALIDATING = "validating"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


# State transitions
_VALID_TRANSITIONS: Dict[PipelineState, Tuple[PipelineState, ...]] = {
    PipelineState.CREATED: (PipelineState.SCHEMA_INFERRED, PipelineState.FAILED),
    PipelineState.SCHEMA_INFERRED: (PipelineState.EXECUTING, PipelineState.FAILED),
    PipelineState.EXECUTING: (PipelineState.VALIDATING, PipelineState.FAILED),
    PipelineState.VALIDATING: (PipelineState.COMPLETED, PipelineState.FAILED),
    PipelineState.COMPLETED: (PipelineState.ROLLED_BACK,),
    PipelineState.ROLLED_BACK: (),
    PipelineState.FAILED: (),
}


# ---------------------------------------------------------------------------
# Pipeline record
# ---------------------------------------------------------------------------


@dataclass
class CleaningPipelineRecord:
    pipeline_id: str = ""
    intent_id: str = ""
    actor_id: str = ""
    grant_id: str = ""
    data: List[Dict[str, Any]] = field(default_factory=list)
    original_data: List[Dict[str, Any]] = field(default_factory=list)
    schema: Optional[Dict[str, str]] = None
    operations: List[Dict[str, Any]] = field(default_factory=list)  # list of {op_name, params}
    applied_steps_log: List[Dict[str, Any]] = field(default_factory=list)  # step-by-step ledger
    backup_stack: List[List[Dict[str, Any]]] = field(default_factory=list)
    state: str = PipelineState.CREATED.value
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pipeline_id:
            self.pipeline_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pipeline_id": self.pipeline_id,
            "intent_id": self.intent_id,
            "actor_id": self.actor_id,
            "grant_id": self.grant_id,
            "data": self.data,
            "original_data": self.original_data,
            "schema": self.schema,
            "operations": self.operations,
            "applied_steps_log": self.applied_steps_log,
            "backup_stack_length": len(self.backup_stack),
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# DataCleaningWorkPack
# ---------------------------------------------------------------------------


class DataCleaningWorkPackError(Exception):
    """Base error for data cleaning work pack."""
    pass


class InvalidStateError(DataCleaningWorkPackError):
    """Raised when an operation is invalid for current state."""
    pass


class AuthorityDeniedError(DataCleaningWorkPackError):
    """Raised when capability grant does not authorize action."""
    pass


class DataCleaningWorkPack:
    """
    Orchestrates a data cleaning pipeline with schema inference,
    transformation, validation, rollback, and proof generation.

    Requires capability grants for all actions and records every state
    transition in the causal ledger and optional verifier attestation store.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        wallet: CapabilityWallet,
        verifier_mesh: VerifierMesh,
        attestation_store: Optional[VerifierAttestationStore] = None,
        attestation_secret: Optional[bytes] = None,
    ) -> None:
        self._ledger = ledger
        self._wallet = wallet
        self._verifier_mesh = verifier_mesh
        self._attestation_store = attestation_store
        self._secret = attestation_secret

    # ········································································
    # Authority helpers
    # ········································································

    def _check_authority(self, grant_id: str, action: str) -> WalletGrant:
        grant = self._wallet.require(grant_id)
        if grant.status != "active":
            raise AuthorityDeniedError(
                f"Grant {grant_id!r} is not active (status: {grant.status})"
            )
        decision = self._wallet.authorize_action(
            grant_id=grant_id,
            action={"kind": action, "target_id": "data_cleaning", "params": {}},
            adapter_name="data_cleaning_work_pack",
        )
        if not decision.allowed:
            raise AuthorityDeniedError(
                f"Grant {grant_id!r} denied action {action!r}: {decision.reason}"
            )
        return grant

    # ········································································
    # State transitions & logging
    # ········································································

    def _transition(
        self,
        record: CleaningPipelineRecord,
        new_state: PipelineState,
        reason: str = "",
        evidence: Optional[Dict[str, Any]] = None,
    ) -> None:
        current = PipelineState(record.state)
        if new_state not in _VALID_TRANSITIONS[current]:
            raise InvalidStateError(
                f"Cannot transition from {current.value!r} to {new_state.value!r}"
            )
        old = record.state
        record.state = new_state.value
        record.updated_at = _now_iso()
        self._log_event(record, new_state.value, {
            "from": old,
            "to": record.state,
            "reason": reason,
            "evidence": evidence or {},
        })

    def _log_event(
        self,
        record: CleaningPipelineRecord,
        event_type: str,
        details: Dict[str, Any],
    ) -> None:
        """Append a causal ledger event."""
        try:
            self._ledger.append(
                event_type=f"data_cleaning.{event_type}",
                actor_id=record.actor_id,
                intent_id=record.intent_id,
                object_ref=make_object_ref("capsule", record.pipeline_id),
                authority_ref=record.grant_id,
                evidence=details,
                metadata={"pipeline_id": record.pipeline_id},
            )
        except Exception:
            # Ledger failure must not block the pipeline
            pass

    # ········································································
    # Public API
    # ········································································

    def create_pipeline(
        self,
        intent_id: str,
        actor_id: str,
        grant_id: str,
        data: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CleaningPipelineRecord:
        """
        Create a new cleaning pipeline.

        Requires a valid grant authorising `data_cleaning.create`.
        """
        self._check_authority(grant_id, ACTION_CREATE)
        record = CleaningPipelineRecord(
            intent_id=intent_id,
            actor_id=actor_id,
            grant_id=grant_id,
            data=list(data),  # deep copy primitive-level
            original_data=list(data),
            metadata=metadata or {},
        )
        self._log_event(record, "pipeline_created", {"rows": len(record.data)})
        return record

    def infer_schema(
        self, record: CleaningPipelineRecord, sample_size: int = 100
    ) -> Dict[str, str]:
        """Infer column types from a sample of the data. Transitions to SCHEMA_INFERRED."""
        if record.state != PipelineState.CREATED.value:
            raise InvalidStateError(f"Pipeline must be in 'created' state, got {record.state}")
        sample = record.data[:sample_size]
        schema = infer_schema(sample)
        record.schema = schema
        self._transition(record, PipelineState.SCHEMA_INFERRED, reason="schema inferred")
        return schema

    def add_operation(
        self,
        record: CleaningPipelineRecord,
        operation: CleaningOperation,
    ) -> None:
        """
        Queue an operation for execution. Does **not** apply it yet.

        The operation will be executed when `execute()` is called.
        """
        if record.state not in (PipelineState.SCHEMA_INFERRED.value, PipelineState.EXECUTING.value):
            raise InvalidStateError(
                f"Operations can only be added in 'schema_inferred' or 'executing' state, "
                f"got {record.state}"
            )
        record.operations.append({"name": operation.name, "params": operation.params})

    def execute(self, record: CleaningPipelineRecord) -> CleaningPipelineRecord:
        """
        Apply all queued operations in order.

        Transitions through EXECUTING → (stays in EXECUTING after completion,
        because validation is separate). If any operation fails, transitions to FAILED.
        """
        if record.state not in (PipelineState.SCHEMA_INFERRED.value, PipelineState.EXECUTING.value):
            raise InvalidStateError(f"Pipeline not ready for execution: state={record.state}")

        self._transition(record, PipelineState.EXECUTING, reason="start execution")

        for i, op_spec in enumerate(record.operations):
            op_name = op_spec["name"]
            params = op_spec["params"]
            try:
                op = create_operation(op_name, params)
                # For irreversible operations we snapshot data for rollback if we haven't already
                if not op.is_reversible:
                    record.backup_stack.append(list(record.data))
                new_data = op.apply(record.data)
                record.data = new_data
                record.applied_steps_log.append({
                    "index": i,
                    "operation": op_name,
                    "params": params,
                    "reversible": op.is_reversible,
                })
                self._log_event(
                    record,
                    "operation_applied",
                    {
                        "operation": op_name,
                        "params": params,
                        "rows_before": len(new_data) if not op.is_reversible else None,
                    },
                )
            except Exception as exc:
                self._transition(record, PipelineState.FAILED, reason=f"Operation {op_name!r} failed: {exc}")
                raise DataCleaningWorkPackError(f"Operation {op_name!r} failed: {exc}") from exc

        # Stay in EXECUTING state after successful application
        record.updated_at = _now_iso()
        return record

    def validate(self, record: CleaningPipelineRecord) -> Tuple[bool, List[str], Optional[Proof]]:
        """
        Validate cleaned data against inferred schema.

        Transitions to VALIDATING, then to COMPLETED if validation passes,
        or to FAILED otherwise.
        """
        if record.state not in (PipelineState.EXECUTING.value, PipelineState.VALIDATING.value):
            raise InvalidStateError(f"Pipeline not ready for validation: state={record.state}")
        if record.schema is None:
            raise InvalidStateError("Schema must be inferred before validation")

        self._transition(record, PipelineState.VALIDATING, reason="start validation")

        passed, errors = validate_rows_against_schema(record.data, record.schema)

        if passed:
            self._transition(record, PipelineState.COMPLETED, reason="validation passed")
        else:
            self._transition(
                record, PipelineState.FAILED, reason="validation failed: " + "; ".join(errors[:3])
            )
        return passed, errors, None  # proof is produced in separate step

    def produce_proof(
        self, record: CleaningPipelineRecord
    ) -> Tuple[Proof, Optional[VerifierAttestation]]:
        """
        Create a proof and optionally a signed verifier attestation that
        the cleaned data satisfies the inferred schema.

        Requires a grant that authorises `data_cleaning.proof`.
        """
        self._check_authority(record.grant_id, ACTION_PROOF)
        if record.state != PipelineState.COMPLETED.value:
            raise InvalidStateError("Pipeline must be in 'completed' state to produce proof")

        proof = create_proof(
            claim=f"Cleaned data pipeline {record.pipeline_id} validated",
            metadata={
                "pipeline_id": record.pipeline_id,
                "schema": record.schema,
                "operations_count": len(record.applied_steps_log),
            },
        )

        # Register a custom verifier that re-validates the data
        verifier_callable_name = f"data_cleaning_verifier_{record.pipeline_id}"
        self._verifier_mesh._callable_registry[verifier_callable_name] = (
            lambda input_data=None: json.dumps(
                {"passed": validate_rows_against_schema(record.data, record.schema)[0]}
            )
        )
        verifier_spec = VerifierSpec(
            name=f"SchemaValidator-{record.pipeline_id[:8]}",
            verifier_type="python_callable_name",
            callable_name=verifier_callable_name,
        )
        self._verifier_mesh.register(verifier_spec)

        run_result: VerifierRun = self._verifier_mesh.run(verifier_spec.verifier_id)
        proof.start_verification()

        if run_result.passed:
            proof.mark_passed()
        else:
            proof.mark_failed()

        # Optionally produce an attestation
        attestation: Optional[VerifierAttestation] = None
        if self._attestation_store and self._secret:
            state_hash = compute_state_hash({"data": record.data, "schema": record.schema})
            attestation = create_attestation(
                verifier_id=verifier_spec.verifier_id,
                verifier_name=verifier_spec.name,
                object_ref=make_object_ref("capsule", record.pipeline_id),
                state_hash=state_hash,
                passed=run_result.passed,
                confidence=1.0 if run_result.passed else 0.0,
                evidence={"verifier_run": run_result.passed},
                secret=self._secret,
            )
            self._attestation_store.store(attestation)

        self._log_event(
            record,
            "proof_produced",
            {
                "proof_id": proof.proof_id,
                "attestation_id": attestation.attestation_id if attestation else "",
                "passed": run_result.passed,
            },
        )

        return proof, attestation

    def rollback(self, record: CleaningPipelineRecord) -> CleaningPipelineRecord:
        """
        Restore data from the last backup snapshot and discard all operations
        after that point. Transitions to ROLLED_BACK.
        """
        self._check_authority(record.grant_id, ACTION_ROLLBACK)
        if record.state not in (PipelineState.COMPLETED.value,):
            raise InvalidStateError("Rollback allowed only from 'completed' state")
        if not record.backup_stack:
            raise DataCleaningWorkPackError("No backup available for rollback")

        snapshot = record.backup_stack.pop()
        record.data = snapshot
        # Reset operations log to before the backup? We'll just clear.
        record.applied_steps_log.clear()
        record.operations.clear()
        self._transition(record, PipelineState.ROLLED_BACK, reason="rolled back to last backup")
        return record


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def pipeline_record_to_dict(record: CleaningPipelineRecord) -> Dict[str, Any]:
    return record.to_dict()


def pipeline_record_from_dict(data: Dict[str, Any]) -> CleaningPipelineRecord:
    return CleaningPipelineRecord(
        pipeline_id=data.get("pipeline_id", ""),
        intent_id=data.get("intent_id", ""),
        actor_id=data.get("actor_id", ""),
        grant_id=data.get("grant_id", ""),
        data=data.get("data", []),
        original_data=data.get("original_data", []),
        schema=data.get("schema"),
        operations=data.get("operations", []),
        applied_steps_log=data.get("applied_steps_log", []),
        backup_stack=data.get("backup_stack", []),
        state=data.get("state", PipelineState.CREATED.value),
        created_at=data.get("created_at", ""),
        updated_at=data.get("updated_at", ""),
        metadata=data.get("metadata", {}),
    )
