"""
Data transformation instrument: transform structured local data with provenance,
schema checks, and reversible output bundles.

Models state transitions explicitly for later inspection/replay/verification.
Requires explicit policy/capability/proof inputs for authority, side effects,
memory, or cross-peer communication.
"""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from .schemas import SCHEMA_VERSION, validate_object, canonicalize_object
from .object_ref import make_object_ref, parse_object_ref
from .causal_ledger import CausalLedger, CausalEvent
from .instrument import InstrumentManifest, InstrumentRun, InstrumentRegistry
from .side_effect_gateway import SideEffectGateway, SideEffectRequest, SideEffectResult
from .data_flow_labels import DataFlowLabel, LabeledData


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TransformationState(Enum):
    CREATED = "created"
    SCHEMA_CHECKING = "schema_checking"
    EXECUTING = "executing"
    VALIDATING_OUTPUT = "validating_output"
    COMPLETED = "completed"
    FAILED = "failed"
    REVERTED = "reverted"


# Valid state transitions
_VALID_TRANSITIONS: Dict[TransformationState, Tuple[TransformationState, ...]] = {
    TransformationState.CREATED: (
        TransformationState.SCHEMA_CHECKING,
        TransformationState.FAILED,
    ),
    TransformationState.SCHEMA_CHECKING: (
        TransformationState.EXECUTING,
        TransformationState.FAILED,
    ),
    TransformationState.EXECUTING: (
        TransformationState.VALIDATING_OUTPUT,
        TransformationState.FAILED,
    ),
    TransformationState.VALIDATING_OUTPUT: (
        TransformationState.COMPLETED,
        TransformationState.FAILED,
    ),
    TransformationState.COMPLETED: (
        TransformationState.REVERTED,
    ),
    TransformationState.REVERTED: (),
    TransformationState.FAILED: (),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class TransformationError(Exception):
    """Base exception for data transformation errors."""
    pass


class InvalidStateTransitionError(TransformationError):
    """Raised when an invalid state transition is attempted."""
    pass


class SchemaValidationError(TransformationError):
    """Raised when schema validation fails."""
    pass


class ReversibilityError(TransformationError):
    """Raised when a transformation lacks a reversibility path."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class SchemaSpec:
    """Schema specification used for input/output validation."""
    kind: str  # known ai-native schema kind or "custom"
    custom_schema: Optional[Dict[str, Any]] = None  # fields definition for custom
    allow_unknown: bool = True

    def validate(self, data: Dict[str, Any]) -> None:
        """Validate a data dict against this schema."""
        if self.kind == "custom":
            if self.custom_schema:
                # simple required field check
                required = self.custom_schema.get("required", [])
                for key in required:
                    if key not in data:
                        raise SchemaValidationError(f"Missing required field: {key}")
            # else allow any
        else:
            try:
                validate_object(self.kind, data)
            except Exception as e:
                raise SchemaValidationError(str(e)) from e


@dataclass
class TransformationSpec:
    """Specification of a reversible data transformation."""
    spec_id: str
    name: str
    description: str = ""
    operation: str = ""  # name of transformation registered in the instrument
    params: Dict[str, Any] = field(default_factory=dict)
    reverse_operation: Optional[str] = None
    reverse_params: Optional[Dict[str, Any]] = None
    input_schema: Optional[SchemaSpec] = None
    output_schema: Optional[SchemaSpec] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    # callables (not serialized) for the instrument; stored separately
    _transform_fn: Optional[Callable] = field(default=None, repr=False, compare=False)
    _reverse_fn: Optional[Callable] = field(default=None, repr=False, compare=False)


@dataclass
class TransformationEvent:
    """A state transition event in the transformation lifecycle."""
    event_id: str
    request_id: str
    from_state: TransformationState
    to_state: TransformationState
    reason: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataTransformationRequest:
    """Request to execute a data transformation."""
    request_id: str
    spec: TransformationSpec
    input_data: LabeledData
    intent_id: str
    actor_id: str
    grant_id: Optional[str] = None  # for file writes
    target_path: Optional[str] = None  # optional output file path
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataTransformationResult:
    """Result of a data transformation, containing output, provenance, reverse spec."""
    request_id: str
    spec_id: str
    output_data: Optional[LabeledData] = None
    provenance: List[Dict[str, Any]] = field(default_factory=list)
    reverse_spec: Optional[Dict[str, Any]] = None  # reversible spec (operation+params)
    state: TransformationState = TransformationState.CREATED
    events: List[TransformationEvent] = field(default_factory=list)
    error: Optional[str] = None
    created_at: str = ""
    completed_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()


# ---------------------------------------------------------------------------
# Transformation abstractions
# ---------------------------------------------------------------------------

class Transformation(ABC):
    """Abstract base for a transformation that supports forward and reverse."""

    @abstractmethod
    def apply(self, data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        """Apply the transformation."""
        ...

    @abstractmethod
    def invert(self) -> Tuple[str, Dict[str, Any]]:
        """Return the name and parameters of the reverse transformation."""
        ...


class FunctionTransformation(Transformation):
    """A transformation implemented by two callables (forward, reverse)."""

    def __init__(
        self,
        forward: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]],
        reverse_name: str,
        reverse_params: Dict[str, Any],
    ) -> None:
        self._forward = forward
        self._reverse_name = reverse_name
        self._reverse_params = reverse_params

    def apply(self, data: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        return self._forward(data, params)

    def invert(self) -> Tuple[str, Dict[str, Any]]:
        return self._reverse_name, self._reverse_params


# ---------------------------------------------------------------------------
# Instrument
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())


class DataTransformationInstrument:
    """
    Instrument for transforming structured data with provenance, schema checks,
    and reversible output bundles.

    Maintains a registry of named transformations. Requires explicit capability
    grants for file writes via a side-effect gateway.
    """

    def __init__(
        self,
        registry: Optional[InstrumentRegistry] = None,
        ledger: Optional[CausalLedger] = None,
        side_effect_gateway: Optional[SideEffectGateway] = None,
    ) -> None:
        self._registry = registry or InstrumentRegistry(":memory:")
        self._ledger = ledger
        self._gateway = side_effect_gateway
        self._transformations: Dict[str, Transformation] = {}

    # ------------------------------------------------------------------
    # Transformation registration
    # ------------------------------------------------------------------

    def register_transformation(self, name: str, transformation: Transformation) -> None:
        """Register a named transformation for use in specs."""
        self._transformations[name] = transformation

    def get_transformation(self, name: str) -> Transformation:
        """Retrieve a transformation by name."""
        if name not in self._transformations:
            raise TransformationError(f"Unknown transformation: {name!r}")
        return self._transformations[name]

    # ------------------------------------------------------------------
    # Schema validation
    # ------------------------------------------------------------------

    def _validate_schema(self, schema: Optional[SchemaSpec], data: Dict[str, Any]) -> None:
        if schema is not None:
            schema.validate(data)

    # ------------------------------------------------------------------
    # State transition recording
    # ------------------------------------------------------------------

    def _record_event(
        self,
        result: DataTransformationResult,
        from_state: TransformationState,
        to_state: TransformationState,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        event = TransformationEvent(
            event_id=_generate_id(),
            request_id=result.request_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
        )
        result.events.append(event)

        # Also record in causal ledger if available
        if self._ledger is not None:
            self._ledger.append(
                event_type=f"data_transformation.{to_state.value}",
                actor_id=result.provenance[-1].get("actor_id", "") if result.provenance else "",
                intent_id=result.request_id,
                object_ref=make_object_ref("instrument", "data_transformation"),
                authority_ref=f"ai://spec/{result.spec_id}",
                evidence={
                    "from_state": from_state.value,
                    "to_state": to_state.value,
                    "reason": reason,
                },
                metadata={
                    "request_id": result.request_id,
                    "spec_id": result.spec_id,
                },
            )

    def _add_provenance(self, result: DataTransformationResult, entry: Dict[str, Any]) -> None:
        result.provenance.append(entry)

    # ------------------------------------------------------------------
    # Main transform method
    # ------------------------------------------------------------------

    def transform(self, request: DataTransformationRequest) -> DataTransformationResult:
        """
        Execute a data transformation.

        Steps:
        1. Validate input schema.
        2. Execute transformation.
        3. Validate output schema.
        4. Compute reverse spec.
        5. Optionally write output to file (with capability check).
        6. Record provenance and events.
        """
        result = DataTransformationResult(
            request_id=request.request_id,
            spec_id=request.spec.spec_id,
            state=TransformationState.CREATED,
        )

        self._add_provenance(result, {
            "actor_id": request.actor_id,
            "intent_id": request.intent_id,
            "spec_id": request.spec.spec_id,
            "timestamp": _now_iso(),
        })

        # Transition to schema checking
        self._transition(result, TransformationState.SCHEMA_CHECKING, "Starting schema check")

        # Validate input
        try:
            self._validate_schema(request.spec.input_schema, request.input_data.data)
        except SchemaValidationError as e:
            self._transition(result, TransformationState.FAILED, f"Input schema validation failed: {e}")
            result.error = f"Input schema validation failed: {e}"
            return result

        # Transition to executing
        self._transition(result, TransformationState.EXECUTING, "Executing transformation")

        # Look up transformation
        try:
            tx = self.get_transformation(request.spec.operation)
        except TransformationError as e:
            self._transition(result, TransformationState.FAILED, str(e))
            result.error = str(e)
            return result

        # Apply transformation
        try:
            output_data = tx.apply(request.input_data.data, request.spec.params)
        except Exception as e:
            self._transition(result, TransformationState.FAILED, f"Transformation execution error: {e}")
            result.error = f"Transformation failed: {e}"
            return result

        # Transition to validating output
        self._transition(result, TransformationState.VALIDATING_OUTPUT, "Validating output schema")

        # Validate output
        try:
            self._validate_schema(request.spec.output_schema, output_data)
        except SchemaValidationError as e:
            self._transition(result, TransformationState.FAILED, f"Output schema validation failed: {e}")
            result.error = f"Output schema validation failed: {e}"
            return result

        # Compute reverse spec
        reverse_spec = None
        if request.spec.reverse_operation is not None:
            reverse_spec = {
                "operation": request.spec.reverse_operation,
                "params": request.spec.reverse_params or {},
            }
        else:
            # Try to infer from the transformation's invert method
            try:
                rev_name, rev_params = tx.invert()
                reverse_spec = {
                    "operation": rev_name,
                    "params": rev_params,
                }
            except Exception as e:
                # If no reverse possible, we might still succeed but note missing reverse
                pass

        result.reverse_spec = reverse_spec
        result.output_data = LabeledData(
            data=output_data,
            label=request.input_data.label,  # preserve label (can be altered later)
            metadata={"transformed": True},
        )

        # Handle file write if requested
        if request.target_path is not None:
            if self._gateway is None:
                self._transition(result, TransformationState.FAILED, "Side effect gateway not available for file write")
                result.error = "Missing side effect gateway"
                return result

            gateway_request = SideEffectRequest(
                kind="filesystem",
                action="write",
                params={"path": request.target_path, "content": json.dumps(output_data)},
                grant_id=request.grant_id,
                intent_id=request.intent_id,
                actor_id=request.actor_id,
            )
            try:
                gateway_result = self._gateway.execute(gateway_request)
                if not gateway_result.success:
                    self._transition(result, TransformationState.FAILED, f"File write denied: {gateway_result.error}")
                    result.error = f"File write denied: {gateway_result.error}"
                    return result
            except Exception as e:
                self._transition(result, TransformationState.FAILED, f"File write failed: {e}")
                result.error = f"File write failed: {e}"
                return result

        # Transition to completed
        self._transition(result, TransformationState.COMPLETED, "Transformation completed successfully")
        result.completed_at = _now_iso()
        return result

    def _transition(
        self,
        result: DataTransformationResult,
        to_state: TransformationState,
        reason: str = "",
    ) -> None:
        from_state = result.state
        if to_state not in _VALID_TRANSITIONS.get(from_state, ()):
            raise InvalidStateTransitionError(
                f"Cannot transition from {from_state.value} to {to_state.value}"
            )
        result.state = to_state
        self._record_event(result, from_state, to_state, reason)

    # ------------------------------------------------------------------
    # Revert a completed transformation
    # ------------------------------------------------------------------

    def revert(self, result: DataTransformationResult) -> LabeledData:
        """
        Revert a previously completed transformation using its reverse spec.

        Returns the original input data (as LabeledData).
        """
        if result.state != TransformationState.COMPLETED:
            raise TransformationError(f"Cannot revert transformation in state {result.state.value}")

        if result.reverse_spec is None:
            raise ReversibilityError("No reverse spec available for this transformation")

        rev_operation = result.reverse_spec["operation"]
        rev_params = result.reverse_spec["params"]

        tx = self.get_transformation(rev_operation)
        try:
            original_data = tx.apply(result.output_data.data, rev_params)
        except Exception as e:
            raise TransformationError(f"Reversal failed: {e}") from e

        # Transition to reverted (record event)
        from_state = result.state
        result.state = TransformationState.REVERTED
        self._record_event(result, from_state, TransformationState.REVERTED, "Reverted successfully")

        return LabeledData(
            data=original_data,
            label=result.output_data.label,  # label might need re-evaluation
            metadata={"reverted": True},
        )

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def result_to_dict(self, result: DataTransformationResult) -> Dict[str, Any]:
        """Serialize a transformation result to a JSON-compatible dict."""
        return {
            "request_id": result.request_id,
            "spec_id": result.spec_id,
            "output_data": result.output_data.to_dict() if result.output_data else None,
            "provenance": result.provenance,
            "reverse_spec": result.reverse_spec,
            "state": result.state.value,
            "error": result.error,
            "created_at": result.created_at,
            "completed_at": result.completed_at,
        }

    def result_from_dict(self, data: Dict[str, Any]) -> DataTransformationResult:
        """Deserialize a transformation result from a dict."""
        return DataTransformationResult(
            request_id=data["request_id"],
            spec_id=data["spec_id"],
            output_data=LabeledData.from_dict(data["output_data"]) if data.get("output_data") else None,
            provenance=data.get("provenance", []),
            reverse_spec=data.get("reverse_spec"),
            state=TransformationState(data["state"]),
            error=data.get("error"),
            created_at=data.get("created_at", ""),
            completed_at=data.get("completed_at", ""),
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def registry(self) -> InstrumentRegistry:
        return self._registry

    @property
    def gateway(self) -> Optional[SideEffectGateway]:
        return self._gateway

    @property
    def ledger(self) -> Optional[CausalLedger]:
        return self._ledger
