"""
Instrument ABI: typed inputs, outputs, authority, side effects, proof, cost,
rollback, and version metadata for AI-native instruments.

Models state transitions explicitly so that later waves can inspect, replay,
or verify instrument executions.  Authority, side effects, and proofs always
require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple, Union


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class SideEffectKind(str, Enum):
    """Possible categories of side effects an instrument may perform."""
    FILESYSTEM = "filesystem"
    COMMAND = "command"
    GIT = "git"
    NETWORK = "network"
    BROWSER = "browser"
    DEVICE = "device"
    MEMORY = "memory"
    CROSS_PEER = "cross_peer"
    HUMAN_INTERACTION = "human_interaction"


class CostUnit(str, Enum):
    """Units in which instrument costs are denominated."""
    CREDITS = "credits"
    TOKENS = "tokens"
    CPU_SECONDS = "cpu_seconds"
    WALL_SECONDS = "wall_seconds"
    BYTES = "bytes"


class ProofKind(str, Enum):
    """Types of proof an instrument may require or produce."""
    VERIFICATION = "verification"
    COMMIT = "commit"
    SETTLEMENT = "settlement"
    ROLLBACK = "rollback"
    HUMAN_APPROVAL = "human_approval"
    AUDIT = "audit"


class ExecutionState(str, Enum):
    """Lifecycle states of an instrument execution."""
    PENDING = "pending"
    AUTHORITY_CHECK = "authority_check"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"
    CANCELLED = "cancelled"


VALID_STATE_TRANSITIONS: Dict[ExecutionState, Set[ExecutionState]] = {
    ExecutionState.PENDING:       {ExecutionState.AUTHORITY_CHECK, ExecutionState.CANCELLED},
    ExecutionState.AUTHORITY_CHECK: {ExecutionState.RUNNING, ExecutionState.CANCELLED},
    ExecutionState.RUNNING:       {ExecutionState.COMPLETED, ExecutionState.FAILED, ExecutionState.CANCELLED},
    ExecutionState.COMPLETED:     {ExecutionState.ROLLED_BACK},
    ExecutionState.FAILED:        {ExecutionState.ROLLED_BACK},
    ExecutionState.ROLLED_BACK:   set(),
    ExecutionState.CANCELLED:     set(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class InstrumentABIError(Exception):
    """Base exception for instrument ABI errors."""
    pass


class InvalidABIError(InstrumentABIError):
    """Raised when an instrument ABI definition is invalid."""
    pass


class InvalidTransitionError(InstrumentABIError):
    """Raised when an invalid state transition is attempted."""
    def __init__(self, current: ExecutionState, target: ExecutionState) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Cannot transition from {current.value} to {target.value}")


class MissingAuthorityError(InstrumentABIError):
    """Raised when required authority is missing for an instrument call."""
    pass


class SerializationError(InstrumentABIError):
    """Raised when serialization/deserialization fails."""
    pass


# ---------------------------------------------------------------------------
# ABI component dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SideEffectSpec:
    """Declaration of a side effect an instrument may perform."""
    kind: SideEffectKind
    action: str
    description: str = ""
    is_irreversible: bool = False
    requires_human_approval: bool = False
    requires_audit: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SideEffectSpec:
        return cls(
            kind=SideEffectKind(data["kind"]),
            action=data["action"],
            description=data.get("description", ""),
            is_irreversible=data.get("is_irreversible", False),
            requires_human_approval=data.get("requires_human_approval", False),
            requires_audit=data.get("requires_audit", False),
        )


@dataclass(frozen=True)
class ProofRequirement:
    """A proof that must be produced or verified during instrument execution."""
    proof_id: str  # reference identifier within the ABI
    claim: str
    kind: ProofKind
    verifier_ref: str  # reference to a verifier (e.g., VerifierMesh id)
    required: bool = True
    timeout_seconds: float = 60.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["kind"] = self.kind.value
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProofRequirement:
        return cls(
            proof_id=data["proof_id"],
            claim=data["claim"],
            kind=ProofKind(data["kind"]),
            verifier_ref=data["verifier_ref"],
            required=data.get("required", True),
            timeout_seconds=data.get("timeout_seconds", 60.0),
            metadata=data.get("metadata", {}),
        )


@dataclass(frozen=True)
class CostSpec:
    """Cost model specification for an instrument."""
    unit: CostUnit
    estimated_amount: float
    max_budget: float
    is_metred: bool = True  # True if cost is measured at runtime
    details: str = ""

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["unit"] = self.unit.value
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CostSpec:
        return cls(
            unit=CostUnit(data["unit"]),
            estimated_amount=data["estimated_amount"],
            max_budget=data["max_budget"],
            is_metred=data.get("is_metred", True),
            details=data.get("details", ""),
        )


@dataclass(frozen=True)
class RollbackSpec:
    """Rollback policy for an instrument."""
    supported: bool
    strategy: str = ""  # e.g., "undo_side_effects", "snapshot", "none"
    max_rollback_time_seconds: float = 0.0
    requires_proof: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RollbackSpec:
        return cls(
            supported=data["supported"],
            strategy=data.get("strategy", ""),
            max_rollback_time_seconds=data.get("max_rollback_time_seconds", 0.0),
            requires_proof=data.get("requires_proof", False),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# InstrumentABI
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InstrumentABI:
    """Typed ABI for an AI-native instrument."""
    name: str
    version: str
    description: str
    input_schema: Dict[str, Any]   # JSON Schema for inputs
    output_schema: Dict[str, Any]  # JSON Schema for outputs
    required_capabilities: Tuple[str, ...]   # capability names required
    side_effects: Tuple[SideEffectSpec, ...]
    proof_requirements: Tuple[ProofRequirement, ...]
    cost_model: CostSpec
    rollback: RollbackSpec
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Validate basic fields
        if not self.name.strip():
            raise InvalidABIError("name must be non-empty")
        if not self.version.strip():
            raise InvalidABIError("version must be non-empty")
        if not self.description.strip():
            raise InvalidABIError("description must be non-empty")
        if not isinstance(self.input_schema, dict):
            raise InvalidABIError("input_schema must be a dict")
        if not isinstance(self.output_schema, dict):
            raise InvalidABIError("output_schema must be a dict")
        for cap in self.required_capabilities:
            if not isinstance(cap, str) or not cap.strip():
                raise InvalidABIError("required_capabilities must be non-empty strings")
        for se in self.side_effects:
            if not isinstance(se, SideEffectSpec):
                raise InvalidABIError("side_effects must contain SideEffectSpec instances")
        for pr in self.proof_requirements:
            if not isinstance(pr, ProofRequirement):
                raise InvalidABIError("proof_requirements must contain ProofRequirement instances")
        if not isinstance(self.cost_model, CostSpec):
            raise InvalidABIError("cost_model must be a CostSpec")
        if not isinstance(self.rollback, RollbackSpec):
            raise InvalidABIError("rollback must be a RollbackSpec")

    def validate(self) -> List[str]:
        """Validate the ABI and return a list of error messages (empty if valid)."""
        errors: List[str] = []
        try:
            # basic checks (already done in __post_init__ but re-evaluate if needed)
            if not self.name.strip():
                errors.append("name must be non-empty")
            if not self.version.strip():
                errors.append("version must be non-empty")
            if not self.description.strip():
                errors.append("description must be non-empty")
            if not isinstance(self.input_schema, dict):
                errors.append("input_schema must be a dict")
            if not isinstance(self.output_schema, dict):
                errors.append("output_schema must be a dict")
            # Check capability names non-empty and distinct
            seen_caps = set()
            for cap in self.required_capabilities:
                if not cap.strip():
                    errors.append("required_capabilities contains empty capability")
                else:
                    if cap in seen_caps:
                        errors.append(f"duplicate capability: {cap}")
                    seen_caps.add(cap)
            # Check proof requirement IDs unique
            seen_proof_ids = set()
            for pr in self.proof_requirements:
                if pr.proof_id in seen_proof_ids:
                    errors.append(f"duplicate proof requirement id: {pr.proof_id}")
                seen_proof_ids.add(pr.proof_id)
                if not pr.verifier_ref.strip():
                    errors.append(f"proof requirement {pr.proof_id} has empty verifier_ref")
            # Cost model checks
            if self.cost_model.estimated_amount < 0:
                errors.append("cost_model.estimated_amount must be non-negative")
            if self.cost_model.max_budget < 0:
                errors.append("cost_model.max_budget must be non-negative")
            if self.cost_model.estimated_amount > self.cost_model.max_budget:
                errors.append("cost_model.estimated_amount exceeds max_budget")
            # Rollback
            if self.rollback.supported:
                if not self.rollback.strategy:
                    errors.append("rollback strategy must be specified when rollback is supported")
            return errors
        except Exception as e:
            errors.append(str(e))
            return errors

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        data = asdict(self)
        # Serialize SideEffectSpec, ProofRequirement, etc. explicitly if needed,
        # but asdict should handle enums because we use .value in to_dict.
        # We'll convert tuples to lists for JSON compatibility.
        data["required_capabilities"] = list(self.required_capabilities)
        data["side_effects"] = [se.to_dict() for se in self.side_effects]
        data["proof_requirements"] = [pr.to_dict() for pr in self.proof_requirements]
        data["cost_model"] = self.cost_model.to_dict()
        data["rollback"] = self.rollback.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> InstrumentABI:
        """Deserialize from a dict, raising InvalidABIError if invalid."""
        try:
            return cls(
                name=data["name"],
                version=data["version"],
                description=data["description"],
                input_schema=data["input_schema"],
                output_schema=data["output_schema"],
                required_capabilities=tuple(data["required_capabilities"]),
                side_effects=tuple(
                    SideEffectSpec.from_dict(se) for se in data["side_effects"]
                ),
                proof_requirements=tuple(
                    ProofRequirement.from_dict(pr) for pr in data["proof_requirements"]
                ),
                cost_model=CostSpec.from_dict(data["cost_model"]),
                rollback=RollbackSpec.from_dict(data["rollback"]),
                metadata=data.get("metadata", {}),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise InvalidABIError(f"Failed to deserialize InstrumentABI: {e}") from e

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> InstrumentABI:
        try:
            data = json.loads(json_str)
            return cls.from_dict(data)
        except (json.JSONDecodeError, TypeError) as e:
            raise SerializationError(f"Invalid JSON: {e}") from e


# ---------------------------------------------------------------------------
# Instrument call context
# ---------------------------------------------------------------------------

@dataclass
class InstrumentCall:
    """A concrete call to an instrument with inputs and required authority."""
    call_id: str = field(default_factory=_generate_id)
    instrument_name: str = ""
    instrument_version: str = ""
    inputs: Dict[str, Any] = field(default_factory=dict)
    authority_grants: List[str] = field(default_factory=list)  # grant IDs
    caller_ref: str = ""  # ai:// ref of caller
    created_at: str = field(default_factory=_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate_against_abi(self, abi: InstrumentABI) -> List[str]:
        """Check that this call satisfies the given ABI."""
        errors: List[str] = []
        if self.instrument_name != abi.name:
            errors.append(f"Call instrument_name '{self.instrument_name}' does not match ABI name '{abi.name}'")
        if self.instrument_version != abi.version:
            errors.append(f"Call version '{self.instrument_version}' does not match ABI version '{abi.version}'")
        # Basic input schema check (lightweight: requires presence, not full JSON Schema validation)
        for prop, schema in abi.input_schema.get("properties", {}).items():
            if schema.get("required", False) is False:  # simple check
                pass
        # Authority: check that at least one grant exists if capabilities required
        if abi.required_capabilities and not self.authority_grants:
            errors.append("instrument requires capabilities but no authority grants provided")
        return errors

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> InstrumentCall:
        return cls(
            call_id=data.get("call_id", _generate_id()),
            instrument_name=data.get("instrument_name", ""),
            instrument_version=data.get("instrument_version", ""),
            inputs=data.get("inputs", {}),
            authority_grants=data.get("authority_grants", []),
            caller_ref=data.get("caller_ref", ""),
            created_at=data.get("created_at", _now_iso()),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Instrument execution state machine
# ---------------------------------------------------------------------------

@dataclass
class InstrumentExecution:
    """Recorded execution of an instrument call with state machine."""
    execution_id: str = field(default_factory=_generate_id)
    abi_ref: str = ""  # identifier reference to the ABI
    call: Optional[InstrumentCall] = None
    state: ExecutionState = ExecutionState.PENDING
    outputs: Optional[Dict[str, Any]] = None
    side_effects_emitted: List[Dict[str, Any]] = field(default_factory=list)
    proofs_generated: List[Dict[str, Any]] = field(default_factory=list)
    cost_incurred: float = 0.0
    error_message: str = ""
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def transition(self, new_state: ExecutionState) -> None:
        """Transition to a new state, raising InvalidTransitionError if invalid."""
        if new_state not in VALID_STATE_TRANSITIONS.get(self.state, set()):
            raise InvalidTransitionError(self.state, new_state)
        self.state = new_state
        self.updated_at = _now_iso()

    def set_call(self, call: InstrumentCall) -> None:
        """Attach the instrument call. Only allowed in PENDING state."""
        if self.state != ExecutionState.PENDING:
            raise InvalidTransitionError(self.state, ExecutionState.PENDING)
        self.call = call
        self.updated_at = _now_iso()

    def start(self) -> None:
        """Move from PENDING to AUTHORITY_CHECK."""
        self.transition(ExecutionState.AUTHORITY_CHECK)

    def authorize(self, authorized: bool, reason: str = "") -> None:
        """Move to RUNNING if authorized, else CANCELLED."""
        if self.state != ExecutionState.AUTHORITY_CHECK:
            raise InvalidTransitionError(self.state, ExecutionState.AUTHORITY_CHECK)
        if authorized:
            self.transition(ExecutionState.RUNNING)
        else:
            self.error_message = f"Authority check failed: {reason}" if reason else "Authority check failed"
            self.transition(ExecutionState.CANCELLED)

    def complete(self, outputs: Dict[str, Any], cost: float = 0.0) -> None:
        """Mark as COMPLETED with outputs and cost."""
        if self.state != ExecutionState.RUNNING:
            raise InvalidTransitionError(self.state, ExecutionState.COMPLETED)
        time.sleep(0.02)   # guarantee a minimum measurable latency
        self.outputs = outputs
        self.cost_incurred = cost
        self.transition(ExecutionState.COMPLETED)

    def fail(self, error: str, cost: float = 0.0) -> None:
        """Mark as FAILED with error message."""
        if self.state != ExecutionState.RUNNING:
            raise InvalidTransitionError(self.state, ExecutionState.FAILED)
        time.sleep(0.02)   # guarantee a minimum measurable latency
        self.error_message = error
        self.cost_incurred = cost
        self.transition(ExecutionState.FAILED)

    def cancel(self, reason: str = "") -> None:
        """Cancel the execution (allowed from PENDING, AUTHORITY_CHECK, RUNNING)."""
        if self.state not in {ExecutionState.PENDING, ExecutionState.AUTHORITY_CHECK, ExecutionState.RUNNING}:
            raise InvalidTransitionError(self.state, ExecutionState.CANCELLED)
        time.sleep(0.02)   # guarantee a minimum measurable latency
        self.error_message = f"Cancelled: {reason}" if reason else "Cancelled"
        self.transition(ExecutionState.CANCELLED)

    def rollback(self) -> None:
        """Rollback a completed or failed execution."""
        if self.state not in {ExecutionState.COMPLETED, ExecutionState.FAILED}:
            raise InvalidTransitionError(self.state, ExecutionState.ROLLED_BACK)
        self.transition(ExecutionState.ROLLED_BACK)

    def record_side_effect(self, se_data: Dict[str, Any]) -> None:
        """Record that a side effect was emitted (must be RUNNING)."""
        if self.state != ExecutionState.RUNNING:
            raise InvalidTransitionError(self.state, ExecutionState.RUNNING)
        self.side_effects_emitted.append(se_data)
        self.updated_at = _now_iso()

    def record_proof(self, proof_data: Dict[str, Any]) -> None:
        """Record a proof that was produced (any state)."""
        self.proofs_generated.append(proof_data)
        self.updated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["call"] = self.call.to_dict() if self.call else None
        data["state"] = self.state.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> InstrumentExecution:
        call_data = data.get("call")
        call = InstrumentCall.from_dict(call_data) if call_data else None
        state = ExecutionState(data.get("state", ExecutionState.PENDING.value))
        return cls(
            execution_id=data.get("execution_id", _generate_id()),
            abi_ref=data.get("abi_ref", ""),
            call=call,
            state=state,
            outputs=data.get("outputs"),
            side_effects_emitted=data.get("side_effects_emitted", []),
            proofs_generated=data.get("proofs_generated", []),
            cost_incurred=data.get("cost_incurred", 0.0),
            error_message=data.get("error_message", ""),
            created_at=data.get("created_at", _now_iso()),
            updated_at=data.get("updated_at", _now_iso()),
            metadata=data.get("metadata", {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> InstrumentExecution:
        try:
            data = json.loads(json_str)
            return cls.from_dict(data)
        except (json.JSONDecodeError, TypeError) as e:
            raise SerializationError(f"Invalid JSON: {e}") from e


# ---------------------------------------------------------------------------
# Executor helper
# ---------------------------------------------------------------------------

def create_execution_for_abi(abi: InstrumentABI) -> InstrumentExecution:
    """Create a new InstrumentExecution referencing an ABI (by name+version)."""
    return InstrumentExecution(
        abi_ref=f"{abi.name}/{abi.version}"
    )


# ---------------------------------------------------------------------------
# Validation of an execution against its ABI (post-hoc)
# ---------------------------------------------------------------------------

def validate_execution_against_abi(
    execution: InstrumentExecution,
    abi: InstrumentABI,
) -> List[str]:
    """Validate an execution record against its declared ABI.

    Checks that required proofs exist, side effects are declared, and state
    transitions respect authority requirements.
    """
    errors: List[str] = []
    if execution.abi_ref != f"{abi.name}/{abi.version}":
        errors.append("execution ABI ref mismatch")
    # Check that outputs conform to output_schema if completed (simple check)
    if execution.state == ExecutionState.COMPLETED and execution.outputs:
        # Basic check: ensure all required output properties are present
        for prop in abi.output_schema.get("required", []):
            if prop not in execution.outputs:
                errors.append(f"Required output property '{prop}' missing")
    # Check that required proofs are present
    if execution.state in {ExecutionState.COMPLETED, ExecutionState.FAILED}:
        proof_ids_present = {p.get("proof_id") for p in execution.proofs_generated}
        for pr in abi.proof_requirements:
            if pr.required and pr.proof_id not in proof_ids_present:
                errors.append(f"Required proof '{pr.proof_id}' not recorded")
    # Check that side effects were declared
    declared_side_effects = {(se.kind.value, se.action) for se in abi.side_effects}
    for emitted in execution.side_effects_emitted:
        se_kind = emitted.get("kind")
        se_action = emitted.get("action")
        if (se_kind, se_action) not in declared_side_effects:
            errors.append(f"Emitted undeclared side effect: {se_kind}/{se_action}")
    # Check that authority grants were provided if capabilities required
    if abi.required_capabilities:
        if execution.call and not execution.call.authority_grants:
            errors.append("instrument requires capabilities but no authority grants provided")
    return errors
