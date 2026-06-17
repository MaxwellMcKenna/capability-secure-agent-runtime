"""
Reference instrument pack: safe sample instruments with manifests, tests, and proofs.

This module provides a curated set of reference instruments that third parties
can use to verify interoperability with the AI-native substrate. Each instrument
includes a manifest, a runnable implementation, and a verifier that can be
registered with the VerifierMesh.

Instruments in this pack:
- echo: Echoes input back as output (stateless, no side effects)
- reverse: Reverses a string input (stateless, no side effects)
- count_tokens: Counts tokens in a string (stateless, no side effects)
- validate_json: Validates JSON string against a schema (stateless, no side effects)
- noop: No-operation instrument (always succeeds, no side effects)
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierSpec, VerifierMesh
from agent_environment_lab.ai_native.proof_model import Proof, ProofState, create_proof, Evidence, VerifierResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REFERENCE_INSTRUMENT_PACK_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReferenceInstrumentError(Exception):
    """Base exception for reference instrument errors."""
    pass


class InstrumentExecutionError(ReferenceInstrumentError):
    """Raised when an instrument execution fails."""
    pass


class InstrumentVerificationError(ReferenceInstrumentError):
    """Raised when an instrument verification fails."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ReferenceInstrument:
    """A reference instrument with manifest, implementation, and verifier."""
    manifest: InstrumentManifest
    implementation: Callable[..., Any]
    verifier_spec: VerifierSpec
    verifier_fn: Callable[..., bool]


@dataclass
class InstrumentExecutionResult:
    """Result of executing a reference instrument."""
    success: bool
    output: Any
    error: str = ""
    proof: Optional[Proof] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_input(data: Any, schema: Dict[str, Any]) -> None:
    """Validate input data against a JSON schema (simple validation)."""
    if not schema:
        return
    required = schema.get("required", [])
    properties = schema.get("properties", {})
    if isinstance(data, dict):
        for field in required:
            if field not in data:
                raise InstrumentExecutionError(f"Missing required field: {field}")
        for key, value in data.items():
            if key in properties:
                prop_schema = properties[key]
                prop_type = prop_schema.get("type", "")
                if prop_type == "string" and not isinstance(value, str):
                    raise InstrumentExecutionError(f"Field '{key}' must be a string")
                elif prop_type == "integer" and not isinstance(value, int):
                    raise InstrumentExecutionError(f"Field '{key}' must be an integer")
                elif prop_type == "number" and not isinstance(value, (int, float)):
                    raise InstrumentExecutionError(f"Field '{key}' must be a number")
                elif prop_type == "boolean" and not isinstance(value, bool):
                    raise InstrumentExecutionError(f"Field '{key}' must be a boolean")
                elif prop_type == "array" and not isinstance(value, list):
                    raise InstrumentExecutionError(f"Field '{key}' must be an array")
                elif prop_type == "object" and not isinstance(value, dict):
                    raise InstrumentExecutionError(f"Field '{key}' must be an object")


def _validate_output(data: Any, schema: Dict[str, Any]) -> None:
    """Validate output data against a JSON schema (simple validation)."""
    if not schema:
        return
    required = schema.get("required", [])
    properties = schema.get("properties", {})
    if isinstance(data, dict):
        for field in required:
            if field not in data:
                raise InstrumentExecutionError(f"Missing required output field: {field}")
        for key, value in data.items():
            if key in properties:
                prop_schema = properties[key]
                prop_type = prop_schema.get("type", "")
                if prop_type == "string" and not isinstance(value, str):
                    raise InstrumentExecutionError(f"Output field '{key}' must be a string")
                elif prop_type == "integer" and not isinstance(value, int):
                    raise InstrumentExecutionError(f"Output field '{key}' must be an integer")


# ---------------------------------------------------------------------------
# Instrument implementations
# ---------------------------------------------------------------------------


def _echo_impl(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Echo instrument: returns the input as output."""
    _validate_input(input_data, {
        "type": "object",
        "properties": {
            "message": {"type": "string"},
        },
        "required": ["message"],
    })
    message = input_data.get("message", "")
    return {"echo": message, "length": len(message)}


def _reverse_impl(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Reverse instrument: reverses a string."""
    _validate_input(input_data, {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
        },
        "required": ["text"],
    })
    text = input_data.get("text", "")
    reversed_text = text[::-1]
    return {"original": text, "reversed": reversed_text, "length": len(text)}


def _count_tokens_impl(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Count tokens instrument: counts words as tokens."""
    _validate_input(input_data, {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
        },
        "required": ["text"],
    })
    text = input_data.get("text", "")
    # Simple tokenization: split on whitespace
    tokens = text.split()
    return {"text": text, "token_count": len(tokens), "char_count": len(text)}


def _validate_json_impl(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate JSON instrument: validates a JSON string against a schema."""
    _validate_input(input_data, {
        "type": "object",
        "properties": {
            "json_string": {"type": "string"},
            "schema": {"type": "object"},
        },
        "required": ["json_string", "schema"],
    })
    json_string = input_data.get("json_string", "")
    schema = input_data.get("schema", {})

    try:
        parsed = json.loads(json_string)
    except json.JSONDecodeError as e:
        return {"valid": False, "error": f"Invalid JSON: {e}", "json_string": json_string}

    # Simple schema validation
    errors: List[str] = []
    if "required" in schema:
        for field in schema["required"]:
            if field not in parsed:
                errors.append(f"Missing required field: {field}")

    if "properties" in schema:
        for key, value in parsed.items():
            if key in schema["properties"]:
                prop_schema = schema["properties"][key]
                prop_type = prop_schema.get("type", "")
                if prop_type == "string" and not isinstance(value, str):
                    errors.append(f"Field '{key}' must be a string")
                elif prop_type == "integer" and not isinstance(value, int):
                    errors.append(f"Field '{key}' must be an integer")
                elif prop_type == "number" and not isinstance(value, (int, float)):
                    errors.append(f"Field '{key}' must be a number")
                elif prop_type == "boolean" and not isinstance(value, bool):
                    errors.append(f"Field '{key}' must be a boolean")
                elif prop_type == "array" and not isinstance(value, list):
                    errors.append(f"Field '{key}' must be an array")
                elif prop_type == "object" and not isinstance(value, dict):
                    errors.append(f"Field '{key}' must be an object")

    if errors:
        return {"valid": False, "error": "; ".join(errors), "json_string": json_string}

    return {"valid": True, "error": "", "json_string": json_string}


def _noop_impl(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Noop instrument: does nothing, always succeeds."""
    return {"status": "ok", "message": "noop completed successfully"}


# ---------------------------------------------------------------------------
# Verifier functions
# ---------------------------------------------------------------------------


def _echo_verifier(input_data: Optional[str] = None) -> bool:
    """Verify echo instrument: check that output matches input."""
    if input_data is None:
        return False
    try:
        data = json.loads(input_data)
    except (json.JSONDecodeError, TypeError):
        return False
    message = data.get("message", "")
    result = _echo_impl({"message": message})
    return result.get("echo") == message and result.get("length") == len(message)


def _reverse_verifier(input_data: Optional[str] = None) -> bool:
    """Verify reverse instrument: check that reversed string is correct."""
    if input_data is None:
        return False
    try:
        data = json.loads(input_data)
    except (json.JSONDecodeError, TypeError):
        return False
    text = data.get("text", "")
    result = _reverse_impl({"text": text})
    return result.get("reversed") == text[::-1]


def _count_tokens_verifier(input_data: Optional[str] = None) -> bool:
    """Verify count_tokens instrument: check token count."""
    if input_data is None:
        return False
    try:
        data = json.loads(input_data)
    except (json.JSONDecodeError, TypeError):
        return False
    text = data.get("text", "")
    result = _count_tokens_impl({"text": text})
    expected_tokens = len(text.split())
    return result.get("token_count") == expected_tokens


def _validate_json_verifier(input_data: Optional[str] = None) -> bool:
    """Verify validate_json instrument: check that valid JSON passes."""
    if input_data is None:
        return False
    try:
        data = json.loads(input_data)
    except (json.JSONDecodeError, TypeError):
        return False
    json_string = data.get("json_string", "")
    schema = data.get("schema", {})
    result = _validate_json_impl({"json_string": json_string, "schema": schema})
    # Verifier passes if the instrument's result matches expected validity
    try:
        parsed = json.loads(json_string)
        expected_valid = True
        if "required" in schema:
            for field in schema["required"]:
                if field not in parsed:
                    expected_valid = False
                    break
        if expected_valid and "properties" in schema:
            for key, value in parsed.items():
                if key in schema["properties"]:
                    prop_schema = schema["properties"][key]
                    prop_type = prop_schema.get("type", "")
                    if prop_type == "string" and not isinstance(value, str):
                        expected_valid = False
                        break
                    elif prop_type == "integer" and not isinstance(value, int):
                        expected_valid = False
                        break
                    elif prop_type == "number" and not isinstance(value, (int, float)):
                        expected_valid = False
                        break
                    elif prop_type == "boolean" and not isinstance(value, bool):
                        expected_valid = False
                        break
                    elif prop_type == "array" and not isinstance(value, list):
                        expected_valid = False
                        break
                    elif prop_type == "object" and not isinstance(value, dict):
                        expected_valid = False
                        break
        return result.get("valid") == expected_valid
    except json.JSONDecodeError:
        return result.get("valid") is False


def _noop_verifier(input_data: Optional[str] = None) -> bool:
    """Verify noop instrument: always passes."""
    return True


# ---------------------------------------------------------------------------
# Reference instrument definitions
# ---------------------------------------------------------------------------

_REFERENCE_INSTRUMENTS: List[ReferenceInstrument] = []


def _build_echo_instrument() -> ReferenceInstrument:
    manifest = InstrumentManifest(
        instrument_id="ref-instrument-echo-001",
        name="echo",
        version="1.0.0",
        description="Echoes input message back as output. Stateless, no side effects.",
        input_schema={
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "The message to echo"},
            },
            "required": ["message"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "echo": {"type": "string", "description": "The echoed message"},
                "length": {"type": "integer", "description": "Length of the message"},
            },
            "required": ["echo", "length"],
        },
        required_capabilities=(),
        verifier="ref-verifier-echo-001",
        cost_model="fixed:0.001",
        risk="low",
        provenance="reference-instrument-pack",
    )
    verifier_spec = VerifierSpec(
        verifier_id="ref-verifier-echo-001",
        name="echo-verifier",
        verifier_type="python_callable_name",
        callable_name="echo_verifier",
        check_data="",
    )
    return ReferenceInstrument(
        manifest=manifest,
        implementation=_echo_impl,
        verifier_spec=verifier_spec,
        verifier_fn=_echo_verifier,
    )


def _build_reverse_instrument() -> ReferenceInstrument:
    manifest = InstrumentManifest(
        instrument_id="ref-instrument-reverse-001",
        name="reverse",
        version="1.0.0",
        description="Reverses a string input. Stateless, no side effects.",
        input_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The text to reverse"},
            },
            "required": ["text"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "original": {"type": "string", "description": "The original text"},
                "reversed": {"type": "string", "description": "The reversed text"},
                "length": {"type": "integer", "description": "Length of the text"},
            },
            "required": ["original", "reversed", "length"],
        },
        required_capabilities=(),
        verifier="ref-verifier-reverse-001",
        cost_model="fixed:0.001",
        risk="low",
        provenance="reference-instrument-pack",
    )
    verifier_spec = VerifierSpec(
        verifier_id="ref-verifier-reverse-001",
        name="reverse-verifier",
        verifier_type="python_callable_name",
        callable_name="reverse_verifier",
        check_data="",
    )
    return ReferenceInstrument(
        manifest=manifest,
        implementation=_reverse_impl,
        verifier_spec=verifier_spec,
        verifier_fn=_reverse_verifier,
    )


def _build_count_tokens_instrument() -> ReferenceInstrument:
    manifest = InstrumentManifest(
        instrument_id="ref-instrument-count-tokens-001",
        name="count_tokens",
        version="1.0.0",
        description="Counts tokens (words) in a string. Stateless, no side effects.",
        input_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The text to count tokens in"},
            },
            "required": ["text"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The original text"},
                "token_count": {"type": "integer", "description": "Number of tokens"},
                "char_count": {"type": "integer", "description": "Number of characters"},
            },
            "required": ["text", "token_count", "char_count"],
        },
        required_capabilities=(),
        verifier="ref-verifier-count-tokens-001",
        cost_model="fixed:0.001",
        risk="low",
        provenance="reference-instrument-pack",
    )
    verifier_spec = VerifierSpec(
        verifier_id="ref-verifier-count-tokens-001",
        name="count-tokens-verifier",
        verifier_type="python_callable_name",
        callable_name="count_tokens_verifier",
        check_data="",
    )
    return ReferenceInstrument(
        manifest=manifest,
        implementation=_count_tokens_impl,
        verifier_spec=verifier_spec,
        verifier_fn=_count_tokens_verifier,
    )


def _build_validate_json_instrument() -> ReferenceInstrument:
    manifest = InstrumentManifest(
        instrument_id="ref-instrument-validate-json-001",
        name="validate_json",
        version="1.0.0",
        description="Validates a JSON string against a schema. Stateless, no side effects.",
        input_schema={
            "type": "object",
            "properties": {
                "json_string": {"type": "string", "description": "The JSON string to validate"},
                "schema": {"type": "object", "description": "The JSON schema to validate against"},
            },
            "required": ["json_string", "schema"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "valid": {"type": "boolean", "description": "Whether the JSON is valid"},
                "error": {"type": "string", "description": "Error message if invalid"},
                "json_string": {"type": "string", "description": "The original JSON string"},
            },
            "required": ["valid", "error", "json_string"],
        },
        required_capabilities=(),
        verifier="ref-verifier-validate-json-001",
        cost_model="fixed:0.002",
        risk="low",
        provenance="reference-instrument-pack",
    )
    verifier_spec = VerifierSpec(
        verifier_id="ref-verifier-validate-json-001",
        name="validate-json-verifier",
        verifier_type="python_callable_name",
        callable_name="validate_json_verifier",
        check_data="",
    )
    return ReferenceInstrument(
        manifest=manifest,
        implementation=_validate_json_impl,
        verifier_spec=verifier_spec,
        verifier_fn=_validate_json_verifier,
    )


def _build_noop_instrument() -> ReferenceInstrument:
    manifest = InstrumentManifest(
        instrument_id="ref-instrument-noop-001",
        name="noop",
        version="1.0.0",
        description="No-operation instrument. Always succeeds, no side effects.",
        input_schema={
            "type": "object",
            "properties": {},
            "required": [],
        },
        output_schema={
            "type": "object",
            "properties": {
                "status": {"type": "string", "description": "Status of the operation"},
                "message": {"type": "string", "description": "Result message"},
            },
            "required": ["status", "message"],
        },
        required_capabilities=(),
        verifier="ref-verifier-noop-001",
        cost_model="fixed:0.0005",
        risk="low",
        provenance="reference-instrument-pack",
    )
    verifier_spec = VerifierSpec(
        verifier_id="ref-verifier-noop-001",
        name="noop-verifier",
        verifier_type="python_callable_name",
        callable_name="noop_verifier",
        check_data="",
    )
    return ReferenceInstrument(
        manifest=manifest,
        implementation=_noop_impl,
        verifier_spec=verifier_spec,
        verifier_fn=_noop_verifier,
    )


# Build the list
_REFERENCE_INSTRUMENTS = [
    _build_echo_instrument(),
    _build_reverse_instrument(),
    _build_count_tokens_instrument(),
    _build_validate_json_instrument(),
    _build_noop_instrument(),
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_reference_instruments() -> List[ReferenceInstrument]:
    """Return the list of all reference instruments."""
    return list(_REFERENCE_INSTRUMENTS)


def get_reference_instrument(instrument_id: str) -> Optional[ReferenceInstrument]:
    """Get a reference instrument by its instrument_id."""
    for inst in _REFERENCE_INSTRUMENTS:
        if inst.manifest.instrument_id == instrument_id:
            return inst
    return None


def get_reference_manifests() -> List[InstrumentManifest]:
    """Return the manifests of all reference instruments."""
    return [inst.manifest for inst in _REFERENCE_INSTRUMENTS]


def get_reference_verifier_specs() -> List[VerifierSpec]:
    """Return the verifier specs of all reference instruments."""
    return [inst.verifier_spec for inst in _REFERENCE_INSTRUMENTS]


def register_reference_instruments(
    registry: InstrumentRegistry,
    verifier_mesh: VerifierMesh,
) -> List[str]:
    """
    Register all reference instruments and their verifiers.

    Args:
        registry: An InstrumentRegistry instance.
        verifier_mesh: A VerifierMesh instance with callable registry.

    Returns:
        A list of registered instrument IDs.

    Raises:
        ReferenceInstrumentError: If registration fails.
    """
    registered_ids: List[str] = []

    # Register verifier callables
    for inst in _REFERENCE_INSTRUMENTS:
        verifier_mesh._callable_registry[inst.verifier_spec.callable_name] = inst.verifier_fn

    # Register verifier specs
    for inst in _REFERENCE_INSTRUMENTS:
        try:
            verifier_mesh.register(inst.verifier_spec)
        except (ValueError, Exception) as e:
            raise ReferenceInstrumentError(
                f"Failed to register verifier '{inst.verifier_spec.verifier_id}': {e}"
            ) from e

    # Register instrument manifests
    for inst in _REFERENCE_INSTRUMENTS:
        try:
            registry.register(inst.manifest)
            registered_ids.append(inst.manifest.instrument_id)
        except (ValueError, Exception) as e:
            raise ReferenceInstrumentError(
                f"Failed to register instrument '{inst.manifest.instrument_id}': {e}"
            ) from e

    return registered_ids


def execute_reference_instrument(
    instrument_id: str,
    input_data: Dict[str, Any],
) -> InstrumentExecutionResult:
    """
    Execute a reference instrument by ID.

    Args:
        instrument_id: The instrument ID to execute.
        input_data: The input data for the instrument.

    Returns:
        An InstrumentExecutionResult with output and proof.

    Raises:
        ReferenceInstrumentError: If the instrument is not found.
    """
    inst = get_reference_instrument(instrument_id)
    if inst is None:
        raise ReferenceInstrumentError(f"Reference instrument '{instrument_id}' not found")

    # Create a proof for this execution
    proof = create_proof(
        claim=f"Execute reference instrument '{instrument_id}'",
        scope_kind="verification",
        metadata={"instrument_id": instrument_id, "input": input_data},
    )

    try:
        proof.start_verification()
        output = inst.implementation(input_data)
        proof.mark_passed()

        # Add verifier result
        verifier_input = json.dumps(input_data)
        verifier_passed = inst.verifier_fn(verifier_input)
        vr = VerifierResult(
            verifier_id=inst.verifier_spec.verifier_id,
            passed=verifier_passed,
            confidence=1.0 if verifier_passed else 0.0,
            details={"instrument_id": instrument_id, "output": output},
        )
        proof.add_verifier_result(vr)

        return InstrumentExecutionResult(
            success=True,
            output=output,
            proof=proof,
        )
    except InstrumentExecutionError as e:
        proof.mark_failed()
        return InstrumentExecutionResult(
            success=False,
            output=None,
            error=str(e),
            proof=proof,
        )
    except Exception as e:
        proof.mark_failed()
        return InstrumentExecutionResult(
            success=False,
            output=None,
            error=f"Unexpected error: {e}",
            proof=proof,
        )


def verify_reference_instrument(
    instrument_id: str,
    input_data: Dict[str, Any],
) -> bool:
    """
    Verify a reference instrument's output for given input.

    Args:
        instrument_id: The instrument ID to verify.
        input_data: The input data used for execution.

    Returns:
        True if the verifier passes, False otherwise.
    """
    inst = get_reference_instrument(instrument_id)
    if inst is None:
        return False
    try:
        verifier_input = json.dumps(input_data)
        return inst.verifier_fn(verifier_input)
    except Exception:
        return False


def list_reference_instrument_ids() -> List[str]:
    """Return the list of all reference instrument IDs."""
    return [inst.manifest.instrument_id for inst in _REFERENCE_INSTRUMENTS]


def get_reference_instrument_pack_version() -> str:
    """Return the version of the reference instrument pack."""
    return REFERENCE_INSTRUMENT_PACK_VERSION


# ---------------------------------------------------------------------------
# Convenience: build a complete registry + verifier mesh with all references
# ---------------------------------------------------------------------------


def build_reference_pack(
    registry: Optional[InstrumentRegistry] = None,
    verifier_mesh: Optional[VerifierMesh] = None,
) -> Tuple[InstrumentRegistry, VerifierMesh, List[str]]:
    """
    Build a complete reference pack with registry and verifier mesh.

    If registry or verifier_mesh are not provided, new ones are created
    with in-memory databases.

    Args:
        registry: Optional existing InstrumentRegistry.
        verifier_mesh: Optional existing VerifierMesh.

    Returns:
        A tuple of (registry, verifier_mesh, registered_ids).
    """
    if registry is None:
        registry = InstrumentRegistry(":memory:")
    if verifier_mesh is None:
        verifier_mesh = VerifierMesh(":memory:")

    registered_ids = register_reference_instruments(registry, verifier_mesh)
    return registry, verifier_mesh, registered_ids
