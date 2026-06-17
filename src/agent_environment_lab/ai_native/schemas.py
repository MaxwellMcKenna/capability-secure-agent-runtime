"""
Canonical object schemas for the AI-native computer 1.0 primitives.

This module defines the schema system for all 1.0 primitives:
principal, intent, capsule, capability, agent, instrument, contract, proof,
event, memory, constraint, resource, route, commit.

It provides schema definitions, validation, canonicalization, and
kind-based lookup.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Schema version
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SchemaError(Exception):
    """Base exception for schema-related errors."""

    pass


class UnknownKindError(SchemaError):
    """Raised when an unknown schema kind is referenced."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(f"Unknown schema kind: {kind!r}")


class ValidationError(SchemaError):
    """Raised when object validation fails."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        super().__init__(f"Validation error for kind {kind!r}: {message}")


class MissingFieldError(ValidationError):
    """Raised when a required field is missing."""

    def __init__(self, kind: str, field: str) -> None:
        self.field = field
        super().__init__(kind, f"Missing required field: {field!r}")


class FieldTypeError(ValidationError):
    """Raised when a field has an incorrect type."""

    def __init__(self, kind: str, field: str, expected: str, actual: str) -> None:
        self.field = field
        self.expected = expected
        self.actual = actual
        super().__init__(
            kind, f"Field {field!r}: expected {expected}, got {actual}"
        )


# ---------------------------------------------------------------------------
# Schema definition
# ---------------------------------------------------------------------------


class FieldSchema:
    """Describes a single field in an object schema."""

    def __init__(
        self,
        name: str,
        type_check: Callable[[Any], bool],
        type_name: str,
        required: bool = True,
        default: Any = None,
    ) -> None:
        self.name = name
        self.type_check = type_check
        self.type_name = type_name
        self.required = required
        self.default = default

    def validate(self, data: Dict[str, Any]) -> None:
        if self.name not in data:
            if self.required:
                raise MissingFieldError(self.name, self.name)
            return
        value = data[self.name]
        if not self.type_check(value):
            raise FieldTypeError(
                self.name,
                self.name,
                self.type_name,
                type(value).__name__,
            )

    def canonicalize(self, data: Dict[str, Any]) -> None:
        if self.name not in data:
            if self.required:
                raise MissingFieldError(self.name, self.name)
            if self.default is not None:
                data[self.name] = self.default


class ObjectSchema:
    """Describes the schema for a single object kind."""

    def __init__(
        self,
        kind: str,
        fields: List[FieldSchema],
        description: str = "",
    ) -> None:
        self.kind = kind
        self.fields = fields
        self.description = description

    def validate(self, data: Dict[str, Any]) -> None:
        for field in self.fields:
            field.validate(data)

    def canonicalize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(data)
        for field in self.fields:
            field.canonicalize(result)
        if "schema_version" not in result:
            result["schema_version"] = SCHEMA_VERSION
        if "kind" not in result:
            result["kind"] = self.kind
        return result


# ---------------------------------------------------------------------------
# Type check helpers
# ---------------------------------------------------------------------------


def _is_string(value: Any) -> bool:
    return isinstance(value, str)


def _is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def _is_optional_string(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _is_dict(value: Any) -> bool:
    return isinstance(value, dict)


def _is_list(value: Any) -> bool:
    return isinstance(value, list)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float))


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_optional_dict(value: Any) -> bool:
    return value is None or isinstance(value, dict)


def _is_optional_list(value: Any) -> bool:
    return value is None or isinstance(value, list)


def _is_optional_number(value: Any) -> bool:
    return value is None or isinstance(value, (int, float))


def _is_optional_bool(value: Any) -> bool:
    return value is None or isinstance(value, bool)


# ---------------------------------------------------------------------------
# Schema registry
# ---------------------------------------------------------------------------

_SCHEMAS: Dict[str, ObjectSchema] = {}


def _register(schema: ObjectSchema) -> None:
    _SCHEMAS[schema.kind] = schema


# ---------------------------------------------------------------------------
# Define all 1.0 primitive schemas
# ---------------------------------------------------------------------------

_register(ObjectSchema(
    kind="principal",
    description="An entity that can hold authority.",
    fields=[
        FieldSchema("principal_id", _is_nonempty_string, "str", required=True),
        FieldSchema("kind", _is_nonempty_string, "str", required=True),
        FieldSchema("public_identity", _is_dict, "dict", required=True),
        FieldSchema("trust_domain", _is_string, "str", required=True),
        FieldSchema("policy_refs", _is_list, "list", required=True),
        FieldSchema("revoked", _is_bool, "bool", required=True),
    ],
))

_register(ObjectSchema(
    kind="intent",
    description="A durable goal with owner, constraints, budget, priority, state.",
    fields=[
        FieldSchema("intent_id", _is_nonempty_string, "str", required=True),
        FieldSchema("owner", _is_nonempty_string, "str", required=True),
        FieldSchema("goal", _is_nonempty_string, "str", required=True),
        FieldSchema("state", _is_nonempty_string, "str", required=True),
        FieldSchema("priority", _is_number, "number", required=True),
        FieldSchema("constraints", _is_list, "list", required=True),
        FieldSchema("capsule_refs", _is_list, "list", required=True),
        FieldSchema("delegated_to", _is_optional_string, "Optional[str]", required=False),
    ],
))

_register(ObjectSchema(
    kind="capsule",
    description="A portable unit of work state.",
    fields=[
        FieldSchema("capsule_id", _is_nonempty_string, "str", required=True),
        FieldSchema("owner", _is_nonempty_string, "str", required=True),
        FieldSchema("artifacts", _is_dict, "dict", required=True),
        FieldSchema("provenance", _is_list, "list", required=True),
        FieldSchema("constraints", _is_list, "list", required=True),
        FieldSchema("export_policy", _is_dict, "dict", required=True),
    ],
))

_register(ObjectSchema(
    kind="capability",
    description="An unforgeable or cryptographically verifiable authority grant.",
    fields=[
        FieldSchema("capability_id", _is_nonempty_string, "str", required=True),
        FieldSchema("issuer", _is_nonempty_string, "str", required=True),
        FieldSchema("holder", _is_nonempty_string, "str", required=True),
        FieldSchema("target", _is_nonempty_string, "str", required=True),
        FieldSchema("action", _is_nonempty_string, "str", required=True),
        FieldSchema("caveats", _is_list, "list", required=True),
        FieldSchema("expires_at", _is_optional_string, "Optional[str]", required=False),
        FieldSchema("revoked", _is_bool, "bool", required=True),
    ],
))

_register(ObjectSchema(
    kind="agent",
    description="An executable reasoning and acting actor with identity, capabilities, memory access, instruments, budget, policy, reputation, and communication ports.",
    fields=[
        FieldSchema("agent_id", _is_nonempty_string, "str", required=True),
        FieldSchema("identity", _is_dict, "dict", required=True),
        FieldSchema("capabilities", _is_list, "list", required=True),
        FieldSchema("instruments", _is_list, "list", required=True),
        FieldSchema("budget", _is_dict, "dict", required=True),
        FieldSchema("policy_refs", _is_list, "list", required=True),
        FieldSchema("reputation", _is_number, "number", required=True),
        FieldSchema("ports", _is_dict, "dict", required=True),
    ],
))

_register(ObjectSchema(
    kind="instrument",
    description="A reusable executable power with manifest, schemas, required capabilities, cost model, risk model, verifier, provenance, versions, and published affordances.",
    fields=[
        FieldSchema("instrument_id", _is_nonempty_string, "str", required=True),
        FieldSchema("name", _is_nonempty_string, "str", required=True),
        FieldSchema("version", _is_nonempty_string, "str", required=True),
        FieldSchema("manifest", _is_dict, "dict", required=True),
        FieldSchema("required_capabilities", _is_list, "list", required=True),
        FieldSchema("cost_model", _is_dict, "dict", required=True),
        FieldSchema("risk_model", _is_dict, "dict", required=True),
        FieldSchema("verifier_refs", _is_list, "list", required=True),
    ],
))

_register(ObjectSchema(
    kind="contract",
    description="A state machine for work between principals.",
    fields=[
        FieldSchema("contract_id", _is_nonempty_string, "str", required=True),
        FieldSchema("requester", _is_nonempty_string, "str", required=True),
        FieldSchema("provider", _is_nonempty_string, "str", required=True),
        FieldSchema("task", _is_nonempty_string, "str", required=True),
        FieldSchema("price", _is_dict, "dict", required=True),
        FieldSchema("deadline", _is_string, "str", required=True),
        FieldSchema("state", _is_nonempty_string, "str", required=True),
        FieldSchema("proofs", _is_list, "list", required=True),
        FieldSchema("verifier_refs", _is_list, "list", required=True),
    ],
))

_register(ObjectSchema(
    kind="proof",
    description="Evidence that a claim about work, state, cost, safety, or outcome is true enough for a verifier and policy context.",
    fields=[
        FieldSchema("proof_id", _is_nonempty_string, "str", required=True),
        FieldSchema("claim", _is_nonempty_string, "str", required=True),
        FieldSchema("evidence", _is_dict, "dict", required=True),
        FieldSchema("verifier", _is_nonempty_string, "str", required=True),
        FieldSchema("confidence", _is_number, "number", required=True),
        FieldSchema("timestamp", _is_string, "str", required=True),
    ],
))

_register(ObjectSchema(
    kind="event",
    description="An append-only causal record of state transitions, authority decisions, tool calls, contract transitions, market events, verifier results, and human approvals.",
    fields=[
        FieldSchema("event_id", _is_nonempty_string, "str", required=True),
        FieldSchema("kind", _is_nonempty_string, "str", required=True),
        FieldSchema("source", _is_nonempty_string, "str", required=True),
        FieldSchema("timestamp", _is_string, "str", required=True),
        FieldSchema("data", _is_dict, "dict", required=True),
        FieldSchema("causal_parents", _is_list, "list", required=True),
    ],
))

_register(ObjectSchema(
    kind="memory",
    description="Durable, queryable, scoped knowledge derived from state, events, outcomes, humans, and prior work.",
    fields=[
        FieldSchema("memory_id", _is_nonempty_string, "str", required=True),
        FieldSchema("scope", _is_nonempty_string, "str", required=True),
        FieldSchema("content", _is_dict, "dict", required=True),
        FieldSchema("provenance", _is_list, "list", required=True),
        FieldSchema("confidence", _is_number, "number", required=True),
        FieldSchema("timestamp", _is_string, "str", required=True),
    ],
))

_register(ObjectSchema(
    kind="constraint",
    description="A rule over intent, authority, state, execution, network, budget, privacy, irreversibility, or human approval.",
    fields=[
        FieldSchema("constraint_id", _is_nonempty_string, "str", required=True),
        FieldSchema("type", _is_nonempty_string, "str", required=True),
        FieldSchema("rule", _is_dict, "dict", required=True),
        FieldSchema("severity", _is_nonempty_string, "str", required=True),
        FieldSchema("enforced_by", _is_optional_string, "Optional[str]", required=False),
    ],
))

_register(ObjectSchema(
    kind="resource",
    description="Compute, model calls, wall time, money, devices, storage, network access, human attention, data access, and external authority.",
    fields=[
        FieldSchema("resource_id", _is_nonempty_string, "str", required=True),
        FieldSchema("type", _is_nonempty_string, "str", required=True),
        FieldSchema("amount", _is_number, "number", required=True),
        FieldSchema("unit", _is_nonempty_string, "str", required=True),
        FieldSchema("allocated_to", _is_nonempty_string, "str", required=True),
        FieldSchema("constraints", _is_list, "list", required=True),
    ],
))

_register(ObjectSchema(
    kind="route",
    description="A decision about which agent, instrument, verifier, resource, or peer should handle a request.",
    fields=[
        FieldSchema("route_id", _is_nonempty_string, "str", required=True),
        FieldSchema("request", _is_nonempty_string, "str", required=True),
        FieldSchema("target", _is_nonempty_string, "str", required=True),
        FieldSchema("reason", _is_nonempty_string, "str", required=True),
        FieldSchema("confidence", _is_number, "number", required=True),
        FieldSchema("cost_estimate", _is_dict, "dict", required=True),
    ],
))

_register(ObjectSchema(
    kind="commit",
    description="A gated transition from proposed state to accepted state.",
    fields=[
        FieldSchema("commit_id", _is_nonempty_string, "str", required=True),
        FieldSchema("proposal_ref", _is_nonempty_string, "str", required=True),
        FieldSchema("authority_ref", _is_nonempty_string, "str", required=True),
        FieldSchema("constraint_results", _is_list, "list", required=True),
        FieldSchema("proof_refs", _is_list, "list", required=True),
        FieldSchema("timestamp", _is_string, "str", required=True),
        FieldSchema("accepted", _is_bool, "bool", required=True),
    ],
))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def schema_for(kind: str) -> ObjectSchema:
    """Return the ObjectSchema for the given kind.

    Raises UnknownKindError if the kind is not registered.
    """
    if kind not in _SCHEMAS:
        raise UnknownKindError(kind)
    return _SCHEMAS[kind]


def known_schema_kinds() -> Tuple[str, ...]:
    """Return a tuple of all registered schema kind names."""
    return tuple(sorted(_SCHEMAS.keys()))


def validate_object(kind: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate data against the schema for the given kind.

    Returns the validated data unchanged if valid.
    Raises UnknownKindError, MissingFieldError, or FieldTypeError.
    """
    schema = schema_for(kind)
    schema.validate(data)
    return data


def canonicalize_object(kind: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Return a canonicalized copy of data for the given kind.

    Adds schema_version and kind if missing.
    Does not mutate the input dict.
    Raises UnknownKindError, MissingFieldError, or FieldTypeError.
    """
    schema = schema_for(kind)
    schema.validate(data)
    return schema.canonicalize(copy.deepcopy(data))


def object_kind_from_ref(ref: str) -> Optional[str]:
    """Extract the object kind from a reference string.

    A reference is expected to have the form '<kind>://<id>' or '<kind>:<id>'.
    Returns the kind if found, None otherwise.
    """
    # Try <kind>://<id> pattern
    m = re.match(r'^(\w+)://', ref)
    if m:
        kind = m.group(1)
        if kind in _SCHEMAS:
            return kind
    # Try <kind>:<id> pattern
    m = re.match(r'^(\w+):', ref)
    if m:
        kind = m.group(1)
        if kind in _SCHEMAS:
            return kind
    return None
