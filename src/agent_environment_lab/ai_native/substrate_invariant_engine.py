"""
Substrate Invariant Engine: evaluates invariants over core AI-native objects.

Provides a framework for defining and checking invariants on intent,
capsule, capability, proof, event, memory, contract, route, and instrument
objects. Uses the canonical schemas and object reference system from the
ai_native package. Invariants are expressed as rules that can be listed,
inspected, and replayed.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field as dataclass_field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Type

from agent_environment_lab.ai_native.schemas import (
    ObjectSchema,
    ValidationError,
    canonicalize_object,
    known_schema_kinds,
    schema_for,
    validate_object,
)
from agent_environment_lab.ai_native.object_ref import (
    ObjectRef,
    is_object_ref,
    parse_object_ref,
)
from agent_environment_lab.ai_native.contract import TRANSITIONS as CONTRACT_TRANSITIONS

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class InvariantError(Exception):
    """Base exception for invariant engine errors."""
    pass


class UnknownKindError(InvariantError):
    """Raised when an object kind is not recognized."""
    pass


class RuleRegistrationError(InvariantError):
    """Raised when a rule cannot be registered."""
    pass


# ---------------------------------------------------------------------------
# Invariant violation
# ---------------------------------------------------------------------------


class ViolationSeverity(Enum):
    """Severity of an invariant violation."""
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class InvariantViolation:
    """Captures a single invariant check failure."""
    kind: str
    object_id: str
    rule_id: str
    description: str
    severity: ViolationSeverity = ViolationSeverity.ERROR
    field: Optional[str] = None
    evidence: Dict[str, Any] = dataclass_field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "kind": self.kind,
            "object_id": self.object_id,
            "rule_id": self.rule_id,
            "description": self.description,
            "severity": self.severity.value,
            "field": self.field,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> InvariantViolation:
        return cls(
            kind=data["kind"],
            object_id=data["object_id"],
            rule_id=data["rule_id"],
            description=data["description"],
            severity=ViolationSeverity(data.get("severity", "error")),
            field=data.get("field"),
            evidence=data.get("evidence", {}),
        )


# ---------------------------------------------------------------------------
# Invariant rule definition
# ---------------------------------------------------------------------------

# An invariant rule is a callable that takes the object data dict and
# the ObjectSchema (if available) and returns Optional[InvariantViolation].
InvariantRule = Callable[[Dict[str, Any], ObjectSchema], Optional[InvariantViolation]]


def rule_id_from_function(func: InvariantRule) -> str:
    """Derive a stable rule identifier from a function's qualified name."""
    return f"{func.__module__}.{func.__qualname__}"


# ---------------------------------------------------------------------------
# Standard invariant rules
# ---------------------------------------------------------------------------


def _object_id(data: Dict[str, Any], schema: ObjectSchema) -> str:
    """Return the best identifier for the object."""
    kind = data.get("kind", schema.kind if schema else "")
    # try common id fields
    for id_field in (
        f"{kind}_id",
        "intent_id",
        "capsule_id",
        "capability_id",
        "proof_id",
        "event_id",
        "memory_id",
        "contract_id",
        "route_id",
        "instrument_id",
        "constraint_id",
        "resource_id",
    ):
        if id_field in data and isinstance(data[id_field], str) and data[id_field]:
            return data[id_field]
    return data.get("id", str(id(data)))


def check_schema_validation(data: Dict[str, Any], schema: ObjectSchema) -> Optional[InvariantViolation]:
    """Validate object against canonical schema."""
    try:
        canonicalize_object(schema.kind, data)
    except ValidationError as e:
        return InvariantViolation(
            kind=schema.kind,
            object_id=_object_id(data, schema),
            rule_id=rule_id_from_function(check_schema_validation),
            description=str(e),
            severity=ViolationSeverity.ERROR,
            field=getattr(e, "field", None),
            evidence={"schema_version": schema.kind},
        )
    except UnknownKindError:
        return InvariantViolation(
            kind=data.get("kind", "unknown"),
            object_id=_object_id(data, schema),
            rule_id=rule_id_from_function(check_schema_validation),
            description=f"Unknown kind: {schema.kind}",
            severity=ViolationSeverity.ERROR,
        )
    return None


def check_required_references(data: Dict[str, Any], schema: ObjectSchema) -> Optional[InvariantViolation]:
    """Ensure that declared `*_ref` fields are valid ai:// references."""
    for key, value in data.items():
        if isinstance(value, str) and (
            key.endswith("_ref") or key.endswith("_refs")
        ):
            if key.endswith("_refs"):
                # list of refs
                refs = value if isinstance(value, list) else [value]
                for ref in refs:
                    if isinstance(ref, str) and ref and not is_object_ref(ref):
                        return InvariantViolation(
                            kind=schema.kind,
                            object_id=_object_id(data, schema),
                            rule_id=rule_id_from_function(check_required_references),
                            description=f"Invalid reference in {key}: {ref!r}",
                            severity=ViolationSeverity.ERROR,
                            field=key,
                            evidence={"ref": ref},
                        )
            else:
                # single ref
                if value and not is_object_ref(value):
                    return InvariantViolation(
                        kind=schema.kind,
                        object_id=_object_id(data, schema),
                        rule_id=rule_id_from_function(check_required_references),
                        description=f"Invalid reference in {key}: {value!r}",
                        severity=ViolationSeverity.ERROR,
                        field=key,
                        evidence={"ref": value},
                    )
    return None


def check_contract_state_transitions(data: Dict[str, Any], schema: ObjectSchema) -> Optional[InvariantViolation]:
    """If this object is a contract, ensure its state transition history is valid."""
    # This rule requires additional context (a sequence of states). It's
    # an example of a stateful invariant that could be checked given a
    # causal ledger. We'll implement a simple check: if the contract
    # carries a `previous_state`, validate the transition.
    # For standalone checking, we just verify that the current state is known.
    state = data.get("state")
    if state is not None:
        # Check that state is one of the valid states
        from agent_environment_lab.ai_native.contract import VALID_STATES
        if state not in VALID_STATES:
            return InvariantViolation(
                kind=schema.kind,
                object_id=_object_id(data, schema),
                rule_id=rule_id_from_function(check_contract_state_transitions),
                description=f"Invalid contract state: {state!r}",
                severity=ViolationSeverity.ERROR,
                field="state",
                evidence={"state": state},
            )
        # Check that if previous_state is given, the transition is valid
        previous = data.get("previous_state")
        if previous and previous in CONTRACT_TRANSITIONS:
            allowed = CONTRACT_TRANSITIONS[previous]
            if state not in allowed:
                return InvariantViolation(
                    kind=schema.kind,
                    object_id=_object_id(data, schema),
                    rule_id=rule_id_from_function(check_contract_state_transitions),
                    description=f"Invalid state transition: {previous!r} -> {state!r}",
                    severity=ViolationSeverity.ERROR,
                    field="state",
                    evidence={"previous": previous, "state": state, "allowed": sorted(allowed)},
                )
    return None


def check_proof_confidence_range(data: Dict[str, Any], schema: ObjectSchema) -> Optional[InvariantViolation]:
    """For 'proof' kind, ensure confidence is between 0 and 1."""
    if schema.kind != "proof":
        return None
    confidence = data.get("confidence")
    if confidence is not None and (not isinstance(confidence, (int, float)) or not (0.0 <= confidence <= 1.0)):
        return InvariantViolation(
            kind=schema.kind,
            object_id=_object_id(data, schema),
            rule_id=rule_id_from_function(check_proof_confidence_range),
            description=f"Confidence out of range: {confidence}",
            severity=ViolationSeverity.ERROR,
            field="confidence",
            evidence={"confidence": confidence},
        )
    return None


def check_event_causal_parents(data: Dict[str, Any], schema: ObjectSchema) -> Optional[InvariantViolation]:
    """For 'event' kind, ensure causal_parents are valid if present."""
    if schema.kind != "event":
        return None
    parents = data.get("causal_parents", [])
    if not isinstance(parents, list):
        return InvariantViolation(
            kind=schema.kind,
            object_id=_object_id(data, schema),
            rule_id=rule_id_from_function(check_event_causal_parents),
            description="causal_parents must be a list",
            severity=ViolationSeverity.ERROR,
            field="causal_parents",
        )
    for ref in parents:
        if isinstance(ref, str) and ref and not is_object_ref(ref):
            return InvariantViolation(
                kind=schema.kind,
                object_id=_object_id(data, schema),
                rule_id=rule_id_from_function(check_event_causal_parents),
                description=f"causal_parent contains invalid ref: {ref!r}",
                severity=ViolationSeverity.ERROR,
                field="causal_parents",
                evidence={"ref": ref},
            )
    return None


# ---------------------------------------------------------------------------
# Standard rule set
# ---------------------------------------------------------------------------


_STANDARD_RULES: Dict[str, List[InvariantRule]] = {
    "intent": [
        check_schema_validation,
        check_required_references,
    ],
    "capsule": [
        check_schema_validation,
        check_required_references,
    ],
    "capability": [
        check_schema_validation,
        check_required_references,
    ],
    "proof": [
        check_schema_validation,
        check_required_references,
        check_proof_confidence_range,
    ],
    "event": [
        check_schema_validation,
        check_required_references,
        check_event_causal_parents,
    ],
    "memory": [
        check_schema_validation,
        check_required_references,
    ],
    "contract": [
        check_schema_validation,
        check_required_references,
        check_contract_state_transitions,
    ],
    "route": [
        check_schema_validation,
        check_required_references,
    ],
    "instrument": [
        check_schema_validation,
        check_required_references,
    ],
    "constraint": [
        check_schema_validation,
        check_required_references,
    ],
    "resource": [
        check_schema_validation,
        check_required_references,
    ],
    "principal": [
        check_schema_validation,
        check_required_references,
    ],
    "agent": [
        check_schema_validation,
        check_required_references,
    ],
    "commit": [
        check_schema_validation,
        check_required_references,
    ],
}


# ---------------------------------------------------------------------------
# InvariantEngine
# ---------------------------------------------------------------------------


class InvariantEngine:
    """
    Registry and runner for object-level invariants.

    Maintains rules per object kind and provides methods to check objects,
    list violations, and serialize results. Supports custom rules in
    addition to the standard schema-based checks.
    """

    def __init__(self) -> None:
        self._rules: Dict[str, List[InvariantRule]] = {}
        self._rule_ids: Dict[str, InvariantRule] = {}
        # Register standard rules
        for kind, rules in _STANDARD_RULES.items():
            for rule in rules:
                self.register_rule(kind, rule)

    def register_rule(
        self,
        kind: str,
        rule: InvariantRule,
        rule_id: Optional[str] = None,
    ) -> None:
        """
        Register a new invariant rule for a given object kind.

        Args:
            kind: The schema kind (must be known).
            rule: A callable with signature (data, ObjectSchema) -> Optional[InvariantViolation].
            rule_id: Optional explicit id; if omitted, derived from function name.

        Raises:
            UnknownKindError: If kind is not a registered schema kind.
            RuleRegistrationError: If a rule with the same id already exists for this kind.
        """
        if kind not in schema_for(kind).kind and kind != schema_for(kind).kind:
            pass  # will raise if unknown
        schema_for(kind)  # validate kind exists

        if rule_id is None:
            rule_id = rule_id_from_function(rule)
        if rule_id in self._rule_ids and kind in self._rules:
            existing = [r for r in self._rules[kind] if rule_id_from_function(r) == rule_id]
            if existing:
                raise RuleRegistrationError(f"Rule '{rule_id}' already registered for kind '{kind}'")
        self._rules.setdefault(kind, []).append(rule)
        self._rule_ids[rule_id] = rule

    def unregister_rule(self, rule_id: str, kind: str) -> None:
        """
        Remove a rule for a given kind.
        """
        if kind in self._rules:
            self._rules[kind] = [
                r for r in self._rules[kind] if rule_id_from_function(r) != rule_id
            ]
        self._rule_ids.pop(rule_id, None)

    def check_object(
        self,
        kind: str,
        data: Dict[str, Any],
    ) -> List[InvariantViolation]:
        """
        Run all registered rules for the given kind against the provided object data.

        Returns a list of InvariantViolation instances (empty if all pass).
        """
        schema = schema_for(kind)
        violations: List[InvariantViolation] = []
        for rule in self._rules.get(kind, []):
            violation = rule(data, schema)
            if violation is not None:
                violations.append(violation)
        return violations

    def check_object_with_custom(
        self,
        kind: str,
        data: Dict[str, Any],
        extra_rules: Optional[List[InvariantRule]] = None,
    ) -> List[InvariantViolation]:
        """
        Check an object with both registered and temporary extra rules.
        """
        violations = self.check_object(kind, data)
        if extra_rules:
            schema = schema_for(kind)
            for rule in extra_rules:
                violation = rule(data, schema)
                if violation is not None:
                    violations.append(violation)
        return violations

    def list_rules(self) -> Dict[str, List[str]]:
        """Return a mapping of kind -> list of rule ids."""
        result: Dict[str, List[str]] = {}
        for kind in sorted(self._rules.keys()):
            result[kind] = [rule_id_from_function(r) for r in self._rules[kind]]
        return result

    def violations_to_dict(self, violations: List[InvariantViolation]) -> List[Dict[str, Any]]:
        return [v.to_dict() for v in violations]

    def violations_to_json(self, violations: List[InvariantViolation]) -> str:
        import json
        return json.dumps(self.violations_to_dict(violations), indent=2, sort_keys=True)

    def replay_check(self, kind: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform check and return a structured result suitable for
        inspection/replay.
        """
        violations = self.check_object(kind, data)
        return {
            "kind": kind,
            "object_id": _object_id(data, schema_for(kind)),
            "passed": len(violations) == 0,
            "violations": self.violations_to_dict(violations),
            "data_snapshot": data,
        }
