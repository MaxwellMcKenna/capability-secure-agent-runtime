"""
Protocol spec generator: produce a comprehensive, machine‑readable
specification of the AI‑native public protocol surface.

The generated specification includes:

  - Canonical object schemas (kinds, fields, types)
  - Sample objects (valid instances for each kind)
  - Lifecycle rules (explicit state machines for proofs, etc.)
  - Conformance check descriptions (from the conformance runner)
  - Interop examples (canonical vectors for refs, envelopes, proofs)

This module is designed to be deterministic and uses only stdlib and
the existing ``agent_environment_lab.ai_native`` public modules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.schemas import (
    known_schema_kinds,
    schema_for,
    ObjectSchema,
    FieldSchema,
)
from agent_environment_lab.ai_native.schema_conformance import sample_objects
from agent_environment_lab.ai_native.conformance_runner import (
    ConformanceRunner,
    ConformanceLevel,
)
from agent_environment_lab.ai_native.sdk_interop_vectors import (
    get_object_ref_vectors,
    get_protocol_envelope_vector,
    get_bundle_vector,
    get_proof_vector,
)
from agent_environment_lab.ai_native.proof_model import (
    ProofState,
    Proof,
    InvalidStateTransitionError,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SPEC_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Helper: schema field to dict
# ---------------------------------------------------------------------------


def _field_to_dict(field: FieldSchema) -> Dict[str, Any]:
    """Convert a FieldSchema to a JSON‑friendly dictionary."""
    return {
        "name": field.name,
        "type": field.type_name,
        "required": field.required,
        "default": field.default if not field.required else None,
    }


def _schema_to_dict(schema: ObjectSchema) -> Dict[str, Any]:
    """Convert an ObjectSchema to a JSON‑friendly dictionary."""
    return {
        "kind": schema.kind,
        "description": schema.description,
        "fields": [_field_to_dict(f) for f in schema.fields],
    }


# ---------------------------------------------------------------------------
# Proof lifecycle (explicit state machine)
# ---------------------------------------------------------------------------

def _proof_lifecycle() -> Dict[str, Any]:
    """Return the explicit lifecycle rules for proofs.

    These are derived from the ``Proof`` state transitions enforced by
    ``proof_model`` and verified by the conformance runner.
    """
    states = [s.value for s in ProofState]
    return {
        "object_kind": "proof",
        "initial_state": ProofState.PENDING.value,
        "terminal_states": [
            ProofState.PASSED.value,
            ProofState.FAILED.value,
            ProofState.EXPIRED.value,
            ProofState.REVOKED.value,
        ],
        "states": states,
        "transitions": [
            {"from": ProofState.PENDING.value, "to": ProofState.VERIFYING.value, "trigger": "start_verification"},
            {"from": ProofState.PENDING.value, "to": ProofState.EXPIRED.value, "trigger": "mark_expired"},
            {"from": ProofState.PENDING.value, "to": ProofState.REVOKED.value, "trigger": "revoke"},
            {"from": ProofState.VERIFYING.value, "to": ProofState.PASSED.value, "trigger": "mark_passed"},
            {"from": ProofState.VERIFYING.value, "to": ProofState.FAILED.value, "trigger": "mark_failed"},
            {"from": ProofState.VERIFYING.value, "to": ProofState.EXPIRED.value, "trigger": "mark_expired"},
            {"from": ProofState.VERIFYING.value, "to": ProofState.REVOKED.value, "trigger": "revoke"},
            {"from": ProofState.PASSED.value, "to": ProofState.REVOKED.value, "trigger": "revoke"},
            {"from": ProofState.FAILED.value, "to": ProofState.REVOKED.value, "trigger": "revoke"},
            {"from": ProofState.EXPIRED.value, "to": ProofState.REVOKED.value, "trigger": "revoke"},
        ],
    }


# ---------------------------------------------------------------------------
# ProtocolSpec dataclass & generator
# ---------------------------------------------------------------------------


@dataclass
class ProtocolSpec:
    """The complete, machine‑readable AI‑native protocol specification."""
    spec_version: str
    generated_at: str
    schemas: List[Dict[str, Any]]
    sample_objects: Dict[str, Any]
    lifecycle_rules: List[Dict[str, Any]]
    conformance_descriptions: List[Dict[str, Any]]
    examples: Dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> "ProtocolSpec":
        data = json.loads(json_str)
        return cls(**data)


class ProtocolSpecGenerator:
    """Generator that produces a ``ProtocolSpec`` from the live protocol modules."""

    def __init__(self, conformance_level: str = ConformanceLevel.CORE.value) -> None:
        if conformance_level not in {e.value for e in ConformanceLevel}:
            raise ValueError(f"Invalid conformance level: {conformance_level!r}")
        self._conformance_level = conformance_level

    def generate(self) -> ProtocolSpec:
        """Produce the full protocol specification."""
        return ProtocolSpec(
            spec_version=SPEC_VERSION,
            generated_at=datetime.now(timezone.utc).isoformat(),
            schemas=self._build_schemas(),
            sample_objects=sample_objects(),
            lifecycle_rules=self._build_lifecycle_rules(),
            conformance_descriptions=self._build_conformance_descriptions(),
            examples=self._build_examples(),
        )

    # --- private helpers ---

    def _build_schemas(self) -> List[Dict[str, Any]]:
        """Return schemas for all known object kinds."""
        result: List[Dict[str, Any]] = []
        for kind in sorted(known_schema_kinds()):
            schema = schema_for(kind)
            result.append(_schema_to_dict(schema))
        return result

    def _build_lifecycle_rules(self) -> List[Dict[str, Any]]:
        """Return explicit lifecycle rules for well‑known stateful objects."""
        rules: List[Dict[str, Any]] = []
        # Proof lifecycle is fully described
        rules.append(_proof_lifecycle())
        # Additional lifecycles can be added here as they become formalised
        return rules

    def _build_conformance_descriptions(self) -> List[Dict[str, Any]]:
        """Return the list of conformance check descriptions (no execution)."""
        runner = ConformanceRunner(level=self._conformance_level)
        return runner.list_checks()

    def _build_examples(self) -> Dict[str, Any]:
        """Return a curated set of canonical interop examples."""
        return {
            "object_ref_vectors": get_object_ref_vectors(),
            "protocol_envelope_vector": get_protocol_envelope_vector(),
            "bundle_vector": get_bundle_vector(),
            "proof_vector": get_proof_vector(),
        }


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def generate_protocol_spec(conformance_level: str = ConformanceLevel.CORE.value) -> ProtocolSpec:
    """One‑liner to generate and return a ``ProtocolSpec``.

    Args:
        conformance_level: One of 'core', 'full', 'extended'.

    Returns:
        A fully populated ``ProtocolSpec`` instance.
    """
    return ProtocolSpecGenerator(conformance_level=conformance_level).generate()
