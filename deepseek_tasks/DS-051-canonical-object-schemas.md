id: DS-051
title: Canonical object schemas

Implement the first canonical schema layer for the AI-native computer.

Modify ONLY:
- src/agent_environment_lab/ai_native/schemas.py
- tests/test_ai_native_schemas.py

Use stdlib only.

Requirements:
- Define a small, explicit schema system for the 1.0 primitives:
  principal, intent, capsule, capability, agent, instrument, contract, proof,
  event, memory, constraint, resource, route, commit.
- Include a single schema version constant.
- Include structured exceptions for validation failures.
- Include functions:
  - schema_for(kind: str) -> ObjectSchema
  - known_schema_kinds() -> tuple[str, ...]
  - validate_object(kind: str, data: dict) -> dict
  - canonicalize_object(kind: str, data: dict) -> dict
  - object_kind_from_ref(ref: str) -> str | None
- Required fields should be strict but practical. Do not require fields that
  the current DS-050 runtime cannot reasonably produce.
- Validation should reject unknown kinds, missing required fields, and wrong
  primitive field types.
- Canonicalization should add schema_version and kind when missing, preserve
  existing data, and return a new dict without mutating input.
- Tests must cover every schema kind, missing fields, wrong field types,
  canonicalization immutability, and object_kind_from_ref.

Output full file blocks only, then === DONE ===
