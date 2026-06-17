id: DS-056
title: Schema conformance suite

Add conformance tests and helpers proving the canonical schemas are usable.

Modify ONLY:
- src/agent_environment_lab/ai_native/schema_conformance.py
- tests/test_ai_native_schema_conformance.py

Use stdlib only.

Requirements:
- Provide functions:
  - sample_object(kind: str) -> dict
  - sample_objects() -> dict[str, dict]
  - run_schema_conformance() -> dict
- sample_objects must include one valid object for every known schema kind.
- run_schema_conformance must validate every sample object and return a
  JSON-serializable summary with total, passed, failed, failures.
- Tests must assert every schema kind has a sample, every sample validates,
  invalid mutation is caught, and the summary is JSON-serializable.
- Do not weaken schemas.py.

Output full file blocks only, then === DONE ===
