id: DS-054
title: Canonical AI object references

Implement canonical AI-native object references.

Modify ONLY:
- src/agent_environment_lab/ai_native/object_ref.py
- tests/test_ai_native_object_ref.py

Use stdlib only.

Requirements:
- Define canonical refs in this form:
  ai://<kind>/<id>
- Supported kinds must align with schemas.py:
  principal, intent, capsule, capability, agent, instrument, contract, proof,
  event, memory, constraint, resource, route, commit.
- Provide:
  - ObjectRef dataclass
  - make_object_ref(kind: str, object_id: str) -> str
  - parse_object_ref(ref: str) -> ObjectRef
  - is_object_ref(ref: str) -> bool
  - normalize_object_ref(ref: str) -> str
- Reject empty IDs, unknown kinds, wrong schemes, missing IDs, path traversal,
  query strings, fragments, and extra path segments.
- Tests must cover valid refs for every kind and invalid malformed refs.

Output full file blocks only, then === DONE ===
