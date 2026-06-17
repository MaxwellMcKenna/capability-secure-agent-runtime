id: DS-057
title: Portable import/export bundle

Implement portable bundles for moving AI-native object sets.

Modify ONLY:
- src/agent_environment_lab/ai_native/bundle.py
- tests/test_ai_native_bundle.py

Use stdlib only.

Requirements:
- Provide AINativeBundle dataclass with:
  bundle_id, schema_version, created_at, objects, metadata.
- Objects should be stored by canonical object ref.
- Provide:
  - create_bundle(metadata: dict | None = None) -> AINativeBundle
  - add_object(bundle: AINativeBundle, kind: str, object_id: str, data: dict) -> AINativeBundle
  - bundle_to_dict(bundle: AINativeBundle) -> dict
  - bundle_from_dict(data: dict) -> AINativeBundle
  - bundle_to_json(bundle: AINativeBundle, indent: int | None = None) -> str
  - bundle_from_json(text: str) -> AINativeBundle
  - validate_bundle(bundle: AINativeBundle) -> dict
  - bundle_hash(bundle: AINativeBundle) -> str
- Validate each object using schemas.py and refs using object_ref.py.
- add_object must not mutate the original bundle.
- Tests must cover add, duplicate ref rejection, validation, JSON round-trip,
  deterministic hash, and invalid object rejection.

Output full file blocks only, then === DONE ===
