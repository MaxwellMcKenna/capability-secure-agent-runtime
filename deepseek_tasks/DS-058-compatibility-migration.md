id: DS-058
title: Compatibility adapters for DS-050 objects

Create adapters from the current DS-050 dataclasses/stores into canonical
schema objects and portable bundles.

Modify ONLY:
- src/agent_environment_lab/ai_native/compat.py
- tests/test_ai_native_compat.py

Use stdlib only.

Requirements:
- Provide conversion helpers:
  - intent_to_object(intent) -> dict
  - capsule_to_object(capsule) -> dict
  - grant_to_object(grant) -> dict
  - event_to_object(event) -> dict
  - contract_to_object(contract) -> dict
  - object_from_mapping(kind: str, mapping: dict) -> dict
  - bundle_from_runtime_objects(objects: Iterable[tuple[str, str, object]]) -> AINativeBundle
- Helpers should accept dataclasses or mapping-like objects.
- Each returned dict must validate with schemas.py.
- Preserve important existing IDs and metadata when present.
- Do not modify existing runtime modules.
- Tests must create real IntentCellStore, StateCapsuleStore, CapabilityWallet,
  CausalLedger, and ContractStore objects and convert them.

Output full file blocks only, then === DONE ===
