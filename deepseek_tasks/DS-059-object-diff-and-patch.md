id: DS-059
title: Object diff and patch

Implement simple deterministic object diff and patch helpers.

Modify ONLY:
- src/agent_environment_lab/ai_native/object_patch.py
- tests/test_ai_native_object_patch.py

Use stdlib only.

Requirements:
- Provide PatchOp dataclass with op, path, value.
- Support operations: add, replace, remove.
- Paths should be slash-separated object paths like /metadata/status.
- Provide:
  - diff_objects(before: dict, after: dict) -> list[PatchOp]
  - apply_patch_ops(obj: dict, ops: Iterable[PatchOp]) -> dict
  - patch_to_dict(ops: Iterable[PatchOp]) -> list[dict]
  - patch_from_dict(data: Iterable[dict]) -> list[PatchOp]
- diff_objects must be deterministic by sorting keys.
- apply_patch_ops must not mutate input.
- Support nested dicts and lists enough for schema objects.
- Raise clear PatchError for invalid paths and unsupported operations.
- Tests must cover add, replace, remove, nested values, lists, round-trip,
  immutability, deterministic ordering, and invalid operations.

Output full file blocks only, then === DONE ===
