id: DS-028
title: Capsule sync journal

Implement capsule sync metadata for multi-machine transfer.

Modify ONLY:
- src/agent_environment_lab/ai_native/capsule_sync.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_capsule_sync.py

Use stdlib only.

Requirements:
- Dataclasses: CapsuleSyncRecord, CapsuleConflict.
- SQLite-backed journal: record_export, record_import, acknowledge, conflicts, list_by_capsule.
- Detect conflict when same capsule_id imported with different updated_at/hash.
- Hash exported capsule canonical JSON with sha256.
- Tests: export/import/ack persistence, conflict detection, no conflict on identical hash.

Output full file blocks only, then === DONE ===
