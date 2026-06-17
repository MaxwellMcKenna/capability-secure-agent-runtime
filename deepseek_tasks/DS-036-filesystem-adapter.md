id: DS-036
title: Oldworld filesystem adapter

Implement read-only filesystem affordance adapter.

Modify ONLY:
- src/agent_environment_lab/ai_native/oldworld_filesystem.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_oldworld_filesystem.py

Use stdlib only.

Requirements:
- Dataclasses: FileObject, FileScanResult.
- Adapter root-scoped: cannot read outside root.
- scan(pattern="**/*", max_files), read_text(relative_path, max_bytes), stat, hash_file.
- Emits StateCapsule-compatible artifact dicts.
- Tests: scan/read/hash, path traversal denied, max bytes.

Output full file blocks only, then === DONE ===
