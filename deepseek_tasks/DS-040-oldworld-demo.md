id: DS-040
title: Oldworld adapter demo

Build a demo showing old-world resources converted into AI-native affordances/state.

Modify ONLY:
- run_ai_native_oldworld_demo.py
- tests/test_ai_native_oldworld_demo.py

Use stdlib only.

Requirements:
- Create temp files and temp git repo if git available.
- Use filesystem adapter, git adapter, device bus, command sandbox.
- Create StateCapsule with scanned artifacts and provenance.
- Print PASS lines and summary.
- Tests assert capsule contains file artifact and device/resource snapshot.

Output full file blocks only, then === DONE ===
