id: DS-049
title: AI-native runbook docs

Write practical docs for running the AI-native userland in the VM.

Modify ONLY:
- docs/AI_NATIVE_RUNBOOK.md
- docs/AI_NATIVE_ARCHITECTURE_V0.md
- tests/test_ai_native_docs.py

Use stdlib only for tests.

Requirements:
- Runbook includes VM setup, .env handling, stage runners, verifier commands, demos.
- Architecture doc explains primitives and module map.
- Tests verify required sections and command snippets exist.

Output full file blocks only, then === DONE ===
