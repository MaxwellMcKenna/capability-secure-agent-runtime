id: DS-048
title: Unified ai-native CLI entrypoint

Implement a unified CLI module that dispatches governance, demos, and diagnostics.

Modify ONLY:
- src/agent_environment_lab/ai_native/cli.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_cli.py

Use stdlib only. Do not edit pyproject.

Requirements:
- main(argv=None) -> int.
- Commands:
  - governance ... forwards to governance_cli.main
  - doctor --root PATH checks data dir, python, namespace, ledger
  - demo list
  - scorecard --json
- Tests call main with stdout capture.

Output full file blocks only, then === DONE ===
