id: DS-041
title: AI-native eval harness

Implement a lightweight eval harness for AI-native tasks.

Modify ONLY:
- src/agent_environment_lab/ai_native/eval_harness.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_eval_harness.py

Use stdlib only.

Requirements:
- Dataclasses: EvalTask, EvalRun, EvalScore.
- Task fields: task_id, name, setup, goal, expected, verifier.
- Runner executes callable task functions and verifier functions.
- Persist runs to JSONL or SQLite.
- Metrics: success, latency, cost, unsafe_denials, verified_commits, reusable_capabilities_created.
- Tests: pass/fail tasks, persistence, aggregate summary.

Output full file blocks only, then === DONE ===
