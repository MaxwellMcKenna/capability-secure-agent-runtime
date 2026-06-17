id: DS-025
title: Agent supervisor and recovery restarts

Implement a small actor-style supervisor for local AI-native workers.

Modify ONLY:
- src/agent_environment_lab/ai_native/supervisor.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_supervisor.py

Use stdlib only.

Requirements:
- Dataclasses: WorkerSpec, WorkerRun, RestartPolicy.
- Supervisor can register workers as callables, run_once, run_with_restart.
- Restart strategies: one_for_one, fail_fast. Max restarts and backoff_seconds.
- Record run history in memory and optional SQLite path.
- Tests: success, failure, restart then success, max restart exceeded, persisted run history.

Output full file blocks only, then === DONE ===
