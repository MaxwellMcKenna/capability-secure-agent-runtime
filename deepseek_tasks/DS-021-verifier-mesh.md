id: DS-021
title: Verifier Mesh v0

Implement a verifier mesh: a registry and runner for test/proof/check units.

Modify ONLY:
- src/agent_environment_lab/ai_native/verifier_mesh.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_verifier_mesh.py

Use stdlib only.

Requirements:
- Dataclasses: VerifierSpec, VerifierRun.
- SQLite-backed VerifierMesh.
- register(spec), get/require/list.
- run(verifier_id, cwd=None, input_data=None) for command verifiers using subprocess argv lists, shell=False.
- Built-in verifier types: command, python_callable_name (callable registry supplied at init), static_check.
- Record runs with stdout/stderr/returncode/passed/duration.
- Reject command verifiers with empty command.
- Tests: register/list/persistence, command pass/fail, callable pass/fail, run history.

Output full file blocks only, then === DONE ===
