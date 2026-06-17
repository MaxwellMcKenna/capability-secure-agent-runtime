id: DS-008-010
title: Instrument registry and Shadow World runtime

Implement executable instruments and branch-before-commit execution.

Modify ONLY these files:

- src/agent_environment_lab/ai_native/instrument.py
- src/agent_environment_lab/ai_native/shadow_world.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_instrument.py
- tests/test_ai_native_shadow_world.py

Do not modify any other file.
Do not add dependencies.
Use only Python stdlib.

Instrument requirements:

- Classes:
  - InstrumentManifest
  - InstrumentRun
  - InstrumentRegistry
- Manifest fields:
  - instrument_id
  - name
  - version
  - description
  - input_schema
  - output_schema
  - required_capabilities
  - verifier
  - cost_model
  - risk
  - provenance
- Registry should be SQLite-backed.
- Register only if verifier is non-empty.
- Methods:
  - register(manifest)
  - get/require/list
  - record_run(instrument_id, input_data, output_data, passed, cost=0.0)
  - runs(instrument_id)
- Duplicate instrument_id raises ValueError.

Shadow World requirements:

- Classes:
  - ShadowBranch
  - ShadowRunResult
  - ShadowWorld
- Use tempfile/pathlib/subprocess.
- Branches are directories under a root.
- Methods:
  - create_branch(name=None, source_dir=None) -> ShadowBranch
  - run(branch_id, command: list[str], timeout=60) -> ShadowRunResult
  - verify(branch_id, command: list[str], timeout=60) -> ShadowRunResult
  - commit(branch_id, destination_dir) only if latest verifier passed
  - abort(branch_id)
  - events(branch_id)
- If source_dir is supplied, copy files into branch dir with shutil.copytree.
- commit should copy branch contents to destination_dir.
- commit must fail unless latest verify result passed.
- Record branch events for create/run/verify/commit/abort.
- Do not execute shell=True. Commands are argv lists.

Tests:

- Register/get/list instrument.
- Register without verifier raises.
- Record runs and persist across restart.
- Create branch from fixture source.
- Run command in branch creates a file.
- Commit before verifier pass raises.
- Verify pass allows commit.
- Abort records event.

Output format:

Reply ONLY with full file blocks in the exact format required by the runner:

=== FILE: relative/path.ext ===
<full file contents>
=== END FILE ===

After the final file block, append exactly:
=== DONE ===
