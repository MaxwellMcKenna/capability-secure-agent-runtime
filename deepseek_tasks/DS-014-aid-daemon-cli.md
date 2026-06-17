id: DS-014
title: aid daemon facade and governance CLI

Implement a local AI-native daemon facade and governance CLI. This is the
first "userland process" that owns native state.

Modify ONLY these files:

- src/agent_environment_lab/ai_native/daemon.py
- src/agent_environment_lab/ai_native/governance_cli.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_daemon.py
- tests/test_ai_native_governance_cli.py

Do not modify any other file.
Do not add dependencies.
Use only Python stdlib and existing ai_native modules.

Concept:

`aid` is the local AI-native daemon facade. It composes the stores already
implemented: IntentCellStore, StateCapsuleStore, CapabilityWallet,
ContractStore, InstrumentRegistry, CausalLedger, NamespaceCatalog, and
AffordanceMiner. It can run in-process for now; no socket server yet.

Daemon requirements:

- Class:
  - AIDaemon
- Constructor:
  - AIDaemon(root: str | Path, *, signing_key: bytes | None = None)
- It should create a data directory under root and separate SQLite files for:
  - intents.sqlite
  - capsules.sqlite
  - wallet.sqlite
  - contracts.sqlite
  - instruments.sqlite
  - ledger.sqlite
  - namespace.sqlite
- Properties or attributes for each store are fine.
- Methods:
  - start() -> None
  - stop() -> None
  - create_intent(owner, goal, budget=None, metadata=None)
  - create_capsule(owner, title, intent_id=None, metadata=None)
  - grant(intent_id, subject, adapter="*", allowed_actions=("*",), metadata=None)
  - discover_affordances(root=None)
  - tick(intent_id=None) -> dict
  - status() -> dict
- Every create/grant/discover/tick should append CausalLedger events.
- Every intent/capsule/grant should register a NamespaceCatalog entry.
- tick can be simple: report active intents, known affordances, and event count.
- stop closes stores that expose close().

Governance CLI requirements:

- Implement a main(argv=None) -> int function using argparse.
- Commands:
  - init --root PATH
  - status --root PATH
  - intent create --root PATH --owner OWNER --goal GOAL [--budget FLOAT]
  - intent list --root PATH
  - capsule create --root PATH --owner OWNER --title TITLE [--intent-id ID]
  - grant issue --root PATH --intent-id ID --subject SUBJECT --adapter ADAPTER --action ACTION
  - affordances discover --root PATH [--scan-root PATH]
  - tick --root PATH [--intent-id ID]
- Print JSON to stdout for machine readability.
- Tests should call main(argv) with redirected stdout, not subprocess.

Tests:

- AIDaemon creates data files and status works.
- create_intent creates namespace entry and ledger event.
- create_capsule attaches to intent and namespace.
- grant creates wallet grant and namespace entry.
- discover_affordances records ledger event.
- tick returns active intent count and event count.
- CLI init/status/create/list/grant/discover/tick work with temp dir.

Output format:

Reply ONLY with full file blocks in the exact format required by the runner:

=== FILE: relative/path.ext ===
<full file contents>
=== END FILE ===

After the final file block, append exactly:
=== DONE ===
