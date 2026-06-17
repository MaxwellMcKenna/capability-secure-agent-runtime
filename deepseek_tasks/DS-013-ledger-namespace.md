id: DS-013
title: Causal ledger and AI-native namespace catalog

Implement the next AI-native userland substrate: a causal ledger and a
namespace catalog that can index the native objects.

Modify ONLY these files:

- src/agent_environment_lab/ai_native/causal_ledger.py
- src/agent_environment_lab/ai_native/namespace.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_causal_ledger.py
- tests/test_ai_native_namespace.py

Do not modify any other file.
Do not add dependencies.
Use only Python stdlib and existing ai_native modules.

Concept:

The causal ledger replaces ordinary logs. It records who acted, under what
authority, against what object, with what evidence, and what changed.

The namespace catalog gives the AI-native userland stable logical paths:

/intent, /state, /cap, /agents, /affordances, /instruments,
/contracts, /branches, /verifiers, /events, /oldworld

Causal ledger requirements:

- Classes:
  - CausalEvent
  - CausalLedger
- SQLite-backed.
- CausalEvent fields:
  - event_id
  - event_type
  - actor_id
  - intent_id
  - object_ref
  - authority_ref
  - evidence
  - before_state
  - after_state
  - verifier
  - passed
  - created_at
  - metadata
- CausalLedger methods:
  - append(...)
  - get(event_id)
  - require(event_id)
  - list(event_type=None, actor_id=None, intent_id=None, object_ref=None)
  - events_for_intent(intent_id)
  - events_for_object(object_ref)
  - replay() -> list[CausalEvent]
- evidence/before_state/after_state/metadata are dicts persisted as JSON.
- passed is bool | None.
- require missing raises KeyError.
- replay returns events ordered by insertion.

Namespace requirements:

- Classes:
  - NamespaceEntry
  - NamespaceCatalog
- SQLite-backed.
- NamespaceEntry fields:
  - path
  - object_type
  - object_id
  - title
  - target
  - created_at
  - updated_at
  - metadata
- NamespaceCatalog constants or helper should expose canonical roots:
  - /intent, /state, /cap, /agents, /affordances, /instruments,
    /contracts, /branches, /verifiers, /events, /oldworld
- NamespaceCatalog methods:
  - canonical_roots() -> list[str]
  - register(path, object_type, object_id, title="", target="", metadata=None)
  - get(path)
  - require(path)
  - list(prefix=None, object_type=None)
  - unregister(path)
  - path_for(root, object_id) -> str
- Validate that registered paths start with one of the canonical roots.
- Duplicate register on same path should upsert/update.
- list(prefix="/intent") should return all intent entries sorted by path.

Tests:

- Ledger append/get/list/replay/persistence.
- Ledger filtering by actor/intent/object/event_type.
- Namespace canonical roots.
- Namespace register/get/list/persistence.
- Namespace invalid root raises ValueError.
- Namespace upsert updates metadata/title.

Output format:

Reply ONLY with full file blocks in the exact format required by the runner:

=== FILE: relative/path.ext ===
<full file contents>
=== END FILE ===

After the final file block, append exactly:
=== DONE ===
