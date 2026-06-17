id: DS-060
title: Schema and protocol documentation

Document the schema/protocol foundation created in DS-051 through DS-059.

Modify ONLY:
- docs/AI_NATIVE_PROTOCOL_OBJECTS.md
- tests/test_ai_native_protocol_docs.py

Use stdlib only.

Requirements:
- Create a clear docs page covering:
  - canonical schema kinds
  - required object fields
  - object refs
  - protocol envelopes
  - bundle format
  - migrations
  - event correlation IDs
  - diff/patch operations
  - conformance expectations
- Include short examples using ai:// refs and JSON snippets.
- The tests should assert the doc exists and mentions:
  Intent, StateCapsule, Capability, Agent, Instrument, Contract, Proof, Event,
  Memory, Constraint, Resource, Route, Commit, ObjectRef, ProtocolEnvelope,
  AINativeBundle, MigrationRunner, correlation_id, PatchOp.
- Do not alter runtime behavior.

Output full file blocks only, then === DONE ===
