id: DS-053
title: Normalized causal event envelopes

Add a normalized event envelope for the causal ledger without breaking current
ledger callers.

Modify ONLY:
- src/agent_environment_lab/ai_native/event_envelope.py
- src/agent_environment_lab/ai_native/causal_ledger.py
- tests/test_ai_native_event_envelope.py
- tests/test_ai_native_causal_ledger.py

Use stdlib only.

Requirements:
- Add event_envelope.py with:
  - NormalizedEventEnvelope dataclass
  - normalize_event(...) helper
  - generate_correlation_id() helper
- The normalized envelope must include:
  event_id, event_type, actor_id, intent_id, object_ref, authority_ref,
  evidence, before_state, after_state, verifier, passed, created_at, metadata,
  correlation_id.
- Update CausalLedger.append to accept optional correlation_id without breaking
  existing positional or keyword callers.
- If no correlation_id is provided, generate one and persist it inside
  metadata under "correlation_id".
- Existing CausalEvent can remain as-is, but returned events must expose the
  correlation id through metadata.
- Tests must cover auto correlation IDs, explicit correlation IDs, replay
  preservation, and backward compatibility with existing append calls.

Output full file blocks only, then === DONE ===
