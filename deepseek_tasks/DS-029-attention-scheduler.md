id: DS-029
title: Attention scheduler

Implement an attention scheduler for human and model work queues.

Modify ONLY:
- src/agent_environment_lab/ai_native/attention_scheduler.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_attention_scheduler.py

Use stdlib only.

Requirements:
- Dataclasses: AttentionItem, AttentionDecision.
- SQLite-backed queue.
- enqueue(kind, title, urgency, risk, uncertainty, deadline, reversible, metadata).
- score formula prioritizes high risk, urgency, uncertainty, near deadline, irreversible.
- next(limit), complete(item_id), defer(item_id, until).
- Tests: scoring order, defer, complete, persistence.

Output full file blocks only, then === DONE ===
