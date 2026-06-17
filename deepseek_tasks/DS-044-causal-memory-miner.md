id: DS-044
title: Causal memory miner

Implement summaries mined from causal ledger traces.

Modify ONLY:
- src/agent_environment_lab/ai_native/causal_memory_miner.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_causal_memory_miner.py

Use stdlib only.

Requirements:
- Mine CausalLedger events for repeated failures, best instruments, best agents, denied authority patterns.
- Dataclass: MinedInsight.
- Methods: mine_failures, mine_successes, mine_authority_denials, summarize.
- Tests with synthetic ledger events.

Output full file blocks only, then === DONE ===
