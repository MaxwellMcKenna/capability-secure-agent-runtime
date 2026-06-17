id: DS-042
title: Instrument evolution engine

Implement an evolution loop over instrument variants.

Modify ONLY:
- src/agent_environment_lab/ai_native/instrument_evolution.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_instrument_evolution.py

Use stdlib only.

Requirements:
- Dataclasses: InstrumentVariant, EvolutionRun.
- Engine takes provider/mutator/evaluator callables.
- Generate N variants, evaluate, select winner, record lineage.
- No network in tests; fake mutator/evaluator.
- Tests: winner chosen by score, lineage recorded, failed variants retained.

Output full file blocks only, then === DONE ===
