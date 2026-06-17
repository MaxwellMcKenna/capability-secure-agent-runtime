id: DS-045
title: Self-improvement loop demo

Build a demo where the system creates variants, evaluates them, and keeps a better instrument.

Modify ONLY:
- run_ai_native_self_improvement_demo.py
- tests/test_ai_native_self_improvement_demo.py

Use stdlib only.

Requirements:
- Use InstrumentEvolution, InstrumentRegistry, EvalHarness, CapabilityGraph if available.
- Fake variants are enough but must show measurable improvement.
- Print PASS lines and final summary.
- Tests assert winning score > baseline and graph records improved edge.

Output full file blocks only, then === DONE ===
