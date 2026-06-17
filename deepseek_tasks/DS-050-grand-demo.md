id: DS-050
title: Grand AI-native computer demo

Build the final integrated v0 demo that exercises the whole userland.

Modify ONLY:
- run_ai_native_grand_demo.py
- tests/test_ai_native_grand_demo.py

Use stdlib only.

Requirements:
- main() -> int, run_demo() -> dict.
- Exercise: daemon, namespace, ledger, agent port/http if available, capsule transfer, capability wallet, market, escrow, shadow world, verifier mesh, instrument forge/evolution if available, oldworld adapter if available, scorecard.
- Must degrade gracefully if optional modules are not present, but should use them when present.
- Print PASS lines and final JSON summary with primitives_exercised count.
- Tests assert run_demo succeeds, count >= 8, and no real network/money.

Output full file blocks only, then === DONE ===
