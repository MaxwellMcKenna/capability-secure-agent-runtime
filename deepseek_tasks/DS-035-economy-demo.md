id: DS-035
title: Agent economy demo

Build a fake-credit economy demo with market, escrow, dispute, reputation.

Modify ONLY:
- run_ai_native_economy_demo.py
- tests/test_ai_native_economy_demo.py

Use stdlib only.

Requirements:
- run_demo() -> dict, main() -> int.
- Buyer/seller accounts, market listing, bid, escrow hold, proof success, release, reputation update.
- Also simulate one failed bid refunded/disputed.
- Print PASS lines.
- Tests assert balances, reputation, completed and refunded paths.

Output full file blocks only, then === DONE ===
