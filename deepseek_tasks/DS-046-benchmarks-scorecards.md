id: DS-046
title: AI-native benchmarks and scorecards

Implement benchmark scorecards for the AI-native userland.

Modify ONLY:
- src/agent_environment_lab/ai_native/scorecard.py
- benchmarks/bench_ai_native.py
- tests/test_ai_native_scorecard.py

Use stdlib only.

Requirements:
- Scorecard dataclasses for phase metrics.
- Compute scores for: authority_gating, branch_verification, capsule_transfer, contract_settlement, instrument_reuse, market_reputation.
- benchmarks/bench_ai_native.py prints JSON summary and PASS lines.
- Tests cover scoring thresholds and JSON output helper.

Output full file blocks only, then === DONE ===
