id: DS-047
title: AI-native conformance suite

Implement conformance tests/spec export for external implementations.

Modify ONLY:
- src/agent_environment_lab/ai_native/conformance.py
- docs/AI_NATIVE_CONFORMANCE.md
- tests/test_ai_native_conformance.py

Use stdlib only.

Requirements:
- ConformanceCase dataclass.
- Export required primitive list and minimal expected behaviors.
- Build cases for intent, capsule, capability, contract, branch, verifier, market, ledger.
- tests assert docs include all primitives and case export is JSON serializable.

Output full file blocks only, then === DONE ===
