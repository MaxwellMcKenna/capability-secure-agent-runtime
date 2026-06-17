id: DS-020
title: AI-native mesh demo

Build a stronger integrated demo: one daemon creates an intent and capsule,
another agent/market provider accepts work, transfers a capsule, runs a shadow
branch, registers an instrument, completes a fake-credit market bid, updates
reputation, and records causal ledger events.

Modify ONLY:
- run_ai_native_mesh_demo.py
- tests/test_ai_native_mesh_demo.py

Use stdlib only and existing ai_native modules.

Demo requirements:
- main() -> int
- Use TemporaryDirectory only; no network, no real money.
- Steps:
  1. Create requester AIDaemon and provider AIDaemon.
  2. Requester creates intent + capsule.
  3. Requester grants bounded capability.
  4. Provider creates market listing for "build_tested_instrument".
  5. Requester places bid, provider accepts.
  6. Transfer capsule from requester to provider through AgentPort/CapsuleTransferService.
  7. Provider uses InstrumentForge with fake provider to create a simple verified instrument.
  8. Provider submits/completes bid with proof.
  9. ReputationLedger records provider success.
  10. Requester imports returned capsule/provenance.
  11. Print PASS lines and final JSON summary.
- Test should assert:
  - main returns 0
  - a helper run_demo() returns summary dict
  - contract/bid completed
  - provider reputation > 0
  - instrument registered
  - capsule transfer happened

Output full file blocks only.
=== DONE ===
