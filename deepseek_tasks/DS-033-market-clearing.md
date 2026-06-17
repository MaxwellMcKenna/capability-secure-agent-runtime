id: DS-033
title: Market clearing and matching

Implement market matching over listings and bids.

Modify ONLY:
- src/agent_environment_lab/ai_native/market_clearing.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_market_clearing.py

Use stdlib only and AgentMarket/ReputationLedger if available.

Requirements:
- Dataclasses: MatchRequest, MatchResult.
- MarketClearingEngine ranks listings by capability match, price, verifier presence, reputation.
- Can auto-place bid on selected listing using AgentMarket.
- Tests: chooses cheapest among equal rep, chooses higher rep when configured, no listing returns failure.

Output full file blocks only, then === DONE ===
