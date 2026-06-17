id: DS-018
title: Agent market and reputation ledger

Implement a local fake-credit market for AI-native capabilities.

Modify ONLY:
- src/agent_environment_lab/ai_native/market.py
- src/agent_environment_lab/ai_native/reputation.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_market.py
- tests/test_ai_native_reputation.py

Use stdlib only.

Market requirements:
- Classes:
  - MarketListing
  - MarketBid
  - MarketEvent
  - AgentMarket
- SQLite-backed.
- Listing fields:
  listing_id, seller_id, affordance_name, description, price, currency,
  required_capabilities, verifier, status, created_at, metadata.
- Bid fields:
  bid_id, listing_id, buyer_id, price, currency, status, created_at, metadata.
- Methods:
  - create_listing(...)
  - get_listing/require_listing/list_listings(status=None, seller_id=None)
  - place_bid(listing_id, buyer_id, price=None, currency=None, metadata=None)
  - accept_bid(bid_id)
  - reject_bid(bid_id, reason=None)
  - complete_bid(bid_id, proof=None, passed=True)
  - events(...)
- Fake credits only, no real money.

Reputation requirements:
- Classes:
  - ReputationRecord
  - ReputationLedger
- SQLite-backed.
- record(agent_id, event_type, score_delta, evidence=None, subject_ref="")
- score(agent_id) -> float
- history(agent_id) -> list
- summarize(agent_id) -> dict with score, successes, failures, total_events.
- Market complete_bid should optionally be usable with ReputationLedger but avoid hard dependency.

Tests:
- create/list listing
- bid lifecycle: placed -> accepted -> completed
- reject path
- reputation score and summary
- persistence across restart

Output full file blocks only.
=== DONE ===
