id: DS-026
title: Peer discovery and agent cards

Implement local peer discovery using signed-ish agent cards.

Modify ONLY:
- src/agent_environment_lab/ai_native/peer_discovery.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_peer_discovery.py

Use stdlib only.

Requirements:
- Dataclasses: AgentCard, PeerRecord.
- AgentCard fields: agent_id, display_name, endpoint, capabilities, public_metadata, created_at, signature.
- HMAC signing with shared test secret is enough for v0.
- PeerRegistry SQLite-backed: publish_card, import_card, get/list/find_by_capability, mark_unreachable.
- Export card as /.well-known/agent-card.json style dict.
- Tests: sign/verify, import/list/persistence, find capability, reject bad signature.

Output full file blocks only, then === DONE ===
