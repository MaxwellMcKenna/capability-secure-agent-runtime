id: DS-043
title: Capability graph analytics

Implement a graph of capabilities, instruments, agents, and outcomes.

Modify ONLY:
- src/agent_environment_lab/ai_native/capability_graph.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_capability_graph.py

Use stdlib only.

Requirements:
- Dataclasses: CapabilityNode, CapabilityEdge.
- SQLite-backed directed graph.
- add_node, add_edge, neighbors, path_exists, shortest_path, rank_by_success.
- Edge types: created_by, verifies, uses, paid, failed, improved.
- Tests: graph paths, persistence, ranking.

Output full file blocks only, then === DONE ===
