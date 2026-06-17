id: DS-027
title: Mesh router

Implement a local mesh router that chooses peer agents by capability/reputation/cost.

Modify ONLY:
- src/agent_environment_lab/ai_native/mesh_router.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_mesh_router.py

Use stdlib only and existing PeerRegistry/ReputationLedger/AgentMarket if available.

Requirements:
- Dataclasses: RouteRequest, RouteCandidate, RouteDecision.
- MeshRouter.route(request) ranks peers by matching capability, reputation score, listing price, and reachable status.
- Deterministic ranking and explainable scores.
- Tests with fake peers/reputation/listings: best peer chosen, unreachable skipped, no match returns denied decision.

Output full file blocks only, then === DONE ===
