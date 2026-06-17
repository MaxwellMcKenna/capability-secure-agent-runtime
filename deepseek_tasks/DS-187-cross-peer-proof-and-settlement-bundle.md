# DS-187: cross-peer proof and settlement bundle

You are implementing one bounded slice of the AI-native substrate.

Wave: Distributed Private Mesh Scale, DS-181 To DS-190
Wave goal: make private meshes behave like one substrate under failure.
Question this task helps answer: can multiple machines delegate, route, revoke, reconcile, and settle without centralizing all trust?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/cross_peer_proof_and_settlement_bundle.py`
- `tests/test_ai_native_cross_peer_proof_and_settlement_bundle.py`

Task requirements:
- Bundle contract, escrow, proof, verifier attestation, settlement, and events across peers.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
