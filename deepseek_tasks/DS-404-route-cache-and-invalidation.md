# DS-404: route cache and invalidation

You are implementing one bounded slice of the AI-native substrate.

Wave: Performance Scale And Locality, DS-401 To DS-410
Wave goal: make the substrate scale without becoming slow ceremonial middleware.
Question this task helps answer: can AI-native safety, proof, and portability survive large workloads?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/route_cache_and_invalidation.py`
- `tests/test_ai_native_route_cache_and_invalidation.py`

Task requirements:
- Cache route decisions by capability, cost, latency, reputation, privacy, and policy with invalidation triggers.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
