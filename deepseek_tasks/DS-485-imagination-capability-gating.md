# DS-485: imagination capability gating

You are implementing one bounded slice of the AI-native substrate.

Wave: Imagination Over Possible Worlds, DS-481 To DS-490
Wave goal: synthesize plausible futures the substrate hasn't observed, evaluate them against goals, prune via salience. Builds on Counterfactual but is broader — counterfactual rolls out interventions on observed states; imagination generates hypothetical states from priors.
Question this task helps answer: can the substrate plan over open-ended horizons by generating plausible futures it has not yet seen?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/imagination_capability_gating.py`
- `tests/test_ai_native_imagination_capability_gating.py`

Task requirements:
- Generation limited by `imagination:generate` capability with branch-count caveat.
- Memory writes require `memory:write` and `imagination:commit`.
- Add tests for capability enforcement.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
