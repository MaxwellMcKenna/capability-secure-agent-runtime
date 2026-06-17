# DS-487: open-ended horizon planning demo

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
- `src/agent_environment_lab/ai_native/open_ended_horizon_planning_demo.py`
- `tests/test_ai_native_open_ended_horizon_planning_demo.py`

Task requirements:
- Given an ambiguous intent, the engine generates 5+ branches of possible state evolutions, evaluates each against goals, recommends the highest-value branch.
- Add demo `run_imagination_demo.py`.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
