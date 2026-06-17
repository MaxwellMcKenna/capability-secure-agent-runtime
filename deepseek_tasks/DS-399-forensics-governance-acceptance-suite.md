# DS-399: forensics governance acceptance suite

You are implementing one bounded slice of the AI-native substrate.

Wave: Observability Forensics And Governance, DS-391 To DS-400
Wave goal: make the substrate inspectable after success, failure, attack, or dispute.
Question this task helps answer: can every important decision be reconstructed from events, proofs, policies, and authority?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/forensics_governance_acceptance_suite.py`
- `tests/test_ai_native_forensics_governance_acceptance_suite.py`

Task requirements:
- Test recorder, replay, trace queries, accountability, policy diff, incident packages, audit exports, and governance simulation.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
