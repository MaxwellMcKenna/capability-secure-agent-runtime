# DS-553: intent_lang type system

You are implementing one bounded slice of the AI-native substrate.

Wave: Intent Domain-Specific Language, DS-551 To DS-560
Wave goal: build a real DSL for substrate-native programs. Grammar, parser, AST, type checker, compiler to intent dependency graph. Substrate-native programs are written in this language, not Python.
Question this task helps answer: can substrate operations be expressed in a language designed for them, not retrofitted onto Python?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/intent_lang_type_system.py`
- `tests/test_ai_native_intent_lang_type_system.py`

Task requirements:
- Type checker for capability scopes, belief confidence ranges, verifier attestations.
- Add tests for valid and invalid programs.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
