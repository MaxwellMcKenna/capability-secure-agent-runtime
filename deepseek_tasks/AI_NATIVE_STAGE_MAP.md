# AI-Native DeepSeek Stage Map

This is the execution map for using DeepSeek as the implementation worker while Codex stays in the architect/reviewer role.

## Current Count

- 9 conceptual stages.
- 49 DeepSeek task IDs total when counting DS-002 through DS-050.
- 45 executable task IDs currently represented by task files in this directory: DS-006 through DS-050.
- DS-002 through DS-050 are complete and verified.
- The next 100% roadmap starts at DS-051 in `AI_NATIVE_100_PERCENT_ROADMAP.md`.

## Completed Foundation

- Stage 1, DS-002..DS-005: Intent Cells, State Capsules, Capability Wallets, persistence, attenuation.
- Stage 1B, DS-006..DS-012: Agent Port, Contract, Instruments, Shadow World, Affordance Miner, first local deal demo.
- Stage 2, DS-013..DS-015: Causal Ledger, Namespace, AIDaemon, Governance CLI, Instrument Forge.

## Completed Backlog

- Stage 3, DS-016..DS-020: HTTP ports, capsule transfer, market/reputation, HTTP daemon, mesh demo.
- Stage 4, DS-021..DS-025: verifier mesh, constraint field, commit protocol, authority audit, supervisor recovery.
- Stage 5, DS-026..DS-030: peer discovery, mesh router, capsule sync, attention scheduler, HTTP mesh demo.
- Stage 6, DS-031..DS-035: escrow ledger, dispute resolver, market clearing, cost model, economy demo.
- Stage 7, DS-036..DS-040: filesystem adapter, git adapter, device bus, command sandbox, old-world demo.
- Stage 8, DS-041..DS-045: eval harness, instrument evolution, capability graph, causal memory miner, self-improvement demo.
- Stage 9, DS-046..DS-050: benchmarks/scorecards, conformance suite, CLI entrypoint, docs/runbook, grand demo.

## Next Roadmap

The post-DS-050 roadmap is deliberately larger than the first buildout. It is
defined in `AI_NATIVE_100_PERCENT_ROADMAP.md` and maps DS-051 through DS-150
across:

- schema and protocol foundation
- local AI-native kernel
- capability and security hardening
- distributed mesh
- verification and commit semantics
- agent economy v1
- memory and self-improvement
- human command surface
- production packaging
- standards and ecosystem

## Historical Runner

The completed DS-016 through DS-050 batch was run from the VM repo root with:

```bash
tools/run_deepseek_ai_native_all_remaining.sh
```

That script runs DS-016 through DS-050 in order. The already-completed
DS-006 through DS-015 batches are intentionally not included in that script, so
the finished foundation does not get overwritten by a broad rerun.

Each DeepSeek response is saved under `logs/DS-*_response.txt`, and each task runs `./verify.sh` through `tools/deepseek_runner.py` before moving to the next task.

Future DS-051+ runners should be generated from
`AI_NATIVE_100_PERCENT_ROADMAP.md` in smaller waves, starting with DS-051
through DS-060.
