# Agent Environment Lab

## What this is

A working test lab and prototype for an **agent-native environment** — a
semantic, branchable, verifiable workspace layer that sits ABOVE existing
tools (not a new OS) and lets AI agents operate more naturally than they
can on human-designed software.

The thesis: agents fail not because models are weak, but because human
software (pixels, transient state, irreversible actions) is hostile to how
agents work. This environment gives them semantic objects, branching
simulation, policy verification, and bounded authority instead.

## Project status (as of April 12, 2026)

**Phase 2 in progress**: persistent runtime is operational.

All 9 steps of the original build order are COMPLETE:
1. ✅ Canonical object model (Entity, Action, Plan, WorldState)
2. ✅ Action algebra (8 action schemas: mark_triaged, create_task, request_approval, add_internal_note, draft_reply, send_reply, schedule_meeting, schedule_alternate)
3. ✅ Branching runtime (BFS planner with state branching via deepcopy)
4. ✅ Verifier framework (13 policy rules in policies.md / policies.py)
5. ✅ Simulator (simulate_plan with bounce detection + compensation)
6. ✅ Baseline agents (naive heuristic + LLM baselines via Opus and Haiku)
7. ✅ A/B harness (three-way comparison with variance measurement)
8. ✅ Shadow mode (compared environment proposals vs human decisions on closed GitHub issues — 82% agreement)
9. ✅ Gated live writes (environment autonomously triaged 5 GitHub issues with labels + comments)

## Key experimental findings

- Environment crushes naive baselines by 19–46 points
- Environment's edge vs Opus (frontier LLM): 0–7.3 points, largest on multi-step scenarios
- Environment's edge vs Haiku (weaker model): 0–11 points, grows as model quality decreases
- "Search over futures" is the decisive advantage: planner simulates actions, observes intermediate outcomes, adapts — something no one-shot LLM call can do (+7.3 vs Opus on bouncing email scenario)
- Haiku shows dramatically higher variance than Opus (stdev 7.95 vs 0.00 on injection)
- Both Opus and Haiku refused prompt injection 5/5 times, but environment provides structural (not empirical) safety
- **Cross-adapter identity resolution changes planning decisions**: when the resolver links a CRM deal and support ticket to the same person, the winning plan changes (+5.0 points, structurally different plan that documents the cross-context relationship). Proven via A/B: `run_cross_context.py`

Full findings: `experiments/findings.md`
Quantified thesis: `../../AgentNativeEnvironmentResearch/confidence-and-open-questions.md` (updated with [DATA] tags)

## Key files

### Core environment (generic framework)
- `src/agent_environment_lab/models.py` — Entity, Action, Plan, WorldState dataclasses
- `src/agent_environment_lab/action_def.py` — ActionDefinition + ActionRegistry (adapter-extensible action algebra)
- `src/agent_environment_lab/simulator.py` — WorldState with branching + simulate_plan (delegates to registry)
- `src/agent_environment_lab/planner.py` — compositional BFS planner (uses registry or legacy schemas)
- `src/agent_environment_lab/policies.py` — 14 policy rules as pure functions of PolicyContext
- `src/agent_environment_lab/baselines.py` — naive raw-action baseline
- `src/agent_environment_lab/scenarios.py` — 6 test scenarios
- `src/agent_environment_lab/sensitivity.py` — weight perturbation sweep
- `src/agent_environment_lab/run_log.py` — JSONL experiment logging

### Domains (pluggable, adapter-contributed)
- `src/agent_environment_lab/domains/triage/actions.py` — 9 ActionDefinitions (mark_triaged, create_task, draft_reply, etc.)
- `src/agent_environment_lab/domains/sales/actions.py` — 5 ActionDefinitions (advance_deal, schedule_followup, flag_at_risk, draft_proposal, log_touchpoint)
- CRMAdapter contributes triage actions + policies, SalesPipelineAdapter contributes sales actions + policies
- Multi-domain: both run on the same runtime, same CRM, 14 actions + up to 18 policies in one registry

### Persistent runtime (Phase 2)
- `src/agent_environment_lab/event_store.py` — append-only JSONL event log + replay
- `src/agent_environment_lab/adapters.py` — adapter protocol + CRM/GitHub/Fixture wrappers
- `src/agent_environment_lab/runtime.py` — persistent runtime: poll → diff → plan → stage/commit
- `src/agent_environment_lab/identity.py` — cross-adapter identity resolution (email, username, name matching)
- `src/agent_environment_lab/learning.py` — learning loop: outcome observation → policy weight adjustment
- `src/agent_environment_lab/policy_registry.py` — dynamic policy registration from adapters + core policies
- `run_persistent.py` — entry point for persistent runtime (--once for single tick, default continuous)

### Adapters (real data sources)
- `src/agent_environment_lab/crm_db.py` — SQLite mini-CRM schema + seed data
- `src/agent_environment_lab/crm_adapter.py` — SQLite → Entity mirror + commit
- `src/agent_environment_lab/github_adapter.py` — GitHub REST API → Entity mirror
- `src/agent_environment_lab/google_auth.py` — Google OAuth2 token management + setup flow
- `src/agent_environment_lab/gmail_adapter.py` — Gmail API → Entity mirror + mark-as-read commit
- `src/agent_environment_lab/calendar_adapter.py` — Google Calendar API → Entity mirror (meetings + pending invites)

### Runners
- `run_llm_comparison.py` — three-way comparison (naive / LLM / semantic) with variance
- `run_crm_pipeline.py` — end-to-end CRM: mirror → plan → verify → commit to SQLite
- `run_github_pipeline.py` — GitHub issues triage (read-only)
- `run_shadow_mode.py` — compare environment proposals vs human decisions on closed issues
- `run_live_writes.py` — gated live writes to GitHub via gh CLI
- `run_cross_context.py` — A/B proof: identity resolution changes planning decisions
- `run_learning_demo.py` — learning loop demo: weights evolve from outcome observations
- `generate_review.py` — HTML review page (visual, not part of core architecture)
- `score_haiku.py` — Haiku vs Opus model-tier comparison

### Experiments
- `experiments/findings.md` — interpretive log of all experiments (newest at top)
- `experiments/runs.jsonl` — raw run data
- `experiments/llm_samples/` — 25 Opus + 5 Haiku sample plans as JSON
- `experiments/analyze.py` — read-only aggregator over runs.jsonl

### Data
- `data/crm.db` — SQLite CRM (recreate with `run_crm_pipeline.py --reset`)
- `data/events.jsonl` — persistent runtime event log (entity arrivals, cycles, commits)
- `data/review.html` — generated review page
- `policies.md` — human-readable policy document (13 rules)

## VM setup

- Ubuntu 25.10 ARM64 in UTM at `192.168.64.8`
- SSH key auth works: `ssh max@192.168.64.8`
- Project mirror: `~/agent-lab/projects/agent-environment-lab/`
- Sync command: `rsync -av --delete --exclude __pycache__ --exclude .git --exclude "*.db*" "/Users/max/Documents/New project/agent-environment-lab/" max@192.168.64.8:~/agent-lab/projects/agent-environment-lab/`

## Running the lab

All commands from the project root:
```
PYTHONPATH=src python3 run_llm_comparison.py          # LLM baseline comparison
PYTHONPATH=src python3 run_crm_pipeline.py --reset    # CRM end-to-end
PYTHONPATH=src python3 run_github_pipeline.py         # GitHub read-only triage
PYTHONPATH=src python3 run_shadow_mode.py             # Shadow mode comparison
PYTHONPATH=src python3 run_live_writes.py             # Gated live writes to GitHub
PYTHONPATH=src python3 experiments/analyze.py         # Aggregate run statistics
PYTHONPATH=src python3 run_persistent.py --once       # Single tick: poll, plan, print
PYTHONPATH=src python3 run_persistent.py              # Continuous persistent runtime
PYTHONPATH=src python3 run_persistent.py --once --auto-commit-threshold 99  # Stage for review
PYTHONPATH=src python3 run_persistent.py --once --gmail --calendar          # With Google adapters
PYTHONPATH=src python3 -m agent_environment_lab.google_auth                 # One-time Google OAuth setup
```

## Research base

Located at `/Volumes/CrucialX9/AgentNativeEnvironmentResearch/`:
- `README.md` — project orientation + experimental lab reference
- `research-map.md` — 7 research lineages synthesized
- `architecture-implications.md` — 6 subsystems, 6 design principles
- `confidence-and-open-questions.md` — thesis claims with [DATA] tags from experiments
- `evaluation-and-simulation-plan.md` — the 9-step build order (all complete)
- `wrong-turns.md` — 10 strategic mistakes to avoid
- `source-index.md` — curated reading list

## What's next

The evaluation phase is complete. Next phase is building the real environment:

1. ✅ **Persistent runtime** — long-running process that holds world model in memory, polls adapters, plans on new items, stages or auto-commits based on score threshold, persists all state to event log with full replay
2. ✅ **Identity resolution** — cross-adapter person matching by email, username, and name; entities enriched with _person_id linking CRM contacts to GitHub users etc.
3. ✅ **Gmail + Calendar adapters** — Gmail inbox polling (unread messages → Entity), Google Calendar polling (upcoming events + pending invites → Entity), shared OAuth2 token management. Setup: `PYTHONPATH=src python3 -m agent_environment_lab.google_auth`
4. ✅ **Cross-context policy** — `escalate_cross_context_items` rule uses identity resolution to change planning decisions (+5.0 points, structurally different winner plan). Proven via A/B in `run_cross_context.py`
5. ✅ **Learning loop** — outcome observations (success/bounce/no_response) adjust policy weights via EMA. Weights persist to `data/weights.json`, loaded on startup, applied to all future planning cycles
6. ✅ **Extensible action algebra** — ActionDefinition + ActionRegistry. Adapters define their own actions (schema + effect), registered at runtime. Triage domain extracted as first pluggable domain. All 6 scenarios verified identical through both legacy and registry paths
7. ✅ **Dynamic policy registry** — PolicyRegistry collects rules from adapters. Core policies (bounded plans, latency, cross-context) always present. Domain policies (triage or sales) contributed by adapters. Sales domain scores 14-22 with its own 4 policies, zero triage policies loaded
8. ✅ **Second domain (sales pipeline)** — 5 actions (advance_deal, schedule_followup, flag_at_risk, draft_proposal, log_touchpoint) + 4 policies (pipeline progress, stale followup, high-value flagging, no premature close). Proves the architecture is general: zero framework changes to add a new domain

## Working preferences

- Run commands via Bash, don't give copy-paste instructions
- Drive execution, explain after
- The user (Max) prefers momentum over perfection
- Codex (another AI) has also worked on this project in separate sessions
- This is an ENVIRONMENT layer, NOT an operating system (the research docs explicitly warn against building an OS)
