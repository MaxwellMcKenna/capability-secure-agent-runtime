# AI-Native Roadmap: M3 through M9 (post-DS-450)

Status: post-M2 execution plan (operative as of 2026-05-02)
Companion charter: `/Volumes/CrucialX9/Explore/strategic-analysis/18-roadmap-m3-through-m9.md`
Predecessors: `AI_NATIVE_100_PERCENT_ROADMAP.md` (M1), `AI_NATIVE_POST_M1_ROADMAP.md` (M2 if present)
Principle: DeepSeek implements; Codex/Claude architect and review.

## Ralph Loop Requirement

Every wave must start and end with a Ralph loop:
1. Reality: what would make this wave unimpressive or false?
2. Abstraction: what old-world concept is still hiding inside the design?
3. Leverage: what unlock becomes possible only because the substrate exists?
4. Protocol: what must become portable and testable?
5. Hardening: what security, economic, memory, or operational failure can kill it?

No wave is complete until `./verify.sh` passes AND the existential question is answered AND `docs/reviews/WAVE_<N>_RALPH_REVIEW.md` is written.

## Read This First

The M2 campaign (DS-251-450) finished the substrate plumbing. M3-M9 build the cathedral on top, then the standards moat, then the vertical wedge, then substrate-native intelligence, then cross-civilizational interop, then application dissolution, then hardware.

The five non-negotiable substrate properties remain: semantic, branchable, reversible, capability-bounded, verifiable.

The signature unlock remains: search-over-futures (+7.3 vs Opus on bouncing-email). Build for multi-step decisions with intermediate outcomes.

## Execution Rules

1. Every task must include tests.
2. Every new object must have schema, lifecycle, and event semantics.
3. Every side-effecting action must pass through a capability check.
4. Every state transition must emit a causal event.
5. Every protocol must include conformance tests.
6. Every network feature must include offline/local simulation tests.
7. Every economy feature must remain fake-credit until policy and compliance boundaries are explicit.
8. Every old-world adapter must be subordinate to the AI-native authority layer.
9. Every cognitive layer must integrate with capability-gated mcpfs paths.
10. No task may silently weaken existing tests.
11. Every wave must update or add conformance checks.
12. Every wave must state which old-world gravity trap it reduces.
13. Every wave must include at least one adversarial or failure-mode test.
14. Every wave must preserve a human-readable audit path.
15. Every wave must include a stop/go review before the next wave.

---

## Wave 50: Weak-Era Hardening, DS-451 To DS-460

Goal: lock invariants and capability checks at every side-effect call site for code written by the deprecated `deepseek-chat` model (DS-002 through DS-168). The cathedral cannot stand on a foundation where capability checks are missing and sandboxes leak.

Existential question: can the substrate's existing primitives be trusted as load-bearing for cognitive layers?

Old-world gravity reduced: silent-failure gravity. Test-passing scaffolding is replaced with enforced invariants.

DS-451: intent_cell hardening
- Add budget-validation invariants on every state transition.
- Add capability check at intent creation; reject intents without authority context.
- Add tests for budget exhaustion, unauthorized creation, and revocation propagation.

DS-452: capability_wallet enforcement
- Enforce expiry at access time, not only at issuance.
- Validate caveats on every invocation, not only on creation.
- Add tests for expired token denial, caveat-violation denial, and stale-grant denial.

DS-453: state_capsule provenance
- Add versioning, provenance chain validation, and signed artifact references.
- Reject capsules whose provenance chain has gaps or invalid signatures.
- Add tests for forged provenance, gap detection, and version skew.

DS-454: oldworld_filesystem sandbox hardening
- Prevent symlink and hardlink escape from the sandbox root.
- Add path normalization that resolves before allowlist check.
- Add tests for symlink escape attempts, hardlink-to-outside-root, and case-sensitivity tricks.

DS-455: agent_port_http authentication
- Require capability token validation at HTTP layer for every endpoint.
- Add rate limiting and TLS-required mode.
- Add tests for unauthenticated request denial, expired-token denial, and rate-limit enforcement.

DS-456: verifier_mesh sandboxing
- Add timeout enforcement on every verifier call.
- Add output capture limits and truncation.
- Add per-verifier resource bounds; isolate callable verifiers.
- Add tests for timeout enforcement, output bound, and resource exhaustion.

DS-457: causal_ledger query bounds
- Add query result size limits and pagination.
- Reject unbounded queries.
- Add tests for unbounded query rejection and pagination correctness.

DS-458: instrument_forge integrity
- Validate instrument signature, dependency manifest, and capability-binding before promotion.
- Reject instruments whose claimed effects exceed declared capabilities.
- Add tests for signature mismatch, dependency tampering, and capability overreach.

DS-459: side_effect_gateway uniform mediation
- Audit every side-effect entry point in M0/M1 modules; ensure each routes through `side_effect_gateway`.
- Add a conformance test that scans for direct side-effect calls bypassing the gateway.
- Document any intentional bypasses with policy reasoning.

DS-460: weak-era audit Ralph review
- Compile audit findings, fixed modules, and remaining concerns.
- Stop/go review for whether M3 cathedral can build on this foundation.
- Output: `docs/reviews/WAVE_50_RALPH_REVIEW.md` and `docs/reviews/WEAK_ERA_AUDIT.md`.

Exit criteria:
- All M0/M1 side-effect call sites are capability-gated.
- All sandboxes pass adversarial-escape tests.
- All ledger and verifier surfaces have resource bounds.
- WAVE_50 Ralph review recommends proceed before DS-461 begins.

---

## Wave 51: Theory-Of-Other-Minds, DS-461 To DS-470

Goal: model another agent's beliefs, goals, capabilities, and intentions as recursive belief structures with confidence and provenance. Required for negotiation, deception detection, and multi-agent coordination beyond simple message-passing.

Existential question: can an agent reason about what another agent thinks, including what that other agent thinks about this agent?

Old-world gravity reduced: stateless-counterparty gravity. Counterparty agents become persistent modeled minds, not opaque endpoints.

DS-461: tom_store schema
- Define `ToMBelief` as a content-addressed dataclass: subject_agent_id, proposition, confidence, evidence_sources, last_updated, parent_belief_id.
- SQLite-backed `ToMStore` with bitemporal versioning.
- Add tests for content-addressing, persistence, and confidence clamping.

DS-462: recursive belief structure
- Support nested ToM: agent A believes that agent B believes that agent A believes X.
- Bound recursion depth with explicit policy.
- Add tests for 1-deep, 2-deep, 3-deep recursion and depth-limit enforcement.

DS-463: ToM update mechanics
- Bayesian update on observed actions: when agent B does action X, update A's model of B's beliefs/goals.
- Integrate with causal_ledger: every observation that updates ToM emits an event.
- Add tests for action-driven update, evidence accumulation, and confidence decay.

DS-464: capability-gated ToM access
- Reading ToM about agent B requires capability `tom:read:agent_id=<B>`.
- Writing requires `tom:write:agent_id=<B>` and `policy:tom_write`.
- Add tests for unauthorized read/write denial.

DS-465: ToM contradiction detection
- Detect when a new observation contradicts current ToM model.
- Trigger reflection event on contradiction.
- Add tests for contradiction detection and reflection emission.

DS-466: ToM-driven negotiation primitive
- Use ToM to predict counterparty's reservation price, deadline pressure, alternative options.
- Compose with `auction.py` and `contract.py` for capability-bounded negotiation.
- Add tests for prediction-driven offer construction.

DS-467: deception detection via ToM
- Compare counterparty's stated beliefs/intentions against modeled beliefs/intentions.
- Flag mismatch above policy threshold; emit suspicion event.
- Add tests for honest counterparty (no flag) and deceptive counterparty (flag).

DS-468: ToM mcpfs integration
- Expose `/tom/<agent_id>` as a capability-gated mcpfs path.
- Reads return modeled beliefs with provenance; writes attenuated by capability.
- Add tests for mcpfs read/write through capability gate.

DS-469: ToM persistence across sessions
- Persist ToM state through agent restart, capsule transfer, and cross-machine handoff.
- Verify provenance chain survives serialization.
- Add tests for restart, transfer, and provenance preservation.

DS-470: WAVE_51 Ralph review
- Output: `docs/reviews/WAVE_51_RALPH_REVIEW.md`, `tests/test_ai_native_wave51_review.py`.
- Run wave-level integration test: two agents form ToM models of each other, negotiate a contract, detect deception in a third counterparty.

Exit criteria:
- ToMStore is bitemporal, content-addressed, capability-gated.
- Recursive ToM works to bounded depth with policy enforcement.
- Negotiation and deception-detection demos pass.
- WAVE_51 Ralph review recommends proceed.

---

## Wave 52: Constitution As Reasoning Layer, DS-471 To DS-480

Goal: build an actual constitutional reasoner. Wave 42 of M2 was titled "Constitutional AI Layer" but the task list was alignment-checking. This wave is principle elicitation, principle composition, principle conflict resolution, principle update lifecycle, and a recursive value-check that can hold contradictions and reason about them — not just gate on them.

Existential question: can the substrate hold contradictory principles and reason about which apply, when, and why?

Old-world gravity reduced: gate-as-reasoning gravity. Constitutional checks become a reasoning surface, not a binary blocker.

DS-471: principle schema
- Define `Principle` as content-addressed: id, statement, source_authority, scope, priority, retraction_status.
- SQLite-backed `ConstitutionStore` with bitemporal versioning.
- Add tests for content-addressing and bitemporal queries.

DS-472: principle elicitation
- Extract principles from human approval traces, policy violations, and reflection events.
- Confidence-weighted by frequency and source authority.
- Add tests for elicitation from synthetic traces.

DS-473: principle composition
- Combine multiple principles into a constraint set per intent.
- Resolve overlap, redundancy, and dependency.
- Add tests for composition correctness.

DS-474: principle conflict resolution
- Detect conflicting principles applied to the same intent.
- Resolve via priority, scope specificity, or escalation to human approval.
- Add tests for priority-driven, specificity-driven, and escalation cases.

DS-475: principle update lifecycle
- Add, revise, retract principles with explicit authority and audit trail.
- Migration when retracting an active principle: replay affected commits, verify policy still holds.
- Add tests for update lifecycle and replay-on-retraction.

DS-476: recursive value-check
- For a proposed action, recursively check downstream consequences against principles.
- Bound recursion depth.
- Add tests for clean action, conflicting action, and deep-tree-of-consequences action.

DS-477: contradiction reasoning
- When two principles directly contradict (rare but possible during update window), reason about which applies in the current context.
- Output a justification trace, not just a decision.
- Add tests for contradiction-with-resolution and contradiction-requiring-escalation.

DS-478: constitution mcpfs integration
- Expose `/constitution/principles`, `/constitution/conflicts`, `/constitution/justifications` as capability-gated paths.
- Add tests for mcpfs read/write through capability gate.

DS-479: constitutional check integration with side_effect_gateway
- Every commit consults constitution before passing through side_effect_gateway.
- Constitutional veto produces a structured reason, not just a denial.
- Add tests for veto with reason and approve with justification.

DS-480: WAVE_52 Ralph review
- Output: `docs/reviews/WAVE_52_RALPH_REVIEW.md`, `tests/test_ai_native_wave52_review.py`.
- Wave-level test: constitution holds three principles in tension, resolves an action that touches all three, produces a defensible justification.

Exit criteria:
- ConstitutionStore is bitemporal and capability-gated.
- Principle elicitation, composition, conflict resolution all work.
- Recursive value-check and contradiction reasoning produce justifications.
- WAVE_52 Ralph review recommends proceed.

---

## Wave 53: Imagination Over Possible Worlds, DS-481 To DS-490

Goal: synthesize plausible futures the substrate hasn't observed, evaluate them against goals, prune via salience. Builds on Counterfactual but is broader — counterfactual rolls out interventions on observed states; imagination generates hypothetical states from priors.

Existential question: can the substrate plan over open-ended horizons by generating plausible futures it has not yet seen?

Old-world gravity reduced: observed-state gravity. Planning expands beyond what has happened.

DS-481: imagination_engine schema
- `ImaginedWorld` as content-addressed: prior_state_id, hypothesis_seed, generated_state, confidence, goal_evaluation.
- SQLite-backed store; integrates with bitemporal memory.

DS-482: hypothesis generation
- Sample plausible state extensions from prior beliefs and learned distributions.
- Bound generation by capability and resource budget.
- Add tests for sampling correctness and budget enforcement.

DS-483: imagination-counterfactual integration
- Imagined worlds feed into counterfactual rollout for action evaluation.
- Counterfactual outcomes update imagination priors.
- Add integration tests.

DS-484: salience-driven pruning
- Use salience layer (built next wave) to prune low-relevance imagined worlds.
- Until wave 54, use a stub salience scorer.
- Add tests for pruning correctness.

DS-485: imagination capability gating
- Generation limited by `imagination:generate` capability with branch-count caveat.
- Memory writes require `memory:write` and `imagination:commit`.
- Add tests for capability enforcement.

DS-486: imagined-world verification
- Imagined worlds with high goal-evaluation get queued for shadow-execution before commit.
- Integrates with verifier mesh for plausibility checks.
- Add tests for verification flow.

DS-487: open-ended horizon planning demo
- Given an ambiguous intent, the engine generates 5+ branches of possible state evolutions, evaluates each against goals, recommends the highest-value branch.
- Add demo `run_imagination_demo.py`.

DS-488: imagination mcpfs integration
- Expose `/imagination/branches/<intent_id>` as capability-gated path.
- Add tests.

DS-489: imagination diversity enforcement
- Avoid mode collapse: enforce minimum branch diversity via reasoning-trace divergence.
- Add tests for diversity floor.

DS-490: WAVE_53 Ralph review
- Output: `docs/reviews/WAVE_53_RALPH_REVIEW.md`, `tests/test_ai_native_wave53_review.py`.

Exit criteria:
- Imagination generates bounded, capability-gated, diverse plausible worlds.
- Integration with counterfactual and (stub) salience works.
- Open-ended planning demo produces a defensible decision.

---

## Wave 54: Salience And Attention, DS-491 To DS-500

Goal: rank beliefs, goals, events, and imagined worlds by relevance to active intents, novelty, risk, and deadline pressure. Required for any agent operating in high-volume contexts.

Existential question: can the substrate decide what matters right now without exhausting compute on irrelevant context?

Old-world gravity reduced: log-everything gravity. Information becomes ranked by relevance, not flat.

DS-491: salience_score schema
- `SalienceScore` over (item_id, item_kind, intent_id, score, factors_breakdown).
- Persisted with bitemporal versioning.

DS-492: salience scoring engine
- Score by: goal-relevance, novelty, risk, deadline-pressure, counterparty-importance.
- Composable factor weights.
- Add tests for each factor.

DS-493: attention scheduler integration
- Replace round-robin in `attention_scheduler.py` with salience-weighted scheduling.
- Add tests for scheduler behavior under varying salience.

DS-494: salience-driven imagination pruning
- Replace stub from DS-484 with real salience scorer.
- Add integration tests.

DS-495: salience-driven memory query
- Memory query planner uses salience to rank results.
- Add tests for query ranking.

DS-496: salience capability gating
- Salience write requires `salience:update` capability with intent_id caveat.
- Add tests.

DS-497: salience policy adjustment
- Salience weights adjustable via policy_engine; capability-gated.
- Add tests for policy-driven adjustment.

DS-498: salience explainability
- Every salience score returns factor breakdown for audit.
- Add tests for breakdown completeness.

DS-499: salience mcpfs integration
- Expose `/salience/items?intent=<id>` as capability-gated path.
- Add tests.

DS-500: WAVE_54 Ralph review
- Output: `docs/reviews/WAVE_54_RALPH_REVIEW.md`, `tests/test_ai_native_wave54_review.py`.

Exit criteria:
- Salience scoring engine with factor breakdown works.
- Attention scheduler uses salience.
- Imagination uses real salience for pruning.
- Memory query uses salience for ranking.

---

## Wave 55: Curiosity And Exploration, DS-501 To DS-510

Goal: drive information-seeking when belief uncertainty is high. Use MetaCog's knowledge gaps to schedule exploratory actions, balance exploitation/exploration, and integrate with verifier mesh to prove value of curiosity-driven discoveries.

Existential question: can the substrate close its own knowledge gaps without human prompting?

Old-world gravity reduced: passive-system gravity. The substrate proactively learns.

DS-501: curiosity_signal schema
- `CuriositySignal` from belief uncertainty, goal-blocking knowledge gaps, contradicted ToM.
- Priority-ranked queue.

DS-502: exploration scheduler
- Schedule exploratory actions when current intents are not high-priority.
- Bounded resource budget per exploration.
- Add tests for scheduling under varying priority.

DS-503: exploitation/exploration balance
- Tunable epsilon-greedy or upper-confidence-bound balance.
- Policy-driven; capability-gated.
- Add tests.

DS-504: curiosity-driven action capability
- Curiosity actions use attenuated capabilities: read-only by default, write only with `curiosity:commit` capability.
- Add tests for read/write distinction.

DS-505: discovery verification
- Curiosity-driven discoveries pass through verifier mesh before incorporation into beliefs.
- Add tests for verifier-validated and verifier-rejected discoveries.

DS-506: knowledge gap closure
- Track which gaps were closed by which curiosity actions.
- Update MetaCog reflection on closure.
- Add tests.

DS-507: curiosity capability gating
- `curiosity:explore` with budget caveat; `curiosity:commit` with verifier-attestation requirement.
- Add tests.

DS-508: curiosity ROI tracking
- Track value-produced per curiosity-action over time.
- Adjust exploration budget by ROI.
- Add tests.

DS-509: curiosity mcpfs integration
- Expose `/curiosity/gaps`, `/curiosity/actions`, `/curiosity/discoveries` as capability-gated paths.
- Add tests.

DS-510: WAVE_55 Ralph review
- Output: `docs/reviews/WAVE_55_RALPH_REVIEW.md`, `tests/test_ai_native_wave55_review.py`.

Exit criteria:
- CuriositySignal generation works from MetaCog gaps.
- Exploration scheduler runs bounded actions, gated, with verification.
- Closure tracking and ROI feedback loop functional.

---

## Wave 56: Wisdom And Long-Term Learning, DS-511 To DS-520

Goal: extract policy-level lessons from many episodes, distinguish durable patterns from situational noise, generate priors for future intents. Memory becomes learned wisdom, not just recall. Integrates with instrument evolution.

Existential question: can the substrate accumulate generalizable wisdom that improves outcomes on novel intents?

Old-world gravity reduced: episodic-memory gravity. Memory becomes pattern, not just record.

DS-511: wisdom_pattern schema
- `WisdomPattern` over (pattern_kind, scope, evidence_episodes, confidence, retraction_status).
- Bitemporal store.

DS-512: pattern extraction
- Mine causal_memory_graph for repeated cause-effect patterns above confidence threshold.
- Distinguish durable patterns (apply across contexts) from situational (apply in narrow scope).
- Add tests.

DS-513: pattern-driven priors
- New intents query wisdom for relevant priors before counterfactual rollout.
- Priors inform belief initialization, capability selection, verifier choice.
- Add tests for prior application.

DS-514: pattern retraction
- Retract patterns when contradicted by new evidence above policy threshold.
- Trigger replay of decisions that depended on retracted patterns.
- Add tests for retraction and replay.

DS-515: instrument-evolution integration
- Wisdom patterns inform which instruments to promote, which to retire.
- Bidirectional: instrument-evolution outcomes update wisdom.
- Add tests for promotion and retirement guided by wisdom.

DS-516: wisdom capability gating
- Read wisdom via `wisdom:read` capability with scope caveat.
- Write requires `wisdom:write` and verification attestation.
- Add tests.

DS-517: wisdom transfer across agents
- Agents can share wisdom patterns (with attribution and signature) via federated mesh.
- Receiving agent verifies pattern provenance before incorporation.
- Add tests for transfer and verification.

DS-518: wisdom ROI tracking
- Track outcome quality on intents that used wisdom priors vs. priors-free intents.
- Long-term metric for cathedral effectiveness.
- Add tests.

DS-519: wisdom mcpfs integration
- Expose `/wisdom/patterns?scope=<x>` as capability-gated path.
- Add tests.

DS-520: WAVE_56 Ralph review
- Output: `docs/reviews/WAVE_56_RALPH_REVIEW.md`, `tests/test_ai_native_wave56_review.py`.

Exit criteria:
- Pattern extraction from causal memory works.
- Priors applied to new intents, retraction with replay works.
- Instrument-evolution integrated with wisdom-guided promotion.

---

## Wave 57: Cognitive Layer Integration, DS-521 To DS-530

Goal: wire all cognitive layers into a coherent runtime. Belief ↔ Goal ↔ Causal ↔ Counterfactual ↔ Meta ↔ ToM ↔ Constitution ↔ Imagination ↔ Salience ↔ Curiosity ↔ Wisdom. Each layer queries and updates others through capability-gated paths.

Existential question: do the cognitive layers compose into a coherent reasoning runtime, or do they only work standalone?

Old-world gravity reduced: standalone-modules gravity. Cognitive layers operate as one mind, not eleven libraries.

DS-521: cognitive_runtime module
- Central orchestrator that exposes a single API for cognitive operations.
- Routes belief queries, goal updates, causal inferences, counterfactual rollouts to underlying layers.
- Add tests for routing correctness.

DS-522: layer-to-layer capability flow
- Each layer-to-layer interaction passes through capability gate.
- Capabilities composed at runtime per-intent.
- Add tests for capability propagation.

DS-523: cross-layer event causation
- Belief update can trigger goal revision, ToM update, salience re-score.
- Bounded cascade depth via policy.
- Add tests for cascade and depth limit.

DS-524: cognitive transaction
- Group related layer updates into atomic transactions; rollback on partial failure.
- Add tests for atomic success and rollback.

DS-525: cognitive observability
- Trace every cross-layer operation in causal_ledger.
- Add tests for trace completeness.

DS-526: end-to-end cognitive demo
- Single intent runs end-to-end: forms beliefs (DS-461 era L1), evaluates goals (L2), reasons causally (L3), simulates counterfactuals (L4), reflects via metacog (L5), models counterparty via ToM (L6), checks principles (L7), explores possible worlds (L8), prunes via salience (L9), curiosity-explores gaps (L10), applies wisdom priors (L11). Witnessed decision with provenance.
- Add `run_cognitive_runtime_demo.py`.

DS-527: cognitive runtime conformance
- Conformance suite validates that any agent using `cognitive_runtime` exposes all 11 layers.
- Add tests.

DS-528: cognitive runtime performance
- Benchmark end-to-end intent throughput; target <2s for typical decision.
- Add benchmark tests.

DS-529: cognitive runtime capability bundle
- Pre-defined capability bundles for common cognitive operations (e.g. "negotiate," "explore," "decide-with-explanation").
- Add tests.

DS-530: WAVE_57 Ralph review
- Output: `docs/reviews/WAVE_57_RALPH_REVIEW.md`, `tests/test_ai_native_wave57_review.py`.

Exit criteria:
- Cognitive runtime composes all 11 layers.
- End-to-end demo produces witnessed decision.
- Conformance and performance gates pass.

---

## Wave 58: Cognitive Observability And Introspection Surface, DS-531 To DS-540

Goal: expose cognitive state publicly. Lets external observers (humans, other substrates) see what an agent thinks. Becomes part of the public observability moat (M4).

Existential question: is the agent's cognitive state legible enough that external parties can audit and reason about it?

Old-world gravity reduced: opaque-model gravity. Cognitive state becomes inspectable.

DS-531: cognitive HTTP routes
- `GET /cognitive/beliefs?agent=<id>`, `/goals`, `/reflections`, `/tom/{agent}`, `/imagination/branches`, `/wisdom/patterns`.
- Capability-gated; pagination; rate-limited.

DS-532: introspection capability classes
- `cognitive:read:public` for non-sensitive state.
- `cognitive:read:full` for full state including beliefs about counterparties.
- Add tests for capability scope enforcement.

DS-533: cognitive state export format
- Standardized JSON schema for export, suitable for cross-substrate transfer.
- Add tests for round-trip export/import.

DS-534: cognitive trace replay
- Given an intent_id, replay the cognitive trace from causal_ledger.
- Useful for audit and debugging.
- Add tests.

DS-535: introspection privacy enforcement
- Apply privacy policy to cognitive exports: redact secrets, anonymize counterparties as policy requires.
- Add tests for redaction.

DS-536: cognitive diff
- Diff two snapshots of cognitive state; useful for tracking belief drift over time.
- Add tests.

DS-537: cognitive subscription
- WebSocket / SSE endpoint for live cognitive state updates.
- Capability-gated subscription.
- Add tests.

DS-538: cognitive observability conformance
- Tests verify external observer can reconstruct intent decision from exposed state.
- Add tests.

DS-539: cognitive observability docs
- `docs/AI_NATIVE_COGNITIVE_OBSERVABILITY.md` with API reference and examples.
- Add tests for doc-API alignment.

DS-540: WAVE_58 Ralph review
- Output: `docs/reviews/WAVE_58_RALPH_REVIEW.md`, `tests/test_ai_native_wave58_review.py`.

Exit criteria:
- Cognitive state queryable via HTTP with capability gates.
- Replay, diff, subscription work.
- Conformance and docs land.

---

## Wave 59: M3 Acceptance And Ralph Review, DS-541 To DS-550

Goal: validate the cathedral end-to-end. M3 acceptance demo: a single intent runs end-to-end through the cognitive runtime, generating beliefs, simulating counterfactuals, querying ToM about a counterparty, consulting constitution, exploring with curiosity, recording wisdom, producing witnessed decision.

Existential question: does the cathedral, as built, demonstrate substrate cognition that no LLM-plus-tools assembly can match?

Old-world gravity reduced: cherry-picked-demo gravity. M3 acceptance is end-to-end with provenance, not a curated highlight.

DS-541: M3 acceptance criteria definition
- `m3_acceptance_criteria.py`: each cognitive layer asserted present, integrated, capability-gated, observable.
- Add tests.

DS-542: M3 end-to-end mission suite
- A single high-stakes ambiguous intent runs through full cognitive runtime; trace captured.
- Multiple scenarios: negotiation, exploration, decision under uncertainty.
- Add tests.

DS-543: M3 cross-machine demo
- Run the M3 mission across two VM peers via federated mesh.
- Verifies cognitive state survives capsule transfer.
- Add tests.

DS-544: M3 hostile-environment demo
- Adversarial counterparty attempts to manipulate via prompt injection, deceptive ToM signals.
- Substrate's ToM, constitution, and verifier mesh defend.
- Add tests.

DS-545: M3 search-over-futures eval rerun
- Reproduce the original `+7.3 vs Opus on bouncing-email` finding with cognitive cathedral active.
- Target: meet or exceed +7.3.
- Add tests.

DS-546: M3 grand demo and failure report
- Comprehensive demo + honest report on what works, what doesn't, what's deferred.
- `m3_grand_demo_and_failure_report.py`.

DS-547: M3 moat metrics
- Update moat dashboard with M3 contributions: cognitive-trace corpus size, layer integration depth, cross-substrate reproducibility.
- Add tests.

DS-548: M3 acceptance suite
- Run full suite against criteria; produce structured pass/fail report.
- Add tests.

DS-549: post-M3 next plan stub
- Brief outline of M4 standards and public surface plan.
- Decision point: if M3 acceptance fails, pivot before M4.

DS-550: WAVE_59 Ralph review and M3 acceptance Ralph review
- Output: `docs/reviews/WAVE_59_RALPH_REVIEW.md`, `docs/reviews/M3_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m3_acceptance_review.py`.

Exit criteria:
- M3 acceptance criteria met or honest gap report.
- Search-over-futures eval reproduces or exceeds +7.3.
- Hostile-environment defense works.
- M3 acceptance Ralph review recommends proceed to M4.

---

## Wave 60: Intent Domain-Specific Language, DS-551 To DS-560

Goal: build a real DSL for substrate-native programs. Grammar, parser, AST, type checker, compiler to intent dependency graph. Substrate-native programs are written in this language, not Python.

Existential question: can substrate operations be expressed in a language designed for them, not retrofitted onto Python?

Old-world gravity reduced: imperative-language gravity. Intent becomes the unit of expression.

DS-551: intent_lang grammar
- EBNF grammar covering intent, belief, goal, capability, verifier, compensation, branch.
- `intent_lang/grammar.ebnf`.

DS-552: intent_lang parser
- Parse source text into AST.
- Error reporting with line/column.
- Add tests.

DS-553: intent_lang type system
- Type checker for capability scopes, belief confidence ranges, verifier attestations.
- Add tests for valid and invalid programs.

DS-554: intent_lang compiler
- Compile AST to intent dependency graph compatible with `intent_compiler.py`.
- Add tests.

DS-555: intent_lang stdlib
- Common patterns: branch-and-verify, negotiate, explore-bounded, rollback-on-failure.
- Add tests.

DS-556: intent_lang capability requirements
- Compiler emits required capability set per program.
- Add tests for capability emission.

DS-557: intent_lang round-trip
- Decompile intent dependency graph back to readable source.
- Useful for audit and debugging.
- Add tests.

DS-558: intent_lang docs and examples
- `docs/INTENT_LANG_SPEC.md` with grammar, semantics, examples.

DS-559: intent_lang training corpus prep
- Capture compiler traces for future substrate-native model training.
- Add tests for trace capture.

DS-560: WAVE_60 Ralph review
- Output: `docs/reviews/WAVE_60_RALPH_REVIEW.md`, `tests/test_ai_native_wave60_review.py`.

Exit criteria:
- Grammar, parser, type checker, compiler, decompiler work.
- Stdlib covers common patterns.
- Docs and examples published.

---

## Wave 61: Public Causal Ledger Export, DS-561 To DS-570

Goal: expose causal ledger publicly. First day of accreted public history.

Existential question: can outside parties verify substrate operating history without privileged access?

Old-world gravity reduced: private-log gravity. History becomes public infrastructure.

DS-561: public ledger HTTP endpoint
- `GET /public/ledger/events?since=<ts>` streaming JSONL.
- Pagination, rate limit.

DS-562: anonymization layer
- Capability hashing, agent_id obfuscation per privacy policy.
- Configurable per tenant.
- Add tests.

DS-563: RSS/Atom feed
- Daily digest of capability invocations, proofs, notable events.
- Add tests.

DS-564: IPFS-pinned daily digest
- Immutable historical record pinned to IPFS daily.
- Add tests for digest generation.

DS-565: archive query API
- Query historical ledger by date range, capability class, outcome.
- Add tests.

DS-566: ledger integrity proofs
- Merkle tree over ledger; proofs that any event is in the ledger.
- Add tests.

DS-567: public ledger dashboard
- Read-only HTML view of recent events.
- Useful for transparency.

DS-568: ledger access capability classes
- `ledger:read:public` (anonymized), `ledger:read:internal` (full).
- Add tests.

DS-569: ledger conformance
- Tests verify ledger exports are deterministic, complete, anonymized correctly.
- Add tests.

DS-570: WAVE_61 Ralph review
- Output: `docs/reviews/WAVE_61_RALPH_REVIEW.md`, `tests/test_ai_native_wave61_review.py`.

Exit criteria:
- Public ledger streams events with anonymization.
- IPFS digest, RSS feed, dashboard live.
- Integrity proofs validate.

---

## Wave 62: Public Marketplace HTTP, DS-571 To DS-580

Goal: marketplace becomes publicly addressable, discoverable, transactable.

Existential question: can outside contributors publish instruments to the marketplace without privileged access?

Old-world gravity reduced: app-store gravity. Marketplace is open, gated only by capability.

DS-571: marketplace HTTP catalog
- `GET /marketplace/instruments`, `/verifiers` with filtering, pagination.

DS-572: marketplace publish endpoint
- `POST /marketplace/listings` capability-gated, with provenance signature.

DS-573: marketplace auction endpoint
- `POST /marketplace/auctions/{id}/bid`, capability-gated with budget caveat.

DS-574: marketplace search
- Full-text + capability-shape search over instruments and verifiers.

DS-575: marketplace listing schema validation
- Reject malformed listings before they touch storage.
- Add tests.

DS-576: marketplace reputation surfacing
- Each listing shows verifier mesh reputation.
- Add tests.

DS-577: marketplace deployment
- Deploy to public test domain `marketplace.<your-domain>`.
- Capability-gated admin operations.

DS-578: marketplace developer onboarding flow
- Capability issuance for new contributors, sandbox limits.
- Add tests.

DS-579: marketplace conformance
- Tests verify listings round-trip through HTTP, validation, and storage.
- Add tests.

DS-580: WAVE_62 Ralph review
- Output: `docs/reviews/WAVE_62_RALPH_REVIEW.md`, `tests/test_ai_native_wave62_review.py`.

Exit criteria:
- Marketplace publicly addressable, capability-gated.
- Outside contributors can publish (5+ within 90 days).
- Reputation surfaces on listings.

---

## Wave 63: Verifier Mesh Public Credit Bureau, DS-581 To DS-590

Goal: verifier reputation accretes publicly. After a year, defensible.

Existential question: can the trust graph of agent civilization be built on substrate-native attestations?

DS-581: verifier reputation schema
- Score, dispute_rate, response_time, attestation_diversity per verifier.

DS-582: reputation HTTP endpoints
- `GET /reputation/verifier/{id}` public; capability-gated write.

DS-583: reputation accretion logic
- Update reputation on every verifier attestation, with provenance.

DS-584: reputation anti-gaming
- Detect collusion, sybil, attestation-laundering.
- Add tests for adversarial scenarios.

DS-585: reputation portability
- Verifier can export reputation chain for verification on another substrate.
- Add tests.

DS-586: reputation appeals
- Verifier can dispute a reputation event with evidence.
- Add tests.

DS-587: reputation queries
- Query verifiers by capability class, reputation threshold, geographic policy zone.
- Add tests.

DS-588: reputation dashboard
- Public read-only view of top verifiers.

DS-589: reputation conformance
- Tests verify reputation is deterministic, anti-gaming holds, portability works.
- Add tests.

DS-590: WAVE_63 Ralph review
- Output: `docs/reviews/WAVE_63_RALPH_REVIEW.md`, `tests/test_ai_native_wave63_review.py`.

Exit criteria:
- Verifier reputation public, accretive, anti-gaming.
- Portability and queries work.

---

## Wave 64: SEP Iteration And Standards-Body Engagement, DS-591 To DS-600

Goal: post-Phase-0-feedback iteration on SEP_OCAP. Ship v0.2. File companion SEPs for intent envelope, capsule format, proof envelope.

Existential question: can the substrate's primitives become standards rather than private formats?

DS-591: SEP_OCAP v0.2
- Address feedback from Phase 0 filing; iterate spec.
- `docs/SEP_OCAP_V02.md`.

DS-592: SEP intent envelope
- Standards proposal for intent envelope format.
- `docs/SEP_INTENT_ENVELOPE.md`.

DS-593: SEP capsule format
- Standards proposal for state capsule format.
- `docs/SEP_CAPSULE_FORMAT.md`.

DS-594: SEP proof envelope
- Standards proposal for proof envelope format.
- `docs/SEP_PROOF_ENVELOPE.md`.

DS-595: reference implementations
- Reference impls for each SEP shipped as separate, cleanly licensed packages.
- Add tests.

DS-596: SEP conformance vectors
- Test vectors that any third-party impl must pass.
- Add tests.

DS-597: SEP cross-impl matrix
- Track third-party implementations and their conformance status.
- Add tests.

DS-598: standards engagement docs
- Track meeting notes, feedback, iteration plan in `docs/standards-log/`.

DS-599: SEP submission to neutral body
- Once enough adopters, submit to W3C, IETF, or MCP working group equivalent.
- Add tests for submission completeness.

DS-600: WAVE_64 Ralph review
- Output: `docs/reviews/WAVE_64_RALPH_REVIEW.md`, `tests/test_ai_native_wave64_review.py`.

Exit criteria:
- 4 SEPs at v0.2+ shipped.
- Reference implementations and conformance vectors public.
- Engagement log shows sustained working-group activity.

---

## Wave 65: Conformance Runner Public Release, DS-601 To DS-610

Goal: third parties can self-certify integration via conformance runner.

DS-601: conformance runner CLI
- Standalone Python package + Docker image.

DS-602: GitHub Action wrapper
- One-line CI integration for third parties.

DS-603: conformance badge generation
- Successful conformance produces a public badge URL.

DS-604: conformance test corpus
- Versioned test corpus shipped with the runner.

DS-605: conformance report format
- Machine-readable JSON; human-readable HTML.

DS-606: conformance dashboard
- Public registry of conformant third parties.

DS-607: conformance versioning
- Multiple conformance levels (basic, intermediate, full).

DS-608: conformance dispute resolution
- Process for challenging conformance claims.

DS-609: conformance docs
- `docs/CONFORMANCE_GUIDE.md`.

DS-610: WAVE_65 Ralph review
- Output: `docs/reviews/WAVE_65_RALPH_REVIEW.md`, `tests/test_ai_native_wave65_review.py`.

Exit criteria:
- Conformance runner shipped as Docker, CLI, GitHub Action.
- 3+ third-party integrations recorded.

---

## Wave 66: Bitemporal Civilizational Memory v1, DS-611 To DS-620

Goal: public-facing knowledge layer with provenance, witnesses, retraction history. Position to research lab and journalism outlet.

DS-611: civilizational memory schema
- Public claims with provenance, witnesses, retraction status.

DS-612: claims HTTP API
- `GET /claims?subject=...`, `POST /claims` capability-gated.

DS-613: provenance chain validation
- Validate every claim has signed provenance.
- Add tests.

DS-614: retraction protocol
- Retract claims with audit trail; replay affected dependent claims.
- Add tests.

DS-615: witness aggregation
- Multiple witnesses per claim raise confidence.
- Add tests.

DS-616: claim search
- Full-text + provenance-graph search.

DS-617: claim subscription
- Subscribe to subject; get update events.

DS-618: research-lab integration kit
- `packs/research_lab.md` with onboarding for first research lab user.

DS-619: journalism integration kit
- `packs/journalism.md` with onboarding for first journalism outlet user.

DS-620: WAVE_66 Ralph review
- Output: `docs/reviews/WAVE_66_RALPH_REVIEW.md`, `tests/test_ai_native_wave66_review.py`.

Exit criteria:
- Public claims layer with provenance, retraction, witnesses.
- 1+ outside-the-lab user.

---

## Wave 67: Vertical Wedge Domain Selection And Adapter Build, DS-621 To DS-630

Goal: pick CRM+email+notes (recommended) or alternate; build production-grade adapters.

DS-621: domain commitment
- `docs/VERTICAL_DOMAIN_DECISION.md` with explicit pick and rationale.

DS-622: HubSpot adapter
- Read, draft, branch, simulate-outcome, commit-with-witnessed-evidence.
- Capability-gated.
- Add tests.

DS-623: Pipedrive adapter (alternate)
- Same capability surface; switchable per tenant.
- Add tests.

DS-624: Gmail adapter for vertical
- Substrate-grade Gmail capability bindings.
- Add tests.

DS-625: Google Docs adapter
- Read, draft, branch on docs.
- Add tests.

DS-626: vertical capability bundles
- Pre-defined bundles for common CRM workflows.
- Add tests.

DS-627: vertical onboarding flow
- Stripe-gated, capability-issued onboarding.
- Add tests.

DS-628: vertical sandbox
- Per-customer isolated namespace.
- Add tests.

DS-629: vertical conformance
- Tests verify each adapter respects substrate properties.
- Add tests.

DS-630: WAVE_67 Ralph review
- Output: `docs/reviews/WAVE_67_RALPH_REVIEW.md`, `tests/test_ai_native_wave67_review.py`.

Exit criteria:
- Adapters live, capability-gated.
- Onboarding flow works end-to-end.

---

## Wave 68: Domain-Specific Verifiers, DS-631 To DS-640

Goal: verifier suite for CRM workflows. The substrate's signature mechanism in production.

DS-631: deal-stage-correctness verifier
- Reject stage transitions that violate domain logic.
- Add tests.

DS-632: outreach-quality verifier
- Score outreach drafts by substrate-defined quality bar.
- Add tests.

DS-633: anti-spam-policy verifier
- Reject communications that violate policy.
- Add tests.

DS-634: customer-data-leak verifier
- Detect attempted exfiltration of customer-marked data.
- Add tests.

DS-635: GDPR/CCPA compliance verifier
- Validate consent, right-to-deletion compliance.
- Add tests.

DS-636: domain verifier integration
- Integrate verifiers into commit_protocol for vertical operations.
- Add tests.

DS-637: domain verifier reputation
- Track verifier accuracy in domain.
- Add tests.

DS-638: domain verifier marketplace
- Publish to public marketplace (M4).

DS-639: domain verifier conformance
- Tests for substrate property compliance.

DS-640: WAVE_68 Ralph review
- Output: `docs/reviews/WAVE_68_RALPH_REVIEW.md`, `tests/test_ai_native_wave68_review.py`.

Exit criteria:
- 5+ domain verifiers operational.
- Integrated into commit_protocol; reputation surfaced.

---

## Wave 69: Production Search-Over-Futures Demo, DS-641 To DS-650

Goal: the +7.3 finding manifests in production CRM workflow. Side-by-side comparison published.

DS-641: customer-comms search-over-futures workflow
- Substrate explicitly simulates 3+ branches before commit.
- Add tests.

DS-642: branch verification suite
- Each branch passes through verifier mesh.
- Add tests.

DS-643: branch ranking
- Salience + verifier confidence + cost rank branches.
- Add tests.

DS-644: branch commit with provenance
- Selected branch commits with full provenance.
- Add tests.

DS-645: comparison harness
- Side-by-side: substrate vs raw Claude, Cursor, Copilot.
- Add tests.

DS-646: production benchmark
- Run on real customer data (with consent).

DS-647: published case study
- `docs/case_studies/SEARCH_OVER_FUTURES_PRODUCTION.md`.

DS-648: customer testimonial capture
- Structured testimonial format.

DS-649: search-over-futures conformance
- Tests verify behavior reproducible across customers.
- Add tests.

DS-650: WAVE_69 Ralph review
- Output: `docs/reviews/WAVE_69_RALPH_REVIEW.md`, `tests/test_ai_native_wave69_review.py`.

Exit criteria:
- Search-over-futures workflow live in production.
- Comparison published; case study live.

---

## Wave 70: 10 Design Partners, DS-651 To DS-660

Goal: 10 paying B2B users on real CRM work.

DS-651: Stripe-gated onboarding
- Payment + capability issuance + sandbox.
- Add tests.

DS-652: usage dashboard
- Per-customer usage and cost.
- Add tests.

DS-653: SLA monitoring
- Substrate uptime, latency, accuracy.
- Add tests.

DS-654: outreach automation
- For finding design partners (not customers themselves).
- Add tests.

DS-655: demo videos
- Substrate workflows in production.

DS-656: white paper
- `docs/white_papers/SUBSTRATE_FOR_CRM.md`.

DS-657: case study capture
- Per-customer.

DS-658: customer success playbook
- `docs/playbooks/CUSTOMER_SUCCESS.md`.

DS-659: design partner conformance
- Tests for substrate behavior across partners.
- Add tests.

DS-660: WAVE_70 Ralph review
- Output: `docs/reviews/WAVE_70_RALPH_REVIEW.md`, `tests/test_ai_native_wave70_review.py`.

Exit criteria:
- 10 paying B2B users live.

---

## Wave 71: Vertical Productization And First Revenue, DS-661 To DS-670

Goal: $10K MRR within 6 months of M5 start.

DS-661: pricing tiers
- Substrate, mid, enterprise.

DS-662: contracts
- Standardized customer contracts.

DS-663: support workflow
- Tickets routed via substrate.

DS-664: retention metrics
- Track substrate-driven retention.

DS-665: revenue capture
- Stripe + capability accounting.

DS-666: vertical scaling
- Substrate operations at customer scale.

DS-667: vertical risk model
- Customer-data-handling risk.

DS-668: vertical compliance
- SOC 2 / GDPR readiness.

DS-669: vertical conformance
- Tests for revenue-flow integrity.
- Add tests.

DS-670: WAVE_71 Ralph review and M5 acceptance
- Output: `docs/reviews/WAVE_71_RALPH_REVIEW.md`, `docs/reviews/M5_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m5_acceptance_review.py`.

Exit criteria:
- $10K+ MRR.
- Customers using substrate as primary CRM workflow.
- Published case study with measurable substrate edge.

---

## Wave 72: Substrate-Native Training Corpus Collection, DS-671 To DS-680

Goal: extract substrate-native traces from M5 production into a training corpus.

DS-671: corpus schema
- intent-language program → cognitive trace → causal ledger → outcome verdict.

DS-672: corpus extractor
- Extract from production substrate operations.

DS-673: corpus deduplication
- Identify near-duplicates; keep representative.

DS-674: corpus quality filter
- Filter by outcome quality, completeness, diversity.

DS-675: corpus anonymization
- Per privacy policy.

DS-676: corpus version control
- Reproducible corpus snapshots.

DS-677: corpus statistics
- Token count, scenario coverage, diversity metrics.

DS-678: corpus release packaging
- Public release format with license.

DS-679: corpus conformance
- Tests for extraction integrity, anonymization, completeness.
- Add tests.

DS-680: WAVE_72 Ralph review
- Output: `docs/reviews/WAVE_72_RALPH_REVIEW.md`, `tests/test_ai_native_wave72_review.py`.

Exit criteria:
- Corpus 100M+ tokens, anonymized, versioned.

---

## Wave 73: Fine-Tuning Pipeline, DS-681 To DS-690

Goal: pipeline for training substrate-native model.

DS-681: base model selection
- Llama 3.5 70B or Qwen 3 with rationale.

DS-682: dataset preparation
- Convert corpus to training format.

DS-683: LoRA configuration
- Efficient fine-tuning setup.

DS-684: full fine-tune option
- Full-parameter for production.

DS-685: training infrastructure
- Rented H100 setup.

DS-686: training monitoring
- Loss, eval, drift.

DS-687: checkpoint management
- Versioned checkpoints with metadata.

DS-688: training cost tracking
- Per-checkpoint cost.

DS-689: training conformance
- Tests for pipeline correctness.

DS-690: WAVE_73 Ralph review
- Output: `docs/reviews/WAVE_73_RALPH_REVIEW.md`, `tests/test_ai_native_wave73_review.py`.

Exit criteria:
- Pipeline runs end-to-end on test corpus.

---

## Wave 74: Substrate-Native Model Eval, DS-691 To DS-700

Goal: prove fine-tuned model wins on substrate tasks.

DS-691: cognitive layer test suite
- Substrate-native model vs base on layer-specific tasks.

DS-692: substrate task suite
- End-to-end substrate operations.

DS-693: search-over-futures eval
- Bouncing-email scenario reproduction.

DS-694: vertical task eval
- Real CRM workflow eval.

DS-695: cross-domain transfer
- Does model transfer to new domains?

DS-696: hostile environment eval
- Adversarial robustness.

DS-697: efficiency eval
- Tokens-per-task, latency.

DS-698: published results
- `docs/papers/SUBSTRATE_NATIVE_MODEL_EVAL.md`.

DS-699: eval conformance
- Tests for eval reproducibility.

DS-700: WAVE_74 Ralph review
- Output: `docs/reviews/WAVE_74_RALPH_REVIEW.md`, `tests/test_ai_native_wave74_review.py`.

Exit criteria:
- Substrate-native model wins by ≥10% on substrate tasks.

---

## Wave 75: Substrate-Native Model Release, DS-701 To DS-710

Goal: HuggingFace upload, model card, license, integration into substrate.

DS-701: HuggingFace upload
- Model + tokenizer + config.

DS-702: model card
- Capabilities, training data summary, license, usage notes.

DS-703: license decision
- Apache 2.0 for adoption or custom for moat (decide).

DS-704: substrate integration
- Model becomes default agent runtime option.

DS-705: cost optimization
- Inference cost vs base.

DS-706: deployment options
- Hosted, self-host, on-prem.

DS-707: customer migration
- M5 customers opt-in.

DS-708: announcement
- Coordinated with marketplace + SEP.

DS-709: release conformance
- Tests for model availability, integration.

DS-710: WAVE_75 Ralph review
- Output: `docs/reviews/WAVE_75_RALPH_REVIEW.md`, `tests/test_ai_native_wave75_review.py`.

Exit criteria:
- Model publicly available.
- M5 customers can opt to use.

---

## Wave 76: Substrate-Native Model Deployment, DS-711 To DS-720

Goal: model used by 50%+ of M5 customers within 90 days.

DS-711: customer-facing migration tools
- One-click switch from base to substrate-native.

DS-712: cost dashboard for customers
- Show savings.

DS-713: quality monitoring
- Compare base vs substrate-native outcomes per customer.

DS-714: model versioning
- Customer-pinnable versions.

DS-715: rollback support
- Customer can revert.

DS-716: training-data flywheel closure
- New traces feed next corpus version.

DS-717: model improvement cycle
- Quarterly retraining.

DS-718: community contributions
- Outside parties can contribute traces.

DS-719: deployment conformance
- Tests for deployment integrity.

DS-720: WAVE_76 Ralph review and M6 acceptance
- Output: `docs/reviews/WAVE_76_RALPH_REVIEW.md`, `docs/reviews/M6_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m6_acceptance_review.py`.

Exit criteria:
- 50%+ M5 customers on substrate-native model.
- Flywheel closes; new corpus version available.

---

## Wave 77: Multi-Tenant Trust Domain Model, DS-721 To DS-730

Goal: cryptographic isolation, jurisdictional metadata, audit-export per tenant.

DS-721: tenant schema
- Tenant identity, jurisdiction, capability scope.

DS-722: cryptographic isolation
- Per-tenant key derivation and encryption.

DS-723: jurisdictional metadata
- Every capability and proof carries jurisdiction.

DS-724: tenant audit export
- Per-tenant compliance reports.

DS-725: cross-tenant policy
- What can flow across tenants and how.

DS-726: tenant onboarding
- Capability bootstrap per tenant.

DS-727: tenant resource isolation
- Compute, memory, storage per tenant.

DS-728: tenant migration
- Tenant moves to another substrate instance.

DS-729: tenant conformance
- Tests for isolation integrity.

DS-730: WAVE_77 Ralph review
- Output: `docs/reviews/WAVE_77_RALPH_REVIEW.md`, `tests/test_ai_native_wave77_review.py`.

Exit criteria:
- Multi-tenant isolation verified.
- Jurisdictional metadata enforced.

---

## Wave 78: Cross-Org Capability Bridge, DS-731 To DS-740

Goal: org A delegates bounded capability to agent in org B without exposing internal state.

DS-731: cross-org delegation envelope
- Signed, attenuated, scope-bounded.

DS-732: cross-org witness chain
- Provenance preserved across boundary.

DS-733: cross-org revocation
- Org A can revoke; org B sees revocation.

DS-734: cross-org dispute resolution
- Without each org seeing internal state.

DS-735: cross-org demo
- Customer-data-export with bounded capability.

DS-736: cross-org policy
- Each org's policy honored.

DS-737: cross-org conformance
- Tests for boundary integrity.

DS-738: cross-org docs
- `docs/CROSS_ORG_INTEROP.md`.

DS-739: cross-org reference impl
- Reference for third-party adoption.

DS-740: WAVE_78 Ralph review
- Output: `docs/reviews/WAVE_78_RALPH_REVIEW.md`, `tests/test_ai_native_wave78_review.py`.

Exit criteria:
- Cross-org delegation works with cryptographic proof.

---

## Wave 79: Diplomatic Settlement Protocol, DS-741 To DS-750

Goal: settlement when work crosses orgs.

DS-741: contract envelope
- Both parties signed.

DS-742: escrow against fiat
- Stripe Connect.

DS-743: escrow against stablecoin
- Optional crypto rail.

DS-744: settlement record
- Final, immutable, witnessed.

DS-745: dispute with verifier mesh
- Verifiers attest to outcome.

DS-746: partial settlement
- For partial-completion work.

DS-747: appeal process
- Human-in-loop escalation.

DS-748: settlement docs
- `docs/SETTLEMENT_PROTOCOL.md`.

DS-749: settlement conformance
- Tests for protocol integrity.

DS-750: WAVE_79 Ralph review
- Output: `docs/reviews/WAVE_79_RALPH_REVIEW.md`, `tests/test_ai_native_wave79_review.py`.

Exit criteria:
- End-to-end settlement with cryptographic proof works.

---

## Wave 80: Cross-Jurisdictional Compliance Pack, DS-751 To DS-760

Goal: GDPR, CCPA, SOC 2, HIPAA-adjacent compliance packs.

DS-751: compliance pack schema
- Policy bundles + audit exports + capability classes.

DS-752: GDPR pack
- Right to deletion, consent, lawful basis.

DS-753: CCPA pack
- California-specific.

DS-754: SOC 2 pack
- Type II audit readiness.

DS-755: HIPAA-adjacent pack
- Substrate operates near PHI; appropriate caveats.

DS-756: pack composition
- Tenants combine packs per jurisdiction.

DS-757: pack conformance audit
- Tests verify tenant in pack mode meets requirements.

DS-758: pack documentation
- `docs/COMPLIANCE_PACKS.md`.

DS-759: pack release
- First pack ships to first regulated customer.

DS-760: WAVE_80 Ralph review
- Output: `docs/reviews/WAVE_80_RALPH_REVIEW.md`, `tests/test_ai_native_wave80_review.py`.

Exit criteria:
- 1+ compliance pack adopted by customer.

---

## Wave 81: First Two-Org Demo, DS-761 To DS-770

Goal: customer + third-party data enrichment provider transact through substrate.

DS-761: enrichment provider integration
- Third-party adapter.

DS-762: capability delegation flow
- Customer issues bounded capability.

DS-763: provider work execution
- In provider's substrate or via shared.

DS-764: capsule return with proof
- Witnessed completion.

DS-765: payment settlement
- Stripe Connect.

DS-766: end-to-end test
- Two-org transaction with full proof.

DS-767: case study capture
- Public publishable.

DS-768: replay capability
- Auditable trace.

DS-769: two-org conformance
- Tests for boundary, settlement, audit integrity.

DS-770: WAVE_81 Ralph review and M7 acceptance
- Output: `docs/reviews/WAVE_81_RALPH_REVIEW.md`, `docs/reviews/M7_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m7_acceptance_review.py`.

Exit criteria:
- 1+ cross-org transaction in production.

---

## Wave 82: Substrate-Native Communication, DS-771 To DS-780

Goal: replace email/Slack-shape comms for substrate participants.

DS-771: comms intent envelope
- Messages as intent envelopes.

DS-772: comms threading
- Causal-ledger-native threads.

DS-773: comms capability scope
- Reply only with original capability or attenuation.

DS-774: comms client
- Substrate-native messaging client.

DS-775: comms-old-world bridge
- Legacy email/Slack as compat layer.

DS-776: comms attachment via capsule
- Attached state via state_capsule.

DS-777: comms search
- Causal/semantic.

DS-778: comms docs
- `docs/SUBSTRATE_COMMS.md`.

DS-779: comms conformance
- Tests.

DS-780: WAVE_82 Ralph review
- Output: `docs/reviews/WAVE_82_RALPH_REVIEW.md`, `tests/test_ai_native_wave82_review.py`.

Exit criteria:
- Substrate-native comms used by 100+ humans for 30+ days.

---

## Wave 83: Substrate-Native Programming Surface, DS-781 To DS-790

Goal: prototype IDE that operates via intent + capability + proof.

DS-781: IDE shell
- Web or desktop frame.

DS-782: intent editor
- Edit intent_lang programs.

DS-783: capability viewer
- Show required and active capabilities.

DS-784: proof reviewer
- Inspect verifier results.

DS-785: branch viewer
- See alternate intent branches.

DS-786: collaboration
- Multi-developer on same intent.

DS-787: deployment
- Compile + verify + commit + ship.

DS-788: docs
- `docs/SUBSTRATE_IDE.md`.

DS-789: IDE conformance
- Tests.

DS-790: WAVE_83 Ralph review
- Output: `docs/reviews/WAVE_83_RALPH_REVIEW.md`, `tests/test_ai_native_wave83_review.py`.

Exit criteria:
- Marketplace skill developers use the IDE.

---

## Wave 84: Substrate-Native Knowledge Surface, DS-791 To DS-800

Goal: replace docs/wiki for cognitive substrate's knowledge layer.

DS-791: knowledge schema
- Facts with provenance, retraction, witnesses.

DS-792: knowledge editor
- Author claims with provenance.

DS-793: knowledge query
- Belief-driven, not keyword.

DS-794: knowledge graph viewer
- Causal connections.

DS-795: knowledge subscription
- Updates on subjects.

DS-796: knowledge docs
- `docs/SUBSTRATE_KNOWLEDGE.md`.

DS-797: knowledge integration with bitemporal memory
- Backed by M4 wave 66.

DS-798: knowledge conformance
- Tests.

DS-799: knowledge release
- 1+ outside organization adoption.

DS-800: WAVE_84 Ralph review
- Output: `docs/reviews/WAVE_84_RALPH_REVIEW.md`, `tests/test_ai_native_wave84_review.py`.

Exit criteria:
- Knowledge surface used by 1+ org as primary docs platform.

---

## Wave 85: Substrate-Native Creative Surface, DS-801 To DS-810

Goal: authoring as branching reality. Speculative — quiet experiment if it doesn't land.

DS-801: branching authoring schema
- Author intents + branches.

DS-802: viewer traversal
- Reader picks paths.

DS-803: viewer state
- Consistency across visits.

DS-804: branching content publishing
- Public URL.

DS-805: branching analytics
- Path popularity, dwell.

DS-806: branching marketing demo
- One marketing piece.

DS-807: branching education demo
- One lesson.

DS-808: branching decision support demo
- One decision aid.

DS-809: branching conformance
- Tests.

DS-810: WAVE_85 Ralph review
- Output: `docs/reviews/WAVE_85_RALPH_REVIEW.md`, `tests/test_ai_native_wave85_review.py`.

Exit criteria:
- 3 demos published; honest assessment of viability.

---

## Wave 86: Substrate-Native Search/Discovery, DS-811 To DS-820

Goal: agent search. Index for agent civilization.

DS-811: agent search query language
- "Find capabilities that produce outcome X."

DS-812: search engine over marketplace + verifier mesh + reputation.

DS-813: search ranking
- Reputation, cost, jurisdiction.

DS-814: search subscription
- Watch for new matches.

DS-815: search dashboard
- Public.

DS-816: search docs
- `docs/SUBSTRATE_SEARCH.md`.

DS-817: search conformance
- Tests.

DS-818: search integration with intent_lang
- Substrate programs use search to compose.

DS-819: search release
- Public.

DS-820: WAVE_86 Ralph review and M8 acceptance
- Output: `docs/reviews/WAVE_86_RALPH_REVIEW.md`, `docs/reviews/M8_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m8_acceptance_review.py`.

Exit criteria:
- Substrate-native search used by 100+ developers.

---

## Wave 87: Capability Verification Hardware Spec, DS-821 To DS-830

Goal: ASIC/FPGA spec for line-speed capability verification.

DS-821: hardware spec draft
- `docs/hardware/CAPABILITY_VERIFICATION_ASIC_SPEC.md`.

DS-822: FPGA reference design
- Target: 12-month prototype.

DS-823: signature verification benchmarks
- Per-design.

DS-824: caveat evaluation circuits
- Per-design.

DS-825: hardware-software interface
- Driver ABI.

DS-826: hardware spec conformance
- Tests vs software reference.

DS-827: hardware vendor outreach
- Decks for vendors.

DS-828: university partnership
- Offer for research silicon.

DS-829: hardware docs
- `docs/hardware/INDEX.md`.

DS-830: WAVE_87 Ralph review
- Output: `docs/reviews/WAVE_87_RALPH_REVIEW.md`, `tests/test_ai_native_wave87_review.py`.

Exit criteria:
- Hardware spec published; 1+ vendor or university interest.

---

## Wave 88: Parallel Branch Simulation Hardware, DS-831 To DS-840

Goal: spec for substrate-aware parallel simulator.

DS-831: parallel simulation spec
- `docs/hardware/PARALLEL_SIMULATION_ASIC_SPEC.md`.

DS-832: GPU optimization phase
- Initial impl on H100.

DS-833: silicon spec phase
- Custom chip target.

DS-834: parallel branch primitive
- Hardware op.

DS-835: branch coherence
- Across cores.

DS-836: simulation interface
- API.

DS-837: simulation conformance
- Tests.

DS-838: vendor outreach
- For chip foundries.

DS-839: docs
- `docs/hardware/PARALLEL_SIMULATION.md`.

DS-840: WAVE_88 Ralph review
- Output: `docs/reviews/WAVE_88_RALPH_REVIEW.md`, `tests/test_ai_native_wave88_review.py`.

Exit criteria:
- Spec published; GPU-optimized impl runs in production.

---

## Wave 89: Semantic Memory Query Hardware, DS-841 To DS-850

Goal: spec for vector-symbolic hybrid query unit.

DS-841: query unit spec
- `docs/hardware/SEMANTIC_QUERY_UNIT_SPEC.md`.

DS-842: vector-symbolic primitive
- Hardware op.

DS-843: bitemporal index acceleration
- For Snodgrass-style queries.

DS-844: hybrid query optimizer
- Plans across vector + symbolic.

DS-845: query unit interface
- API.

DS-846: query unit conformance
- Tests.

DS-847: vendor outreach
- For chip foundries.

DS-848: docs
- `docs/hardware/SEMANTIC_QUERY.md`.

DS-849: query unit GPU prototype
- For early validation.

DS-850: WAVE_89 Ralph review
- Output: `docs/reviews/WAVE_89_RALPH_REVIEW.md`, `tests/test_ai_native_wave89_review.py`.

Exit criteria:
- Spec published; GPU prototype runs queries in production.

---

## Wave 90: Substrate Stack Synthesis And M9 Acceptance, DS-851 To DS-860

Goal: complete top-to-bottom synthesis. The substrate civilization spec.

DS-851: full-stack synthesis doc
- Hardware → kernel → cognitive → standards → marketplace → vertical → cross-civ → applications.
- `docs/SUBSTRATE_STACK_SYNTHESIS.md`.

DS-852: reference implementations index
- Per layer.

DS-853: standards catalog
- All SEPs, all conformance vectors.

DS-854: M9 acceptance criteria
- Code; tests.

DS-855: M9 end-to-end demo
- Substrate workflow touching every layer.

DS-856: M9 hostile environment demo
- Cross-civilizational adversarial scenario.

DS-857: M9 moat audit
- Time-accreted, standards-captured, training-corpus, reputation, network-effect, vertical-lock-in, settlement-history.

DS-858: M9 grand demo
- Public; recordable.

DS-859: M9 publication
- Manifesto v2.

DS-860: WAVE_90 Ralph review and M9 acceptance
- Output: `docs/reviews/WAVE_90_RALPH_REVIEW.md`, `docs/reviews/M9_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m9_acceptance_review.py`.

Exit criteria:
- Full stack synthesized.
- M9 acceptance demo recorded.
- Manifesto v2 published.

---

## Beyond DS-860

After DS-860, the work is operational and political: real adoption, real ecosystems, real standards-body governance, real silicon. The roadmap stops at DS-860 not because the work ends, but because beyond that point the work is not deterministic-task-shaped. It is policy, partnership, and patience.

---

## Milestone M3.5 (executed at Waves 91-94, conceptually between M3 and M4): Substrate Workstation V1

**Note on numbering:** waves 91-94 were appended after wave 90 to avoid renumbering the existing 31 wave manifests. In *execution order*, this milestone runs immediately after M3 (wave 59) and before M4 (wave 60). The wave plan generator and autopilot run by wave number, so the user must launch `start_deepseek_autopilot.sh 91 94` after wave 59 completes, then `start_deepseek_autopilot.sh 60 90` afterward.

**Conceptual position:** M3 (cognitive cathedral, waves 50-59) → **M3.5 (substrate workstation V1, waves 91-94)** → M4 (standards & public surface, waves 60-66) → M5 (vertical wedge, waves 67-71) → M6-M9 (continue).

---

## Wave 91: Substrate Daemon And Surface Foundation, DS-861 To DS-870

Goal: stand up the substrate as a long-running daemon with a clean HTTP/websocket API, then build the native application shell that fills the user's screen.

Existential question: can a human boot a machine, see the substrate as the entire computing surface, and never see the underlying OS?

Old-world gravity reduced: app gravity. The substrate becomes the surface, not an app.

DS-861: substrate daemon
- Headless HTTP service exposing read/write API for intents, capabilities, branches, proofs, memory, ledger.
- Single-process service launched on boot; survives client disconnects.
- Add tests for daemon lifecycle, restart recovery, graceful shutdown.

DS-862: substrate daemon authentication
- Token-based local auth so only authorized clients connect.
- Session management with capability-bounded scope per client.
- Add tests for unauthenticated request denial, session expiry.

DS-863: substrate websocket stream
- Live event stream so the UI can subscribe to substrate state changes.
- Heartbeat, reconnection, backpressure handling.
- Add tests for stream stability and event ordering.

DS-864: tauri app shell
- Tauri-based native application bundling Rust backend bridge with TypeScript frontend.
- Single-window full-screen mode.
- Add tests for window lifecycle and IPC.

DS-865: full-screen lockdown
- Window cannot be minimized except via substrate-issued capability.
- No Cmd+Q / Alt+F4 escape unless authorized.
- Add tests for lockdown enforcement.

DS-866: auto-launch on boot
- macOS LaunchAgent registration.
- Linux systemd user service registration.
- Add tests for registration idempotence.

DS-867: layout grid
- Stable grid: top intent bar, left active intents, center branches, right capabilities/history, bottom conversation.
- Resizable panes; persistent layout state.
- Add tests for layout persistence.

DS-868: app distribution macOS
- Signed .app bundle with hardened runtime, notarization-ready.
- Auto-update mechanism via Tauri updater.
- Add tests for update integrity.

DS-869: app distribution linux
- AppImage and .deb packages with desktop integration.
- Add tests for package install/uninstall.

DS-870: WAVE_91 Ralph review
- Output: `docs/reviews/WAVE_91_RALPH_REVIEW.md`, `tests/test_ai_native_wave91_review.py`.
- Wave-level test: substrate daemon launches, app connects via websocket, full-screen window opens, layout grid renders, signed installer can be installed and uninstalled.

Exit criteria:
- A user can install the signed substrate workstation app on macOS or Linux.
- App launches full-screen, connects to substrate daemon, subscribes to event stream.
- WAVE_91 Ralph review recommends proceed.

---

## Wave 92: Visible Substrate Surface, DS-871 To DS-880

Goal: build the seven visible panels that turn the substrate's primitives into a usable computing surface.

Existential question: when a user looks at this screen, do they see substrate operations as their primary interaction, not abstractions over apps?

Old-world gravity reduced: GUI-of-apps gravity. The screen shows substrate state, not application windows.

DS-871: intent bar
- Top text input for natural language intent expression.
- NL→intent compiler routes input to substrate intent creation.
- Live suggestions based on memory and recent intents.
- Add tests for intent creation flow.

DS-872: branches panel
- Center panel showing substrate-forked futures for active intents, scored by verifier mesh.
- Per-branch detail view with reasoning trace.
- User selects a branch to commit.
- Add tests for branch visualization and selection.

DS-873: capabilities panel
- Right-side panel showing active grants, scope, expiry, revoke buttons.
- Pending capability requests surface here for user approval.
- Add tests for capability display and revocation.

DS-874: causal timeline
- Visual timeline of every committed event from causal_ledger.
- Click any past event to see what happened, who authorized, what verifiers ran.
- Right-click → roll back (if rollback plan exists).
- Add tests for timeline rendering and rollback flow.

DS-875: memory and beliefs surface
- Panel showing substrate's current beliefs, goals, and memory state.
- Editable: user can revise or retract beliefs.
- Add tests for belief read/write through capability gate.

DS-876: cognitive layer surfaces
- Sub-panels for ToM (what the substrate thinks of counterparties), constitution (active principles), imagination (live possible-world generations).
- Capability-gated read.
- Add tests for cognitive surface display.

DS-877: conversation panel
- Bottom chat interface for substrate-mediated dialogue with the user.
- Routes through substrate's intent layer; every message is a substrate event.
- Add tests for conversation persistence and capability gating.

DS-878: notifications and alerts
- Substrate events surfaced as in-app notifications.
- Configurable filtering by event class.
- Add tests for notification routing.

DS-879: settings and preferences
- User-editable preferences stored as substrate beliefs.
- Capability-gated; revisions logged in causal ledger.
- Add tests for preference round-trip.

DS-880: WAVE_92 Ralph review
- Output: `docs/reviews/WAVE_92_RALPH_REVIEW.md`, `tests/test_ai_native_wave92_review.py`.
- Wave-level test: user expresses an intent, sees branches, approves capability, commits, sees event in timeline, can roll back.

Exit criteria:
- All seven panels render and update from live substrate state.
- A complete user flow works end-to-end: intent → branches → capability approval → commit → timeline → rollback.

---

## Wave 93: Substrate-Native Primitives, DS-881 To DS-890

Goal: build the five substrate-native action primitives that replace old-world apps. The user never opens "Gmail" — they express "communicate with X" and the substrate routes via the right instrument.

Existential question: can the user accomplish real work (communication, scheduling, knowledge, decisions, tracking) without touching any old-world app interface?

Old-world gravity reduced: app-as-destination gravity. Old-world services become instruments under the hood; the user only sees substrate-native intents.

DS-881: communicate primitive
- `communicate` intent with target, content, urgency, channel preferences.
- Substrate decides which instrument fires (email, slack, signal, voice).
- Capability-gated; verifier-mediated (tone check, anti-spam).
- Add tests for routing logic and capability enforcement.

DS-882: communicate instrument SMTP
- SMTP/IMAP backend instrument for the communicate primitive.
- OAuth flow for Gmail-style providers stored as substrate-secrets.
- Add tests for send/receive round-trip.

DS-883: schedule primitive
- `schedule` intent with attendees, time constraints, location/medium.
- Substrate negotiates available times via instrument; commits with witnesses.
- Add tests for scheduling state machine.

DS-884: schedule instrument CalDAV
- CalDAV backend for schedule primitive.
- Add tests for calendar read/write.

DS-885: know primitive
- `know` intent for knowledge queries with confidence and provenance.
- Routes to bitemporal memory first; falls back to web/RAG instruments.
- Add tests for query precedence.

DS-886: know instrument web fetch
- Capability-bounded web fetch instrument for knowledge queries.
- Returns witnessed evidence chains.
- Add tests for fetch + provenance recording.

DS-887: decide primitive
- `decide` intent that explicitly forks branches via counterfactual layer, scores via verifier mesh, presents witnessed best.
- This is the +7.3 search-over-futures mechanism made visible.
- Add tests for branching and scoring.

DS-888: track primitive
- `track` intent for direct read/write to bitemporal memory: facts, claims, observations.
- Capability-gated; full provenance.
- Add tests for track read/write round-trip.

DS-889: instrument capability binding
- Each instrument exposes its capability requirements; substrate refuses to fire instruments without proper capability.
- Conformance test that no instrument fires without capability check.
- Add tests for binding enforcement.

DS-890: WAVE_93 Ralph review
- Output: `docs/reviews/WAVE_93_RALPH_REVIEW.md`, `tests/test_ai_native_wave93_review.py`.
- Wave-level test: user issues `communicate`, `schedule`, `know`, `decide`, `track` intents end-to-end through instruments.

Exit criteria:
- Five substrate-native primitives operational with at least one instrument each.
- All instruments capability-gated.
- User accomplishes a multi-step task (communicate + schedule + decide) without touching old-world UI.

---

## Wave 94: Onboarding And First Users, DS-891 To DS-900

Goal: a person can install the substrate workstation, complete onboarding in 60 seconds, and accomplish their first real task. Then bring 10 outside users in.

Existential question: when handed to someone outside the lab, can they bootstrap to value without help?

Old-world gravity reduced: setup gravity. The substrate is installable, runnable, and self-explanatory enough for cold first contact.

DS-891: first-run experience
- Guided onboarding: account setup, first capability grant, first intent.
- Substrate-native onboarding (the onboarding itself uses substrate primitives, not a separate flow).
- Add tests for onboarding completion path.

DS-892: sample intents and demo data
- Pre-loaded sample intents that demonstrate the search-over-futures finding.
- Resettable demo state for re-running the experience.
- Add tests for demo reset.

DS-893: error recovery
- User-facing error states for instrument failures, capability denials, verifier rejections.
- Each error includes a substrate-native explanation and recovery suggestion.
- Add tests for error surface coverage.

DS-894: telemetry and crash reporting
- Privacy-respecting opt-in telemetry: anonymized event types, performance, errors.
- Crash reporter that uploads only with user consent.
- Add tests for opt-in enforcement.

DS-895: privacy policy and terms
- `docs/SUBSTRATE_WORKSTATION_PRIVACY.md` and `docs/SUBSTRATE_WORKSTATION_TERMS.md`.
- Embedded in app for first-run review.

DS-896: distribution
- Download page hosted somewhere (GitHub Pages or simple static site).
- Signed installer links for macOS and Linux.
- Add tests for download URL freshness.

DS-897: in-app documentation
- Substrate-native help: queries answer with witnessed knowledge from in-app docs.
- Add tests for help-query coverage.

DS-898: first 10 users acceptance suite
- Acceptance scripts simulating 10 first-time users completing the onboarding plus one real task each.
- Add tests for end-to-end user journey.

DS-899: V1 acceptance criteria
- `m3_5_acceptance_criteria.py` codifying all V1 requirements: install works, onboarding works, five primitives work, ten user journeys pass.
- Add tests for acceptance evaluation.

DS-900: WAVE_94 Ralph review and M3.5 acceptance
- Output: `docs/reviews/WAVE_94_RALPH_REVIEW.md`, `docs/reviews/M3_5_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m3_5_acceptance_review.py`.
- Comprehensive demo recording: a user installs, onboards, does real work, recovers from an error, rolls back, all on substrate primitives.

Exit criteria:
- 10 outside users complete onboarding without assistance.
- All five substrate-native primitives demonstrated in production-shape flows.
- Signed installers shipped, distribution live.
- M3.5 Ralph review recommends proceed to M4 (standards) or M5 (vertical wedge).

---

## Beyond Wave 94

M3.5 produces a sellable substrate workstation. After it ships, the strategic question reopens with new evidence: do we drive M4 standards next (compounding moat) or M5 vertical wedge (compounding revenue) or both in parallel? That's a decision point informed by user feedback and runway, not a pre-committed plan.
