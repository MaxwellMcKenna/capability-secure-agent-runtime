# AI-Native Computer Post-DS150 Roadmap

Status: post-DS150 execution plan  
Codex-only alignment source: `docs/AI_NATIVE_COMPUTER_1.0_SPEC.md`  
DeepSeek rule: generated task files may mention narrow implementation goals,
but must not require or receive the private 100% strategy/Ralph documents.

## Alignment To The 100% Plan

These waves are not random feature expansion. They are the next pressure tests
for the 100% definition:

- intent as the primary unit of computation
- portable state capsules
- explicit attenuable authority
- agent discovery, negotiation, verification, settlement, and reputation
- causal side effects with proof and rollback
- human command through goals, constraints, capital, attention, and approval
- old-world software only as a compatibility layer
- governed learning from verified histories
- third-party protocol portability
- moat through conformance, reputation, verified history, ecosystem, and
  private deployment depth

Each wave must reduce an old-world gravity trap and strengthen a substrate
invariant. Passing `./verify.sh` is necessary but not sufficient.

## Wave 20: Autonomous Build Orchestration, DS-151 To DS-160

Goal: make AI-native build campaigns themselves become governed substrate work.

Existential question: can the substrate delegate, repair, summarize, and gate
large implementation campaigns without returning to chat babysitting?

Old-world gravity reduced: chat/session gravity. Build work becomes intents,
state capsules, resource budgets, proof, and review checkpoints.

DS-151: build mission object model
- Model mission, wave, task, checkpoint, proof, reviewer, and stop/go decision
  as portable AI-native objects.

DS-152: model-provider work broker
- Route worker requests by budget, confidentiality, risk, context size,
  expected proof, and model capability.

DS-153: failure classifier
- Classify implementation failures into syntax, test, schema, integration,
  security, architecture drift, and unknown buckets with recommended repair
  scope.

DS-154: checkpoint summarizer
- Produce machine-readable and human-readable checkpoint bundles from progress,
  logs, changed files, tests, and unresolved risks.

DS-155: architecture guardrail evaluator
- Detect drift toward app wrappers, browser automation, ambient authority,
  unverified side effects, hidden state, or non-portable protocols.

DS-156: resumable campaign queue
- Persist campaign queue state so waves can resume after crash, VM restart, or
  partial worker failure.

DS-157: worker budget accounting
- Track model calls, estimated tokens, wall time, retry count, rescue count,
  and budget policy per campaign.

DS-158: worker secret and strategy redaction
- Prevent worker prompts from including private strategy docs, secrets,
  credentials, or unnecessary old logs.

DS-159: autonomous campaign simulator
- Simulate multi-wave execution with recoverable failures, unrecoverable
  failures, budget limits, and checkpoint handoff.

DS-160: orchestration Ralph review
- Produce a review artifact that judges whether orchestration is substrate
  work rather than a task queue around an LLM.

Exit criteria:

- A build campaign can be represented, resumed, summarized, budgeted, and
  reviewed as AI-native state.
- The system can distinguish ordinary implementation bugs from architecture
  drift that requires Codex/human review.

## Wave 21: Hostile Environment Hardening, DS-161 To DS-170

Goal: make safety properties harder to fake.

Existential question: can authority, proof, memory, and side effects survive
hostile content and compromised agents?

Old-world gravity reduced: permission checkbox gravity. Security becomes
protocol behavior and conformance, not UI consent.

DS-161: adversarial corpus registry
- Store prompt-injection, capability-bypass, replay, exfiltration, verifier,
  market, and memory-poisoning cases with expected fail-closed outcomes.

DS-162: compromised agent harness
- Simulate an agent that tries to mint authority, alter goals, hide events,
  spend budget, or bypass proof.

DS-163: capability bypass scanner
- Enumerate side-effecting surfaces and assert each has capability, policy,
  event, and proof hooks.

DS-164: untrusted content quarantine
- Keep untrusted data separate from trusted control fields across memory,
  messages, proofs, and command planning.

DS-165: replay and revocation chaos tests
- Stress stale capabilities, repeated nonces, delayed revocations, duplicate
  messages, and partitioned caches.

DS-166: exfiltration policy simulator
- Simulate attempts to move secrets, private capsules, and PII across trust
  zones.

DS-167: adversarial verifier and collusion tests
- Model lying verifiers, colluding counterparties, partial evidence, and
  mismatched state hashes.

DS-168: side-effect gateway bypass audit
- Add tests that search for command, filesystem, git, network, browser, and
  device paths that bypass the gateway.

DS-169: security scorecard
- Produce a quantitative fail-closed scorecard for authority, policy, proof,
  memory, mesh, economy, and old-world adapters.

DS-170: hostile environment Ralph review
- Review which kill criteria remain plausible after adversarial testing.

Exit criteria:

- Security regressions are caught by reusable adversarial suites.
- A compromised agent cannot escalate authority or trigger side effects in
  tests.

## Wave 22: Real Work Without Apps, DS-171 To DS-180

Goal: prove bounded local work can happen through substrate objects instead of
human-operated apps.

Existential question: can the substrate perform useful local work while old-
world files, git, shell, and tools remain subordinate compatibility layers?

Old-world gravity reduced: app/file/workflow gravity. Useful work is an
intent with state, authority, proof, and rollback.

DS-171: work intent templates
- Add templates for code change, data transform, report generation, test run,
  package audit, and file organization intents.

DS-172: state capsule workspace projection
- Project a capsule into a bounded workspace view and re-import changes with
  object refs and diffs.

DS-173: git change instrument
- Create a governed instrument for branch, diff, commit proposal, proof, and
  rollback without ambient git authority.

DS-174: test runner verifier instrument
- Run tests as verifier evidence tied to intent, capsule, command, hashes,
  and resource budget.

DS-175: data transformation instrument
- Transform structured local data with provenance, schema checks, and
  reversible output bundles.

DS-176: package and command sandbox policy
- Model allowed commands, denied commands, environment variables, and
  package-manager/network boundaries.

DS-177: approval-to-commit pipeline
- Connect approval queue, proof review, commit graph, and side-effect gateway
  for local work.

DS-178: rollback and compensation for local side effects
- Attach rollback or compensation plans to filesystem, git, and command
  actions.

DS-179: real-work benchmark suite
- Measure whether substrate-mediated local work is safer and more replayable
  than direct old-world commands.

DS-180: old-world adapter Ralph review
- Review whether adapters are subordinate to AI-native semantics rather than
  becoming the product.

Exit criteria:

- A local code/data task can run through intent, authority, proof, commit, and
  rollback gates.
- Old-world adapters are useful but not primary abstractions.

## Wave 23: Distributed Private Mesh Scale, DS-181 To DS-190

Goal: make private meshes behave like one substrate under failure.

Existential question: can multiple machines delegate, route, revoke, reconcile,
and settle without centralizing all trust?

Old-world gravity reduced: SaaS/API gravity. Peers cooperate through portable
objects and proofs rather than product-specific integrations.

DS-181: multi-peer mesh simulator
- Simulate many peers with identities, trust zones, resources, capabilities,
  routes, and local state stores.

DS-182: trust domain topology
- Model local, personal, team, enterprise, verifier, contractor, and public
  trust domains.

DS-183: partition and rejoin protocol
- Handle network partition, queued work, stale state, and deterministic rejoin
  reconciliation.

DS-184: quorum revocation
- Support revocation policies that require one issuer, quorum, domain owner,
  or emergency stop authority.

DS-185: cross-peer route market simulation
- Route work by capability, cost, proof strength, privacy zone, reputation,
  availability, and latency.

DS-186: capsule conflict resolver v2
- Resolve conflicting capsule edits with causal evidence, merge policies,
  rejection, or human approval.

DS-187: cross-peer proof and settlement bundle
- Bundle contract, escrow, proof, verifier attestation, settlement, and events
  across peers.

DS-188: mesh observability timeline
- Produce timeline views of route choices, messages, peer health, proof, and
  failures.

DS-189: private mesh chaos suite
- Test peer loss, duplicate messages, stale revocations, partitions, malicious
  peers, and capsule conflicts.

DS-190: distributed mesh Ralph review
- Review whether the mesh reduces SaaS/API gravity or merely recreates APIs.

Exit criteria:

- A private mesh simulation can survive partitions, stale authority, conflict,
  and malicious peers.
- Routing and settlement are explainable through substrate objects.

## Wave 24: Protocol And Conformance Lock, DS-191 To DS-200

Goal: make interoperability less dependent on this repository.

Existential question: can a third-party-like implementation pass protocol
conformance without private implementation knowledge?

Old-world gravity reduced: app-store/private-SDK gravity. Participation
depends on public protocols, fixtures, and conformance.

DS-191: protocol version negotiation
- Add version, feature, deprecation, and compatibility negotiation for core
  protocol envelopes.

DS-192: canonical fixture suite
- Publish canonical fixtures for intents, capsules, capabilities, agents,
  instruments, contracts, proofs, events, memory, routes, and commits.

DS-193: protocol fuzz tests
- Fuzz malformed refs, envelopes, signatures, schemas, bundles, and lifecycle
  transitions.

DS-194: black-box conformance runner
- Let an implementation adapter expose operations and receive pass/fail
  conformance reports.

DS-195: reference adapter interface
- Define the minimal adapter contract for stores, agents, instruments,
  verifiers, mesh peers, and economy components.

DS-196: SDK interop vectors
- Verify Python and TypeScript SDKs against the same object, signature,
  bundle, and protocol fixtures.

DS-197: compatibility matrix
- Track supported protocol versions, object versions, SDK versions, and
  migration paths.

DS-198: migration conformance gate
- Ensure migrations preserve object identity, refs, hashes, authority,
  proofs, and events.

DS-199: hardened third-party simulator
- Simulate non-repo agents and verifiers joining, failing, and passing
  conformance.

DS-200: protocol lock Ralph review
- Review which protocols are genuinely portable and which remain
  implementation-shaped.

Exit criteria:

- A third-party-like fixture can be judged without private code knowledge.
- Protocol drift is caught by versioned conformance tests.

## Wave 25: Resource Economics And Performance, DS-201 To DS-210

Goal: make resource use and economics govern execution rather than decorate it.

Existential question: can the substrate allocate scarce compute, money,
attention, latency, and risk across work?

Old-world gravity reduced: unlimited-process/cloud-bill gravity. Resources
become first-class operating objects.

DS-201: benchmark registry
- Register scheduler, ledger, capability gate, mesh, capsule sync, verifier,
  memory, and market benchmarks.

DS-202: scheduler and resource load tests
- Stress priority, dependency, deadline, retry, pause, cancel, and budget
  behavior under load.

DS-203: ledger and event compaction
- Compact or summarize events without losing auditability, object refs, or
  replay-critical evidence.

DS-204: cost-aware admission control
- Deny, defer, split, or route intents when budget, attention, model, latency,
  or risk limits would be exceeded.

DS-205: latency and throughput route scoring
- Add route scoring that balances cost, latency, proof confidence, reputation,
  privacy, and availability.

DS-206: market liquidity simulator
- Simulate supply, demand, pricing, failed delivery, disputes, and liquidity
  shocks in fake-credit markets.

DS-207: budget risk forecasting
- Forecast spend, delay, non-delivery, fraud, privacy, and verifier risk for
  intent graphs.

DS-208: performance regression gates
- Fail builds when core substrate operations regress beyond thresholds.

DS-209: high-scale synthetic workload
- Run synthetic workloads across many intents, agents, capsules, events,
  proofs, contracts, and peers.

DS-210: resource economics Ralph review
- Review whether resource economics changes execution decisions or merely
  reports numbers.

Exit criteria:

- Resource constraints can change scheduling, routing, market, and approval
  decisions.
- Performance and cost regressions become testable gates.

## Wave 26: Human Command Plane M1, DS-211 To DS-220

Goal: let humans command the substrate without falling back to app operation.

Existential question: can humans control goals, authority, risk, proof,
resources, markets, and memory through one command plane?

Old-world gravity reduced: desktop/chat/dashboard gravity. The human surface
is a command plane for substrate state, not an app replacement.

DS-211: mission command API
- Model missions, goals, constraints, resources, risk tolerance, approval
  policy, and stop conditions.

DS-212: approval consequence compiler
- Generate consequence summaries for authority, side effects, cost, privacy,
  reversibility, and stale approvals.

DS-213: authority and risk narrative model
- Explain who can do what, why, until when, through which policy, and with
  what rollback.

DS-214: command timeline and replay
- Show mission, intent, approval, proof, commit, event, memory, and market
  transitions as a replayable timeline.

DS-215: resource and capital allocation controls
- Let humans allocate budgets, attention, latency, and market capital across
  missions and trust zones.

DS-216: memory and policy edit lifecycle
- Make memory writes, preferences, policy edits, and deletions reviewable and
  reversible.

DS-217: emergency stop drills
- Test global, agent, intent, capability, route, market, and mesh stop
  controls.

DS-218: local command surface service
- Expose a local reference service for command-plane state without turning it
  into a traditional app workflow.

DS-219: human command acceptance tests
- Add acceptance tests where a human goal becomes governed work, proof,
  review, commit, memory, and audit state.

DS-220: human command Ralph review
- Review whether the human is commanding substrate primitives or operating a
  disguised app.

Exit criteria:

- Humans can steer missions through goals, constraints, resources, authority,
  proof, memory, and stop controls.
- Approvals are specific, expiring, replay-safe, and consequence-aware.

## Wave 27: Governed Learning Loop, DS-221 To DS-230

Goal: make learning improve future work without unsafe self-modification.

Existential question: can verified histories become better tools, routes,
memories, policies, and reputations without poisoning the substrate?

Old-world gravity reduced: prompt/log gravity. Learning is causal, governed,
and reversible.

DS-221: proof outcome ingestion
- Ingest verifier results, commits, rollbacks, disputes, costs, and outcomes
  into causal memory.

DS-222: memory poisoning detector
- Detect conflicting, low-confidence, untrusted, adversarial, or
  policy-forbidden memory writes.

DS-223: learning hypothesis model
- Represent learned claims with scope, confidence, evidence, counterexamples,
  and expiry.

DS-224: instrument candidate interface
- Represent candidate tools and improvements separately from production
  instruments.

DS-225: regression promotion gates
- Promote instruments only after benchmarks, verifier evidence, policy checks,
  and rollback plans pass.

DS-226: negative-outcome rollback
- Roll back memories, routes, reputation updates, and instrument promotions
  after bad outcomes.

DS-227: privacy and forgetting enforcement
- Enforce retention, deletion, redaction, tombstones, and trust-zone memory
  boundaries.

DS-228: learning ROI benchmarks
- Measure whether memory, routing, and instrument evolution improve future
  outcomes after costs and failures.

DS-229: closed-loop self-improvement simulation
- Simulate an improvement cycle from outcome to candidate to proof to
  promotion to rollback.

DS-230: learning governance Ralph review
- Review whether learning is governed substrate behavior or just prompt
  accumulation.

Exit criteria:

- Learning can improve outcomes in tests and can also be rejected, rolled
  back, forgotten, or scoped.
- Self-improvement never weakens authority, proof, or policy gates.

## Wave 28: Production Trust And Operations, DS-231 To DS-240

Goal: make private deployment and operation a substrate capability.

Existential question: can the AI-native computer survive installation,
upgrade, backup, restore, key rotation, monitoring, compliance, and disaster?

Old-world gravity reduced: demo/devops gravity. Operation is a first-class
part of the substrate.

DS-231: install profile validator
- Validate local, team, private mesh, enterprise, and verifier deployment
  profiles.

DS-232: backup and restore disaster drill
- Test backup and restore for stores, keys, events, policies, capsules,
  memory, proofs, contracts, and mesh state.

DS-233: key rotation drill
- Exercise rotation, revocation, recovery, trust-domain update, and stale key
  rejection.

DS-234: upgrade canary and rollback
- Add canary checks, compatibility gates, migrations, rollback, and failure
  reports.

DS-235: observability export API
- Export metrics, traces, health, queue depth, events, authority, proof, and
  resource state.

DS-236: compliance evidence package
- Produce audit packages for authority, data lineage, proof, contracts,
  approvals, memory, and revocation.

DS-237: enterprise policy simulation
- Simulate org policies for privacy zones, approvals, routing, retention,
  egress, and audit.

DS-238: disaster recovery runbook tests
- Test operator procedures for restore, key loss, corrupted store, failed
  migration, revoked peer, and emergency stop.

DS-239: operator acceptance suite
- Verify install, start, stop, backup, restore, upgrade, observe, rotate, and
  export workflows.

DS-240: production readiness Ralph review
- Review whether operation is trustworthy enough for real private meshes.

Exit criteria:

- Production operations can be tested without relying on tribal knowledge.
- Restore, upgrade, key rotation, and emergency failures are rehearsed.

## Wave 29: M1 Acceptance And Moat, DS-241 To DS-250

Goal: convert the post-DS150 substrate into an M1 acceptance milestone.

Existential question: does this now look like an AI-native computer substrate,
or still like an agent framework with lots of modules?

Old-world gravity reduced: demo gravity. The milestone is judged by invariant
coverage, interoperability, safety, and accumulation advantage.

DS-241: M1 acceptance criteria
- Codify pass/fail criteria for intent, state teleportation, authority,
  proof, mesh, economy, memory, human command, conformance, and moat.

DS-242: end-to-end mission suite
- Run missions from human goal through scheduling, authority, work, proof,
  commit, memory, and review.

DS-243: cross-machine work market scenario
- Simulate agents buying, selling, verifying, settling, disputing, and
  learning from work across peers.

DS-244: state teleportation hardening
- Demonstrate work state moving between agents, machines, verifiers, and
  humans without reconstructing app context.

DS-245: third-party interop acceptance
- Require reference and third-party-like agents, instruments, verifiers, and
  stores to pass conformance.

DS-246: reputation and network-effects simulator
- Show how verified work history, conformance, and reputation accumulate into
  route, market, and trust advantages.

DS-247: private enterprise mesh scenario
- Simulate an enterprise/private mesh with policy zones, approvals, audit,
  revocation, backup, and compliance export.

DS-248: moat metrics dashboard model
- Track conformance count, verified history, reputation graph density,
  protocol coverage, deployment depth, and ecosystem readiness.

DS-249: M1 grand demo and failure report
- Produce a grand integration demo plus a machine-readable list of remaining
  gaps, shallow areas, and kill criteria risks.

DS-250: AI-native computer M1 review
- Produce the M1 review deciding proceed, pause, rewrite, or redefine the
  target before the next campaign.

Exit criteria:

- The milestone can be judged against the 100% plan without relying on vibes.
- Remaining gaps are explicit enough to generate the next campaign.
