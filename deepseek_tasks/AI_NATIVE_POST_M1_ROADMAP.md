# AI-Native Computer Post-M1 Roadmap

Status: post-M1 execution plan for DS-251 through DS-450

Codex-only alignment source: the 100% AI-native computer vision and M1 review.

DeepSeek rule: generated task files may mention narrow implementation goals,
but must not require or receive private strategy, Ralph, or 100% vision docs.

## Alignment To The 100% Vision

M1 proved a broad substrate surface exists. M2 should reduce the remaining
gravity of the human-centered computer: process managers, apps, files, browser
workflows, SaaS APIs, dashboards, credentials, ad hoc logs, and manual DevOps.

The next waves must make AI-native primitives behave more like a computer that
would have been designed for agents first:

- intent is the process model
- state capsules are the filesystem and session model
- capabilities are the permission and authority model
- proof graphs are the debugger, audit log, and commit system
- mesh routing is the network and work distribution model
- instruments are tools with typed IO, authority, cost, proof, and rollback
- memory is scoped, causal, reversible, and governed
- humans command goals, constraints, capital, risk, and approval
- old-world apps and APIs are compatibility affordances, not the product

Passing `./verify.sh` remains necessary but not sufficient. Each wave should
strengthen a substrate invariant that would be hard to reproduce by wrapping a
chat model in a browser or desktop automation shell.

## Wave 30: Substrate Kernel Contracts, DS-251 To DS-260

Goal: make the kernel-level contracts explicit enough that later work can
compose without hidden assumptions.

Existential question: can this substrate expose a coherent object runtime
instead of a collection of modules?

Old-world gravity reduced: OS process and app framework gravity.

DS-251: substrate object lifecycle
- Model create, activate, suspend, resume, complete, fail, archive, and delete
  transitions for core AI-native objects.

DS-252: substrate invariant engine
- Evaluate invariants over intent, capsule, capability, proof, event, memory,
  contract, route, and instrument objects.

DS-253: deterministic transition runner
- Run state transitions as deterministic operations with inputs, outputs,
  events, proofs, and rollback metadata.

DS-254: kernel error taxonomy
- Classify substrate failures into authority, policy, proof, schema, route,
  resource, memory, instrument, and old-world adapter categories.

DS-255: object address space
- Define stable local and cross-mesh addresses for objects, versions, refs,
  owners, trust domains, and lifecycle states.

DS-256: kernel event index
- Index causal events by object, authority, proof, actor, route, trust domain,
  and mission.

DS-257: substrate boot sequence
- Model bootstrapping identities, stores, policies, root capabilities, local
  daemon state, and recovery checkpoints.

DS-258: kernel health probe
- Report health across stores, keys, event streams, capability state, proof
  queues, mesh links, and old-world adapters.

DS-259: kernel acceptance suite
- Test that core objects obey lifecycle, invariant, transition, and event
  contracts under success and fail-closed paths.

DS-260: substrate kernel Ralph review
- Review whether the substrate now has a coherent runtime contract or remains
  module-shaped.

Exit criteria:

- Core AI-native objects share lifecycle, invariant, transition, and event
  semantics.
- Kernel failures are machine-readable and actionable.

## Wave 31: Intent Operating System, DS-261 To DS-270

Goal: make intent graphs behave like the native process model for agents.

Existential question: can work be compiled, scheduled, paused, resumed,
cancelled, and audited without becoming an app workflow?

Old-world gravity reduced: process manager, cron, task queue, and project app
gravity.

DS-261: intent compiler
- Compile missions and goals into typed intent graphs with constraints,
  dependencies, resources, authority, proofs, and stop conditions.

DS-262: intent dependency graph
- Track dependency, blocker, prerequisite, artifact, proof, and rollback edges
  across intent graphs.

DS-263: intent state machine
- Enforce allowed transitions for planned, ready, running, waiting, blocked,
  reviewing, committed, failed, cancelled, and rolled-back intents.

DS-264: intent preemption model
- Preempt, pause, defer, split, or cancel intents based on budget, risk,
  priority, stale authority, or emergency stop.

DS-265: partial result ledger
- Record partial outputs, checkpoints, proofs, costs, and open risks without
  pretending a task fully succeeded.

DS-266: speculative execution guard
- Allow speculative branches only with bounded authority, explicit discard
  paths, proof requirements, and budget caps.

DS-267: work graph coordinator
- Coordinate multiple agents, instruments, verifiers, and humans across one
  mission-level intent graph.

DS-268: intent replay debugger
- Replay intent state, events, decisions, authority, and proofs to explain why
  work advanced or stopped.

DS-269: intent OS acceptance suite
- Test mission-to-intent compilation, scheduling, preemption, partial results,
  replay, and rollback.

DS-270: intent OS Ralph review
- Review whether intents have become the native process model.

Exit criteria:

- A mission can become a governed work graph without chat babysitting.
- Intent state explains all work, waiting, proof, and rollback behavior.

## Wave 32: Memory As Operating Substrate, DS-271 To DS-280

Goal: make memory behave like governed substrate state, not context stuffing.

Existential question: can agents use memory as scoped causal infrastructure
without poisoning future work?

Old-world gravity reduced: prompt history, file notes, and database dumping
gravity.

DS-271: unified memory record schema
- Unify memories, learned claims, preferences, outcomes, proofs, failures,
  routes, and instrument lessons under one typed record model.

DS-272: causal memory provenance chain
- Require every memory record to cite source events, trust domain, actor,
  confidence, expiry, and policy.

DS-273: memory read authority gate
- Enforce read access by trust zone, sensitivity, mission, actor, capability,
  purpose, and expiry.

DS-274: memory contradiction resolver
- Detect conflicting claims and resolve by evidence, confidence, recency,
  trust domain, or human review.

DS-275: memory snapshot and restore
- Snapshot, export, restore, diff, and rollback scoped memory state without
  losing provenance.

DS-276: memory routing index
- Route memory queries by mission, object refs, proof graph, actor, policy,
  domain, and semantic tags.

DS-277: memory decay and expiry engine
- Apply expiry, decay, revalidation, tombstone, and retention policies to
  learned state.

DS-278: memory poisoning red-team suite
- Test malicious, contradictory, stale, private, and untrusted memory writes.

DS-279: memory substrate acceptance suite
- Verify governed write, read, query, contradiction, forgetting, snapshot, and
  restore behavior.

DS-280: memory substrate Ralph review
- Review whether memory is causal infrastructure rather than a larger prompt.

Exit criteria:

- Memory can improve future decisions while staying scoped, reversible, and
  policy-governed.
- Poisoned or unauthorized memory fails closed.

## Wave 33: Instrument Fabric, DS-281 To DS-290

Goal: make tools become typed, governed, composable instruments.

Existential question: can new capabilities be installed and composed without
returning to app plugins or raw shell permissions?

Old-world gravity reduced: plugin, extension, shell script, and SaaS action
gravity.

DS-281: instrument ABI
- Define typed inputs, outputs, authority, side effects, proof, cost, rollback,
  and version metadata for instruments.

DS-282: instrument discovery index
- Index instruments by capability, schema, trust domain, proof strength, cost,
  latency, reputation, and policy requirements.

DS-283: instrument sandbox profile
- Attach command, filesystem, network, package, environment, and device
  boundaries to instrument execution.

DS-284: instrument capability binding
- Bind attenuated capabilities to an instrument run and deny ambient authority.

DS-285: instrument verifier hooks
- Require preflight, runtime, output, proof, and rollback verifiers for risky
  instruments.

DS-286: instrument composition pipeline
- Compose instruments with typed object refs, state capsules, proof edges, and
  rollback boundaries.

DS-287: instrument provenance ledger
- Record instrument source, version, input hashes, output hashes, verifier
  evidence, policy, and cost.

DS-288: instrument marketplace acceptance
- Test publishing, discovery, install, run, revoke, dispute, and reputation
  paths for instruments.

DS-289: instrument fabric acceptance suite
- Verify instrument ABI, discovery, sandboxing, capability binding,
  composition, provenance, and rollback.

DS-290: instrument fabric Ralph review
- Review whether instruments are AI-native affordances rather than plugins.

Exit criteria:

- Instruments can be discovered, authorized, executed, verified, composed, and
  rolled back as substrate objects.
- Tool power is never ambient.

## Wave 34: Agent-To-Agent Work Internet, DS-291 To DS-300

Goal: make agents able to find, negotiate, delegate, verify, and settle work.

Existential question: can machines cooperate directly through substrate
objects without SaaS APIs, websites, or human-operated workflows?

Old-world gravity reduced: API integration, email, website, and marketplace
gravity.

DS-291: agent address and route book
- Maintain agent addresses, capabilities, trust zones, routes, availability,
  proof requirements, and reputation.

DS-292: agent handshake protocol v2
- Negotiate identity, supported protocols, capabilities, policies, privacy,
  proof requirements, cost, and failure handling.

DS-293: async agent mailbox
- Queue intent offers, proofs, revocations, disputes, receipts, and callbacks
  without modeling human email.

DS-294: agent contract negotiation
- Negotiate scope, deliverables, authority, escrow, proof, deadlines,
  rollback, and dispute paths.

DS-295: delegation tree model
- Track principal, delegate, subdelegate, capability attenuation, expiry,
  proof obligations, and revocation propagation.

DS-296: multi-agent work crew
- Coordinate a crew of agents through roles, capabilities, route choices,
  proofs, costs, and partial results.

DS-297: agent spam and abuse controls
- Deny spam, replayed offers, malicious routes, fake reputation, and
  unauthorized delegation.

DS-298: cross-agent settlement evidence
- Bundle contracts, proofs, receipts, escrow movements, disputes, and
  reputation changes after work.

DS-299: agent internet acceptance suite
- Test discovery, handshake, mailbox, negotiation, delegation, work crew,
  settlement, and abuse paths.

DS-300: agent internet Ralph review
- Review whether this unlocks agent-native cooperation beyond API wrappers.

Exit criteria:

- Agents can exchange work safely through native objects.
- Human-centered communication forms are not required for coordination.

## Wave 35: State Teleportation And Continuity, DS-301 To DS-310

Goal: make work state portable across agents, machines, and time.

Existential question: can a task move without recreating app windows, chat
history, browser state, or local setup?

Old-world gravity reduced: desktop session, folder, tab, and VM gravity.

DS-301: capsule delta stream
- Stream state capsule deltas with refs, hashes, causality, authority, and
  conflict metadata.

DS-302: resumable capsule migration
- Resume interrupted migration across machines without duplicating side
  effects or losing proof history.

DS-303: cross-runtime snapshot
- Capture enough runtime state for intent, memory, policy, proof, instrument,
  and route continuity.

DS-304: identity continuity proof
- Prove that a resumed agent or worker is authorized to continue the same
  mission under the same constraints.

DS-305: machine handoff protocol
- Transfer work between local, VM, peer, and verifier environments with clear
  ownership and rollback.

DS-306: selective encrypted sync
- Sync only authorized capsule subsets across peers by sensitivity, policy,
  purpose, and trust domain.

DS-307: teleport conflict policy
- Resolve conflicting capsule, memory, proof, and artifact updates after
  handoff or offline work.

DS-308: portable session replacement
- Represent the useful parts of a desktop/browser session as substrate state,
  not UI reconstruction.

DS-309: state continuity acceptance suite
- Test delta streams, resumable migration, snapshots, identity continuity,
  encrypted sync, and conflicts.

DS-310: state continuity Ralph review
- Review whether state teleportation is real or just export/import packaging.

Exit criteria:

- Work can move without recreating human UI context.
- Continuity is proven by state, authority, and evidence.

## Wave 36: Authority-Native Security Kernel, DS-311 To DS-320

Goal: make security emerge from object authority and proof, not UI permission
dialogs.

Existential question: can authority be reasoned about, attenuated, revoked,
and audited across all substrate actions?

Old-world gravity reduced: OS permission, credential, and checkbox gravity.

DS-311: authority calculus
- Model authority as principals, objects, actions, scopes, caveats, expiry,
  delegation, proof, and revocation.

DS-312: attenuation proof checker
- Verify that delegated authority never exceeds parent authority and preserves
  caveats.

DS-313: side-effect microkernel
- Route all filesystem, command, git, network, device, market, memory, and
  mesh effects through one policy gateway.

DS-314: policy lattice engine
- Combine allow, deny, require-proof, require-approval, rate-limit, quarantine,
  and emergency-stop policies deterministically.

DS-315: revocation propagation graph
- Propagate revocations through delegation trees, route caches, pending work,
  contracts, proofs, and memory.

DS-316: delegated authority receipts
- Issue receipts for every delegated capability showing issuer, holder,
  caveats, purpose, use, and expiry.

DS-317: zero-trust mesh enforcement
- Require every cross-peer action to carry identity, capability, policy,
  nonce, proof, and trust-domain labels.

DS-318: security kill-switch drill
- Test fast shutdown of risky authority across intents, agents, routes,
  markets, instruments, and side effects.

DS-319: authority security acceptance suite
- Verify authority calculus, attenuation, microkernel routing, policy lattice,
  revocation, receipts, and zero-trust behavior.

DS-320: authority security Ralph review
- Review whether the system denies power by default and grants only scoped
  authority.

Exit criteria:

- Authority is inspectable, attenuable, and revocable everywhere.
- Side effects cannot bypass policy in tests.

## Wave 37: Verification And Proof Fabric M2, DS-321 To DS-330

Goal: make verification the default way work becomes real.

Existential question: can work be trusted through evidence instead of chat
claims, screenshots, or human vibes?

Old-world gravity reduced: manual QA, status update, and screenshot gravity.

DS-321: proof DSL
- Define a small proof description language for claims, evidence, verifiers,
  inputs, outputs, hashes, and acceptance rules.

DS-322: verifier scheduler
- Schedule verifiers by risk, cost, coverage, independence, reputation,
  deadline, and required quorum.

DS-323: evidence graph
- Link claims, evidence, verifier outputs, policies, artifacts, events,
  commits, and disputes.

DS-324: reproducibility metadata
- Record environment, command, dependency, input, seed, time, version, and
  hash metadata for repeatable verification.

DS-325: cross-verifier quorum
- Accept or reject work based on independent verifier quorum and policy.

DS-326: fraud proof model
- Represent contradictory evidence, forged claims, invalid proofs, collusion,
  and challenge windows.

DS-327: challenge-response verifier protocol
- Let peers challenge proof claims and require bounded responses or rollback.

DS-328: proof cache with invalidation
- Cache proofs by inputs, policy, environment, verifier version, and
  dependency hashes with invalidation rules.

DS-329: proof fabric acceptance suite
- Test proof DSL, scheduling, evidence graph, reproducibility, quorum, fraud,
  challenges, and cache invalidation.

DS-330: proof fabric Ralph review
- Review whether proof is now the native commit mechanism.

Exit criteria:

- Important state transitions can be accepted, disputed, or rolled back based
  on explicit evidence.
- Proofs are reproducible enough to be portable across peers.

## Wave 38: Economic Operating Layer M2, DS-331 To DS-340

Goal: make scarce resources, incentives, and settlement shape execution.

Existential question: can compute, proof, attention, money, trust, and
reputation be allocated like operating resources?

Old-world gravity reduced: cloud bill, SaaS subscription, and manual
procurement gravity.

DS-331: resource portfolio model
- Model budget, compute, latency, proof spend, attention, privacy risk, and
  market capital as allocatable portfolios.

DS-332: dynamic work pricing
- Price work by capability, risk, deadline, proof strength, privacy, scarcity,
  reputation, and historical delivery.

DS-333: incentive alignment simulator
- Simulate honest delivery, low-quality work, collusion, fraud, disputes,
  repeat relationships, and reputation effects.

DS-334: proof cost optimizer
- Choose verification depth based on risk, value, reversibility, trust, cost,
  and policy.

DS-335: reputation liquidity model
- Model how verified history improves route selection, pricing, dispute
  outcomes, and market participation.

DS-336: anti-sybil reputation checks
- Detect suspicious identity clusters, reputation farming, circular proofs,
  and collusive settlement.

DS-337: settlement risk reserve
- Reserve budget for disputes, retries, verifier challenges, rollback,
  compensation, and failed deliveries.

DS-338: market stress replay
- Replay market shocks, verifier outages, peer failures, price spikes, and
  malicious counterparties.

DS-339: economic operating acceptance suite
- Test portfolios, pricing, incentives, proof-cost choices, reputation,
  anti-sybil checks, reserves, and stress replay.

DS-340: economic layer Ralph review
- Review whether economics changes execution decisions rather than reporting
  numbers.

Exit criteria:

- The substrate can choose different routes, proofs, and work splits because
  economics says it should.
- Reputation and settlement become durable advantages.

## Wave 39: Human Command Without Apps M2, DS-341 To DS-350

Goal: let humans command the machine without operating its internal workflow.

Existential question: can humans steer goals, authority, risk, memory, proof,
budget, and markets through command objects?

Old-world gravity reduced: dashboard, desktop app, and chat control gravity.

DS-341: command object protocol
- Define command objects for goals, constraints, approvals, policies,
  budgets, memories, stops, and reviews.

DS-342: goal-to-command compiler
- Convert human goals into command objects with missing-info prompts, risk,
  authority, proof, and budget requirements.

DS-343: consequence simulator
- Simulate likely side effects, costs, privacy movement, proof needs,
  rollback options, and failure modes before approval.

DS-344: reversible approval receipts
- Issue specific, expiring, replay-safe approval receipts with scope,
  caveats, revocation, and audit evidence.

DS-345: mission briefing model
- Summarize mission state, blockers, costs, risks, proofs, decisions, and
  suggested human interventions.

DS-346: mission debrief model
- Explain what happened, what changed, what was learned, what failed, what was
  rolled back, and what remains.

DS-347: policy editing workflow
- Treat policy edits as command objects requiring proof, simulation, approval,
  versioning, and rollback.

DS-348: human trust calibration tests
- Test that the command plane does not hide uncertainty, authority, costs,
  failures, or irreversible consequences.

DS-349: command plane acceptance suite
- Verify command objects, goal compilation, consequence simulation,
  approvals, briefings, debriefs, and policy edits.

DS-350: command plane Ralph review
- Review whether the human is commanding a substrate rather than operating an
  app.

Exit criteria:

- Human input becomes governed substrate state.
- Approvals and interventions are specific, reversible where possible, and
  consequence-aware.

## Wave 40: Old-World Dissolution Adapters, DS-351 To DS-360

Goal: make old-world software subordinate by extracting affordances into the
substrate.

Existential question: can apps, websites, files, APIs, and services be reduced
to typed affordances without becoming the architecture?

Old-world gravity reduced: browser, app, email, SaaS, and filesystem gravity.

DS-351: affordance extraction model
- Represent old-world actions as typed affordances with inputs, outputs,
  authority, side effects, proof, and rollback.

DS-352: file tree dissolution adapter
- Convert files and folders into capsule-backed objects with provenance,
  schema, permissions, and reversible projections.

DS-353: API boundary gateway
- Treat external APIs as governed instruments with capabilities, schemas,
  egress policy, cost, proof, and replay metadata.

DS-354: browser action quarantine
- Model browser-like actions as untrusted old-world affordances with strict
  quarantine, proof, and no ambient session authority.

DS-355: workflow decomposition engine
- Decompose old-world workflows into intents, instruments, approvals, proofs,
  state updates, and rollback plans.

DS-356: credential minimization layer
- Replace raw credentials with attenuated, purpose-bound, expiring authority
  records for old-world adapters.

DS-357: old-world evidence capture
- Capture receipts, snapshots, hashes, API responses, artifacts, and side
  effects as proof graph evidence.

DS-358: adapter risk classifier
- Score old-world affordances by authority, reversibility, privacy, cost,
  nondeterminism, and proof difficulty.

DS-359: old-world dissolution acceptance suite
- Test affordance extraction, file projection, API gateway, browser
  quarantine, workflow decomposition, credentials, evidence, and risk.

DS-360: old-world dissolution Ralph review
- Review whether compatibility adapters reduce app gravity or preserve it.

Exit criteria:

- Old-world tools are treated as constrained affordance providers.
- The product remains the substrate, not app automation.

## Wave 41: Distributed Mesh Production M2, DS-361 To DS-370

Goal: make private meshes usable across real deployment boundaries.

Existential question: can multiple machines act like one governed substrate
without centralizing trust?

Old-world gravity reduced: centralized SaaS, VPN, and cloud-control-plane
gravity.

DS-361: peer lifecycle manager
- Model invite, join, attest, activate, suspend, revoke, rotate, quarantine,
  and remove states for peers.

DS-362: multi-tenant trust zones
- Enforce personal, team, enterprise, contractor, verifier, and public zones
  across identity, memory, work, and routing.

DS-363: offline-first work queue
- Queue work, proofs, revocations, settlements, and capsule sync during
  network loss and reconcile on reconnect.

DS-364: mesh replication policy
- Replicate only authorized events, capsules, proofs, memory, and indexes by
  trust zone and purpose.

DS-365: cross-mesh identity bridge
- Bridge identities between private meshes with explicit trust, constraints,
  proof requirements, and revocation.

DS-366: edge and local compute routing
- Route work between local machine, VM, peer, verifier, and remote worker by
  data locality, privacy, latency, and cost.

DS-367: mesh governance votes
- Model policy changes, peer admission, emergency actions, and protocol
  upgrades with quorum and audit.

DS-368: mesh incident simulation
- Simulate compromised peer, lost key, delayed revocation, split brain,
  malicious verifier, and data egress incident.

DS-369: production mesh acceptance suite
- Test peer lifecycle, trust zones, offline queue, replication, identity
  bridge, compute routing, governance, and incidents.

DS-370: production mesh Ralph review
- Review whether private meshes can become a deployment moat.

Exit criteria:

- Private meshes continue safely across outages, boundaries, and incidents.
- Trust remains local and explicit.

## Wave 42: Governed Self-Improvement M2, DS-371 To DS-380

Goal: make the system improve itself without granting itself unsafe power.

Existential question: can verified outcomes produce better instruments,
routes, policies, and memories under governance?

Old-world gravity reduced: prompt tuning, ad hoc eval, and manual tool
refactor gravity.

DS-371: improvement opportunity miner
- Mine failures, slow routes, costly proofs, repeated tasks, disputes, and
  human interventions for improvement candidates.

DS-372: candidate experiment plan
- Create experiment plans with hypothesis, scope, data, verifier, budget,
  risk, rollback, and promotion criteria.

DS-373: synthetic regression environment
- Run candidate changes against synthetic missions, adversarial cases,
  conformance fixtures, and cost benchmarks.

DS-374: policy-safe candidate synthesis
- Represent generated instrument or policy changes as quarantined candidates
  without production authority.

DS-375: improvement verifier bundle
- Bundle benchmark, proof, security, privacy, compatibility, and rollback
  evidence for candidate promotion.

DS-376: guarded promotion controller
- Promote candidates only through approvals, gates, staged rollout,
  monitoring, and rollback plans.

DS-377: self-improvement rollback memory
- Remember bad promotions and failed hypotheses so they are not repeated
  without stronger evidence.

DS-378: improvement ROI accounting
- Measure improvement value net of compute, proof cost, failures, human
  attention, and rollback risk.

DS-379: self-improvement acceptance suite
- Test mining, experiment planning, synthetic regression, candidate
  quarantine, verifier bundles, promotion, rollback memory, and ROI.

DS-380: self-improvement Ralph review
- Review whether learning increases capability without weakening safety.

Exit criteria:

- Improvements require evidence before authority.
- The system can reject, remember, and roll back bad self-changes.

## Wave 43: Protocol Standardization And Ecosystem, DS-381 To DS-390

Goal: make the substrate easier for outsiders to implement and verify.

Existential question: can third parties build compatible agents,
instruments, verifiers, and stores without our private code?

Old-world gravity reduced: private SDK, app store, and platform lock-in
gravity.

DS-381: protocol spec generator
- Generate public specs from schemas, fixtures, lifecycle rules, conformance
  cases, and examples.

DS-382: schema registry model
- Register object schemas, versions, migrations, deprecations, compatibility,
  and conformance requirements.

DS-383: conformance badge model
- Issue badges for agent, instrument, verifier, store, mesh, memory, and
  market conformance levels.

DS-384: third-party package manifest
- Define manifests for outside implementations with capabilities, protocols,
  schemas, tests, proofs, and support metadata.

DS-385: compatibility bridge planner
- Plan bridges between protocol versions or partial implementations with
  explicit risk and migration paths.

DS-386: reference vectors expansion
- Expand canonical vectors for objects, envelopes, signatures, bundles,
  proofs, memory, mesh, and economy.

DS-387: external verifier adapter kit
- Provide a minimal adapter contract for independent verifiers to run and
  report evidence.

DS-388: ecosystem onboarding scenario
- Simulate an outside implementer publishing an agent, passing conformance,
  joining a mesh, and earning reputation.

DS-389: protocol ecosystem acceptance suite
- Test spec generation, schema registry, badges, manifests, bridges, vectors,
  verifier adapters, and onboarding.

DS-390: ecosystem protocol Ralph review
- Review whether openness strengthens the moat through standards and network
  effects.

Exit criteria:

- Compatibility is testable without private implementation knowledge.
- Openness becomes a defensible ecosystem advantage.

## Wave 44: Observability Forensics And Governance, DS-391 To DS-400

Goal: make the substrate inspectable after success, failure, attack, or
dispute.

Existential question: can every important decision be reconstructed from
events, proofs, policies, and authority?

Old-world gravity reduced: log scraping, screenshots, and tribal debugging
gravity.

DS-391: substrate black-box recorder
- Record decision inputs, policies, authority, events, proofs, resource
  choices, route choices, and outputs.

DS-392: forensic replay engine
- Replay incidents by mission, object, actor, capability, proof, route,
  memory, market, or time range.

DS-393: decision trace query language
- Query why an action happened, who authorized it, what evidence existed, and
  what alternatives were rejected.

DS-394: ownership and accountability graph
- Link principals, delegates, instruments, verifiers, policies, approvals,
  and side effects.

DS-395: policy diff and impact analyzer
- Explain how policy changes alter authority, routing, approvals, memory,
  cost, and proof requirements.

DS-396: incident response package
- Produce packages for compromised key, bad memory, bad verifier, failed
  migration, unauthorized side effect, or disputed settlement.

DS-397: audit export query profiles
- Export evidence for security, privacy, compliance, finance, operations,
  and human approval audits.

DS-398: governance simulation replay
- Simulate policy proposals, votes, emergency actions, appeals, and rollback
  consequences before execution.

DS-399: forensics governance acceptance suite
- Test recorder, replay, trace queries, accountability, policy diff, incident
  packages, audit exports, and governance simulation.

DS-400: forensics governance Ralph review
- Review whether the substrate is debuggable and governable at scale.

Exit criteria:

- Decisions can be reconstructed without trusting chat transcripts.
- Governance actions are simulated and auditable.

## Wave 45: Performance Scale And Locality, DS-401 To DS-410

Goal: make the substrate scale without becoming slow ceremonial middleware.

Existential question: can AI-native safety, proof, and portability survive
large workloads?

Old-world gravity reduced: single-process script and demo-scale gravity.

DS-401: object store index planner
- Plan indexes for refs, lifecycle, authority, proof, events, memory, routes,
  contracts, and trust domains.

DS-402: event log segmentation
- Segment event logs by object, mission, trust zone, time, proof, and
  compaction policy.

DS-403: parallel intent scheduler
- Run independent intents in parallel while preserving dependencies,
  authority, budget, and proof ordering.

DS-404: route cache and invalidation
- Cache route decisions by capability, cost, latency, reputation, privacy,
  and policy with invalidation triggers.

DS-405: memory compaction planner
- Compact memory while preserving evidence, confidence, contradictions,
  expiry, and rollback.

DS-406: proof workload sharder
- Shard verifier work by risk, cost, independence, data locality, and quorum.

DS-407: mesh load balancer
- Balance work across peers while respecting privacy, authority, cost,
  reputation, and failure domains.

DS-408: scale benchmark generator
- Generate benchmark scenarios for thousands of intents, events, proofs,
  memories, routes, capabilities, and contracts.

DS-409: scale acceptance suite
- Test indexes, segmentation, parallel scheduling, route cache, memory
  compaction, proof sharding, load balancing, and benchmarks.

DS-410: scale Ralph review
- Review whether scale pressures break the substrate model.

Exit criteria:

- Safety primitives remain active under scale.
- Resource and locality choices improve measurable behavior.

## Wave 46: Real Work Packs Without Apps, DS-411 To DS-420

Goal: package concrete useful work as substrate-native packs, not apps.

Existential question: can humans get practical outcomes from intent,
authority, proof, memory, and instruments without traditional software?

Old-world gravity reduced: productivity app, workflow tool, and vertical SaaS
gravity.

DS-411: code project work pack
- Package code change, tests, review, commit proposal, rollback, and memory
  learning as a reusable work pack.

DS-412: research synthesis work pack
- Package source ingestion, claims, citations, evidence, contradictions,
  summary, and review as governed work.

DS-413: data cleaning work pack
- Package schema inference, transformation, validation, provenance, rollback,
  and proof for structured data.

DS-414: procurement negotiation work pack
- Package requirement, offer discovery, negotiation, escrow, proof, dispute,
  and reputation for agent markets.

DS-415: compliance evidence work pack
- Package policy, authority, lineage, approvals, proof, retention, and audit
  export for compliance work.

DS-416: incident response work pack
- Package detection, containment, evidence, revocation, rollback, recovery,
  and report generation.

DS-417: multi-agent vendor scenario
- Simulate a human mission fulfilled by multiple agent vendors, verifiers,
  settlement, memory, and reputation.

DS-418: work pack registry
- Register packs by intent templates, required authority, instruments,
  verifiers, risks, costs, and expected outputs.

DS-419: real work pack acceptance suite
- Test code, research, data, procurement, compliance, incident, vendor, and
  registry paths.

DS-420: real work pack Ralph review
- Review whether packs are outcomes on a substrate rather than apps.

Exit criteria:

- Practical work is reusable without creating human-centered applications.
- Packs compose with authority, proof, memory, economy, and rollback.

## Wave 47: Private Deployment And Operations M2, DS-421 To DS-430

Goal: make the substrate deployable as private infrastructure.

Existential question: can a person, team, or enterprise operate this as a
private AI-native computer?

Old-world gravity reduced: fragile dev setup and centralized service gravity.

DS-421: private install manifest
- Define install manifests for solo, team, enterprise, verifier, and worker
  nodes with stores, keys, policies, and ports.

DS-422: bootstrap key ceremony
- Model root key creation, backup, recovery, rotation, delegation, and
  emergency access without leaking raw secrets.

DS-423: daemon bootstrap supervisor
- Start, stop, inspect, repair, and recover local substrate services with
  state and health evidence.

DS-424: private mesh bootstrap
- Create a private mesh from invitations, identity proofs, trust zones,
  replication policy, and peer lifecycle state.

DS-425: secure update channel
- Model update metadata, signatures, canary rules, migration checks,
  rollback, and compatibility gates.

DS-426: operator command CLI
- Provide operator commands for status, backup, restore, rotate, invite,
  revoke, upgrade, export, and emergency stop.

DS-427: deployment backup policy
- Define backup schedules, scopes, retention, encryption, restore tests,
  key dependencies, and audit evidence.

DS-428: operations health dashboard model
- Model health, queues, keys, proofs, mesh, storage, budget, policy, and
  incidents as machine-readable state.

DS-429: private deployment acceptance suite
- Test install manifests, key ceremony, daemon bootstrap, mesh bootstrap,
  update channel, operator CLI, backup policy, and health state.

DS-430: private deployment Ralph review
- Review whether private operation can become a real product moat.

Exit criteria:

- Deployment is reproducible enough to survive upgrades and failures.
- Private operation does not require centralized trust.

## Wave 48: Moat And Ecosystem Compounding, DS-431 To DS-440

Goal: model the compounding advantages that make the substrate hard to copy.

Existential question: can verified history, protocol adoption, reputation,
private deployments, and work packs create defensible network effects?

Old-world gravity reduced: feature checklist and model-wrapper gravity.

DS-431: moat metric ontology
- Define metrics for verified work, protocol coverage, conformance, reputation,
  deployment depth, work packs, verifier diversity, and switching cost.

DS-432: verified history compounding model
- Model how more proofs, outcomes, memories, and reputation improve future
  routing, pricing, trust, and automation.

DS-433: conformance network effect simulator
- Simulate how agents, instruments, verifiers, stores, and meshes benefit from
  shared protocol conformance.

DS-434: private deployment stickiness model
- Model switching costs from local state, policies, reputation, work packs,
  compliance evidence, and private mesh history.

DS-435: ecosystem flywheel simulator
- Simulate the loop between work packs, third-party implementations,
  verifiers, reputation, conformance, and private deployments.

DS-436: competitive replication risk model
- Identify which capabilities are easy to clone, which require history, and
  which depend on network effects or trust.

DS-437: platform neutrality scorecard
- Score whether the substrate avoids dependency on one LLM, cloud, app store,
  OS, browser, API provider, or payment rail.

DS-438: strategic kill criteria tracker
- Track evidence that should force a pivot, rewrite, narrower wedge, or
  bigger bet.

DS-439: moat acceptance suite
- Test moat metrics, compounding, conformance effects, stickiness, flywheel,
  replication risk, neutrality, and kill criteria.

DS-440: moat Ralph review
- Review whether the moat is architectural and networked or just execution
  speed.

Exit criteria:

- Moat claims become testable models.
- Strategy stays connected to substrate capabilities, not slogans.

## Wave 49: M2 Acceptance And Next 100 Percent Plan, DS-441 To DS-450

Goal: convert the post-M1 buildout into an M2 milestone and a sharper path to
100%.

Existential question: are we building a new AI-native computer substrate or a
large agent framework?

Old-world gravity reduced: endless feature expansion gravity.

DS-441: M2 acceptance matrix
- Codify pass, partial, fail, and unknown criteria across kernel, intent,
  memory, instruments, agent internet, state, authority, proof, economics,
  command, old-world adapters, mesh, learning, ecosystem, forensics, scale,
  work packs, deployment, and moat.

DS-442: M2 end-to-end substrate scenario
- Run one scenario from human goal to intent graph, agent delegation, work
  pack, proof, settlement, memory learning, and audit export.

DS-443: non-app computer comparison
- Compare substrate primitives against files, apps, browser, APIs, OS
  processes, permissions, logs, and SaaS workflows.

DS-444: third-party red-team scenario
- Simulate outside agents, malicious content, verifier disagreement, stale
  authority, and failed settlement.

DS-445: private mesh customer scenario
- Simulate a private team or enterprise using the substrate for useful work
  without exposing data to a central service.

DS-446: substrate completeness score
- Score coverage, integration depth, safety, portability, interoperability,
  human command, economic behavior, and moat.

DS-447: remaining ancient-computer dependencies
- List all places still relying on files, apps, shell, browser, APIs,
  credentials, dashboards, or manual DevOps as primary abstractions.

DS-448: next wedge recommender
- Recommend the highest-leverage wedge based on proof, usefulness, moat,
  difficulty, cost, and remaining gaps.

DS-449: M2 grand demo and gap report
- Produce a grand integration demo plus machine-readable gaps, kill criteria,
  and next-campaign tasks.

DS-450: M2 acceptance Ralph review
- Review whether to proceed, pivot, rewrite foundations, narrow the wedge, or
  scale toward a public/private ecosystem.

Exit criteria:

- M2 is judged against the 100% plan with concrete evidence.
- The next campaign is generated from gaps, not vibes.
