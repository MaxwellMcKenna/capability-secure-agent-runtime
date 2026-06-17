# AI-Native Computer Roadmap To 100%

Status: post-DS-050 execution plan  
Companion spec: `docs/AI_NATIVE_COMPUTER_1.0_SPEC.md`  
Principle: DeepSeek can implement batches, but Codex should remain architect,
reviewer, and integration gate.

## Ralph Loop Requirement

Every wave must start and end with a Ralph loop:

1. Reality: what would make the wave unimpressive or false?
2. Abstraction: what old-world concept is still hiding inside the design?
3. Leverage: what unlock becomes possible only because the substrate exists?
4. Protocol: what must become portable and testable?
5. Hardening: what security, economic, memory, or operational failure can kill
   it?

No wave should be considered complete just because `./verify.sh` passes. It is
complete when it answers its existential question and reduces dependence on
the old-world computer model.

## Read This First

The current DS-002 through DS-050 baseline is M0: a working local skeleton.
The remaining work is not just "more modules." It is hardening, protocol
definition, distribution, security, economics, memory, product control, and
ecosystem formation.

This roadmap is intentionally larger than one implementation burst. Each wave
should produce tests, docs, and runnable verification. If a wave cannot pass
`./verify.sh`, it is not done.

## Execution Rules

1. Every task must include tests.
2. Every new object must have schema, lifecycle, and event semantics.
3. Every side-effecting action must pass through a capability check.
4. Every state transition must emit a causal event.
5. Every protocol must include conformance tests.
6. Every network feature must include offline/local simulation tests.
7. Every economy feature must remain fake-credit until policy and compliance
   boundaries are explicit.
8. Every old-world adapter must be subordinate to the AI-native authority
   layer.
9. Every self-improvement feature must include rollback and regression gates.
10. No task may silently weaken existing tests.
11. Every wave must update or add conformance checks.
12. Every wave must state which old-world gravity trap it reduces.
13. Every wave must include at least one adversarial or failure-mode test.
14. Every wave must preserve a human-readable audit path.
15. Every wave must include a stop/go review before the next wave.

## Wave Gate Questions

- Wave 10: can the object model be stable and portable?
- Wave 11: can the local kernel actually govern work?
- Wave 12: can authority survive adversarial agents and untrusted content?
- Wave 13: can multiple machines safely behave as one substrate?
- Wave 14: can proof govern commits and settlement?
- Wave 15: can an agent economy price and settle real work?
- Wave 16: can memory and self-improvement improve outcomes safely?
- Wave 17: can humans command the substrate without falling back to apps?
- Wave 18: can this be operated outside the lab?
- Wave 19: can third parties interoperate?

## Stop/Go Reviews

After each wave, create a short review artifact:

```text
docs/reviews/WAVE_<N>_RALPH_REVIEW.md
```

The review must answer:

- What was built?
- What old-world dependency was reduced?
- What new substrate capability exists?
- Which invariants are now stronger?
- Which tests prove it?
- What failed, drifted, or remains shallow?
- Should the next wave proceed, pause, or be rewritten?

## Wave 10: Schema And Protocol Foundation, DS-051 To DS-060

Goal: make the M0 primitives stable enough to build on.

Existential question: can the object model be stable, portable, and strict
enough that future waves build substrate semantics instead of ad hoc modules?

Old-world gravity reduced: file/API gravity. Canonical refs, bundles,
envelopes, and schemas prevent "just pass files or JSON blobs around" drift.

DS-051: canonical object schemas
- Define versioned schemas for Intent, Capsule, Capability, Agent, Instrument,
  Contract, Proof, Event, Memory, Constraint, Resource, Route, and Commit.
- Add round-trip serialization tests.

DS-052: migration framework
- Add SQLite migrations for AI-native stores.
- Add migration version tables and upgrade tests.

DS-053: event normalization
- Standardize CausalLedger event envelope fields.
- Require object_ref, actor_id, authority_ref, and correlation_id where
  applicable.

DS-054: object reference format
- Create canonical references such as `ai://intent/<id>` and
  `ai://capsule/<id>`.
- Update namespace and ledger tests.

DS-055: protocol envelope package
- Add shared signed envelope types for intent, capsule, contract, proof, and
  mesh messages.

DS-056: schema conformance suite
- Add tests that validate all persisted objects against schemas.

DS-057: import/export bundle
- Add portable bundle format for moving a set of intents, capsules, grants,
  events, and proofs together.

DS-058: compatibility migration from DS-050 objects
- Provide adapters so current stores can be upgraded without data loss.

DS-059: object diff and patch
- Add typed diffs for capsules, contracts, instruments, and policy objects.

DS-060: schema/protocol documentation
- Publish docs for all canonical objects and protocol envelopes.

Exit criteria:

- Existing DS-050 tests still pass.
- All core objects serialize, validate, migrate, export, and import.
- A Wave 10 Ralph review recommends proceed, pause, or rewrite before DS-061.

## Wave 11: Local AI-Native Kernel, DS-061 To DS-070

Goal: turn the daemon into a real local kernel facade.

Existential question: can the local kernel govern real work instead of merely
storing objects?

Old-world gravity reduced: app/process/workflow gravity. Intents become
schedulable governed actors rather than task records.

DS-061: intent scheduler
- Add priority, dependency, deadline, pause/resume/cancel, and retry support.

DS-062: agent execution actor
- Run agents as supervised actors bound to an intent, policy, and capability
  set.

DS-063: resource allocator
- Track model calls, CPU time, wall time, storage, money credits, and human
  attention budget per intent.

DS-064: policy engine
- Centralize constraint evaluation across command, market, mesh, memory, and
  commit actions.

DS-065: side-effect gateway
- Route filesystem, command, git, network, browser, and device actions through
  one capability-checked gateway.

DS-066: default shadow execution
- Require shadow execution for risky actions before commit.

DS-067: recovery manager
- Add crash recovery, partial run cleanup, replay, and stuck-intent detection.

DS-068: daemon state inspection API
- Add query endpoints for intents, actors, resources, events, authority, and
  pending approvals.

DS-069: local dogfood CLI
- Make the CLI able to create an intent, allocate resources, run an agent,
  inspect proof, and commit result.

DS-070: kernel integration tests
- Add end-to-end tests for scheduling, resource limits, policy denial,
  recovery, and commit gating.

Exit criteria:

- One local machine can run real bounded work through the AI-native kernel.
- No side-effecting local work bypasses policy, event, and capability gates in
  tests.

## Wave 12: Capability And Security Hardening, DS-071 To DS-080

Goal: make authority credible.

Existential question: can authority survive compromised agents, untrusted
content, stale grants, and distributed replay?

Old-world gravity reduced: permission gravity. Capabilities become precise
invocation authority rather than broad scopes.

DS-071: public-key capability tokens
- Add issuer, audience, expiry, caveats, parent, nonce, invocation binding, and
  signature verification.

DS-072: replay protection
- Add nonce store and replay denial tests for agent messages and capabilities.

DS-073: distributed revocation model
- Add revocation events, revocation proofs, cache behavior, and tests.

DS-074: data-flow labels
- Track trusted control data separately from untrusted content.

DS-075: prompt-injection boundary tests
- Add adversarial tests where untrusted content attempts to mint authority,
  change goals, or trigger side effects.

DS-076: secret and privacy policy engine
- Add policy classes for secrets, PII, external communication, and
  irreversible actions.

DS-077: capability delegation ceremony
- Define how humans and agents grant, attenuate, delegate, and revoke
  authority.

DS-078: security audit report generator
- Produce machine-readable and human-readable authority audit reports.

DS-079: threat model update
- Update threat model for distributed agents, markets, self-improvement, and
  old-world adapters.

DS-080: security conformance suite
- Add fail-closed tests for every action boundary.

Exit criteria:

- No side-effecting path bypasses capability checks in tests.
- Prompt-injection and stale-authority tests fail closed.

## Wave 13: Distributed Mesh, DS-081 To DS-090

Goal: make multiple machines act as one AI-native substrate.

Existential question: can multiple machines safely behave as one substrate
without centralizing all trust?

Old-world gravity reduced: API/SaaS gravity. Peers exchange state, proofs,
authority, and routes through protocol rather than bespoke integrations.

DS-081: signed agent identity v1
- Add stable agent identity, keys, trust domains, and rotation.

DS-082: peer discovery transport
- Support local network and static peer manifests.

DS-083: reliable AgentPort
- Add delivery IDs, acknowledgements, retry, dedupe, and replay protection.

DS-084: encrypted capsule sync
- Add encrypted capsule export/import and peer-scoped views.

DS-085: route planner v2
- Route by capability, cost, reputation, privacy zone, availability, and proof
  strength.

DS-086: distributed event reconciliation
- Merge causal events from multiple peers with conflict detection.

DS-087: mesh health and observability
- Add peer liveness, queue depth, failure reason, and route history.

DS-088: cross-machine contract lifecycle
- Run contract negotiation, proof, and settlement across two simulated peers.

DS-089: private mesh policy zones
- Add policies for local-only, org-only, approved-peer, and public routing.

DS-090: distributed mesh integration tests
- Simulate peer loss, duplicate messages, stale revocation, and capsule
  conflict.

Exit criteria:

- Two or more machines can safely delegate work and exchange state.
- Peer loss, duplicate messages, stale revocation, and capsule conflict are
  tested.

## Wave 14: Verification And Commit Semantics, DS-091 To DS-100

Goal: make proof a substrate layer, not a testing afterthought.

Existential question: can proof govern commits, settlement, rollback, and
human approval?

Old-world gravity reduced: log/test gravity. Verification becomes a state
transition gate, not a post-hoc report.

DS-091: proof object model
- Define proof claims, evidence, witness, verifier, confidence, and scope.

DS-092: verifier attestations
- Sign verifier results and bind them to object refs and state hashes.

DS-093: reproducible shadow runs
- Capture inputs, environment, command, outputs, hashes, and verifier records.

DS-094: commit graph
- Model proposed, verified, committed, rejected, reverted, and compensated
  states.

DS-095: verifier marketplace hooks
- Allow agents to request external verifier work through contracts.

DS-096: policy simulation
- Simulate whether a proposed intent graph would violate policy before
  execution.

DS-097: rollback and compensation
- Add first-class rollback plans and compensating actions for commits.

DS-098: proof review queue
- Add human and agent review flow for high-risk proofs.

DS-099: adversarial verifier tests
- Test lying verifiers, stale proofs, mismatched state hashes, and partial
  evidence.

DS-100: verification spec docs
- Publish proof and commit semantics with conformance examples.

Exit criteria:

- High-risk commits require bound proof and can be audited or reverted.
- A proof cannot verify a different state than the one being committed.

## Wave 15: Agent Economy V1, DS-101 To DS-110

Goal: make work delegation economically meaningful.

Existential question: can agents price, buy, sell, prove, settle, dispute, and
build reputation for bounded work?

Old-world gravity reduced: SaaS/workflow gravity. Work becomes a contract over
state, authority, proof, risk, and settlement.

DS-101: unified listing schema
- Normalize listings for agents, instruments, verifiers, compute, and human
  review.

DS-102: bid and auction mechanisms
- Add fixed price, reverse auction, and quality-weighted selection.

DS-103: escrow policy v2
- Bind escrow to contracts, proofs, deadlines, and disputes.

DS-104: reputation graph
- Replace flat scores with graph reputation by capability, verifier, domain,
  and counterparty.

DS-105: market risk engine
- Estimate fraud, non-delivery, privacy, latency, and cost risk.

DS-106: dispute process v2
- Support evidence bundles, verifier witnesses, partial settlement, and appeal.

DS-107: pricing history
- Track prices by capability, quality, latency, demand, and proof strength.

DS-108: budget-aware planner
- Let intents allocate budget across subcontracts and routes.

DS-109: fake-credit economy stress tests
- Simulate sybil, collusion, non-delivery, bad verifier, and liquidity shocks.

DS-110: economy docs and CLI
- Provide inspectable market, contract, escrow, dispute, and reputation views.

Exit criteria:

- Agents can safely buy and sell bounded work in a fake-credit economy.
- Sybil, collusion, non-delivery, and bad-verifier simulations exist.

## Wave 16: Memory And Self-Improvement, DS-111 To DS-120

Goal: make the substrate learn from verified outcomes.

Existential question: can the substrate improve future outcomes without
poisoning memory, weakening authority, or promoting unsafe tools?

Old-world gravity reduced: prompt/log gravity. Learning is grounded in causal
events, proofs, outcomes, and governed promotion.

DS-111: causal memory graph
- Represent observations, beliefs, procedures, preferences, failures, and
  outcomes with provenance.

DS-112: memory write policy
- Require scope, confidence, source, retention, and deletion semantics.

DS-113: memory query planner
- Query memory by intent, capability, object ref, causal chain, and trust zone.

DS-114: instrument promotion pipeline
- Promote successful one-off scripts into instruments only after verifier and
  regression gates.

DS-115: instrument evolution rollback
- Roll back evolved instruments that regress quality, safety, or cost.

DS-116: skill lineage
- Track ancestry, variants, benchmarks, and deployment status of instruments.

DS-117: self-improvement sandbox
- Separate candidate improvements from production runtime.

DS-118: forgetting and privacy
- Add retention, deletion, redaction, and memory tombstone semantics.

DS-119: learning benchmarks
- Measure whether memory and instrument evolution improve future intents.

DS-120: self-improvement governance
- Add policies for what the system may change without human approval.

Exit criteria:

- The substrate improves tools and decisions from verified outcomes without
  unsafe self-modification.
- Bad learning can be rolled back and deleted according to policy.

## Wave 17: Human Command Surface, DS-121 To DS-130

Goal: give humans command of the AI-native computer without returning to apps.

Existential question: can humans command goals, authority, proof, resources,
risk, markets, and memory without operating apps?

Old-world gravity reduced: desktop/chat gravity. The human surface becomes a
command plane, not an app or chat replacement.

DS-121: command model API
- Add APIs for mission, intent graph, authority, proof, resources, market,
  memory, and risk.

DS-122: approval queue
- Add structured approval requests with consequence summaries and expiry.

DS-123: authority dashboard data model
- Show who can do what, why, until when, and how to revoke it.

DS-124: proof and risk review model
- Present proof status, verifier confidence, risk, and rollback plan.

DS-125: resource dashboard model
- Track spend, budgets, bottlenecks, and projected cost.

DS-126: market dashboard model
- Track listings, bids, contracts, disputes, and reputation.

DS-127: memory review model
- Show memory writes, source, confidence, scope, and delete controls.

DS-128: emergency stop
- Implement global, per-agent, per-intent, and per-capability stop controls.

DS-129: human preference capture
- Store preferences as scoped, reviewable policy objects.

DS-130: command surface reference UI
- Build a minimal local UI over these APIs for dogfooding.

Exit criteria:

- A human can operate the substrate by controlling goals, authority, resources,
  proof, memory, and risk.
- Every approval has consequence summary, expiry, and replay protection.

## Wave 18: Production Packaging, DS-131 To DS-140

Goal: make the system deployable and operable.

Existential question: can the substrate survive installation, upgrade, backup,
restore, monitoring, key rotation, and enterprise policy outside the lab?

Old-world gravity reduced: demo gravity. Production operation becomes part of
the substrate, not a later wrapper.

DS-131: package layout
- Create installable packages and clear service entrypoints.

DS-132: daemon service management
- Add launchd/systemd examples and lifecycle commands.

DS-133: backup and restore
- Back up and restore stores, keys, events, capsules, and policies.

DS-134: upgrade safety
- Add preflight checks, migrations, rollback, and compatibility tests.

DS-135: key management
- Add key storage, rotation, revocation, and recovery procedures.

DS-136: observability
- Add metrics, structured logs, traces, health checks, and event export.

DS-137: enterprise policy pack
- Add org policy templates for data, approvals, routing, and audit.

DS-138: compliance exports
- Export authority, events, proofs, contracts, and data lineage.

DS-139: performance benchmarks
- Measure scheduler, ledger, capability gate, mesh, capsule sync, and verifier
  throughput.

DS-140: production runbook
- Write operator docs for local, team, and private mesh deployment.

Exit criteria:

- The substrate can be installed, upgraded, backed up, observed, and operated.
- Upgrade and restore failures are tested.

## Wave 19: Standards And Ecosystem, DS-141 To DS-150

Goal: make the platform bigger than this repo.

Existential question: can third parties interoperate without private
implementation knowledge?

Old-world gravity reduced: app-store gravity. Ecosystem participation is based
on protocols, conformance, proofs, and portable objects.

DS-141: public protocol specs
- Publish versioned specs for intent, capsule, capability, agent port, proof,
  contract, mesh, memory, and economy protocols.

DS-142: SDK package
- Provide Python SDK wrappers for agents, instruments, verifiers, and stores.

DS-143: TypeScript SDK
- Provide browser/node-compatible protocol clients.

DS-144: conformance runner
- Build a standalone conformance runner third parties can use.

DS-145: reference agent
- Ship a minimal compliant agent implementation.

DS-146: reference verifier
- Ship a minimal compliant verifier implementation.

DS-147: reference instrument pack
- Ship safe sample instruments with manifests, tests, and proofs.

DS-148: marketplace publishing format
- Define how instruments, verifiers, and agents are published and reviewed.

DS-149: third-party simulation
- Simulate non-repo agents joining the mesh and passing conformance.

DS-150: ecosystem docs
- Write implementer docs, examples, threat notes, and migration guidance.

Exit criteria:

- Another implementation can interoperate with the reference substrate.
- The conformance runner can judge a third-party-like implementation fixture.

## Beyond DS-150

After DS-150, the work becomes less about adding substrate pieces and more
about scale:

- real distributed deployments
- real users
- real enterprise/private meshes
- third-party agents and instruments
- economics with legal/compliance boundaries
- standardization
- security audits
- model-provider neutrality
- hardware and datacenter integration

The 100% target is not a fixed task count. DS-150 is the next serious milestone
from M0 toward a defensible AI-native computer.
