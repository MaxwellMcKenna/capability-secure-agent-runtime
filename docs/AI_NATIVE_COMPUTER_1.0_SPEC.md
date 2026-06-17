# AI-Native Computer 1.0 Specification

Status: founding target specification  
Audience: architects, implementation agents, security reviewers, protocol designers  
Current implementation baseline: DS-002 through DS-050 green

## Ralph-Hardened Thesis

This spec has passed through a Ralph loop: an adversarial review for reality,
abstraction, leverage, protocol, and hardening.

The sharpened thesis is:

> The AI-native computer is not an agent framework. It is a substrate where
> intent, state, authority, proof, memory, resource allocation, agent identity,
> work contracts, and human command are native operating objects.

The system is revolutionary only if it reduces dependence on apps, files,
browser sessions, SaaS workflows, broad user permissions, and human-operated
interfaces. If it merely wraps those things with agents, it is not the target.

## Purpose

This document defines the 100% target for the AI-native computer.

The current repository proves that the first primitives can exist and compose.
It does not yet prove the full thesis. The full thesis is that the computer
should be rebuilt, above commodity hardware, around the operational needs of
AI systems rather than around the sensory, motor, and organizational limits of
humans.

The goal is not to make a better desktop, browser, app launcher, workflow
automation tool, or coding agent. The goal is to define and build the substrate
that humans would have created if capable AI agents had existed before the
modern computer userland, app ecosystem, and web.

## What Would Make This Unimpressive

This project fails the revolutionary test if it becomes any of these:

- a nicer agent runtime
- a task queue for model calls
- a local MCP wrapper
- a browser automation environment
- an app launcher for agents
- an API marketplace with agent branding
- a git/filesystem automation harness
- a chat UI with permissions
- a thin protocol around tool calls
- workflow software that uses LLMs

Those may be useful products. They are not the AI-native computer.

## 100% Definition

The AI-native computer is complete when these statements are true:

1. The primary unit of computation is an intent, not an app, process, tab, or
   command.
2. Work state is portable, inspectable, replayable, and transferable as state
   capsules, not scattered across files, app databases, browser sessions, and
   hidden service state.
3. Authority is explicit, attenuable, revocable, and attached to work, not
   ambient in a user account, process, browser cookie, or shell session.
4. Agents can discover each other, negotiate work, exchange state, verify
   outcomes, settle value, and build durable reputation across machines.
5. Every meaningful side effect has a causal event, authority record, state
   reference, verifier result, and rollback or compensation story.
6. Human control is expressed through goals, constraints, taste, capital,
   attention, and approval policy rather than through manual app operation.
7. Old-world software remains usable, but only as a compatibility layer below
   AI-native objects and protocols.
8. The system improves as verified work histories, tools, memories, routes,
   and reputations accumulate.
9. The protocol is portable enough that third parties can implement compatible
   agents, instruments, verifiers, and state stores.
10. The platform has a defensible moat: network effects, conformance,
    reputation, verified history, developer ecosystem, and enterprise/private
    deployment depth.

## Falsifiability And Kill Criteria

The spec is not complete unless it can be judged false. These are hard kill
criteria:

1. If agents still need broad ambient user authority to do meaningful work, the
   substrate has failed.
2. If live work state cannot move between agents without reconstructing app,
   browser, or filesystem context, the StateCapsule model has failed.
3. If old-world APIs remain the primary abstraction instead of affordances with
   authority, cost, proof, and state semantics, the protocol has failed.
4. If verifier results are advisory rather than commit-governing, the proof
   layer has failed.
5. If memory cannot explain where a belief came from and what outcome tested
   it, the memory layer has failed.
6. If work markets cannot price proof, risk, latency, privacy, and reputation,
   the economy layer has failed.
7. If humans still operate apps and workflows rather than goals, constraints,
   approval, capital, and attention, the human command layer has failed.
8. If third parties cannot implement compatible agents, instruments, verifiers,
   and stores, the protocol layer has failed.
9. If the platform has no accumulation advantage from verified work history,
   reputation, and conformance, the moat has failed.
10. If adding more agents makes the system less safe, less auditable, or less
    governable, the substrate has failed.

## Current Baseline

DS-002 through DS-050 built the first local skeleton:

- IntentCell
- StateCapsule
- CapabilityWallet
- AgentPort
- ContractStore
- InstrumentRegistry
- ShadowWorld
- AffordanceMiner
- CausalLedger
- NamespaceCatalog
- AIDaemon
- InstrumentForge
- HTTP ports and daemon
- Capsule transfer and sync
- Agent market and reputation
- Verifier mesh
- Constraint field
- Commit protocol
- Authority audit
- Supervisor recovery
- Peer discovery
- Mesh router
- Attention scheduler
- Escrow, dispute, market clearing, and cost model
- Filesystem, git, device, and command adapters
- Eval harness, instrument evolution, capability graph, causal memory miner
- Benchmarks, conformance, CLI, runbook, and grand integration demo

This is the M0 skeleton. It is a truthful prototype, not the finished computer.
It is valuable because the major nouns exist, the tests are green, and the
primitives can be composed. It is incomplete because the runtime is not yet
hardened, distributed, standardized, secured, economical, self-improving, or
operated through a truly AI-native human control surface.

## Design Premise

Modern computers are not neutral. Above the hardware, they are built around
human-centered abstractions:

- windows
- apps
- files and folders
- mouse and keyboard control
- web pages
- browser tabs
- accounts and passwords
- apps with private databases
- notifications
- APIs shaped around SaaS products
- logs written for operators after failure
- package managers and installers
- processes and permissions inherited from a human user

For AI agents, most of that is incidental. Agents need:

- durable goals
- explicit authority
- structured state
- verifiable actions
- safe delegation
- memory with causal provenance
- executable instruments with contracts
- resource accounting
- peer discovery and routing
- state transfer
- rollback, recovery, and replay
- negotiation and settlement
- human preference and approval boundaries

The AI-native computer therefore treats existing OS and web surfaces as
hardware-adjacent compatibility layers, not as the center of the system.

## Substrate Layer Stack

The implementation must keep these layers distinct:

1. Host hardware and commodity OS
   - CPU, GPU, storage, memory, network, devices, and the existing kernel.

2. Old-world containment and adapters
   - Files, git, shell, browser, APIs, devices, cloud services, and SaaS
     accounts exposed only through capability-checked adapters.

3. AI-native kernel services
   - Intent scheduling, resource allocation, policy, recovery, execution
     boundaries, and local object persistence.

4. Canonical object store
   - Versioned, portable objects for intent, capsule, capability, agent,
     instrument, contract, proof, event, memory, constraint, resource, route,
     and commit.

5. Capability and policy plane
   - Invocation authority, caveats, revocation, approval policy, privacy, risk,
     and fail-closed side-effect gates.

6. Event, proof, and replay plane
   - Causal history, verifier attestations, state hashes, reproducible runs,
     rollback, and compensation.

7. Agent execution plane
   - Accountable agents with identity, memory scope, instruments, budgets,
     ports, and supervised lifecycles.

8. Mesh and protocol plane
   - Peer discovery, routing, reliable messages, capsule sync, trust domains,
     and cross-machine delegation.

9. Economy and settlement plane
   - Listings, bids, contracts, escrow, settlement, disputes, pricing,
     reputation, and market clearing.

10. Memory and self-improvement plane
    - Causal memory, instrument evolution, skill lineage, regression gates,
      retention, deletion, and governed promotion.

11. Human command plane
    - Goals, approvals, authority review, risk review, resources, market
      positions, memory review, emergency stop, and preference policy.

12. Ecosystem and conformance plane
    - Public specs, SDKs, reference agents, reference instruments, conformance
      tests, and marketplace publishing.

Confusing these layers is architectural drift. A daemon is not a kernel. JSON
messages are not a protocol. An API wrapper is not an affordance. A file bundle
is not a capsule. A dashboard is not a command surface.

## Category-Defining Unlocks

The system exists to unlock capabilities that are structurally awkward,
unsafe, or impossible in the human-centered computer model.

1. State teleportation
   - Work state can move between agents, machines, verifiers, and humans
     without relying on screenshots, app databases, browser sessions, or
     reconstructed prompts.

2. Bounded authority as an operating object
   - Agents can delegate exactly enough power for a task, contract, or proof,
     and that power can be attenuated, audited, revoked, and replayed.

3. Verified work market
   - Work can be bought and sold by outcome, proof, risk, price, latency,
     privacy zone, and reputation rather than by human vendor process.

4. Causal operating memory
   - The computer learns from what happened because goals, state, authority,
     proof, events, routes, and outcomes are linked.

5. Governed self-improvement
   - New tools can be synthesized, tested, benchmarked, promoted, rejected, or
     rolled back under policy.

6. Cross-machine agent civilization
   - Agents can discover peers, negotiate, exchange state, enforce authority,
     verify work, and settle value without bespoke integrations.

7. Human command of machine economies
   - Humans shape goals, constraints, capital, attention, and approval instead
     of operating app-by-app workflows.

8. Protocol-level moat
   - The verified work graph, reputation graph, conformance suite, and
     enterprise/private memory make the substrate harder to replace as usage
     compounds.

## Old-World Gravity Traps

The implementation must explicitly resist these traps:

- File gravity: capsules become zip files with metadata.
- API gravity: affordances become ordinary API wrappers.
- App gravity: instruments become apps with manifests.
- Workflow gravity: intents become task tickets.
- Log gravity: events become after-the-fact audit text.
- Permission gravity: capabilities become broad OAuth-style scopes.
- Chat gravity: human control becomes a conversation transcript.
- Demo gravity: visible demos replace substrate metrics.

Each roadmap wave must state how it reduces one or more of these dependencies.

## Replacement Map

| Human-centered computer concept | AI-native replacement |
| --- | --- |
| App | Instrument, agent, or intent service |
| Process | Intent execution actor |
| File | Artifact inside a StateCapsule |
| Folder | Namespace query over typed objects |
| Desktop | Human command observatory |
| Browser | Old-world renderer and adapter |
| Website | Legacy interface to a remote capability |
| API | Affordance with manifest, authority, cost, and verifier |
| User account | Human principal plus agent identities |
| Login session | Capability-bound authority context |
| Permission prompt | Capability grant negotiation |
| Notification | Attention item with priority and consequence |
| Cron job | Scheduled intent |
| Package | Verified instrument bundle |
| App store | Instrument and agent market |
| Logs | CausalLedger |
| Clipboard | Capsule extract or transient state reference |
| Search | Namespace, memory, and affordance query |
| Workflow automation | Contracted intent graph |
| SaaS workflow | Agent-to-agent contract over state and proof |

## Irreducible Primitives

The 1.0 system must have these primitives as first-class objects. Each object
must have schema, lifecycle, event emission, authority semantics, and
conformance tests.

Every primitive must answer six questions:

1. What old-world concept does it replace?
2. What authority is required to create, mutate, transfer, execute, or delete
   it?
3. What events must it emit?
4. What proof or verifier can establish that it behaved correctly?
5. How does it serialize, migrate, sync, and replay?
6. What would constitute corruption, misuse, or drift for this primitive?

### Principal

An entity that can hold authority. Principals include humans, agents, services,
organizations, devices, and delegated roles.

Required fields:

- principal_id
- kind
- public identity material
- trust domain
- policy references
- revocation state

Hard requirement: principals must be cryptographically identifiable in
distributed contexts and policy-identifiable in local contexts.

### Intent

A durable goal with owner, constraints, budget, priority, state, delegated
work, related capsules, and termination conditions.

Intents replace apps and tasks as the central unit of work.

Hard requirement: an intent is not a task ticket. It must be schedulable,
budgeted, constrained, cancellable, delegable, and bound to proof obligations.

### StateCapsule

A portable unit of work state. A capsule contains artifacts, entities, beliefs,
memory references, provenance, constraints, proofs, and export policy.

Capsules replace files, folders, app state, browser sessions, and ad hoc
context passing.

Hard requirement: a capsule must separate private state, transferable state,
public proof, and redacted views.

### Capability

An unforgeable or cryptographically verifiable authority grant. A capability
answers: who may do what, to which target, through which adapter, under which
caveats, until when, on whose authority.

No external side effect may occur without a matching capability.

Hard requirement: a capability must bind subject, action, adapter, target,
caveats, issuer, audience, nonce, expiry, parent, proof-of-possession, and
invocation context for distributed use.

### Agent

An executable reasoning and acting actor with identity, capabilities, memory
access, instruments, budget, policy, reputation, and communication ports.

Agents are not just LLM calls. They are accountable participants in the
substrate.

Hard requirement: agents must have identity, memory scope, authority scope,
resource budgets, policy bindings, and causal accountability.

### Instrument

A reusable executable power. An instrument has a manifest, schemas, required
capabilities, cost model, risk model, verifier, provenance, versions, and
published affordances.

Instruments replace apps, shell commands, scripts, and opaque API wrappers.

Hard requirement: instruments must not execute without manifest validation,
required capabilities, verifier policy, cost/risk accounting, and event
emission.

### Contract

A state machine for work between principals. Contracts define requester,
provider, task, price, deadlines, authority, proofs, verifier, settlement, and
dispute policy.

Contracts replace human emails, SaaS tickets, informal delegation, and
ambiguous service calls.

Hard requirement: every delegated work contract must bind intent, authority,
state, proof, price or resource budget, settlement, and dispute policy.

### Proof

Evidence that a claim about work, state, cost, safety, or outcome is true
enough for a verifier and policy context.

Proofs may be tests, hashes, signatures, traces, formal checks, human
approvals, model critiques, witness attestations, or reproducible executions.

Hard requirement: proof must be bound to object refs, state hashes, verifier
identity, evidence, replay context, and confidence.

### Event

An append-only causal record of state transitions, authority decisions, tool
calls, contract transitions, market events, verifier results, and human
approvals.

Events replace logs as an afterthought. Events are the substrate's truth trail.

Hard requirement: events must be normalized enough for replay, audit,
correlation, and causal diagnosis.

### Memory

Durable, queryable, scoped knowledge derived from state, events, outcomes,
humans, and prior work. Memory must preserve provenance and distinguish
observed facts, inferred beliefs, preferences, procedures, failures, and
contracts.

Hard requirement: memory writes must include source, scope, confidence,
retention policy, and deletion semantics.

### Constraint

A rule over intent, authority, state, execution, network, budget, privacy,
irreversibility, or human approval. Constraints are evaluated before action and
before commit.

Hard requirement: constraints must be evaluated before action, before commit,
before settlement, and before memory promotion.

### Resource

Compute, model calls, wall time, money, devices, storage, network access,
human attention, data access, and external authority. Resources are accounted
for, priced, scheduled, and constrained.

Hard requirement: human attention and authority are resources, not free
ambient background.

### Route

A decision about which agent, instrument, verifier, resource, or peer should
handle a request. Routes are based on capability, cost, risk, reputation,
latency, privacy, and policy.

Hard requirement: routes must be explainable, replayable, and auditable.

### ShadowWorld

An isolated execution branch for trying work before committing side effects.
Shadow worlds are mandatory for high-risk or irreversible changes.

Hard requirement: a shadow run must capture inputs, environment, outputs,
state hashes, verifier results, and commit decision.

### Commit

A gated transition from proposed state to accepted state. A commit requires
authority, constraints, proof, and causal recording.

Hard requirement: every commit must have accept, reject, rollback, or
compensation semantics.

## Kernel Model

The AI-native kernel is the local trusted substrate above the commodity OS. It
does not need to replace the hardware kernel at first. It must, however,
replace the app/browser/user-session model as the surface agents target.

Required kernel services:

1. Intent scheduler
   - Creates, pauses, resumes, cancels, and prioritizes intents.
   - Allocates model, compute, human attention, and money budgets.
   - Tracks dependencies and completion criteria.

2. Capability gate
   - Issues, attenuates, checks, and revokes capabilities.
   - Fails closed.
   - Denies ambient authority.
   - Separates untrusted data from trusted control flow.

3. Object store
   - Persists intents, capsules, events, contracts, instruments, proofs,
     memories, agents, and resources.
   - Supports export, import, versioning, replay, and garbage collection.

4. Agent runtime
   - Runs agents with identity, policy, memory scope, and capability scope.
   - Provides message ports, instrument invocation, shadow execution, and
     resource accounting.

5. Execution boundary
   - Wraps commands, filesystems, network calls, browsers, APIs, and devices.
   - Converts old-world actions into capability-checked affordances.

6. Verifier scheduler
   - Selects and runs verifiers before commits and settlements.
   - Supports local tests, remote witnesses, static checks, formal checks,
     human review, and model review.

7. Causal event bus
   - Emits and stores normalized events.
   - Supports replay, subscription, reconstruction, and audit.

8. Recovery manager
   - Restarts agents.
   - Rolls back shadow branches.
   - Replays events.
   - Reconciles partial failures and distributed conflicts.

9. Resource allocator
   - Tracks and prices compute, model tokens, storage, network, device access,
     capital, and human attention.

10. Policy engine
    - Applies constraints from humans, organizations, contracts, regulators,
      privacy zones, and local risk settings.

## Protocol Stack

1. Intent Protocol
   - Creates, updates, delegates, pauses, cancels, and completes intents.
   - Defines lifecycle transitions and event emission.

2. Capsule Protocol
   - Exports, imports, syncs, branches, encrypts, redacts, and verifies state.
   - Supports partial capsule views and policy-scoped extracts.

3. Capability Protocol
   - Defines grant format, caveats, attenuation, invocation binding, expiry,
     revocation, proof-of-possession, audience binding, and audit events.

4. AgentPort Protocol
   - Sends signed envelopes between agents.
   - Supports reliable delivery, identity verification, replay protection,
     message classes, attachments, and capability references.

5. Contract Protocol
   - Defines work negotiation, acceptance, proof submission, verifier
     selection, settlement, refund, dispute, and cancellation.

6. Proof Protocol
   - Defines proof claims, evidence formats, verifier outputs, witness
     signatures, and confidence levels.

7. Mesh Protocol
   - Defines peer discovery, route selection, availability, reputation,
     privacy zones, and cross-machine delegation.

8. Instrument Protocol
   - Defines instrument manifests, schemas, versions, dependencies,
     capabilities, risks, verifiers, costs, and provenance.

9. Memory Protocol
   - Defines memory write/read/search, provenance, confidence, scope,
     retention, deletion, and conflict handling.

10. Economy Protocol
    - Defines listings, bids, escrow, settlement, prices, disputes, reputation,
      market clearing, and real-money integration boundaries.

11. Human Control Protocol
    - Defines approval requests, preference capture, delegation envelopes,
      attention queues, final review, and emergency stop.

12. Old-World Adapter Protocol
    - Defines adapters for files, git, browser, APIs, OS commands, devices,
      accounts, and SaaS systems.
    - Old-world adapters are always beneath capability and event boundaries.

## Invariants

These are non-negotiable system laws:

1. No side effect without authority.
2. No authority from untrusted content.
3. No irreversible commit without proof or explicit human override.
4. No hidden state transition without a causal event.
5. No cross-agent state transfer without capsule policy.
6. No delegated work without contract or intent linkage.
7. No marketplace settlement without verifier result or dispute policy.
8. No memory write without provenance.
9. No old-world action outside an adapter boundary.
10. No production primitive without conformance tests.
11. No agent identity without revocation semantics.
12. No proof without binding to the state it claims to prove.
13. No route without an explainable selection record.
14. No self-improvement without rollback.
15. No human approval without consequence summary and replay protection.

## Readiness Gates

The system advances only when gates are satisfied, not when files exist.

### Gate A: Local Truth

One machine can execute real bounded work through intent, state, capability,
proof, event, and commit semantics.

### Gate B: Adversarial Authority

Untrusted content, compromised agents, stale capabilities, and old-world
adapters cannot produce unauthorized side effects in tests.

### Gate C: Distributed Trust

Two or more machines can delegate, sync state, revoke authority, verify work,
and recover from partial failure.

### Gate D: Economic Meaning

Agents can price, buy, sell, prove, settle, dispute, and build reputation for
bounded work.

### Gate E: Learning Without Corruption

Memory and self-improvement measurably improve future outcomes while retaining
provenance, rollback, deletion, and governance.

### Gate F: Human Command

Humans can govern goals, authority, proof, resources, risk, memory, markets,
and emergency stops without falling back to app operation.

### Gate G: Ecosystem Portability

Third-party agents, instruments, verifiers, and stores can pass conformance and
interoperate without private implementation knowledge.

## Human Role

The human is not removed. The human moves up the stack.

Humans provide:

- goals
- taste
- values
- priorities
- risk tolerance
- capital allocation
- private knowledge
- approvals
- overrides
- organization policy
- final accountability

The human control surface should not be a desktop full of apps. It should be a
command observatory over:

- active intents
- delegated work
- authority grants
- resource spend
- pending approvals
- proof status
- market positions
- memory changes
- risk alerts
- completed outcomes
- system learning

## What Makes This More Than Claude Code

Claude Code can act inside a human-centered computer. The AI-native computer is
different because it changes the playing field:

- Claude Code inherits a shell, files, git, tools, and user authority. The
  AI-native computer makes those old-world affordances subordinate to intent,
  capability, verifier, and event semantics.
- Claude Code can coordinate with tools. The AI-native computer gives agents a
  native protocol for state transfer, work contracts, peer discovery, escrow,
  reputation, and proof.
- Claude Code can remember within a project. The AI-native computer treats
  memory as causal, scoped, queryable, and portable substrate state.
- Claude Code can run tests. The AI-native computer makes verification a
  mandatory commit and settlement layer.
- Claude Code can automate workflows. The AI-native computer replaces workflows
  with intent graphs and agent markets.

The difference is comparable to running a program inside a terminal versus
having an operating system. The terminal is useful. It is not the substrate.

## Development Maturity Model

### M0: Local Skeleton

Status: current DS-002 through DS-050 baseline.

The primitives exist and compose locally. This proves the noun set and initial
module boundaries.

### M1: Hardened Local Substrate

The local AI-native computer can manage real work on one machine with durable
state, clear schemas, strong authorization, reliable recovery, and real
developer/operator tooling.

Exit criteria:

- stable object schemas
- migration system
- event replay
- stronger capability format
- failure recovery tests
- local daemon suitable for daily dogfooding

### M2: AI-Native Kernel

The system has a real scheduler, resource allocator, policy engine, execution
boundary, and agent runtime.

Exit criteria:

- intents run as schedulable actors
- every instrument invocation passes through capability and event boundaries
- shadow execution is integrated into commit flow
- resource accounting is enforced

### M3: Distributed Mesh

Multiple machines can discover, trust, route, delegate, sync capsules, and
recover from partial failure.

Exit criteria:

- signed agent identity
- peer discovery across machines
- route selection with reputation and cost
- reliable AgentPort transport
- encrypted capsule sync
- distributed causal event reconciliation

### M4: Verification and Safety Foundation

The system has serious proof, audit, conformance, red-team, and security
semantics.

Exit criteria:

- fail-closed capability gate
- replay resistance
- verifier attestations
- adversarial prompt/tool tests
- data-flow separation
- production threat model
- policy simulation

### M5: Agent Economy

Agents can buy, sell, prove, settle, dispute, and price work across the mesh.

Exit criteria:

- liquid local market
- escrow lifecycle
- dispute workflows
- reputation graph
- cost/risk-aware routing
- real-money integration design gated behind policy

### M6: Memory and Self-Improvement

The system learns from verified outcomes without corrupting authority,
forgetting provenance, or creating unsafe self-modification.

Exit criteria:

- causal memory graph
- skill/instrument evolution pipeline
- regression gates for learned tools
- memory retention and deletion policy
- rollback for bad learning

### M7: Human Command Surface

The human can command the substrate without thinking in apps, files, tabs, or
SaaS workflows.

Exit criteria:

- mission/intents view
- authority dashboard
- proof and risk review
- resource and market dashboard
- memory change review
- emergency stop
- preference and policy editing

### M8: Production Deployment

The system can run in personal, enterprise, and private mesh deployments.

Exit criteria:

- packaging
- upgrades and migrations
- observability
- backup and restore
- key management
- enterprise policy
- compliance exports
- operational runbooks

### M9: Protocol and Ecosystem

The system becomes a standard others can implement.

Exit criteria:

- versioned protocol specs
- conformance suite
- SDKs
- reference agents
- reference instruments
- marketplace publishing
- third-party implementation tests

### M10: Category-Defining Platform

The AI-native computer is a platform where the value increases with every
agent, instrument, verifier, proof, memory, contract, and work outcome.

Exit criteria:

- network effects
- third-party liquidity
- trusted reputation graph
- verified work history moat
- deployment footprint
- developer ecosystem
- defensible enterprise/private data position

## Metrics

The system should be judged by outcomes, not feature count.

Core metrics:

- intent completion rate
- side-effect denial correctness
- proof catch rate
- rollback success rate
- capsule portability rate
- cross-agent delegation success rate
- settlement dispute rate
- cost per completed intent
- human attention minutes per completed intent
- time from intent to verified outcome
- memory usefulness under replay
- instrument reuse rate
- security incident rate
- third-party conformance pass rate

## Moat Strategy

The likely moat is not a single algorithm. It is the accumulation of substrate
advantages:

1. Protocol gravity
   - If the object model becomes the way agents exchange state, authority, and
     proof, the platform becomes infrastructure.

2. Verified work graph
   - Every completed intent, proof, instrument run, contract, and dispute adds
     structured knowledge competitors cannot easily scrape.

3. Reputation graph
   - Reliable agent and instrument reputation becomes more valuable as more
     work flows through it.

4. Conformance ecosystem
   - Third-party agents and instruments target the protocol because the tests,
     schemas, and runtime are trusted.

5. Enterprise/private deployments
   - Private agent meshes accumulate sensitive operational memory that cannot
     move to a competitor without state, policy, authority, and proof
     portability.

6. Human control layer
   - The winner may be the platform humans trust to safely command agent
     economies, not the model provider with the largest chat window.

7. Execution data flywheel
   - The system learns from real verified outcomes, not just conversations.

## Non-Goals

The 1.0 system should not try to:

- replace commodity hardware
- replace the host OS kernel immediately
- build a general consumer desktop first
- recreate every SaaS app as an agent wrapper
- depend on one model provider
- assume agents are always honest
- assume verifiers are always correct
- give agents ambient user authority
- optimize for visual polish before substrate correctness

## Open Research Questions

1. What is the smallest capability format that is strong enough for distributed
   replay-resistant invocation?
2. How should a capsule separate private data, public proof, and transferable
   work state?
3. What verifier formats are credible across organizations?
4. How should reputation avoid manipulation and sybil attacks?
5. How should an agent economy price risk, latency, model cost, and proof
   strength?
6. How much of the substrate should live in a local daemon versus a network
   service?
7. What memory writes should require human review?
8. How should self-improving instruments be sandboxed and promoted?
9. What old-world adapters are necessary for adoption, and which ones trap the
   system in the old paradigm?
10. What human control interface makes users feel command rather than loss of
    control?

## Immediate Next Step

The next implementation wave should not add random primitives. It should turn
the M0 skeleton into M1 and M2:

- normalize schemas
- define protocol envelopes
- add migrations
- strengthen capabilities
- enforce event emission
- build a real scheduler
- make resources accountable
- make shadow execution the default for risky work
- create cross-machine mesh tests
- make conformance stricter

The companion roadmap is `deepseek_tasks/AI_NATIVE_100_PERCENT_ROADMAP.md`.
