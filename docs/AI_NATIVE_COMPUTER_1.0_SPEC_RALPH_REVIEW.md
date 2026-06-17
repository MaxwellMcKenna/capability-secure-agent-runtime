# AI-Native Computer 1.0 Ralph Review

Status: adversarial hardening pass  
Target: `docs/AI_NATIVE_COMPUTER_1.0_SPEC.md`  
Date: 2026-04-30

## Purpose

This is a Ralph loop review of the 100% target spec. The purpose is not to
make the document sound more ambitious. The purpose is to remove vagueness,
find hidden old-world assumptions, and make the execution roadmap harder to
drift into ordinary agent tooling.

For this review, "Ralph loop" means:

1. Reality: what would make this false or unimpressive?
2. Abstraction: what primitives are still old-world concepts in disguise?
3. Leverage: what unlocks become possible only if the substrate exists?
4. Protocol: what has to be standardized for this to become infrastructure?
5. Hardening: what security, economics, and deployment issues can kill it?

## Executive Verdict

The spec is directionally right, but before hardening it was still too easy for
an implementer to build "agent workflow middleware" and believe they were
building an AI-native computer.

The strongest parts:

- Intent, StateCapsule, Capability, Event, Proof, Contract, Instrument, and
  AgentPort are the right initial nouns.
- The spec correctly demotes apps, browsers, files, APIs, and SaaS workflows
  to compatibility layers.
- The authority and verifier invariants are the correct security center.
- The maturity model gives a credible path from local skeleton to ecosystem.

The weak parts:

- It did not yet define enough kill criteria.
- It did not state enough "this is only possible if the substrate exists"
  unlocks.
- It did not name the full layer stack sharply enough.
- It did not distinguish kernel, protocol, economy, memory, and human command
  concerns strongly enough.
- It did not define when old-world compatibility becomes a trap.
- It did not spell out which moats are weak and which are defensible.
- It left room for DeepSeek to implement shallow modules rather than substrate
  constraints.

## Reality Check

This project is not revolutionary if it only produces:

- a nicer agent runtime
- a task queue for LLM calls
- a local MCP wrapper
- a browser automation environment
- an app launcher for agents
- an API marketplace with agent branding
- a git/filesystem automation harness
- a chat UI with permissions
- a thin protocol around tool calls

It is revolutionary only if it creates a new operational substrate where
agents can do things that are structurally awkward or unsafe in the old model:

- exchange live work state without scraping apps or reconstructing context
- delegate authority without inheriting a whole user account
- route work across machines by capability, reputation, cost, proof, and
  privacy
- settle work based on verifier-bound proofs
- replay the causal history of an outcome
- improve tools and memory from verified work without corrupting the runtime
- let humans command agent economies instead of operating apps

## Hidden Old-World Assumptions

The spec still carries these risks:

1. File gravity
   - If capsules become zip files with metadata, the project collapses back
     into file transfer.

2. API gravity
   - If affordances become API wrappers, the project becomes integration
     middleware.

3. App gravity
   - If instruments become apps with manifests, the project recreates an app
     store.

4. Workflow gravity
   - If intents become task tickets, the project becomes workflow automation.

5. Log gravity
   - If events are only audit records after the fact, the project fails to make
     causality part of execution.

6. Permission gravity
   - If capabilities become broad scopes, the project recreates OAuth-style
     ambient authority.

7. Chat gravity
   - If human control happens through a chat transcript, the project fails to
     create a command surface.

8. Demo gravity
   - If the system is judged by visible demos instead of substrate metrics, it
     will optimize for spectacle over durable advantage.

## Irreducible Primitive Review

The current primitive set is close, but these clarifications are required:

- Intent must be a schedulable actor with budget, constraints, dependencies,
  authority, proof obligations, and termination semantics.
- StateCapsule must be a typed, policy-governed state object, not a bag of
  artifacts.
- Capability must bind subject, action, adapter, target, caveats, issuer,
  audience, nonce, expiry, parent, proof-of-possession, and invocation context.
- Agent must be accountable through identity, policy, memory scope, action
  boundary, and reputation.
- Instrument must be executable only through manifest, verifier, authority,
  cost, risk, provenance, and version constraints.
- Proof must be bound to state hashes, object refs, verifier identity,
  confidence, and replay context.
- Event must be causally useful for replay and diagnosis, not just log text.
- Memory must distinguish fact, belief, preference, procedure, failure, and
  policy.
- Resource must include human attention and authority, not only compute and
  money.
- Route must be explainable and replayable because routing decisions become
  part of the causal story.

## Missing Layer Stack

The spec needs an explicit stack so implementers know what must be built and
what must remain below it:

1. Host hardware and commodity OS
2. Old-world containment and adapters
3. AI-native kernel services
4. Canonical object store
5. Capability and policy plane
6. Event, proof, and replay plane
7. Agent execution plane
8. Mesh and protocol plane
9. Economy and settlement plane
10. Memory and self-improvement plane
11. Human command plane
12. Ecosystem and conformance plane

Without this stack, "kernel" can be confused with a daemon and "protocol" can
be confused with JSON messages.

## Category-Defining Unlocks

These unlocks should be named in the spec because they are the reason to build
the whole substrate:

1. State teleportation
   - A work state can move between agents, machines, verifiers, and humans
     without relying on apps, screenshots, browser sessions, or hidden SaaS
     databases.

2. Authority as a tradable but bounded object
   - Agents can delegate just enough power for a contract, task, or proof,
     then revoke or attenuate it.

3. Verified work market
   - Work is bought and sold by outcome, proof, risk, cost, reputation, and
     policy rather than by human vendor relationships.

4. Causal operating memory
   - The system can learn from what actually happened because events, state,
     proof, authority, and outcomes are linked.

5. Safe self-improvement
   - New tools can be synthesized, tested, benchmarked, promoted, and rolled
     back under governance.

6. Cross-machine agent civilization
   - Agents can discover peers, negotiate, exchange state, enforce authority,
     and settle work without every interaction being a bespoke integration.

7. Human command of machine economies
   - The human manages goals, constraints, capital, attention, and approval,
     not app-by-app execution.

8. Protocol-level moat
   - The more work flows through the substrate, the harder it is to replace
     the verified work graph, reputation graph, and conformance ecosystem.

## Security Hardening Findings

The spec must fail closed on these:

- untrusted content attempts to create goals, authority, or side effects
- stale capabilities are replayed
- agents collude to fabricate reputation
- verifiers lie or verify the wrong state
- capsules leak private data during transfer
- old-world adapters bypass policy
- memory writes poison future behavior
- self-improvement modifies safety boundaries
- human approval is spoofed or replayed
- distributed peers continue using revoked authority

The most important hardening requirement is not "better prompts." It is that
untrusted model output never becomes authority.

## Economic Hardening Findings

The economy layer is not optional. If agents can delegate work but cannot price
risk, settle outcomes, and build reputation, the system remains a cooperative
automation framework.

But the economy can also kill the platform if it is naive:

- Sybil agents can manufacture reputation.
- Cheap work can outcompete verified work.
- Verifier markets can be captured.
- Escrow can settle the wrong outcome if proofs are weak.
- Real money creates regulatory and fraud exposure.
- Enterprise/private meshes may reject public liquidity for privacy.

Therefore fake-credit markets are correct for now, but the spec must treat
economy design as core substrate, not a demo flourish.

## Moat Review

Weak moats:

- local app
- CLI tool
- prompts
- generic agent framework
- model wrapper
- API integrations
- a marketplace without liquidity
- docs without conformance

Potentially strong moats:

- canonical object/protocol adoption
- conformance suite trusted by third parties
- verified work history graph
- reputation graph across agents, instruments, verifiers, and domains
- enterprise/private deployments with deep operational memory
- safety and authority layer trusted enough for high-stakes work
- marketplace liquidity for verified agent labor
- human command surface people trust more than chat windows

The roadmap must optimize for strong moats.

## Execution Review

DS-051 through DS-150 is a plausible next route, but it needs stronger gates.
Each wave should answer a specific existential question:

- Wave 10: can the object model be stable and portable?
- Wave 11: can the local kernel actually govern work?
- Wave 12: can authority survive adversarial agents?
- Wave 13: can multiple machines safely behave as one substrate?
- Wave 14: can proof govern commits and settlement?
- Wave 15: can an agent economy price and settle real work?
- Wave 16: can memory and self-improvement improve outcomes safely?
- Wave 17: can humans command the substrate without falling back to apps?
- Wave 18: can this be operated outside the lab?
- Wave 19: can third parties interoperate?

If a wave does not answer its existential question, the next wave should not
begin.

## Spec Changes Required

The hardened spec should add:

- Ralph hardening summary
- substrate layer stack
- category-defining unlocks
- falsifiability and kill criteria
- old-world trap warnings
- stronger primitive requirements
- readiness levels
- wave gate questions
- moat ranking
- "what would make this not revolutionary" section

## Roadmap Changes Required

The roadmap should add:

- wave-level existential questions
- stop/go gates
- post-wave Ralph review requirement
- explicit drift checks
- security/economy/moat checks per wave

## Final Ralph Verdict

Proceed, but tighten the target.

The project is promising because it is aiming at the substrate beneath agents,
not the agent UI above old computers. The danger is that implementation energy
will naturally slide back toward familiar software: wrappers, APIs, tasks,
files, dashboards, and demos. The spec must act as a guardrail against that
regression.

The correct next posture is:

- let Wave 10 continue because schemas/protocols are necessary
- apply this hardening to the spec immediately
- require Ralph review after every wave
- refuse to count a wave as progress unless it reduces dependence on the
  old-world computer model
