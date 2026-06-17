# Wave 31 – Intent OS: Ralph Review

**Date:** 2025‑07‑21
**Reviewer:** Ralph (AI‑native substrate architect)
**Wave scope:** DS‑261 to DS‑270 – Make intent graphs behave like the native process model for agents.

---

## 1. Objective of the review

This review answers the core question posed by the wave:

> **Can work be compiled, scheduled, paused, resumed, cancelled, and audited without becoming an app workflow?**

In other words, have intents become the true native process model of the AI‑native substrate?

We evaluate the full suite of modules that together constitute the _Intent Operating System_:

- **IntentCell** – persistent goal actor (the process).
- **IntentScheduler** – priority, dependency, deadline, pause/resume/cancel, retry.
- **Mission Command API** – human command plane for missions with explicit authority, approval, and stop conditions.
- **IntentCompiler** – translates missions into typed intent graphs.
- **IntentDependencyGraph** – tracks prerequisite, blocker, artifact, proof, and rollback edges.
- **IntentStateMachine** – finite state machine that enforces allowed transitions and requires authority/proof/policy on critical moves.
- **PreemptionModel** – preempts, pauses, splits, or cancels based on budget, risk, priority, authority staleness, or emergency stop.
- **PartialResultLedger** – records partial outputs, checkpoints, proofs, costs, and open risks without pretending the task fully succeeded.
- **SpeculativeExecutionGuard** – wraps ShadowWorld to enforce bounded authority, budget caps, explicit discard paths, and proof requirements.
- **WorkGraphCoordinator** – coordinates multiple agents, instruments, verifiers, and humans across a mission‑level intent graph.
- **IntentReplayDebugger** – replays intent state, events, decisions, authority, and proofs to explain why work advanced or stopped.
- **Acceptance Suite** – orchestration layer that composes all the above and provides an integration‑test framework.

---

## 2. Are intents the native process model?

### 2.1 Life‑cycle management

An intent (backed by an `IntentCell`) can be **paused, resumed, cancelled, completed, failed, and retried**. The `IntentScheduler` maintains explicit state transitions (`pending → ready → running → paused → running → completed`, etc.) and records every transition as an event. The `IntentStateMachine` adds a canonical set of states (`planned`, `running`, `waiting`, `blocked`, `reviewing`, `committed`, `rolled-back`) that can be inspected, replayed, or verified. Together they fulfill the **pause/resume/cancel** requirement without requiring an app‑level workflow.

### 2.2 Scheduling and dependency management

The scheduler supports priorities, deadlines, and dependencies. The `IntentDependencyGraph` extends this with multi‑type edges (dependency, blocker, prerequisite, artifact, proof, rollback). Work can be ordered and re‑ordered based on these constraints, and cycles are detected and prevented. This meets the **schedule** and **depend** aspects of a process model.

### 2.3 Authority, proof, and side‑effects

Where authority, money, side effects, memory, or cross‑peer communication are involved, **every module requires explicit policy/capability/proof inputs**:

- `IntentStateMachine` demands `authority`, `proof`, or `policy` references on transitions like `committed`, `rolled-back`, and `cancelled`.
- `SpeculativeExecutionGuard` enforces a budget cap, an authority reference, and optionally a proof before a speculative branch can be created or committed.
- `MissionCommand` transitions need a `grant_id` for privileged actions and optionally an `approval_signature` when the approval policy requires it.
- `PartialResultLedger` refuses to record a `final` status without at least one proof reference.
- `WorkGraphCoordinator` checks authorization and resource budgets before starting a node.

These gates mean that **any “dangerous” operation is denied by default**—the exact opposite of an open workflow. The system fails closed.

### 2.4 Auditing and replayability

The `IntentReplayDebugger` combines events from the intent store, scheduler, and causal ledger to produce a chronological timeline. Each entry carries the authority and proof that were provided at decision time. The `explain()` method generates a human‑readable narrative that answers “why did this intent advance or stop?”. This satisfies the **audit** requirement and enables later investigation without reconstructing state from logs.

### 2.5 Partial work and rollback

Instead of requiring full success, the `PartialResultLedger` allows recording intermediate checkpoints with associated proofs and costs. The `SpeculativeExecutionGuard` provides an explicit **branch‑before‑commit** model with discard and rollback paths, all governed by the same authority and proof constraints. Together these avoid the “all‑or‑nothing” workflow trap: work can be partial, speculative, or cancelled while still maintaining a trustworthy trail.

### 2.6 Integration and acceptance

The acceptance suite (`intent_os_acceptance_suite.py`) demonstrates a full walk‑through:

1. Compile a mission into intents.
2. Deploy them with dependencies and scheduler entries.
3. Run scheduling to completion (respecting dependencies).
4. Preempt or pause based on budget/risk.
5. Record partial and then final results with required proofs.
6. Replay the lifecycle and explain the steps.
7. Create and commit (or discard) a speculative branch with budget and authority checks.

The integration tests in `tests/test_ai_native_wave31_review.py` prove that the whole chain works and that risky operations are properly gated.

---

## 3. Gaps and future work

- **Distributed / cross‑peer scheduling** is not yet present; intents are currently coordinated within a single process.
- **Live migration** of a running intent (e.g., moving from one device to another) is not implemented, though the state capsule model already supports transferable snapshots.
- **Real‑time instrumentation** (e.g., tracing a running intent with live metrics) is limited; the preemption model uses snapshot queries.
- **Policy language** for constraint evaluation and approval policies is still ad‑hoc (simple dict comparisons). A proper policy engine would be a natural next step.
- **Provenance chains** across intents are captured in the causal ledger but not yet explicitly used for trust scoring.

None of these gaps prevent intents from serving as the **native process model**; they represent the “advanced features” that a normal OS adds over time (like NUMA scheduling, live migration, or resource control groups).

---

## 4. Conclusion

The wave has successfully answered its core question.

**Intents are now the native process model of the AI‑native substrate.** They can be compiled from missions, scheduled with dependencies and priorities, paused, resumed, cancelled, preempted, rolled back, and re‑played. Every step that involves authority, money, side effects, memory, or cross‑peer communication demands explicit capability or proof inputs. The system fails closed and is fully auditable via the replay debugger.

The agent no longer needs to implement a bespoke workflow or state machine; it simply creates an intent and the substrate manages its life‑cycle, enforcement, and audit trail.
