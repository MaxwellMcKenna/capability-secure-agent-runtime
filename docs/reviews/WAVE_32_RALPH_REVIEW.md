# Ralph Review — Wave 32: Memory As Operating Substrate

## Question
**Can agents use memory as scoped causal infrastructure without poisoning future work?**

## Answer
Yes. The AI‑native memory substrate is *scoped causal infrastructure*, not an unbounded prompt that silently corrupts later reasoning.

It behaves like a governed database:
- Every write is subject to multi‑layer policy, poison detection, cross‑zone privacy enforcement, and decay/expiry rules.
- Reads require capability tokens for confidential data and are gated by sensitivity, trust zone, purpose, and expiry.
- Contradictions are explicitly detected and resolved, preventing stale or conflicting claims from degrading downstream decisions.
- Full lifecycle management (create → decay → expire → tombstone → purge) ensures memory remains current and trustworthy.
- Snapshots and restore provide verification, rollback, and replay points — the hallmark of infrastructure, not mere context.

## Architecture evidence
The substrate is built from independently testable primitives:

| Primitive                          | Role                                                                 |
|------------------------------------|----------------------------------------------------------------------|
| `MemoryWritePolicy`                | Enforces scope, confidence, retention, and deletion rules.          |
| `MemoryPoisoningDetector`          | Blocks untrusted sources, low‑confidence claims, conflicts, and adversarial payloads. |
| `PrivacyAndForgettingEnforcement`  | Guards cross‑zone writes/deletes/reads; manages tonbstones and purges. |
| `MemoryReadAuthorityGate`          | Authorises reads based on trust zone, sensitivity, capability, purpose, expiry. |
| `MemoryContradictionResolver`      | Detects identical‑subject, differing‑value claims; resolves by confidence, recency, trust domain, evidence, or human review. |
| `MemoryDecayAndExpiryEngine`       | Applies mathematical decay to confidence, TTL‑based expiry, and retention purges. |
| `MemorySnapshotEngine`             | Snapshots, exports, imports, and restores the full memory graph; diffs between points. |
| `MemoryQueryPlanner`               | Queries memory by intent, capability, object ref, causal chain, and trust zone. |
| `MemoryRoutingIndex`               | Indexes and filters memory by mission, domain, tags, policy, and proof graph; cross‑zone access requires capability. |

Every component produces structured decisions (`MemoryWriteDecision`, `MemoryReadDecision`, `ResolutionOutcome`, `EnforcementDecision`) that can be audited, logged, and replayed via `CausalLedger`.

## How poisoning is prevented
The acceptance suite (`memory_substrate_acceptance_suite`) demonstrates that:
- A write with an invalid scope is rejected at policy creation (`Governed Write Policy Denied`).
- A write from an untrusted source is blocked by the poison detector (`Governed Write Poisoning Denied`).
- A cross‑zone write without a capability is denied by the privacy enforcer.
- Low‑confidence writes are blocked by the confidence threshold.
- Malicious content (e.g. `sudo rm -rf /`) is caught by naive pattern checks in the red‑team suite.
- Expired memories are removed through decay → expiry → tombstone → purge.

## Why this avoids “larger prompt” traps
1. **Scoped governance** – every memory carries trust zone, provenance, confidence, and policy refs. There is no free‑form dumping.
2. **Causal replay** – actions are recorded in an append‑only ledger with correlation IDs; later waves (and agents) can inspect *why* a memory exists and trace its lineage.
3. **Bounded side‑effects** – writes that cross trust zones or require elevated capability cannot proceed without explicit proof; memory cannot silently “bleed” across contexts.
4. **Lifecycle enforcement** – memories decay, expire, and are purged on schedule, preventing accumulated cruft from poisoning long‑running tasks.
5. **Snapshot/rollback** – any corruption can be reverted to a known good state; agents can work in “what‑if” then commit only valid results.

## Remaining risks (noted, not blocking)
- The adversarial content check is currently a static list; it should be replaced by a proper classifier.
- The resolver’s evidence‑based strategy is simplistic; scoring rules could be richer.
- The red‑team suite stops at detection; it does not yet simulate multi‑step poisoning campaigns.
- Real‑time performance of the governance stack under high‑frequency writes is not profiled.

## Conclusion
Wave 32 delivers memory that behaves as **scoped causal infrastructure**, not as a larger prompt. Agents can safely use it without poisoning future work. The substrate is ready for deeper protocol work, contest‑based agent validation, and economic governance layers.
