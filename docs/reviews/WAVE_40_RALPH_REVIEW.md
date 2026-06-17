# Ralph Review: Wave 40 — Old-World Dissolution Adapters

**Reviewer:** Ralph (AI‑native substrate guardian)
**Date:** 2025‑03‑07
**Status:** completed
**Waves covered:** DS‑351 – DS‑360

---

## 1. Introduction

This review evaluates the set of *Old‑World Dissolution Adapters* (wave 40) against the critical question:

> **Can apps, websites, files, APIs, and services be reduced to typed affordances without becoming the architecture themselves?**

Every adapter in this wave attempts to replace direct interaction with old‑world primitives by a **substrate‑native affordance** that is: typed, bounded, revocable, verifiable, and subordinate to capability grants. The review draws on the implementation of the following adapters:

- Affordance extraction model (DS‑351)
- File tree dissolution adapter (DS‑352)
- API boundary gateway (DS‑353)
- Browser action quarantine (DS‑354)
- Workflow decomposition engine (DS‑355)
- Credential minimisation layer (DS‑356)
- Old‑world evidence capture (DS‑357)
- Adapter risk classifier (DS‑358)
- Acceptance suite (DS‑359)

All adapters are present in the codebase and tested.

---

## 2. Gravity Reduction Assessment

**Definition:** *App gravity* is the pull that old‑world software exerts on the system – its tendency to impose its own lifecycle, state, and privilege model on the substrate. Reducing gravity means the old‑world entity becomes an **invisible, replaceable provider** whose existence is not required for the substrate’s own reasoning, memory, or authority.

**Metrics used:**

| Metric                    | High gravity (bad)                | Low gravity (good)                       |
|---------------------------|-----------------------------------|-------------------------------------------|
| Authority requirement     | Ambient credentials or system ACLs | Explicit, revocable capability grants    |
| State coupling            | State lives inside the old tool    | State is extracted into capsules          |
| Side‑effect transparency  | Opaque actions                     | Every action is recorded as causal event  |
| Reversibility             | No rollback plan                   | Rollback plan is part of decomposition    |
| Discovery                 | Ad‑hoc “use this tool”             | Affordances are extracted and typed       |

---

## 3. Per‑Adapter Findings

### 3.1 Affordance Extraction Model (DS‑351)

- **What it does:** Scrapes `OldworldFilesystem`, `OldworldGit`, and `CommandSandbox` and produces typed `AffordanceSpec` objects with inputs, outputs, authority, side‑effects, proofs, and rollback.
- **Gravity impact:** **Positive.** Old‑world tools are no longer called ad‑hoc; the extraction model forces explicit declaration of what each tool *affords*. The resulting specs can be inspected, composed, and reasoned about without the tool being present.
- **Risk note:** The extraction model is currently limited to three adapters; extending it to new old‑world tools requires manual extraction code. This is acceptable for a bounded slice.

### 3.2 File Tree Dissolution Adapter (DS‑352)

- **What it does:** Dissolves a directory tree into a set of `StateCapsule`s with provenance, then can project the capsules back to a real filesystem.
- **Gravity impact:** **Strongly positive.** The entire state of a filesystem subtree is now a collection of substrate capsules. The original disk layout becomes an ephemeral projection – the system can choose to never re‑materialise it, or materialise it in a sandbox, under explicit capability checks.
- **Risk note:** Projection still writes to the real filesystem, which could reintroduce gravity if not carefully scoped. The adapter correctly enforces `filesystem:write` capability for every projection, mitigating this.

### 3.3 API Boundary Gateway (DS‑353)

- **What it does:** Wraps external HTTP APIs behind a typed `ApiCapability`. Calls are gated by wallet grants, egress policies, and recorded in the causal ledger.
- **Gravity impact:** **Positive.** An API is no longer a raw URL + token; it becomes an affordance registered in the gateway. Anyone wishing to call it must hold a proper grant, and every call is replayed/verifiable. The original API secret never enters the substrate as a primitive.
- **Risk note:** Currently only a mock HTTP executor is used in testing; a real deployment would need to ensure that the actual HTTP library is isolated and cannot bypass egress policy.

### 3.4 Browser Action Quarantine (DS‑354)

- **What it does:** Treats browser actions (navigate, click, input, …) as quarantined operations requiring explicit capability grants and optional verifier attestations. No session state is retained between actions.
- **Gravity impact:** **Very positive.** Web automation normally relies on persistent browser state and ambient sessions. Here every action is stateless; the browser itself is treated as a dangerous old‑world resource that must be tightly controlled. This breaks the “browser is my environment” gravity completely.
- **Risk note:** The current quarantine uses a simulated browser; a real headless engine would need to be similarly sandboxed (e.g., via `chromium_sandbox`), but the interface is designed for that.

### 3.5 Workflow Decomposition Engine (DS‑355)

- **What it does:** Takes an old‑world workflow definition and decomposes it into intents, instruments, approval gates, proof requirements, and a rollback plan.
- **Gravity impact:** **Positive.** The workflow engine enforces that every step’s required capabilities are present in the decomposition context, and that policy decisions are explicit. The old‑world workflow becomes a *description* rather than an execution script; the actual execution plan is generated by the engine and can be inspected/replayed.
- **Risk note:** The engine processes steps linearly and does not detect dependency cycles. Cycles are not currently used, but future extensions should add cycle detection as a guard.

### 3.6 Credential Minimisation Layer (DS‑356)

- **What it does:** Replaces raw credentials (API keys, tokens, passwords) with attenuated, purpose‑bound, expiring capability wallet grants.
- **Gravity impact:** **Strongly positive.** The original credential is discarded; all authority flows through the wallet. This is the most direct reduction of old‑world gravity: the secret is gone, replaced by a substrate rule. Even if the external service still requires a credential behind the scenes, the substrate never sees it.
- **Risk note:** The wallet’s `issue_for_intent` still needs a raw secret to create a credential for an external API; the implementation should ensure that secret is immediately bound and never persisted elsewhere. The current code does not store the raw secret, but a real deployment must guarantee this at the transport layer.

### 3.7 Old‑World Evidence Capture (DS‑357)

- **What it does:** Captures file hashes, git status, device snapshots, API responses, and command outputs as verifiable `Proof` objects backed by the side‑effect gateway.
- **Gravity impact:** **Positive.** Evidence capture turns old‑world observations into substrate artefacts. The verifier mesh can later replay and verify these proofs without re‑executing the original side‑effect. This decouples trust from the old‑world’s mutable state.
- **Risk note:** The evidence is only as good as the verifier; currently the suite uses an always‑pass mock. Real verifiers (e.g., a checksum comparison, content‑schema validation) are needed to make proofs meaningful.

### 3.8 Adapter Risk Classifier (DS‑358)

- **What it does:** Scores old‑world affordances across six risk dimensions (authority, reversibility, privacy, cost, nondeterminism, proof difficulty) and produces an `AffordanceRiskProfile` with explicit state transitions (scored → approved/rejected).
- **Gravity impact:** **Indirect but important.** The classifier forces every old‑world action to be assessed for risk before it can be approved. High‑gravity activities are naturally scored high, because they have high authority, low reversibility, and high privacy sensitivity. The approval gate ensures a human‑in‑the‑loop decision for critical operations.
- **Risk note:** The classifier uses a simple weighted sum; weights can be adjusted per domain, but the defaults provide a reasonable baseline. Approval requires a verifiable proof; the current suite uses a trivial verifier, but production would need real proofs.

### 3.9 Acceptance Suite (DS‑359)

- **What it does:** Orchestrates an end‑to‑end acceptance scenario that exercises every adapter in sequence and verifies cross‑cutting properties (e.g., file content preservation, API replay, risk approval).
- **Gravity impact:** **Positive (as a meta‑adapter).** The suite demonstrates that the adapters can operate together. Running the suite as a gate in CI ensures that the substrate’s safety net is intact. If the suite passes, we have evidence that old‑world tools are thoroughly wrapped and that no gravity leak has been introduced.

---

## 4. Overall Gravity Assessment

The collection of adapters **does reduce app gravity** in the following ways:

1. **No ambient authority:** Every old‑world operation (file read, API call, browser navigation, command execution) requires an explicit, revocable, expiring, purpose‑bound capability grant.
2. **State is captured and made portable:** File trees become capsules; API responses become proof‑chain evidence; workflows become decomposable intents.
3. **Proof and verifiability:** Every side‑effect is recorded in the causal ledger, and the evidence capture layer can produce verifiable proofs. Trust moves from “I ran the tool” to “the proof was verified”.
4. **Risk classification and approval gates:** High‑risk actions are forced through explicit approval paths, preventing silent misuse.
5. **Statelessness for dangerous resources:** The browser quarantine removes the concept of a persistent browser session, eliminating a major gravity anchor.

**Remaining gravity concerns** (acceptable for this slice):

- The adapters still rely on the underlying physical resources (filesystem, network, CPU) – they cannot eliminate that. The goal is to subordinate them, not to remove them from the universe.
- The extraction model and risk classifier need human‑curated mappings for new old‑world tools; this is a necessary bootstrapping cost.
- The verifier mesh is currently mocked; until real verifiers are deployed, the “prove” part of the pipeline is not yet fully credible.
- The credential minimisation layer requires that the raw credential be obtained once during binding; this step must be secured outside the substrate (e.g., via a secure enclave or hardware token). This is a recognised limitation.

---

## 5. Conclusion

**The wave 40 adapters successfully reduce old‑world app gravity from a dominant force to a managed, auditable, permissioned resource.** Every old‑world tool is represented as a typed affordance whose use is gated, recorded, and verifiable. The architecture does not import the tool’s own security model or state lifecycle; instead it creates a substrate‑side shadow that can be controlled and audited.

**Recommendation:** proceed to the next wave, keeping the following invariants in place:
- All new old‑world adapters must implement the same pattern: explicit capability grants, causal event recording, and proof generation.
- Real verifier implementations should be added for the most common actions (file hash, HTTP response schema, command exit code) to close the mock gap.
- The credential binding step must be hardened with a trusted execution environment before any real credentials are handled.

---

**Ralph seal of approval:** ✓
