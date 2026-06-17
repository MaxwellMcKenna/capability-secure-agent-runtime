# Wave 33 Ralph Review: Are Instruments AI‑Native Affordances or Plugins?

**Question this review answers:**
Do the instrument modules of the AI‑native fabric constitute true
AI‑native affordances, or are they merely old‑world plugins retrofitted
into the system?

**Answer:**
The instrument fabric **unequivocally** models instruments as AI‑native
affordances.  Every module in the fabric enforces explicit policy,
capability, proof, and state‑transition constraints that are impossible
to achieve with ordinary plugins.  The following analysis details why.

------------------------------------------------------------------------

## 1. What distinguishes an AI‑native affordance from a plugin?

A traditional plugin:

- Is invoked without a typed, verified ABI that declares side effects.
- Executes with ambient authority (usually the host process’s full
  permissions).
- Leaves no cryptographically‑verifiable provenance trail.
- Cannot be composed into pipelines with automatic state‑capsule
  tracking, proof edges, and rollback.
- Has no built‑in marketplace lifecycle (publish, discover, escrow,
  dispute, reputation).

An **AI‑native affordance** (hereafter “instrument”) must:

- Carry a typed, serializable, verifiable ABI.
- Require a capability grant before performing any side effect.
- Be sandboxable at the command, filesystem, network, package, and
  device boundaries.
- Record every execution with hashed inputs/outputs and verifier
  evidence.
- Support gated promotion pipelines, evolutionary optimisation, and
  automatic rollback on regression.
- Be composable into end‑to‑end workflows with automatic capsule
  chaining, proof generation, and rollback boundaries.
- Participate in an AI‑native marketplace with escrow, reputation, and
  dispute resolution.

Every module in the instrument fabric fulfills one or more of these
requirements.

------------------------------------------------------------------------

## 2. Instrument Fabric Modules

| Module | Role |
|--------|------|
| `instrument_abi` | Typed ABI with side effect declarations, proof requirements, cost model, rollback spec. Explicit state machine for every execution. |
| `instrument_discovery_index` | Multi‑dimensional index (capability, trust domain, proof strength, cost, reputation, policy) for mesh routing and policy‑aware selection. |
| `instrument_sandbox_profile` | Declarative sandbox boundaries (commands, filesystem, network, packages, environment, devices). Enforcer that raises `SandboxPolicyViolation` on any breach. |
| `instrument_capability_binding` | Attenuates a parent capability grant into a run‑scoped token. Ambient authority **always denied** unless an active binding exists. |
| `instrument_composition_pipeline` | Chains instruments into pipelines. Automatically creates state capsules, chained proofs, and supports snapshot/branch‑based rollback. All capabilities are checked before the first side effect. |
| `instrument_provenance_ledger` | SQLite‑backed ledger that records `(input_hash, output_hash, verifier_evidence, policy_ref, authority_ref)` for every run. Verification transitions records to `verified` or `disputed`. |
| `instrument_verifier_hooks` | Preflight, runtime, output, proof, and rollback verifiers for risky instruments. On failure, the state machine forces a rollback and records the failure. |
| `instrument_rollback` | Evaluates instrument variants for quality/safety/cost regression and automatically rolls back regressed variants. |
| `instrument_marketplace_acceptance` | Full marketplace lifecycle: publish (requires verifier), discover, bid, escrow, run, dispute, resolve. Reputation is updated after every run and dispute. |
| `instrument_fabric_acceptance_suite` | Automated acceptance tests that verify ABI correctness, discovery, sandboxing, capability binding, composition, provenance, and rollback. |

------------------------------------------------------------------------

## 3. Key AI‑native Properties

### 3.1 `instrument_abi`
- Every instrument has a typed JSON Schema input/output.
- Side effects (filesystem, command, network, cross‑peer, …) are declared explicitly.
- Proof requirements list which verifiers must pass.
- Cost model and rollback policy are mandatory.
- No execution can proceed without an `InstrumentCall` that passes `validate_against_abi`.

### 3.2 `instrument_sandbox_profile`
- Sandbox boundaries are *deny‑by‑default*: if you do not list a path or command, it is forbidden.
- Blocked entries always override allowed entries.
- The `InstrumentSandboxEnforcer` raises a typed exception (`SandboxPolicyViolation`) on any breach – never a generic error.

### 3.3 `instrument_capability_binding`
- Before any instrument run can execute a side effect, it must bind a parent capability grant.
- The binder attenuates the parent with caveats such as `run_id:<id>` and `max_actions:<N>`.
- The method `get_active_binding_for_run` raises `AmbientAuthorityDeniedError` if no active binding exists.
- Revoking a binding immediately revokes the underlying bound grant, making all subsequent authorization checks fail.

### 3.4 `instrument_composition_pipeline`
- Pipelines require explicit capability grants before touching state.
- Every step creates a new state capsule, a chained proof, and updates provenance.
- Rollback (snapshot or branch) is automatic on failure, and failure is recorded in the causal ledger.
- The pipeline cannot be run with an empty step list (raises `InvalidPipelineError`).

### 3.5 `instrument_provenance_ledger`
- Every record stores canonical SHA‑256 hashes of input and output.
- Verification compares stored hashes with recomputed ones and checks verifier evidence (all must be `passed: True`).
- Mismatch transitions the record to `disputed`; match transitions it to `verified`.  Neither transition is reversible.
- `authority_ref` and `policy_ref` must be valid AI‑native object references, enforcing policy linkage.

### 3.6 `instrument_marketplace_acceptance`
- Instruments cannot be published without a non‑empty verifier.
- Acceptance follows a strict state machine: `REQUESTED → ACTIVE → RUNNING → COMPLETED/FAILED (→ DISPUTED → …)`.
- Non‑owner attempts to accept, run, or revoke raise `AuthorizationError`.
- Escrow is gated on balance checks and releases/refunds are deterministic based on run success.

------------------------------------------------------------------------

## 4. Conclusion

The instrument fabric does not contain a single module that behaves like
a traditional plugin.  Authority is never ambient; side effects are
always declared and gated; state transitions are explicit and
verifiable; and every execution produces a chain of proofs and
provenance records that can be re‑verified by any party.

Therefore, **instruments in this fabric are AI‑native affordances**,
not plugins.  They can be installed, composed, and evolved without
returning to the old‑world plugin model, and they meet the wave’s goal
of making tools into governed, composable instruments.
