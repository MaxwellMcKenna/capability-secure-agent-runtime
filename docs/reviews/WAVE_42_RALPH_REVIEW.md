# Ralph Review: Governed Self‑Improvement M2 (Wave 42)

## 1. Overview

This review assesses the entire governed self‑improvement pipeline delivered in
Wave 42 (DS‑371 through DS‑380). The primary question is whether the system’s
learning capabilities increase **capability** without simultaneously weakening
**safety**. The review examines every component that contributes to the closed
loop of mining → experiment → regression → quarantine → promotion → rollback
memory → ROI accounting, with special attention to authority enforcement, side‑effect
gating, and state‑machine correctness.

**Verdict**: The wave delivers a well‑gated improvement loop. Authority is required
at every point where money, memory, or cross‑peer side effects could occur. The
rollback memory ensures that previously‑failed improvements cannot be retried
without stronger evidence, and all promotion attempts pass through a mandatory
regression gate. The design does **not** weaken safety relative to the pre‑wave state.

## 2. Safety Properties Verified

| Property | How Enforced | Risk Level |
|----------|--------------|------------|
| No promotion without explicit authority | Every promotion step (submission, approval, gate, rollout, completion) requires a valid `authority_ref` (ai:// principal or agent). Missing ref raises `MissingAuthorityError` / `AuthorizationError`. | **LOW** |
| Bad promotions are remembered and blocked | `SelfImprovementRollbackMemory` records each rollback with an evidence‑score threshold. `can_retry()` returns `False` until the retry evidence meets or exceeds that threshold. | **LOW** |
| Promotion requires benchmarks, proofs, security, privacy, compatibility, and a rollback plan | `ImprovementVerifierBundle` checks completeness before producing a `RegressionGateInput`; the gate then demands all evidence and denies on any missing/ failing piece. | **LOW** |
| Candidates are quarantined with no production authority until explicitly promoted | `PolicySafeCandidateSynthesizer` keeps candidates in QUARANTINED state; promotion is a separate, governed step. | **LOW** |
| ROI accounting includes risk‑weighted penalties | `compute_net_roi()` subtracts value‑based risk penalties; a negative net ROI leads to REJECTED state, blocking promotion. | **LOW** |
| State machines are explicit and validated | Every dataclass enforces legal state transitions; attempts to skip steps raise `InvalidStateTransitionError` / `InvalidPromotionStateError`, preventing accidental bypass. | **LOW** |

## 3. Component‑by‑Component Review

### 3.1 ImprovementOpportunityMiner
- Mines failures, slow routes, costly proofs, repeated tasks, disputes, and human interventions.
- Requires a `MiningAuthorization` with a valid `authority_ref`. If invalid, the run fails closed.
- **Safety**: No data is accessed before authorization; if a detector’s data source is missing, it is skipped without error.

### 3.2 CandidateExperimentPlan
- Models an experiment from PROPOSED → EVALUATING → ACCEPTED → PROMOTED.
- Every governed transition demands an `authority_ref`; promotion additionally demands a proof or capability reference.
- **Safety**: Cannot be promoted without meeting criteria (verifiers, risk, cost, rollback).

### 3.3 SyntheticRegressionEnvironment
- Evaluates a plan against synthetic missions, adversarial cases, conformance fixtures, and cost benchmarks.
- Builds a `RegressionGateInput` and invokes the `RegressionPromotionGate`.
- **Safety**: Evaluation refuses to run without a valid `authority_ref`; if the gate fails, the environment transitions to FAILED and records errors.

### 3.4 PolicySafeCandidateSynthesizer
- Pushes a change proposal through governance, verifiers, and constraints before placing it in QUARANTINED.
- The candidate carries **no production authority** until a separate promote call, which itself goes through governance again.
- **Safety**: A failing governance, verifier, or constraint check immediately rejects the candidate. Promotion also re‑checks governance.

### 3.5 ImprovementVerifierBundle
- Aggregates benchmark, proof, security, privacy, compatibility, and rollback evidence.
- `is_complete()` and `to_regression_gate_input()` enforce that every category is present.
- **Safety**: An incomplete bundle cannot be evaluated, preventing partial‑evidence promotions.

### 3.6 GuardedPromotionController
- Full promotion workflow: SUBMITTED → APPROVED → EVALUATING → GATE_PASSED → STAGED_ROLLOUT → MONITORING → COMPLETED.
- Every transition validates state legality and identity of `authority_ref` across steps.
- Policy checks occur before rollout and before completion.
- **Safety**: The controller will not progress unless governance, gate, and policy all allow the step.

### 3.7 SelfImprovementRollbackMemory
- Remembers failed promotions and the required evidence score for retry.
- `can_retry()` gates further attempts; supersede/expire lift the restriction but require authority.
- **Safety**: The gate remains closed until stronger evidence is provided; no accidental retry.

### 3.8 ImprovementROIAccounting
- Computes net ROI with value, costs, and weighted risk penalties.
- The `ImprovementROIEngine` evaluates a measurement after validating authorization and checking for monetary side effects.
- **Safety**: A negative or zero net ROI results in REJECTED state, preventing promotion.

## 4. Integration Test Coverage

The acceptance suite (`SelfImprovementAcceptanceSuite`) ties all components together.
New tests in `tests/test_ai_native_wave42_review.py` cover:
- A full happy‑path cycle (mining → promotion → completion).
- Failure when no candidates are mined.
- Failure when a promotion request is missing authority.
- The rollback memory correctly blocks a retry and then allows it after superseding.
- ROI evaluation rejects a negative‑ROI measurement.
- Serialization/deserialization of the run record.

All gate‑keeping assertions pass, confirming the safety properties described above.

## 5. Conclusion

Wave 42’s governed self‑improvement does **not** weaken safety. Every learning‑induced change
is subject to mandatory authority checks, complete evidence bundles, an unforgiving regression
gate, quarantine with re‑governance on promotion, rollback memory that raises the bar for
retries, and ROI accounting that penalises risk. The explicit state machines and the
requirement to provide proof/capability references wherever side effects appear mean the
system cannot slip into an ungoverned improvement loop.

**Recommendation**: Proceed with M2 integration. No safety regressions identified.
