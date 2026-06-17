# WAVE 39 – Ralph Review: Can Humans Command a Substrate Rather Than Operating an App?

## 1. Context

The Human Command Without Apps wave (DS‑341 through DS‑350) asks whether
a human can steer goals, authority, risk, memory, proof, budget, and
markets **through command objects** without ever needing to understand or
manipulate the internal workflow of the AI‑native substrate.  This review
examines the modules delivered in DS‑341 to DS‑350 and answers that
question.

## 2. Modules Under Review

The command‑plane capability is implemented across a small set of
composable, typed modules, each with explicit state machines, authority
gating, and replay‑friendly event logging.

| Module | Purpose |
|--------|---------|
| `command_model` | High‑level mission/intent/proof/resource/market/risk model. |
| `mission_command_api` | Define, approve, start, pause, stop missions with constraints, resources, risk, and stop conditions. |
| `command_object_protocol` | Typed command objects (goal, constraint, budget, approval, policy, memory, stop, review) with state machines. |
| `goal_to_command_compiler` | Compiles human‑readable goal descriptions into typed command objects, surfacing missing information, authority requirements, and proof needs. |
| `consequence_simulator` | Simulates side effects, costs, privacy, proof needs, rollback options, and failure modes before approval. |
| `reversible_approval_receipts` | Issues, verifies, and revokes expiring, replay‑safe approval receipts with scope and caveats. |
| `mission_briefing_model` | Compiles a bounded briefing of a mission’s state, blockers, costs, risks, proofs, and suggested interventions. |
| `mission_debrief_model` | Captures post‑mission outcomes: what happened, what changed, what failed, what remains. |
| `policy_editing_workflow` | Policy change as a command object with proof, simulation, approval, versioning, and rollback. |
| `human_trust_calibration_tests` | Evaluator that guarantees uncertainty, authority, cost, failure risk, and irreversibility are never hidden. |
| `command_plane_acceptance_suite` | End‑to‑end scenario that wires all of the above together and verifies the flow. |

## 3. Assessment: Commanding a Substrate vs Operating an App

### 3.1 The Human Only Expresses “What”, Not “How”

In every module the human provides **intent, constraints, budgets, and
risk tolerance**.  The substrate itself figures out the execution
workflow.  For example:

- `mission_command_api.Mission` lets a human define a mission with goals,
  constraints (`max_cost`, `require_capability`), resource needs,
  risk tolerance, approval policy, and stop conditions.  The human never
  writes a state machine loop – they just declare what is acceptable and
  what must not happen.

- `goal_to_command_compiler.GoalInput` captures a plain‑language
  description, an owner, a priority, required capabilities, a budget
  limit, and risk tolerance.  The compiler returns a
  `CompilationResult` containing concrete command objects (GoalCommand,
  ConstraintCommand, …) and, critically, **prompts for any missing
  information** – so the human never has to guess what is needed.

- `consequence_simulator.ConsequenceSimulationResult` provides an
  aggregated view of authority, side effects, costs, privacy movement,
  proof needs, rollback options, and failure modes.  The human can
  decide based on the totality of consequences, not by inspecting
  internal plumbing.

### 3.2 Authority Is Explicit and Never Inferred

Every state transition that could affect money, side effects, memory, or
cross‑peer communication **requires an explicit grant** (or receipt)
from a `CapabilityWallet`.  Defaulting to “allowed” is not possible
without a grant because the code raises `AuthorityDeniedError` or
`CommandAuthorityDeniedError` when none is provided.  For instance:

- `mission_command_api.Mission._transition` demands a `grant_id` for
  all privileged transitions (`start`, `complete`, `fail`, `cancel`,
  `pause`).

- `policy_editing_workflow.PolicyEditWorkflow.approve` checks that the
  grant contains the action `policy_edit:approve`.

- `reversible_approval_receipts.ReceiptStore.verify` checks the receipt
  status, expiry, scope, and caveats before authorising an action.

Thus the human commends authority, and the substrate enforces it
deterministically.

### 3.3 State Transitions Are Explicit and Replayable

Every module models its state as an explicit finite‑state machine with
well‑defined transitions.  Transitions are recorded (via `CausalLedger`,
`CompilerEvent`, `MissionEvent`, etc.) so that later waves can
**inspect, replay, or verify** the entire history.  This is the hallmark
of a substrate, not a conventional application where state changes are
implicit and ad‑hoc.

### 3.4 Risk, Cost, and Uncertainty Are Never Hidden

The `human_trust_calibration_tests.TrustCalibrationEvaluator` guarantees
that **even on failure** the response contains explicit fields for
uncertainty, authority, cost estimate, failure risk, irreversibility,
and consequences.  The evaluator cannot produce a response that omits
these fields.  The `mission_briefing_model` and
`consequence_simulator` follow the same principle: they produce
complete, inspectable summaries.

### 3.5 The Acceptance Suite Demonstrates End-to-End Commanding

`command_plane_acceptance_suite.CommandPlaneAcceptanceSuite` runs a
scenario where a human:

1. Defines a mission with goals and constraints.
2. Compiles a goal into command objects.
3. Simulates consequences (with a wallet grant).
4. Approves and starts the mission via a receipt.
5. Generates a briefing (with blocker detection).
6. Completes the mission and creates a debrief.
7. Performs a policy edit (increase budget limit) with verifier gating.

The human only interacts with the **command plane** (`define_mission`,
`compile`, `simulate`, `brief`, etc.) – they never open a terminal, edit
a config file, or touch internal state.  The suite’s result asserts that
all steps succeed, confirming the substrate handles the rest.

## 4. Conclusion – Can Humans Command a Substrate?

**Yes.**  The modules delivered in DS‑341 through DS‑350 provide a
coherent, typed, authority‑gated command plane.  Humans define goals,
constraints, budgets, and risk tolerances; the substrate translates
these into executable command objects, simulates consequences, enforces
authority, tracks state through explicit machines, and produces
briefings and debriefs.  At no point is the human forced to learn or
manipulate the internal workflow.

The command plane is thus **a substrate that is commanded**, not an
application that must be operated.
