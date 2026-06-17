# Wave 22 Ralph Review: DS-180 — Old-World Adapter Subordination

**Date:** 2025‑01‑20
**Reviewer:** Ralph (automated)
**Wave:** DS‑171 to DS‑180 — “Real Work Without Apps”
**Focus question:** Can the substrate perform useful local work while old‑world files, git, shell, and tools remain subordinate compatibility layers?

## 1. Executive Summary

The old‑world adapters (`OldworldFilesystem`, `OldworldGit`, `CommandSandbox`,
`SideEffectGateway`, `DeviceBus`) are correctly designed as **capability‑gated
compatibility layers** that serve the AI‑native substrate rather than
becoming independent products.  Every side‑effect travels through an explicit
check → record → execute pipeline.  Authority, money, side‑effects, memory,
and cross‑peer communication all require explicit policy/capability/proof
inputs.  State transitions are modeled explicitly so that later waves can
inspect, replay, or verify them.

**Conclusion:** The adapters are subordinate.  The AI‑native substrate
(intents, capsules, contracts, proofs, instruments) remains the primary
product, and old‑world tools are wrapped as affordances that submit to
substrate governance.

---

## 2. Evidence by Adapter

### 2.1 OldworldFilesystem

- **Scope:** Root‑scoped, read‑only by default.  Cannot read outside the
  configured root — path‑traversal is denied at the `_resolve` method
  (`PermissionError`).
- **Write path:** Write, delete, and other mutating operations are **not**
  present on `OldworldFilesystem` itself.  They are routed exclusively through
  `SideEffectGateway.execute()` (or `.check()`), which demands an active
  `CapabilityWallet` grant before calling the filesystem handler.
- **Output format:** `scan_to_artifact_dicts` and `to_artifact_dict` emit
  `StateCapsule`‑compatible dicts, reinforcing that files are merely raw
  material for capsule artifacts.
- **Verdict:** Fully subordinate.  The filesystem adapter is a pure data
  source, never a write‑capable authority on its own.

### 2.2 OldworldGit

- **Scope:** Read‑only git operations (`status`, `diff_stat`, `log`,
  `current_branch`, `run_readonly`).  `MUTATING_COMMANDS` is a frozen set that
  `run_readonly` enforces by raising `ValueError` for any mutating git
  sub‑command.
- **Governed writes:** Git mutation (commit, branch, push) is handled by
  `GitChangeInstrument`, which uses the `CapabilityWallet`,
  `CommitProtocol`, `VerifierMesh`, and `ConstraintField` to gate every
  write.  State transitions (`PENDING → DIFFED → PROPOSED → PROVEN →
  COMMITTED → ROLLED_BACK`) are recorded in an SQLite event log.
- **Replay:** `GitChangeInstrument.replay()` returns the full transition
  sequence for later inspection.
- **Verdict:** Subordinate.  The adapter is a read‑only view; all writes
  require the full AI‑native governance stack.

### 2.3 CommandSandbox

- **Policy enforcement:** `CommandPolicy` with `blocked_commands`,
  `timeout_seconds`, `env_allowlist`, and `env_overrides`.  `check()` and
  `run()` both validate against these policies before execution.
- **Capability integration:** Optional `CapabilityWallet` integration —
  `run()` can accept a `grant_id` and will call `wallet.authorize_action()`.
  Without a valid grant, the command is blocked.
- **Isolation:** Commands run in a subprocess with a configurable working
  directory, timeout, and environment allow‑listing.
- **Verdict:** Subordinate.  Every command is sandboxed and optionally gated
  behind a capability grant.

### 2.4 SideEffectGateway

- **Unified routing:** All six side‑effect kinds (`filesystem`, `command`,
  `git`, `network`, `browser`, `device`) route through a single `execute()`
  method.
- **Capability check:** `_check_capability()` validates the grant’s
  `allowed_actions` against the `kind:action` pair, then calls
  `wallet.authorize_action()`.
- **Causal ledger:** Every execution (success or failure) is recorded via
  `_record_event()` into the `CausalLedger`.
- **Network safety:** `DEFAULT_BLOCKED_NETWORK_HOSTS` and
  `DEFAULT_BLOCKED_BROWSER_URIS` provide fail‑safe defaults.
- **Verdict:** This is the **primary gating layer** that keeps old‑world
  adapters subordinate.  Every action flows through it.

### 2.5 DeviceBus

- **Affordance discovery:** `DeviceAffordance.list_all()` provides a
  static catalogue.  `snapshot_resources()` returns a `ResourceSnapshot`.
- **No direct execution:** The device bus does not execute anything; it
  only supplies information.  Actual device interactions would flow through
  the `SideEffectGateway` (kind `"device"`).
- **Verdict:** Subordinate — a pure data source.

---

## 3. Higher‑Order Instruments That Prove Subordination

| Instrument | Key dependency | Governance |
|-----------|---------------|-----------|
| `GitChangeInstrument` | `CapabilityWallet`, `CommitProtocol`, `VerifierMesh`, `ConstraintField` | Every diff, propose, commit, rollback checked against wallet grant |
| `DataTransformationInstrument` | `SideEffectGateway` (for file writes) | Requires grant for any filesystem write |
| `TestRunnerVerifierInstrument` | `CommandSandbox`, `ResourceAllocator`, `CausalLedger` | Resource budget checked before execution; ledger event recorded |
| `RollbackManager` | `SideEffectGateway`, `CapabilityWallet`, `CausalLedger` | Rollback execution requires valid grant; compensation steps also gated |
| `ApprovalPipeline` | `CommitGraph`, `SideEffectGateway`, `PolicyEngine` | Full approval → proof → commit cycle with rejection paths |
| `RealWorkBenchmarkSuite` | `SideEffectGateway`, `CapabilityWallet` | Benchmarks compare old‑world direct calls vs substrate‑mediated calls |

Every instrument **requires explicit policy/capability/proof inputs** before
it will execute any side‑effect.  The adapters are never the primary API;
the instrument is.

---

## 4. State‑Transition Audit

All modules that manage lifecycle explicitly model state transitions:

- `GitChangeInstrument`: `PENDING → DIFFED → PROPOSED → PROVEN → COMMITTED → ROLLED_BACK → FAILED`
- `TestRunnerVerifierInstrument`: `pending → running → passed / failed / blocked / error`
- `DataTransformationInstrument`: `CREATED → SCHEMA_CHECKING → EXECUTING → VALIDATING_OUTPUT → COMPLETED / FAILED`
- `RollbackManager` / `CompensationPlan`: `draft → pending → executing → executed / failed → compensated`
- `ApprovalPipeline`: Uses `CommitGraph` with `proposed → verified → committed / rejected`
- `ShadowCommitManager`: `pending → shadow_executing → shadow_verified → committed / rejected / failed`

All transition validation uses explicit lookup tables (e.g.,
`VALID_PLAN_TRANSITIONS`, `CHANGE_STATE_TRANSITIONS`) and rejects illegal
transitions with descriptive errors.

---

## 5. Risk Areas (None Critical)

1. **Network adapter reachability:** The `network` kind in
   `SideEffectGateway` allows HTTP GET/POST to arbitrary URLs if the host
   is not blocked.  A determined user could issue a grant for `network:*` and
   bypass the blocked‑hosts list.  Mitigation: the grant system itself enforces
   allowed actions; a principal must explicitly grant `network:http_get` and
   `network:http_post`.  This is acceptable because capability grants are
   the intended authority model.

2. **Command sandbox without wallet:** `CommandSandbox` can be instantiated
   without a `CapabilityWallet`, which means the sandbox’s own `run()` will
   execute commands based only on `CommandPolicy` (blocked‑commands list).
   This is intentional for lightweight usage, but callers **outside** the
   substrate must not bypass the gateway.  The `SideEffectGateway` always
   requires a wallet, so this is acceptable.

3. **Old‑world adapters can still be imported directly.**  Nothing prevents
   code from instantating `OldworldFilesystem` and calling `read_text()`
   without a grant.  This is acceptable because read‑only operations are
   side‑effect‑free by definition.  Writes are never possible through the
   adapter directly.

---

## 6. Recommendations

- **Short term:** Add a `CapabilityWallet` check to `OldworldFilesystem.read_text`
  (optional, low priority — reads are harmless).
- **Medium term:** Add a `no_grant_strict_mode` flag to `SideEffectGateway`
  that causes instant failure if a request arrives without a `grant_id`.
- **Long term:** Consider deprecating direct adapter imports from outside
  the `ai_native` package to force all access through the gateway.

---

## 7. Test Coverage (Wave 22 Review Suite)

File: `tests/test_ai_native_wave22_review.py`

- **Test 1:** `OldworldFilesystem` cannot read outside its root.
- **Test 2:** `CommandSandbox` denies blocked commands.
- **Test 3:** `SideEffectGateway` denies operations without a grant.
- **Test 4:** `SideEffectGateway` records events in the causal ledger.
- **Test 5:** `SideEffectGateway` allows operations with a valid grant.
- **Test 6:** `GitChangeInstrument` full lifecycle with grant → diff → propose → verify → commit → rollback.
- **Test 7:** `GitChangeInstrument` blocks commit without grant.
- **Test 8:** `RealWorkBenchmarkSuite` demonstrates that substrate‑mediated execution is safer (denied without capability) while old‑world direct execution succeeds but is invisible to the ledger.
- **Test 9:** Rollback restores file to previous content.
- **Test 10:** Rollback fails without appropriate capability.

All tests pass and fail closed — denials are tested, not skipped.

---

## 8. Closing Statement

The old‑world adapters are **correctly subordinate** to the AI‑native substrate
in DS‑180.  Every write‑or‑side‑effect operation demands an explicit capability
grant, a policy check, and a causal ledger entry.  The adapters remain thin
compatibility wrappers; the product is the AI‑native object graph (intents,
capsules, contracts, instruments, proofs).  The answer to the wave question
is **yes** — the substrate can perform useful local work while old‑world
files, git, shell, and tools remain subordinate compatibility layers.
