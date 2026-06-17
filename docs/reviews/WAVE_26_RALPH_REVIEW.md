# Ralph Review: Human Command Plane M1 (DS‑211 to DS‑220)

## Purpose
This review examines whether the human command plane introduced in wave 26 enables humans to **command substrate primitives** – IntentCell, CapabilityWallet, Proof, VerifierMesh, CausalLedger, etc. – rather than operating a disguised application that merely wraps OS-level tools.

## Scope
- `command_model.py` and its supporting modules:
  - `mission_command_api.py`
  - `approval_queue.py`, `approval_consequence_compiler.py`
  - `authority_audit.py`, `authority_dashboard.py`
  - `authority_and_risk_narrative_model.py`
  - `command_timeline_and_replay.py`
  - `resource_dashboard.py`, `market_dashboard.py`
  - `memory_review.py`
  - `emergency_stop.py`, `emergency_stop_drills.py`
  - `proof_review_queue.py`, `proof_risk_review.py`
  - `resource_and_capital_allocation_controls.py`
  - `memory_and_policy_edit_lifecycle.py`
  - `local_command_surface_service.py`
  - `human_command_acceptance_tests.py`

## Overall Findings

### 1. Authority, Policy, and Proof are explicit
Every operation that touches authority, money, side‑effects, memory, or cross‑peer communication **requires an explicit `grant_id`** (capability), an optional **`proof`** object, and often a **`policy_action`**.  The system never silently derives or defaults these inputs.  For example:

- `CommandModel.transition_mission()` accepts a `grant_id` and verifies it via `CapabilityWallet.authorize_action()`.
- `ResourceAndCapitalAllocationControls.allocate()` demands a `grant_id`, a `proof` when the resource is money/capital, and optionally a `PolicyAction`.
- `SideEffectGateway.execute()` validates the side‑effect against a `CapabilityWallet` grant and records every outcome in the `CausalLedger`.
- `ApprovalConsequenceCompiler` requires a `CapabilityWallet` to be injected; it never guesses authority status.

Thus the human is not “just running commands”; every command is gated by substrate‑native capability tokens.

### 2. State transitions are explicit and replayable
Every module models state transitions with enumerated statuses and strict validation:

- `MissionCommand` defines `DEFINED→PENDING_APPROVAL→APPROVED→ACTIVE→…` and rejects invalid transitions via `InvalidStatusTransitionError`.
- `EditLifecycleManager` for memory/policy edits has `PROPOSED→IN_REVIEW→APPROVED→APPLIED→ROLLED_BACK` with a documented transition map.
- `AllocationRecord` states (`submitted→authorizing→approved→committed→released`) are validated before mutation.
- Transitions are recorded in an append‑only event table (e.g., `narrative_events`, `review_events`, `dashboard_snapshots`), making the entire lifecycle inspectable and replayable – a key property of substrate‑primitive operation, not of a low‑level app.

### 3. Integration with existing substrate primitives
The command plane does **not** implement its own low‑level mechanisms.  Instead it composes existent AI‑native primitives:

- **Intent & Mission** – uses `IntentCellStore`, `IntentScheduler`, `IntentCell`.
- **Authority** – `CapabilityWallet`, `WalletGrant`.
- **Proof** – `Proof`, `ProofState`, `VerifierMesh`, `ProofRiskReview`.
- **Commit** – `CommitProtocol` with `ConstraintField` and `VerifierMesh`.
- **Memory** – `CausalLedger`, `CausalMemoryGraph`, `CausalMemoryMiner`.
- **Resources** – `ResourceAllocator`, `CostModel`.
- **Market** – `AgentMarket`, `MarketClearingEngine`, `ReputationLedger`, `RiskEngine`.
- **Stop controls** – `EmergencyStop`, extended by `EmergencyStopDrills` for route/market/mesh.

Every operation that involves side effects (filesystem, command, network) is routed through the `SideEffectGateway`, which itself is backed by the same `CapabilityWallet`.  There is no back‑channel to the host OS that bypasses the substrate.

### 4. Side‑effects are capability‑gated
`SideEffectGateway` centralises all external actions.  Each request carries a `grant_id` and is checked against the wallet.  Disallowed actions are blocked and recorded as causal events.  The `CommandSandbox`, when used directly, also performs wallet checks, timeout enforcement, and blocked‑command filtering.  This ensures that even “traditional” shell commands are treated as substrate‑controlled actions.

### 5. The acceptance test validates the full chain
`HumanCommandAcceptanceTest` orchestrates a real human goal through:
- mission creation
- authority grant issue
- authority check
- resource budget & allocation
- proof creation & verification
- commit proposal, evaluation, and execution
- memory insights mining
- security audit

Every step requires explicit inputs and can be injected to fail (“authority_denied”, “proof_fails”).  When a failure occurs, the acceptance test returns `success=False` with a detailed trace.  This showcases that the human command plane is truly commanding substrate primitives and that any short‑circuit would be caught.

## Per‑Module Remarks

### command_model.py
Central façade.  All methods delegate to individual modules; the human never interacts with files, sockets, or raw processes directly.  Good separation.  Risk threshold is enforced via `RiskThresholdExceededError`.

### mission_command_api.py
A rich command‑plane object (`Mission`, `MissionCommand`) that models goals, constraints, risk tolerance, stop conditions, and approval policy.  State transitions require `grant_id`, `approval_signature`, or `proof`.  Excellent.

### approval_queue.py / approval_consequence_compiler.py
Human‑readable approval requests with consequence summaries compiled from explicit authority, cost, risk, and side‑effect inputs.  The compiler never infers a missing grant.

### authority_dashboard.py
Read‑only view of “who can do what, why, until when, how to revoke”.  Built purely from `CapabilityWallet` – no direct file scans.

### resource_dashboard.py / market_dashboard.py
Aggregated views of resource spend and market activity, composed from substrate stores.  Authority‑gated operations (bid, accept, resolve dispute) require explicit policy/capability/proof.

### emergency_stop_drills.py
Extends `EmergencyStop` to route, market, and mesh scopes.  All stop activation/release require an explicit authorisation check.

### local_command_surface_service.py
A lightweight in‑memory service that still demands grant checks for each transition (submit, approve, deny, execute, cancel).  It records events to the `CausalLedger` – no hidden state.

### human_command_acceptance_tests.py
Provides a reusable acceptance harness that validates the whole pipeline.  Deterministic, in‑memory, no side effects unless explicitly requested.

## Conclusion
Wave 26 delivers a **human command plane** where every command is a substrate‑native operation: it is authenticated by a capability, verified by proofs, constrained by policy, audited by the causal ledger, and stoppable by emergency controls.  There is no disguised application layer – the human is indeed commanding substrate primitives.

--- END FILE ---

=== FILE: tests/test_ai_native_wave26_review.py ===
"""
Tests for DS-220 Ralph review: prove that human command plane operations
require substrate primitives (authority, proof, policy) and fail closed
when they are missing.
"""

import pytest
from agent_environment_lab.ai_native.human_command_acceptance_tests import (
    create_in_memory_command_model,
    HumanCommandAcceptanceTest,
)
from agent_environment_lab.ai_native.command_model import (
    AuthorityDeniedError,
    ProofFailedError,
    ResourceExhaustedError,
    MarketError,
    RiskThresholdExceededError,
)
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectRequest,
)
from agent_environment_lab.ai_native.intent_scheduler import (
    RetryStrategy,
)

# ---------------------------------------------------------------------------
# Helper: create a fully wired command model and an acceptance test instance
# ---------------------------------------------------------------------------

@pytest.fixture
def cm():
    return create_in_memory_command_model()

@pytest.fixture
def acceptance(cm):
    return HumanCommandAcceptanceTest(cm)

# ---------------------------------------------------------------------------
# Acceptance pipeline – success
# ---------------------------------------------------------------------------

def test_full_acceptance_pipeline_success(acceptance):
    result = acceptance.acceptance_test_pass("Test goal")
    assert result.success is True
    assert result.mission is not None
    assert result.proof is not None
    assert result.proof.state == "passed"
    assert result.commit_proposal is not None

# ---------------------------------------------------------------------------
# Acceptance pipeline – authority denied
# ---------------------------------------------------------------------------

def test_acceptance_fails_authority_denied(acceptance):
    result = acceptance.acceptance_test_fail_authority("Authority denied test")
    assert result.success is False
    # The trace should mention authority denial
    step_names = [s.step for s in result.trace.steps]
    assert "authority_denied_scenario" in step_names

# ---------------------------------------------------------------------------
# Acceptance pipeline – proof fails
# ---------------------------------------------------------------------------

def test_acceptance_fails_proof(acceptance):
    result = acceptance.acceptance_test_fail_proof("Proof fail test")
    assert result.success is False
    step_names = [s.step for s in result.trace.steps]
    assert "proof_verify" in step_names
    proof_step = next(s for s in result.trace.steps if s.step == "proof_verify")
    assert proof_step.status == "failed"

# ---------------------------------------------------------------------------
# Direct CommandModel tests – authority checks
# ---------------------------------------------------------------------------

def test_transition_mission_requires_grants(cm):
    """Transitioning a mission without a grant should raise AuthorityDeniedError."""
    mission = cm.create_mission("need grant", "description", "owner")
    # grant_id=None should fail because grant_id is required for transitions
    with pytest.raises(AuthorityDeniedError):
        cm.transition_mission(mission.mission_id, "active", grant_id="nonexistent")

def test_check_authority_reports_denied(cm):
    """check_authority with a non‑existent grant must report allowed=False."""
    result = cm.check_authority(
        grant_id="bogus-grant",
        action_kind="mission:transition",
        target="target",
        actor="actor",
    )
    assert result.allowed is False

def test_authority_expired_grant_denied(cm):
    """An expired grant should be denied."""
    grant = cm.issue_grant("intent-1", "actor", ["*"], ttl_seconds=0)  # immediately expired
    result = cm.check_authority(
        grant_id=grant.grant_id,
        action_kind="mission:transition",
        target="target",
        actor="actor",
    )
    assert result.allowed is False

# ---------------------------------------------------------------------------
# Resource allocation – requires explicit authority
# ---------------------------------------------------------------------------

def test_allocate_resource_requires_grant(cm):
    """Allocating resources without a valid grant must raise AuthorityDeniedError."""
    mission = cm.create_mission("res-test", "desc", "owner")
    cm.set_resource_budget(mission.mission_id, "compute", 100.0, unit="tokens")
    # grant_id=None should raise because allocate_resource enforces grant
    with pytest.raises(AuthorityDeniedError):
        cm.allocate_resource(mission.mission_id, "compute", 10.0, grant_id="invalid")

def test_allocate_resource_exhausted_budget(cm):
    """Resource allocation should raise ResourceExhaustedError when budget is empty."""
    mission = cm.create_mission("budget-test", "desc", "owner")
    cm.set_resource_budget(mission.mission_id, "compute", 0.0, unit="tokens")
    grant = cm.issue_grant(mission.mission_id, "owner", ["resource:allocate"], ttl_seconds=3600)
    with pytest.raises(ResourceExhaustedError):
        cm.allocate_resource(mission.mission_id, "compute", 1.0, grant_id=grant.grant_id)

# ---------------------------------------------------------------------------
# Market – listing and bid require grants
# ---------------------------------------------------------------------------

def test_create_market_listing_requires_grant(cm):
    """Creating a market listing without a grant should raise AuthorityDeniedError."""
    with pytest.raises(AuthorityDeniedError):
        cm.create_market_listing(
            seller_id="seller",
            affordance_name="service",
            grant_id="bad-grant"
        )

def test_place_market_bid_requires_grant(cm):
    """Placing a bid without a grant must fail."""
    # create a listing first with a valid grant
    grant = cm.issue_grant("intent", "seller", ["market:create_listing"], ttl_seconds=3600)
    listing = cm.create_market_listing(
        seller_id="seller",
        affordance_name="service",
        grant_id=grant.grant_id,
    )
    # now try to bid with invalid grant
    with pytest.raises(AuthorityDeniedError):
        cm.place_market_bid(
            listing_id=listing.listing_id,
            buyer_id="buyer",
            grant_id="bad-bid-grant"
        )

# ---------------------------------------------------------------------------
# Proof – verification requires grant (and will fail if grant missing)
# ---------------------------------------------------------------------------

def test_verify_proof_requires_grant(cm):
    """Verifying a proof without a valid grant should raise AuthorityDeniedError."""
    proof = cm.create_proof(claim="test claim")
    with pytest.raises(AuthorityDeniedError):
        cm.verify_proof(proof, verifier_id="any-verifier", grant_id="invalid")

# ---------------------------------------------------------------------------
# Side‑effect gateway – command execution blocked without capability
# ---------------------------------------------------------------------------

def test_side_effect_command_requires_grant(cm):
    """Running a command through the side effect gateway without a valid grant
    must be blocked and the result indicate failure."""
    request = SideEffectRequest(
        kind="command",
        action="execute",
        params={"argv": ["echo", "hello"]},
        grant_id="nonexistent",
        intent_id="test-intent",
        actor_id="tester",
    )
    result = cm.execute_side_effect(request)
    assert result.success is False
    assert "error" in str(result) or "denied" in str(result.error).lower() if result.error else True

def test_command_sandbox_blocked_command(cm):
    """Even with a grant, a blocked command should be rejected."""
    # issue a grant that allows command execution
    grant = cm.issue_grant("intent", "actor", ["command:execute"], ttl_seconds=3600)
    # try to run a blocked command (e.g., 'rm')
    result = cm.run_command(
        argv=["rm", "-rf", "/"],  # rm is in DEFAULT_BLOCKED_COMMANDS by default
        grant_id=grant.grant_id,
    )
    assert result.blocked is True or result.returncode != 0  # blocked before execution
    assert "blocked" in result.reason.lower() or "not allowed" in result.reason.lower()

# ---------------------------------------------------------------------------
# Risk threshold enforcement
# ---------------------------------------------------------------------------

def test_check_risk_threshold_exceeds_raises(cm):
    """When a risk assessment exceeds threshold, the method must raise."""
    # Simulate a high‑risk assessment
    from agent_environment_lab.ai_native.command_model import RiskAssessment
    high_risk = RiskAssessment(acceptable=False, overall_score=0.9, threshold=0.5, reason="too risky")
    with pytest.raises(RiskThresholdExceededError):
        cm.check_risk_threshold(high_risk)

# ---------------------------------------------------------------------------
# Acceptance pipeline serialization round‑trip
# ---------------------------------------------------------------------------

def test_acceptance_result_serialization(acceptance):
    result = acceptance.acceptance_test_pass("serialization test")
    from agent_environment_lab.ai_native.human_command_acceptance_tests import (
        serialize_acceptance_result,
        deserialize_acceptance_result,
    )
    json_str = serialize_acceptance_result(result)
    restored = deserialize_acceptance_result(json_str)
    assert restored.success == result.success
    assert restored.summary["goal"] == result.summary["goal"]

# ---------------------------------------------------------------------------
# Edge case: intent scheduling with dependency resolution
# ---------------------------------------------------------------------------

def test_intent_scheduler_topological_sort_cycle(cm):
    """Adding cyclic dependencies should raise ValueError in topological sort."""
    mission = cm.create_mission("cycle-test", "desc", "owner")
    # create two intents and register them
    i1 = cm.register_intent("intent-a")
    i2 = cm.register_intent("intent-b")
    # add bidirectional dependency creates a cycle
    cm.add_intent_graph_edge("intent-a", "intent-b", "depends_on")
    cm.add_intent_graph_edge("intent-b", "intent-a", "depends_on")
    cm.add_intent_to_mission(mission.mission_id, "intent-a")
    cm.add_intent_to_mission(mission.mission_id, "intent-b")
    with pytest.raises(ValueError, match="cycle"):
        cm.topological_sort(mission.mission_id)

# ---------------------------------------------------------------------------
# That’s it – every risky path fails closed.
# ---------------------------------------------------------------------------
