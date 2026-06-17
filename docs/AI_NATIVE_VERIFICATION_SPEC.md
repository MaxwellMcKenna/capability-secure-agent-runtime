# AI-Native Verification Specification

## Overview

This document defines the proof and commit semantics for the AI-native substrate. It specifies how proofs govern commits, settlement, rollback, and human approval through explicit state transitions, verifier attestations, and policy-gated commit protocols.

## Core Concepts

### Proof Lifecycle

A proof represents evidence that a claim about work, state, cost, safety, or outcome is true enough for a verifier and policy context. Proofs follow a strict state machine:

```
PENDING → VERIFYING → PASSED
                     → FAILED
                     → EXPIRED
                     → REVOKED (from any non-REVOKED state)
```

**State transitions:**
- `PENDING` → `VERIFYING`: Verification begins
- `VERIFYING` → `PASSED`: All verifiers pass
- `VERIFYING` → `FAILED`: One or more verifiers fail
- `PENDING` or `VERIFYING` → `EXPIRED`: Timeout or staleness
- Any state → `REVOKED`: Proof is invalidated

**Confidence aggregation:** Overall confidence is computed as the average confidence of all passed verifier results. Failed verifiers contribute zero confidence.

### Commit Lifecycle

Commits follow a six-state lifecycle:

```
PROPOSED → VERIFIED → COMMITTED → REVERTED
                    → REJECTED   → COMPENSATED
```

**State transitions:**
- `PROPOSED` → `VERIFIED`: All verifiers pass and constraints satisfied
- `PROPOSED` → `REJECTED`: Policy denial or verifier failure
- `VERIFIED` → `COMMITTED`: Commit executed
- `VERIFIED` → `REJECTED`: Post-verification rejection
- `COMMITTED` → `REVERTED`: Rollback executed
- `COMMITTED` → `COMPENSATED`: Compensation applied
- `REVERTED` → `COMPENSATED`: Compensation after revert
- `REJECTED` → `COMPENSATED`: Compensation after rejection

### Verifier Attestation

Each verifier run produces a signed attestation binding the result to an object reference and state hash:

```
VerifierAttestation {
    attestation_id: string
    verifier_id: string
    verifier_name: string
    object_ref: ai://<kind>/<id>
    state_hash: string (SHA-256 of state)
    passed: boolean
    confidence: float (0.0–1.0)
    evidence: dict
    signature: string (HMAC-SHA256)
}
```

Attestations are signed using HMAC-SHA256 over canonical JSON of all fields except `signature`. Verification requires the same secret key.

## Conformance Examples

### Example 1: Successful Commit with Proof

```python
# 1. Create proof
proof = create_proof("All tests passed for commit abc123")
proof.add_evidence(Evidence(description="Test suite passed", data={"tests": 42, "passed": 42}))
proof.add_witness(Witness(name="ci-bot", attestation="All green"))

# 2. Verify proof
proof.start_verification()
proof.add_verifier_result(VerifierResult(verifier_id="ai://verifier/test-runner", passed=True, confidence=0.95))
proof.mark_passed()

# 3. Create commit node
graph = CommitGraph()
node = graph.create_node(
    proposal_ref="ai://commit/proposal-abc",
    intent_id="intent-123",
    branch_id="branch-main",
    destination="/deploy/production",
    summary="Deploy version 2.1.0"
)

# 4. Verify and commit
graph.verify(node.commit_id, verifier_results={"test-runner": True})
graph.commit(node.commit_id, reason="All verifiers passed")
```

### Example 2: Rejected Commit with Rollback

```python
# 1. Create proof that fails
proof = create_proof("Security scan passed")
proof.start_verification()
proof.add_verifier_result(VerifierResult(verifier_id="ai://verifier/security-scan", passed=False, confidence=0.0))
proof.mark_failed()

# 2. Create commit node
node = graph.create_node(
    proposal_ref="ai://commit/proposal-def",
    intent_id="intent-456",
    branch_id="branch-feature",
    destination="/deploy/staging",
    summary="Deploy feature X"
)

# 3. Reject the commit
graph.reject(node.commit_id, reason="Security scan failed")

# 4. Create rollback plan
coordinator = RollbackCoordinator()
plan = coordinator.create_plan_for_policy_denial(
    proposal_id="proposal-def",
    reason="Security scan failed - rolling back"
)
coordinator.add_action(
    plan_id=plan.plan_id,
    compensation_type="revert_file",
    target_ref="ai://capsule/deploy-staging",
    params={"backup_path": "/backups/staging-pre-deploy"}
)
coordinator.execute_plan(plan.plan_id)
```

### Example 3: Human Approval Required

```python
# 1. Create high-risk proof requiring human review
proof = create_proof("Database migration is safe", metadata={"risk_level": "critical"})

# 2. Enqueue for human review
queue = ProofReviewQueue()
item = queue.enqueue(
    proof,
    priority=ReviewPriority.CRITICAL.value,
    assigned_reviewer="human-dba-001",
    reviewer_kind=ReviewerKind.HUMAN.value
)

# 3. Human reviews and approves
queue.approve(item.item_id, "human-dba-001", "Migration script verified", 
              reviewer_kind=ReviewerKind.HUMAN.value,
              evidence={"review_notes": "All constraints satisfied"})

# 4. Proceed with commit
proof.start_verification()
proof.mark_passed()
```

### Example 4: Adversarial Verifier Detection

```python
# 1. Create adversarial scenario
av = AdversarialVerifier()
scenario = av.create_lying_verifier_scenario(
    verifier_id="verifier-001",
    claim="commit is safe",
    expected_honest_outcome=False,  # Should fail
    adversarial_outcome=True,       # But lies and passes
)

# 2. Test with honest verifier
result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
assert result.passed is True  # Detected the lie

# 3. Test with adversarial verifier
result = av.run_test(scenario.scenario_id, AdversarialVerifier.adversarial_verifier_always_pass)
assert result.passed is False  # Did not detect the lie
```

### Example 5: Reproducible Shadow Run

```python
# 1. Create a reproducible shadow run
manager = ReproducibleShadowRunManager()
run = manager.create(
    branch_id="branch-feature",
    intent_id="intent-789",
    inputs=RunInputs(command=["pytest", "tests/"], timeout_seconds=120)
)

# 2. Execute the run
result = manager.execute(run.run_id)

# 3. Verify reproducibility
verification = manager.verify_reproducibility(run.run_id)
assert verification["inputs_match"] is True
assert verification["outputs_match"] is True
assert verification["combined_match"] is True
```

## Policy Simulation

Before executing a graph of intents, the PolicySimulator evaluates each node and edge against registered policy rules:

```python
simulator = PolicySimulator(policy_engine=engine, constraint_field=cf)

node = simulator.make_node(
    intent_id="intent-1",
    action_domain="command",
    action_type="execute",
    actor="agent-1",
    target="/bin/deploy",
    payload={"cost": 50.0, "capabilities": ["deploy", "rollback"]}
)

graph = simulator.make_graph(nodes=[node])
result = simulator.simulate(graph)

if not result.allowed:
    print(f"Simulation denied: {result.reason}")
    for nr in result.node_results:
        if not nr.allowed:
            print(f"  Node {nr.node_id}: {nr.reason}")
```

## Verifier Marketplace

Agents can request external verifier work through the VerifierMarketplace:

```python
marketplace = VerifierMarketplace()

# Requester creates a request
req = marketplace.create_request(
    requester_id="agent-a",
    verifier_type="command",
    description="Verify output correctness",
    max_price=100.0
)

# Provider creates an offer
offer = marketplace.create_offer(
    request_id=req.request_id,
    provider_id="agent-b",
    price=50.0
)

# Requester accepts the offer
contract = marketplace.accept_offer(offer.offer_id)

# Provider completes the work
marketplace.complete_contract(contract.contract_id, {"passed": True, "output": "All good"})
```

## Security Considerations

1. **Fail closed:** All verifiers and policies default to denial on error or unknown state
2. **Signature verification:** Attestations use HMAC-SHA256; tampering invalidates the signature
3. **State hashing:** All state snapshots are hashed with SHA-256; mismatches are detected
4. **Adversarial testing:** Verifiers themselves must be tested against adversarial scenarios
5. **Human approval:** High-risk proofs require explicit human approval before commit
6. **Rollback compensation:** Every commit should have a corresponding rollback plan

## Integration Points

| Module | Purpose | Key Integration |
|--------|---------|-----------------|
| `proof_model.py` | Proof lifecycle | State transitions, confidence |
| `commit_graph.py` | Commit lifecycle | 6-state model, transitions |
| `verifier_attestation.py` | Signed attestations | HMAC signing, state hashes |
| `reproducible_shadow_run.py` | Deterministic runs | Input/output hashing |
| `policy_simulation.py` | Pre-execution policy check | Graph evaluation |
| `verifier_marketplace.py` | External verifier work | Request/offer/contract |
| `rollback_compensation.py` | Rollback plans | Compensating actions |
| `proof_review_queue.py` | Human/agent review | Queue, approval, escalation |
| `adversarial_verifier.py` | Verifier honesty testing | Scenario-based testing |
