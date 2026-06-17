# Self-Improvement Governance

## Overview

The Self-Improvement Governance module defines policies for what the system may change without human approval. It provides a governance layer that evaluates proposed changes against risk-based policies and records all decisions for later inspection, replay, or verification.

## Key Concepts

### Change Types

The system supports the following change types, each with a default risk level:

| Change Type | Default Risk Level | Default Approval Requirement |
|---|---|---|
| `instrument_variant` | low | none |
| `policy_change` | critical | human_approval |
| `memory_write` | low | none |
| `memory_delete` | high | human_review |
| `memory_redact` | medium | self_approved |
| `instrument_promotion` | medium | self_approved |
| `instrument_rollback` | medium | self_approved |
| `evolution_run` | low | none |
| `benchmark_run` | low | none |
| `sandbox_proposal` | low | none |

### Risk Levels

- **low**: Minimal impact, safe to auto-approve
- **medium**: Moderate impact, requires self-approval
- **high**: Significant impact, requires human review
- **critical**: System-wide impact, requires explicit human approval

### Approval Requirements

- **none**: No approval needed
- **self_approved**: System can approve itself
- **human_review**: Requires human review (allowed pending review)
- **human_approval**: Requires explicit human approval

### Never Auto-Approved Changes

The following change types are never allowed without human approval:
- `policy_change`

## Usage

### Basic Usage

```python
from agent_environment_lab.ai_native.self_improvement_governance import (
    SelfImprovementGovernance,
    ChangeType,
)

# Create governance instance
governance = SelfImprovementGovernance()

# Evaluate a proposed change
decision = governance.evaluate_change(
    change_type=ChangeType.INSTRUMENT_VARIANT.value,
    description="Optimize instrument for speed",
    proposed_by="agent_alpha",
    authority_ref="ai://principal/agent_alpha",
    payload={"instrument_id": "inst_001", "optimization": "speed"},
)

if decision.allowed:
    print(f"Change allowed: {decision.reason}")
else:
    print(f"Change denied: {decision.reason}")
```

### Quick Check

```python
# Quick check if a change can be made without human approval
if governance.can_change_without_approval(
    change_type=ChangeType.MEMORY_WRITE.value,
    proposed_by="agent_alpha",
    authority_ref="ai://principal/agent_alpha",
):
    # Safe to proceed
    pass
```

### Require Approval (Raise on Denial)

```python
try:
    decision = governance.require_change_approval(
        change_type=ChangeType.POLICY_CHANGE.value,
        description="Relax timeout policy",
        proposed_by="agent_alpha",
        authority_ref="ai://principal/agent_alpha",
    )
    # Change is allowed
except ChangeDeniedError as e:
    print(f"Change denied: {e.reason}")
```

### Custom Policies

```python
# Override default policy for a change type
governance.set_policy(
    change_type=ChangeType.MEMORY_WRITE.value,
    risk_level="medium",
    approval_requirement="self_approved",
    description="Memory writes require self-approval",
)
```

### Query Decisions

```python
# List all decisions for a specific change type
decisions = governance.list_decisions(
    change_type=ChangeType.INSTRUMENT_VARIANT.value,
    allowed=True,
)

# Count denied decisions
denied_count = governance.count_decisions(allowed=False)
```

### Inspection

```python
# Get a summary of the governance state
summary = governance.inspect()
print(f"Total policies: {summary['total_policies']}")
print(f"Total decisions: {summary['total_decisions']}")
```

## State Transitions

All governance decisions are recorded with explicit state transitions that later waves can inspect, replay, or verify:

1. **Proposal Created**: A change is proposed with type, description, and authority
2. **Policy Lookup**: The governance engine looks up the policy for the change type
3. **Risk Assessment**: The risk level determines the approval requirement
4. **Decision Recorded**: The decision (allowed/denied) is persisted with full metadata
5. **Enforcement**: The caller enforces the decision (e.g., by raising ChangeDeniedError)

## Testing

The module includes comprehensive tests covering:

- **Success**: Changes that are allowed by policy
- **Denial**: Changes that are denied by policy (e.g., policy changes, high-risk changes without approval)
- **Edge Cases**: Unknown change types, missing authority, custom policies
- **Serialization**: JSON round-trip for decisions
- **Persistence**: SQLite-backed storage of policies and decisions

## Security Boundaries

- **Fail Closed**: If no policy is defined for a change type, the change is denied
- **Authority Required**: All change evaluations require a non-empty authority_ref
- **Never Auto-Approved**: Certain change types (like policy changes) always require human approval
- **Audit Trail**: All decisions are recorded and queryable

