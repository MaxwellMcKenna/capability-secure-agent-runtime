id: DS-022
title: Constraint Field and commit policy

Implement an AI-native constraint field for intent/capsule/contract commits.

Modify ONLY:
- src/agent_environment_lab/ai_native/constraint_field.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_constraint_field.py

Use stdlib only.

Requirements:
- Dataclasses: ConstraintRule, ConstraintDecision, ConstraintContext.
- Rule types: max_cost, require_capability, require_verifier_passed, deny_risk_above, human_approval_required, metadata_equals.
- ConstraintField can add/remove/list rules, evaluate(context) -> list decisions, allowed(context) -> bool.
- SQLite-backed persistence for rules.
- No LLM calls.
- Tests cover each rule type, persistence, allowed true/false, malformed rule config denial.

Output full file blocks only, then === DONE ===
