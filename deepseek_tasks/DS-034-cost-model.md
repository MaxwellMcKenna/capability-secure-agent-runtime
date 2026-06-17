id: DS-034
title: Capability cost model

Implement cost/risk estimation for affordances, instruments, and routes.

Modify ONLY:
- src/agent_environment_lab/ai_native/cost_model.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_cost_model.py

Use stdlib only.

Requirements:
- Dataclasses: CostEstimate, RiskEstimate.
- CostModel.estimate_compute(seconds, cpu_units), estimate_model(tokens_in,tokens_out,rate), estimate_instrument(manifest), combine.
- Risk uses fields: reversibility, external_side_effects, money_at_risk, sensitive_data.
- Tests: deterministic estimates, combine, risk low/medium/high.

Output full file blocks only, then === DONE ===
