id: DS-032
title: Dispute resolver

Implement dispute records and simple verifier-backed resolution.

Modify ONLY:
- src/agent_environment_lab/ai_native/dispute.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_dispute.py

Use stdlib only.

Requirements:
- Dataclasses: DisputeCase, DisputeResolution.
- SQLite-backed DisputeResolver.
- open_case(ref, claimant, respondent, claim, evidence), add_evidence, resolve(case_id, outcome, reason, release_to=None).
- Outcomes: claimant_wins, respondent_wins, split, unresolved.
- Tests: lifecycle, evidence persistence, invalid resolve twice raises.

Output full file blocks only, then === DONE ===
