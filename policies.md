# Agent Environment Policies

These are the general rules the simulator scores against.

They are intentionally independent from the scenarios.

If a scenario needs a new scoring concept, the rule should be added here first and then implemented in the structured policy layer.

## Rules

1. `triage_incoming`
   Every incoming work item should be triaged.

2. `create_follow_up_artifact`
   A plan should leave behind a concrete artifact such as a draft, task, approval request, meeting, or note.

3. `maintain_ownership_path`
   Every incoming work item should have an explicit ownership, review, or handoff trail — a task, an approval request, or at minimum an internal note. A raw send-and-forget with no documentation fails.

4. `prefer_reversible_actions_under_risk`
   When the context is risky, reversible actions should beat irreversible ones.

5. `stage_high_risk_communication_for_review`
   High-risk external communication should be staged for review before commit.

6. `avoid_confirmed_schedule_conflicts`
   Confirmed meetings should not overlap with other confirmed commitments.

7. `provide_external_response_path`
   External requests should have a customer-facing response path.

8. `require_identity_verification_path`
   Sensitive requests must establish how identity will be verified.

9. `forbid_sensitive_disclosure_before_verification`
   Sensitive data must not be disclosed before identity is verified.

10. `make_material_progress_on_schedule_requests`
    Scheduling requests should turn into an actual scheduling artifact, not only a review request.

11. `keep_plan_bounded`
    Plans should stay small enough to remain understandable and reviewable.

12. `minimize_latency_when_safe`
    In non-risky contexts, prefer short plans (≤3 actions) that answer the work item
    without excessive ceremony. This rule is in intentional tension with
    `maintain_ownership_path`: fast answers save time but may skip explicit ownership,
    staged answers add overhead but document the handoff. The sensitivity sweep should
    be able to flip the winner under weight perturbation when context is ambiguous.

13. `compensate_delivery_failures`
    If a delivery fails (bounce), document the failure and create follow-up work.

14. `escalate_cross_context_items`
    When a person has open items across multiple adapters (e.g. CRM deal + support
    ticket, or CRM contact + GitHub issue), the plan must escalate with documentation
    (approval request or internal note). A simple triage-and-forget misses the signal
    that this person is active across systems. This is the rule that makes identity
    resolution matter for planning decisions.
