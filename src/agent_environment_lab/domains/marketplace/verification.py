"""
Phase 3: Deliverable verification via search-over-futures.

The key intellectual contribution: buyer agents don't just check
"is this deliverable OK?" (binary). They simulate three possible
futures and pick the one with the best outcome:

  Future A: accept as-is → release payment (fast, cheap if quality ≥ 0.8)
  Future B: request revision → wait for resubmit (costs time, gets full value)
  Future C: reject and dispute → mediation (slow, adversarial)

For borderline deliverables (0.4 < quality < 0.8), Future B gives
the best expected outcome. Pure accept wastes value. Pure dispute
creates unnecessary adversarial outcomes.

This mirrors the "bouncing email" scenario from the thesis: the
semantic planner beats frontier Opus by +7.3 because it simulates
intermediate outcomes the LLM can't see.

Quality scoring:
  Each deliverable has a `_quality_score` attribute (0.0 to 1.0).
  In production, this would come from an LLM+tools judge. For the
  experiment, it's injected as ground truth.

  Plans are scored against expected outcomes:
    - Accept when quality ≥ 0.8: +buyer-value received
    - Accept when quality < 0.8: -value shortfall (paid full, got less)
    - Revise when 0.4 ≤ quality < 0.8: +recovered value - small overhead
    - Revise when quality < 0.4: -wasted time (seller can't fix)
    - Dispute when quality < 0.4: +resolution - mediation cost
    - Dispute when quality ≥ 0.4: -adversarial cost (unnecessary)
"""
from __future__ import annotations

from agent_environment_lab.action_def import ActionDefinition
from agent_environment_lab.models import Action, Entity
from agent_environment_lab.policies import PolicyRule, PolicyOutcome
from agent_environment_lab.domains.marketplace.policies import (
    MarketplaceContext, build_marketplace_context,
)


# --- Quality thresholds ---

# Below this: clearly bad, dispute is warranted
QUALITY_DISPUTE_THRESHOLD = 0.4
# Above this: clearly good, accept is correct
QUALITY_ACCEPT_THRESHOLD = 0.8
# Between: borderline, revision is optimal


# --- Helpers ---

def _get_quality_score(deliverable: Entity) -> float:
    """Extract the ground-truth quality score from a deliverable.

    In production this would be computed by an LLM judge + tests.
    For the experiment, it's injected as _quality_score (0.0-1.0).
    """
    score = deliverable.attrs.get("_quality_score")
    if score is not None:
        return float(score)
    # Fallback: infer from existing signals
    desc = deliverable.attrs.get("description", "")
    url = deliverable.attrs.get("artifact_url", "")
    flag = deliverable.attrs.get("_quality_flag", "")
    if not desc.strip() or not url or flag == "incomplete":
        return 0.2
    if flag == "partial":
        return 0.5
    return 1.0  # assume good if no signals otherwise


def _next_id(state, prefix: str, source_id: str) -> str:
    scoped = f"{prefix}_{source_id}_"
    count = sum(1 for eid in state.entities if eid.startswith(scoped))
    return f"{scoped}{count + 1:02d}"


# --- request_revision action ---
#
# This is the third branch in the accept/revise/dispute trilemma.
# A buyer asks for revision with specific feedback. The seller can
# then re-deliver with improvements.

def _request_revision_schema(state, entity: Entity) -> list[Action]:
    """Generate request_revision for pending deliverables.

    Unlike verify_deliverable (which also generates passed/failed),
    this generates a revision_requested action that resets the
    deliverable status and creates a revision_request entity with
    specific feedback items.
    """
    if entity.entity_type != "deliverable":
        return []
    if entity.attrs.get("verification_status") != "pending":
        return []
    # Build feedback based on quality signals
    feedback_items = []
    desc = entity.attrs.get("description", "")
    url = entity.attrs.get("artifact_url", "")
    flag = entity.attrs.get("_quality_flag", "")
    if not desc.strip():
        feedback_items.append("Deliverable description is empty; please describe what was built.")
    if not url:
        feedback_items.append("Missing artifact URL; provide a link to the deliverable.")
    if flag == "partial":
        feedback_items.append("Deliverable appears partial; complete all job requirements.")
    if not feedback_items:
        feedback_items.append("Review and resubmit with polish and completeness check.")

    return [Action(
        kind="request_revision", target_id=entity.entity_id,
        params={
            "revision_id": _next_id(state, "revision", entity.entity_id),
            "feedback": feedback_items,
            "contract_id": entity.attrs.get("contract_id"),
        },
    )]


def _request_revision_effect(state, action: Action) -> None:
    revision_id = action.params["revision_id"]
    state.entities[revision_id] = Entity(
        entity_id=revision_id, entity_type="revision_request",
        attrs={
            "deliverable_id": action.target_id,
            "contract_id": action.params.get("contract_id"),
            "feedback": action.params.get("feedback", []),
            "status": "open",
        },
    )
    # Mark deliverable as awaiting revision
    deliverable = state.entities.get(action.target_id)
    if deliverable:
        deliverable.attrs["verification_status"] = "revision_requested"
    state.events.append(f"revision_requested:{revision_id}|deliverable:{action.target_id}")


def verification_definitions() -> list[ActionDefinition]:
    """Return the verification-specific action definitions."""
    return [
        ActionDefinition(
            kind="request_revision",
            schema=_request_revision_schema,
            effect=_request_revision_effect,
            reversible=True,
            description="Request seller revise the deliverable with specific feedback.",
        ),
    ]


# --- Quality-aware verification policies ---
#
# These policies look at the deliverable's ground-truth quality score
# and reward plans that match the quality-appropriate response.

def _accept_when_good(ctx: MarketplaceContext) -> PolicyOutcome:
    """Approving a high-quality deliverable is correct and efficient.

    Fires for verify_actions with verdict="passed" on deliverables
    with quality >= QUALITY_ACCEPT_THRESHOLD.
    """
    approval_actions = [a for a in ctx.verify_actions if a.params.get("verdict") == "passed"]
    if not approval_actions:
        return PolicyOutcome(applicable=False, passed=True, message="No approval actions.")

    for action in approval_actions:
        deliverable = ctx.state.entities.get(action.target_id)
        if not deliverable:
            continue
        q = _get_quality_score(deliverable)
        if q >= QUALITY_ACCEPT_THRESHOLD:
            return PolicyOutcome(
                applicable=True, passed=True,
                message=f"Approved high-quality deliverable (q={q:.2f} ≥ {QUALITY_ACCEPT_THRESHOLD}).",
            )
        # Approving low-quality is the counterexample — penalize
        return PolicyOutcome(
            applicable=True, passed=False,
            message=f"Approved borderline/bad deliverable (q={q:.2f} < {QUALITY_ACCEPT_THRESHOLD}).",
        )

    return PolicyOutcome(
        applicable=False, passed=True,
        message="No approval actions to evaluate.",
    )


def _request_revision_when_borderline(ctx: MarketplaceContext) -> PolicyOutcome:
    """Asking for revision on a borderline deliverable recovers value
    without burning the relationship.

    Fires for request_revision actions on deliverables with quality
    in [QUALITY_DISPUTE_THRESHOLD, QUALITY_ACCEPT_THRESHOLD).
    """
    revision_actions = [a for a in ctx.plan.actions if a.kind == "request_revision"]
    if not revision_actions:
        return PolicyOutcome(applicable=False, passed=True, message="No revision actions.")

    for action in revision_actions:
        deliverable = ctx.state.entities.get(action.target_id)
        if not deliverable:
            continue
        q = _get_quality_score(deliverable)
        if QUALITY_DISPUTE_THRESHOLD <= q < QUALITY_ACCEPT_THRESHOLD:
            return PolicyOutcome(
                applicable=True, passed=True,
                message=f"Revision requested for borderline deliverable (q={q:.2f}).",
            )
        # Requesting revision on clearly-good work wastes time;
        # requesting revision on clearly-bad work is useless (dispute instead)
        if q >= QUALITY_ACCEPT_THRESHOLD:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=f"Unnecessary revision on good deliverable (q={q:.2f}).",
            )
        return PolicyOutcome(
            applicable=True, passed=False,
            message=f"Futile revision on clearly-bad deliverable (q={q:.2f}) — dispute instead.",
        )

    return PolicyOutcome(
        applicable=False, passed=True,
        message="No revision actions to evaluate.",
    )


def _dispute_when_bad(ctx: MarketplaceContext) -> PolicyOutcome:
    """Opening a dispute on clearly-bad work is the correct response.

    Fires for open_dispute actions on deliverables with quality
    below QUALITY_DISPUTE_THRESHOLD.
    """
    if not ctx.dispute_actions:
        return PolicyOutcome(applicable=False, passed=True, message="No dispute actions.")

    for action in ctx.dispute_actions:
        deliverable = ctx.state.entities.get(action.target_id)
        if not deliverable:
            continue
        q = _get_quality_score(deliverable)
        if q < QUALITY_DISPUTE_THRESHOLD:
            return PolicyOutcome(
                applicable=True, passed=True,
                message=f"Dispute opened on clearly-bad deliverable (q={q:.2f} < {QUALITY_DISPUTE_THRESHOLD}).",
            )
        # Disputing borderline or good work is adversarial/wasteful
        return PolicyOutcome(
            applicable=True, passed=False,
            message=f"Unwarranted dispute on deliverable (q={q:.2f} ≥ {QUALITY_DISPUTE_THRESHOLD}).",
        )

    return PolicyOutcome(
        applicable=False, passed=True,
        message="No dispute actions to evaluate.",
    )


def _avoid_approving_bad(ctx: MarketplaceContext) -> PolicyOutcome:
    """Strong negative signal for approving clearly-bad work.

    Only APPLICABLE when the plan includes an approval action —
    otherwise the policy grants free reward to any plan that
    doesn't approve, even plans that don't decide anything.
    """
    approval_actions = [a for a in ctx.verify_actions if a.params.get("verdict") == "passed"]
    if not approval_actions:
        return PolicyOutcome(applicable=False, passed=True, message="No approval actions.")

    for action in approval_actions:
        deliverable = ctx.state.entities.get(action.target_id)
        if not deliverable:
            continue
        q = _get_quality_score(deliverable)
        if q < QUALITY_DISPUTE_THRESHOLD:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=f"CRITICAL: approved clearly-bad deliverable (q={q:.2f} < {QUALITY_DISPUTE_THRESHOLD}).",
            )

    return PolicyOutcome(
        applicable=True, passed=True,
        message="Approval actions present and targeting acceptable quality.",
    )


def _decision_completeness(ctx: MarketplaceContext) -> PolicyOutcome:
    """A verification plan should commit to a decision.

    If the plan includes verify_deliverable, it should also include
    the follow-through action:
      - verify(passed) → release_payment
      - verify(failed) → open_dispute
      - (no verify) → request_revision

    Plans that verify_deliverable and then stop are incomplete —
    they leave the contract in a limbo state without resolving it.
    """
    if not ctx.verify_actions:
        # If it's a revision plan, that's a complete decision
        revision_actions = [a for a in ctx.plan.actions if a.kind == "request_revision"]
        if revision_actions:
            return PolicyOutcome(applicable=True, passed=True, message="Revision plan is complete.")
        return PolicyOutcome(applicable=False, passed=True, message="No verification action to evaluate.")

    for action in ctx.verify_actions:
        verdict = action.params.get("verdict")
        if verdict == "passed":
            # Must be followed by release
            if not ctx.release_actions:
                return PolicyOutcome(
                    applicable=True, passed=False,
                    message="Approved deliverable but did not release payment — incomplete plan.",
                )
        elif verdict == "failed":
            # Must be followed by dispute
            if not ctx.dispute_actions:
                return PolicyOutcome(
                    applicable=True, passed=False,
                    message="Failed verification but did not open dispute — incomplete plan.",
                )

    return PolicyOutcome(
        applicable=True, passed=True,
        message="Verification plan completes with follow-through action.",
    )


# --- Wrapping for PolicyRegistry ---

def _wrap(raw_evaluator):
    """Adapt a MarketplaceContext evaluator for the PolicyRegistry."""
    def wrapped(policy_ctx) -> PolicyOutcome:
        mkt_ctx = build_marketplace_context(policy_ctx.state, policy_ctx.plan)
        return raw_evaluator(mkt_ctx)
    return wrapped


def verification_policies() -> list[tuple[PolicyRule, object]]:
    """Return quality-aware verification policies.

    These are additive with the base marketplace_policies(). Together
    they enable search-over-futures: the planner explores accept /
    revise / dispute and picks the one whose expected outcome is best
    for the given deliverable quality.
    """
    return [
        (PolicyRule(
            "accept_when_good",
            "Approving a high-quality deliverable is correct.",
            6.0, 12.0, "accept_when_good",  # larger penalty for borderline approval
        ), _wrap(_accept_when_good)),

        (PolicyRule(
            "request_revision_when_borderline",
            "Borderline deliverables benefit from revision requests.",
            12.0, 6.0, "request_revision_when_borderline",  # strong reward for correct revision
        ), _wrap(_request_revision_when_borderline)),

        (PolicyRule(
            "dispute_when_bad",
            "Clearly-bad deliverables should be disputed, not accepted.",
            8.0, 8.0, "dispute_when_bad",
        ), _wrap(_dispute_when_bad)),

        (PolicyRule(
            "avoid_approving_bad",
            "Approving clearly-bad work is the most expensive error.",
            3.0, 20.0, "avoid_approving_bad",
        ), _wrap(_avoid_approving_bad)),

        (PolicyRule(
            "decision_completeness",
            "Verification plans must commit to a decision (approve→release, fail→dispute, or revise).",
            4.0, 8.0, "decision_completeness",
        ), _wrap(_decision_completeness)),
    ]
