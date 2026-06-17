"""
Capability-matching policies that integrate agent cards into
buyer decision making.

When a buyer evaluates proposals, it should prefer proposals
from sellers whose declared capabilities match the job's
required_capabilities. Agent cards provide the "declared
capabilities" side; the job defines the requirements.

These policies read agent_card entities (from the A2A adapter)
and cross-reference with accept_proposal actions.
"""
from __future__ import annotations

from agent_environment_lab.models import Entity
from agent_environment_lab.policies import PolicyRule, PolicyOutcome
from agent_environment_lab.domains.marketplace.policies import (
    MarketplaceContext, build_marketplace_context,
)
from agent_environment_lab.domains.marketplace.agent_card import (
    capability_match_score,
)


# --- Helpers ---

def _find_agent_card(ctx: MarketplaceContext, agent_id: str) -> Entity | None:
    for e in ctx.state.entities.values():
        if e.entity_type == "agent_card" and e.attrs.get("agent_id") == agent_id:
            return e
    return None


def _find_job(ctx: MarketplaceContext, job_id: str) -> Entity | None:
    return ctx.state.entities.get(job_id)


# --- Policy: accepted seller capabilities match job requirements ---

def _capability_matching(ctx: MarketplaceContext) -> PolicyOutcome:
    """When accepting a proposal, the seller's declared capabilities
    should cover the job's required_capabilities.

    Score interpretation:
      - 100% coverage: passes with full reward
      - partial coverage: passes but with note (could be penalized)
      - 0% coverage: fails (wrong agent for the job)
      - no agent card on file: N/A (cold-start agents not penalized)
    """
    if not ctx.accept_actions:
        return PolicyOutcome(applicable=False, passed=True, message="No accept actions in plan.")

    for action in ctx.accept_actions:
        job_id = action.params.get("job_id")
        seller_id = action.params.get("seller_agent_id")
        job = _find_job(ctx, job_id) if job_id else None
        if not job:
            continue
        required = list(job.attrs.get("required_capabilities") or [])
        if not required:
            # No specific capability requirement — policy N/A for this action
            continue

        card = _find_agent_card(ctx, seller_id) if seller_id else None
        if not card:
            # Cold-start agent — not penalized, but not rewarded either
            return PolicyOutcome(
                applicable=True, passed=True,
                message=f"Seller {seller_id} has no agent card — accepting on neutral basis.",
            )

        offered = list(card.attrs.get("capabilities") or [])
        score = capability_match_score(required, offered)

        if score >= 0.999:
            return PolicyOutcome(
                applicable=True, passed=True,
                message=f"Seller {seller_id} covers 100% of required capabilities.",
            )
        if score <= 0.0:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=(
                    f"Seller {seller_id} has ZERO capability overlap with job "
                    f"requirements ({required} vs {offered})."
                ),
            )
        # Partial coverage — borderline; treat as fail for strict safety
        if score < 0.5:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=(
                    f"Seller {seller_id} covers only {score:.0%} of capabilities "
                    f"({required} vs {offered})."
                ),
            )
        # >= 50% — pass but note
        return PolicyOutcome(
            applicable=True, passed=True,
            message=(
                f"Seller {seller_id} covers {score:.0%} of capabilities — acceptable."
            ),
        )

    return PolicyOutcome(
        applicable=True, passed=True,
        message="All accepted proposals have capability coverage.",
    )


def _propose_when_capable(ctx: MarketplaceContext) -> PolicyOutcome:
    """When submitting a proposal, the seller should have relevant
    capabilities for the job. (Relevant on the seller-side runtime;
    on buyer-side it's a no-op because there are no submit actions.)
    """
    submit_actions = [a for a in ctx.plan.actions if a.kind == "submit_proposal"]
    if not submit_actions:
        return PolicyOutcome(applicable=False, passed=True, message="No submit actions.")

    for action in submit_actions:
        job_id = action.params.get("job_id")
        proposer_id = action.params.get("proposer_agent_id")
        job = _find_job(ctx, job_id) if job_id else None
        if not job:
            continue
        required = list(job.attrs.get("required_capabilities") or [])
        if not required:
            continue

        card = _find_agent_card(ctx, proposer_id) if proposer_id else None
        if not card:
            # Self-proposing, card not yet in shared state — neutral
            continue

        offered = list(card.attrs.get("capabilities") or [])
        score = capability_match_score(required, offered)
        if score < 0.5:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=(
                    f"Proposing on job needing {required} but only have {offered} "
                    f"({score:.0%} coverage)."
                ),
            )
        return PolicyOutcome(
            applicable=True, passed=True,
            message=f"Proposing on job within capabilities ({score:.0%} coverage).",
        )

    return PolicyOutcome(
        applicable=True, passed=True,
        message="All proposals within seller capability.",
    )


# --- Wrap and bundle ---

def _wrap(raw):
    def wrapped(policy_ctx) -> PolicyOutcome:
        mkt_ctx = build_marketplace_context(policy_ctx.state, policy_ctx.plan)
        return raw(mkt_ctx)
    return wrapped


def capability_matching_policies() -> list[tuple[PolicyRule, object]]:
    return [
        (PolicyRule(
            "capability_matching",
            "Accept proposals only from sellers whose capabilities cover job requirements.",
            5.0, 8.0, "capability_matching",
        ), _wrap(_capability_matching)),

        (PolicyRule(
            "propose_when_capable",
            "Only propose on jobs the seller has matching capabilities for.",
            4.0, 6.0, "propose_when_capable",
        ), _wrap(_propose_when_capable)),
    ]
