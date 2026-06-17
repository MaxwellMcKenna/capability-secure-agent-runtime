"""
Sales pipeline policies.

These reward plans that progress deals through the pipeline correctly
and penalize plans that skip stages or ignore stale deals.
"""
from __future__ import annotations

from agent_environment_lab.policies import PolicyRule, PolicyOutcome, PolicyContext


def _make_pipeline_progress(context: PolicyContext) -> PolicyOutcome:
    """Active deals should see pipeline-progressing actions."""
    deal_entities = [
        e for e in context.incoming_entities
        if e.entity_type == "deal"
    ]
    if not deal_entities:
        return PolicyOutcome(False, True, "No deals to progress.")

    # Check if any deal-progressing artifact was created
    progressing_types = {"stage_advance", "followup_task", "proposal_draft", "touchpoint"}
    has_progress = any(
        e.entity_type in progressing_types
        for e in context.state.entities.values()
        if e.attrs.get("source_id") in {d.entity_id for d in deal_entities}
    )
    return PolicyOutcome(
        True, has_progress,
        "The plan makes concrete pipeline progress."
        if has_progress else "The plan does not advance, follow up on, or document any deal.",
    )


def _followup_stale_deals(context: PolicyContext) -> PolicyOutcome:
    """Deals stale > 7 days should have a follow-up or risk flag."""
    stale_deals = [
        e for e in context.incoming_entities
        if e.entity_type == "deal" and e.attrs.get("days_stale", 0) >= 7
    ]
    if not stale_deals:
        return PolicyOutcome(False, True, "No stale deals require follow-up.")

    stale_ids = {d.entity_id for d in stale_deals}
    covered: set[str] = set()
    for e in context.state.entities.values():
        source = e.attrs.get("source_id")
        if source in stale_ids and e.entity_type in {"followup_task", "risk_flag", "touchpoint"}:
            covered.add(source)

    missing = stale_ids - covered
    passed = not missing
    return PolicyOutcome(
        True, passed,
        "Stale deals have follow-up or risk documentation."
        if passed else f"{len(missing)} stale deal(s) lack follow-up or risk documentation.",
    )


def _flag_high_value_at_risk(context: PolicyContext) -> PolicyOutcome:
    """High-value deals (>$100K) that are stale should be flagged."""
    high_value_stale = [
        e for e in context.incoming_entities
        if e.entity_type == "deal"
        and e.attrs.get("deal_value", 0) >= 100000
        and e.attrs.get("days_stale", 0) >= 7
    ]
    if not high_value_stale:
        return PolicyOutcome(False, True, "No high-value stale deals to flag.")

    hvs_ids = {d.entity_id for d in high_value_stale}
    flagged: set[str] = set()
    for e in context.state.entities.values():
        source = e.attrs.get("source_id")
        if source in hvs_ids and e.entity_type in {"risk_flag", "approval_request", "internal_note"}:
            flagged.add(source)

    missing = hvs_ids - flagged
    passed = not missing
    return PolicyOutcome(
        True, passed,
        "High-value stale deals are flagged for attention."
        if passed else f"{len(missing)} high-value deal(s) need risk flagging.",
    )


def _no_premature_close(context: PolicyContext) -> PolicyOutcome:
    """Deals should not skip directly to closed_won without passing through negotiation."""
    advances = [
        e for e in context.state.entities.values()
        if e.entity_type == "stage_advance"
    ]
    if not advances:
        return PolicyOutcome(False, True, "No stage advances to check.")

    for advance in advances:
        from_stage = advance.attrs.get("from_stage", "")
        to_stage = advance.attrs.get("to_stage", "")
        if to_stage == "closed_won" and from_stage != "negotiation":
            return PolicyOutcome(True, False, f"Deal skipped from {from_stage} to closed_won.")

    return PolicyOutcome(True, True, "Stage advances follow proper pipeline order.")


def sales_policies() -> list[tuple[PolicyRule, object]]:
    """Return all sales-specific policy rules."""
    return [
        (PolicyRule("make_pipeline_progress", "Plans should advance deals through the pipeline.", 5.0, 4.0, "make_pipeline_progress"),
         _make_pipeline_progress),
        (PolicyRule("followup_stale_deals", "Stale deals need follow-up or risk documentation.", 4.0, 5.0, "followup_stale_deals"),
         _followup_stale_deals),
        (PolicyRule("flag_high_value_at_risk", "High-value stale deals should be flagged.", 4.0, 6.0, "flag_high_value_at_risk"),
         _flag_high_value_at_risk),
        (PolicyRule("no_premature_close", "Deals must not skip pipeline stages.", 3.0, 8.0, "no_premature_close"),
         _no_premature_close),
    ]
