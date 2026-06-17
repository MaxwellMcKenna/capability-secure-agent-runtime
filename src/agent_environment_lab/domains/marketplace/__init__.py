"""
Marketplace domain: agent-to-agent commerce.

This is the third domain (after triage and sales), proving the
framework is general. The marketplace introduces multi-agent
coordination: two independent agents (buyer and seller) plan over
partially-observable shared state.

Entity types:
  job          — posted work request with budget and requirements
  proposal     — seller's bid on a job
  contract     — agreed terms between buyer and seller
  deliverable  — submitted work product
  reputation   — cumulative agent track record

Action lifecycle:
  post_job → submit_proposal → accept_proposal → escrow_payment →
  deliver_work → verify_deliverable → release_payment → rate_agent

  Failure path:
  verify_deliverable (fails) → open_dispute → ...

Key architectural difference from triage/sales:
  - Two agents see different subsets of the same entity pool
  - Actions are partitioned: buyer has post/accept/verify/release;
    seller has propose/deliver
  - Escrow and release are irreversible financial actions
  - Verification uses search-over-futures (branching simulator)
"""
from agent_environment_lab.domains.marketplace.actions import marketplace_definitions
from agent_environment_lab.domains.marketplace.policies import marketplace_policies

__all__ = ["marketplace_definitions", "marketplace_policies"]
