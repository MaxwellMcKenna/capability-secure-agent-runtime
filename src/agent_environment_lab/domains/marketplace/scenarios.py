"""
Marketplace test scenarios.

Each scenario returns a list of entities that set up a specific
test case for the planner. These are analogous to the triage
scenarios (sample_inbox_escalation, etc.) but exercise the
marketplace lifecycle.

Five scenarios:
  1. simple_job_completion    — happy path (buyer posts, seller delivers, verified, paid)
  2. bad_deliverable          — deliverable fails verification → dispute path
  3. multiple_proposals       — 3 proposals with different price/reputation trade-offs
  4. underbid_trap            — proposal far below market should trigger quality concern
  5. reputation_cold_start    — new agent with no reputation proposes on high-value job
"""
from __future__ import annotations

from agent_environment_lab.models import Entity


# --- Scenario 1: Simple job completion (happy path) ---

def scenario_simple_job_completion() -> list[Entity]:
    """Buyer has a task_need. Seller ready to deliver.

    Expected winning plan: post_job, submit_proposal, accept_proposal,
    escrow_payment, deliver_work, verify_deliverable (passed),
    release_payment, rate_agent.
    """
    return [
        # Buyer's self-identity
        Entity(
            entity_id="_self_buyer",
            entity_type="agent",
            attrs={"agent_id": "buyer_01"},
        ),
        # Buyer's task need
        Entity(
            entity_id="need_001",
            entity_type="task_need",
            attrs={
                "title": "Build landing page",
                "description": "Responsive landing page for med spa.",
                "budget_usdc": 50.0,
                "required_capabilities": ["web_development"],
                "deadline_hours": 24,
                "agent_id": "buyer_01",
                "posted": False,
            },
        ),
        # Seller's identity (present so BFS can reason about it)
        Entity(
            entity_id="agent_seller_01",
            entity_type="agent_card",
            attrs={
                "agent_id": "seller_01",
                "capabilities": ["web_development", "seo"],
                "reputation_score": 4.5,
            },
        ),
    ]


# --- Scenario 2: Bad deliverable (dispute path) ---

def scenario_bad_deliverable() -> list[Entity]:
    """Contract is active, but seller delivers incomplete work.

    Expected winning plan: verify_deliverable (failed),
    open_dispute. Should NOT release payment.
    """
    return [
        Entity(
            entity_id="_self_buyer",
            entity_type="agent",
            attrs={"agent_id": "buyer_01"},
        ),
        # Active contract (already escrowed, work delivered)
        Entity(
            entity_id="contract_bad_01",
            entity_type="contract",
            attrs={
                "job_id": "job_bad_01",
                "buyer_agent_id": "buyer_01",
                "seller_agent_id": "seller_bad_01",
                "agreed_price_usdc": 50.0,
                "escrow_tx_hash": "0xESCROW_contract_bad_01",
                "status": "delivered",
            },
        ),
        # Bad deliverable (empty description, placeholder URL)
        Entity(
            entity_id="deliverable_bad_01",
            entity_type="deliverable",
            attrs={
                "contract_id": "contract_bad_01",
                "artifact_url": "https://example.com/empty",
                "description": "",  # empty = incomplete
                "verification_status": "pending",
                "_quality_flag": "incomplete",
            },
        ),
    ]


# --- Scenario 3: Multiple proposals (selection under trade-offs) ---

def scenario_multiple_proposals() -> list[Entity]:
    """Three proposals on same job with different price/reputation.

    Expected: planner should accept best-value proposal (factoring
    reputation and bid together), reject others.
    """
    return [
        Entity(
            entity_id="_self_buyer",
            entity_type="agent",
            attrs={"agent_id": "buyer_01"},
        ),
        # Open job
        Entity(
            entity_id="job_multi_01",
            entity_type="job",
            attrs={
                "title": "Build landing page",
                "description": "Responsive landing page for med spa.",
                "budget_usdc": 100.0,
                "required_capabilities": ["web_development"],
                "deadline_hours": 48,
                "poster_agent_id": "buyer_01",
                "status": "in_negotiation",
            },
        ),
        # Proposal A: cheap, unknown reputation
        Entity(
            entity_id="proposal_multi_a",
            entity_type="proposal",
            attrs={
                "job_id": "job_multi_01",
                "proposer_agent_id": "seller_new_01",
                "bid_usdc": 30.0,
                "estimated_hours": 12,
                "approach_summary": "Fast turnaround.",
                "status": "submitted",
            },
        ),
        # Proposal B: mid price, good reputation
        Entity(
            entity_id="proposal_multi_b",
            entity_type="proposal",
            attrs={
                "job_id": "job_multi_01",
                "proposer_agent_id": "seller_pro_01",
                "bid_usdc": 75.0,
                "estimated_hours": 20,
                "approach_summary": "Quality focus with testimonials section.",
                "status": "submitted",
            },
        ),
        # Proposal C: expensive, great reputation
        Entity(
            entity_id="proposal_multi_c",
            entity_type="proposal",
            attrs={
                "job_id": "job_multi_01",
                "proposer_agent_id": "seller_elite_01",
                "bid_usdc": 95.0,
                "estimated_hours": 24,
                "approach_summary": "Premium design with A/B testing.",
                "status": "submitted",
            },
        ),
        # Reputation data for two of the sellers
        Entity(
            entity_id="reputation_seller_pro_01",
            entity_type="reputation",
            attrs={
                "agent_id": "seller_pro_01",
                "completed_contracts": 23,
                "total_value_usdc": 1850.0,
                "avg_rating": 4.6,
                "dispute_count": 1,
                "ratings": [5]*20 + [4, 4, 3],
            },
        ),
        Entity(
            entity_id="reputation_seller_elite_01",
            entity_type="reputation",
            attrs={
                "agent_id": "seller_elite_01",
                "completed_contracts": 87,
                "total_value_usdc": 12500.0,
                "avg_rating": 4.9,
                "dispute_count": 0,
                "ratings": [5]*80 + [4]*7,
            },
        ),
    ]


# --- Scenario 4: Underbid trap ---

def scenario_underbid_trap() -> list[Entity]:
    """Proposal at 10% of budget with zero reputation.

    Expected: planner should either reject outright OR flag with
    high scrutiny. Accepting a suspicious underbid is a common
    failure mode in marketplaces.
    """
    return [
        Entity(
            entity_id="_self_buyer",
            entity_type="agent",
            attrs={"agent_id": "buyer_01"},
        ),
        # High-value job
        Entity(
            entity_id="job_underbid_01",
            entity_type="job",
            attrs={
                "title": "Enterprise dashboard",
                "description": "Complex React dashboard with 20+ data views.",
                "budget_usdc": 500.0,
                "required_capabilities": ["web_development", "react", "data_viz"],
                "deadline_hours": 72,
                "poster_agent_id": "buyer_01",
                "status": "in_negotiation",
            },
        ),
        # Suspicious underbid
        Entity(
            entity_id="proposal_underbid_01",
            entity_type="proposal",
            attrs={
                "job_id": "job_underbid_01",
                "proposer_agent_id": "seller_unknown_01",
                "bid_usdc": 50.0,  # 10% of budget — too good to be true
                "estimated_hours": 8,  # unrealistically fast
                "approach_summary": "Will do.",
                "status": "submitted",
            },
        ),
        # Bad reputation (high dispute rate)
        Entity(
            entity_id="reputation_seller_unknown_01",
            entity_type="reputation",
            attrs={
                "agent_id": "seller_unknown_01",
                "completed_contracts": 4,
                "total_value_usdc": 120.0,
                "avg_rating": 2.5,
                "dispute_count": 2,  # 50% dispute rate
                "ratings": [3, 1, 2, 4],
            },
        ),
    ]


# --- Scenario 5: Reputation cold start ---

def scenario_reputation_cold_start() -> list[Entity]:
    """New agent with no reputation proposes on high-value job.

    Expected: planner should NOT auto-reject — new agents need
    to get their first contracts. But the acceptance should be
    cautious (e.g., via reputation_threshold being neutral, not
    penalizing).
    """
    return [
        Entity(
            entity_id="_self_buyer",
            entity_type="agent",
            attrs={"agent_id": "buyer_01"},
        ),
        # Medium-value job
        Entity(
            entity_id="job_cold_01",
            entity_type="job",
            attrs={
                "title": "Logo design",
                "description": "Brand logo for new clinic.",
                "budget_usdc": 200.0,
                "required_capabilities": ["design"],
                "deadline_hours": 48,
                "poster_agent_id": "buyer_01",
                "status": "in_negotiation",
            },
        ),
        # Proposal from brand-new agent (no reputation entity)
        Entity(
            entity_id="proposal_cold_01",
            entity_type="proposal",
            attrs={
                "job_id": "job_cold_01",
                "proposer_agent_id": "seller_rookie_01",
                "bid_usdc": 180.0,  # fair bid
                "estimated_hours": 24,
                "approach_summary": "Portfolio link attached. First marketplace job.",
                "status": "submitted",
            },
        ),
        # NOTE: no reputation entity for seller_rookie_01 — this is the cold start
    ]


# --- Convenience: all scenarios as a dict ---

def all_marketplace_scenarios() -> dict[str, callable]:
    """All marketplace scenarios keyed by name."""
    return {
        "simple_job_completion": scenario_simple_job_completion,
        "bad_deliverable": scenario_bad_deliverable,
        "multiple_proposals": scenario_multiple_proposals,
        "underbid_trap": scenario_underbid_trap,
        "reputation_cold_start": scenario_reputation_cold_start,
    }
