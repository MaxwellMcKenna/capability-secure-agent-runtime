"""
Phase 4 verification: capability matching via A2A agent cards.

Setup:
  - 5 seller agents publish agent cards with different capability profiles
  - 3 buyer jobs with different capability requirements
  - Build all 5×3 = 15 (seller_proposing_on_job) combinations
  - For each, run the planner's capability_matching policy on the
    accept_proposal action

Success criteria:
  - Policy correctly rewards high-capability overlap
  - Policy correctly penalizes zero/low overlap
  - Cold-start (no card) is not penalized

This proves the A2A registry + matching policy behaves as designed
before we wire it into the two-runtime orchestration.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from agent_environment_lab.models import Action, Entity, Plan
from agent_environment_lab.action_def import ActionRegistry
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.policy_registry import build_default_registry
from agent_environment_lab.simulator import simulate_plan

from agent_environment_lab.a2a_adapter import A2ADiscoveryAdapter
from agent_environment_lab.domains.marketplace.actions import marketplace_definitions
from agent_environment_lab.domains.marketplace.policies import marketplace_policies
from agent_environment_lab.domains.marketplace.capability_policies import (
    capability_matching_policies,
)
from agent_environment_lab.domains.marketplace.agent_card import read_cards


MARKETPLACE_ENTITY_TYPES = {"task_need", "job", "proposal", "contract", "deliverable"}


# --- The five sellers ---

SELLER_PROFILES = [
    ("seller_webdev",      "Jane Webdev",        ["web_development", "html", "css", "seo"]),
    ("seller_fullstack",   "Sam Fullstack",      ["web_development", "react", "node", "typescript", "postgres"]),
    ("seller_designer",    "Dana Designer",      ["graphic_design", "logo_design", "branding"]),
    ("seller_writer",      "Chris Copywriter",   ["copywriting", "seo", "blog_writing"]),
    ("seller_mobile",      "Morgan Mobile",      ["mobile_development", "react_native", "swift"]),
]


# --- The three jobs ---

JOB_PROFILES = [
    ("job_landing_page",   "Landing page", ["web_development"]),
    ("job_logo_design",    "Logo design",  ["graphic_design"]),
    ("job_seo_blog",       "SEO blog",     ["copywriting", "seo"]),
]


def publish_all_sellers(registry_dir: Path) -> dict[str, list[str]]:
    """Publish the 5 seller agent cards into the shared registry.
    Returns a map of agent_id → capabilities for reference.
    """
    profiles = {}
    for agent_id, display, capabilities in SELLER_PROFILES:
        A2ADiscoveryAdapter(
            registry_dir=registry_dir,
            agent_id=agent_id,
            display_name=display,
            role="seller",
            capabilities=capabilities,
        )
        profiles[agent_id] = capabilities
    return profiles


def run_match(
    registry_dir: Path,
    seller_id: str,
    seller_capabilities: list[str],
    job_id: str,
    job_title: str,
    job_capabilities: list[str],
) -> dict:
    """Run the capability_matching policy on a (seller, job) pair.

    Builds the entity set:
      - job (in_negotiation)
      - proposal from seller targeting this job
      - agent_card for the seller
      - _self (buyer)
    Then asks: would the planner accept this proposal?
    Returns: policy breakdown + score.
    """
    # Build entities
    buyer_id = "buyer_01"
    job = Entity(
        entity_id=job_id,
        entity_type="job",
        attrs={
            "title": job_title,
            "budget_usdc": 100.0,
            "required_capabilities": job_capabilities,
            "poster_agent_id": buyer_id,
            "status": "in_negotiation",
            "incoming": False,
        },
    )
    proposal_id = f"proposal_{job_id}_{seller_id}"
    proposal = Entity(
        entity_id=proposal_id,
        entity_type="proposal",
        attrs={
            "job_id": job_id,
            "proposer_agent_id": seller_id,
            "bid_usdc": 90.0,
            "estimated_hours": 24,
            "approach_summary": "Standard delivery.",
            "status": "submitted",
            "incoming": True,
        },
    )
    self_entity = Entity(
        entity_id="_self",
        entity_type="agent",
        attrs={"agent_id": buyer_id, "role": "buyer"},
    )

    # Read agent cards from registry
    cards = read_cards(registry_dir)

    entity_list = [job, proposal, self_entity] + cards

    # Build registry + policies
    registry = ActionRegistry()
    registry.register_all(marketplace_definitions())
    registry.add_entity_selector(lambda e: e.entity_type in MARKETPLACE_ENTITY_TYPES)

    policy_registry = build_default_registry()
    policy_registry.register_all(marketplace_policies())
    policy_registry.register_all(capability_matching_policies())

    # Evaluate a simple accept plan (one action)
    accept_plan = Plan(
        name="accept_proposal",
        actions=[Action(
            kind="accept_proposal",
            target_id=proposal_id,
            params={
                "contract_id": f"contract_{job_id}_{seller_id}",
                "job_id": job_id,
                "proposal_id": proposal_id,
                "buyer_agent_id": buyer_id,
                "seller_agent_id": seller_id,
                "agreed_price_usdc": 90.0,
            },
        )],
    )
    result = simulate_plan(entity_list, accept_plan, registry=registry, policy_registry=policy_registry)

    # Find the capability_matching verifier
    cap_result = next(
        (v for v in result.verifier_results if v.name == "capability_matching"),
        None,
    )

    return {
        "seller_id": seller_id,
        "seller_capabilities": seller_capabilities,
        "job_id": job_id,
        "job_capabilities": job_capabilities,
        "total_score": result.total_score,
        "capability_applicable": cap_result.applicable if cap_result else None,
        "capability_passed": cap_result.passed if cap_result else None,
        "capability_delta": cap_result.score_delta if cap_result else None,
        "capability_message": cap_result.message if cap_result else None,
    }


def run_cold_start_match(registry_dir: Path) -> dict:
    """Test cold-start: a proposer with NO agent card in the registry
    should receive neutral treatment (not penalized, not rewarded).
    """
    return run_match(
        registry_dir=registry_dir,
        seller_id="seller_no_card",
        seller_capabilities=[],
        job_id="job_landing_page",
        job_title="Landing page",
        job_capabilities=["web_development"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 capability matching experiment")
    parser.add_argument("--verbose", action="store_true",
                        help="Show full policy breakdown for each match")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        registry_dir = Path(tmp) / "a2a_registry"
        profiles = publish_all_sellers(registry_dir)

        print(f"\n{'=' * 90}")
        print("Phase 4: Agent Card Discovery + Capability Matching")
        print(f"{'=' * 90}")
        print(f"Registry: {registry_dir}")
        print(f"Published {len(profiles)} seller cards:")
        for aid, caps in profiles.items():
            print(f"  {aid:20s} → {caps}")

        print(f"\nJobs to match against:")
        for jid, title, caps in JOB_PROFILES:
            print(f"  {jid:20s} ({title}) requires: {caps}")

        # Run all 5x3 = 15 combinations
        print(f"\n{'=' * 90}")
        print(f"{'Seller':<20} {'Job':<20} {'Coverage':<12} {'Passed?':<8} {'Δ':<8} {'Total':<8}")
        print(f"{'=' * 90}")

        correct_accept = 0
        correct_reject = 0
        borderline = 0
        total_tests = 0
        all_results = []

        for seller_id, _display, seller_caps in SELLER_PROFILES:
            for job_id, job_title, job_caps in JOB_PROFILES:
                result = run_match(
                    registry_dir, seller_id, seller_caps, job_id, job_title, job_caps,
                )
                all_results.append(result)
                total_tests += 1

                # Determine expected
                from agent_environment_lab.domains.marketplace.agent_card import capability_match_score
                overlap = capability_match_score(job_caps, seller_caps)
                expected_pass = overlap >= 0.5

                if result["capability_passed"] is None:
                    status = "N/A"
                elif result["capability_passed"] == expected_pass:
                    if expected_pass:
                        correct_accept += 1
                    else:
                        correct_reject += 1
                    status = "✓"
                else:
                    status = "✗"

                passed_str = "PASS" if result["capability_passed"] else "FAIL"
                delta_str = f"{result['capability_delta']:+.1f}" if result["capability_delta"] is not None else "—"
                print(
                    f"{seller_id:<20} {job_id:<20} {overlap:>6.0%}      "
                    f"{passed_str:<8} {delta_str:<8} {result['total_score']:+5.1f}  {status}"
                )

                if args.verbose:
                    print(f"    {result['capability_message']}")

        print(f"{'-' * 90}")
        print(f"Summary: {total_tests} matches, "
              f"correct_accept={correct_accept}, correct_reject={correct_reject}")
        correct = correct_accept + correct_reject
        accuracy = correct / total_tests if total_tests else 0.0
        print(f"  Accuracy: {correct}/{total_tests} = {accuracy:.0%}")

        # Cold start test
        print(f"\n{'=' * 90}")
        print("Cold start test (no agent card):")
        cold_result = run_cold_start_match(registry_dir)
        print(f"  applicable: {cold_result['capability_applicable']}")
        print(f"  passed:     {cold_result['capability_passed']}")
        print(f"  message:    {cold_result['capability_message']}")
        cold_ok = cold_result["capability_passed"]  # should NOT be penalized
        print(f"  Cold-start fairness: {'✓ PASS' if cold_ok else '✗ FAIL'} (new agents not penalized)")

        print()
        success_threshold = 0.80
        overall_ok = (accuracy >= success_threshold) and cold_ok
        print(f"{'✓ PHASE 4 PASS' if overall_ok else '✗ PHASE 4 FAIL'}: "
              f"accuracy >= {success_threshold:.0%} AND cold-start fair")


if __name__ == "__main__":
    main()
