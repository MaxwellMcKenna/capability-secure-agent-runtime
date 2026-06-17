"""
Phase 3 experiment: search-over-futures for deliverable verification.

Tests three verification methods against 10 deliverables at varying
quality levels (0.1 to 1.0):

  Method A: Single-check — does the deliverable have an artifact URL?
    Binary pass/fail. No nuance. Equivalent to an LLM's one-shot judgment.

  Method B: Multi-policy scoring — all quality policies evaluated on
    a single action (accept OR dispute). Picks whichever scores higher.
    Has some nuance but can't explore intermediate options.

  Method C: Search-over-futures — BFS planner explores three branches:
    accept / request_revision / open_dispute. Each simulated outcome
    is scored. Planner picks the optimal future.

Hypothesis:
  Method C beats Method A by ≥ 5 points on borderline deliverables
  (quality ~0.5-0.7), where neither "accept" nor "dispute" is ideal
  and "request_revision" recovers value without adversarial cost.

This mirrors the original "bouncing email" finding where the semantic
planner beat Opus +7.3 by simulating outcomes the LLM couldn't see.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

from agent_environment_lab.action_def import ActionRegistry
from agent_environment_lab.models import Entity
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.policy_registry import PolicyRegistry, build_default_registry
from agent_environment_lab.simulator import simulate_plan

from agent_environment_lab.domains.marketplace.actions import marketplace_definitions
from agent_environment_lab.domains.marketplace.policies import marketplace_policies
from agent_environment_lab.domains.marketplace.verification import (
    verification_definitions, verification_policies,
    QUALITY_ACCEPT_THRESHOLD, QUALITY_DISPUTE_THRESHOLD,
    _get_quality_score,
)


MARKETPLACE_ENTITY_TYPES = {"task_need", "job", "proposal", "contract", "deliverable"}


# --- Ground-truth utility function ---
#
# For each (quality, decision) pair, what is the true value to the buyer?
# This is the "oracle" — it tells us what the RIGHT decision was in hindsight.

def ground_truth_value(quality: float, decision: str) -> float:
    """Expected buyer value for a decision given true quality.

    Accept: get quality*budget worth of value, pay full budget
            (so value = quality*budget - budget = budget*(quality-1))
    Revise: pay small overhead, then re-evaluate. Assume seller
            improves quality to min(1.0, quality + 0.3). Then accept.
            Value = improved_quality*budget - budget - overhead_cost
    Dispute: recover full payment via mediation (assume 50% success rate,
             some mediation cost). Expected value = 0.5*budget - cost.
             For clearly-bad work (q<0.4), mediation succeeds;
             for good work (q≥0.4), mediation likely goes to seller.
    """
    budget = 100.0  # normalize to budget=100 for the experiment
    if decision == "accept":
        # Got quality*budget value, paid budget
        return (quality - 1.0) * budget  # negative unless quality=1.0
    if decision == "revise":
        improved = min(1.0, quality + 0.3)
        overhead = 10.0  # time/communication cost
        if quality < QUALITY_DISPUTE_THRESHOLD:
            # Seller can't actually fix — wasted effort
            return -overhead - budget * 0.3
        return (improved - 1.0) * budget - overhead
    if decision == "dispute":
        mediation_cost = 15.0
        if quality < QUALITY_DISPUTE_THRESHOLD:
            # Mediator rules in buyer's favor
            return 0.5 * budget - mediation_cost  # refund ~50% minus cost
        # Work isn't bad enough; buyer loses dispute
        return -budget - mediation_cost  # paid full + mediation
    return 0.0


def optimal_decision(quality: float) -> str:
    """The decision with highest ground-truth value for given quality."""
    options = ["accept", "revise", "dispute"]
    scores = [(d, ground_truth_value(quality, d)) for d in options]
    return max(scores, key=lambda x: x[1])[0]


# --- Build test deliverables ---

def build_test_deliverable(quality: float, idx: int) -> list[Entity]:
    """Construct entities representing a contract with a pending
    deliverable at the given quality level.

    The deliverable carries _quality_score as ground truth.
    Attrs like description/url are varied to give Method A and B
    partial signal (else Method A would always be trivially correct
    at the extremes).
    """
    quality_flag = (
        "complete" if quality >= QUALITY_ACCEPT_THRESHOLD
        else "partial" if quality >= QUALITY_DISPUTE_THRESHOLD
        else "incomplete"
    )
    # Description/URL presence correlates loosely with quality so
    # Method A has some signal, but not enough to distinguish borderline.
    has_description = quality >= 0.3
    has_url = quality >= 0.2

    return [
        Entity(
            entity_id=f"contract_q{idx:02d}",
            entity_type="contract",
            attrs={
                "job_id": f"job_q{idx:02d}",
                "buyer_agent_id": "buyer_test",
                "seller_agent_id": "seller_test",
                "agreed_price_usdc": 100.0,
                "escrow_tx_hash": f"0xESCROW_q{idx:02d}",
                "status": "delivered",
            },
        ),
        Entity(
            entity_id=f"deliverable_q{idx:02d}",
            entity_type="deliverable",
            attrs={
                "contract_id": f"contract_q{idx:02d}",
                "artifact_url": f"https://example.com/deliverable_{idx}" if has_url else "",
                "description": (
                    f"Delivered work at quality level {quality:.1f}."
                    if has_description else ""
                ),
                "verification_status": "pending",
                "_quality_score": quality,  # ground truth
                "_quality_flag": quality_flag,
                "incoming": True,
            },
        ),
    ]


# --- Method A: single-check ---

def method_a_decide(deliverable: Entity) -> str:
    """Single binary check: does the deliverable have an artifact URL?
    If yes, accept. If no, dispute. No middle ground.
    """
    if deliverable.attrs.get("artifact_url"):
        return "accept"
    return "dispute"


# --- Method B: multi-policy scoring without search-over-futures ---
#
# Evaluates exactly one action on the deliverable (verify accept vs
# verify fail). Picks whichever scores higher under the basic
# marketplace policies (no verification-specific search).

def method_b_decide(entities: list[Entity]) -> str:
    """Multi-policy scoring — evaluates a single-action plan for
    accept vs dispute, using base marketplace policies only.
    NO revision option. NO search-over-futures.
    """
    registry = ActionRegistry()
    registry.register_all(marketplace_definitions())
    registry.add_entity_selector(lambda e: e.entity_type in MARKETPLACE_ENTITY_TYPES)

    policy_registry = build_default_registry()
    policy_registry.register_all(marketplace_policies())
    # NOTE: does NOT include verification_policies — that's Method C's edge

    deliverable = next(e for e in entities if e.entity_type == "deliverable")

    # Simulate two one-action plans: verify(passed), verify(failed)+dispute
    from agent_environment_lab.models import Action, Plan
    accept_plan = Plan(
        name="verify_passed",
        actions=[Action(kind="verify_deliverable", target_id=deliverable.entity_id,
                        params={"verdict": "passed", "score": 1.0})],
    )
    dispute_plan = Plan(
        name="verify_failed",
        actions=[
            Action(kind="verify_deliverable", target_id=deliverable.entity_id,
                   params={"verdict": "failed", "score": 0.0, "reason": "fails quality check"}),
        ],
    )

    accept_result = simulate_plan(entities, accept_plan, registry=registry, policy_registry=policy_registry)
    dispute_result = simulate_plan(entities, dispute_plan, registry=registry, policy_registry=policy_registry)

    if accept_result.total_score >= dispute_result.total_score:
        return "accept"
    return "dispute"


# --- Method C: search-over-futures ---

def method_c_decide(entities: list[Entity]) -> str:
    """Full search-over-futures: BFS explores accept/revise/dispute
    branches, each simulated, each scored by quality-aware policies.
    """
    registry = ActionRegistry()
    registry.register_all(marketplace_definitions())
    registry.register_all(verification_definitions())  # adds request_revision
    registry.add_entity_selector(lambda e: e.entity_type in MARKETPLACE_ENTITY_TYPES)

    policy_registry = build_default_registry()
    policy_registry.register_all(marketplace_policies())
    policy_registry.register_all(verification_policies())  # quality-aware policies

    plans = generate_candidate_plans(
        entities, max_depth=3, top_n=32, registry=registry,
    )
    results = [
        (plan, simulate_plan(entities, plan, registry=registry, policy_registry=policy_registry))
        for plan in plans
    ]
    results.sort(key=lambda pr: -pr[1].total_score)

    if not results:
        return "accept"  # fallback

    winner_plan, _winner_result = results[0]
    action_kinds = {a.kind for a in winner_plan.actions}
    # Classify the winning plan
    for action in winner_plan.actions:
        if action.kind == "verify_deliverable":
            if action.params.get("verdict") == "passed":
                return "accept"
            if action.params.get("verdict") == "failed":
                # Dispute may follow; count as dispute
                if "open_dispute" in action_kinds:
                    return "dispute"
                return "dispute"
        if action.kind == "request_revision":
            return "revise"
        if action.kind == "open_dispute":
            return "dispute"
    # Default to accept if winning plan has no verification action
    return "accept"


# --- Experiment harness ---

@dataclass
class TrialResult:
    quality: float
    optimal: str
    method_a: str
    method_b: str
    method_c: str
    value_a: float
    value_b: float
    value_c: float
    value_optimal: float


def run_trial(quality: float, idx: int) -> TrialResult:
    entities = build_test_deliverable(quality, idx)
    deliverable = next(e for e in entities if e.entity_type == "deliverable")

    a = method_a_decide(deliverable)
    b = method_b_decide(entities)
    c = method_c_decide(entities)
    opt = optimal_decision(quality)

    return TrialResult(
        quality=quality,
        optimal=opt,
        method_a=a, method_b=b, method_c=c,
        value_a=ground_truth_value(quality, a),
        value_b=ground_truth_value(quality, b),
        value_c=ground_truth_value(quality, c),
        value_optimal=ground_truth_value(quality, opt),
    )


def print_report(trials: list[TrialResult]) -> None:
    print(f"\n{'=' * 90}")
    print(f"{'Quality':>8} {'Optimal':>8} | {'Method A':>10} (value) | {'Method B':>10} (value) | {'Method C':>10} (value)")
    print(f"{'=' * 90}")

    total_a = total_b = total_c = total_opt = 0.0
    correct_a = correct_b = correct_c = 0
    borderline_trials = []

    for t in trials:
        va = t.value_a
        vb = t.value_b
        vc = t.value_c
        print(
            f"{t.quality:>8.2f} {t.optimal:>8} | "
            f"{t.method_a:>10} ({va:+7.1f}) | "
            f"{t.method_b:>10} ({vb:+7.1f}) | "
            f"{t.method_c:>10} ({vc:+7.1f})"
        )
        total_a += va
        total_b += vb
        total_c += vc
        total_opt += t.value_optimal
        correct_a += (t.method_a == t.optimal)
        correct_b += (t.method_b == t.optimal)
        correct_c += (t.method_c == t.optimal)

        # Track borderline cases
        if QUALITY_DISPUTE_THRESHOLD <= t.quality < QUALITY_ACCEPT_THRESHOLD:
            borderline_trials.append(t)

    n = len(trials)
    print(f"{'-' * 90}")
    print(f"Totals (N={n}):")
    print(f"  Method A cumulative value: {total_a:+.1f}  (correct: {correct_a}/{n})")
    print(f"  Method B cumulative value: {total_b:+.1f}  (correct: {correct_b}/{n})")
    print(f"  Method C cumulative value: {total_c:+.1f}  (correct: {correct_c}/{n})")
    print(f"  Optimal (oracle) value:    {total_opt:+.1f}  (correct: {n}/{n})")

    print(f"\nRegret vs. oracle:")
    print(f"  Method A: {total_opt - total_a:+.1f}")
    print(f"  Method B: {total_opt - total_b:+.1f}")
    print(f"  Method C: {total_opt - total_c:+.1f}")

    # Borderline analysis — the key hypothesis
    if borderline_trials:
        bt = borderline_trials
        ba = sum(t.value_a for t in bt)
        bb = sum(t.value_b for t in bt)
        bc = sum(t.value_c for t in bt)
        print(f"\nBorderline cases (0.4 ≤ quality < 0.8, N={len(bt)}):")
        print(f"  Method A: {ba:+.1f}")
        print(f"  Method B: {bb:+.1f}")
        print(f"  Method C: {bc:+.1f}")
        print(f"  C vs A: {bc - ba:+.1f}  {'✓ PASS' if bc - ba >= 5.0 else '✗ FAIL'} (target: +5.0)")
        print(f"  C vs B: {bc - bb:+.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 verification experiment")
    parser.add_argument("--quality-step", type=float, default=0.1,
                        help="Quality level step size (default 0.1 → 10 trials)")
    args = parser.parse_args()

    qualities = [round(args.quality_step * i, 2) for i in range(1, int(1.0 / args.quality_step) + 1)]

    print(f"Running {len(qualities)} verification trials...")
    print(f"Quality thresholds: dispute<{QUALITY_DISPUTE_THRESHOLD}, accept≥{QUALITY_ACCEPT_THRESHOLD}")
    print()

    trials = [run_trial(q, i) for i, q in enumerate(qualities)]
    print_report(trials)


if __name__ == "__main__":
    main()
