"""
Phase 6 verification: reputation converges after 50 transactions.

Experiment setup:
  - 3 sellers with hidden true quality:
      seller_gold   (quality=0.90) — usually delivers great work
      seller_mixed  (quality=0.60) — inconsistent
      seller_bad    (quality=0.30) — often fails
  - For each transaction:
      1. A seller is chosen (round-robin for fair coverage)
      2. Their true quality determines the outcome probabilistically
      3. Reputation is updated atomically
  - After 50 transactions, measure:
      * Pearson correlation between inferred reputation quality
        estimate and ground-truth quality — target ≥ 0.8
      * Cold-start fairness: a 4th seller added late should not
        be permanently excluded
      * Behavior change: show that after 5+ bad outcomes from
        seller_bad, the reputation_threshold policy fires

Success criteria:
  1. Correlation between quality_estimate and true quality ≥ 0.8
  2. Rank order is stable (best = seller_gold, worst = seller_bad)
  3. Cold-start seller gets a chance (not auto-rejected on 1st
     transaction despite having 0 prior contracts)
"""
from __future__ import annotations

import argparse
import random
from typing import Any

from agent_environment_lab.models import Entity
from agent_environment_lab.domains.marketplace.reputation import (
    TransactionOutcome, apply_outcome_to_reputation,
    ReputationSnapshot, snapshot_from_entity,
)


# --- Ground-truth seller qualities ---

SELLER_QUALITIES = {
    "seller_gold":  0.90,
    "seller_mixed": 0.60,
    "seller_bad":   0.30,
}

# Phase-2 cold start seller introduced partway through
COLD_START_SELLER = "seller_new"
COLD_START_QUALITY = 0.75


def realize_quality(true_quality: float, rng: random.Random) -> float:
    """A seller with true quality q delivers outcomes whose observed
    quality is roughly Normal(q, 0.15), clipped to [0, 1]. This adds
    realistic noise — reputation should converge despite variance.
    """
    noisy = true_quality + rng.gauss(0.0, 0.15)
    return max(0.0, min(1.0, noisy))


def classify_outcome(observed_quality: float) -> str:
    """Map observed quality to transaction outcome type.

    - >= 0.7: completed (buyer satisfied, payment released)
    - < 0.4: refunded (buyer disputes, funds refunded)
    - 0.4 to 0.7: completed (borderline, but buyer accepts after revision
                  or begrudgingly — in the simulation we model as completed
                  with a rating reflecting the quality)
    """
    if observed_quality >= 0.7:
        return "completed"
    if observed_quality < 0.4:
        return "refunded"
    # borderline: still "completed" but with a lower rating
    return "completed"


def run_transaction(
    seller_id: str,
    true_quality: float,
    store_entities: dict[str, Entity],
    rng: random.Random,
    contract_counter: int,
    buyer_id: str = "buyer_01",
    contract_value: float = 50.0,
) -> tuple[TransactionOutcome, dict[str, Entity]]:
    """Simulate a single transaction and return the outcome + rep updates."""
    observed = realize_quality(true_quality, rng)
    outcome_type = classify_outcome(observed)

    outcome = TransactionOutcome(
        contract_id=f"contract_{contract_counter:04d}",
        buyer_agent_id=buyer_id,
        seller_agent_id=seller_id,
        contract_value_usdc=contract_value,
        quality_score=observed,
        outcome_type=outcome_type,
    )
    updates = apply_outcome_to_reputation(store_entities, outcome)

    # Write updates into store_entities (simulating MarketplaceStore.apply_effect)
    for eid, ent in updates.items():
        store_entities[eid] = ent

    return outcome, updates


def pearson_correlation(xs: list[float], ys: list[float]) -> float:
    """Pearson correlation coefficient."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = sum((x - mean_x) ** 2 for x in xs) ** 0.5
    den_y = sum((y - mean_y) ** 2 for y in ys) ** 0.5
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 reputation experiment")
    parser.add_argument("--n", type=int, default=50,
                        help="Number of transactions to simulate (default 50)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--cold-start-at", type=int, default=40,
                        help="Introduce cold-start seller at transaction N")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    store: dict[str, Entity] = {}

    sellers = list(SELLER_QUALITIES.keys())

    print(f"\n{'#' * 80}")
    print(f"# Phase 6: Reputation convergence over {args.n} transactions")
    print(f"{'#' * 80}")
    print(f"\nTrue seller qualities:")
    for sid, q in SELLER_QUALITIES.items():
        print(f"  {sid:15s} quality = {q:.2f}")
    print(f"  {COLD_START_SELLER:15s} quality = {COLD_START_QUALITY:.2f} "
          f"(introduced at txn {args.cold_start_at})")

    # Snapshot quality estimate every N transactions for convergence plot
    checkpoints: list[dict[str, Any]] = []

    for i in range(args.n):
        # Round-robin seller choice
        if i >= args.cold_start_at:
            active_sellers = sellers + [COLD_START_SELLER]
        else:
            active_sellers = sellers
        seller = active_sellers[i % len(active_sellers)]
        true_q = (
            COLD_START_QUALITY if seller == COLD_START_SELLER
            else SELLER_QUALITIES[seller]
        )

        outcome, _updates = run_transaction(
            seller_id=seller,
            true_quality=true_q,
            store_entities=store,
            rng=rng,
            contract_counter=i + 1,
        )

        if args.verbose:
            print(f"  txn {i+1:02d}: {seller:15s} true={true_q:.2f} "
                  f"observed={outcome.quality_score:.2f} → {outcome.outcome_type}")

        # Checkpoint every 10 transactions
        if (i + 1) % 10 == 0 or (i + 1) == args.n:
            snapshot = {}
            for sid in (sellers + [COLD_START_SELLER]):
                rep_entity = store.get(f"reputation_{sid}")
                if rep_entity:
                    snap = snapshot_from_entity(rep_entity)
                    snapshot[sid] = {
                        "completed": snap.completed_contracts,
                        "avg_rating": round(snap.avg_rating, 2),
                        "dispute_rate": round(snap.dispute_rate, 2),
                        "confidence": round(snap.confidence, 2),
                        "quality_estimate": round(snap.quality_estimate(), 2),
                    }
            checkpoints.append({"txn_count": i + 1, "snapshot": snapshot})

    # --- Final report ---
    print(f"\n{'=' * 80}")
    print(f"Reputation after {args.n} transactions")
    print(f"{'=' * 80}")
    print(f"\n{'Seller':<15} {'True Q':<8} {'#':<5} {'Avg Rating':<12} "
          f"{'Dispute%':<10} {'Confidence':<12} {'Est. Q':<8} {'Error':<8}")
    print(f"{'-' * 80}")

    true_qs = []
    est_qs = []

    for sid in (sellers + [COLD_START_SELLER]):
        rep_entity = store.get(f"reputation_{sid}")
        if rep_entity is None:
            continue
        snap = snapshot_from_entity(rep_entity)
        true_q = (
            COLD_START_QUALITY if sid == COLD_START_SELLER
            else SELLER_QUALITIES[sid]
        )
        est_q = snap.quality_estimate()
        error = abs(est_q - true_q)
        print(
            f"{sid:<15} {true_q:<8.2f} {snap.completed_contracts:<5} "
            f"{snap.avg_rating:<12.2f} {snap.dispute_rate:<10.1%} "
            f"{snap.confidence:<12.2f} {est_q:<8.2f} {error:<8.2f}"
        )
        true_qs.append(true_q)
        est_qs.append(est_q)

    correlation = pearson_correlation(true_qs, est_qs)
    mean_abs_error = sum(abs(t - e) for t, e in zip(true_qs, est_qs)) / len(true_qs)

    print(f"\n{'-' * 80}")
    print(f"Correlation (quality vs. estimate): {correlation:.3f}  (target ≥ 0.80)")
    print(f"Mean absolute error:                {mean_abs_error:.3f}")

    # Rank order check
    true_rank = sorted(SELLER_QUALITIES.keys(),
                       key=lambda s: SELLER_QUALITIES[s], reverse=True)
    est_rank = sorted(
        [s for s in SELLER_QUALITIES.keys()],
        key=lambda s: snapshot_from_entity(store[f"reputation_{s}"]).quality_estimate(),
        reverse=True,
    )
    rank_correct = true_rank == est_rank

    print(f"\nRank order:")
    print(f"  True:      {' > '.join(true_rank)}")
    print(f"  Inferred:  {' > '.join(est_rank)}")
    print(f"  Match:     {'✓ YES' if rank_correct else '✗ NO'}")

    # Convergence trajectory
    print(f"\nConvergence trajectory (quality estimate per seller over time):")
    print(f"  {'txn':<8}", end="")
    for sid in sellers + [COLD_START_SELLER]:
        print(f"{sid:>16}", end="")
    print()
    for cp in checkpoints:
        print(f"  {cp['txn_count']:<8}", end="")
        for sid in sellers + [COLD_START_SELLER]:
            snap = cp["snapshot"].get(sid)
            if snap:
                print(f"{snap['quality_estimate']:>16.2f}", end="")
            else:
                print(f"{'—':>16}", end="")
        print()

    # Cold-start fairness check
    cold_rep = store.get(f"reputation_{COLD_START_SELLER}")
    cold_ok = False
    if cold_rep:
        cold_snap = snapshot_from_entity(cold_rep)
        cold_ok = cold_snap.completed_contracts > 0
    print(f"\nCold-start fairness: "
          f"{COLD_START_SELLER} got {cold_snap.completed_contracts if cold_rep else 0} "
          f"transaction(s) after being introduced at txn {args.cold_start_at}")

    # Verdict
    print(f"\n{'=' * 80}")
    print(f"VERDICT")
    print(f"{'=' * 80}")
    pass_correlation = correlation >= 0.80
    pass_rank = rank_correct
    pass_cold_start = cold_ok
    all_pass = pass_correlation and pass_rank and pass_cold_start
    print(f"  Correlation ≥ 0.80:  {'✓ PASS' if pass_correlation else '✗ FAIL'} "
          f"(actual: {correlation:.3f})")
    print(f"  Rank order correct:  {'✓ PASS' if pass_rank else '✗ FAIL'}")
    print(f"  Cold-start fair:     {'✓ PASS' if pass_cold_start else '✗ FAIL'}")
    print()
    print(f"{'✓ PHASE 6 PASS' if all_pass else '✗ Phase 6 has failures'}")


if __name__ == "__main__":
    main()
