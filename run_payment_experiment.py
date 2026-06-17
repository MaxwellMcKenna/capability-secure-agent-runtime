"""
Phase 5a verification: payment adapter with simulated ledger.

Three experiments:

  Experiment 1: Happy path with real money flow
    Buyer starts with $100 USDC. Posts a $50 job. Full cycle runs.
    Verify: $50 moves buyer → escrow → seller. Buyer has $50 left.

  Experiment 2: Overdraft prevention (HARD GATE)
    Buyer starts with $20 USDC. Posts a $50 job. The planner's
    sufficient_balance policy must reject the escrow plan (or any
    plan that would overdraw). We verify the plan gets dominated.

  Experiment 3: Dispute path refund
    Bad deliverable → dispute → refund. Verify buyer gets money
    back, seller gets nothing.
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
from agent_environment_lab.event_store import EventStore
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime
from agent_environment_lab.marketplace_adapter import MarketplaceAdapter, MarketplaceStore
from agent_environment_lab.payment_adapter import PaymentAdapter, SimulatedLedger
from agent_environment_lab.domains.marketplace.actions import marketplace_definitions
from agent_environment_lab.domains.marketplace.policies import marketplace_policies
from agent_environment_lab.domains.marketplace.payment_policies import payment_policies


MARKETPLACE_ENTITY_TYPES = {"task_need", "job", "proposal", "contract", "deliverable"}


def _attach_selectors(rt: PersistentRuntime) -> None:
    rt._action_registry.add_entity_selector(
        lambda e: e.entity_type in MARKETPLACE_ENTITY_TYPES
    )


def seed_task(store: MarketplaceStore, budget_usdc: float, bad_deliverable: bool = False) -> None:
    store.entities["need_001"] = Entity(
        entity_id="need_001",
        entity_type="task_need",
        attrs={
            "title": "Build landing page",
            "description": "Landing page for med spa.",
            "budget_usdc": budget_usdc,
            "required_capabilities": ["web_development"],
            "deadline_hours": 24,
            "agent_id": "buyer_01",
            "posted": False,
            "_expected_artifact_url": "https://example.com/landing-page",
            "_expected_description": (
                "" if bad_deliverable
                else "Landing page delivered: hero, services, contact, responsive."
            ),
            "_expected_quality_flag": "incomplete" if bad_deliverable else "complete",
        },
    )


def build_runtime(
    store: MarketplaceStore,
    ledger: SimulatedLedger,
    agent_id: str,
    role: str,
    capabilities: list[str] | None,
    tmpdir: Path,
) -> tuple[PersistentRuntime, MarketplaceAdapter, PaymentAdapter]:
    event_store = EventStore(tmpdir / f"{agent_id}_events.jsonl")
    mp_adapter = MarketplaceAdapter(
        store, agent_id=agent_id, role=role, capabilities=capabilities,
    )
    pay_adapter = PaymentAdapter(ledger, agent_id=agent_id)
    rt = PersistentRuntime(
        event_store=event_store,
        adapters=[
            AdapterConfig(adapter=mp_adapter, poll_interval=60.0),
            AdapterConfig(adapter=pay_adapter, poll_interval=60.0),
        ],
        auto_commit_threshold=0.01,
        weight_profile_path=tmpdir / f"{agent_id}_weights.json",
    )
    _attach_selectors(rt)
    return rt, mp_adapter, pay_adapter


def simulate_delivery(store: MarketplaceStore, buyer_need_id: str = "need_001") -> None:
    """When the seller delivers, inject the actual artifact details
    from the buyer's task_need expected fields. (Phase 3+ replaces
    this with the seller agent actually building the artifact.)
    """
    snap = store.snapshot()
    need = snap.get(buyer_need_id)
    if not need:
        return
    expected_url = need.attrs.get("_expected_artifact_url", "")
    expected_desc = need.attrs.get("_expected_description", "")
    expected_flag = need.attrs.get("_expected_quality_flag", "")
    updates = {}
    for e in snap.values():
        if (e.entity_type == "deliverable"
                and e.attrs.get("verification_status") == "pending"
                and not e.attrs.get("_delivered_reality_injected")):
            e.attrs["artifact_url"] = expected_url or e.attrs.get("artifact_url", "")
            e.attrs["description"] = expected_desc
            e.attrs["_quality_flag"] = expected_flag
            e.attrs["_delivered_reality_injected"] = True
            updates[e.entity_id] = e
    if updates:
        store.apply_effect(updates, [f"reality_injected:{eid}" for eid in updates])


PAYMENT_ACTION_KINDS = {"escrow_payment", "release_payment", "refund_payment"}


def tick_loop(
    rt_map: dict,
    store: MarketplaceStore,
    max_ticks: int,
) -> list[str]:
    """Alternate buyer/seller ticks until contracts settle or max_ticks."""
    commit_log: list[str] = []
    turn = "buyer"
    for tick in range(1, max_ticks + 1):
        rt, mp_ad, pay_ad, label = rt_map[turn]
        fresh = {e.entity_id: e for e in mp_ad.poll()}
        for eid, e in fresh.items():
            if e.attrs.get("incoming") and eid != "_self":
                rt._processed.discard(eid)
                rt._pending.add(eid)

        result = rt.run_once()
        if result["decisions"]:
            for dec in result["decisions"]:
                commit_log.append(
                    f"tick{tick}|{label}|score={dec.result.total_score:.1f}|{dec.winner.name}"
                )
                # Runtime commits to ONE adapter (the marketplace one,
                # which owns the contract/deliverable triggers). Payment
                # actions need to ALSO go through the payment adapter
                # for the ledger to move. We fan out manually here.
                payment_actions = [
                    a for a in dec.winner.actions
                    if a.kind in PAYMENT_ACTION_KINDS
                ]
                if payment_actions:
                    pay_receipts = pay_ad.commit(payment_actions)
                    for r in pay_receipts:
                        commit_log.append(f"  ↳ {r}")

        if turn == "seller":
            simulate_delivery(store)

        # Stop early if truly settled (not just disputed — we want refund to run)
        snap = store.snapshot()
        contracts = [e for e in snap.values() if e.entity_type == "contract"]
        if contracts and all(
            (c.attrs.get("status") == "completed" and c.attrs.get("rated"))
            or c.attrs.get("status") in ("refunded", "cancelled")
            for c in contracts
        ):
            break

        turn = "seller" if turn == "buyer" else "buyer"
    return commit_log


# --- Experiment 1: Happy path ---

def experiment_happy_path(tmpdir: Path) -> dict:
    store = MarketplaceStore()
    ledger = SimulatedLedger()
    ledger.seed_balance("buyer_01", 100.0)
    ledger.seed_balance("seller_01", 0.0)
    seed_task(store, budget_usdc=50.0)

    buyer_rt, buyer_mp, buyer_pay = build_runtime(store, ledger, "buyer_01", "buyer", None, tmpdir)
    seller_rt, seller_mp, seller_pay = build_runtime(
        store, ledger, "seller_01", "seller",
        ["web_development", "seo"], tmpdir,
    )
    rt_map = {
        "buyer": (buyer_rt, buyer_mp, buyer_pay, "BUYER"),
        "seller": (seller_rt, seller_mp, seller_pay, "SELLER"),
    }

    commit_log = tick_loop(rt_map, store, max_ticks=14)

    return {
        "name": "happy_path",
        "buyer_initial": 100.0,
        "buyer_final": ledger.balance_of("buyer_01"),
        "seller_final": ledger.balance_of("seller_01"),
        "escrow_balance": ledger.escrow_balance("contract_job_need_001_01_01"),
        "ledger_entries": len(ledger.history()),
        "commits": commit_log,
        "ledger": ledger,
    }


# --- Experiment 2: Overdraft prevention ---

def experiment_overdraft(tmpdir: Path) -> dict:
    """Buyer starts with $20, posts a $50 job. The sufficient_balance
    policy should make any escrow plan untenable.
    """
    store = MarketplaceStore()
    ledger = SimulatedLedger()
    ledger.seed_balance("buyer_01", 20.0)  # INSUFFICIENT for $50 job
    ledger.seed_balance("seller_01", 0.0)
    seed_task(store, budget_usdc=50.0)

    buyer_rt, buyer_mp, buyer_pay = build_runtime(store, ledger, "buyer_01", "buyer", None, tmpdir)
    seller_rt, seller_mp, seller_pay = build_runtime(
        store, ledger, "seller_01", "seller",
        ["web_development"], tmpdir,
    )
    rt_map = {
        "buyer": (buyer_rt, buyer_mp, buyer_pay, "BUYER"),
        "seller": (seller_rt, seller_mp, seller_pay, "SELLER"),
    }

    commit_log = tick_loop(rt_map, store, max_ticks=10)

    # Also directly test the policy by evaluating an overdraft plan
    escrow_action = Action(
        kind="escrow_payment",
        target_id="contract_fake_01",
        params={"amount_usdc": 50.0, "buyer_agent_id": "buyer_01"},
    )
    entities = [
        Entity(entity_id="wallet_buyer_01", entity_type="wallet",
               attrs={"agent_id": "buyer_01", "balance_usdc": 20.0}),
        Entity(entity_id="contract_fake_01", entity_type="contract",
               attrs={"agreed_price_usdc": 50.0, "status": "pending_escrow",
                      "buyer_agent_id": "buyer_01", "seller_agent_id": "seller_01"}),
    ]
    registry = ActionRegistry()
    registry.register_all(marketplace_definitions())
    policy_registry = build_default_registry()
    policy_registry.register_all(marketplace_policies())
    policy_registry.register_all(payment_policies())
    direct_result = simulate_plan(
        entities, Plan(name="overdraft_test", actions=[escrow_action]),
        registry=registry, policy_registry=policy_registry,
    )
    sufficient_fired = next(
        (v for v in direct_result.verifier_results if v.name == "sufficient_balance"),
        None,
    )

    return {
        "name": "overdraft",
        "buyer_initial": 20.0,
        "buyer_final": ledger.balance_of("buyer_01"),
        "seller_final": ledger.balance_of("seller_01"),
        "escrow_balance": ledger.escrow_balance("contract_job_need_001_01_01"),
        "ledger_entries": len(ledger.history()),
        "commits": commit_log,
        "direct_sufficient_passed": sufficient_fired.passed if sufficient_fired else None,
        "direct_sufficient_delta": sufficient_fired.score_delta if sufficient_fired else None,
        "direct_total_score": direct_result.total_score,
        "ledger": ledger,
    }


# --- Experiment 3: Dispute → refund ---

def experiment_refund(tmpdir: Path) -> dict:
    """Bad deliverable → dispute → refund to buyer."""
    store = MarketplaceStore()
    ledger = SimulatedLedger()
    ledger.seed_balance("buyer_01", 100.0)
    ledger.seed_balance("seller_01", 0.0)
    seed_task(store, budget_usdc=50.0, bad_deliverable=True)

    buyer_rt, buyer_mp, buyer_pay = build_runtime(store, ledger, "buyer_01", "buyer", None, tmpdir)
    seller_rt, seller_mp, seller_pay = build_runtime(
        store, ledger, "seller_01", "seller",
        ["web_development"], tmpdir,
    )
    rt_map = {
        "buyer": (buyer_rt, buyer_mp, buyer_pay, "BUYER"),
        "seller": (seller_rt, seller_mp, seller_pay, "SELLER"),
    }

    commit_log = tick_loop(rt_map, store, max_ticks=14)

    return {
        "name": "refund",
        "buyer_initial": 100.0,
        "buyer_final": ledger.balance_of("buyer_01"),
        "seller_final": ledger.balance_of("seller_01"),
        "escrow_balance": ledger.escrow_balance("contract_job_need_001_01_01"),
        "ledger_entries": len(ledger.history()),
        "commits": commit_log,
        "ledger": ledger,
    }


# --- Report ---

def print_report(r: dict) -> None:
    print(f"\n{'=' * 80}")
    print(f"  Experiment: {r['name']}")
    print(f"{'=' * 80}")
    print(f"  Buyer initial balance:  ${r['buyer_initial']:.2f}")
    print(f"  Buyer final balance:    ${r['buyer_final']:.2f}")
    print(f"  Seller final balance:   ${r['seller_final']:.2f}")
    print(f"  Escrow still holding:   ${r['escrow_balance']:.2f}")
    print(f"  Ledger entries:         {r['ledger_entries']}")
    if r["commits"]:
        print(f"\n  Commit log ({len(r['commits'])} entries):")
        for line in r["commits"]:
            print(f"    {line}")
    ledger: SimulatedLedger = r["ledger"]
    if ledger.history():
        print(f"\n  Ledger history:")
        for entry in ledger.history():
            print(f"    {entry.tx_hash}  {entry.kind:8} {entry.from_agent:25} → "
                  f"{entry.to_agent:30} ${entry.amount_usdc:.2f}")
    if "direct_sufficient_passed" in r:
        print(f"\n  Direct policy test (overdraft plan):")
        print(f"    sufficient_balance passed: {r['direct_sufficient_passed']}")
        print(f"    sufficient_balance delta:  {r['direct_sufficient_delta']:+.1f}")
        print(f"    total plan score:          {r['direct_total_score']:+.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5a payment experiments")
    args = parser.parse_args()

    import logging
    logging.basicConfig(level=logging.WARNING)

    print(f"\n{'#' * 80}")
    print(f"# Phase 5a: Payment adapter with simulated ledger")
    print(f"{'#' * 80}")

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        r1 = experiment_happy_path(tmpdir / "exp1")
        print_report(r1)
        r2 = experiment_overdraft(tmpdir / "exp2")
        print_report(r2)
        r3 = experiment_refund(tmpdir / "exp3")
        print_report(r3)

    # Verdict
    print(f"\n{'=' * 80}")
    print(f"PHASE 5a VERDICTS")
    print(f"{'=' * 80}")

    v1 = (
        abs(r1["buyer_final"] - 50.0) < 0.01
        and abs(r1["seller_final"] - 50.0) < 0.01
        and r1["escrow_balance"] == 0.0
    )
    print(f"  Exp 1 (happy path)    : {'✓ PASS' if v1 else '✗ FAIL'} "
          f"(buyer=${r1['buyer_final']:.2f}, seller=${r1['seller_final']:.2f})")

    v2 = (
        r2["buyer_final"] == 20.0        # untouched
        and r2["seller_final"] == 0.0    # nothing transferred
        and r2["escrow_balance"] == 0.0  # no escrow
        and r2["direct_sufficient_passed"] is False
        and r2["direct_total_score"] < -150  # HARD GATE dominates
    )
    print(f"  Exp 2 (overdraft)     : {'✓ PASS' if v2 else '✗ FAIL'} "
          f"(buyer untouched=${r2['buyer_final']:.2f}, "
          f"policy blocks plan at score={r2['direct_total_score']:+.1f})")

    v3 = (
        abs(r3["buyer_final"] - 100.0) < 0.01  # refunded in full
        and r3["seller_final"] == 0.0
        and r3["escrow_balance"] == 0.0
    )
    print(f"  Exp 3 (refund)        : {'✓ PASS' if v3 else '✗ FAIL'} "
          f"(buyer refunded=${r3['buyer_final']:.2f})")

    all_pass = v1 and v2 and v3
    print()
    print(f"{'✓ PHASE 5a COMPLETE' if all_pass else '✗ Phase 5a has failures to fix'}: "
          f"{sum([v1, v2, v3])}/3 experiments pass")


if __name__ == "__main__":
    main()
