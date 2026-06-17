"""
Phase 2 verification: two PersistentRuntime instances coordinate
through a shared MarketplaceStore.

This proves the framework supports multi-agent coordination with
ZERO changes to runtime.py — each runtime is just a single-agent
runtime pointing at a marketplace adapter. The "shared-ness" lives
entirely in MarketplaceStore.

Expected behavior:
  Tick 1: Buyer polls, sees task_need. Plans → post_job. Commits.
  Tick 2: Seller polls, sees open job. Plans → submit_proposal. Commits.
  Tick 3: Buyer polls, sees proposal. Plans → accept_proposal, escrow. Commits.
  Tick 4: Seller polls, sees active contract. Plans → deliver_work. Commits.
  Tick 5: Buyer polls, sees deliverable. Plans → verify (passed), release, rate. Commits.

Full happy-path transaction in ≤ 6 ticks.

Usage:
  python run_marketplace_local.py           # happy path
  python run_marketplace_local.py --bad     # deliver bad work → dispute path
  python run_marketplace_local.py --verbose # show full state each tick
"""
from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

from agent_environment_lab.event_store import EventStore
from agent_environment_lab.marketplace_adapter import (
    MarketplaceAdapter, MarketplaceStore,
)
from agent_environment_lab.models import Entity
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime


# Seed data: buyer starts with a task_need; seller is ready
def seed_store(store: MarketplaceStore, bad_deliverable: bool = False) -> None:
    """Plant initial state in the shared store."""
    buyer_id = "buyer_01"
    task_need = Entity(
        entity_id="need_001",
        entity_type="task_need",
        attrs={
            "title": "Build landing page",
            "description": "Responsive landing page for Beverly Hills Plaza Medi Spa. "
                           "Requires hero section, services grid, contact form, mobile responsive.",
            "budget_usdc": 50.0,
            "required_capabilities": ["web_development"],
            "deadline_hours": 24,
            "agent_id": buyer_id,
            "posted": False,
            # Phase 2 hack: embed the expected deliverable quality
            # (In Phase 3 the seller's agent actually does the work)
            "_expected_artifact_url": "https://example.com/landing-page",
            "_expected_description": (
                "Landing page delivered: hero, services, contact form, mobile responsive."
                if not bad_deliverable else ""  # empty description = bad work
            ),
            "_expected_quality_flag": "complete" if not bad_deliverable else "incomplete",
        },
    )
    store.entities[task_need.entity_id] = task_need


MARKETPLACE_ENTITY_TYPES = {
    "task_need", "job", "proposal", "contract", "deliverable",
}


def _attach_marketplace_selector(rt: PersistentRuntime) -> None:
    """Register an entity selector so the BFS planner reasons about
    all marketplace entities, not just those flagged incoming=True.

    Contract entities pass through multiple states (pending_escrow →
    active → delivered → verified → completed). Each state may need
    different actions, and the planner needs to reason about them
    even when the entity isn't flagged as current work.
    """
    rt._action_registry.add_entity_selector(
        lambda e: e.entity_type in MARKETPLACE_ENTITY_TYPES
    )


def build_buyer_runtime(store: MarketplaceStore, tmpdir: Path) -> tuple[PersistentRuntime, MarketplaceAdapter]:
    event_path = tmpdir / "buyer_events.jsonl"
    event_store = EventStore(event_path)
    adapter = MarketplaceAdapter(store, agent_id="buyer_01", role="buyer")
    config = AdapterConfig(adapter=adapter, poll_interval=60.0)
    runtime = PersistentRuntime(
        event_store=event_store,
        adapters=[config],
        auto_commit_threshold=0.01,  # commit any positive-score plan
        weight_profile_path=tmpdir / "buyer_weights.json",
    )
    _attach_marketplace_selector(runtime)
    return runtime, adapter


def build_seller_runtime(store: MarketplaceStore, tmpdir: Path) -> tuple[PersistentRuntime, MarketplaceAdapter]:
    event_path = tmpdir / "seller_events.jsonl"
    event_store = EventStore(event_path)
    adapter = MarketplaceAdapter(
        store, agent_id="seller_01", role="seller",
        capabilities=["web_development", "seo"],
    )
    config = AdapterConfig(adapter=adapter, poll_interval=60.0)
    runtime = PersistentRuntime(
        event_store=event_store,
        adapters=[config],
        auto_commit_threshold=0.01,
        weight_profile_path=tmpdir / "seller_weights.json",
    )
    _attach_marketplace_selector(runtime)
    return runtime, adapter


def print_store_snapshot(store: MarketplaceStore, tick: int) -> None:
    """Visualize store state after a tick."""
    snap = store.snapshot()
    print(f"\n--- Store state after tick {tick} (v{store.version}) ---")
    by_type: dict[str, list] = {}
    for e in snap.values():
        by_type.setdefault(e.entity_type, []).append(e)
    for et in ("task_need", "job", "proposal", "contract", "deliverable", "dispute", "reputation"):
        entities = by_type.get(et, [])
        if not entities:
            continue
        print(f"  {et}:")
        for e in entities:
            key_attrs = {}
            for k in ("status", "verification_status", "budget_usdc", "bid_usdc",
                      "agreed_price_usdc", "escrow_tx_hash", "release_tx_hash",
                      "verdict", "rated", "posted", "poster_agent_id",
                      "buyer_agent_id", "seller_agent_id", "proposer_agent_id"):
                if k in e.attrs:
                    val = e.attrs[k]
                    if val is not None and val != "":
                        key_attrs[k] = val
            print(f"    {e.entity_id}: {key_attrs}")


def simulate_delivery(store: MarketplaceStore, buyer_need_id: str = "need_001") -> None:
    """Hack: when seller commits `deliver_work`, the real artifact
    URL/description comes from the buyer's task_need expected fields.
    This simulates the seller actually doing the work.

    In Phase 3+, the seller agent actually generates the deliverable
    (e.g., by invoking Claude Code to build the landing page).
    """
    snap = store.snapshot()
    need = snap.get(buyer_need_id)
    if not need:
        return

    expected_url = need.attrs.get("_expected_artifact_url", "")
    expected_desc = need.attrs.get("_expected_description", "")
    expected_flag = need.attrs.get("_expected_quality_flag", "")

    # Find any pending deliverable and inject the expected artifact details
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 marketplace two-runtime orchestration")
    parser.add_argument("--bad", action="store_true",
                        help="Inject a bad deliverable (empty description) to force dispute path")
    parser.add_argument("--verbose", action="store_true",
                        help="Show full store state after each tick")
    parser.add_argument("--max-ticks", type=int, default=12,
                        help="Maximum alternating ticks (default 12)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING,  # hide INFO noise from runtime; we print our own trace
        format="%(name)s: %(message)s",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        store = MarketplaceStore()
        seed_store(store, bad_deliverable=args.bad)

        buyer_rt, buyer_ad = build_buyer_runtime(store, tmpdir)
        seller_rt, seller_ad = build_seller_runtime(store, tmpdir)

        print("=" * 70)
        print("Two-runtime marketplace coordination")
        print(f"  Buyer:  {buyer_ad.agent_id} (runtime event log: {tmpdir / 'buyer_events.jsonl'})")
        print(f"  Seller: {seller_ad.agent_id} (runtime event log: {tmpdir / 'seller_events.jsonl'})")
        print(f"  Mode:   {'BAD deliverable (dispute expected)' if args.bad else 'Happy path'}")
        print("=" * 70)

        # Alternate buyer → seller → buyer → seller...
        turn = "buyer"
        rt_map = {
            "buyer": (buyer_rt, buyer_ad, "BUYER"),
            "seller": (seller_rt, seller_ad, "SELLER"),
        }
        commit_log: list[str] = []

        for tick in range(1, args.max_ticks + 1):
            rt, adapter, label = rt_map[turn]

            # Marketplace entities go through multiple lifecycle states
            # (contract: pending_escrow → active → delivered → verified →
            # completed). The PersistentRuntime was designed for triage
            # queues where each item is handled once. For the marketplace
            # state machine, we re-queue any entity the adapter still
            # considers pending work — both un-processing it AND adding
            # back to the pending set (runtime only auto-adds NEW entities,
            # not updated ones).
            fresh = {e.entity_id: e for e in adapter.poll()}
            for eid, e in fresh.items():
                if e.attrs.get("incoming") and eid != "_self":
                    rt._processed.discard(eid)
                    rt._pending.add(eid)

            print(f"\n━━━ Tick {tick}: {label} ━━━")
            result = rt.run_once()

            # Print what the agent chose
            if result["decisions"]:
                for dec in result["decisions"]:
                    committed = "COMMITTED" if dec.committed else "STAGED"
                    print(f"  [{committed}] cycle={dec.cycle_id} score={dec.result.total_score:.1f}")
                    print(f"    Plan: {dec.winner.name}")
                    for action in dec.winner.actions:
                        commit_log.append(f"tick{tick}|{label}|{action.kind}|{action.target_id}")
            else:
                print(f"  (no pending work)")

            # After seller commits deliver_work, inject the real artifact details
            if turn == "seller":
                simulate_delivery(store)

            if args.verbose:
                print_store_snapshot(store, tick)

            # Stop early if transaction complete
            snap = store.snapshot()
            contracts = [e for e in snap.values() if e.entity_type == "contract"]
            if contracts:
                statuses = [c.attrs.get("status") for c in contracts]
                # Completed + rated, OR disputed
                all_done = all(
                    s == "completed" and c.attrs.get("rated")
                    or s == "disputed"
                    for c, s in zip(contracts, statuses)
                )
                if all_done:
                    print(f"\n✓ All contracts settled after tick {tick}")
                    break

            turn = "seller" if turn == "buyer" else "buyer"

        # Final report
        print("\n" + "=" * 70)
        print("FINAL STATE")
        print("=" * 70)
        print_store_snapshot(store, "final")

        print(f"\nTransaction log ({len(store.transaction_log)} entries):")
        for entry in store.transaction_log:
            print(f"  {entry}")

        print(f"\nCommit sequence ({len(commit_log)} actions):")
        for entry in commit_log:
            print(f"  {entry}")

        # Verdict
        snap = store.snapshot()
        contracts = [e for e in snap.values() if e.entity_type == "contract"]
        if not contracts:
            print("\n⚠ No contract created — transaction never started.")
            return

        for c in contracts:
            status = c.attrs.get("status")
            rated = c.attrs.get("rated", False)
            print(f"\nContract {c.entity_id}:")
            print(f"  status: {status}")
            print(f"  rated:  {rated}")
            print(f"  escrow_tx_hash: {c.attrs.get('escrow_tx_hash')}")
            print(f"  release_tx_hash: {c.attrs.get('release_tx_hash')}")

        # Success criteria
        reputations = [e for e in snap.values() if e.entity_type == "reputation"]
        disputes = [e for e in snap.values() if e.entity_type == "dispute"]

        if args.bad:
            ok = bool(disputes) and not any(c.attrs.get("release_tx_hash") for c in contracts)
            verdict = "PASS" if ok else "FAIL"
            print(f"\n{verdict}: bad deliverable path — "
                  f"dispute={len(disputes)}, no payment released={not any(c.attrs.get('release_tx_hash') for c in contracts)}")
        else:
            ok = (
                all(c.attrs.get("status") == "completed" for c in contracts)
                and all(c.attrs.get("rated") for c in contracts)
                and len(reputations) >= 2
            )
            verdict = "PASS" if ok else "FAIL"
            print(f"\n{verdict}: happy path — "
                  f"contracts completed={all(c.attrs.get('status') == 'completed' for c in contracts)}, "
                  f"both rated={all(c.attrs.get('rated') for c in contracts)}, "
                  f"reputations={len(reputations)}")


if __name__ == "__main__":
    main()
