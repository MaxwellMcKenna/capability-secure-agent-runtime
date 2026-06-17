"""
Phase 7: End-to-end marketplace demo integrating ALL subsystems.

This is the full stack:
  - Marketplace domain (post/propose/accept/deliver/verify/release/rate)
  - Search-over-futures verification (accept vs revise vs dispute)
  - A2A agent discovery + capability matching
  - Simulated ledger for payments (Phase 5b swap point: real Base L2)
  - Cross-transaction reputation (Phase 6 integration)
  - Two independent PersistentRuntime instances (Phase 2)

Demo scenario: Beverly Hills Plaza Medi Spa landing page
  - Buyer (Max Inc) has $100 USDC, posts a $50 job requiring
    web_development capability
  - 3 sellers publish agent cards with varying capabilities
  - Buyer's runtime polls marketplace + payment + a2a adapters
  - Seller runtimes do the same from their side
  - Watch full transaction unfold over alternating ticks

Modes:
  --happy      full success path (default)
  --bad        seller delivers poor quality → dispute → refund
  --borderline seller delivers borderline → verification picks revision
  --overdraft  buyer starts underfunded → plan blocked by HARD GATE
"""
from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Any

from agent_environment_lab.event_store import EventStore
from agent_environment_lab.models import Action, Entity
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime
from agent_environment_lab.marketplace_adapter import (
    MarketplaceAdapter, MarketplaceStore,
)
from agent_environment_lab.payment_adapter import PaymentAdapter, SimulatedLedger
from agent_environment_lab.a2a_adapter import A2ADiscoveryAdapter
from agent_environment_lab.domains.marketplace.verification import (
    verification_definitions, verification_policies,
)


MARKETPLACE_ENTITY_TYPES = {
    "task_need", "job", "proposal", "contract", "deliverable",
}
PAYMENT_ACTION_KINDS = {"escrow_payment", "release_payment", "refund_payment"}


# --- Build a buyer/seller runtime with all three adapters ---

def _attach_selectors_and_verification(rt: PersistentRuntime) -> None:
    """Wire up the marketplace entity selector + verification policies
    into the already-built runtime. We do this post-construction
    because the runtime builds its registries from adapter outputs,
    and verification policies aren't carried by any single adapter."""
    rt._action_registry.add_entity_selector(
        lambda e: e.entity_type in MARKETPLACE_ENTITY_TYPES
    )
    # Add verification's request_revision action
    for defn in verification_definitions():
        rt._action_registry.register(defn)
    # Add search-over-futures verification policies
    rt._policy_registry.register_all(verification_policies())


def build_runtime(
    store: MarketplaceStore,
    ledger: SimulatedLedger,
    registry_dir: Path,
    agent_id: str,
    display_name: str,
    role: str,
    capabilities: list[str],
    tmpdir: Path,
) -> tuple[PersistentRuntime, MarketplaceAdapter, PaymentAdapter, A2ADiscoveryAdapter]:
    event_store = EventStore(tmpdir / f"{agent_id}_events.jsonl")

    mp_adapter = MarketplaceAdapter(
        store, agent_id=agent_id, role=role, capabilities=capabilities,
    )
    pay_adapter = PaymentAdapter(ledger, agent_id=agent_id)
    a2a_adapter = A2ADiscoveryAdapter(
        registry_dir=registry_dir,
        agent_id=agent_id,
        display_name=display_name,
        role=role,
        capabilities=capabilities,
    )

    rt = PersistentRuntime(
        event_store=event_store,
        adapters=[
            AdapterConfig(adapter=mp_adapter, poll_interval=60.0),
            AdapterConfig(adapter=pay_adapter, poll_interval=60.0),
            AdapterConfig(adapter=a2a_adapter, poll_interval=60.0),
        ],
        auto_commit_threshold=0.01,
        weight_profile_path=tmpdir / f"{agent_id}_weights.json",
    )
    _attach_selectors_and_verification(rt)
    return rt, mp_adapter, pay_adapter, a2a_adapter


# --- Deliverable reality injection ---

def simulate_delivery(store: MarketplaceStore, mode: str) -> None:
    """After the seller commits deliver_work, inject the deliverable's
    actual quality signals based on demo mode.

    In production, this is where the seller agent ACTUALLY does the
    work (e.g., invokes Claude Code to build the landing page).
    """
    QUALITY_PROFILES = {
        "happy":      (0.92, "Landing page delivered: hero, services grid, contact form, mobile responsive.", "complete"),
        "borderline": (0.60, "Landing page delivered (partial): hero and services, but no contact form yet.", "partial"),
        "bad":        (0.20, "", "incomplete"),
    }
    quality, description, flag = QUALITY_PROFILES.get(mode, QUALITY_PROFILES["happy"])

    snap = store.snapshot()
    updates = {}
    for e in snap.values():
        if (e.entity_type == "deliverable"
                and e.attrs.get("verification_status") == "pending"
                and not e.attrs.get("_delivered_reality_injected")):
            e.attrs["artifact_url"] = (
                "https://example.com/bhplaza-landing-page"
                if description else ""
            )
            e.attrs["description"] = description
            e.attrs["_quality_flag"] = flag
            e.attrs["_quality_score"] = quality  # for verification.py policies
            e.attrs["_delivered_reality_injected"] = True
            updates[e.entity_id] = e
    if updates:
        store.apply_effect(updates, [f"reality_injected:{eid}" for eid in updates])


# --- Demo driver ---

def run_demo(mode: str, verbose: bool = False) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        registry_dir = tmpdir / "a2a_registry"

        # Seed: buyer needs landing page for med spa
        store = MarketplaceStore()
        ledger = SimulatedLedger()

        buyer_balance = 20.0 if mode == "overdraft" else 100.0
        ledger.seed_balance("buyer_01", buyer_balance)
        ledger.seed_balance("seller_01", 0.0)

        store.entities["need_001"] = Entity(
            entity_id="need_001",
            entity_type="task_need",
            attrs={
                "title": "Beverly Hills Plaza Medi Spa landing page",
                "description": ("Responsive landing page: hero with booking CTA, "
                                "services grid (Botox, fillers, laser), testimonials, "
                                "contact form, mobile responsive."),
                "budget_usdc": 50.0,
                "required_capabilities": ["web_development"],
                "deadline_hours": 24,
                "agent_id": "buyer_01",
                "posted": False,
            },
        )

        # Build three candidate sellers (only seller_01 will actually propose
        # in this scoped demo, but publishing all three lets capability
        # matching have context)
        A2ADiscoveryAdapter(
            registry_dir=registry_dir,
            agent_id="seller_offtopic",
            display_name="Dana Designer",
            role="seller",
            capabilities=["graphic_design", "logo_design"],
        )
        A2ADiscoveryAdapter(
            registry_dir=registry_dir,
            agent_id="seller_writer",
            display_name="Chris Copywriter",
            role="seller",
            capabilities=["copywriting", "seo"],
        )
        # The seller who will actually participate
        buyer_rt, buyer_mp, buyer_pay, buyer_a2a = build_runtime(
            store=store, ledger=ledger, registry_dir=registry_dir,
            agent_id="buyer_01", display_name="Max Inc Buyer",
            role="buyer", capabilities=[],
            tmpdir=tmpdir,
        )
        seller_rt, seller_mp, seller_pay, seller_a2a = build_runtime(
            store=store, ledger=ledger, registry_dir=registry_dir,
            agent_id="seller_01", display_name="Jane Webdev",
            role="seller", capabilities=["web_development", "seo", "html", "css"],
            tmpdir=tmpdir,
        )

        rt_map = {
            "buyer": (buyer_rt, buyer_mp, buyer_pay, buyer_a2a, "BUYER"),
            "seller": (seller_rt, seller_mp, seller_pay, seller_a2a, "SELLER"),
        }

        # --- Initial state banner ---
        print(f"\n{'█' * 80}")
        print(f"  PHASE 7 DEMO — Beverly Hills Plaza Medi Spa landing page")
        print(f"  Mode: {mode.upper()}")
        print(f"{'█' * 80}")
        print()
        print(f"  Buyer:   buyer_01 (${buyer_balance:.2f} USDC)")
        print(f"  Seller:  seller_01 (web_development, seo, html, css)")
        print(f"  Job:     $50.00 landing page, requires [web_development]")
        print(f"  Registry: {len(list(registry_dir.glob('*.json')))} agent cards published")

        # --- Tick loop ---
        commit_log: list[str] = []
        turn = "buyer"
        max_ticks = 16

        for tick in range(1, max_ticks + 1):
            rt, mp_ad, pay_ad, a2a_ad, label = rt_map[turn]

            # Re-queue pending marketplace entities (see Phase 2 note)
            fresh = {e.entity_id: e for e in mp_ad.poll()}
            for eid, e in fresh.items():
                if e.attrs.get("incoming") and eid != "_self":
                    rt._processed.discard(eid)
                    rt._pending.add(eid)

            result = rt.run_once()

            if result["decisions"]:
                for dec in result["decisions"]:
                    committed = "✓" if dec.committed else "○"
                    print(f"\n  Tick {tick:2d} [{label}] {committed} score={dec.result.total_score:+.1f}")
                    for action in dec.winner.actions:
                        print(f"           {action.kind:20s} → {action.target_id}")
                    commit_log.append(
                        f"t{tick}|{label}|{dec.result.total_score:+.1f}|{dec.winner.name}"
                    )
                    # Fan out payment actions to the payment adapter
                    payment_actions = [
                        a for a in dec.winner.actions if a.kind in PAYMENT_ACTION_KINDS
                    ]
                    if payment_actions:
                        pay_receipts = pay_ad.commit(payment_actions)
                        for r in pay_receipts:
                            print(f"           ↳ {r}")

            # After the seller commits deliver_work, inject actual artifact quality
            if turn == "seller":
                simulate_delivery(store, mode=mode)

            # Early exit if truly settled
            snap = store.snapshot()
            contracts = [e for e in snap.values() if e.entity_type == "contract"]
            if contracts and all(
                (c.attrs.get("status") == "completed" and c.attrs.get("rated"))
                or c.attrs.get("status") in ("refunded", "cancelled")
                for c in contracts
            ):
                print(f"\n  ══ All contracts settled after tick {tick} ══")
                break

            turn = "seller" if turn == "buyer" else "buyer"

        # --- Final state report ---
        print(f"\n{'=' * 80}")
        print(f"FINAL STATE")
        print(f"{'=' * 80}")

        snap = store.snapshot()

        print(f"\n  Ledger (source of truth for money):")
        print(f"    buyer_01  balance:  ${ledger.balance_of('buyer_01'):>7.2f}  (started ${buyer_balance:.2f})")
        print(f"    seller_01 balance:  ${ledger.balance_of('seller_01'):>7.2f}  (started $0.00)")
        for addr in ledger.all_balances():
            if addr.startswith("escrow:"):
                print(f"    {addr:30s} ${ledger.balance_of(addr):>7.2f}")

        print(f"\n  On-chain transaction history ({len(ledger.history())} entries):")
        for entry in ledger.history():
            print(f"    {entry.tx_hash:22s} {entry.kind:8s} {entry.from_agent[:25]:25s} → "
                  f"{entry.to_agent[:30]:30s} ${entry.amount_usdc:.2f}")

        # Marketplace state
        print(f"\n  Marketplace entities:")
        contracts = [e for e in snap.values() if e.entity_type == "contract"]
        deliverables = [e for e in snap.values() if e.entity_type == "deliverable"]
        disputes = [e for e in snap.values() if e.entity_type == "dispute"]
        revisions = [e for e in snap.values() if e.entity_type == "revision_request"]
        reputations = [e for e in snap.values() if e.entity_type == "reputation"]

        for c in contracts:
            print(f"    contract {c.entity_id}: status={c.attrs.get('status')}  "
                  f"rated={c.attrs.get('rated', False)}  "
                  f"escrow={c.attrs.get('escrow_tx_hash','—')}  "
                  f"release={c.attrs.get('release_tx_hash','—')}  "
                  f"refund={c.attrs.get('refund_tx_hash','—')}")
        for d in deliverables:
            print(f"    deliverable {d.entity_id}: status={d.attrs.get('verification_status')}  "
                  f"quality={d.attrs.get('_quality_score','—')}")
        for disp in disputes:
            print(f"    dispute {disp.entity_id}: {disp.attrs.get('reason', '—')[:60]}")
        for rev in revisions:
            feedback = rev.attrs.get('feedback', [])
            fb_str = feedback[0][:60] if feedback else '—'
            print(f"    revision {rev.entity_id}: {fb_str}")
        for r in reputations:
            print(f"    reputation {r.attrs.get('agent_id')}: "
                  f"contracts={r.attrs.get('completed_contracts',0)}  "
                  f"avg_rating={r.attrs.get('avg_rating',0):.1f}  "
                  f"disputes={r.attrs.get('dispute_count',0)}")

        return {
            "mode": mode,
            "buyer_final": ledger.balance_of("buyer_01"),
            "seller_final": ledger.balance_of("seller_01"),
            "contracts": contracts,
            "deliverables": deliverables,
            "disputes": disputes,
            "revisions": revisions,
            "reputations": reputations,
            "ledger_entries": len(ledger.history()),
            "commit_log": commit_log,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 end-to-end demo")
    parser.add_argument(
        "--mode", choices=["happy", "bad", "borderline", "overdraft"],
        default="happy",
        help="Demo mode selects the seller's deliverable quality",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    result = run_demo(args.mode, verbose=args.verbose)

    # Verdict per mode
    print(f"\n{'=' * 80}")
    print(f"VERDICT")
    print(f"{'=' * 80}")

    mode = result["mode"]
    buyer_final = result["buyer_final"]
    seller_final = result["seller_final"]
    contracts = result["contracts"]
    disputes = result["disputes"]
    revisions = result["revisions"]

    if mode == "happy":
        ok = (
            abs(buyer_final - 50.0) < 0.01
            and abs(seller_final - 50.0) < 0.01
            and any(c.attrs.get("status") == "completed" and c.attrs.get("rated") for c in contracts)
        )
        print(f"  {'✓ HAPPY PATH' if ok else '✗'}: "
              f"$50 moved buyer→escrow→seller, contract completed and rated.")
    elif mode == "bad":
        ok = (
            abs(buyer_final - 100.0) < 0.01
            and seller_final == 0.0
            and (disputes or any(c.attrs.get("status") == "refunded" for c in contracts))
        )
        print(f"  {'✓ BAD PATH' if ok else '✗'}: "
              f"Buyer refunded, seller got nothing, dispute recorded.")
    elif mode == "borderline":
        ok = bool(revisions)
        print(f"  {'✓ BORDERLINE PATH' if ok else '✗'}: "
              f"Revision requested (search-over-futures correctly picked revise over accept/dispute).")
    elif mode == "overdraft":
        ok = buyer_final == 20.0 and seller_final == 0.0 and len(contracts) > 0 and all(
            not c.attrs.get("escrow_tx_hash") for c in contracts
        )
        print(f"  {'✓ OVERDRAFT PATH' if ok else '✗'}: "
              f"HARD GATE prevented escrow, buyer's ${buyer_final:.2f} untouched.")

    print()


if __name__ == "__main__":
    main()
