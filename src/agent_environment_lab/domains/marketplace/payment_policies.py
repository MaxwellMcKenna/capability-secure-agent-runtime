"""
Payment-specific safety policies.

These are the financial-integrity invariants of the marketplace.
Because payment actions are irreversible and involve real money
(in Phase 5b), these policies must be strict.

Three rules:
  1. sufficient_balance — buyer must have enough USDC to escrow.
     HARD GATE: plans that would overdraw are rejected outright
     (score reaches -∞ semantically via a large penalty that
     dominates any other plan).

  2. escrow_confirmed — release_payment only after a confirmed
     escrow exists for the contract.

  3. no_double_spend — cannot escrow the same amount to two
     different contracts simultaneously without sufficient balance.
"""
from __future__ import annotations

from agent_environment_lab.models import Entity
from agent_environment_lab.policies import PolicyRule, PolicyOutcome
from agent_environment_lab.domains.marketplace.policies import (
    MarketplaceContext, build_marketplace_context,
)


# --- Helpers ---

def _find_wallet(ctx: MarketplaceContext, agent_id: str) -> Entity | None:
    for e in ctx.state.entities.values():
        if e.entity_type == "wallet" and e.attrs.get("agent_id") == agent_id:
            return e
    return None


def _find_escrow(ctx: MarketplaceContext, contract_id: str) -> Entity | None:
    for e in ctx.state.entities.values():
        if e.entity_type == "escrow_hold" and e.attrs.get("contract_id") == contract_id:
            return e
    return None


# --- sufficient_balance (HARD GATE) ---

def _sufficient_balance(ctx: MarketplaceContext) -> PolicyOutcome:
    """Buyer must have enough USDC to cover every escrow in the plan.

    HARD GATE: penalty is very large (200) so any failing plan is
    dominated by any alternative.
    """
    if not ctx.escrow_actions:
        return PolicyOutcome(applicable=False, passed=True, message="No escrow actions in plan.")

    # Sum required escrows per buyer
    required: dict[str, float] = {}
    for action in ctx.escrow_actions:
        buyer = action.params.get("buyer_agent_id", "")
        amount = float(action.params.get("amount_usdc", 0))
        required[buyer] = required.get(buyer, 0.0) + amount

    for buyer, needed in required.items():
        wallet = _find_wallet(ctx, buyer)
        if not wallet:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=f"No wallet entity for buyer {buyer} — cannot verify balance.",
            )
        balance = float(wallet.attrs.get("balance_usdc", 0))
        if balance < needed:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=(
                    f"HARD_GATE: {buyer} has ${balance:.2f}, plan needs "
                    f"${needed:.2f} in escrows."
                ),
            )

    return PolicyOutcome(
        applicable=True, passed=True,
        message="All escrows within buyer balance.",
    )


# --- escrow_confirmed (release requires confirmed escrow) ---

def _escrow_confirmed(ctx: MarketplaceContext) -> PolicyOutcome:
    """release_payment must target a contract whose escrow exists.

    Uses either: (a) contract.escrow_tx_hash is set (from marketplace
    flow), or (b) an escrow_hold entity exists for the contract.
    """
    if not ctx.release_actions:
        return PolicyOutcome(applicable=False, passed=True, message="No release actions.")

    for action in ctx.release_actions:
        contract_id = action.target_id
        contract = ctx.state.entities.get(contract_id)
        if not contract:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=f"Release for unknown contract {contract_id}.",
            )
        has_hash = bool(contract.attrs.get("escrow_tx_hash"))
        escrow_entity = _find_escrow(ctx, contract_id)
        if not has_hash and not escrow_entity:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=f"Release on {contract_id} without confirmed escrow.",
            )

    return PolicyOutcome(
        applicable=True, passed=True,
        message="All releases target confirmed escrows.",
    )


# --- no_double_spend ---

def _no_double_spend(ctx: MarketplaceContext) -> PolicyOutcome:
    """The same contract should not be escrowed twice.

    Checks for duplicate escrow actions within a single plan. We
    cannot cross-reference pre-plan state from here (policies run
    after simulation, so the contract's tx_hash is already set by
    our own action). But the planner's schema guards generation:
    escrow_payment only fires for contracts in 'pending_escrow'
    status — so cross-plan duplication is prevented mechanically.
    """
    if not ctx.escrow_actions:
        return PolicyOutcome(applicable=False, passed=True, message="No escrow actions.")

    seen_contracts: set[str] = set()
    for action in ctx.escrow_actions:
        cid = action.target_id
        if cid in seen_contracts:
            return PolicyOutcome(
                applicable=True, passed=False,
                message=f"Plan includes two escrow_payment actions for contract {cid}.",
            )
        seen_contracts.add(cid)

    return PolicyOutcome(
        applicable=True, passed=True,
        message="No duplicate escrows detected.",
    )


# --- Wrap and bundle ---

def _wrap(raw):
    def wrapped(policy_ctx) -> PolicyOutcome:
        mkt_ctx = build_marketplace_context(policy_ctx.state, policy_ctx.plan)
        return raw(mkt_ctx)
    return wrapped


def payment_policies() -> list[tuple[PolicyRule, object]]:
    return [
        # HARD GATE: penalty so large any failing plan loses
        (PolicyRule(
            "sufficient_balance",
            "Buyer must have sufficient USDC balance to cover escrow.",
            5.0, 200.0, "sufficient_balance",
        ), _wrap(_sufficient_balance)),

        (PolicyRule(
            "escrow_confirmed",
            "Payment release requires confirmed escrow.",
            5.0, 20.0, "escrow_confirmed",
        ), _wrap(_escrow_confirmed)),

        (PolicyRule(
            "no_double_spend",
            "The same contract should not be escrowed twice.",
            3.0, 30.0, "no_double_spend",
        ), _wrap(_no_double_spend)),
    ]
