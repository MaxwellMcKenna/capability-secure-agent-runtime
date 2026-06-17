"""
Payment adapter — simulated ledger for Phase 5a.

Agents hold wallets with USDC balances. Escrow is a hold on funds
released on approval or refunded on dispute. All financial state
is append-only — transactions can never be deleted, only reversed
by a compensating transaction.

Phase 5a: in-process simulated ledger (this file).
Phase 5b: swap ledger for real Base Sepolia testnet calls via
  web3.py + Coinbase AgentKit. The adapter interface stays the
  same — only the underlying txn dispatch changes.

Security model:
  - The ledger is the single source of truth for balances
  - Only the PaymentAdapter.commit() path can move money
  - Every transaction is logged to the event store
  - Policies enforce: sufficient_balance (HARD GATE),
    escrow_confirmed, no_double_spend
  - HARD GATE means: plans that would violate are rejected
    outright, not just scored lower
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any
from copy import deepcopy

from agent_environment_lab.models import Action, Entity


# --- The ledger ---

@dataclass
class LedgerEntry:
    """Single append-only ledger entry."""
    tx_hash: str
    kind: str           # "deposit" | "escrow" | "release" | "refund"
    from_agent: str
    to_agent: str       # "escrow" for deposits to escrow contract
    amount_usdc: float
    contract_id: str | None = None  # which contract this relates to
    ts: str = ""


@dataclass
class SimulatedLedger:
    """In-memory USDC ledger. Thread-safe.

    Balances track ownership of funds at each address. The special
    address 'escrow:{contract_id}' holds funds in escrow until the
    buyer releases them (to seller) or disputes them (back to buyer
    or held pending mediation).
    """
    balances: dict[str, float] = field(default_factory=dict)
    entries: list[LedgerEntry] = field(default_factory=list)
    _tx_counter: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def seed_balance(self, agent_id: str, amount_usdc: float) -> None:
        """Initial balance assignment (e.g., testnet faucet)."""
        with self._lock:
            self.balances[agent_id] = self.balances.get(agent_id, 0.0) + amount_usdc

    def balance_of(self, address: str) -> float:
        with self._lock:
            return self.balances.get(address, 0.0)

    def escrow_address(self, contract_id: str) -> str:
        return f"escrow:{contract_id}"

    def _next_tx_hash(self, kind: str) -> str:
        self._tx_counter += 1
        return f"0xSIM{kind.upper()}_{self._tx_counter:06d}"

    def escrow(
        self, contract_id: str, from_agent: str, amount_usdc: float,
    ) -> tuple[bool, str]:
        """Move funds from agent to contract's escrow address.
        Returns (success, tx_hash or error_message).
        """
        with self._lock:
            current = self.balances.get(from_agent, 0.0)
            if current < amount_usdc:
                return False, (
                    f"INSUFFICIENT_FUNDS: {from_agent} has ${current:.2f}, "
                    f"needs ${amount_usdc:.2f}"
                )
            escrow_addr = self.escrow_address(contract_id)
            self.balances[from_agent] = current - amount_usdc
            self.balances[escrow_addr] = self.balances.get(escrow_addr, 0.0) + amount_usdc
            tx_hash = self._next_tx_hash("escrow")
            self.entries.append(LedgerEntry(
                tx_hash=tx_hash, kind="escrow",
                from_agent=from_agent, to_agent=escrow_addr,
                amount_usdc=amount_usdc, contract_id=contract_id,
            ))
            return True, tx_hash

    def release(
        self, contract_id: str, to_agent: str,
    ) -> tuple[bool, str, float]:
        """Release escrowed funds to recipient.
        Returns (success, tx_hash or error, amount_released).
        """
        with self._lock:
            escrow_addr = self.escrow_address(contract_id)
            held = self.balances.get(escrow_addr, 0.0)
            if held <= 0.0:
                return False, f"NO_ESCROW: no funds held for {contract_id}", 0.0
            self.balances[escrow_addr] = 0.0
            self.balances[to_agent] = self.balances.get(to_agent, 0.0) + held
            tx_hash = self._next_tx_hash("release")
            self.entries.append(LedgerEntry(
                tx_hash=tx_hash, kind="release",
                from_agent=escrow_addr, to_agent=to_agent,
                amount_usdc=held, contract_id=contract_id,
            ))
            return True, tx_hash, held

    def refund(
        self, contract_id: str, to_agent: str,
    ) -> tuple[bool, str, float]:
        """Refund escrowed funds to the original buyer (dispute resolution)."""
        with self._lock:
            escrow_addr = self.escrow_address(contract_id)
            held = self.balances.get(escrow_addr, 0.0)
            if held <= 0.0:
                return False, f"NO_ESCROW: no funds held for {contract_id}", 0.0
            self.balances[escrow_addr] = 0.0
            self.balances[to_agent] = self.balances.get(to_agent, 0.0) + held
            tx_hash = self._next_tx_hash("refund")
            self.entries.append(LedgerEntry(
                tx_hash=tx_hash, kind="refund",
                from_agent=escrow_addr, to_agent=to_agent,
                amount_usdc=held, contract_id=contract_id,
            ))
            return True, tx_hash, held

    def escrow_balance(self, contract_id: str) -> float:
        with self._lock:
            return self.balances.get(self.escrow_address(contract_id), 0.0)

    def all_balances(self) -> dict[str, float]:
        with self._lock:
            return dict(self.balances)

    def history(self) -> list[LedgerEntry]:
        with self._lock:
            return list(self.entries)


# --- The adapter ---

class PaymentAdapter:
    """Intercepts escrow_payment / release_payment / refund actions
    and mirrors them onto the simulated ledger. Emits wallet and
    escrow entities so the marketplace policies can see financial
    state.
    """

    def __init__(self, ledger: SimulatedLedger, agent_id: str) -> None:
        self.name = f"payment_{agent_id}"
        self._ledger = ledger
        self._agent_id = agent_id

    @property
    def agent_id(self) -> str:
        return self._agent_id

    def poll(self) -> list[Entity]:
        """Emit wallet and escrow entities for this agent's view.

        Wallet entity carries the current balance. Escrow entities
        represent currently-held funds in contracts this agent is
        party to.
        """
        entities: list[Entity] = []

        # Our wallet
        entities.append(Entity(
            entity_id=f"wallet_{self._agent_id}",
            entity_type="wallet",
            attrs={
                "agent_id": self._agent_id,
                "balance_usdc": self._ledger.balance_of(self._agent_id),
            },
        ))

        # All current escrows (visible globally — escrow is on-chain public)
        balances = self._ledger.all_balances()
        for addr, amount in balances.items():
            if addr.startswith("escrow:") and amount > 0:
                contract_id = addr.split(":", 1)[1]
                entities.append(Entity(
                    entity_id=f"escrow_{contract_id}",
                    entity_type="escrow_hold",
                    attrs={
                        "contract_id": contract_id,
                        "amount_usdc": amount,
                    },
                ))
        return entities

    def commit(self, actions: list[Action]) -> list[str]:
        """Dispatch payment actions to the ledger.

        Only handles actions whose kind starts with escrow/release/refund.
        Other actions (from other adapters) are ignored — the payment
        adapter is concerned only with money movement.
        """
        committed: list[str] = []
        for action in actions:
            if action.kind == "escrow_payment":
                contract_id = action.target_id
                amount = float(action.params.get("amount_usdc", 0))
                buyer = action.params.get("buyer_agent_id", self._agent_id)
                ok, result = self._ledger.escrow(contract_id, buyer, amount)
                if ok:
                    committed.append(f"{self.name}:escrow:{contract_id}:tx={result}:${amount:.2f}")
                else:
                    committed.append(f"{self.name}:ESCROW_FAILED:{contract_id}:{result}")
            elif action.kind == "release_payment":
                contract_id = action.target_id
                to_agent = action.params.get("to_agent_id", "unknown")
                ok, result, amount = self._ledger.release(contract_id, to_agent)
                if ok:
                    committed.append(f"{self.name}:release:{contract_id}:tx={result}:${amount:.2f}→{to_agent}")
                else:
                    committed.append(f"{self.name}:RELEASE_FAILED:{contract_id}:{result}")
            elif action.kind == "refund_payment":
                contract_id = action.target_id
                to_agent = action.params.get("to_agent_id", self._agent_id)
                ok, result, amount = self._ledger.refund(contract_id, to_agent)
                if ok:
                    committed.append(f"{self.name}:refund:{contract_id}:tx={result}:${amount:.2f}→{to_agent}")
                else:
                    committed.append(f"{self.name}:REFUND_FAILED:{contract_id}:{result}")
            # Silently ignore non-payment actions (they're for other adapters)
        return committed

    def action_definitions(self) -> list:
        """Payment adapter contributes refund_payment as a new action
        (escrow/release are already in marketplace definitions).
        """
        from agent_environment_lab.action_def import ActionDefinition
        from agent_environment_lab.models import Action

        def _refund_schema(state, entity: Entity) -> list[Action]:
            # Refund fires on disputed contracts where funds are still escrowed
            if entity.entity_type != "contract":
                return []
            if entity.attrs.get("status") != "disputed":
                return []
            if entity.attrs.get("refund_tx_hash"):
                return []  # already refunded
            return [Action(
                kind="refund_payment", target_id=entity.entity_id,
                params={
                    "amount_usdc": entity.attrs.get("agreed_price_usdc", 0),
                    "to_agent_id": entity.attrs.get("buyer_agent_id", "buyer"),
                },
            )]

        def _refund_effect(state, action: Action) -> None:
            contract = state.entities.get(action.target_id)
            if contract:
                contract.attrs["status"] = "refunded"
                contract.attrs["refund_tx_hash"] = f"0xREFUND_{action.target_id}"
            state.events.append(
                f"payment_refunded:{action.target_id}"
                f"|amount:{action.params.get('amount_usdc', 0)}"
                f"|to:{action.params.get('to_agent_id', '?')}"
            )

        return [ActionDefinition(
            kind="refund_payment",
            schema=_refund_schema,
            effect=_refund_effect,
            reversible=False,
            description="Refund escrowed funds to buyer on dispute resolution.",
            metadata={"financial": True, "irreversible": True},
        )]

    def policy_rules(self) -> list[tuple[Any, Any]]:
        """Hard-gate payment safety policies."""
        from agent_environment_lab.domains.marketplace.payment_policies import (
            payment_policies,
        )
        return payment_policies()
