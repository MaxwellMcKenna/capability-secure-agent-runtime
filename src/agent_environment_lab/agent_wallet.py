"""Agent wallet abstraction used by identity-aware runtimes."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.models import Action

WALLET_READ = "wallet:read"
WALLET_DEBIT = "wallet:debit"
WALLET_CREDIT = "wallet:credit"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class PaymentIntent:
    intent_id: str
    agent_id: str
    amount: int
    reason: str
    created_at: str
    status: str = "pending"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PaymentReceipt:
    receipt_id: str
    agent_id: str
    amount: int
    reason: str
    ts: str
    direction: str
    provider: str = "mock"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AgentWallet:
    agent_id: str
    balance: int = 0
    held_tokens: set[str] = field(default_factory=set)
    pending_payments: list[PaymentIntent] = field(default_factory=list)
    settled_payments: list[PaymentReceipt] = field(default_factory=list)
    payment_provider: str = "mock"

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "balance": self.balance,
            "held_tokens": sorted(self.held_tokens),
            "pending_payments": [item.to_dict() for item in self.pending_payments],
            "settled_payments": [item.to_dict() for item in self.settled_payments],
            "payment_provider": self.payment_provider,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "AgentWallet":
        return cls(
            agent_id=str(raw["agent_id"]),
            balance=int(raw.get("balance", 0)),
            held_tokens=set(map(str, raw.get("held_tokens", []))),
            pending_payments=[PaymentIntent(**item) for item in raw.get("pending_payments", [])],
            settled_payments=[PaymentReceipt(**item) for item in raw.get("settled_payments", [])],
            payment_provider=str(raw.get("payment_provider") or "mock"),
        )


class WalletProvider(Protocol):
    def charge(self, agent_id: str, amount: int, reason: str) -> PaymentReceipt:
        ...

    def credit(self, agent_id: str, amount: int, reason: str) -> PaymentReceipt:
        ...

    def balance(self, agent_id: str) -> int:
        ...


class MockWalletProvider:
    """JSONL-backed micro-credit wallet provider for tests and demos."""

    def __init__(self, path: str | Path | None = None, *, gate: CapabilityGate | None = None, capability_id: str | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.gate = gate
        self.capability_id = capability_id
        self._wallets: dict[str, AgentWallet] = {}
        if self.path is not None:
            self._load()

    def create_wallet(self, agent_id: str, *, initial_balance: int = 0) -> AgentWallet:
        wallet = self._wallets.get(agent_id) or AgentWallet(agent_id=agent_id)
        self._wallets[agent_id] = wallet
        self._append("upsert", wallet)
        if initial_balance:
            self.credit(agent_id, initial_balance, "initial_balance", self.capability_id)
        return self._wallets[agent_id]

    def wallet(self, agent_id: str, capability_id: str | None = None) -> AgentWallet:
        self._require(WALLET_READ, agent_id, capability_id)
        return self._wallets.setdefault(agent_id, AgentWallet(agent_id=agent_id))

    def charge(self, agent_id: str, amount: int, reason: str, capability_id: str | None = None) -> PaymentReceipt:
        self._require(WALLET_DEBIT, agent_id, capability_id)
        if amount < 0:
            raise ValueError("amount must be non-negative")
        wallet = self._wallets.setdefault(agent_id, AgentWallet(agent_id=agent_id))
        if wallet.balance < amount:
            raise ValueError("insufficient wallet balance")
        receipt = PaymentReceipt(f"pay_{len(wallet.settled_payments) + 1:06d}", agent_id, amount, reason, utc_now(), "debit")
        updated = replace(wallet, balance=wallet.balance - amount, settled_payments=wallet.settled_payments + [receipt])
        self._wallets[agent_id] = updated
        self._append("upsert", updated)
        return receipt

    def credit(self, agent_id: str, amount: int, reason: str, capability_id: str | None = None) -> PaymentReceipt:
        self._require(WALLET_CREDIT, agent_id, capability_id)
        if amount < 0:
            raise ValueError("amount must be non-negative")
        wallet = self._wallets.setdefault(agent_id, AgentWallet(agent_id=agent_id))
        receipt = PaymentReceipt(f"pay_{len(wallet.settled_payments) + 1:06d}", agent_id, amount, reason, utc_now(), "credit")
        updated = replace(wallet, balance=wallet.balance + amount, settled_payments=wallet.settled_payments + [receipt])
        self._wallets[agent_id] = updated
        self._append("upsert", updated)
        return receipt

    def balance(self, agent_id: str, capability_id: str | None = None) -> int:
        return self.wallet(agent_id, capability_id).balance

    def hold_token(self, agent_id: str, token_id: str) -> None:
        wallet = self._wallets.setdefault(agent_id, AgentWallet(agent_id=agent_id))
        updated = replace(wallet, held_tokens=set(wallet.held_tokens) | {token_id})
        self._wallets[agent_id] = updated
        self._append("upsert", updated)

    def payments(self, agent_id: str, capability_id: str | None = None) -> list[PaymentReceipt]:
        return list(self.wallet(agent_id, capability_id).settled_payments)

    def _require(self, action: str, agent_id: str, capability_id: str | None) -> None:
        cap_id = capability_id or self.capability_id
        if self.gate is None:
            return
        decision = self.gate.authorize_action(Action(kind=action, target_id=agent_id, params={}, capability_id=cap_id), "wallet", None, cap_id)
        if not decision.allowed:
            raise PermissionError(decision.reason)

    def _append(self, op: str, wallet: AgentWallet) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"op": op, "ts": utc_now(), "wallet": wallet.to_dict()}, sort_keys=True, separators=(",", ":")) + "\n")

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("op") == "upsert":
                wallet = AgentWallet.from_dict(row["wallet"])
                self._wallets[wallet.agent_id] = wallet


class X402WalletProviderShim:
    """
    Boundary for a production x402/Coinbase Agentic Wallet integration.

    A real provider would translate charge/credit requests into payment
    intents, attach x402 payment headers or Coinbase wallet authorization,
    settle against the provider receipt, and persist the returned proof. The
    lab deliberately performs no network calls here; tests use MockWalletProvider.
    """

    def charge(self, agent_id: str, amount: int, reason: str) -> PaymentReceipt:
        raise NotImplementedError("x402/Coinbase wallet integration is intentionally not implemented in the lab")

    def credit(self, agent_id: str, amount: int, reason: str) -> PaymentReceipt:
        raise NotImplementedError("x402/Coinbase wallet integration is intentionally not implemented in the lab")

    def balance(self, agent_id: str) -> int:
        raise NotImplementedError("x402/Coinbase wallet integration is intentionally not implemented in the lab")
