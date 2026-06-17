import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";
import { Action, CapabilityGate } from "./capabilities.js";
import { utcNow } from "./agentIdentity.js";

export interface PaymentIntent {
  intent_id: string;
  agent_id: string;
  amount: number;
  reason: string;
  created_at: string;
  status: string;
}

export interface PaymentReceipt {
  receipt_id: string;
  agent_id: string;
  amount: number;
  reason: string;
  ts: string;
  direction: "debit" | "credit";
  provider: string;
}

export interface AgentWalletJson {
  agent_id: string;
  balance: number;
  held_tokens: string[];
  pending_payments: PaymentIntent[];
  settled_payments: PaymentReceipt[];
  payment_provider: string;
}

export class AgentWallet {
  constructor(
    readonly agent_id: string,
    readonly balance = 0,
    readonly held_tokens: Set<string> = new Set(),
    readonly pending_payments: PaymentIntent[] = [],
    readonly settled_payments: PaymentReceipt[] = [],
    readonly payment_provider = "mock",
  ) {}

  toJson(): AgentWalletJson {
    return {
      agent_id: this.agent_id,
      balance: this.balance,
      held_tokens: [...this.held_tokens].sort(),
      pending_payments: this.pending_payments.map((item) => ({ ...item })),
      settled_payments: this.settled_payments.map((item) => ({ ...item })),
      payment_provider: this.payment_provider,
    };
  }

  static fromJson(raw: AgentWalletJson): AgentWallet {
    return new AgentWallet(raw.agent_id, raw.balance, new Set(raw.held_tokens ?? []), raw.pending_payments ?? [], raw.settled_payments ?? [], raw.payment_provider ?? "mock");
  }
}

export interface WalletProvider {
  charge(agentId: string, amount: number, reason: string): PaymentReceipt;
  credit(agentId: string, amount: number, reason: string): PaymentReceipt;
  balance(agentId: string): number;
}

export class MockWalletProvider implements WalletProvider {
  private readonly wallets = new Map<string, AgentWallet>();

  constructor(readonly path: string | null = null, readonly gate: CapabilityGate | null = null, readonly capabilityId: string | null = null) {
    this.load();
  }

  createWallet(agentId: string, initialBalance = 0): AgentWallet {
    this.wallets.set(agentId, new AgentWallet(agentId));
    this.append(this.wallets.get(agentId)!);
    if (initialBalance > 0) this.credit(agentId, initialBalance, "initial_balance");
    return this.wallets.get(agentId)!;
  }

  wallet(agentId: string, capabilityId: string | null = null): AgentWallet {
    this.require("wallet:read", agentId, capabilityId);
    if (!this.wallets.has(agentId)) this.wallets.set(agentId, new AgentWallet(agentId));
    return this.wallets.get(agentId)!;
  }

  charge(agentId: string, amount: number, reason: string, capabilityId: string | null = null): PaymentReceipt {
    this.require("wallet:debit", agentId, capabilityId);
    const wallet = this.wallets.get(agentId) ?? new AgentWallet(agentId);
    if (wallet.balance < amount) throw new Error("insufficient wallet balance");
    const receipt = receiptFor(wallet, amount, reason, "debit");
    const updated = new AgentWallet(agentId, wallet.balance - amount, wallet.held_tokens, wallet.pending_payments, [...wallet.settled_payments, receipt]);
    this.wallets.set(agentId, updated);
    this.append(updated);
    return receipt;
  }

  credit(agentId: string, amount: number, reason: string, capabilityId: string | null = null): PaymentReceipt {
    this.require("wallet:credit", agentId, capabilityId);
    const wallet = this.wallets.get(agentId) ?? new AgentWallet(agentId);
    const receipt = receiptFor(wallet, amount, reason, "credit");
    const updated = new AgentWallet(agentId, wallet.balance + amount, wallet.held_tokens, wallet.pending_payments, [...wallet.settled_payments, receipt]);
    this.wallets.set(agentId, updated);
    this.append(updated);
    return receipt;
  }

  balance(agentId: string, capabilityId: string | null = null): number {
    return this.wallet(agentId, capabilityId).balance;
  }

  holdToken(agentId: string, tokenId: string): void {
    const wallet = this.wallets.get(agentId) ?? new AgentWallet(agentId);
    const tokens = new Set(wallet.held_tokens);
    tokens.add(tokenId);
    const updated = new AgentWallet(agentId, wallet.balance, tokens, wallet.pending_payments, wallet.settled_payments);
    this.wallets.set(agentId, updated);
    this.append(updated);
  }

  private require(action: string, target: string, capabilityId: string | null): void {
    const capId = capabilityId ?? this.capabilityId;
    if (this.gate === null) return;
    const decision = this.gate.authorizeAction({ kind: action, target_id: target, params: {}, capability_id: capId } as Action, "wallet", null, capId);
    if (!decision.allowed) throw new Error(decision.reason);
  }

  private append(wallet: AgentWallet): void {
    if (this.path === null) return;
    mkdirSync(dirname(this.path), { recursive: true });
    appendFileSync(this.path, `${JSON.stringify({ op: "upsert", ts: utcNow(), wallet: wallet.toJson() })}\n`, "utf8");
  }

  private load(): void {
    if (this.path === null || !existsSync(this.path)) return;
    for (const line of readFileSync(this.path, "utf8").split(/\r?\n/u)) {
      if (line.trim() === "") continue;
      const row = JSON.parse(line) as { op?: string; wallet?: AgentWalletJson };
      if (row.op === "upsert" && row.wallet !== undefined) {
        const wallet = AgentWallet.fromJson(row.wallet);
        this.wallets.set(wallet.agent_id, wallet);
      }
    }
  }
}

export class X402WalletProviderShim implements WalletProvider {
  /** Production boundary: attach x402/Coinbase payment authorization, settle the provider receipt, and persist proof. */
  charge(_agentId: string, _amount: number, _reason: string): PaymentReceipt {
    throw new Error("x402/Coinbase wallet integration is intentionally not implemented in the lab");
  }

  credit(_agentId: string, _amount: number, _reason: string): PaymentReceipt {
    throw new Error("x402/Coinbase wallet integration is intentionally not implemented in the lab");
  }

  balance(_agentId: string): number {
    throw new Error("x402/Coinbase wallet integration is intentionally not implemented in the lab");
  }
}

function receiptFor(wallet: AgentWallet, amount: number, reason: string, direction: "debit" | "credit"): PaymentReceipt {
  return { receipt_id: `pay_${String(wallet.settled_payments.length + 1).padStart(6, "0")}`, agent_id: wallet.agent_id, amount, reason, ts: utcNow(), direction, provider: "mock" };
}

