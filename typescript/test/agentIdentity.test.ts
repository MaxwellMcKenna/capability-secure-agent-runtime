import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import { AgentIdentity, AgentIdentityStore, canonicalJson, ed25519PublicKeyFromSeed } from "../src/agentIdentity.js";
import { IntroductionService } from "../src/agentIntroduction.js";
import { MockWalletProvider, X402WalletProviderShim } from "../src/agentWallet.js";
import { CapabilityGate } from "../src/capabilities.js";

const SEED_A = Buffer.from("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "hex");
const SEED_B = Buffer.from("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "hex");
const SEED_C = Buffer.from("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7", "hex");

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), "agent-identity-"));
  const gate = new CapabilityGate(Buffer.from("identity-test-signing-key-32!!"));
  const admin = gate.issue({ subject: "agent:admin", adapter: "*", allowed_actions: ["identity:create", "identity:rotate", "identity:attest", "wallet:read", "wallet:debit", "wallet:credit", "read", "write"] });
  const store = new AgentIdentityStore(join(dir, "ids.jsonl"), { gate, adminCapabilityId: admin.token_id });
  const principal = store.createAgent({ agent_id: "agent:principal", display_name: "Principal", private_key: SEED_A });
  const worker = store.createAgent({ agent_id: "agent:worker", display_name: "Worker", private_key: SEED_B, default_audience: "fixture" });
  const sub = store.createAgent({ agent_id: "agent:sub", display_name: "Sub", private_key: SEED_C });
  return { dir, gate, cap: admin.token_id, store, principal, worker, sub };
}

function withFixture(fn: (fx: ReturnType<typeof fixture>) => void) {
  const fx = fixture();
  try {
    fn(fx);
  } finally {
    rmSync(fx.dir, { recursive: true, force: true });
  }
}

describe("AgentIdentity", () => {
  test("create and lookup", () => withFixture(({ store, worker }) => {
    expect(store.lookup(worker.agent_id)?.public_key.toString("hex")).toBe(ed25519PublicKeyFromSeed(SEED_B).toString("hex"));
  }));

  test("reloads JSONL", () => withFixture(({ dir, gate, cap, worker }) => {
    const reloaded = new AgentIdentityStore(join(dir, "ids.jsonl"), { gate, adminCapabilityId: cap });
    expect(reloaded.lookup(worker.agent_id)?.display_name).toBe("Worker");
  }));

  test("public JSON omits private key", () => withFixture(({ worker }) => {
    expect(worker.publicJson().private_key).toBeUndefined();
  }));

  test("create requires capability", () => {
    const dir = mkdtempSync(join(tmpdir(), "agent-identity-"));
    try {
      const store = new AgentIdentityStore(join(dir, "ids.jsonl"), { gate: new CapabilityGate() });
      expect(() => store.createAgent({ agent_id: "agent:x", display_name: "X" })).toThrow(/capability/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("key rotation keeps history", () => withFixture(({ store, worker }) => {
    const rotated = store.rotateKey(worker.agent_id, { new_private_key: SEED_C });
    expect(rotated.key_history.at(-1)?.public_key).toBe(ed25519PublicKeyFromSeed(SEED_B).toString("hex"));
  }));

  test("attestation issues and verifies", () => withFixture(({ store, principal, worker }) => {
    const record = store.attest(principal.agent_id, worker.agent_id, "authorized_by");
    expect(store.verifyAttestation(record)).toBe(true);
  }));

  test("tampered attestation fails", () => withFixture(({ store, principal, worker }) => {
    const record = store.attest(principal.agent_id, worker.agent_id, "authorized_by");
    expect(store.verifyAttestation({ ...record, claim: "paid_by" })).toBe(false);
  }));

  test("introduction request verifies", () => withFixture(({ gate, store, worker }) => {
    const intro = new IntroductionService(store, gate);
    expect(intro.verifyRequest(intro.makeRequest(worker.agent_id, { adapter: "fixture" }))).toEqual([true, "ok"]);
  }));

  test("introduction response verifies", () => withFixture(({ gate, store, principal, worker }) => {
    const intro = new IntroductionService(store, gate);
    const response = intro.respond(principal.agent_id, intro.makeRequest(worker.agent_id, { adapter: "fixture" }));
    expect(intro.verifyResponse(response)).toEqual([true, "ok"]);
  }));

  test("accepted introduction mints capability", () => withFixture(({ gate, store, principal, worker }) => {
    const intro = new IntroductionService(store, gate);
    const response = intro.respond(principal.agent_id, intro.makeRequest(worker.agent_id, { adapter: "fixture", allowed_actions: ["read"], target_ids: ["doc"] }));
    expect(response.capability_token).not.toBeNull();
    expect(gate.authorizeAction({ kind: "read", target_id: "doc", capability_id: response.capability_token!.token_id }, "fixture", null, response.capability_token!.token_id).allowed).toBe(true);
  }));

  test("rejected introduction does not mint", () => withFixture(({ gate, store, principal, worker }) => {
    const intro = new IntroductionService(store, gate);
    const response = intro.respond(principal.agent_id, intro.makeRequest(worker.agent_id, { adapter: "fixture" }), { accept: false });
    expect(response.capability_token).toBeNull();
  }));

  test("attenuates to subagent", () => withFixture(({ gate, store, principal, worker, sub }) => {
    const intro = new IntroductionService(store, gate);
    const response = intro.respond(principal.agent_id, intro.makeRequest(worker.agent_id, { adapter: "fixture", allowed_actions: ["read", "write"] }));
    const token = intro.attenuateToSubagent(worker.agent_id, sub.agent_id, response.capability_token!.token_id, { allowed_actions: ["read"] });
    expect(token.subject).toBe(sub.agent_id);
    expect(token.allowed_actions).toEqual(["read"]);
  }));

  test("wallet credit debit balance", () => withFixture(({ dir, gate, cap, worker }) => {
    const wallet = new MockWalletProvider(join(dir, "wallets.jsonl"), gate, cap);
    wallet.credit(worker.agent_id, 100, "fund");
    wallet.charge(worker.agent_id, 40, "spend");
    expect(wallet.balance(worker.agent_id)).toBe(60);
  }));

  test("x402 shim is a boundary", () => {
    expect(() => new X402WalletProviderShim().balance("agent:x")).toThrow(/x402/);
  });

  test("canonical JSON matches Python fixture", () => {
    expect(canonicalJson({ b: ["x", "y"], a: null })).toBe('{"a":null,"b":["x","y"]}');
  });

  test("identity JSON round trips", () => withFixture(({ worker }) => {
    const restored = AgentIdentity.fromJson(worker.toJson());
    expect(restored.publicJson()).toEqual(worker.publicJson());
  }));
});

