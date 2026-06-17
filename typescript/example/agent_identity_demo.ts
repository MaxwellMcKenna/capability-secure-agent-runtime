import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AgentIdentityStore } from "../src/agentIdentity.js";
import { IntroductionService } from "../src/agentIntroduction.js";
import { MockWalletProvider } from "../src/agentWallet.js";
import { CapabilityGate } from "../src/capabilities.js";

const dir = mkdtempSync(join(tmpdir(), "agent-identity-demo-"));

try {
  const gate = new CapabilityGate(Buffer.from("agent-identity-demo-key-32-bytes"));
  const admin = gate.issue({
    subject: "agent:lab/principal",
    adapter: "*",
    allowed_actions: ["identity:create", "identity:rotate", "identity:attest", "wallet:read", "wallet:debit", "wallet:credit", "triage:read", "triage:write"],
  });
  const store = new AgentIdentityStore(join(dir, "identities.jsonl"), { gate, adminCapabilityId: admin.token_id });
  const wallet = new MockWalletProvider(join(dir, "wallets.jsonl"), gate, admin.token_id);
  const principal = store.createAgent({ agent_id: "agent:lab/principal", display_name: "Principal" });
  const worker = store.createAgent({ agent_id: "agent:lab/worker", display_name: "Triage Worker", wallet_address: "mock:worker", default_audience: "fixture" });
  const subagent = store.createAgent({ agent_id: "agent:lab/subagent", display_name: "Worker Subagent", default_audience: "fixture" });
  wallet.createWallet(worker.agent_id);
  wallet.credit(worker.agent_id, 250_000, "demo funding");
  const attestation = store.attest(principal.agent_id, worker.agent_id, "authorized_by");
  const intro = new IntroductionService(store, gate);
  const request = intro.makeRequest(worker.agent_id, { adapter: "fixture", allowed_actions: ["triage:read", "triage:write"], target_ids: ["case-001"] });
  const response = intro.respond(principal.agent_id, request);
  if (!response.accepted || response.capability_token === null) throw new Error("introduction rejected");
  const delegated = intro.attenuateToSubagent(worker.agent_id, subagent.agent_id, response.capability_token.token_id, { allowed_actions: ["triage:read"], caveats: ["max_actions:2"] });
  store.rotateKey(worker.agent_id);
  wallet.charge(worker.agent_id, 5_000, "attenuated capability mint");
  console.log("=== identities ===");
  console.log(JSON.stringify(store.listAgents().map((agent) => agent.publicJson()), null, 2));
  console.log("=== attestation verified ===");
  console.log(store.verifyAttestation(attestation));
  console.log("=== introduction accepted ===");
  console.log(response.accepted, response.capability_token.token_id);
  console.log("=== delegated token ===");
  console.log(delegated.token_id);
  console.log("=== wallet ===");
  console.log(JSON.stringify(wallet.wallet(worker.agent_id).toJson(), null, 2));
  console.log("=== audit ===");
  console.log(store.audit(null).map((row) => JSON.stringify(row)).join("\n"));
  console.log("PASS: TypeScript agent identity demo");
} finally {
  rmSync(dir, { recursive: true, force: true });
}

