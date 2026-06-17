import { rmSync, existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { McpfsPermissionDenied, V0Runtime } from "../src/index.js";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "../..");
const configPath = resolve(root, "v0_runtime_config.example.yaml");
const dataDir = resolve(root, "data/v0_runtime");

if (existsSync(dataDir)) rmSync(dataDir, { recursive: true, force: true });

const runtime = V0Runtime.boot(V0Runtime.loadConfig(configPath));

try {
  stageA();
  stageB();
  const fact = stageC();
  stageD();
  stageE(fact);
  console.log("=== status ===");
  console.log(JSON.stringify(runtime.status(), null, 2));
} finally {
  runtime.shutdown();
}

function stageA(): void {
  console.log("Stage A: Capability and issuer setup");
  const status = runtime.status();
  console.log(JSON.stringify({
    gate: status.gate,
    issuer_registry: status.issuer_registry,
    revocation_store_kind: runtime.revocationStoreKind,
  }, null, 2));
  pass(Boolean(status.gate["token_count"]) && runtime.revocationStoreKind === "file", "gate config, issuer registry, and revocation store are wired");
}

function stageB(): void {
  console.log("Stage B: mcpfs walk");
  const entries = runtime.mcpfs.walk("/", 2);
  for (const entry of entries.slice(0, 32)) {
    console.log(`  ${entry.type.padEnd(4)} ${entry.path}`);
  }
  const paths = new Set(entries.map((entry) => entry.path));
  pass(["/tools", "/memory", "/capabilities", "/events"].every((path) => paths.has(path)), "namespace exposes core subtrees");
}

function stageC(): Record<string, unknown> {
  console.log("Stage C: Memory write through /memory/insert");
  const cap = runtime.issueCapability({
    adapter: "memory",
    allowed_actions: ["memory:write"],
    granted_capabilities: ["memory:write"],
  });
  const result = runtime.insertMemoryFact({
    subject: "customer:acme",
    predicate: "needs",
    object_value: { request: "account export review", priority: "high" },
    capability_id: cap.token_id,
    fact_id: "fact_v0_customer_need",
  });
  console.log(JSON.stringify(result, null, 2));
  const fact = result["fact"] as Record<string, unknown>;
  pass(result["ok"] === true && fact["fact_id"] === "fact_v0_customer_need", "capability-bounded memory write succeeded");
  return fact;
}

function stageD(): void {
  console.log("Stage D: Tool invocation through runtime gate");
  let denied = false;
  try {
    runtime.invokeTool("triage.draft_reply", { target_id: "msg_v0_001" });
  } catch (error) {
    if (error instanceof McpfsPermissionDenied) denied = true;
    else throw error;
  }
  const cap = runtime.issueCapability({
    adapter: "fixture",
    allowed_actions: ["draft_reply"],
    granted_capabilities: ["triage:write_draft"],
    target_ids: ["msg_v0_001"],
  });
  const result = runtime.invokeTool("triage.draft_reply", { target_id: "msg_v0_001", tone: "careful" }, cap.token_id);
  console.log(JSON.stringify(result, null, 2));
  const events = String(runtime.read("/events/recent"));
  console.log("audit tail:");
  for (const line of events.trim().split(/\r?\n/u).slice(-6)) console.log(`  ${line}`);
  pass(denied && result["ok"] === true && events.includes("mcpfs_tool_invoke_granted"), "gate enforced denial and grant with audit trail");
}

function stageE(fact: Record<string, unknown>): void {
  console.log("Stage E: Bitemporal query through mcpfs");
  const cap = runtime.issueCapability({
    adapter: "memory",
    allowed_actions: ["memory:read"],
    granted_capabilities: ["memory:read"],
  });
  const rows = runtime.queryMemoryAsOfValid(String(fact["valid_from"]), cap.token_id);
  console.log(JSON.stringify(rows, null, 2));
  pass(rows.some((row) => row.fact_id === fact["fact_id"]), `/memory/as-of/valid/${String(fact["valid_from"])} returns inserted fact`);
}

function pass(ok: boolean, message: string): void {
  console.log(`${ok ? "PASS" : "FAIL"}: ${message}`);
  if (!ok) throw new Error(message);
}
