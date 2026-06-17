import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import { McpfsPermissionDenied, V0Runtime } from "../src/index.js";

function tempConfig(): Record<string, unknown> {
  const dir = mkdtempSync(join(tmpdir(), "v0-runtime-"));
  return {
    __base_dir__: dir,
    identity: { agent_id: "agent:test", default_subject: "agent:test" },
    gate: {
      alg: "HS256",
      signing_key: "v0-runtime-demo-signing-key-32!!",
      issuer_registry: [{ iss: "issuer:test", kid: "kid1", alg: "HS256", verifying_key: "v0-runtime-demo-signing-key-32!!" }],
      revocation_store: { kind: "file", path: "revocations.jsonl" },
    },
    memory: { db_path: "memory.json", vector_index_path: "vectors.json", vector_dim: 16 },
    audit: { event_log_path: "events.jsonl" },
    adapters: [{ kind: "Fixture" }],
    runtime: { issue_default_capability: true },
  };
}

function boot(): V0Runtime {
  return V0Runtime.boot(tempConfig());
}

function memoryCap(runtime: V0Runtime, actions: string[]): string {
  return runtime.issueCapability({ adapter: "memory", allowed_actions: actions, granted_capabilities: actions }).token_id;
}

function toolCap(runtime: V0Runtime): string {
  return runtime.issueCapability({
    adapter: "fixture",
    allowed_actions: ["draft_reply"],
    granted_capabilities: ["triage:write_draft"],
    target_ids: ["msg_v0_001"],
  }).token_id;
}

describe("V0Runtime", () => {
  test("boots from minimal config", () => {
    const runtime = V0Runtime.boot({ __base_dir__: mkdtempSync(join(tmpdir(), "v0-min-")) });
    expect(runtime.status().ready).toBe(true);
    expect(runtime.ls("/")).toContain("memory");
    runtime.shutdown();
  });

  test("boots from rich config", () => {
    const runtime = boot();
    expect(runtime.status().gate["revocation_store"]).toBe("file");
    expect(runtime.adapterNames).toEqual(["fixture"]);
    runtime.shutdown();
  });

  test("status returns required keys", () => {
    const runtime = boot();
    expect(Object.keys(runtime.status()).sort()).toEqual(["gate", "identity", "issuer_registry", "mcpfs", "memory", "ready", "runtime"]);
    runtime.shutdown();
  });

  test("shutdown is idempotent", () => {
    const runtime = boot();
    runtime.shutdown();
    runtime.shutdown();
    expect(runtime.status().ready).toBe(false);
  });

  test("memory write requires capability", () => {
    const runtime = boot();
    expect(() => runtime.insertMemoryFact({ subject: "a", predicate: "b", object_value: "c", capability_id: "missing" })).toThrow();
    runtime.shutdown();
  });

  test("memory insert and as-of read succeed", () => {
    const runtime = boot();
    const write = memoryCap(runtime, ["memory:write"]);
    const read = memoryCap(runtime, ["memory:read"]);
    const result = runtime.insertMemoryFact({ subject: "alice", predicate: "works_at", object_value: "Acme", capability_id: write });
    const fact = result["fact"] as Record<string, unknown>;
    expect(runtime.queryMemoryAsOfValid(String(fact["valid_from"]), read)[0]?.subject).toBe("alice");
    runtime.shutdown();
  });

  test("memory read rejects write-only capability", () => {
    const runtime = boot();
    const write = memoryCap(runtime, ["memory:write"]);
    const result = runtime.insertMemoryFact({ subject: "alice", predicate: "works_at", object_value: "Acme", capability_id: write });
    const fact = result["fact"] as Record<string, unknown>;
    expect(() => runtime.queryMemoryAsOfValid(String(fact["valid_from"]), write)).toThrow();
    runtime.shutdown();
  });

  test("tool invocation requires capability", () => {
    const runtime = boot();
    expect(() => runtime.invokeTool("triage.draft_reply", { target_id: "msg_v0_001" })).toThrow(McpfsPermissionDenied);
    runtime.shutdown();
  });

  test("tool invocation with capability succeeds and audits", () => {
    const runtime = boot();
    const result = runtime.invokeTool("triage.draft_reply", { target_id: "msg_v0_001" }, toolCap(runtime));
    expect(result["ok"]).toBe(true);
    expect(String(runtime.read("/events/recent"))).toContain("mcpfs_tool_invoke_granted");
    runtime.shutdown();
  });

  test("middleware uses same gate", () => {
    const runtime = boot();
    expect(runtime.interceptTool("draft_reply", { target_id: "msg_v0_001" }, toolCap(runtime)).allowed).toBe(true);
    expect(runtime.interceptTool("send_reply", { target_id: "msg_v0_001" }, toolCap(runtime)).allowed).toBe(false);
    runtime.shutdown();
  });

  test("restart preserves revocations", () => {
    const config = tempConfig();
    const runtime = V0Runtime.boot(config);
    const cap = memoryCap(runtime, ["memory:write"]);
    runtime.gate.revoke(cap, "test");
    runtime.shutdown();
    const restarted = V0Runtime.boot(config);
    expect(restarted.revocationStore.is_revoked(cap)).toBe(true);
    restarted.shutdown();
  });

  test("restart preserves event log", () => {
    const config = tempConfig();
    const runtime = V0Runtime.boot(config);
    runtime.invokeTool("triage.draft_reply", { target_id: "msg_v0_001" }, toolCap(runtime));
    runtime.shutdown();
    const restarted = V0Runtime.boot(config);
    expect(restarted.status().runtime["events"]).toBeGreaterThan(0);
    restarted.shutdown();
  });

  test("misconfig fails fast", () => {
    const config = tempConfig();
    (config["gate"] as Record<string, unknown>)["alg"] = "BAD";
    expect(() => V0Runtime.boot(config)).toThrow(/unsupported gate\.alg/u);
  });
});
