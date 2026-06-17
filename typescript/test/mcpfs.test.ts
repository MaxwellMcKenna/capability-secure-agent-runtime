import { describe, expect, test } from "vitest";
import {
  CapabilityGate,
  McpfsEvent,
  McpfsPermissionDenied,
  MemoryAdapter,
  buildMcpfsNamespace,
  defaultTriageDefinitions,
  normalizePath,
} from "../src/index.js";

const KEY = Buffer.from("test-signing-key-32-bytes-long!!");

function setup() {
  const gate = new CapabilityGate(KEY);
  const memory = new MemoryAdapter();
  const token = gate.issue({
    subject: "agent:local",
    adapter: "mcpfs",
    allowed_actions: ["memory:write"],
    granted_capabilities: ["memory:write"],
  });
  const toolToken = gate.issue({
    subject: "agent:local",
    adapter: "fixture",
    allowed_actions: ["draft_reply"],
    granted_capabilities: ["triage:write_draft"],
    target_ids: ["msg_1"],
  });
  const events: McpfsEvent[] = [];
  const fs = buildMcpfsNamespace({
    gate,
    memory,
    events,
    capabilities: [token, toolToken],
    actionDefinitions: defaultTriageDefinitions(),
  });
  return { fs, gate, memory, token, toolToken, events };
}

describe("mcpfs namespace", () => {
  test("normalizes paths", () => {
    expect(normalizePath("tools/../memory/./notes/today.md")).toBe("/memory/notes/today.md");
  });

  test("root exposes canonical directories", () => {
    const { fs } = setup();
    expect(fs.ls("/")).toEqual([
      "actions",
      "adapters",
      "agents",
      "capabilities",
      "events",
      "memory",
      "meta",
      "policies",
      "tools",
      "verifiers",
    ]);
  });

  test("tools list includes triage actions", () => {
    const { fs } = setup();
    expect(fs.ls("/tools")).toContain("triage.draft_reply");
    expect(fs.ls("/tools")).toContain("triage.send_reply");
  });

  test("tool manifest matches Python shape", () => {
    const { fs } = setup();
    const manifest = JSON.parse(String(fs.cat("/tools/triage.draft_reply/manifest.json")));
    expect(manifest.action_kind).toBe("draft_reply");
    expect(manifest.capability_required.required_capabilities).toEqual(["triage:write_draft"]);
  });

  test("capability token is readable by token id", () => {
    const { fs, token } = setup();
    expect(fs.ls("/capabilities")).toContain(token.token_id);
    expect(JSON.parse(String(fs.cat(`/capabilities/${token.token_id}`))).token_id).toBe(token.token_id);
  });

  test("memory write without capability is denied", () => {
    const { fs } = setup();
    expect(() => fs.write("/memory/notes/today.md", "no")).toThrow(McpfsPermissionDenied);
  });

  test("memory write with capability succeeds", () => {
    const { fs, memory, token } = setup();
    fs.write("/memory/notes/today.md", "yes", token.token_id);
    expect(memory.readNote("today.md")).toBe("yes");
    expect(String(fs.cat("/memory/notes/today.md"))).toBe("yes");
  });

  test("revoked memory capability is denied", () => {
    const { fs, gate, token } = setup();
    gate.revoke(token.token_id, "test");
    expect(() => fs.write("/memory/notes/today.md", "no", token.token_id)).toThrow(/revoked/u);
  });

  test("events recent records grants and denials", () => {
    const { fs, token } = setup();
    try {
      fs.write("/memory/notes/today.md", "no");
    } catch {
      // expected
    }
    fs.write("/memory/notes/today.md", "yes", token.token_id);
    const recent = String(fs.cat("/events/recent"));
    expect(recent).toContain("mcpfs_write_denied");
    expect(recent).toContain("mcpfs_write_granted");
  });

  test("events kinds directory filters by kind", () => {
    const { fs, token } = setup();
    fs.write("/memory/notes/today.md", "yes", token.token_id);
    expect(fs.ls("/events/kinds")).toContain("mcpfs_write_granted");
    expect(String(fs.cat("/events/kinds/mcpfs_write_granted"))).toContain("/memory/notes/today.md");
  });

  test("tool invoke without capability is denied", () => {
    const { fs } = setup();
    expect(() => fs.write("/tools/triage.draft_reply/invoke", '{"target_id":"msg_1"}')).toThrow(McpfsPermissionDenied);
  });

  test("tool invoke with capability succeeds", () => {
    const { fs, toolToken } = setup();
    fs.write("/tools/triage.draft_reply/invoke", '{"target_id":"msg_1"}', toolToken.token_id);
    const result = JSON.parse(String(fs.cat("/tools/triage.draft_reply/invoke"))).last_result;
    expect(result.ok).toBe(true);
    expect(result.action_kind).toBe("draft_reply");
  });

  test("policies are markdown files", () => {
    const { fs } = setup();
    expect(fs.ls("/policies")).toContain("keep_plan_bounded.md");
    expect(String(fs.cat("/policies/keep_plan_bounded.md"))).toContain("# keep_plan_bounded");
  });

  test("meta files are byte-compatible logical JSON", () => {
    const { fs } = setup();
    expect(JSON.parse(String(fs.cat("/meta/gate.json"))).type).toBe("CapabilityGate");
    expect(JSON.parse(String(fs.cat("/meta/runtime.json"))).adapter_count).toBe(1);
  });

  test("manifest walk includes meta gate", () => {
    const { fs } = setup();
    expect(fs.walk("/", 2).map((entry) => entry.path)).toContain("/meta/gate.json");
  });
});
