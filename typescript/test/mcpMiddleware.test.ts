import { describe, expect, test } from "vitest";
import { ActionDefinition, ActionRegistry, CapabilityGate } from "../src/capabilities.js";
import {
  CapabilityMiddleware,
  ToolCallRequest,
  extractCapabilityId,
} from "../src/mcpMiddleware.js";

const KEY = Buffer.from("test-signing-key-32-bytes-long!!");

function def(kind: string, options: { reversible?: boolean } = {}): ActionDefinition {
  return { kind, reversible: options.reversible ?? true };
}

function registry(...definitions: ActionDefinition[]): ActionRegistry {
  const actionRegistry = new ActionRegistry();
  actionRegistry.registerAll(definitions);
  return actionRegistry;
}

function gate(): CapabilityGate {
  return new CapabilityGate(KEY);
}

function issue(
  capabilityGate: CapabilityGate,
  options: { allowed_actions?: string[]; target_ids?: string[] | null; caveats?: string[] } = {},
): string {
  return capabilityGate.issue({
    subject: "agent:mcp-test",
    adapter: "mcp-fixture",
    allowed_actions: options.allowed_actions ?? ["read"],
    target_ids: options.target_ids,
    caveats: options.caveats ?? [],
  }).token_id;
}

function middleware(
  capabilityGate: CapabilityGate,
  actionRegistry: ActionRegistry = registry(def("read")),
  auditEmitter?: (kind: string, payload: Record<string, unknown>) => void,
): CapabilityMiddleware {
  return new CapabilityMiddleware({
    gate: capabilityGate,
    registry: actionRegistry,
    adapter_name: "mcp-fixture",
    audit_emitter: auditEmitter,
  });
}

function call(
  name = "read",
  options: { target_id?: string | null; capability_id?: string | null; arguments?: Record<string, unknown> } = {},
): ToolCallRequest {
  const args = { ...(options.arguments ?? {}) };
  if (options.target_id !== undefined && options.target_id !== null) args["target_id"] = options.target_id;
  return { name, arguments: args, capability_id: options.capability_id };
}

describe("CapabilityMiddleware", () => {
  test("single tool call allowed when token authorizes action", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { target_ids: ["doc_1"] });
    const response = middleware(capabilityGate).intercept(call("read", { target_id: "doc_1", capability_id: capId }));
    expect(response.allowed).toBe(true);
    expect(response.result).toBeNull();
    expect(response.denial).toBeNull();
    expect(response.decision_payload).toEqual([
      { allowed: true, reason: "ok", action_kind: "read", action_target: "doc_1", token_id: capId, caveat: null },
    ]);
  });

  test("single tool call denied when capability id missing", () => {
    const response = middleware(gate()).intercept(call("read", { capability_id: null }));
    expect(response.allowed).toBe(false);
    expect(response.result).toBeNull();
    expect(response.denial).not.toBeNull();
    expect(response.decision_payload[0]!.reason).toBe("no capability presented");
    expect(response.decision_payload[0]!.token_id).toBeNull();
  });

  test("single tool call denied when capability id unknown", () => {
    const response = middleware(gate()).intercept(call("read", { capability_id: "cap_unknown" }));
    expect(response.allowed).toBe(false);
    expect(response.decision_payload[0]!.reason).toBe("unknown capability");
    expect(response.decision_payload[0]!.token_id).toBe("cap_unknown");
    expect(response.denial?.["error"]).toBe("capability_denied");
  });

  test("single tool call denied when token excludes action kind", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["read"] });
    const response = middleware(capabilityGate, registry(def("read"), def("write"))).intercept(call("write", { capability_id: capId }));
    expect(response.allowed).toBe(false);
    expect(response.decision_payload[0]!.reason).toContain("not in allowed_actions");
    expect(response.decision_payload[0]!.action_kind).toBe("write");
  });

  test("single tool call denied when no_irreversible caveat blocks", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["delete"], caveats: ["no_irreversible"] });
    const response = middleware(capabilityGate, registry(def("delete", { reversible: false }))).intercept(call("delete", { capability_id: capId }));
    expect(response.allowed).toBe(false);
    expect(response.decision_payload[0]!.caveat).toBe("no_irreversible");
    expect(response.decision_payload[0]!.reason).toContain("reversible=False");
  });

  test("single tool call denied when target restriction excludes target", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { target_ids: ["doc_1"] });
    const response = middleware(capabilityGate).intercept(call("read", { target_id: "doc_2", capability_id: capId }));
    expect(response.allowed).toBe(false);
    expect(response.decision_payload[0]!.action_target).toBe("doc_2");
    expect(response.decision_payload[0]!.reason).toContain("not in capability target_ids");
  });

  test("targetless tool call denied under target scoped token", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { target_ids: ["doc_1"] });
    const response = middleware(capabilityGate).intercept(call("read", { target_id: null, capability_id: capId }));
    expect(response.allowed).toBe(false);
    expect(response.decision_payload[0]!.action_target).toBeNull();
    expect(response.decision_payload[0]!.reason).toContain("targetless action");
  });

  test("batch all or nothing denies all responses when one call fails", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { target_ids: ["doc_1", "doc_2"] });
    const responses = middleware(capabilityGate, registry(def("read"), def("write"))).interceptBatch([
      call("read", { target_id: "doc_1", capability_id: capId }),
      call("write", { target_id: "doc_1", capability_id: capId }),
      call("read", { target_id: "doc_2", capability_id: capId }),
    ]);
    expect(responses.map((response) => response.allowed)).toEqual([false, false, false]);
    expect(responses.every((response) => response.result === null)).toBe(true);
    const reasons = responses.map((response) => response.decision_payload[0]!.reason);
    expect(reasons[1]).toContain("not in allowed_actions");
    expect(reasons[0]).toContain("batch denied because another action failed");
    expect(reasons[2]).toContain("batch denied because another action failed");
  });

  test("batch all allowed authorizes all responses with decision payloads", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["read", "write", "archive"], target_ids: ["doc_1", "doc_2", "doc_3"] });
    const responses = middleware(capabilityGate, registry(def("read"), def("write"), def("archive"))).interceptBatch([
      call("read", { target_id: "doc_1", capability_id: capId }),
      call("write", { target_id: "doc_2", capability_id: capId }),
      call("archive", { target_id: "doc_3", capability_id: capId }),
    ]);
    expect(responses.map((response) => response.allowed)).toEqual([true, true, true]);
    expect(responses.map((response) => response.denial)).toEqual([null, null, null]);
    expect(responses.map((response) => response.decision_payload[0]!.reason)).toEqual(["ok", "ok", "ok"]);
  });

  test("max_actions caveat enforced at batch level", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { caveats: ["max_actions:2"] });
    const responses = middleware(capabilityGate).interceptBatch([
      call("read", { target_id: "doc_1", capability_id: capId }),
      call("read", { target_id: "doc_2", capability_id: capId }),
      call("read", { target_id: "doc_3", capability_id: capId }),
    ]);
    expect(responses.map((response) => response.allowed)).toEqual([false, false, false]);
    expect(responses.every((response) => response.decision_payload[0]!.caveat === "max_actions:2")).toBe(true);
    expect(responses.every((response) => response.decision_payload[0]!.reason.includes("exceeded (3 > 2)"))).toBe(true);
  });

  test("audit emitter invoked for grants and denials with cycle fields", () => {
    const events: Array<[string, Record<string, unknown>]> = [];
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { target_ids: ["doc_1"] });
    const subject = middleware(capabilityGate, registry(def("read")), (kind, payload) => events.push([kind, payload]));
    expect(subject.intercept(call("read", { target_id: "doc_1", capability_id: capId })).allowed).toBe(true);
    expect(subject.intercept(call("read", { capability_id: null })).allowed).toBe(false);
    expect(events.map(([kind]) => kind)).toEqual(["capability_granted", "capability_denied"]);
    expect(String(events[0]![1]["cycle_id"])).toMatch(/^mcp_/);
    expect(events[0]![1]["plan_name"]).toBe("mcp_tool:read");
    expect(events[0]![1]["adapter"]).toBe("mcp-fixture");
    expect(Array.isArray(events[0]![1]["decisions"])).toBe(true);
    expect(String(events[1]![1]["cycle_id"])).toMatch(/^mcp_/);
    expect(events[1]![1]["denial_summary"]).toBeTruthy();
  });

  test("extractCapabilityId pulls from all accepted shapes", () => {
    expect(extractCapabilityId({ capability_id: "cap_top" })).toBe("cap_top");
    expect(extractCapabilityId({ _meta: { capability_id: "cap_meta" } })).toBe("cap_meta");
    expect(extractCapabilityId({ ocap: { capability_id: "cap_ocap" } })).toBe("cap_ocap");
    expect(extractCapabilityId({ arguments: { _meta: { capability_id: "cap_full_call" } } })).toBe("cap_full_call");
  });

  test("ToolCallRequest nested shapes are accepted by intercept", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { target_ids: ["doc_1"] });
    expect(middleware(capabilityGate).intercept({ name: "read", arguments: { target_id: "doc_1", _meta: { capability_id: capId } } }).allowed).toBe(true);
    expect(middleware(capabilityGate).intercept({ name: "read", arguments: { target_id: "doc_1", ocap: { capability_id: capId } } }).allowed).toBe(true);
  });

  test("extension descriptor returns exact SEP dict", () => {
    expect(CapabilityMiddleware.extensionDescriptor()).toEqual({
      "org.agent-environment-lab/ocap": {
        version: "0.1",
        caveat_profile: "base",
        binding: "tool-call-capability-id",
      },
    });
  });
});
