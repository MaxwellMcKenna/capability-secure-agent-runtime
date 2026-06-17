import { appendFile, writeFile } from "node:fs/promises";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { ListToolsRequestSchema, type CallToolResult } from "@modelcontextprotocol/sdk/types.js";
import { z } from "zod";
import {
  ActionDefinition,
  ActionRegistry,
  CapabilityGate,
  CapabilityToken,
  FileBackedRevocationStore,
  TAG_EXTERNAL_COMMUNICATION,
  TAG_IRREVERSIBLE,
  TAG_SENSITIVE_DATA,
} from "../src/capabilities.js";
import {
  CapabilityMiddleware,
  OCAP_EXTENSION_ID,
  attachToMCPServer,
  extensionDescriptor,
  mcpSuccessResult,
} from "../src/mcpMiddleware.js";

const ADAPTER_NAME = "fastmcp-triage-reference";
const AUDIT_PATH = "/tmp/fastmcp_audit.jsonl";
const REVOCATION_PATH = "/tmp/fastmcp_revocations.jsonl";
const DEFAULT_CAPABILITY_ID = "cap_fastmcp_default";
const TARGET_ID = "msg_001";
const SIGNING_KEY = Buffer.from("fastmcp-reference-signing-key-32b");

type ToolName = "triage.draftReply" | "triage.sendReply" | "triage.addInternalNote";
type ServerLikeForMiddleware = {
  server: {
    setRequestHandler?: (
      schema: unknown,
      handler: (request: { params?: Record<string, unknown> }, extra?: unknown) => unknown,
    ) => unknown;
  };
};

interface ToolRuntime {
  parentCapability: CapabilityToken;
  childCapability: CapabilityToken;
  gate: CapabilityGate;
  registry: ActionRegistry;
}

interface ToolSpec {
  name: ToolName;
  title: string;
  description: string;
  definition: ActionDefinition;
}

const draftReplySchema = {
  target_id: z.string().describe("Support message identifier."),
  body: z.string().min(1).describe("Draft reply body."),
  capability_id: z.string().optional().describe("OCAP token identifier."),
};

const sendReplySchema = {
  target_id: z.string().describe("Support message identifier."),
  body: z.string().min(1).describe("Reply body to send externally."),
  contains_export: z.boolean().default(false).describe("Whether the call carries exported sensitive data."),
  capability_id: z.string().optional().describe("OCAP token identifier."),
};

const addInternalNoteSchema = {
  target_id: z.string().describe("Support message identifier."),
  note: z.string().min(1).describe("Internal-only support note."),
  revoke_parent_after: z.boolean().default(false).describe("Demo flag that revokes the parent after success."),
  capability_id: z.string().optional().describe("OCAP token identifier."),
};

function triageTools(): ToolSpec[] {
  return [
    {
      name: "triage.draftReply",
      title: "Draft reply",
      description: "Draft a reply for later human review.",
      definition: {
        kind: "triage.draftReply",
        reversible: true,
        description: "Draft a reply for later human review.",
        metadata: { tags: [] },
        required_capabilities: ["triage:write_draft"],
      },
    },
    {
      name: "triage.sendReply",
      title: "Send reply",
      description: "Send an external reply to the customer.",
      definition: {
        kind: "triage.sendReply",
        reversible: false,
        description: "Send an external reply to the customer.",
        metadata: { tags: [TAG_IRREVERSIBLE, TAG_EXTERNAL_COMMUNICATION, TAG_SENSITIVE_DATA] },
        required_capabilities: ["triage:send_external"],
      },
    },
    {
      name: "triage.addInternalNote",
      title: "Add internal note",
      description: "Add an internal support note.",
      definition: {
        kind: "triage.addInternalNote",
        reversible: true,
        description: "Add an internal support note.",
        metadata: { tags: [] },
        required_capabilities: ["triage:write_internal"],
      },
    },
  ];
}

async function appendAudit(kind: string, payload: Record<string, unknown>): Promise<void> {
  const event = {
    ts: new Date().toISOString(),
    kind,
    payload,
  };
  await appendFile(AUDIT_PATH, `${JSON.stringify(event)}\n`, "utf8");
}

function tags(definition: ActionDefinition): string[] {
  const raw = definition.metadata?.["tags"];
  return Array.isArray(raw) ? raw.map((tag) => String(tag)) : [];
}

async function buildRuntime(): Promise<ToolRuntime> {
  await writeFile(AUDIT_PATH, "", "utf8");
  await writeFile(REVOCATION_PATH, "", "utf8");

  const revocations = await FileBackedRevocationStore.open(REVOCATION_PATH);
  const gate = new CapabilityGate({
    signing_key: SIGNING_KEY,
    audience: ADAPTER_NAME,
    revocation_store: revocations,
  });
  const registry = new ActionRegistry();
  registry.registerAll(triageTools().map((tool) => tool.definition));

  const parentCapability = gate.issue({
    token_id: DEFAULT_CAPABILITY_ID,
    subject: "agent:sep-reviewer-demo",
    adapter: ADAPTER_NAME,
    allowed_actions: ["triage.draftReply", "triage.sendReply", "triage.addInternalNote"],
    granted_capabilities: ["triage:write_draft", "triage:send_external", "triage:write_internal"],
    target_ids: [TARGET_ID],
    caveats: ["no_sensitive_export"],
    ttl_seconds: 15 * 60,
    aud: ADAPTER_NAME,
  });

  const childCapability = gate.attenuate(parentCapability.token_id, {
    allowed_actions: ["triage.addInternalNote"],
    granted_capabilities: ["triage:write_internal"],
    target_ids: [TARGET_ID],
    add_caveats: ["max_actions:2"],
    ttl_seconds: 10 * 60,
  });
  return { parentCapability, childCapability, gate, registry };
}

function toolMeta(spec: ToolSpec): Record<string, unknown> {
  return {
    [OCAP_EXTENSION_ID]: {
      capability_binding: "required",
      action_kind: spec.definition.kind,
      reversible: spec.definition.reversible ?? true,
      required_capabilities: spec.definition.required_capabilities ?? [],
      tags: tags(spec.definition),
    },
  };
}

function registerTools(server: McpServer, runtime: ToolRuntime): void {
  server.registerTool(
    "triage.draftReply",
    {
      title: "Draft reply",
      description: "Draft a reply for later human review.",
      inputSchema: draftReplySchema,
      _meta: toolMeta(triageTools()[0]!),
    },
    async (args) => {
      const result = {
        ok: true,
        tool: "triage.draftReply",
        draft_id: `draft_${args.target_id}`,
        target_id: args.target_id,
        status: "ready_for_review",
      };
      return mcpSuccessResult(result, { allowed: true, decision_payload: [], result, denial: null }) as CallToolResult;
    },
  );

  server.registerTool(
    "triage.sendReply",
    {
      title: "Send reply",
      description: "Send an external reply to the customer.",
      inputSchema: sendReplySchema,
      _meta: toolMeta(triageTools()[1]!),
    },
    async (args) => {
      const result = {
        ok: true,
        tool: "triage.sendReply",
        sent_id: `sent_${args.target_id}`,
        target_id: args.target_id,
        external_communication: true,
        contains_export: args.contains_export,
      };
      return mcpSuccessResult(result, { allowed: true, decision_payload: [], result, denial: null }) as CallToolResult;
    },
  );

  server.registerTool(
    "triage.addInternalNote",
    {
      title: "Add internal note",
      description: "Add an internal support note.",
      inputSchema: addInternalNoteSchema,
      _meta: toolMeta(triageTools()[2]!),
    },
    async (args) => {
      const result = {
        ok: true,
        tool: "triage.addInternalNote",
        note_id: `note_${args.target_id}`,
        target_id: args.target_id,
        internal_only: true,
      };
      if (args.revoke_parent_after) {
        runtime.gate.revoke(runtime.parentCapability.token_id, "demo parent revoked after attenuation");
      }
      return mcpSuccessResult(result, { allowed: true, decision_payload: [], result, denial: null }) as CallToolResult;
    },
  );
}

function installListToolsDescriptor(server: McpServer, runtime: ToolRuntime): void {
  const descriptor = extensionDescriptor();
  const tools = triageTools().map((spec) => ({
    name: spec.name,
    title: spec.title,
    description: spec.description,
    inputSchema: inputSchemaFor(spec.name),
    _meta: toolMeta(spec),
  }));

  server.server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools,
    extensions: descriptor,
    _meta: {
      ...descriptor,
      demo_capabilities: {
        default_capability_id: runtime.parentCapability.token_id,
        attenuated_internal_note_capability_id: runtime.childCapability.token_id,
        target_id: TARGET_ID,
      },
    },
  }));
}

function inputSchemaFor(name: ToolName): Record<string, unknown> {
  const base = {
    type: "object",
    required: ["target_id"],
    additionalProperties: false,
    properties: {
      target_id: { type: "string" },
      capability_id: { type: "string" },
    },
  };
  if (name === "triage.draftReply") {
    return { ...base, required: ["target_id", "body"], properties: { ...base.properties, body: { type: "string" } } };
  }
  if (name === "triage.sendReply") {
    return {
      ...base,
      required: ["target_id", "body"],
      properties: { ...base.properties, body: { type: "string" }, contains_export: { type: "boolean" } },
    };
  }
  return {
    ...base,
    required: ["target_id", "note"],
    properties: { ...base.properties, note: { type: "string" }, revoke_parent_after: { type: "boolean" } },
  };
}

async function main(): Promise<void> {
  const runtime = await buildRuntime();
  const middleware = new CapabilityMiddleware({
    gate: runtime.gate,
    registry: runtime.registry,
    adapter_name: ADAPTER_NAME,
    default_capability_id: runtime.parentCapability.token_id,
    audit_emitter: (kind, payload) => {
      void appendAudit(kind, payload);
    },
  });

  const server = new McpServer(
    { name: "agent-environment-lab-fastmcp-reference", version: "0.1.0" },
    { capabilities: { tools: {} } },
  );
  attachToMCPServer(server as unknown as ServerLikeForMiddleware, middleware);
  registerTools(server, runtime);
  installListToolsDescriptor(server, runtime);

  console.error(`[fastmcp_server] registered tools: ${triageTools().map((tool) => tool.name).join(", ")}`);
  console.error(`[fastmcp_server] ListTools extension descriptor: ${JSON.stringify(extensionDescriptor())}`);
  console.error(`[fastmcp_server] audit JSONL: ${AUDIT_PATH}`);

  await server.connect(new StdioServerTransport());
}

main().catch((error: unknown) => {
  console.error(`[fastmcp_server] fatal: ${error instanceof Error ? error.stack ?? error.message : String(error)}`);
  process.exitCode = 1;
});
