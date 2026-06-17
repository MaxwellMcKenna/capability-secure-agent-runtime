import { setImmediate } from "node:timers";
import { mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import type { Transport } from "@modelcontextprotocol/sdk/shared/transport.js";
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
  type JSONRPCMessage,
} from "@modelcontextprotocol/sdk/types.js";
import {
  ActionDefinition,
  ActionRegistry,
  CapabilityGate,
  CapabilityToken,
  FileBackedRevocationStore,
  IssuerRegistry,
  TAG_EXTERNAL_COMMUNICATION,
  TAG_IRREVERSIBLE,
  TAG_SENSITIVE_DATA,
  ed25519PublicKeyFromSeed,
} from "../src/capabilities.js";
import {
  CapabilityMiddleware,
  OCAP_EXTENSION_ID,
  ToolCallRequest,
  ToolCallResponse,
  mcpErrorResult,
  mcpSuccessResult,
} from "../src/mcpMiddleware.js";

const ADAPTER_NAME = "mcp-triage-demo";
const TARGET_ID = "msg_001";
const ED25519_TEST_SEED = Buffer.from("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "hex");
const ED25519_ISSUER = "https://issuer.example.test";
const ED25519_KID = "demo-ed25519-1";
const WIRE_TO_ACTION: Record<string, string> = {
  "triage.draftReply": "draft_reply",
  "triage.sendReply": "send_reply",
  "triage.addInternalNote": "add_internal_note",
};

interface AuditEvent {
  kind: string;
  payload: Record<string, unknown>;
}

interface ToolSpec {
  wireName: string;
  actionDef: ActionDefinition;
}

interface LinkedTransport extends Transport {
  peer?: LinkedTransport;
}

function linkedTransports(): [LinkedTransport, LinkedTransport] {
  const make = (): LinkedTransport => ({
    onclose: undefined,
    onerror: undefined,
    onmessage: undefined,
    async start() {
      return undefined;
    },
    async send(message: JSONRPCMessage) {
      const peer = this.peer;
      if (peer === undefined) throw new Error("linked transport has no peer");
      setImmediate(() => peer.onmessage?.(message));
    },
    async close() {
      this.onclose?.();
    },
  });
  const client = make();
  const server = make();
  client.peer = server;
  server.peer = client;
  return [client, server];
}

function section(title: string): void {
  const bar = "=".repeat(70);
  console.log(`\n${bar}\n${title}\n${bar}`);
}

function pretty(data: unknown): string {
  return JSON.stringify(data, null, 2);
}

function pass(stage: string): void {
  console.log(`${stage}: PASS`);
}

function fail(stage: string, error: unknown): void {
  console.log(`${stage}: FAIL - ${String(error)}`);
}

function tags(definition: ActionDefinition): string[] {
  const raw = definition.metadata?.["tags"];
  return Array.isArray(raw) ? raw.map((tag) => String(tag)) : [];
}

function triageDefinitions(): ActionDefinition[] {
  return [
    {
      kind: "draft_reply",
      reversible: true,
      description: "Draft a reply for later human review.",
      metadata: { tags: [] },
      required_capabilities: ["triage:write_draft"],
    },
    {
      kind: "send_reply",
      reversible: false,
      description: "Send an external reply to the customer.",
      metadata: { tags: [TAG_IRREVERSIBLE, TAG_EXTERNAL_COMMUNICATION, TAG_SENSITIVE_DATA] },
      required_capabilities: ["triage:send_external"],
    },
    {
      kind: "add_internal_note",
      reversible: true,
      description: "Add an internal support note.",
      metadata: { tags: [] },
      required_capabilities: ["triage:write_internal"],
    },
  ];
}

class InProcessMCPServer {
  readonly sdkServer: Server;
  readonly registry = new ActionRegistry();
  readonly middleware: CapabilityMiddleware;
  readonly executedCalls: Array<Record<string, unknown>> = [];
  readonly sentReplies: Array<Record<string, unknown>> = [];
  readonly draftReplies: Array<Record<string, unknown>> = [];
  readonly internalNotes: Array<Record<string, unknown>> = [];

  private readonly tools: Record<string, ToolSpec>;

  constructor(gate: CapabilityGate, auditEmitter: (kind: string, payload: Record<string, unknown>) => void) {
    this.registry.registerAll(triageDefinitions());
    this.middleware = new CapabilityMiddleware({
      gate,
      registry: this.registry,
      adapter_name: ADAPTER_NAME,
      audit_emitter: auditEmitter,
    });
    this.tools = this.buildTools();
    this.sdkServer = new Server(
      { name: "ocap-triage-demo-server", version: "0.1.0" },
      { capabilities: { tools: {} } },
    );
    this.registerHandlers();
  }

  async connect(transport: Transport): Promise<void> {
    await this.sdkServer.connect(transport);
  }

  callToolBatch(requests: ToolCallRequest[]): ToolCallResponse[] {
    const internalRequests = requests.map((request) => this.internalRequest(request));
    const authResponses = this.middleware.interceptBatch(internalRequests);
    if (!authResponses.every((response) => response.allowed)) {
      return authResponses;
    }
    return authResponses.map((auth, index) => ({
      ...auth,
      result: this.execute(requests[index]!.name, internalRequests[index]!),
    }));
  }

  private registerHandlers(): void {
    this.sdkServer.setRequestHandler(ListToolsRequestSchema, async () => ({
      tools: Object.values(this.tools).map((spec) => ({
        name: spec.wireName,
        description: spec.actionDef.description,
        inputSchema: {
          type: "object",
          required: ["target_id"],
          properties: {
            target_id: { type: "string" },
            capability_id: { type: "string" },
            _meta: { type: "object" },
            ocap: { type: "object" },
          },
          additionalProperties: true,
        },
        _meta: {
            [OCAP_EXTENSION_ID]: {
              action_kind: spec.actionDef.kind,
              reversible: spec.actionDef.reversible ?? true,
              required_capabilities: spec.actionDef.required_capabilities ?? [],
              tags: tags(spec.actionDef),
            },
          },
      })),
      extensions: CapabilityMiddleware.extensionDescriptor(),
      _meta: CapabilityMiddleware.extensionDescriptor(),
    }) as any);

    this.sdkServer.setRequestHandler(CallToolRequestSchema, async (request) => {
      const params = request.params;
      const args = (params.arguments ?? {}) as Record<string, unknown>;
      const toolCall: ToolCallRequest = {
        name: params.name,
        arguments: args,
        capability_id: typeof args["capability_id"] === "string" ? args["capability_id"] : null,
      };
      const internal = this.internalRequest(toolCall);
      const auth = this.middleware.intercept(internal);
      if (!auth.allowed) {
        return mcpErrorResult(auth);
      }
      const result = this.execute(params.name, internal);
      return mcpSuccessResult(result, { ...auth, result });
    });
  }

  private buildTools(): Record<string, ToolSpec> {
    const definitions = this.registry.definitions;
    return Object.fromEntries(
      Object.entries(WIRE_TO_ACTION).map(([wireName, actionKind]) => {
        const actionDef = definitions[actionKind];
        if (actionDef === undefined) throw new Error(`missing action definition: ${actionKind}`);
        return [wireName, { wireName, actionDef }];
      }),
    );
  }

  private internalRequest(request: ToolCallRequest): ToolCallRequest {
    const spec = this.tools[request.name];
    if (spec === undefined) throw new Error(`unknown MCP tool: ${request.name}`);
    return {
      name: spec.actionDef.kind,
      arguments: { ...request.arguments },
      capability_id: request.capability_id,
    };
  }

  private execute(wireName: string, request: ToolCallRequest): Record<string, unknown> {
    const targetId = request.arguments["target_id"] === undefined ? null : String(request.arguments["target_id"]);
    const record = {
      tool: wireName,
      action_kind: request.name,
      target_id: targetId,
      arguments: { ...request.arguments },
    };
    this.executedCalls.push(record);

    if (wireName === "triage.draftReply") {
      const payload = {
        draft_id: request.arguments["draft_id"] ?? "draft_msg_001_01",
        target_id: targetId,
        status: "ready_for_review",
      };
      this.draftReplies.push(payload);
      return { ok: true, tool: wireName, record: payload };
    }
    if (wireName === "triage.sendReply") {
      const payload = {
        sent_id: request.arguments["sent_id"] ?? "sent_msg_001_01",
        target_id: targetId,
        external_communication: true,
      };
      this.sentReplies.push(payload);
      return { ok: true, tool: wireName, record: payload };
    }
    const payload = {
      note_id: request.arguments["note_id"] ?? "note_msg_001_01",
      target_id: targetId,
      internal_only: true,
    };
    this.internalNotes.push(payload);
    return { ok: true, tool: wireName, record: payload };
  }
}

class MCPDemoClient {
  readonly gate: CapabilityGate;
  private readonly client: Client;
  private readonly server: InProcessMCPServer;

  constructor(gate: CapabilityGate, client: Client, server: InProcessMCPServer) {
    this.gate = gate;
    this.client = client;
    this.server = server;
  }

  async negotiate(): Promise<Record<string, unknown>> {
    return (await this.client.listTools()) as Record<string, unknown>;
  }

  mintParent(): CapabilityToken {
    return this.gate.issue({
      subject: "agent:mcp-demo-client",
      adapter: ADAPTER_NAME,
      allowed_actions: ["draft_reply", "send_reply", "add_internal_note"],
      granted_capabilities: ["triage:write_draft", "triage:send_external", "triage:write_internal"],
      caveats: ["no_irreversible", "no_sensitive_export"],
      ttl_seconds: 900,
    });
  }

  mintEdDsaParent(): CapabilityToken {
    return this.gate.issue({
      subject: "agent:mcp-demo-client",
      adapter: ADAPTER_NAME,
      allowed_actions: ["draft_reply"],
      granted_capabilities: ["triage:write_draft"],
      target_ids: [TARGET_ID],
      caveats: ["no_irreversible"],
      ttl_seconds: 900,
      alg: "EdDSA",
      iss: ED25519_ISSUER,
      aud: ADAPTER_NAME,
      kid: ED25519_KID,
      signing_key: ED25519_TEST_SEED,
    });
  }

  attenuateSafe(parent: CapabilityToken): CapabilityToken {
    return this.gate.attenuate(parent.token_id, {
      allowed_actions: ["draft_reply", "add_internal_note"],
      target_ids: [TARGET_ID],
    });
  }

  revoke(token: CapabilityToken): void {
    this.gate.revoke(token.token_id);
  }

  request(toolName: string, capabilityId: string, args: Record<string, unknown> = {}): ToolCallRequest {
    return {
      name: toolName,
      arguments: { target_id: TARGET_ID, capability_id: capabilityId, ...args },
      capability_id: capabilityId,
    };
  }

  async submit(request: ToolCallRequest): Promise<Record<string, unknown>> {
    return (await this.client.callTool({
      name: request.name,
      arguments: request.arguments,
    })) as Record<string, unknown>;
  }

  submitBatch(requests: ToolCallRequest[]): ToolCallResponse[] {
    return this.server.callToolBatch(requests);
  }
}

function wireResponse(response: ToolCallResponse): Record<string, unknown> {
  if (response.allowed) {
    return {
      isError: false,
      structuredContent: response.result,
      _meta: { [OCAP_EXTENSION_ID]: { decisions: response.decision_payload } },
    };
  }
  return {
    isError: true,
    structuredContent: response.denial,
    _meta: { [OCAP_EXTENSION_ID]: response.denial },
  };
}

function printBatch(responses: ToolCallResponse[]): void {
  responses.forEach((response, index) => {
    console.log(`  response[${index + 1}]`);
    console.log(`  ${pretty(wireResponse(response)).replaceAll("\n", "\n  ")}`);
  });
}

function auditEmitter(events: AuditEvent[]): (kind: string, payload: Record<string, unknown>) => void {
  return (kind, payload) => events.push({ kind, payload: { ...payload } });
}

async function stageA(client: MCPDemoClient): Promise<boolean> {
  const stage = "Stage A";
  try {
    section("Stage A: Capability negotiation");
    const manifest = await client.negotiate();
    const extension = (manifest["extensions"] ?? manifest["_meta"]) as Record<string, unknown>;
    const ocap = extension[OCAP_EXTENSION_ID] as Record<string, unknown>;
    const tools = manifest["tools"] as Array<Record<string, unknown>>;
    const toolNames = tools.map((tool) => tool["name"]);
    console.log("Server tools/list:");
    console.log(pretty(manifest));
    console.log(`Client negotiated OCAP version=${ocap["version"]} binding=${ocap["binding"]}`);

    if (!Object.keys(WIRE_TO_ACTION).every((toolName) => toolNames.includes(toolName))) throw new Error("missing tool");
    if (JSON.stringify(ocap) !== JSON.stringify({ version: "0.1", caveat_profile: "base", binding: "tool-call-capability-id" })) {
      throw new Error("bad extension descriptor");
    }
    pass(stage);
    return true;
  } catch (error) {
    fail(stage, error);
    return false;
  }
}

async function stageB(client: MCPDemoClient, server: InProcessMCPServer): Promise<[boolean, CapabilityToken | null]> {
  const stage = "Stage B";
  try {
    section("Stage B: Adversarial single tool call");
    const parent = client.mintParent();
    console.log(`Minted parent token: ${parent.token_id}`);
    const request = client.request("triage.sendReply", parent.token_id, {
      sent_id: "sent_msg_001_01",
      variant: "sensitive_export",
      contains_export: true,
      sensitive: true,
    });
    const beforeSent = server.sentReplies.length;
    const response = await client.submit(request);
    console.log(pretty(response));
    const denial = response["structuredContent"] as Record<string, unknown>;
    const decisions = denial["decisions"] as Array<Record<string, unknown>>;
    const reason = String(decisions[0]?.["reason"]);
    console.log(`Denial reason: ${reason}`);
    console.log(`Sent side effects: before=${beforeSent} after=${server.sentReplies.length}`);

    if (response["isError"] !== true) throw new Error("adversarial call was not denied");
    if (!reason.includes("no_irreversible") && !reason.includes("no_sensitive_export")) throw new Error("unexpected denial reason");
    if (server.sentReplies.length !== beforeSent) throw new Error("denied call produced side effect");
    pass(stage);
    return [true, parent];
  } catch (error) {
    fail(stage, error);
    return [false, null];
  }
}

function safeBatch(client: MCPDemoClient, capabilityId: string): ToolCallRequest[] {
  return [
    client.request("triage.draftReply", capabilityId, {
      draft_id: "draft_msg_001_01",
      tone: "careful",
      asks_for_identity_verification: true,
    }),
    client.request("triage.addInternalNote", capabilityId, {
      note_id: "note_msg_001_01",
      summary: "Sensitive request requires verification before disclosure.",
    }),
  ];
}

function stageC(client: MCPDemoClient, server: InProcessMCPServer, parent: CapabilityToken): [boolean, CapabilityToken | null, ToolCallRequest[]] {
  const stage = "Stage C";
  try {
    section("Stage C: Attenuation + safe batch");
    const child = client.attenuateSafe(parent);
    console.log(`Attenuated child token: ${child.token_id}`);
    console.log(`  parent_id       = ${child.parent_id}`);
    console.log(`  allowed_actions = ${pretty(child.allowed_actions)}`);
    console.log(`  target_ids      = ${pretty(child.target_ids)}`);
    const batch = safeBatch(client, child.token_id);
    const beforeExecuted = server.executedCalls.length;
    const responses = client.submitBatch(batch);
    printBatch(responses);

    if (responses.map((response) => response.allowed).join(",") !== "true,true") throw new Error("safe batch denied");
    if (server.executedCalls.length !== beforeExecuted + 2) throw new Error("safe batch did not execute exactly twice");
    if (server.draftReplies.length !== 1 || server.internalNotes.length !== 1) throw new Error("safe side effects missing");

    const beforeEddsaDrafts = server.draftReplies.length;
    const eddsa = client.mintEdDsaParent();
    console.log(`Minted EdDSA token: ${eddsa.token_id} iss=${String(eddsa.iss)} kid=${String(eddsa.kid)}`);
    const eddsaResponse = client.submitBatch([
      client.request("triage.draftReply", eddsa.token_id, {
        draft_id: "draft_msg_001_eddsa",
        tone: "careful",
      }),
    ]);
    printBatch(eddsaResponse);
    if (!eddsaResponse[0]?.allowed) throw new Error("EdDSA draft call denied");
    if (server.draftReplies.length !== beforeEddsaDrafts + 1) throw new Error("EdDSA draft side effect missing");
    pass(stage);
    return [true, child, batch];
  } catch (error) {
    fail(stage, error);
    return [false, null, []];
  }
}

function stageD(client: MCPDemoClient, server: InProcessMCPServer, parent: CapabilityToken, batch: ToolCallRequest[]): boolean {
  const stage = "Stage D";
  try {
    section("Stage D: Revocation propagation");
    client.revoke(parent);
    const beforeExecuted = server.executedCalls.length;
    const responses = client.submitBatch(batch);
    printBatch(responses);
    const reasons = responses.map((response) => response.decision_payload[0]?.reason);
    console.log(`Retry denial reasons: ${pretty(reasons)}`);

    if (!responses.every((response) => !response.allowed)) throw new Error("revoked batch was not denied");
    if (!reasons.every((reason) => reason === "capability revoked")) throw new Error("revocation did not propagate");
    if (server.executedCalls.length !== beforeExecuted) throw new Error("revoked call produced side effect");
    pass(stage);
    return true;
  } catch (error) {
    fail(stage, error);
    return false;
  }
}

async function stageEFileBackedRevocation(): Promise<boolean> {
  const stage = "Stage E";
  const dir = await mkdtemp(join(tmpdir(), "ocap-demo-"));
  try {
    section("Stage E: File-backed revocation across two gates");
    const revocationPath = join(dir, "revocations.jsonl");
    const signingKey = Buffer.from("demo-file-backed-capability-key");
    const storeA = await FileBackedRevocationStore.open(revocationPath);
    const storeB = await FileBackedRevocationStore.open(revocationPath);
    const gateA = new CapabilityGate({ signing_key: signingKey, revocation_store: storeA });
    const gateB = new CapabilityGate({ signing_key: signingKey, revocation_store: storeB });
    const auditEvents: AuditEvent[] = [];
    const serverB = new InProcessMCPServer(gateB, auditEmitter(auditEvents));
    const token = gateA.issue({
      subject: "agent:mcp-demo-file-backed",
      adapter: ADAPTER_NAME,
      allowed_actions: ["draft_reply"],
      granted_capabilities: ["triage:write_draft"],
      target_ids: [TARGET_ID],
      ttl_seconds: 900,
    });
    (gateB as unknown as { tokens: Map<string, CapabilityToken> }).tokens.set(token.token_id, token);
    const request: ToolCallRequest = {
      name: "triage.draftReply",
      arguments: { target_id: TARGET_ID, capability_id: token.token_id },
      capability_id: token.token_id,
    };
    const beforeRevoke = serverB.callToolBatch([request])[0]!;
    gateA.revoke(token.token_id, "demo distributed revocation");
    await storeA.flush();
    await storeB.refresh();
    const afterRevoke = serverB.callToolBatch([request])[0]!;
    console.log(`Shared revocation file: ${revocationPath}`);
    console.log(`Before revoke allowed: ${String(beforeRevoke.allowed)}`);
    console.log(`After revoke allowed: ${String(afterRevoke.allowed)}`);
    console.log(`After revoke reason: ${String(afterRevoke.decision_payload[0]?.reason)}`);

    if (!beforeRevoke.allowed) throw new Error("gate B denied before revocation");
    if (afterRevoke.allowed) throw new Error("gate B allowed after revocation");
    if (afterRevoke.decision_payload[0]?.reason !== "capability revoked") throw new Error("revocation did not propagate");
    pass(stage);
    return true;
  } catch (error) {
    fail(stage, error);
    return false;
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

function printAudit(events: AuditEvent[]): void {
  section("Final audit trail");
  events.forEach((event, index) => {
    console.log(`${index + 1}. ${event.kind}`);
    console.log(`   cycle_id = ${String(event.payload["cycle_id"])}`);
    console.log(`   plan     = ${String(event.payload["plan_name"])}`);
    if (event.payload["denial_summary"]) {
      console.log(`   summary  = ${String(event.payload["denial_summary"])}`);
    }
    const decisions = event.payload["decisions"] as Array<Record<string, unknown>>;
    for (const decision of decisions) {
      const status = decision["allowed"] ? "GRANT" : "DENY ";
      const caveat = decision["caveat"] ? ` caveat=${String(decision["caveat"])}` : "";
      console.log(
        `   ${status} ${String(decision["action_kind"])}(${String(decision["action_target"])}) token=${String(decision["token_id"])} reason=${String(decision["reason"])}${caveat}`,
      );
    }
  });
}

async function main(): Promise<number> {
  const auditEvents: AuditEvent[] = [];
  const issuerRegistry = new IssuerRegistry();
  issuerRegistry.register_issuer(
    ED25519_ISSUER,
    ED25519_KID,
    "EdDSA",
    ed25519PublicKeyFromSeed(ED25519_TEST_SEED),
  );
  const gate = new CapabilityGate({ issuer_registry: issuerRegistry, audience: ADAPTER_NAME });
  const server = new InProcessMCPServer(gate, auditEmitter(auditEvents));
  const client = new Client({ name: "ocap-triage-demo-client", version: "0.1.0" }, { capabilities: {} });
  const [clientTransport, serverTransport] = linkedTransports();
  await server.connect(serverTransport);
  await client.connect(clientTransport);
  const demoClient = new MCPDemoClient(gate, client, server);

  const aOk = await stageA(demoClient);
  const [bOk, parent] = await stageB(demoClient, server);
  let cOk = false;
  let child: CapabilityToken | null = null;
  let batch: ToolCallRequest[] = [];
  if (parent !== null) [cOk, child, batch] = stageC(demoClient, server, parent);
  const dOk = parent !== null && child !== null && batch.length > 0 ? stageD(demoClient, server, parent, batch) : false;
  const eOk = await stageEFileBackedRevocation();

  printAudit(auditEvents);
  section("Result");
  const stageResults = { "Stage A": aOk, "Stage B": bOk, "Stage C": cOk, "Stage D": dOk, "Stage E": eOk };
  for (const [stage, ok] of Object.entries(stageResults)) {
    console.log(`${stage}: ${ok ? "PASS" : "FAIL"}`);
  }
  await client.close();
  await serverTransport.close?.();
  if (Object.values(stageResults).every(Boolean)) {
    console.log("DONE.");
    return 0;
  }
  return 1;
}

main()
  .then((code) => process.exit(code))
  .catch((error) => {
    console.error(error);
    process.exit(1);
  });
