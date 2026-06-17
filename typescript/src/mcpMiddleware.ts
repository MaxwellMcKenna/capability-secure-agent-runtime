import { randomUUID } from "node:crypto";
import { CallToolRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import type { Action, ActionRegistry, CapabilityGate, Decision } from "./capabilities.js";

export const OCAP_EXTENSION_ID = "org.agent-environment-lab/ocap";

export interface ToolCallRequest {
  name: string;
  arguments: Record<string, unknown>;
  capability_id?: string | null;
}

export interface ToolCallResponse {
  allowed: boolean;
  decision_payload: Decision[];
  result: unknown | null;
  denial: Record<string, unknown> | null;
}

export type AuditEmitter = (kind: string, payload: Record<string, unknown>) => void;

export interface CapabilityMiddlewareOptions {
  gate: CapabilityGate;
  registry: ActionRegistry;
  adapter_name: string;
  default_capability_id?: string | null;
  audit_emitter?: AuditEmitter | null;
}

export interface ExtensionDescriptor {
  [OCAP_EXTENSION_ID]: {
    version: "0.1";
    caveat_profile: "base";
    binding: "tool-call-capability-id";
  };
}

type RequestHandler = (request: { params?: Record<string, unknown> }, extra?: unknown) => unknown;

interface MCPServerLike {
  setRequestHandler?: (schema: unknown, handler: RequestHandler) => unknown;
  server?: MCPServerLike;
  _server?: MCPServerLike;
}

export function extractCapabilityId(input: unknown): string | null {
  if (!isRecord(input)) {
    return null;
  }

  const direct = input["capability_id"];
  if (typeof direct === "string" && direct.length > 0) {
    return direct;
  }

  const nestedArguments = input["arguments"];
  if (isRecord(nestedArguments)) {
    const nested = extractCapabilityId(nestedArguments);
    if (nested !== null) {
      return nested;
    }
  }

  const meta = input["_meta"];
  if (isRecord(meta)) {
    const metaCapability = meta["capability_id"];
    if (typeof metaCapability === "string" && metaCapability.length > 0) {
      return metaCapability;
    }
  }

  const ocap = input["ocap"];
  if (isRecord(ocap)) {
    const ocapCapability = ocap["capability_id"];
    if (typeof ocapCapability === "string" && ocapCapability.length > 0) {
      return ocapCapability;
    }
  }

  return null;
}

export function makeToolCallRequest(input: ToolCallRequest): Required<ToolCallRequest> {
  return {
    name: input.name,
    arguments: input.arguments,
    capability_id: input.capability_id ?? extractCapabilityId(input.arguments),
  };
}

export class CapabilityMiddleware {
  private readonly gate: CapabilityGate;
  private readonly registry: ActionRegistry;
  private readonly adapterName: string;
  private readonly defaultCapabilityId: string | null;
  private readonly auditEmitter: AuditEmitter | null;

  constructor(options: CapabilityMiddlewareOptions) {
    this.gate = options.gate;
    this.registry = options.registry;
    this.adapterName = options.adapter_name;
    this.defaultCapabilityId = options.default_capability_id ?? null;
    this.auditEmitter = options.audit_emitter ?? null;
  }

  intercept(toolCallInput: ToolCallRequest): ToolCallResponse {
    const toolCall = makeToolCallRequest(toolCallInput);
    const action = this.toAction(toolCall);
    const actionDef = this.registry.get(action.kind);
    const capabilityId = action.capability_id ?? null;
    const decision = this.gate.authorizeAction(action, this.adapterName, actionDef, capabilityId);
    const decisionPayload = [decision];

    if (decision.allowed) {
      const response = this.response(true, decisionPayload, null, null);
      this.emitAudit("capability_granted", {
        cycle_id: this.cycleId(),
        plan_name: `mcp_tool:${toolCall.name}`,
        decisions: decisionPayload,
      });
      return response;
    }

    const denial = this.denial(decisionPayload);
    const response = this.response(false, decisionPayload, null, denial);
    this.emitAudit("capability_denied", {
      cycle_id: this.cycleId(),
      plan_name: `mcp_tool:${toolCall.name}`,
      decisions: decisionPayload,
      denial_summary: denial["summary"],
    });
    return response;
  }

  interceptBatch(toolCallInputs: ToolCallRequest[]): ToolCallResponse[] {
    const toolCalls = toolCallInputs.map((toolCall) => makeToolCallRequest(toolCall));
    const actions = toolCalls.map((toolCall) => this.toAction(toolCall));
    const [allowed, decisions] = this.gate.authorizePlan(
      actions,
      this.adapterName,
      this.registry.size > 0 ? this.registry : null,
    );
    const cycleId = this.cycleId();

    if (allowed) {
      const responses = decisions.map((decision) => this.response(true, [decision], null, null));
      this.emitAudit("capability_granted", {
        cycle_id: cycleId,
        plan_name: "mcp_batch",
        decisions,
      });
      return responses;
    }

    const responseDecisions = this.batchDeniedDecisions(decisions);
    const denial = this.denial(responseDecisions);
    const responses = responseDecisions.map((decision) => this.response(false, [decision], null, denial));
    this.emitAudit("capability_denied", {
      cycle_id: cycleId,
      plan_name: "mcp_batch",
      decisions: responseDecisions,
      denial_summary: denial["summary"],
    });
    return responses;
  }

  static extensionDescriptor(): ExtensionDescriptor {
    return {
      [OCAP_EXTENSION_ID]: {
        version: "0.1",
        caveat_profile: "base",
        binding: "tool-call-capability-id",
      },
    };
  }

  private toAction(toolCall: Required<ToolCallRequest>): Action {
    const capabilityId = toolCall.capability_id ?? this.defaultCapabilityId;
    const args = toolArguments(toolCall.arguments);
    const target = args["target_id"];
    const targetId = target === undefined || target === null ? null : String(target);
    return {
      kind: toolCall.name,
      target_id: targetId,
      params: actionParams(args),
      capability_id: capabilityId,
    };
  }

  private emitAudit(kind: string, payload: Record<string, unknown>): void {
    if (this.auditEmitter === null) return;
    this.auditEmitter(kind, {
      cycle_id: payload["cycle_id"],
      plan_name: payload["plan_name"],
      adapter: this.adapterName,
      decisions: payload["decisions"],
      ...(payload["denial_summary"] === undefined ? {} : { denial_summary: payload["denial_summary"] }),
    });
  }

  private cycleId(): string {
    return `mcp_${randomUUID().replaceAll("-", "").slice(0, 16)}`;
  }

  private response(
    allowed: boolean,
    decisionPayload: Decision[],
    result: unknown | null,
    denial: Record<string, unknown> | null,
  ): ToolCallResponse {
    return { allowed, decision_payload: decisionPayload, result, denial };
  }

  private denial(decisions: Decision[]): Record<string, unknown> {
    const denied = decisions.filter((decision) => !decision.allowed);
    const summary = denied
      .map((decision) => `${decision.action_kind}(${decision.action_target}): ${decision.reason}`)
      .join("; ");
    return {
      error: "capability_denied",
      summary,
      decisions,
    };
  }

  private batchDeniedDecisions(decisions: Decision[]): Decision[] {
    const deniedReasons = decisions
      .filter((decision) => !decision.allowed)
      .map((decision) => `${decision.action_kind}(${decision.action_target}): ${decision.reason}`);
    let batchReason = "batch denied because another action failed";
    if (deniedReasons.length > 0) {
      batchReason = `${batchReason}: ${deniedReasons.join("; ")}`;
    }

    return decisions.map((decision) => {
      if (decision.allowed) {
        return {
          allowed: false,
          reason: batchReason,
          action_kind: decision.action_kind,
          action_target: decision.action_target,
          token_id: decision.token_id,
          caveat: null,
        };
      }
      return decision;
    });
  }
}

export function extensionDescriptor(): ExtensionDescriptor {
  return CapabilityMiddleware.extensionDescriptor();
}

export function attachToMCPServer<T extends MCPServerLike>(server: T, middleware: CapabilityMiddleware): T {
  const target = findHandlerTarget(server);
  if (target === null || target.setRequestHandler === undefined) {
    throw new TypeError("attachToMCPServer expected an MCP Server with setRequestHandler");
  }

  const originalSetRequestHandler = target.setRequestHandler.bind(target);
  target.setRequestHandler = (schema: unknown, handler: RequestHandler): unknown => {
    if (schema !== CallToolRequestSchema) {
      return originalSetRequestHandler(schema, handler);
    }

    return originalSetRequestHandler(schema, async (request, extra) => {
      const params = isRecord(request.params) ? request.params : {};
      const name = typeof params["name"] === "string" ? params["name"] : "";
      const args = isRecord(params["arguments"]) ? params["arguments"] : {};
      const auth = middleware.intercept({ name, arguments: args, capability_id: extractCapabilityId(params) });
      if (!auth.allowed) {
        return mcpErrorResult(auth);
      }
      return handler(request, extra);
    });
  };

  return server;
}

export function mcpErrorResult(response: ToolCallResponse): Record<string, unknown> {
  const denial = response.denial ?? { error: "capability_denied" };
  return {
    content: [{ type: "text", text: JSON.stringify(denial) }],
    isError: true,
    structuredContent: denial,
    _meta: { [OCAP_EXTENSION_ID]: denial },
  };
}

export function mcpSuccessResult(result: unknown, response: ToolCallResponse): Record<string, unknown> {
  return {
    content: [{ type: "text", text: JSON.stringify(result) }],
    isError: false,
    structuredContent: result,
    _meta: { [OCAP_EXTENSION_ID]: { decisions: response.decision_payload } },
  };
}

function findHandlerTarget(server: MCPServerLike): MCPServerLike | null {
  if (typeof server.setRequestHandler === "function") return server;
  if (server.server !== undefined) return findHandlerTarget(server.server);
  if (server._server !== undefined) return findHandlerTarget(server._server);
  return null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toolArguments(argumentsObject: Record<string, unknown>): Record<string, unknown> {
  const nestedArguments = argumentsObject["arguments"];
  if (isRecord(nestedArguments)) {
    return { ...nestedArguments };
  }
  return { ...argumentsObject };
}

function actionParams(argumentsObject: Record<string, unknown>): Record<string, unknown> {
  const params = { ...argumentsObject };
  delete params["capability_id"];
  delete params["_meta"];
  delete params["ocap"];
  return params;
}
