import { CapabilityGate, Action, ActionDefinition, CapabilityToken, Decision, RevocationRecord } from "./capabilities.js";

export type NodeKind = "dir" | "file";
export type Content = string | Buffer;

export interface McpfsEvent {
  kind: string;
  ts: string;
  data: Record<string, unknown>;
}

export interface McpfsStat {
  name: string;
  path: string;
  size: number;
  mtime: number;
  type: NodeKind;
  owner: string;
  capability_required: {
    read: Record<string, unknown> | null;
    write: Record<string, unknown> | null;
  };
}

export interface McpfsNodeOptions {
  owner?: string;
  read_requirement?: McpfsAuthRequirement | null;
  write_requirement?: McpfsAuthRequirement | null;
  authorizer?: McpfsAuthorizer | null;
}

export class McpfsError extends Error {}
export class McpfsNotFound extends McpfsError {}
export class McpfsPermissionDenied extends McpfsError {}
export class McpfsIsDirectory extends McpfsError {}
export class McpfsNotDirectory extends McpfsError {}
export class McpfsReadOnly extends McpfsError {}

export class McpfsAuthRequirement {
  constructor(
    public readonly action_kind: string,
    public readonly adapter_name = "mcpfs",
    public readonly action_def: ActionDefinition | null = null,
  ) {}

  toStat(): Record<string, unknown> {
    return {
      action_kind: this.action_kind,
      adapter: this.adapter_name,
      required_capabilities: this.action_def?.required_capabilities ?? [],
    };
  }
}

export class McpfsAuthorizer {
  constructor(
    private readonly gate: CapabilityGate | null = null,
    private readonly events: McpfsEvent[] | null = null,
    private readonly now: () => Date = () => new Date(),
  ) {}

  require(options: {
    operation: string;
    path: string;
    requirement: McpfsAuthRequirement | null;
    capability_token?: string | null;
    params?: Record<string, unknown>;
  }): Decision | null {
    const { operation, path, requirement, capability_token = null, params = {} } = options;
    if (requirement === null) return null;

    let decision: Decision;
    if (this.gate === null) {
      decision = {
        allowed: false,
        reason: "capability gate unavailable",
        action_kind: requirement.action_kind,
        action_target: path,
        token_id: capability_token,
        caveat: null,
      };
    } else {
      const action: Action = {
        kind: requirement.action_kind,
        target_id: path,
        params: { mcpfs_operation: operation, ...params },
        capability_id: capability_token,
      };
      decision = this.gate.authorizeAction(
        action,
        requirement.adapter_name,
        requirement.action_def,
        capability_token,
      );
    }
    this.audit({ operation, path, requirement, decision });
    if (!decision.allowed) throw new McpfsPermissionDenied(decision.reason);
    return decision;
  }

  audit(options: {
    operation: string;
    path: string;
    requirement: McpfsAuthRequirement | null;
    decision: Decision | null;
    extra?: Record<string, unknown>;
  }): void {
    if (this.events === null) return;
    const allowed = options.decision?.allowed ?? true;
    this.events.push({
      kind: `mcpfs_${options.operation}_${allowed ? "granted" : "denied"}`,
      ts: utcStamp(this.now()),
      data: {
        operation: options.operation,
        path: options.path,
        capability_required: options.requirement?.toStat() ?? null,
        decision: options.decision ?? null,
        ...(options.extra ?? {}),
      },
    });
  }
}

export abstract class McpfsNode {
  protected mtime = Date.now() / 1000;

  protected constructor(
    public readonly name: string,
    public readonly kind: NodeKind,
    public parent: DirNode | DynamicDirNode | null = null,
    protected readonly options: McpfsNodeOptions = {},
  ) {}

  abstract listChildren(): string[];
  abstract read(capabilityToken?: string | null): Content;
  abstract write(content: Content, capabilityToken?: string | null): void;

  get owner(): string {
    return this.options.owner ?? "runtime";
  }

  get path(): string {
    if (this.parent === null) return "/";
    const parentPath = this.parent.path.replace(/\/$/u, "");
    return parentPath === "" ? `/${this.name}` : `${parentPath}/${this.name}`;
  }

  stat(): McpfsStat {
    return {
      name: this.name,
      path: this.path,
      size: this.statSize(),
      mtime: this.mtime,
      type: this.kind,
      owner: this.owner,
      capability_required: {
        read: this.options.read_requirement?.toStat() ?? null,
        write: this.options.write_requirement?.toStat() ?? null,
      },
    };
  }

  protected touch(): void {
    this.mtime = Date.now() / 1000;
  }

  protected authorizeRead(capabilityToken?: string | null): void {
    this.options.authorizer?.require({
      operation: "read",
      path: this.path,
      requirement: this.options.read_requirement ?? null,
      capability_token: capabilityToken ?? null,
    });
  }

  protected authorizeWrite(capabilityToken?: string | null, params: Record<string, unknown> = {}): void {
    this.options.authorizer?.require({
      operation: "write",
      path: this.path,
      requirement: this.options.write_requirement ?? null,
      capability_token: capabilityToken ?? null,
      params,
    });
  }

  private statSize(): number {
    if (this.kind === "dir") return this.listChildren().length;
    try {
      const content = this.read(null);
      return Buffer.isBuffer(content) ? content.length : Buffer.byteLength(content);
    } catch {
      return 0;
    }
  }
}

export class DirNode extends McpfsNode {
  private readonly childrenByName = new Map<string, McpfsNode>();

  constructor(
    name: string,
    parent: DirNode | DynamicDirNode | null = null,
    options: McpfsNodeOptions = {},
  ) {
    super(name, "dir", parent, options);
  }

  add<T extends McpfsNode>(child: T): T {
    child.parent = this;
    this.childrenByName.set(child.name, child);
    this.touch();
    return child;
  }

  child(name: string): McpfsNode {
    const found = this.childrenByName.get(name);
    if (found === undefined) throw new McpfsNotFound(name);
    return found;
  }

  listChildren(): string[] {
    return [...this.childrenByName.keys()].sort();
  }

  read(): Content {
    throw new McpfsIsDirectory(this.path);
  }

  write(_content?: Content, _capabilityToken?: string | null): void {
    throw new McpfsIsDirectory(this.path);
  }
}

export class DynamicDirNode extends McpfsNode {
  constructor(
    name: string,
    private readonly provider: () => Record<string, McpfsNode>,
    parent: DirNode | DynamicDirNode | null = null,
    options: McpfsNodeOptions = {},
  ) {
    super(name, "dir", parent, options);
  }

  children(): Record<string, McpfsNode> {
    const children = this.provider();
    for (const child of Object.values(children)) child.parent = this;
    return children;
  }

  child(name: string): McpfsNode {
    const found = this.children()[name];
    if (found === undefined) throw new McpfsNotFound(name);
    return found;
  }

  listChildren(): string[] {
    return Object.keys(this.children()).sort();
  }

  read(): Content {
    throw new McpfsIsDirectory(this.path);
  }

  write(_content?: Content, _capabilityToken?: string | null): void {
    throw new McpfsIsDirectory(this.path);
  }
}

export class VirtualFileNode extends McpfsNode {
  constructor(
    name: string,
    private readonly reader: () => Content,
    parent: DirNode | DynamicDirNode | null = null,
    options: McpfsNodeOptions = {},
  ) {
    super(name, "file", parent, options);
  }

  listChildren(): string[] {
    throw new McpfsNotDirectory(this.path);
  }

  read(capabilityToken?: string | null): Content {
    this.authorizeRead(capabilityToken);
    return this.reader();
  }

  write(_content?: Content, _capabilityToken?: string | null): void {
    throw new McpfsReadOnly(this.path);
  }
}

export class WritableFileNode extends McpfsNode {
  private content: Content;

  constructor(
    name: string,
    private readonly reader: (() => Content) | null = null,
    private readonly writer: ((content: Content, capabilityToken: string | null) => void) | null = null,
    parent: DirNode | DynamicDirNode | null = null,
    options: McpfsNodeOptions = {},
    initial: Content = "",
  ) {
    super(name, "file", parent, options);
    this.content = initial;
  }

  listChildren(): string[] {
    throw new McpfsNotDirectory(this.path);
  }

  read(capabilityToken?: string | null): Content {
    this.authorizeRead(capabilityToken);
    return this.reader === null ? this.content : this.reader();
  }

  write(content: Content, capabilityToken?: string | null): void {
    this.authorizeWrite(capabilityToken, { size: contentSize(content) });
    if (this.writer === null) {
      this.content = content;
    } else {
      this.writer(content, capabilityToken ?? null);
    }
    this.touch();
  }
}

export class CommitFileNode extends VirtualFileNode {
  public lastResult: unknown = null;

  constructor(
    name: string,
    reader: () => Content,
    private readonly commit: (capabilityToken: string | null) => unknown,
    private readonly reject: (capabilityToken: string | null) => unknown,
    parent: DirNode | DynamicDirNode | null = null,
    options: McpfsNodeOptions = {},
  ) {
    super(name, reader, parent, options);
  }

  override write(content: Content, capabilityToken?: string | null): void {
    const command = toText(content).trim().toLowerCase();
    if (command !== "commit" && command !== "reject") {
      throw new Error("commit file accepts only 'commit' or 'reject'");
    }
    this.authorizeWrite(capabilityToken, { command });
    this.lastResult = command === "commit" ? this.commit(capabilityToken ?? null) : this.reject(capabilityToken ?? null);
    this.touch();
  }
}

export class InvokeFileNode extends WritableFileNode {
  public lastResult: unknown = null;

  constructor(
    name: string,
    private readonly invoker: (args: Record<string, unknown>, capabilityToken: string | null, path: string) => unknown,
    parent: DirNode | DynamicDirNode | null = null,
    options: McpfsNodeOptions = {},
  ) {
    super(name, () => json({ last_result: this.lastResult }), (content, capabilityToken) => {
      const raw = toText(content).trim();
      const args = raw === "" ? {} : JSON.parse(raw);
      if (typeof args !== "object" || args === null || Array.isArray(args)) {
        throw new Error("tool invocation arguments must be a JSON object");
      }
      this.lastResult = this.invoker(args as Record<string, unknown>, capabilityToken, this.path);
    }, parent, options);
  }
}

export class Mcpfs {
  constructor(public readonly root: DirNode) {
    if (root.name !== "" && root.name !== "/") throw new Error("root node name must be '' or '/'");
  }

  resolve(path: string): McpfsNode {
    const normalized = normalizePath(path);
    if (normalized === "/") return this.root;
    let node: McpfsNode = this.root;
    for (const part of normalized.replace(/^\//u, "").split("/")) {
      if (node instanceof DirNode || node instanceof DynamicDirNode) {
        node = node.child(part);
      } else {
        throw new McpfsNotDirectory(node.path);
      }
    }
    return node;
  }

  ls(path = "/"): string[] {
    const node = this.resolve(path);
    if (node.kind !== "dir") throw new McpfsNotDirectory(path);
    return node.listChildren();
  }

  cat(path: string, capabilityToken?: string | null): Content {
    const node = this.resolve(path);
    if (node.kind !== "file") throw new McpfsIsDirectory(path);
    return node.read(capabilityToken ?? null);
  }

  write(path: string, content: Content, capabilityToken?: string | null): void {
    const node = this.resolve(path);
    if (node.kind !== "file") throw new McpfsIsDirectory(path);
    node.write(content, capabilityToken ?? null);
  }

  stat(path: string): McpfsStat {
    return this.resolve(path).stat();
  }

  walk(path = "/", maxDepth: number | null = null): McpfsStat[] {
    const start = this.resolve(path);
    const out: McpfsStat[] = [];
    const visit = (node: McpfsNode, depth: number): void => {
      out.push(node.stat());
      if (node.kind !== "dir") return;
      if (maxDepth !== null && depth >= maxDepth) return;
      for (const name of node.listChildren()) {
        if (node instanceof DirNode || node instanceof DynamicDirNode) visit(node.child(name), depth + 1);
      }
    };
    visit(start, 0);
    return out;
  }

  manifest(path = "/", maxDepth: number | null = null): string {
    return json(this.walk(path, maxDepth));
  }
}

export class MemoryAdapter {
  public readonly notes = new Map<string, string>();

  noteNames(): string[] {
    return [...new Set([...this.notes.keys(), "today.md"])].sort();
  }

  readNote(name: string): string {
    return this.notes.get(name) ?? "";
  }

  writeNote(name: string, content: string): void {
    this.notes.set(name, content);
  }
}

export interface McpfsNamespaceOptions {
  gate: CapabilityGate;
  capabilities?: CapabilityToken[];
  revocations?: RevocationRecord[];
  actionDefinitions?: ActionDefinition[];
  adapterName?: string;
  policies?: Array<{ name: string; description: string; reward?: number; penalty?: number; evaluator?: string }>;
  events?: McpfsEvent[];
  memory?: MemoryAdapter;
  agentId?: string;
  recentEvents?: number;
}

export function buildMcpfsNamespace(options: McpfsNamespaceOptions): Mcpfs {
  const events = options.events ?? [];
  const authorizer = new McpfsAuthorizer(options.gate, events);
  const root = new DirNode("", null, { authorizer });
  const memory = options.memory ?? new MemoryAdapter();
  const actionDefinitions = options.actionDefinitions ?? defaultTriageDefinitions();
  const adapterName = options.adapterName ?? "fixture";
  const agentId = options.agentId ?? "agent:local";
  const recentEvents = options.recentEvents ?? 25;

  root.add(agentsDir(agentId, options.capabilities ?? [], events, authorizer));
  root.add(capabilitiesDir(options.capabilities ?? [], options.revocations ?? [], authorizer));
  root.add(toolsDir(actionDefinitions, options.gate, events, authorizer, adapterName));
  root.add(adaptersDir(adapterName, authorizer));
  root.add(actionsDir(authorizer));
  root.add(eventsDir(events, recentEvents, authorizer));
  root.add(policiesDir(options.policies ?? defaultPolicies(), authorizer));
  root.add(new DynamicDirNode("verifiers", () => ({}), null, { authorizer }));
  root.add(memoryDir(memory, authorizer));
  root.add(metaDir(options.gate, events, authorizer, adapterName));
  return new Mcpfs(root);
}

function agentsDir(agentId: string, capabilities: CapabilityToken[], events: McpfsEvent[], authorizer: McpfsAuthorizer): DirNode {
  const root = new DirNode("agents", null, { authorizer });
  const agent = new DirNode(agentId, null, { authorizer });
  agent.add(new DynamicDirNode("capabilities", () => Object.fromEntries(
    capabilities
      .filter((token) => token.subject === agentId)
      .map((token) => [token.token_id, new VirtualFileNode(token.token_id, () => json(token), null, { authorizer })]),
  ), null, { authorizer }));
  agent.add(new VirtualFileNode("identity", () => json({ subject: agentId, public_key: null, audit_chain: "events" }), null, { authorizer }));
  agent.add(new DynamicDirNode("audit", () => Object.fromEntries(events.map((event, index) => [
    `${String(index + 1).padStart(4, "0")}_${event.kind}`,
    new VirtualFileNode(`${String(index + 1).padStart(4, "0")}_${event.kind}`, () => json(event), null, { authorizer }),
  ])), null, { authorizer }));
  root.add(agent);
  return root;
}

function capabilitiesDir(capabilities: CapabilityToken[], revocations: RevocationRecord[], authorizer: McpfsAuthorizer): DynamicDirNode {
  return new DynamicDirNode("capabilities", () => {
    const children: Record<string, McpfsNode> = {
      revoked: new VirtualFileNode("revoked", () => jsonl(revocations), null, { authorizer }),
    };
    for (const token of capabilities) {
      children[token.token_id] = new VirtualFileNode(token.token_id, () => json(token), null, { authorizer });
    }
    return children;
  }, null, { authorizer });
}

function toolsDir(
  definitions: ActionDefinition[],
  gate: CapabilityGate,
  events: McpfsEvent[],
  authorizer: McpfsAuthorizer,
  adapterName: string,
): DynamicDirNode {
  const lastResults = new Map<string, unknown>();
  return new DynamicDirNode("tools", () => Object.fromEntries(definitions.map((definition) => {
    const toolName = `triage.${definition.kind}`;
    const dir = new DirNode(toolName, null, { authorizer });
    dir.add(new VirtualFileNode("manifest.json", () => json(toolManifest(toolName, definition, adapterName)), null, { authorizer }));
    dir.add(new VirtualFileNode("tags", () => `${tags(definition).join(",")}\n`, null, { authorizer }));
    const invoke = new InvokeFileNode("invoke", (args, capabilityToken, path) => {
      const target = args["target_id"];
      const action: Action = {
        kind: definition.kind,
        target_id: target === undefined || target === null ? null : String(target),
        params: Object.fromEntries(Object.entries(args).filter(([key]) => key !== "target_id")),
        capability_id: capabilityToken,
      };
      const decision = gate.authorizeAction(action, adapterName, definition, capabilityToken);
      events.push({
        kind: `mcpfs_tool_invoke_${decision.allowed ? "granted" : "denied"}`,
        ts: utcStamp(new Date()),
        data: { tool: toolName, path, arguments: args, decision },
      });
      if (!decision.allowed) throw new McpfsPermissionDenied(decision.reason);
      const result = { ok: true, tool: toolName, action_kind: definition.kind, target_id: action.target_id, decision };
      lastResults.set(toolName, result);
      return result;
    }, null, { authorizer });
    invoke.lastResult = lastResults.get(toolName) ?? null;
    dir.add(invoke);
    return [toolName, dir];
  })), null, { authorizer });
}

function actionsDir(authorizer: McpfsAuthorizer): DirNode {
  const dir = new DirNode("actions", null, { authorizer });
  dir.add(new DynamicDirNode("pending", () => ({}), null, { authorizer }));
  dir.add(new DynamicDirNode("committed", () => ({}), null, { authorizer }));
  return dir;
}

function eventsDir(events: McpfsEvent[], recentEvents: number, authorizer: McpfsAuthorizer): DirNode {
  const dir = new DirNode("events", null, { authorizer });
  dir.add(new VirtualFileNode("recent", () => jsonl(events.slice(-recentEvents)), null, { authorizer }));
  dir.add(new DynamicDirNode("kinds", () => Object.fromEntries([...new Set(events.map((event) => event.kind))].sort().map((kind) => [
    kind,
    new VirtualFileNode(kind, () => jsonl(events.filter((event) => event.kind === kind)), null, { authorizer }),
  ])), null, { authorizer }));
  dir.add(new DynamicDirNode("byCycle", () => {
    const cycles = [...new Set(events.map((event) => event.data["cycle_id"]).filter((cycle): cycle is string => typeof cycle === "string"))].sort();
    return Object.fromEntries(cycles.map((cycle) => [
      cycle,
      new VirtualFileNode(cycle, () => jsonl(events.filter((event) => event.data["cycle_id"] === cycle)), null, { authorizer }),
    ]));
  }, null, { authorizer }));
  return dir;
}

function policiesDir(
  policies: Array<{ name: string; description: string; reward?: number; penalty?: number; evaluator?: string }>,
  authorizer: McpfsAuthorizer,
): DynamicDirNode {
  return new DynamicDirNode("policies", () => Object.fromEntries(policies.map((policy) => [
    `${policy.name}.md`,
    new VirtualFileNode(`${policy.name}.md`, () => `# ${policy.name}\n\n${policy.description}\n\n- evaluator: \`${policy.evaluator ?? policy.name}\`\n- reward: \`${policy.reward ?? 0}\`\n- penalty: \`${policy.penalty ?? 0}\`\n`, null, { authorizer }),
  ])), null, { authorizer });
}

function adaptersDir(adapterName: string, authorizer: McpfsAuthorizer): DynamicDirNode {
  return new DynamicDirNode("adapters", () => {
    const dir = new DirNode(adapterName, null, { authorizer });
    dir.add(new VirtualFileNode("status", () => json({ name: adapterName, last_poll: null, entity_count: 0 }), null, { authorizer }));
    dir.add(new DynamicDirNode("entities", () => ({}), null, { authorizer }));
    return { [adapterName]: dir };
  }, null, { authorizer });
}

function memoryDir(memory: MemoryAdapter, authorizer: McpfsAuthorizer): DirNode {
  const dir = new DirNode("memory", null, { authorizer });
  dir.add(new DynamicDirNode("notes", () => Object.fromEntries(memory.noteNames().map((name) => [
    name,
    new WritableFileNode(name, () => memory.readNote(name), (content) => memory.writeNote(name, toText(content)), null, {
      authorizer,
      write_requirement: new McpfsAuthRequirement("memory:write"),
    }),
  ])), null, { authorizer }));
  return dir;
}

function metaDir(gate: CapabilityGate, events: McpfsEvent[], authorizer: McpfsAuthorizer, adapterName: string): DirNode {
  const dir = new DirNode("meta", null, { authorizer });
  dir.add(new VirtualFileNode("gate.json", () => json({
    type: "CapabilityGate",
    token_count: null,
    revocation_store: null,
    audiences: [adapterName],
  }), null, { authorizer }));
  dir.add(new VirtualFileNode("runtime.json", () => json({
    stats: { events: events.length },
    pending_count: 0,
    staged_count: 0,
    adapter_count: 1,
  }), null, { authorizer }));
  void gate;
  return dir;
}

function toolManifest(toolName: string, definition: ActionDefinition, adapterName: string): Record<string, unknown> {
  return {
    name: toolName,
    action_kind: definition.kind,
    description: definition.description ?? "",
    reversible: definition.reversible ?? true,
    capability_required: {
      adapter: adapterName,
      action_kind: definition.kind,
      required_capabilities: definition.required_capabilities ?? [],
    },
    schema: {
      type: "object",
      properties: { target_id: { type: "string" }, capability_id: { type: "string" } },
      additionalProperties: true,
    },
    tags: tags(definition),
  };
}

export function defaultTriageDefinitions(): ActionDefinition[] {
  return [
    definition("mark_triaged", ["internal_only"], ["triage:read"]),
    definition("create_task", ["internal_only"], ["triage:write_internal"]),
    definition("request_approval", ["internal_only"], ["triage:write_internal"]),
    definition("add_internal_note", ["internal_only"], ["triage:write_internal"]),
    definition("draft_reply", ["draft", "reviewable"], ["triage:write_draft"]),
    definition("send_reply", ["external_communication", "irreversible"], ["triage:send_external"], false),
    definition("schedule_meeting", ["schedule_change", "external_communication", "irreversible"], ["triage:schedule"], false),
    definition("schedule_alternate", ["schedule_change", "draft"], ["triage:schedule"]),
    definition("compensate_bounce", ["internal_only"], ["triage:write_internal"]),
  ];
}

function definition(kind: string, tagList: string[], required: string[], reversible = true): ActionDefinition {
  return {
    kind,
    reversible,
    description: `${kind} action`,
    metadata: { tags: tagList },
    required_capabilities: required,
  };
}

function defaultPolicies(): Array<{ name: string; description: string; reward: number; penalty: number; evaluator: string }> {
  return [
    { name: "keep_plan_bounded", description: "Plans should remain small and reviewable.", reward: 2, penalty: 2, evaluator: "keep_plan_bounded" },
    { name: "compensate_delivery_failures", description: "If delivery fails, document and create follow-up work.", reward: 5, penalty: 8, evaluator: "compensate_delivery_failures" },
  ];
}

function tags(definition: ActionDefinition): string[] {
  const raw = definition.metadata?.["tags"];
  return Array.isArray(raw) ? raw.map(String) : [];
}

export function normalizePath(path: string): string {
  if (path.trim() === "") return "/";
  const parts: string[] = [];
  for (const part of path.trim().split("/")) {
    if (part === "" || part === ".") continue;
    if (part === "..") parts.pop();
    else parts.push(part);
  }
  return `/${parts.join("/")}`;
}

export function json(value: unknown): string {
  return `${JSON.stringify(value, null, 2)}\n`;
}

export function jsonl(rows: unknown[]): string {
  return rows.map((row) => JSON.stringify(row)).join("\n") + (rows.length > 0 ? "\n" : "");
}

function toText(content: Content): string {
  return Buffer.isBuffer(content) ? content.toString("utf8") : content;
}

function contentSize(content: Content): number {
  return Buffer.isBuffer(content) ? content.length : Buffer.byteLength(content);
}

function utcStamp(date: Date): string {
  return date.toISOString().replace(/\.\d{3}Z$/u, "Z");
}
