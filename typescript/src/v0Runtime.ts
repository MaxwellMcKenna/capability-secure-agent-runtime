import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync, appendFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import {
  Action,
  ActionDefinition,
  ActionRegistry,
  CapabilityGate,
  CapabilityToken,
  DurableRevocationStore,
  InMemoryRevocationStore,
  IssuerRegistry,
  RevocationRecord,
} from "./capabilities.js";
import { BitemporalStore, MemoryFact, parseFact, serializeFact, utcNow } from "./bitemporal.js";
import { CapabilityMiddleware, ToolCallRequest, ToolCallResponse } from "./mcpMiddleware.js";
import {
  Content,
  DirNode,
  DynamicDirNode,
  InvokeFileNode,
  Mcpfs,
  McpfsAuthorizer,
  McpfsNode,
  VirtualFileNode,
  WritableFileNode,
  defaultTriageDefinitions,
  json,
  jsonl,
  normalizePath,
  McpfsPermissionDenied,
} from "./mcpfs.js";
import { VectorIndex, toyEmbed } from "./memoryVector.js";

export interface V0RuntimeStatus {
  ready: boolean;
  identity: { agent_id: string; default_subject: string };
  gate: Record<string, unknown>;
  issuer_registry: Record<string, unknown>;
  mcpfs: Record<string, unknown>;
  memory: Record<string, unknown>;
  runtime: Record<string, unknown>;
}

interface RuntimeEvent {
  kind: string;
  ts: string;
  data: Record<string, unknown>;
}

const DEFAULT_SIGNING_KEY = "v0-runtime-demo-signing-key-32!!";

export class SyncFileRevocationStore implements DurableRevocationStore {
  private readonly records = new Map<string, RevocationRecord>();
  private readonly revoked = new Set<string>();

  constructor(private readonly path: string) {
    this.load();
  }

  is_revoked(tokenId: string): boolean {
    this.load();
    return this.revoked.has(tokenId);
  }

  revoke(tokenId: string, reason: string | null, ts: string): void {
    this.load();
    if (this.revoked.has(tokenId)) return;
    const record = { token_id: tokenId, reason, ts };
    mkdirSync(dirname(this.path), { recursive: true });
    appendFileSync(this.path, `${JSON.stringify(record)}\n`, "utf8");
    this.records.set(tokenId, record);
    this.revoked.add(tokenId);
  }

  list_revoked(since: string | null): RevocationRecord[] {
    this.load();
    return [...this.records.values()]
      .filter((record) => since === null || record.ts > since)
      .sort((left, right) => left.ts.localeCompare(right.ts) || left.token_id.localeCompare(right.token_id))
      .map((record) => ({ ...record }));
  }

  poll(since: string | null): [RevocationRecord[], string] {
    const rows = this.list_revoked(since);
    return [rows, rows.at(-1)?.ts ?? since ?? ""];
  }

  private load(): void {
    this.records.clear();
    this.revoked.clear();
    if (!existsSync(this.path)) return;
    for (const line of readFileSync(this.path, "utf8").split(/\r?\n/u)) {
      if (line.trim() === "") continue;
      const raw = JSON.parse(line) as Partial<RevocationRecord>;
      const record = { token_id: String(raw.token_id), reason: raw.reason ?? null, ts: String(raw.ts) };
      if (!this.records.has(record.token_id)) this.records.set(record.token_id, record);
      this.revoked.add(record.token_id);
    }
  }
}

export class V0Runtime {
  readonly config: Record<string, unknown>;
  readonly gate: CapabilityGate;
  readonly issuerRegistry: IssuerRegistry;
  readonly revocationStore: DurableRevocationStore;
  readonly eventLogPath: string;
  readonly memory: BitemporalStore;
  readonly vectors: VectorIndex;
  readonly mcpfs: Mcpfs;
  readonly middleware: CapabilityMiddleware;
  readonly registry: ActionRegistry;
  readonly events: RuntimeEvent[];
  readonly identity: { agent_id: string; default_subject: string };
  readonly adapterNames: string[];
  readonly revocationStoreKind: string;
  readonly gateAlg: string;
  private readonly issuedTokens: CapabilityToken[] = [];
  private shutdownFlag = false;
  defaultCapabilityId: string | null = null;

  private constructor(options: {
    config: Record<string, unknown>;
    gate: CapabilityGate;
    issuerRegistry: IssuerRegistry;
    revocationStore: DurableRevocationStore;
    eventLogPath: string;
    memory: BitemporalStore;
    vectors: VectorIndex;
    mcpfs: Mcpfs;
    middleware: CapabilityMiddleware;
    registry: ActionRegistry;
    events: RuntimeEvent[];
    identity: { agent_id: string; default_subject: string };
    adapterNames: string[];
    revocationStoreKind: string;
    gateAlg: string;
    defaultCapabilityId: string | null;
    issuedTokens: CapabilityToken[];
  }) {
    this.config = options.config;
    this.gate = options.gate;
    this.issuerRegistry = options.issuerRegistry;
    this.revocationStore = options.revocationStore;
    this.eventLogPath = options.eventLogPath;
    this.memory = options.memory;
    this.vectors = options.vectors;
    this.mcpfs = options.mcpfs;
    this.middleware = options.middleware;
    this.registry = options.registry;
    this.events = options.events;
    this.identity = options.identity;
    this.adapterNames = options.adapterNames;
    this.revocationStoreKind = options.revocationStoreKind;
    this.gateAlg = options.gateAlg;
    this.defaultCapabilityId = options.defaultCapabilityId;
    this.issuedTokens.push(...options.issuedTokens);
  }

  static boot(config: Record<string, unknown>): V0Runtime {
    const baseDir = String(config["__base_dir__"] ?? process.cwd());
    const identityConfig = objectAt(config, "identity");
    const identity = {
      agent_id: String(identityConfig["agent_id"] ?? "agent:local"),
      default_subject: String(identityConfig["default_subject"] ?? identityConfig["agent_id"] ?? "agent:local"),
    };
    const gateConfig = objectAt(config, "gate");
    const issuerRegistry = new IssuerRegistry();
    for (const issuer of arrayAt(gateConfig, "issuer_registry")) {
      const raw = asRecord(issuer, "gate.issuer_registry[]");
      issuerRegistry.register_issuer(
        String(raw["iss"]),
        String(raw["kid"]),
        String(raw["alg"] ?? "HS256") as "HS256" | "EdDSA",
        decodeKey(String(raw["verifying_key"])),
      );
    }
    const [revocationStore, revocationStoreKind] = revocationStoreFromConfig(gateConfig, baseDir);
    const signingKey = decodeKey(String(gateConfig["signing_key"] ?? DEFAULT_SIGNING_KEY));
    const gateAlg = String(gateConfig["alg"] ?? "HS256");
    if (gateAlg !== "HS256" && gateAlg !== "EdDSA") throw new Error(`unsupported gate.alg: ${gateAlg}`);
    const gate = new CapabilityGate({
      signing_key: signingKey,
      issuer_registry: issuerRegistry,
      audience: arrayAt(gateConfig, "audience").length === 0 ? ["v0-runtime", "memory", "mcpfs", "fixture"] : arrayAt(gateConfig, "audience").map(String),
      revocation_store: revocationStore,
    });
    const probe = gate.issue({ subject: identity.default_subject, adapter: "v0-runtime", allowed_actions: ["boot:verify"], alg: gateAlg as "HS256" | "EdDSA", signing_key: signingKey });
    const probeDecision = gate.authorizeAction({ kind: "boot:verify", target_id: "self", params: {}, capability_id: probe.token_id }, "v0-runtime", null, probe.token_id);
    if (!probeDecision.allowed) throw new Error(`gate boot verification failed: ${probeDecision.reason}`);

    const memoryConfig = objectAt(config, "memory");
    const auditConfig = objectAt(config, "audit");
    const dataDir = pathFrom(baseDir, String(memoryConfig["data_dir"] ?? "data/v0_runtime"));
    const eventLogPath = pathFrom(baseDir, String(auditConfig["event_log_path"] ?? `${dataDir}/events.jsonl`));
    const memoryPath = pathFrom(baseDir, String(memoryConfig["db_path"] ?? `${dataDir}/memory.json`));
    const vectorPath = pathFrom(baseDir, String(memoryConfig["vector_index_path"] ?? `${dataDir}/memory.vectors.json`));
    const events = loadEvents(eventLogPath);
    const memory = new BitemporalStore(memoryPath);
    const vectors = new VectorIndex(vectorPath);
    const registry = new ActionRegistry();
    registry.registerAll(defaultTriageDefinitions());
    const runtimeConfig = objectAt(config, "runtime");
    const issuedTokens = [probe];
    let defaultCapabilityId: string | null = null;
    if (runtimeConfig["issue_default_capability"] !== false) {
      const token = gate.issue({
        subject: identity.default_subject,
        adapter: "*",
        allowed_actions: ["draft_reply", "create_task", "add_internal_note", "memory:read", "memory:write", "memory:vector_search", "actions:commit"],
        granted_capabilities: ["triage:write_draft", "triage:write_internal", "memory:read", "memory:write"],
      });
      defaultCapabilityId = token.token_id;
      issuedTokens.push(token);
    }
    const adapterNames = adapterNamesFromConfig(config);
    const mcpfs = buildRuntimeMcpfs({
      gate,
      events,
      tokens: issuedTokens,
      revocationStore,
      registry,
      adapterName: adapterNames[0] ?? "fixture",
      identity,
      memory,
      vectors,
      vectorDim: Number(memoryConfig["vector_dim"] ?? 16),
      recentEvents: Number(objectAt(config, "mcpfs")["recent_events"] ?? 25),
    });
    const middleware = new CapabilityMiddleware({
      gate,
      registry,
      adapter_name: adapterNames[0] ?? "fixture",
      default_capability_id: defaultCapabilityId,
      audit_emitter: (kind, payload) => {
        events.push({ kind, ts: utcStamp(new Date()), data: payload });
        saveEvents(eventLogPath, events);
      },
    });
    return new V0Runtime({
      config,
      gate,
      issuerRegistry,
      revocationStore,
      eventLogPath,
      memory,
      vectors,
      mcpfs,
      middleware,
      registry,
      events,
      identity,
      adapterNames,
      revocationStoreKind,
      gateAlg,
      defaultCapabilityId,
      issuedTokens,
    });
  }

  static loadConfig(path: string): Record<string, unknown> {
    const text = readFileSync(path, "utf8");
    const parsed = path.endsWith(".json") ? JSON.parse(text) : parseTinyYaml(text);
    parsed["__base_dir__"] = dirname(resolve(path));
    return parsed;
  }

  runOnce(): Record<string, unknown> {
    this.audit("v0_runtime_tick", { adapters: this.adapterNames });
    return { changed_ids: [], decisions: [], pending: [], staged: [], stats: { events: this.events.length } };
  }

  async runAsync(): Promise<void> {
    this.audit("v0_runtime_run_async_started", { transport: objectAt(this.config, "mcp")["transport"] ?? null });
  }

  shutdown(): void {
    if (this.shutdownFlag) return;
    this.shutdownFlag = true;
    this.audit("v0_runtime_shutdown", { agent_id: this.identity.agent_id });
  }

  status(): V0RuntimeStatus {
    return {
      ready: !this.shutdownFlag,
      identity: this.identity,
      gate: {
        algorithm: this.gateAlg,
        token_count: this.issuedTokens.length,
        revoked_count: this.revocationStore.list_revoked(null).length,
        revocation_store: this.revocationStoreKind,
      },
      issuer_registry: { issuer_count: arrayAt(objectAt(this.config, "gate"), "issuer_registry").length },
      mcpfs: { root_children: this.mcpfs.ls("/"), node_count: this.mcpfs.walk("/", 5).length },
      memory: { fact_count: this.memory.listFactIds().length, vector_count: this.vectors.ids().length },
      runtime: { adapters: this.adapterNames, queue_size: 0, events: this.events.length },
    };
  }

  issueCapability(options: {
    adapter: string;
    allowed_actions: string[];
    granted_capabilities?: string[];
    subject?: string;
    target_ids?: string[] | null;
    caveats?: string[];
  }): CapabilityToken {
    const token = this.gate.issue({
      subject: options.subject ?? this.identity.default_subject,
      adapter: options.adapter,
      allowed_actions: options.allowed_actions,
      granted_capabilities: options.granted_capabilities ?? [],
      target_ids: options.target_ids ?? null,
      caveats: options.caveats ?? [],
    });
    this.issuedTokens.push(token);
    return token;
  }

  ls(path = "/"): string[] {
    return this.mcpfs.ls(path);
  }

  read(path: string, capabilityId: string | null = null): Content {
    return this.mcpfs.cat(path, capabilityId);
  }

  write(path: string, content: Content, capabilityId: string | null = null): void {
    this.mcpfs.write(path, content, capabilityId);
    saveEvents(this.eventLogPath, this.events);
  }

  invokeTool(toolName: string, args: Record<string, unknown>, capabilityId: string | null = null): Record<string, unknown> {
    const path = `/tools/${toolName}/invoke`;
    this.write(path, JSON.stringify(args), capabilityId);
    return JSON.parse(String(this.read(path)))["last_result"] as Record<string, unknown>;
  }

  interceptTool(name: string, args: Record<string, unknown>, capabilityId: string | null = null): ToolCallResponse {
    return this.middleware.intercept({ name, arguments: args, capability_id: capabilityId } satisfies ToolCallRequest);
  }

  insertMemoryFact(options: { subject: string; predicate: string; object_value: unknown; capability_id: string; fact_id?: string; valid_from?: string }): Record<string, unknown> {
    const memoryConfig = objectAt(this.config, "memory");
    const payload = {
      fact_id: options.fact_id ?? `fact_${options.subject}_${options.predicate}`.replaceAll(/[:/]/gu, "_"),
      subject: options.subject,
      predicate: options.predicate,
      object_value: options.object_value,
      valid_from: options.valid_from ?? utcNow(),
      valid_to: null,
      tx_from: "1970-01-01T00:00:00Z",
      tx_to: null,
      source: "v0-runtime",
      confidence: 1,
      tags: ["v0"],
      embedding: toyEmbed(`${options.subject} ${options.predicate} ${JSON.stringify(options.object_value)}`, Number(memoryConfig["vector_dim"] ?? 16)),
    };
    this.write("/memory/insert", JSON.stringify(payload), options.capability_id);
    return JSON.parse(String(this.read("/memory/insert")))["last_result"] as Record<string, unknown>;
  }

  queryMemoryAsOfValid(ts: string, capabilityId: string): MemoryFact[] {
    const root = `/memory/as-of/valid/${encodeURIComponent(ts)}`;
    return this.mcpfs.ls(root).flatMap((factId) =>
      String(this.mcpfs.cat(`${root}/${factId}`, capabilityId))
        .split(/\r?\n/u)
        .filter(Boolean)
        .map((line) => JSON.parse(line) as MemoryFact),
    );
  }

  resetStorageForDemo(): void {
    const memoryConfig = objectAt(this.config, "memory");
    const dataDir = String(memoryConfig["data_dir"] ?? "data/v0_runtime");
    if (existsSync(dataDir)) rmSync(dataDir, { recursive: true, force: true });
  }

  private audit(kind: string, data: Record<string, unknown>): void {
    this.events.push({ kind, ts: utcStamp(new Date()), data });
    saveEvents(this.eventLogPath, this.events);
  }
}

function buildRuntimeMcpfs(options: {
  gate: CapabilityGate;
  events: RuntimeEvent[];
  tokens: CapabilityToken[];
  revocationStore: DurableRevocationStore;
  registry: ActionRegistry;
  adapterName: string;
  identity: { agent_id: string; default_subject: string };
  memory: BitemporalStore;
  vectors: VectorIndex;
  vectorDim: number;
  recentEvents: number;
}): Mcpfs {
  const authorizer = new McpfsAuthorizer(options.gate, options.events);
  const root = new DirNode("", null, { authorizer });
  root.add(agentsDir(options.identity, options.tokens, options.events, authorizer));
  root.add(capabilitiesDir(options.tokens, options.revocationStore, authorizer));
  root.add(toolsDir(options.registry, options.gate, options.events, authorizer, options.adapterName));
  root.add(adaptersDir(options.adapterName, authorizer));
  root.add(actionsDir(authorizer));
  root.add(eventsDir(options.events, options.recentEvents, authorizer));
  root.add(new DynamicDirNode("policies", () => ({}), null, { authorizer }));
  root.add(new DynamicDirNode("verifiers", () => ({}), null, { authorizer }));
  root.add(memoryDir(options.memory, options.vectors, options.gate, options.vectorDim));
  root.add(metaDir(options, authorizer));
  return new Mcpfs(root);
}

function memoryDir(store: BitemporalStore, vectors: VectorIndex, gate: CapabilityGate, vectorDim: number): DirNode {
  const root = new DirNode("memory");
  let lastInsert: Record<string, unknown> | null = null;
  root.add(new WritableFileNode("insert", () => json({ last_result: lastInsert }), (content, capabilityToken) => {
    const raw = JSON.parse(toText(content)) as Record<string, unknown>;
    const embedding = Array.isArray(raw["embedding"]) ? raw["embedding"].map(Number) : null;
    delete raw["embedding"];
    const fact = parseFact(JSON.stringify(raw));
    const stored = store.insert(fact, gate, capabilityToken ?? "");
    vectors.add(stored.fact_id, embedding ?? toyEmbed(`${stored.subject} ${stored.predicate} ${JSON.stringify(stored.object_value)}`, vectorDim));
    lastInsert = { ok: true, fact: stored };
  }));
  root.add(new DynamicDirNode("facts", () => Object.fromEntries(store.listFactIds().map((factId) => [
    factId,
    new VirtualFileNode(factId, () => serializeFact(store.getCurrent(factId, gate, ""))),
  ]))));
  const asOf = new DirNode("as-of");
  const valid = new DynamicDirNode("valid", () => ({}));
  valid.child = ((name: string): McpfsNode => {
    const ts = decodeURIComponent(name);
    return new DynamicDirNode(name, () => snapshotChildren(store, gate, { valid_at: ts }));
  }) as DynamicDirNode["child"];
  valid.listChildren = (() => ["{ts}"]) as DynamicDirNode["listChildren"];
  asOf.add(valid);
  root.add(asOf);
  return root;
}

function snapshotChildren(store: BitemporalStore, gate: CapabilityGate, options: { valid_at?: string; tx_at?: string }): Record<string, McpfsNode> {
  return Object.fromEntries(store.listFactIds().map((factId) => [
    factId,
    new SnapshotNode(factId, store, gate, options),
  ]));
}

class SnapshotNode extends VirtualFileNode {
  constructor(
    private readonly factId: string,
    private readonly store: BitemporalStore,
    private readonly gate: CapabilityGate,
    private readonly snapshot: { valid_at?: string; tx_at?: string },
  ) {
    super(factId, () => "");
  }

  override read(capabilityToken?: string | null): Content {
    const rows = this.store.query({
      valid_at: this.snapshot.valid_at,
      tx_at: this.snapshot.tx_at,
      gate: this.gate,
      capability_id: capabilityToken ?? "",
    });
    return rows.filter((fact) => fact.fact_id === this.factId).map(serializeFact).join("\n") + "\n";
  }
}

function toolsDir(registry: ActionRegistry, gate: CapabilityGate, events: RuntimeEvent[], authorizer: McpfsAuthorizer, adapterName: string): DynamicDirNode {
  const lastResults = new Map<string, unknown>();
  return new DynamicDirNode("tools", () => Object.fromEntries(Object.values(registry.definitions).map((definition) => {
    const toolName = `triage.${definition.kind}`;
    const dir = new DirNode(toolName, null, { authorizer });
    dir.add(new VirtualFileNode("manifest.json", () => json({ name: toolName, action_kind: definition.kind, required_capabilities: definition.required_capabilities ?? [] }), null, { authorizer }));
    dir.add(new VirtualFileNode("tags", () => `${tags(definition).join(",")}\n`, null, { authorizer }));
    const invoke = new InvokeFileNode("invoke", (args, capabilityToken, path) => {
      const target = args["target_id"];
      const action: Action = { kind: definition.kind, target_id: target == null ? null : String(target), params: args, capability_id: capabilityToken };
      const decision = gate.authorizeAction(action, adapterName, definition, capabilityToken);
      events.push({ kind: `mcpfs_tool_invoke_${decision.allowed ? "granted" : "denied"}`, ts: utcStamp(new Date()), data: { tool: toolName, path, arguments: args, decision } });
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

function agentsDir(identity: { agent_id: string }, tokens: CapabilityToken[], events: RuntimeEvent[], authorizer: McpfsAuthorizer): DirNode {
  const root = new DirNode("agents", null, { authorizer });
  const agent = new DirNode(identity.agent_id, null, { authorizer });
  agent.add(new DynamicDirNode("capabilities", () => Object.fromEntries(tokens.filter((token) => token.subject === identity.agent_id).map((token) => [token.token_id, new VirtualFileNode(token.token_id, () => json(token), null, { authorizer })])), null, { authorizer }));
  agent.add(new VirtualFileNode("identity", () => json(identity), null, { authorizer }));
  agent.add(new DynamicDirNode("audit", () => Object.fromEntries(events.map((event, index) => [`${index + 1}_${event.kind}`, new VirtualFileNode(`${index + 1}_${event.kind}`, () => json(event), null, { authorizer })])), null, { authorizer }));
  root.add(agent);
  return root;
}

function capabilitiesDir(tokens: CapabilityToken[], store: DurableRevocationStore, authorizer: McpfsAuthorizer): DynamicDirNode {
  return new DynamicDirNode("capabilities", () => ({
    revoked: new VirtualFileNode("revoked", () => jsonl(store.list_revoked(null)), null, { authorizer }),
    ...Object.fromEntries(tokens.map((token) => [token.token_id, new VirtualFileNode(token.token_id, () => json(token), null, { authorizer })])),
  }), null, { authorizer });
}

function adaptersDir(adapterName: string, authorizer: McpfsAuthorizer): DynamicDirNode {
  return new DynamicDirNode("adapters", () => ({ [adapterName]: new DirNode(adapterName, null, { authorizer }) }), null, { authorizer });
}

function actionsDir(authorizer: McpfsAuthorizer): DirNode {
  const dir = new DirNode("actions", null, { authorizer });
  dir.add(new DynamicDirNode("pending", () => ({}), null, { authorizer }));
  dir.add(new DynamicDirNode("committed", () => ({}), null, { authorizer }));
  return dir;
}

function eventsDir(events: RuntimeEvent[], recentEvents: number, authorizer: McpfsAuthorizer): DirNode {
  const dir = new DirNode("events", null, { authorizer });
  dir.add(new VirtualFileNode("recent", () => jsonl(events.slice(-recentEvents)), null, { authorizer }));
  dir.add(new DynamicDirNode("kinds", () => Object.fromEntries([...new Set(events.map((event) => event.kind))].map((kind) => [kind, new VirtualFileNode(kind, () => jsonl(events.filter((event) => event.kind === kind)), null, { authorizer })])), null, { authorizer }));
  return dir;
}

function metaDir(options: { adapterName: string; events: RuntimeEvent[] }, authorizer: McpfsAuthorizer): DirNode {
  const dir = new DirNode("meta", null, { authorizer });
  dir.add(new VirtualFileNode("runtime.json", () => json({ adapter_count: 1, events: options.events.length }), null, { authorizer }));
  dir.add(new VirtualFileNode("gate.json", () => json({ type: "CapabilityGate", adapter: options.adapterName }), null, { authorizer }));
  return dir;
}

function loadEvents(path: string): RuntimeEvent[] {
  if (!existsSync(path)) return [];
  return readFileSync(path, "utf8").split(/\r?\n/u).filter(Boolean).map((line) => JSON.parse(line) as RuntimeEvent);
}

function saveEvents(path: string, events: RuntimeEvent[]): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, events.map((event) => JSON.stringify(event)).join("\n") + (events.length > 0 ? "\n" : ""), "utf8");
}

function revocationStoreFromConfig(config: Record<string, unknown>, baseDir: string): [DurableRevocationStore, string] {
  const raw = config["revocation_store"];
  if (raw === undefined || raw === "in_memory") return [new InMemoryRevocationStore(), "in_memory"];
  if (raw === "file") return [new SyncFileRevocationStore(pathFrom(baseDir, "data/v0_runtime/revocations.jsonl")), "file"];
  const mapping = asRecord(raw, "gate.revocation_store");
  const kind = String(mapping["kind"] ?? "in_memory");
  if (kind === "in_memory") return [new InMemoryRevocationStore(), "in_memory"];
  if (kind === "file" || kind === "feed") return [new SyncFileRevocationStore(pathFrom(baseDir, String(mapping["path"] ?? "data/v0_runtime/revocations.jsonl"))), kind];
  throw new Error(`unsupported gate.revocation_store.kind: ${kind}`);
}

function adapterNamesFromConfig(config: Record<string, unknown>): string[] {
  const adapters = arrayAt(config, "adapters")
    .map((entry) => asRecord(entry, "adapters[]"))
    .filter((entry) => entry["enabled"] !== false)
    .map((entry) => String(entry["kind"] ?? "Fixture").toLowerCase());
  return adapters.length === 0 ? ["fixture"] : adapters;
}

function objectAt(value: Record<string, unknown>, key: string): Record<string, unknown> {
  const found = value[key];
  return found === undefined ? {} : asRecord(found, key);
}

function arrayAt(value: Record<string, unknown>, key: string): unknown[] {
  const found = value[key];
  return found === undefined ? [] : Array.isArray(found) ? found : [];
}

function asRecord(value: unknown, name: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new Error(`${name} must be an object`);
  return value as Record<string, unknown>;
}

function pathFrom(baseDir: string, value: string): string {
  return value.startsWith("/") ? value : resolve(baseDir, value);
}

function decodeKey(value: string): Buffer | string {
  if (value.startsWith("hex:")) return Buffer.from(value.slice(4), "hex");
  if (value.startsWith("base64:")) return Buffer.from(value.slice(7), "base64");
  return value;
}

function tags(definition: ActionDefinition): string[] {
  const raw = definition.metadata?.["tags"];
  return Array.isArray(raw) ? raw.map(String) : [];
}

function toText(content: Content): string {
  return Buffer.isBuffer(content) ? content.toString("utf8") : content;
}

function utcStamp(date: Date): string {
  return date.toISOString().replace(/\.\d{3}Z$/u, "Z");
}

function parseTinyYaml(text: string): Record<string, unknown> {
  const root: Record<string, unknown> = {};
  const stack: Array<[number, Record<string, unknown> | unknown[]]> = [[-1, root]];
  const lines = text.split(/\r?\n/u);
  for (let i = 0; i < lines.length; i += 1) {
    const clean = lines[i]!.split("#", 1)[0]!.trimEnd();
    if (clean.trim() === "") continue;
    const indent = clean.length - clean.trimStart().length;
    while (indent <= stack.at(-1)![0]) stack.pop();
    const parent = stack.at(-1)![1];
    const stripped = clean.trim();
    if (stripped.startsWith("- ")) {
      if (!Array.isArray(parent)) throw new Error("YAML list item has non-list parent");
      const itemText = stripped.slice(2).trim();
      if (itemText.includes(":")) {
        const [key, ...rest] = itemText.split(":");
        const item: Record<string, unknown> = { [key!.trim()]: scalar(rest.join(":").trim()) };
        parent.push(item);
        stack.push([indent, item]);
      } else {
        parent.push(scalar(itemText));
      }
      continue;
    }
    const [key, ...rest] = stripped.split(":");
    const value = rest.join(":").trim();
    if (Array.isArray(parent)) throw new Error("YAML mapping entry has list parent");
    if (value !== "") {
      parent[key!.trim()] = scalar(value);
    } else {
      const child: Record<string, unknown> | unknown[] = nextIsList(lines, i, indent) ? [] : {};
      parent[key!.trim()] = child;
      stack.push([indent, child]);
    }
  }
  return root;
}

function nextIsList(lines: string[], index: number, indent: number): boolean {
  for (const line of lines.slice(index + 1)) {
    const clean = line.split("#", 1)[0]!.trimEnd();
    if (clean.trim() === "") continue;
    const nextIndent = clean.length - clean.trimStart().length;
    return nextIndent > indent && clean.trim().startsWith("- ");
  }
  return false;
}

function scalar(value: string): unknown {
  if (value === "true") return true;
  if (value === "false") return false;
  if (value === "null") return null;
  if (value.startsWith("[") && value.endsWith("]")) {
    const inner = value.slice(1, -1).trim();
    return inner === "" ? [] : inner.split(",").map((part) => scalar(part.trim()));
  }
  if (/^-?\d+$/u.test(value)) return Number.parseInt(value, 10);
  if (/^-?\d+\.\d+$/u.test(value)) return Number.parseFloat(value);
  return value.replace(/^["']|["']$/gu, "");
}
