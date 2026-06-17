/**
 * AI-native TypeScript SDK – browser/node-compatible protocol clients.
 *
 * Provides typed wrappers for agents, instruments, verifiers, stores,
 * proofs, and events.  All side-effect operations require an explicit
 * policy/capability/proof input (the `policy` parameter).
 *
 * This module mirrors the Python SDK (python_sdk.py) and uses the same
 * canonical object references (ai://<kind>/<id>) and protocol envelope
 * format.
 */

// ---------------------------------------------------------------------------
// Exceptions
// ---------------------------------------------------------------------------

export class SDKError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SDKError";
  }
}

export class PolicyRequiredError extends SDKError {
  constructor(operation: string) {
    super(`Operation '${operation}' requires explicit policy/capability/proof input. Pass a non-null value to proceed.`);
    this.name = "PolicyRequiredError";
  }
}

export class AuthorizationError extends SDKError {
  constructor(message: string) {
    super(message);
    this.name = "AuthorizationError";
  }
}

export class SerializationError extends SDKError {
  constructor(message: string) {
    super(message);
    this.name = "SerializationError";
  }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function nowISO(): string {
  return new Date().toISOString();
}

function generateId(): string {
  // crypto.randomUUID is available in modern browsers and Node 19+
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  // Fallback for older environments
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    const v = c === "x" ? r : (r & 0x3) | 0x8;
    return v.toString(16);
  });
}

function requirePolicy(policy: unknown, operation: string): void {
  if (policy === null || policy === undefined) {
    throw new PolicyRequiredError(operation);
  }
}

function cryptoKeyBytes(secret: Uint8Array | string): ArrayBuffer {
  const bytes = typeof secret === "string" ? new TextEncoder().encode(secret) : secret;
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer as ArrayBuffer;
}

// ---------------------------------------------------------------------------
// Canonical JSON (deterministic, for signing)
// ---------------------------------------------------------------------------

function canonicalJson(data: Record<string, unknown>): string {
  return JSON.stringify(data, Object.keys(data).sort(), 0);
}

// ---------------------------------------------------------------------------
// Object reference helpers
// ---------------------------------------------------------------------------

const VALID_KINDS = new Set([
  "principal",
  "intent",
  "capsule",
  "capability",
  "agent",
  "instrument",
  "contract",
  "proof",
  "event",
  "memory",
  "constraint",
  "resource",
  "route",
  "commit",
]);

export function makeObjectRef(kind: string, objectId: string): string {
  if (!VALID_KINDS.has(kind)) {
    throw new SDKError(`Unknown object kind: ${kind}`);
  }
  if (!objectId) {
    throw new SDKError("objectId must be non-empty");
  }
  if (objectId.includes("/") || objectId.includes("?") || objectId.includes("#") || objectId.includes("..")) {
    throw new SDKError(`objectId contains invalid characters: ${objectId}`);
  }
  return `ai://${kind}/${objectId}`;
}

export function parseObjectRef(ref: string): { kind: string; objectId: string } {
  if (!ref.startsWith("ai://")) {
    throw new SDKError(`Invalid object reference: must start with 'ai://'`);
  }
  const remainder = ref.slice(5);
  const parts = remainder.split("/");
  if (parts.length !== 2 || !parts[0] || !parts[1]) {
    throw new SDKError(`Invalid object reference: expected ai://<kind>/<id>`);
  }
  const [kind, objectId] = parts;
  if (!VALID_KINDS.has(kind)) {
    throw new SDKError(`Unknown object kind: ${kind}`);
  }
  return { kind, objectId };
}

// ---------------------------------------------------------------------------
// Protocol envelope
// ---------------------------------------------------------------------------

const VALID_PROTOCOLS = new Set([
  "intent",
  "capsule",
  "capability",
  "agent_port",
  "contract",
  "proof",
  "mesh",
  "instrument",
  "memory",
  "economy",
  "human_control",
  "oldworld_adapter",
]);

export interface ProtocolEnvelope {
  envelopeId: string;
  protocol: string;
  messageType: string;
  senderRef: string;
  recipientRef: string;
  body: Record<string, unknown>;
  objectRefs: string[];
  nonce: string;
  createdAt: string;
  signature: string;
}

export function createEnvelope(
  protocol: string,
  messageType: string,
  senderRef: string,
  recipientRef: string,
  body: Record<string, unknown>,
  objectRefs?: string[],
  nonce?: string,
  createdAt?: string,
): ProtocolEnvelope {
  if (!VALID_PROTOCOLS.has(protocol)) {
    throw new SDKError(`Unknown protocol: ${protocol}`);
  }
  parseObjectRef(senderRef);
  parseObjectRef(recipientRef);
  if (objectRefs) {
    for (const ref of objectRefs) {
      parseObjectRef(ref);
    }
  }
  return {
    envelopeId: generateId(),
    protocol,
    messageType,
    senderRef,
    recipientRef,
    body,
    objectRefs: objectRefs ?? [],
    nonce: nonce ?? generateId(),
    createdAt: createdAt ?? nowISO(),
    signature: "",
  };
}

export async function signEnvelope(
  envelope: ProtocolEnvelope,
  secret: Uint8Array | string,
): Promise<ProtocolEnvelope> {
  const keyBytes = cryptoKeyBytes(secret);
  const data = canonicalJson({
    envelopeId: envelope.envelopeId,
    protocol: envelope.protocol,
    messageType: envelope.messageType,
    senderRef: envelope.senderRef,
    recipientRef: envelope.recipientRef,
    body: envelope.body,
    objectRefs: envelope.objectRefs,
    nonce: envelope.nonce,
    createdAt: envelope.createdAt,
  });
  const key = await crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const sig = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(data));
  envelope.signature = Array.from(new Uint8Array(sig))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
  return envelope;
}

export async function verifyEnvelope(
  envelope: ProtocolEnvelope,
  secret: Uint8Array | string,
): Promise<boolean> {
  if (!envelope.signature) {
    return false;
  }
  const keyBytes = cryptoKeyBytes(secret);
  const data = canonicalJson({
    envelopeId: envelope.envelopeId,
    protocol: envelope.protocol,
    messageType: envelope.messageType,
    senderRef: envelope.senderRef,
    recipientRef: envelope.recipientRef,
    body: envelope.body,
    objectRefs: envelope.objectRefs,
    nonce: envelope.nonce,
    createdAt: envelope.createdAt,
  });
  const key = await crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["verify"],
  );
  const sigBytes = new Uint8Array(
    envelope.signature.match(/.{1,2}/g)!.map((hex) => parseInt(hex, 16)),
  );
  return crypto.subtle.verify("HMAC", key, sigBytes, new TextEncoder().encode(data));
}

// ---------------------------------------------------------------------------
// Agent SDK
// ---------------------------------------------------------------------------

export interface AgentConfig {
  agentId: string;
  displayName?: string;
  secret?: Uint8Array;
  policyRef?: string;
}

export interface SignedEnvelope {
  envelopeId: string;
  senderId: string;
  recipientId: string;
  messageType: string;
  payload: Record<string, unknown>;
  signature: string;
  createdAt: string;
}

/**
 * In-memory transport for agents (mirrors InProcessAgentTransport).
 */
class InMemoryTransport {
  private queues: Map<string, SignedEnvelope[]> = new Map();

  send(envelope: SignedEnvelope): void {
    const q = this.queues.get(envelope.recipientId) ?? [];
    q.push(envelope);
    this.queues.set(envelope.recipientId, q);
  }

  receive(agentId: string): SignedEnvelope[] {
    const q = this.queues.get(agentId) ?? [];
    this.queues.set(agentId, []);
    return q;
  }
}

export class AgentHandle {
  constructor(
    public readonly agentId: string,
    private transport: InMemoryTransport,
    private secret: Uint8Array,
  ) {}

  sendMessage(
    recipientId: string,
    messageType: string,
    payload: Record<string, unknown>,
    policy: unknown,
  ): SignedEnvelope {
    requirePolicy(policy, "sendMessage");
    const envelope: SignedEnvelope = {
      envelopeId: generateId(),
      senderId: this.agentId,
      recipientId,
      messageType,
      payload,
      signature: "",
      createdAt: nowISO(),
    };
    this.transport.send(envelope);
    return envelope;
  }

  receiveMessages(policy: unknown): SignedEnvelope[] {
    requirePolicy(policy, "receiveMessages");
    return this.transport.receive(this.agentId);
  }

  async sendProtocolEnvelope(
    recipientRef: string,
    protocol: string,
    messageType: string,
    body: Record<string, unknown>,
    secret: Uint8Array | string,
    objectRefs?: string[],
    policy?: unknown,
  ): Promise<ProtocolEnvelope> {
    requirePolicy(policy, "sendProtocolEnvelope");
    const senderRef = makeObjectRef("agent", this.agentId);
    const envelope = createEnvelope(
      protocol,
      messageType,
      senderRef,
      recipientRef,
      body,
      objectRefs,
    );
    return signEnvelope(envelope, secret);
  }

  toDict(): Record<string, unknown> {
    return { agentId: this.agentId };
  }

  static fromDict(data: Record<string, unknown>, transport: InMemoryTransport, secret: Uint8Array): AgentHandle {
    return new AgentHandle(data.agentId as string, transport, secret);
  }
}

export class AgentSDK {
  private transport: InMemoryTransport = new InMemoryTransport();
  private agents: Map<string, AgentHandle> = new Map();

  createAgent(config: AgentConfig, policy: unknown): AgentHandle {
    requirePolicy(policy, "createAgent");
    const secret = config.secret ?? new TextEncoder().encode(generateId());
    const handle = new AgentHandle(config.agentId, this.transport, secret);
    this.agents.set(config.agentId, handle);
    return handle;
  }

  getAgent(agentId: string): AgentHandle {
    const handle = this.agents.get(agentId);
    if (!handle) {
      throw new SDKError(`Agent not found: ${agentId}`);
    }
    return handle;
  }

  toDict(): Record<string, unknown> {
    return {};
  }

  static fromDict(_data: Record<string, unknown>): AgentSDK {
    return new AgentSDK();
  }
}

// ---------------------------------------------------------------------------
// Instrument SDK
// ---------------------------------------------------------------------------

export interface InstrumentManifest {
  instrumentId: string;
  name: string;
  version: string;
  description: string;
  inputSchema: Record<string, unknown>;
  outputSchema: Record<string, unknown>;
  requiredCapabilities: string[];
  verifier: string;
  costModel: string;
  risk: string;
  provenance: string;
}

export interface InstrumentRun {
  runId: string;
  instrumentId: string;
  inputData: string;
  outputData: string;
  passed: boolean;
  cost: number;
  createdAt: string;
}

export interface InstrumentConfig {
  instrumentId?: string;
  name: string;
  version?: string;
  description?: string;
  inputSchema?: Record<string, unknown>;
  outputSchema?: Record<string, unknown>;
  requiredCapabilities?: string[];
  verifier?: string;
  costModel?: string;
  risk?: string;
  provenance?: string;
}

class InstrumentRegistry {
  private manifests: Map<string, InstrumentManifest> = new Map();
  private runs: Map<string, InstrumentRun[]> = new Map();

  register(manifest: InstrumentManifest): void {
    this.manifests.set(manifest.instrumentId, manifest);
  }

  get(instrumentId: string): InstrumentManifest | undefined {
    return this.manifests.get(instrumentId);
  }

  list(): InstrumentManifest[] {
    return Array.from(this.manifests.values());
  }

  recordRun(run: InstrumentRun): void {
    const existing = this.runs.get(run.instrumentId) ?? [];
    existing.push(run);
    this.runs.set(run.instrumentId, existing);
  }

  getRuns(instrumentId: string): InstrumentRun[] {
    return this.runs.get(instrumentId) ?? [];
  }
}

export class InstrumentHandle {
  constructor(
    public readonly instrumentId: string,
    private registry: InstrumentRegistry,
  ) {}

  getManifest(): InstrumentManifest {
    const m = this.registry.get(this.instrumentId);
    if (!m) {
      throw new SDKError(`Instrument not found: ${this.instrumentId}`);
    }
    return m;
  }

  recordRun(
    inputData: string,
    outputData: string,
    passed: boolean,
    cost: number,
    policy: unknown,
  ): InstrumentRun {
    requirePolicy(policy, "recordRun");
    const run: InstrumentRun = {
      runId: generateId(),
      instrumentId: this.instrumentId,
      inputData,
      outputData,
      passed,
      cost,
      createdAt: nowISO(),
    };
    this.registry.recordRun(run);
    return run;
  }

  getRuns(): InstrumentRun[] {
    return this.registry.getRuns(this.instrumentId);
  }

  toDict(): Record<string, unknown> {
    return { instrumentId: this.instrumentId };
  }

  static fromDict(data: Record<string, unknown>, registry: InstrumentRegistry): InstrumentHandle {
    return new InstrumentHandle(data.instrumentId as string, registry);
  }
}

export class InstrumentSDK {
  private registry: InstrumentRegistry = new InstrumentRegistry();

  registerInstrument(config: InstrumentConfig, policy: unknown): InstrumentHandle {
    requirePolicy(policy, "registerInstrument");
    const instrumentId = config.instrumentId ?? generateId();
    const manifest: InstrumentManifest = {
      instrumentId,
      name: config.name,
      version: config.version ?? "0.1.0",
      description: config.description ?? "",
      inputSchema: config.inputSchema ?? {},
      outputSchema: config.outputSchema ?? {},
      requiredCapabilities: config.requiredCapabilities ?? [],
      verifier: config.verifier ?? "default_verifier",
      costModel: config.costModel ?? "",
      risk: config.risk ?? "low",
      provenance: config.provenance ?? "",
    };
    this.registry.register(manifest);
    return new InstrumentHandle(instrumentId, this.registry);
  }

  getInstrument(instrumentId: string): InstrumentHandle {
    return new InstrumentHandle(instrumentId, this.registry);
  }

  listInstruments(): InstrumentManifest[] {
    return this.registry.list();
  }

  toDict(): Record<string, unknown> {
    return {};
  }

  static fromDict(_data: Record<string, unknown>): InstrumentSDK {
    return new InstrumentSDK();
  }
}

// ---------------------------------------------------------------------------
// Verifier SDK
// ---------------------------------------------------------------------------

export interface VerifierSpec {
  verifierId: string;
  name: string;
  verifierType: string;
  command: string[];
  callableName: string;
  checkData: string;
}

export interface VerifierRun {
  runId: string;
  verifierId: string;
  passed: boolean;
  returncode: number;
  stdout: string;
  stderr: string;
  createdAt: string;
}

export interface VerifierConfig {
  verifierId?: string;
  name: string;
  verifierType?: string;
  command?: string[];
  callableName?: string;
  checkData?: string;
}

class VerifierMesh {
  private specs: Map<string, VerifierSpec> = new Map();
  private runHistory: Map<string, VerifierRun[]> = new Map();

  register(spec: VerifierSpec): void {
    this.specs.set(spec.verifierId, spec);
  }

  get(verifierId: string): VerifierSpec | undefined {
    return this.specs.get(verifierId);
  }

  list(): VerifierSpec[] {
    return Array.from(this.specs.values());
  }

  run(verifierId: string, inputData?: string): VerifierRun {
    const spec = this.specs.get(verifierId);
    if (!spec) {
      throw new SDKError(`Verifier not found: ${verifierId}`);
    }
    // Static check: if checkData is truthy, pass; otherwise fail
    const passed = spec.verifierType === "static_check" ? !!spec.checkData : true;
    const run: VerifierRun = {
      runId: generateId(),
      verifierId,
      passed,
      returncode: passed ? 0 : 1,
      stdout: passed ? "ok" : "fail",
      stderr: "",
      createdAt: nowISO(),
    };
    const history = this.runHistory.get(verifierId) ?? [];
    history.push(run);
    this.runHistory.set(verifierId, history);
    return run;
  }

  getRunHistory(verifierId: string): VerifierRun[] {
    return this.runHistory.get(verifierId) ?? [];
  }
}

export class VerifierHandle {
  constructor(
    public readonly verifierId: string,
    private mesh: VerifierMesh,
  ) {}

  run(cwd?: string, inputData?: string, policy?: unknown): VerifierRun {
    requirePolicy(policy, "runVerifier");
    return this.mesh.run(this.verifierId, inputData);
  }

  getRunHistory(): VerifierRun[] {
    return this.mesh.getRunHistory(this.verifierId);
  }

  toDict(): Record<string, unknown> {
    return { verifierId: this.verifierId };
  }

  static fromDict(data: Record<string, unknown>, mesh: VerifierMesh): VerifierHandle {
    return new VerifierHandle(data.verifierId as string, mesh);
  }
}

export class VerifierSDK {
  private mesh: VerifierMesh = new VerifierMesh();

  registerVerifier(config: VerifierConfig, policy: unknown): VerifierHandle {
    requirePolicy(policy, "registerVerifier");
    const verifierId = config.verifierId ?? generateId();
    const spec: VerifierSpec = {
      verifierId,
      name: config.name,
      verifierType: config.verifierType ?? "static_check",
      command: config.command ?? [],
      callableName: config.callableName ?? "",
      checkData: config.checkData ?? "",
    };
    this.mesh.register(spec);
    return new VerifierHandle(verifierId, this.mesh);
  }

  getVerifier(verifierId: string): VerifierHandle {
    return new VerifierHandle(verifierId, this.mesh);
  }

  listVerifiers(): VerifierSpec[] {
    return this.mesh.list();
  }

  toDict(): Record<string, unknown> {
    return {};
  }

  static fromDict(_data: Record<string, unknown>): VerifierSDK {
    return new VerifierSDK();
  }
}

// ---------------------------------------------------------------------------
// Store SDK
// ---------------------------------------------------------------------------

export interface StoreEntry {
  key: string;
  value: Record<string, unknown>;
  createdAt: string;
  updatedAt: string;
}

export class StoreSDK {
  private data: Map<string, StoreEntry> = new Map();

  get(key: string): StoreEntry | undefined {
    return this.data.get(key);
  }

  put(key: string, value: Record<string, unknown>, policy: unknown): StoreEntry {
    requirePolicy(policy, "storePut");
    const now = nowISO();
    const existing = this.data.get(key);
    const entry: StoreEntry = {
      key,
      value,
      createdAt: existing?.createdAt ?? now,
      updatedAt: now,
    };
    this.data.set(key, entry);
    return entry;
  }

  delete(key: string, policy: unknown): boolean {
    requirePolicy(policy, "storeDelete");
    return this.data.delete(key);
  }

  listKeys(): string[] {
    return Array.from(this.data.keys());
  }

  toDict(): Record<string, unknown> {
    const entries: Record<string, unknown> = {};
    for (const [key, entry] of this.data) {
      entries[key] = entry;
    }
    return { entries };
  }

  static fromDict(data: Record<string, unknown>): StoreSDK {
    const store = new StoreSDK();
    const entries = data.entries as Record<string, StoreEntry> | undefined;
    if (entries) {
      for (const [key, entry] of Object.entries(entries)) {
        store.data.set(key, entry);
      }
    }
    return store;
  }
}

// ---------------------------------------------------------------------------
// Proof SDK
// ---------------------------------------------------------------------------

export interface Proof {
  proofId: string;
  claim: string;
  state: string;
  evidence: Record<string, unknown>[];
  witnesses: Record<string, unknown>[];
  verifierResults: Record<string, unknown>[];
  confidence: number;
  scope: Record<string, unknown> | null;
  metadata: Record<string, unknown>;
  schemaVersion: string;
  createdAt: string;
  updatedAt: string;
}

export class ProofSDK {
  private proofs: Map<string, Proof> = new Map();

  createProof(
    claim: string,
    scopeKind?: string,
    metadata?: Record<string, unknown>,
    policy?: unknown,
  ): Proof {
    requirePolicy(policy, "createProof");
    const proof: Proof = {
      proofId: generateId(),
      claim,
      state: "pending",
      evidence: [],
      witnesses: [],
      verifierResults: [],
      confidence: 0.0,
      scope: scopeKind ? { kind: scopeKind, resourceRef: "", constraints: {} } : null,
      metadata: metadata ?? {},
      schemaVersion: "1.0.0",
      createdAt: nowISO(),
      updatedAt: nowISO(),
    };
    this.proofs.set(proof.proofId, proof);
    return proof;
  }

  getProof(proofId: string): Proof | undefined {
    return this.proofs.get(proofId);
  }

  listProofs(): Proof[] {
    return Array.from(this.proofs.values());
  }

  toDict(): Record<string, unknown> {
    const proofs: Record<string, unknown> = {};
    for (const [pid, proof] of this.proofs) {
      proofs[pid] = proof;
    }
    return { proofs };
  }

  static fromDict(data: Record<string, unknown>): ProofSDK {
    const sdk = new ProofSDK();
    const proofs = data.proofs as Record<string, Proof> | undefined;
    if (proofs) {
      for (const [pid, proof] of Object.entries(proofs)) {
        sdk.proofs.set(pid, proof);
      }
    }
    return sdk;
  }
}

// ---------------------------------------------------------------------------
// Event SDK
// ---------------------------------------------------------------------------

export interface NormalizedEventEnvelope {
  eventId: string;
  eventType: string;
  actorId: string;
  intentId: string;
  objectRef: string;
  authorityRef: string;
  evidence: Record<string, unknown>;
  beforeState: Record<string, unknown>;
  afterState: Record<string, unknown>;
  verifier: string;
  passed: boolean | null;
  createdAt: string;
  metadata: Record<string, unknown>;
  correlationId: string;
}

export class EventSDK {
  private events: NormalizedEventEnvelope[] = [];

  emitEvent(
    eventType: string,
    actorId: string,
    intentId: string,
    objectRef: string,
    authorityRef: string,
    evidence?: Record<string, unknown>,
    beforeState?: Record<string, unknown>,
    afterState?: Record<string, unknown>,
    verifier?: string,
    passed?: boolean | null,
    metadata?: Record<string, unknown>,
    policy?: unknown,
  ): NormalizedEventEnvelope {
    requirePolicy(policy, "emitEvent");
    const correlationId = generateId();
    const event: NormalizedEventEnvelope = {
      eventId: generateId(),
      eventType,
      actorId,
      intentId,
      objectRef,
      authorityRef,
      evidence: evidence ?? {},
      beforeState: beforeState ?? {},
      afterState: afterState ?? {},
      verifier: verifier ?? "",
      passed: passed ?? null,
      createdAt: nowISO(),
      metadata: { ...(metadata ?? {}), correlationId },
      correlationId,
    };
    this.events.push(event);
    return event;
  }

  listEvents(): NormalizedEventEnvelope[] {
    return [...this.events];
  }

  toDict(): Record<string, unknown> {
    return { events: this.events };
  }

  static fromDict(data: Record<string, unknown>): EventSDK {
    const sdk = new EventSDK();
    const events = data.events as NormalizedEventEnvelope[] | undefined;
    if (events) {
      sdk.events = events;
    }
    return sdk;
  }
}

// ---------------------------------------------------------------------------
// Unified SDK
// ---------------------------------------------------------------------------

export class AINativeSDK {
  constructor(
    public readonly agents: AgentSDK,
    public readonly instruments: InstrumentSDK,
    public readonly verifiers: VerifierSDK,
    public readonly stores: StoreSDK,
    public readonly proofs: ProofSDK,
    public readonly events: EventSDK,
  ) {}

  static create(): AINativeSDK {
    return new AINativeSDK(
      new AgentSDK(),
      new InstrumentSDK(),
      new VerifierSDK(),
      new StoreSDK(),
      new ProofSDK(),
      new EventSDK(),
    );
  }

  toDict(): Record<string, unknown> {
    return {
      agents: this.agents.toDict(),
      instruments: this.instruments.toDict(),
      verifiers: this.verifiers.toDict(),
      stores: this.stores.toDict(),
      proofs: this.proofs.toDict(),
      events: this.events.toDict(),
    };
  }

  static fromDict(data: Record<string, unknown>): AINativeSDK {
    return new AINativeSDK(
      AgentSDK.fromDict((data.agents as Record<string, unknown>) ?? {}),
      InstrumentSDK.fromDict((data.instruments as Record<string, unknown>) ?? {}),
      VerifierSDK.fromDict((data.verifiers as Record<string, unknown>) ?? {}),
      StoreSDK.fromDict((data.stores as Record<string, unknown>) ?? {}),
      ProofSDK.fromDict((data.proofs as Record<string, unknown>) ?? {}),
      EventSDK.fromDict((data.events as Record<string, unknown>) ?? {}),
    );
  }
}
