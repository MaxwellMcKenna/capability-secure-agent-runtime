import { createPrivateKey, createPublicKey, createPublicKey as nodeCreatePublicKey, randomBytes, sign as cryptoSign, verify as cryptoVerify } from "node:crypto";
import { appendFileSync, existsSync, readFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { Action, CapabilityGate } from "./capabilities.js";

const ED25519_PKCS8_PREFIX = Buffer.from("302e020100300506032b657004220420", "hex");
const ED25519_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");

type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

export interface KeyHistoryEntry {
  public_key: string;
  rotated_at: string;
  valid_until: string | null;
}

export interface AttestationRecord {
  attester_id: string;
  attestee_id: string;
  claim: string;
  valid_from: string;
  valid_to: string | null;
  signature: string;
  kid: string | null;
}

export interface AgentIdentityJson {
  agent_id: string;
  display_name: string;
  public_key: string;
  private_key?: string;
  key_history: KeyHistoryEntry[];
  wallet_address: string | null;
  attestation_chain: AttestationRecord[];
  default_subject: string;
  created_at: string;
  default_audience: string | null;
  capability_bag: string[];
  provenance: Record<string, unknown>;
}

export class AgentIdentity {
  constructor(
    readonly agent_id: string,
    readonly display_name: string,
    readonly public_key: Buffer,
    readonly private_key: Buffer,
    readonly key_history: KeyHistoryEntry[] = [],
    readonly wallet_address: string | null = null,
    readonly attestation_chain: AttestationRecord[] = [],
    readonly default_subject: string = agent_id,
    readonly created_at: string = utcNow(),
    readonly default_audience: string | null = null,
    readonly capability_bag: Set<string> = new Set(),
    readonly provenance: Record<string, unknown> = {},
  ) {}

  toJson(includePrivate = true): AgentIdentityJson {
    const raw: AgentIdentityJson = {
      agent_id: this.agent_id,
      display_name: this.display_name,
      public_key: this.public_key.toString("hex"),
      key_history: this.key_history.map((entry) => ({ ...entry })),
      wallet_address: this.wallet_address,
      attestation_chain: this.attestation_chain.map((record) => ({ ...record })),
      default_subject: this.default_subject,
      created_at: this.created_at,
      default_audience: this.default_audience,
      capability_bag: [...this.capability_bag].sort(),
      provenance: { ...this.provenance },
    };
    if (includePrivate) raw.private_key = this.private_key.toString("hex");
    return raw;
  }

  publicJson(): AgentIdentityJson {
    return this.toJson(false);
  }

  sign(payload: unknown): string {
    return signJson(payload, this.private_key);
  }

  verify(payload: unknown, signature: string): boolean {
    return verifyJson(payload, signature, this.public_key);
  }

  static fromJson(raw: AgentIdentityJson): AgentIdentity {
    return new AgentIdentity(
      raw.agent_id,
      raw.display_name,
      Buffer.from(raw.public_key, "hex"),
      Buffer.from(raw.private_key ?? "", "hex"),
      raw.key_history ?? [],
      raw.wallet_address ?? null,
      raw.attestation_chain ?? [],
      raw.default_subject ?? raw.agent_id,
      raw.created_at ?? utcNow(),
      raw.default_audience ?? null,
      new Set(raw.capability_bag ?? []),
      raw.provenance ?? {},
    );
  }
}

export class AgentIdentityStore {
  private readonly agents = new Map<string, AgentIdentity>();
  private readonly auditRows: Record<string, unknown>[] = [];

  constructor(
    readonly path: string,
    readonly options: { gate?: CapabilityGate | null; adminCapabilityId?: string | null; rotationGraceSeconds?: number } = {},
  ) {
    this.load();
  }

  createAgent(options: {
    agent_id: string;
    display_name: string;
    wallet_address?: string | null;
    default_subject?: string | null;
    default_audience?: string | null;
    capability_id?: string | null;
    private_key?: Buffer | null;
    created_at?: string | null;
    provenance?: Record<string, unknown>;
  }): AgentIdentity {
    this.require("identity:create", options.agent_id, options.capability_id);
    if (this.agents.has(options.agent_id)) throw new Error(`agent already exists: ${options.agent_id}`);
    const seed = options.private_key ?? randomBytes(32);
    const identity = new AgentIdentity(
      options.agent_id,
      options.display_name,
      ed25519PublicKeyFromSeed(seed),
      seed,
      [],
      options.wallet_address ?? null,
      [],
      options.default_subject ?? options.agent_id,
      options.created_at ?? utcNow(),
      options.default_audience ?? null,
      new Set(),
      options.provenance ?? { created_by: "AgentIdentityStore" },
    );
    this.agents.set(identity.agent_id, identity);
    this.append(identity, "identity:create");
    return identity;
  }

  lookup(agentId: string): AgentIdentity | null {
    return this.agents.get(agentId) ?? null;
  }

  listAgents(): AgentIdentity[] {
    return [...this.agents.values()].sort((a, b) => a.agent_id.localeCompare(b.agent_id));
  }

  rotateKey(agentId: string, options: { capability_id?: string | null; rotated_at?: string | null; new_private_key?: Buffer | null } = {}): AgentIdentity {
    this.require("identity:rotate", agentId, options.capability_id);
    const identity = this.must(agentId);
    const ts = options.rotated_at ?? utcNow();
    const validUntil = utcStamp(new Date(Date.parse(ts) + (this.options.rotationGraceSeconds ?? 86400) * 1000));
    const seed = options.new_private_key ?? randomBytes(32);
    const updated = new AgentIdentity(
      identity.agent_id,
      identity.display_name,
      ed25519PublicKeyFromSeed(seed),
      seed,
      [...identity.key_history, { public_key: identity.public_key.toString("hex"), rotated_at: ts, valid_until: validUntil }],
      identity.wallet_address,
      identity.attestation_chain,
      identity.default_subject,
      identity.created_at,
      identity.default_audience,
      new Set(identity.capability_bag),
      identity.provenance,
    );
    this.agents.set(agentId, updated);
    this.append(updated, "identity:rotate");
    return updated;
  }

  attest(attesterId: string, attesteeId: string, claim: string, options: { valid_from?: string | null; valid_to?: string | null; capability_id?: string | null } = {}): AttestationRecord {
    this.require("identity:attest", attesteeId, options.capability_id);
    const attester = this.must(attesterId);
    const attestee = this.must(attesteeId);
    const unsigned: AttestationRecord = {
      attester_id: attesterId,
      attestee_id: attesteeId,
      claim,
      valid_from: options.valid_from ?? utcNow(),
      valid_to: options.valid_to ?? null,
      signature: "",
      kid: attester.public_key.toString("hex"),
    };
    const signed = { ...unsigned, signature: attester.sign(attestationPayload(unsigned)) };
    const updated = new AgentIdentity(
      attestee.agent_id,
      attestee.display_name,
      attestee.public_key,
      attestee.private_key,
      attestee.key_history,
      attestee.wallet_address,
      [...attestee.attestation_chain, signed],
      attestee.default_subject,
      attestee.created_at,
      attestee.default_audience,
      new Set(attestee.capability_bag),
      attestee.provenance,
    );
    this.agents.set(attesteeId, updated);
    this.append(updated, "identity:attest");
    return signed;
  }

  verifyAttestation(record: AttestationRecord, at: string | null = null): boolean {
    const when = Date.parse(at ?? utcNow());
    if (when < Date.parse(record.valid_from)) return false;
    if (record.valid_to !== null && when > Date.parse(record.valid_to)) return false;
    return this.verificationKeys(record.attester_id, at).some((key) => verifyJson(attestationPayload(record), record.signature, key));
  }

  verificationKeys(agentId: string, at: string | null = null): Buffer[] {
    const identity = this.must(agentId);
    const when = Date.parse(at ?? utcNow());
    const keys = [identity.public_key];
    for (const entry of identity.key_history) {
      if (entry.valid_until === null || when <= Date.parse(entry.valid_until)) keys.push(Buffer.from(entry.public_key, "hex"));
    }
    return keys;
  }

  addCapability(agentId: string, tokenId: string): void {
    const identity = this.must(agentId);
    const bag = new Set(identity.capability_bag);
    bag.add(tokenId);
    const updated = new AgentIdentity(identity.agent_id, identity.display_name, identity.public_key, identity.private_key, identity.key_history, identity.wallet_address, identity.attestation_chain, identity.default_subject, identity.created_at, identity.default_audience, bag, identity.provenance);
    this.agents.set(agentId, updated);
    this.append(updated, "identity:capability:add");
  }

  audit(agentId: string | null = null): Record<string, unknown>[] {
    return this.auditRows.filter((row) => agentId === null || row["agent_id"] === agentId).map((row) => ({ ...row }));
  }

  private must(agentId: string): AgentIdentity {
    const identity = this.lookup(agentId);
    if (identity === null) throw new Error(`unknown agent: ${agentId}`);
    return identity;
  }

  private require(action: string, target: string, capabilityId?: string | null): void {
    const capId = capabilityId ?? this.options.adminCapabilityId ?? null;
    if (this.options.gate === undefined || this.options.gate === null) return;
    const decision = this.options.gate.authorizeAction({ kind: action, target_id: target, params: {}, capability_id: capId } as Action, "identity", null, capId);
    if (!decision.allowed) throw new Error(decision.reason);
  }

  private append(identity: AgentIdentity, action: string): void {
    mkdirSync(dirname(this.path), { recursive: true });
    const row = { op: "upsert", ts: utcNow(), action, agent_id: identity.agent_id, agent: identity.toJson(true) };
    appendFileSync(this.path, `${JSON.stringify(row)}\n`, "utf8");
    const { agent: _agent, ...audit } = row;
    this.auditRows.push(audit);
  }

  private load(): void {
    if (!existsSync(this.path)) return;
    for (const line of readFileSync(this.path, "utf8").split(/\r?\n/u)) {
      if (line.trim() === "") continue;
      const row = JSON.parse(line) as { op?: string; agent?: AgentIdentityJson; [key: string]: unknown };
      if (row.op === "upsert" && row.agent !== undefined) {
        const identity = AgentIdentity.fromJson(row.agent);
        this.agents.set(identity.agent_id, identity);
      }
      const { agent: _agent, ...audit } = row;
      this.auditRows.push(audit);
    }
  }
}

export function attestationPayload(record: AttestationRecord): Record<string, JsonValue> {
  return {
    attester_id: record.attester_id,
    attestee_id: record.attestee_id,
    claim: record.claim,
    valid_from: record.valid_from,
    valid_to: record.valid_to,
    kid: record.kid,
  };
}

export function utcNow(): string {
  return utcStamp(new Date());
}

function utcStamp(date: Date): string {
  return date.toISOString().replace(/\.\d{3}Z$/, "Z");
}

export function ed25519PublicKeyFromSeed(seed: Buffer): Buffer {
  if (seed.length !== 32) throw new Error("Ed25519 private seed must be 32 bytes");
  const privateKey = createPrivateKey({ key: Buffer.concat([ED25519_PKCS8_PREFIX, seed]), format: "der", type: "pkcs8" });
  const publicKey = createPublicKey(privateKey).export({ format: "der", type: "spki" }) as Buffer;
  return publicKey.subarray(publicKey.length - 32);
}

export function signJson(payload: unknown, seed: Buffer): string {
  const privateKey = createPrivateKey({ key: Buffer.concat([ED25519_PKCS8_PREFIX, seed]), format: "der", type: "pkcs8" });
  return cryptoSign(null, Buffer.from(canonicalJson(payload), "utf8"), privateKey).toString("hex");
}

export function verifyJson(payload: unknown, signature: string, publicKey: Buffer): boolean {
  const key = nodeCreatePublicKey({ key: Buffer.concat([ED25519_SPKI_PREFIX, publicKey]), format: "der", type: "spki" });
  return cryptoVerify(null, Buffer.from(canonicalJson(payload), "utf8"), key, Buffer.from(signature, "hex"));
}

export function canonicalJson(value: unknown): string {
  if (value === null) return "null";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "number" || typeof value === "boolean") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map((item) => canonicalJson(item)).join(",")}]`;
  if (typeof value === "object") {
    return `{${Object.entries(value as Record<string, unknown>).sort(([a], [b]) => a.localeCompare(b)).map(([key, item]) => `${JSON.stringify(key)}:${canonicalJson(item)}`).join(",")}}`;
  }
  return "null";
}
