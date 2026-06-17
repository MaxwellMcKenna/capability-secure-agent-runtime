import {
  createHmac,
  createPrivateKey,
  createPublicKey,
  randomBytes,
  randomUUID,
  sign as cryptoSign,
  timingSafeEqual,
  verify as cryptoVerify,
} from "node:crypto";
import { appendFile, mkdir, readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

export const TAG_IRREVERSIBLE = "irreversible";
export const TAG_EXTERNAL_COMMUNICATION = "external_communication";
export const TAG_SENSITIVE_DATA = "sensitive_data";
export const TAG_SCHEDULE_CHANGE = "schedule_change";
export const TAG_FINANCIAL = "financial";

export type SignatureAlgorithm = "HS256" | "EdDSA";
const ALGORITHMS = new Set<SignatureAlgorithm>(["HS256", "EdDSA"]);
const ED25519_PKCS8_PREFIX = Buffer.from("302e020100300506032b657004220420", "hex");
const ED25519_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");

export interface CapabilityToken {
  token_id: string;
  subject: string;
  adapter: string;
  alg?: SignatureAlgorithm;
  iss?: string | null;
  aud?: string | null;
  kid?: string | null;
  allowed_actions: string[];
  granted_capabilities: string[];
  target_ids: string[] | null;
  caveats: string[];
  expires_at: string;
  parent_id: string | null;
  signature: string;
}

export interface Decision {
  allowed: boolean;
  reason: string;
  action_kind: string;
  action_target: string | null;
  token_id: string | null;
  caveat: string | null;
}

export interface Action {
  kind: string;
  target_id?: string | null;
  params?: Record<string, unknown>;
  capability_id?: string | null;
}

export interface ActionDefinition {
  kind: string;
  reversible?: boolean;
  description?: string;
  metadata?: Record<string, unknown>;
  required_capabilities?: string[];
}

export class ActionRegistry {
  private readonly definitionsByKind = new Map<string, ActionDefinition>();

  register(definition: ActionDefinition): void {
    this.definitionsByKind.set(definition.kind, definition);
  }

  registerAll(definitions: ActionDefinition[]): void {
    for (const definition of definitions) {
      this.register(definition);
    }
  }

  get(kind: string): ActionDefinition | undefined {
    return this.definitionsByKind.get(kind);
  }

  get definitions(): Record<string, ActionDefinition> {
    return Object.fromEntries(this.definitionsByKind.entries());
  }

  get size(): number {
    return this.definitionsByKind.size;
  }
}

export interface IssueOptions {
  subject: string;
  adapter?: string;
  allowed_actions?: Iterable<string>;
  granted_capabilities?: Iterable<string>;
  target_ids?: Iterable<string> | null;
  caveats?: Iterable<string>;
  ttl_seconds?: number;
  expires_at?: string | null;
  parent_id?: string | null;
  token_id?: string | null;
  alg?: SignatureAlgorithm;
  iss?: string | null;
  aud?: string | null;
  kid?: string | null;
  signing_key?: Buffer | Uint8Array | string | null;
}

export interface AttenuateOptions {
  allowed_actions?: Iterable<string> | null;
  granted_capabilities?: Iterable<string> | null;
  target_ids?: Iterable<string> | null;
  add_caveats?: Iterable<string>;
  ttl_seconds?: number | null;
}

export interface RevocationRecord {
  token_id: string;
  reason: string | null;
  ts: string;
}

export interface DurableRevocationStore {
  is_revoked(tokenId: string): boolean;
  revoke(tokenId: string, reason: string | null, ts: string): void;
  list_revoked(since: string | null): RevocationRecord[];
  poll(since: string | null): [RevocationRecord[], string];
}

export class InMemoryRevocationStore implements DurableRevocationStore {
  private readonly revoked: Set<string>;
  private readonly records = new Map<string, RevocationRecord>();

  constructor(revoked?: Set<string>) {
    this.revoked = revoked ?? new Set();
  }

  is_revoked(tokenId: string): boolean {
    return this.revoked.has(tokenId);
  }

  revoke(tokenId: string, reason: string | null, ts: string): void {
    if (!this.records.has(tokenId)) {
      this.records.set(tokenId, { token_id: tokenId, reason, ts });
    }
    this.revoked.add(tokenId);
  }

  list_revoked(since: string | null): RevocationRecord[] {
    const records = [...this.records.values()].filter((record) => since === null || record.ts > since);
    return records.sort(compareRevocationRecords).map(cloneRevocationRecord);
  }

  poll(since: string | null): [RevocationRecord[], string] {
    const records = this.list_revoked(since);
    return [records, records.at(-1)?.ts ?? since ?? ""];
  }
}

export class FileBackedRevocationStore implements DurableRevocationStore {
  private readonly records = new Map<string, RevocationRecord>();
  private readonly revoked = new Set<string>();
  private pending: Promise<void> = Promise.resolve();

  constructor(private readonly path: string) {}

  static async open(path: string): Promise<FileBackedRevocationStore> {
    const store = new FileBackedRevocationStore(path);
    await store.refresh();
    return store;
  }

  async refresh(): Promise<void> {
    this.records.clear();
    this.revoked.clear();
    let text = "";
    try {
      text = await readFile(this.path, "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
      throw error;
    }
    for (const line of text.split(/\r?\n/u)) {
      if (line.trim() === "") continue;
      const raw = JSON.parse(line) as Partial<RevocationRecord>;
      const record = {
        token_id: String(raw.token_id),
        reason: raw.reason === undefined ? null : raw.reason,
        ts: String(raw.ts),
      };
      if (!this.records.has(record.token_id)) {
        this.records.set(record.token_id, record);
      }
      this.revoked.add(record.token_id);
    }
  }

  async flush(): Promise<void> {
    await this.pending;
  }

  is_revoked(tokenId: string): boolean {
    return this.revoked.has(tokenId);
  }

  revoke(tokenId: string, reason: string | null, ts: string): void {
    if (this.revoked.has(tokenId)) return;
    const record = { token_id: tokenId, reason, ts };
    this.records.set(tokenId, record);
    this.revoked.add(tokenId);
    this.pending = this.pending.then(async () => {
      await mkdir(dirname(this.path), { recursive: true });
      await appendFile(this.path, `${JSON.stringify(record)}\n`, "utf8");
    });
  }

  async revokeAsync(tokenId: string, reason: string | null, ts: string): Promise<void> {
    this.revoke(tokenId, reason, ts);
    await this.flush();
  }

  list_revoked(since: string | null): RevocationRecord[] {
    const records = [...this.records.values()].filter((record) => since === null || record.ts > since);
    return records.sort(compareRevocationRecords).map(cloneRevocationRecord);
  }

  poll(since: string | null): [RevocationRecord[], string] {
    const records = this.list_revoked(since);
    return [records, records.at(-1)?.ts ?? since ?? ""];
  }
}

export class RevocationFeed {
  private cursor: string | null = null;

  constructor(private readonly store: DurableRevocationStore) {}

  async sync(feedUrl: string): Promise<number> {
    const text = await fetchText(withLastSeen(feedUrl, this.cursor));
    let imported = 0;
    let maxSeen = this.cursor;
    for (const line of text.split(/\r?\n/u)) {
      if (line.trim() === "") continue;
      const raw = JSON.parse(line) as Partial<RevocationRecord>;
      const record = {
        token_id: String(raw.token_id),
        reason: raw.reason === undefined ? null : raw.reason,
        ts: String(raw.ts),
      };
      if (this.cursor !== null && record.ts <= this.cursor) continue;
      if (!this.store.is_revoked(record.token_id)) {
        this.store.revoke(record.token_id, record.reason, record.ts);
        imported += 1;
      }
      if (maxSeen === null || record.ts > maxSeen) maxSeen = record.ts;
    }
    this.cursor = maxSeen;
    return imported;
  }
}

export class IssuerRegistry {
  private readonly keys = new Map<string, { alg: SignatureAlgorithm; verifying_key: Buffer; removed_at: string | null }>();
  private readonly issuers = new Map<string, { issuer_jwks_url: string | null; rotation_grace_seconds: number }>();

  constructor(private readonly now: () => Date = () => new Date()) {}

  register_issuer(
    iss: string,
    kid: string,
    alg: SignatureAlgorithm,
    verifying_key: Buffer | Uint8Array | string,
    issuer_jwks_url: string | null = null,
    rotation_grace_seconds: number | null = null,
  ): void {
    if (!ALGORITHMS.has(alg)) throw new Error(`unsupported capability signature algorithm: ${alg}`);
    const config = this.issuers.get(iss) ?? { issuer_jwks_url: null, rotation_grace_seconds: 24 * 60 * 60 };
    if (issuer_jwks_url !== null) config.issuer_jwks_url = issuer_jwks_url;
    if (rotation_grace_seconds !== null) config.rotation_grace_seconds = rotation_grace_seconds;
    this.issuers.set(iss, config);
    this.keys.set(`${iss}\u0000${kid}`, {
      alg,
      verifying_key: Buffer.isBuffer(verifying_key) ? Buffer.from(verifying_key) : Buffer.from(verifying_key),
      removed_at: null,
    });
  }

  registerIssuer(
    iss: string,
    kid: string,
    alg: SignatureAlgorithm,
    verifyingKey: Buffer | Uint8Array | string,
  ): void {
    this.register_issuer(iss, kid, alg, verifyingKey);
  }

  lookup(iss: string, kid: string): [SignatureAlgorithm, Buffer] | null {
    const [found] = this.lookupStatus(iss, kid);
    return found;
  }

  lookupStatus(iss: string, kid: string): [[SignatureAlgorithm, Buffer] | null, string] {
    const found = this.keys.get(`${iss}\u0000${kid}`);
    if (found === undefined) return [null, "unknown key id"];
    if (found.removed_at !== null) {
      const config = this.issuers.get(iss) ?? { issuer_jwks_url: null, rotation_grace_seconds: 24 * 60 * 60 };
      if (this.now().getTime() > Date.parse(found.removed_at) + config.rotation_grace_seconds * 1000) {
        return [null, "key rotated out"];
      }
    }
    return [[found.alg, Buffer.from(found.verifying_key)], "ok"];
  }

  hasIssuer(iss: string): boolean {
    return this.issuers.has(iss);
  }

  configureIssuer(iss: string, options: { issuer_jwks_url?: string | null; rotation_grace_seconds?: number | null }): void {
    const config = this.issuers.get(iss) ?? { issuer_jwks_url: null, rotation_grace_seconds: 24 * 60 * 60 };
    if (options.issuer_jwks_url !== undefined) config.issuer_jwks_url = options.issuer_jwks_url;
    if (options.rotation_grace_seconds !== undefined && options.rotation_grace_seconds !== null) {
      config.rotation_grace_seconds = options.rotation_grace_seconds;
    }
    this.issuers.set(iss, config);
  }

  configure_issuer(iss: string, options: { issuer_jwks_url?: string | null; rotation_grace_seconds?: number | null }): void {
    this.configureIssuer(iss, options);
  }

  async refreshKeys(iss: string): Promise<void> {
    const config = this.issuers.get(iss);
    if (config === undefined) throw new Error(`unknown issuer: ${iss}`);
    if (config.issuer_jwks_url === null) throw new Error(`issuer has no jwks url: ${iss}`);
    const jwks = JSON.parse(await fetchText(config.issuer_jwks_url)) as { keys?: unknown };
    if (!Array.isArray(jwks.keys)) throw new Error("jwks document must contain a keys list");
    const currentKids = new Set<string>();
    for (const jwk of jwks.keys) {
      if (typeof jwk !== "object" || jwk === null) continue;
      const key = jwk as Record<string, unknown>;
      const kid = String(key["kid"]);
      const alg = (key["alg"] === undefined ? "EdDSA" : String(key["alg"])) as SignatureAlgorithm;
      if (!ALGORITHMS.has(alg)) throw new Error(`unsupported capability signature algorithm: ${alg}`);
      this.keys.set(`${iss}\u0000${kid}`, {
        alg,
        verifying_key: jwkVerifyingKey(key, alg),
        removed_at: null,
      });
      currentKids.add(kid);
    }
    const now = utcStamp(this.now());
    for (const [rawKey, value] of this.keys.entries()) {
      const [keyIss, kid] = rawKey.split("\u0000");
      if (keyIss !== iss || kid === undefined || currentKids.has(kid) || value.removed_at !== null) continue;
      this.keys.set(rawKey, { ...value, removed_at: now });
    }
  }

  async refresh_keys(iss: string): Promise<void> {
    await this.refreshKeys(iss);
  }
}

export interface CapabilityGateOptions {
  signing_key?: Buffer | Uint8Array | string | null;
  issuer_registry?: IssuerRegistry | null;
  audience?: string | Iterable<string> | null;
  revocation_store?: DurableRevocationStore | null;
}

type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

function utcStamp(date: Date): string {
  return date.toISOString().replace(/\.\d{3}Z$/, "Z");
}

function asArray(values: Iterable<string> | undefined, fallback: string[]): string[] {
  return values === undefined ? [...fallback] : [...values];
}

function asNullableArray(values: Iterable<string> | null | undefined): string[] | null {
  if (values === undefined || values === null) {
    return null;
  }
  return [...values];
}

function cloneRevocationRecord(record: RevocationRecord): RevocationRecord {
  return { token_id: record.token_id, reason: record.reason, ts: record.ts };
}

function compareRevocationRecords(left: RevocationRecord, right: RevocationRecord): number {
  if (left.ts !== right.ts) return left.ts < right.ts ? -1 : 1;
  return left.token_id < right.token_id ? -1 : left.token_id > right.token_id ? 1 : 0;
}

function dirname(path: string): string {
  const index = path.lastIndexOf("/");
  return index <= 0 ? "." : path.slice(0, index);
}

function withLastSeen(url: string, since: string | null): string {
  if (since === null) return url;
  const parsed = new URL(url);
  parsed.searchParams.set("last_seen_ts", since);
  return parsed.toString();
}

async function fetchText(url: string): Promise<string> {
  const parsed = new URL(url);
  if (parsed.protocol === "file:") {
    return readFile(fileURLToPath(parsed), "utf8");
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`fetch failed ${response.status}: ${url}`);
  return response.text();
}

function b64urlDecode(value: string): Buffer {
  return Buffer.from(value, "base64url");
}

function jwkVerifyingKey(jwk: Record<string, unknown>, alg: SignatureAlgorithm): Buffer {
  if (alg === "EdDSA") {
    if (jwk["kty"] !== "OKP" || jwk["crv"] !== "Ed25519" || typeof jwk["x"] !== "string") {
      throw new Error("EdDSA JWKS keys must be OKP Ed25519 public keys");
    }
    const key = b64urlDecode(jwk["x"]);
    if (key.length !== 32) throw new Error("Ed25519 JWKS public key must be 32 bytes");
    return key;
  }
  if (alg === "HS256") {
    if (jwk["kty"] !== "oct" || typeof jwk["k"] !== "string") {
      throw new Error("HS256 JWKS keys must be oct keys");
    }
    return b64urlDecode(jwk["k"]);
  }
  throw new Error(`unsupported capability signature algorithm: ${alg}`);
}

function tokenAlg(token: CapabilityToken): SignatureAlgorithm {
  return token.alg ?? "HS256";
}

function tokenIss(token: CapabilityToken): string | null {
  return token.iss ?? null;
}

function tokenAud(token: CapabilityToken): string | null {
  return token.aud ?? null;
}

function tokenKid(token: CapabilityToken): string | null {
  return token.kid ?? null;
}

function pyListRepr(values: readonly string[]): string {
  return `[${values.map((value) => `'${value}'`).join(", ")}]`;
}

function pyRepr(value: unknown): string {
  if (value === true) return "True";
  if (value === false) return "False";
  if (value === null || value === undefined) return "None";
  if (typeof value === "string") return `'${value}'`;
  return String(value);
}

function afterFirstColon(value: string): string {
  const index = value.indexOf(":");
  return index === -1 ? "" : value.slice(index + 1);
}

function pyEscapeCodePoint(codePoint: number): string {
  if (codePoint <= 0xffff) {
    return `\\u${codePoint.toString(16).padStart(4, "0")}`;
  }
  const shifted = codePoint - 0x10000;
  const high = 0xd800 + (shifted >> 10);
  const low = 0xdc00 + (shifted & 0x3ff);
  return `${pyEscapeCodePoint(high)}${pyEscapeCodePoint(low)}`;
}

function jsonString(value: string): string {
  return JSON.stringify(value).replace(/[^\x00-\x7f]/gu, (char) =>
    pyEscapeCodePoint(char.codePointAt(0)!),
  );
}

function canonicalJson(value: JsonValue): string {
  if (value === null) return "null";
  if (typeof value === "string") return jsonString(value);
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new Error("canonical JSON cannot encode non-finite numbers");
    }
    return JSON.stringify(value);
  }
  if (typeof value === "boolean") return value ? "true" : "false";
  if (Array.isArray(value)) return `[${value.map((item) => canonicalJson(item)).join(",")}]`;

  const entries = Object.entries(value).sort(([left], [right]) =>
    left < right ? -1 : left > right ? 1 : 0,
  );
  return `{${entries.map(([key, entry]) => `${jsonString(key)}:${canonicalJson(entry)}`).join(",")}}`;
}

export function canonical(token: CapabilityToken): string {
  const payload: Record<string, JsonValue> = {
    alg: tokenAlg(token),
    token_id: token.token_id,
    subject: token.subject,
    adapter: token.adapter,
    iss: tokenIss(token),
    aud: tokenAud(token),
    kid: tokenKid(token),
    allowed_actions: [...token.allowed_actions],
    granted_capabilities: [...token.granted_capabilities],
    target_ids: token.target_ids === null ? null : [...token.target_ids],
    caveats: [...token.caveats],
    expires_at: token.expires_at,
    parent_id: token.parent_id,
  };
  return canonicalJson(payload);
}

function legacyCanonical(token: CapabilityToken): string {
  const payload: Record<string, JsonValue> = {
    token_id: token.token_id,
    subject: token.subject,
    adapter: token.adapter,
    allowed_actions: [...token.allowed_actions],
    granted_capabilities: [...token.granted_capabilities],
    target_ids: token.target_ids === null ? null : [...token.target_ids],
    caveats: [...token.caveats],
    expires_at: token.expires_at,
    parent_id: token.parent_id,
  };
  return canonicalJson(payload);
}

export function signCanonical(canonicalPayload: string, key: Buffer | Uint8Array | string): string {
  return createHmac("sha256", key).update(canonicalPayload, "utf8").digest("hex");
}

export function ed25519PublicKeyFromSeed(seed: Buffer | Uint8Array | string): Buffer {
  const seedBytes = Buffer.isBuffer(seed) ? seed : Buffer.from(seed);
  if (seedBytes.length !== 32) throw new Error("Ed25519 private seed must be 32 bytes");
  const privateKey = createPrivateKey({
    key: Buffer.concat([ED25519_PKCS8_PREFIX, seedBytes]),
    format: "der",
    type: "pkcs8",
  });
  const publicKey = createPublicKey(privateKey).export({ format: "der", type: "spki" }) as Buffer;
  return publicKey.subarray(publicKey.length - 32);
}

export function signCanonicalWithAlg(
  canonicalPayload: string,
  key: Buffer | Uint8Array | string,
  alg: SignatureAlgorithm,
): string {
  if (alg === "HS256") return signCanonical(canonicalPayload, key);
  if (alg === "EdDSA") {
    const seed = Buffer.isBuffer(key) ? key : Buffer.from(key);
    if (seed.length !== 32) throw new Error("Ed25519 private seed must be 32 bytes");
    const privateKey = createPrivateKey({
      key: Buffer.concat([ED25519_PKCS8_PREFIX, seed]),
      format: "der",
      type: "pkcs8",
    });
    return cryptoSign(null, Buffer.from(canonicalPayload, "utf8"), privateKey).toString("hex");
  }
  throw new Error(`unsupported capability signature algorithm: ${alg}`);
}

function signatureMatches(left: string, right: string): boolean {
  const leftBytes = Buffer.from(left, "utf8");
  const rightBytes = Buffer.from(right, "utf8");
  return leftBytes.length === rightBytes.length && timingSafeEqual(leftBytes, rightBytes);
}

function actionTags(actionDef: ActionDefinition | null | undefined): Set<string> {
  const raw = actionDef?.metadata?.["tags"];
  if (!Array.isArray(raw)) return new Set();
  return new Set(raw.map((tag) => String(tag)));
}

function requiredCapabilities(actionDef: ActionDefinition | null | undefined): Set<string> {
  const raw = actionDef?.required_capabilities;
  if (!Array.isArray(raw)) return new Set();
  return new Set(raw.map((capability) => String(capability)));
}

function parseIsoUtc(value: string): number | null {
  if (!/[zZ]|[+-]\d\d:\d\d$/.test(value)) return null;
  const millis = Date.parse(value);
  return Number.isNaN(millis) ? null : millis;
}

function cloneToken(token: CapabilityToken): CapabilityToken {
  return {
    token_id: token.token_id,
    subject: token.subject,
    adapter: token.adapter,
    alg: tokenAlg(token),
    iss: tokenIss(token),
    aud: tokenAud(token),
    kid: tokenKid(token),
    allowed_actions: [...token.allowed_actions],
    granted_capabilities: [...token.granted_capabilities],
    target_ids: token.target_ids === null ? null : [...token.target_ids],
    caveats: [...token.caveats],
    expires_at: token.expires_at,
    parent_id: token.parent_id,
    signature: token.signature,
  };
}

export class CapabilityGate {
  private readonly key: Buffer | Uint8Array | string;
  private readonly issuerRegistry: IssuerRegistry | null;
  private readonly audiences: Set<string>;
  private readonly tokens = new Map<string, CapabilityToken>();
  private readonly revoked = new Set<string>();
  private readonly revocationStore: DurableRevocationStore | null;

  constructor(signingKeyOrOptions?: Buffer | Uint8Array | string | CapabilityGateOptions) {
    const options =
      signingKeyOrOptions !== undefined &&
      typeof signingKeyOrOptions === "object" &&
      !Buffer.isBuffer(signingKeyOrOptions) &&
      !(signingKeyOrOptions instanceof Uint8Array)
        ? signingKeyOrOptions
        : { signing_key: signingKeyOrOptions };
    this.key = options.signing_key ?? randomBytes(32);
    this.issuerRegistry = options.issuer_registry ?? null;
    this.revocationStore = options.revocation_store ?? null;
    if (options.audience === undefined || options.audience === null) {
      this.audiences = new Set();
    } else if (typeof options.audience === "string") {
      this.audiences = new Set([options.audience]);
    } else {
      this.audiences = new Set(options.audience);
    }
  }

  issue(options: IssueOptions): CapabilityToken {
    const alg = options.alg ?? "HS256";
    if (!ALGORITHMS.has(alg)) throw new Error(`unsupported capability signature algorithm: ${alg}`);
    const expiresAt =
      options.expires_at ??
      utcStamp(new Date(Date.now() + (options.ttl_seconds ?? 3600) * 1000));
    const unsigned: CapabilityToken = {
      token_id: options.token_id ?? `cap_${randomUUID().replaceAll("-", "").slice(0, 16)}`,
      subject: options.subject,
      adapter: options.adapter ?? "*",
      alg,
      iss: options.iss ?? null,
      aud: options.aud ?? null,
      kid: options.kid ?? null,
      allowed_actions: asArray(options.allowed_actions, ["*"]),
      granted_capabilities: asArray(options.granted_capabilities, []),
      target_ids:
        options.target_ids === undefined ? null : asNullableArray(options.target_ids),
      caveats: asArray(options.caveats, []),
      expires_at: expiresAt,
      parent_id: options.parent_id ?? null,
      signature: "",
    };
    const token = {
      ...unsigned,
      signature: signCanonicalWithAlg(canonical(unsigned), options.signing_key ?? this.key, alg),
    };
    this.tokens.set(token.token_id, token);
    return cloneToken(token);
  }

  attenuate(parentId: string, options: AttenuateOptions = {}): CapabilityToken {
    const parent = this.tokens.get(parentId);
    if (parent === undefined) {
      throw new Error(`unknown parent token: ${parentId}`);
    }
    if (this.isRevoked(parent.token_id)) {
      throw new Error(`parent token revoked: ${parentId}`);
    }

    let newActions = [...parent.allowed_actions];
    if (options.allowed_actions !== undefined && options.allowed_actions !== null) {
      const requested = new Set(options.allowed_actions);
      if (!parent.allowed_actions.includes("*")) {
        const parentActions = new Set(parent.allowed_actions);
        for (const action of requested) {
          if (!parentActions.has(action)) {
            throw new Error(
              `attenuation cannot expand allowed_actions; parent=${pyListRepr(parent.allowed_actions)} child=${pyListRepr([...requested].sort())}`,
            );
          }
        }
      }
      newActions = [...requested].sort();
    }

    let newGrants = [...parent.granted_capabilities];
    if (options.granted_capabilities !== undefined && options.granted_capabilities !== null) {
      const requestedGrants = new Set(options.granted_capabilities);
      const parentGrants = new Set([...parent.granted_capabilities, ...parent.allowed_actions]);
      if (!parent.allowed_actions.includes("*")) {
        for (const grant of requestedGrants) {
          if (!parentGrants.has(grant)) {
            throw new Error("attenuation cannot expand granted_capabilities");
          }
        }
      }
      newGrants = [...requestedGrants].sort();
    }

    let newTargets = parent.target_ids === null ? null : [...parent.target_ids];
    if (options.target_ids !== undefined && options.target_ids !== null) {
      const requestedTargets = [...options.target_ids];
      if (parent.target_ids !== null) {
        const parentTargets = new Set(parent.target_ids);
        for (const target of requestedTargets) {
          if (!parentTargets.has(target)) {
            throw new Error("attenuation cannot expand target_ids");
          }
        }
      }
      newTargets = requestedTargets;
    }

    const addCaveats = options.add_caveats === undefined ? [] : [...options.add_caveats];
    const newCaveats = [...parent.caveats, ...addCaveats];

    let newExpires = parent.expires_at;
    if (options.ttl_seconds !== undefined && options.ttl_seconds !== null) {
      const childExpiry = new Date(Date.now() + options.ttl_seconds * 1000);
      const parentExpiry = new Date(parent.expires_at.replace("Z", "+00:00"));
      newExpires = utcStamp(childExpiry > parentExpiry ? parentExpiry : childExpiry);
    }

    return this.issue({
      subject: parent.subject,
      adapter: parent.adapter,
      allowed_actions: newActions,
      granted_capabilities: newGrants,
      target_ids: newTargets,
      caveats: newCaveats,
      expires_at: newExpires,
      parent_id: parent.token_id,
      alg: tokenAlg(parent),
      iss: tokenIss(parent),
      aud: tokenAud(parent),
      kid: tokenKid(parent),
    });
  }

  revoke(tokenId: string, reason: string | null = null, ts: string | null = null): void {
    if (this.revocationStore === null) {
      this.revoked.add(tokenId);
      return;
    }
    this.revocationStore.revoke(tokenId, reason, ts ?? utcStamp(new Date()));
  }

  get(tokenId: string): CapabilityToken | undefined {
    const token = this.tokens.get(tokenId);
    return token === undefined ? undefined : cloneToken(token);
  }

  authorizeAction(
    action: Action,
    adapterName: string,
    actionDef: ActionDefinition | null | undefined,
    capabilityId: string | null | undefined,
  ): Decision {
    const targetId = action.target_id ?? null;
    const params = action.params ?? {};
    if (!capabilityId) {
      return this.decision(false, "no capability presented", action.kind, targetId, null);
    }

    const token = this.tokens.get(capabilityId);
    if (token === undefined) {
      return this.decision(false, "unknown capability", action.kind, targetId, capabilityId);
    }

    if (this.isRevoked(token.token_id) || this.isAncestorRevoked(token)) {
      return this.decision(false, "capability revoked", action.kind, targetId, capabilityId);
    }

    const audDecision = this.checkAudience(token, action.kind, targetId, adapterName, capabilityId);
    if (audDecision !== null) return audDecision;

    const keyResult = this.verificationKey(token);
    if (typeof keyResult === "string") {
      return this.decision(false, keyResult, action.kind, targetId, capabilityId);
    }
    const [keyAlg, verifyingKey] = keyResult;
    if (keyAlg !== tokenAlg(token)) {
      return this.decision(false, `issuer key algorithm '${keyAlg}' does not match token alg '${tokenAlg(token)}'`, action.kind, targetId, capabilityId);
    }
    if (!this.verifySignature(token, verifyingKey)) {
      return this.decision(false, "capability signature invalid", action.kind, targetId, capabilityId);
    }

    const expires = parseIsoUtc(token.expires_at);
    if (expires === null) {
      return this.decision(false, "capability expiry malformed", action.kind, targetId, capabilityId);
    }
    if (Date.now() > expires) {
      return this.decision(false, `capability expired at ${token.expires_at}`, action.kind, targetId, capabilityId);
    }

    if (token.adapter !== "*" && token.adapter !== adapterName) {
      return this.decision(
        false,
        `adapter '${adapterName}' not permitted (token allows '${token.adapter}')`,
        action.kind,
        targetId,
        capabilityId,
      );
    }

    if (!token.allowed_actions.includes("*") && !token.allowed_actions.includes(action.kind)) {
      return this.decision(
        false,
        `action kind '${action.kind}' not in allowed_actions ${pyListRepr(token.allowed_actions)}`,
        action.kind,
        targetId,
        capabilityId,
      );
    }

    const required = requiredCapabilities(actionDef);
    if (required.size > 0) {
      const grants = new Set([...token.granted_capabilities, ...token.allowed_actions]);
      const missing = [...required].filter((capability) => !grants.has(capability)).sort();
      if (missing.length > 0) {
        return this.decision(
          false,
          `missing required_capabilities ${pyListRepr(missing)}`,
          action.kind,
          targetId,
          capabilityId,
        );
      }
    }

    if (token.target_ids !== null) {
      if (targetId === null) {
        return this.decision(
          false,
          "targetless action not permitted by target-scoped capability",
          action.kind,
          targetId,
          capabilityId,
        );
      }
      if (!token.target_ids.includes(targetId)) {
        return this.decision(false, `target '${targetId}' not in capability target_ids`, action.kind, targetId, capabilityId);
      }
    }

    for (const caveat of token.caveats) {
      const violation = this.checkCaveat(caveat, { ...action, target_id: targetId, params }, actionDef);
      if (violation !== null) {
        return this.decision(false, violation, action.kind, targetId, capabilityId, caveat);
      }
    }

    return this.decision(true, "ok", action.kind, targetId, capabilityId);
  }

  authorizePlan(
    actions: Action[],
    adapterName: string,
    registry: ActionRegistry | null | undefined,
  ): [boolean, Decision[]] {
    let decisions: Decision[] = [];
    const perTokenCounts = new Map<string, number>();

    for (const action of actions) {
      const capId = action.capability_id ?? null;
      const actionDef = registry?.get(action.kind);
      const decision = this.authorizeAction(action, adapterName, actionDef, capId);
      decisions.push(decision);
      if (capId) {
        perTokenCounts.set(capId, (perTokenCounts.get(capId) ?? 0) + 1);
      }
    }

    for (const [capId, count] of perTokenCounts.entries()) {
      const token = this.tokens.get(capId);
      if (token === undefined) continue;
      for (const caveat of token.caveats) {
        if (!caveat.startsWith("max_actions:")) continue;
        const rawLimit = afterFirstColon(caveat);
        const limit = Number.parseInt(rawLimit, 10);
        if (!/^-?\d+$/.test(rawLimit) || limit < 0) {
          decisions = this.denyTokenDecisions(decisions, capId, `malformed caveat '${caveat}'`, caveat);
          continue;
        }
        if (count > limit) {
          decisions = this.denyTokenDecisions(decisions, capId, `caveat '${caveat}' exceeded (${count} > ${limit})`, caveat);
        }
      }
    }

    return [decisions.every((decision) => decision.allowed), decisions];
  }

  private decision(
    allowed: boolean,
    reason: string,
    actionKind: string,
    actionTarget: string | null,
    tokenId: string | null,
    caveat: string | null = null,
  ): Decision {
    return { allowed, reason, action_kind: actionKind, action_target: actionTarget, token_id: tokenId, caveat };
  }

  private checkAudience(
    token: CapabilityToken,
    actionKind: string,
    targetId: string | null,
    adapterName: string,
    capabilityId: string,
  ): Decision | null {
    const aud = tokenAud(token);
    if (aud === null) return null;
    const allowed = new Set([adapterName, ...this.audiences]);
    if (allowed.has(aud)) return null;
    return this.decision(false, `audience '${aud}' not accepted by gate`, actionKind, targetId, capabilityId);
  }

  private verificationKey(token: CapabilityToken): [SignatureAlgorithm, Buffer | Uint8Array | string] | string {
    const iss = tokenIss(token);
    if (iss !== null) {
      if (this.issuerRegistry === null || !this.issuerRegistry.hasIssuer(iss)) return "unknown issuer";
      const kid = tokenKid(token);
      if (kid === null) return "unknown key id";
      const [found, reason] = this.issuerRegistry.lookupStatus(iss, kid);
      return found === null ? reason : found;
    }
    if (tokenAlg(token) === "EdDSA") {
      try {
        return ["EdDSA", ed25519PublicKeyFromSeed(this.key)];
      } catch {
        return "capability signature invalid";
      }
    }
    return ["HS256", this.key];
  }

  private verifySignature(token: CapabilityToken, verifyingKey: Buffer | Uint8Array | string): boolean {
    const unsigned = { ...token, signature: "" };
    const alg = tokenAlg(token);
    if (alg === "HS256") {
      const expected = signCanonical(canonical(unsigned), verifyingKey);
      if (signatureMatches(expected, token.signature)) return true;
      if (tokenIss(token) === null && tokenAud(token) === null && tokenKid(token) === null) {
        return signatureMatches(signCanonical(legacyCanonical(unsigned), verifyingKey), token.signature);
      }
      return false;
    }
    if (alg === "EdDSA") {
      const publicKey = Buffer.isBuffer(verifyingKey) ? verifyingKey : Buffer.from(verifyingKey);
      if (publicKey.length !== 32) return false;
      const signature = Buffer.from(token.signature, "hex");
      if (signature.length !== 64) return false;
      const keyObject = createPublicKey({
        key: Buffer.concat([ED25519_SPKI_PREFIX, publicKey]),
        format: "der",
        type: "spki",
      });
      return cryptoVerify(null, Buffer.from(canonical(unsigned), "utf8"), keyObject, signature);
    }
    return false;
  }

  private isAncestorRevoked(token: CapabilityToken): boolean {
    let cursor: CapabilityToken | undefined = token;
    const seen = new Set<string>();
    while (cursor !== undefined && cursor.parent_id !== null) {
      if (seen.has(cursor.token_id)) return false;
      seen.add(cursor.token_id);
      if (this.isRevoked(cursor.parent_id)) return true;
      cursor = this.tokens.get(cursor.parent_id);
    }
    return false;
  }

  private isRevoked(tokenId: string): boolean {
    return this.revocationStore?.is_revoked(tokenId) ?? this.revoked.has(tokenId);
  }

  private checkCaveat(
    caveat: string,
    action: Required<Pick<Action, "kind" | "params">> & { target_id: string | null },
    actionDef: ActionDefinition | null | undefined,
  ): string | null {
    const tags = actionTags(actionDef);
    if (caveat === "no_irreversible") {
      if (actionDef !== null && actionDef !== undefined && actionDef.reversible === false) {
        return "caveat 'no_irreversible' denies action with reversible=False";
      }
      if (tags.has(TAG_IRREVERSIBLE)) return "caveat 'no_irreversible' denies action tagged irreversible";
      return null;
    }
    if (caveat === "no_sensitive_export") {
      if (action.params["contains_export"] || action.params["sensitive"]) {
        return "caveat 'no_sensitive_export' denies action with sensitive payload";
      }
      if (tags.has(TAG_SENSITIVE_DATA)) return "caveat 'no_sensitive_export' denies action tagged sensitive_data";
      return null;
    }
    if (caveat === "no_external_communication") {
      if (tags.has(TAG_EXTERNAL_COMMUNICATION)) return "caveat 'no_external_communication' denies action tagged external_communication";
      return null;
    }
    if (caveat === "no_schedule_change") {
      if (tags.has(TAG_SCHEDULE_CHANGE)) return "caveat 'no_schedule_change' denies action tagged schedule_change";
      return null;
    }
    if (caveat === "no_financial") {
      if (tags.has(TAG_FINANCIAL)) return "caveat 'no_financial' denies action tagged financial";
      return null;
    }
    if (caveat.startsWith("deny_action:")) {
      const kind = afterFirstColon(caveat);
      return action.kind === kind ? `caveat '${caveat}' denies action kind '${kind}'` : null;
    }
    if (caveat.startsWith("deny_tag:")) {
      const tag = afterFirstColon(caveat);
      return tags.has(tag) ? `caveat '${caveat}' denies action tagged '${tag}'` : null;
    }
    if (caveat.startsWith("require_param:")) {
      const spec = afterFirstColon(caveat);
      if (!spec.includes("=")) return `malformed caveat '${caveat}'`;
      const equalsAt = spec.indexOf("=");
      const key = spec.slice(0, equalsAt);
      const expected = spec.slice(equalsAt + 1);
      const actual = action.params[key];
      if (String(actual).toLowerCase() !== expected.toLowerCase()) {
        return `caveat '${caveat}' requires ${key}=${expected} (got ${pyRepr(actual)})`;
      }
      return null;
    }
    if (caveat.startsWith("expires:")) {
      const rawExpires = afterFirstColon(caveat);
      const caveatExpires = parseIsoUtc(rawExpires);
      if (caveatExpires === null) return `malformed caveat '${caveat}'`;
      if (Date.now() > caveatExpires) return `caveat '${caveat}' expired at ${rawExpires}`;
      return null;
    }
    if (caveat.startsWith("max_actions:")) {
      const rawLimit = afterFirstColon(caveat);
      const limit = Number.parseInt(rawLimit, 10);
      if (!/^-?\d+$/.test(rawLimit) || limit < 0) return `malformed caveat '${caveat}'`;
      if (limit === 0) return "caveat 'max_actions:0' denies all actions";
      return null;
    }
    return `unknown caveat '${caveat}' (fail-safe deny)`;
  }

  private denyTokenDecisions(
    decisions: Decision[],
    capId: string,
    reason: string,
    caveat: string,
  ): Decision[] {
    return decisions.map((decision) => {
      if (decision.token_id === capId && decision.allowed) {
        return this.decision(false, reason, decision.action_kind, decision.action_target, capId, caveat);
      }
      return decision;
    });
  }
}
