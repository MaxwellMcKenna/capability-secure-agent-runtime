import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { pathToFileURL } from "node:url";
import {
  Action,
  ActionDefinition,
  ActionRegistry,
  CapabilityGate,
  CapabilityToken,
  FileBackedRevocationStore,
  InMemoryRevocationStore,
  IssuerRegistry,
  RevocationFeed,
  TAG_EXTERNAL_COMMUNICATION,
  TAG_FINANCIAL,
  TAG_IRREVERSIBLE,
  TAG_SCHEDULE_CHANGE,
  TAG_SENSITIVE_DATA,
  canonical,
  ed25519PublicKeyFromSeed,
  signCanonical,
} from "../src/capabilities.js";

const KEY = Buffer.from("test-signing-key-32-bytes-long!!");
const ED25519_TEST_SEED = Buffer.from("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "hex");
const ED25519_TEST_PUBLIC = Buffer.from("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "hex");
const ED25519_SEED_TWO = Buffer.from("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "hex");

function utc(offsetSeconds = 0): string {
  return new Date(Date.now() + offsetSeconds * 1000).toISOString().replace(/\.\d{3}Z$/, "Z");
}

function def(kind: string, options: { reversible?: boolean; tags?: string[]; required_capabilities?: string[] } = {}): ActionDefinition {
  return {
    kind,
    reversible: options.reversible ?? true,
    metadata: options.tags === undefined ? {} : { tags: options.tags },
    required_capabilities: options.required_capabilities ?? [],
  };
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
  options: {
    adapter?: string;
    allowed_actions?: string[];
    granted_capabilities?: string[];
    target_ids?: string[] | null;
    caveats?: string[];
    ttl_seconds?: number;
    expires_at?: string | null;
    alg?: "HS256" | "EdDSA";
    iss?: string | null;
    aud?: string | null;
    kid?: string | null;
    signing_key?: Buffer | null;
  } = {},
): string {
  return capabilityGate.issue({
    subject: "agent:test",
    adapter: options.adapter ?? "fixture",
    allowed_actions: options.allowed_actions ?? ["read"],
    granted_capabilities: options.granted_capabilities ?? [],
    target_ids: options.target_ids,
    caveats: options.caveats ?? [],
    ttl_seconds: options.ttl_seconds ?? 3600,
    expires_at: options.expires_at,
    alg: options.alg ?? "HS256",
    iss: options.iss,
    aud: options.aud,
    kid: options.kid,
    signing_key: options.signing_key,
  }).token_id;
}

function authorize(
  capabilityGate: CapabilityGate,
  capId: string,
  action: Action = { kind: "read", target_id: "doc_1", capability_id: capId },
  options: { adapter?: string; actionDef?: ActionDefinition | null } = {},
) {
  return capabilityGate.authorizeAction(action, options.adapter ?? "fixture", options.actionDef ?? def("read"), capId);
}

function loadFixture(path: string): { key_hex: string; token: CapabilityToken } {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8")) as {
    key_hex: string;
    token: CapabilityToken;
  };
}

function loadEdDsaFixture(path: string): { public_key_hex: string; token: CapabilityToken } {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8")) as {
    public_key_hex: string;
    token: CapabilityToken;
  };
}

function replaceStoredToken(capabilityGate: CapabilityGate, token: CapabilityToken): void {
  (capabilityGate as unknown as { tokens: Map<string, CapabilityToken> }).tokens.set(token.token_id, token);
}

function b64url(data: Buffer): string {
  return data.toString("base64url");
}

async function withTempDir<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), "ocap-"));
  try {
    return await fn(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

async function writeJwks(path: string, keys: Record<string, Buffer>): Promise<void> {
  await writeFile(
    path,
    JSON.stringify({
      keys: Object.entries(keys).map(([kid, publicKey]) => ({
        kty: "OKP",
        crv: "Ed25519",
        alg: "EdDSA",
        kid,
        x: b64url(publicKey),
      })),
    }),
    "utf8",
  );
}

describe("CapabilityGate", () => {
  test("issue minimum valid token authorizes", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate);
    const decision = authorize(capabilityGate, capId);
    expect(decision.allowed).toBe(true);
    expect(decision.reason).toBe("ok");
  });

  test("issue max rich token preserves fields", () => {
    const token = gate().issue({
      subject: "agent:max",
      adapter: "gmail",
      allowed_actions: ["draft_reply", "send_reply"],
      granted_capabilities: [],
      target_ids: ["msg_1", "msg_2"],
      caveats: ["no_irreversible", "require_param:reviewed=true"],
      ttl_seconds: 120,
    });
    expect(token.subject).toBe("agent:max");
    expect(token.adapter).toBe("gmail");
    expect(token.allowed_actions).toEqual(["draft_reply", "send_reply"]);
    expect(token.target_ids).toEqual(["msg_1", "msg_2"]);
    expect(token.caveats).toEqual(["no_irreversible", "require_param:reviewed=true"]);
    expect(token.parent_id).toBeNull();
    expect(token.signature).toHaveLength(64);
  });

  test("issue with alg HS256 is default and authorizes", () => {
    const capabilityGate = gate();
    const token = capabilityGate.issue({ subject: "agent:test", adapter: "fixture", allowed_actions: ["read"] });
    expect(token.alg).toBe("HS256");
    expect(token.iss).toBeNull();
    expect(token.aud).toBeNull();
    expect(token.kid).toBeNull();
    expect(authorize(capabilityGate, token.token_id).allowed).toBe(true);
  });

  test("issue with alg EdDSA round trips with issuer registry", () => {
    expect(ed25519PublicKeyFromSeed(ED25519_TEST_SEED).equals(ED25519_TEST_PUBLIC)).toBe(true);
    const issuerRegistry = new IssuerRegistry();
    issuerRegistry.register_issuer("https://issuer.example.test", "test-ed25519-1", "EdDSA", ED25519_TEST_PUBLIC);
    const capabilityGate = new CapabilityGate({
      signing_key: ED25519_TEST_SEED,
      issuer_registry: issuerRegistry,
      audience: "fixture",
    });
    const token = capabilityGate.issue({
      subject: "agent:test",
      adapter: "fixture",
      allowed_actions: ["read"],
      alg: "EdDSA",
      iss: "https://issuer.example.test",
      aud: "fixture",
      kid: "test-ed25519-1",
    });
    expect(token.alg).toBe("EdDSA");
    expect(token.signature).toHaveLength(128);
    expect(authorize(capabilityGate, token.token_id).allowed).toBe(true);
  });

  test("aud mismatch denies", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { aud: "other-service" });
    const decision = authorize(capabilityGate, capId);
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toContain("audience");
  });

  test("unknown issuer denies", () => {
    const capabilityGate = new CapabilityGate({
      signing_key: ED25519_TEST_SEED,
      issuer_registry: new IssuerRegistry(),
      audience: "fixture",
    });
    const capId = issue(capabilityGate, {
      alg: "EdDSA",
      iss: "https://unknown.example.test",
      aud: "fixture",
      kid: "test-ed25519-1",
    });
    const decision = authorize(capabilityGate, capId);
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toBe("unknown issuer");
  });

  test("kid rotation allows multiple registered keys", () => {
    const seedTwo = Buffer.from("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "hex");
    const publicTwo = ed25519PublicKeyFromSeed(seedTwo);
    const issuerRegistry = new IssuerRegistry();
    issuerRegistry.register_issuer("https://issuer.example.test", "old", "EdDSA", ED25519_TEST_PUBLIC);
    issuerRegistry.register_issuer("https://issuer.example.test", "new", "EdDSA", publicTwo);
    const capabilityGate = new CapabilityGate({
      signing_key: ED25519_TEST_SEED,
      issuer_registry: issuerRegistry,
      audience: "fixture",
    });
    const oldId = issue(capabilityGate, {
      alg: "EdDSA",
      iss: "https://issuer.example.test",
      aud: "fixture",
      kid: "old",
      signing_key: ED25519_TEST_SEED,
    });
    const newId = issue(capabilityGate, {
      alg: "EdDSA",
      iss: "https://issuer.example.test",
      aud: "fixture",
      kid: "new",
      signing_key: seedTwo,
    });
    expect(authorize(capabilityGate, oldId).allowed).toBe(true);
    expect(authorize(capabilityGate, newId).allowed).toBe(true);
  });

  test("file backed store persists revocation across instantiations", async () => {
    await withTempDir(async (dir) => {
      const path = join(dir, "revocations.jsonl");
      const store = await FileBackedRevocationStore.open(path);
      store.revoke("cap_persist", "test", "2026-01-01T00:00:00Z");
      await store.flush();

      const reopened = await FileBackedRevocationStore.open(path);
      expect(reopened.is_revoked("cap_persist")).toBe(true);
      const records = reopened.list_revoked(null);
      expect(records.map((record) => record.token_id)).toEqual(["cap_persist"]);
      expect(records[0]?.reason).toBe("test");
    });
  });

  test("file backed store supports incremental poll", async () => {
    await withTempDir(async (dir) => {
      const store = await FileBackedRevocationStore.open(join(dir, "revocations.jsonl"));
      store.revoke("cap_1", null, "2026-01-01T00:00:00Z");
      store.revoke("cap_2", "second", "2026-01-01T00:01:00Z");
      await store.flush();
      const [records, cursor] = store.poll(null);
      expect(records.map((record) => record.token_id)).toEqual(["cap_1", "cap_2"]);
      expect(cursor).toBe("2026-01-01T00:01:00Z");

      store.revoke("cap_3", "third", "2026-01-01T00:02:00Z");
      await store.flush();
      const [nextRecords, nextCursor] = store.poll(cursor);
      expect(nextRecords.map((record) => record.token_id)).toEqual(["cap_3"]);
      expect(nextCursor).toBe("2026-01-01T00:02:00Z");
    });
  });

  test("revocation feed sync imports new records", async () => {
    await withTempDir(async (dir) => {
      const path = join(dir, "feed.jsonl");
      await writeFile(
        path,
        [
          JSON.stringify({ token_id: "cap_feed_1", reason: "compromised", ts: "2026-01-01T00:00:00Z" }),
          JSON.stringify({ token_id: "cap_feed_2", reason: null, ts: "2026-01-01T00:01:00Z" }),
          "",
        ].join("\n"),
        "utf8",
      );
      const store = new InMemoryRevocationStore();
      const feed = new RevocationFeed(store);

      expect(await feed.sync(pathToFileURL(path).toString())).toBe(2);
      expect(store.is_revoked("cap_feed_1")).toBe(true);
      expect(store.is_revoked("cap_feed_2")).toBe(true);
      expect(await feed.sync(pathToFileURL(path).toString())).toBe(0);
    });
  });

  test("jwks rotation in flight token still valid during grace", async () => {
    await withTempDir(async (dir) => {
      let current = new Date("2026-01-01T00:00:00Z");
      const jwksPath = join(dir, "issuer.jwks.json");
      const publicTwo = ed25519PublicKeyFromSeed(ED25519_SEED_TWO);
      await writeJwks(jwksPath, { old: ED25519_TEST_PUBLIC });
      const issuerRegistry = new IssuerRegistry(() => current);
      issuerRegistry.register_issuer(
        "https://issuer.example.test",
        "old",
        "EdDSA",
        ED25519_TEST_PUBLIC,
        pathToFileURL(jwksPath).toString(),
        60,
      );
      const capabilityGate = new CapabilityGate({
        signing_key: ED25519_TEST_SEED,
        issuer_registry: issuerRegistry,
        audience: "fixture",
      });
      const oldId = issue(capabilityGate, {
        alg: "EdDSA",
        iss: "https://issuer.example.test",
        aud: "fixture",
        kid: "old",
        signing_key: ED25519_TEST_SEED,
      });

      await writeJwks(jwksPath, { new: publicTwo });
      await issuerRegistry.refresh_keys("https://issuer.example.test");
      expect(authorize(capabilityGate, oldId).allowed).toBe(true);
      current = new Date("2026-01-01T00:00:30Z");
      expect(authorize(capabilityGate, oldId).allowed).toBe(true);
    });
  });

  test("jwks rotation invalidates kid after grace period", async () => {
    await withTempDir(async (dir) => {
      let current = new Date("2026-01-01T00:00:00Z");
      const jwksPath = join(dir, "issuer.jwks.json");
      const publicTwo = ed25519PublicKeyFromSeed(ED25519_SEED_TWO);
      await writeJwks(jwksPath, { old: ED25519_TEST_PUBLIC });
      const issuerRegistry = new IssuerRegistry(() => current);
      issuerRegistry.register_issuer(
        "https://issuer.example.test",
        "old",
        "EdDSA",
        ED25519_TEST_PUBLIC,
        pathToFileURL(jwksPath).toString(),
        60,
      );
      const capabilityGate = new CapabilityGate({
        signing_key: ED25519_TEST_SEED,
        issuer_registry: issuerRegistry,
        audience: "fixture",
      });
      const oldId = issue(capabilityGate, {
        alg: "EdDSA",
        iss: "https://issuer.example.test",
        aud: "fixture",
        kid: "old",
        signing_key: ED25519_TEST_SEED,
      });

      await writeJwks(jwksPath, { new: publicTwo });
      await issuerRegistry.refresh_keys("https://issuer.example.test");
      current = new Date("2026-01-01T00:01:01Z");
      const decision = authorize(capabilityGate, oldId);
      expect(decision.allowed).toBe(false);
      expect(decision.reason).toBe("key rotated out");
    });
  });

  test("in memory store unchanged for backward compat", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate);
    expect(authorize(capabilityGate, capId).allowed).toBe(true);
    capabilityGate.revoke(capId);
    const decision = authorize(capabilityGate, capId);
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toBe("capability revoked");
  });

  test("default ttl is about one hour", () => {
    const before = Date.now() + 3590 * 1000;
    const token = gate().issue({ subject: "agent:test" });
    const after = Date.now() + 3610 * 1000;
    const expires = Date.parse(token.expires_at);
    expect(expires).toBeGreaterThanOrEqual(before);
    expect(expires).toBeLessThanOrEqual(after);
  });

  test("custom ttl is used", () => {
    const before = Date.now() + 55 * 1000;
    const token = gate().issue({ subject: "agent:test", ttl_seconds: 60 });
    const after = Date.now() + 65 * 1000;
    const expires = Date.parse(token.expires_at);
    expect(expires).toBeGreaterThanOrEqual(before);
    expect(expires).toBeLessThanOrEqual(after);
  });

  test("canonical JSON matches known Python json.dumps output", () => {
    const token: CapabilityToken = {
      token_id: "cap_known",
      subject: "agent:test",
      adapter: "fixture",
      allowed_actions: ["read", "write"],
      granted_capabilities: [],
      target_ids: ["doc_1"],
      caveats: ["no_irreversible", "require_param:reviewed=true"],
      expires_at: "2030-01-02T03:04:05Z",
      parent_id: null,
      signature: "",
    };
    const expected =
      '{"adapter":"fixture","alg":"HS256","allowed_actions":["read","write"],"aud":null,"caveats":["no_irreversible","require_param:reviewed=true"],"expires_at":"2030-01-02T03:04:05Z","granted_capabilities":[],"iss":null,"kid":null,"parent_id":null,"subject":"agent:test","target_ids":["doc_1"],"token_id":"cap_known"}';
    expect(canonical(token)).toBe(expected);
    expect(signCanonical(expected, KEY)).toBe("aae70de00f75cdae17d7539cc80473984a40a2ee68fb8218cc26ea4ce48f1b01");
  });

  test("signature validation accepts untampered token", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["write"] });
    expect(authorize(capabilityGate, capId, { kind: "write", target_id: "doc_1", capability_id: capId }, { actionDef: def("write") }).allowed).toBe(true);
  });

  test("signature tampering is denied", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate);
    const token = capabilityGate.get(capId);
    expect(token).toBeDefined();
    replaceStoredToken(capabilityGate, { ...token!, signature: "0".repeat(64) });
    const decision = authorize(capabilityGate, capId);
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toBe("capability signature invalid");
  });

  test("payload tampering is denied even if signature shape is valid", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["read"] });
    const token = capabilityGate.get(capId);
    replaceStoredToken(capabilityGate, { ...token!, allowed_actions: ["read", "delete"] });
    const decision = authorize(capabilityGate, capId, { kind: "delete", target_id: "doc_1", capability_id: capId }, { actionDef: def("delete") });
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toContain("signature invalid");
  });

  test("EdDSA payload tampering is denied", () => {
    const issuerRegistry = new IssuerRegistry();
    issuerRegistry.register_issuer("https://issuer.example.test", "test-ed25519-1", "EdDSA", ED25519_TEST_PUBLIC);
    const capabilityGate = new CapabilityGate({
      signing_key: ED25519_TEST_SEED,
      issuer_registry: issuerRegistry,
      audience: "fixture",
    });
    const capId = issue(capabilityGate, {
      allowed_actions: ["read"],
      alg: "EdDSA",
      iss: "https://issuer.example.test",
      aud: "fixture",
      kid: "test-ed25519-1",
    });
    const token = capabilityGate.get(capId);
    replaceStoredToken(capabilityGate, { ...token!, allowed_actions: ["read", "delete"] });
    const decision = authorize(capabilityGate, capId, { kind: "delete", target_id: "doc_1", capability_id: capId }, { actionDef: def("delete") });
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toContain("signature invalid");
  });

  test("many issued tokens have unique ids and valid signatures", () => {
    const capabilityGate = gate();
    const ids = new Set(Array.from({ length: 50 }, (_, index) => capabilityGate.issue({ subject: `agent:${index}`, allowed_actions: [`act_${index}`] }).token_id));
    expect(ids.size).toBe(50);
    for (const capId of ids) {
      const token = capabilityGate.get(capId)!;
      expect(authorize(capabilityGate, capId, { kind: token.allowed_actions[0]!, target_id: "doc_1", capability_id: capId }, { actionDef: def(token.allowed_actions[0]!) }).allowed).toBe(true);
    }
  });

  test("authorization allows action in allowlist", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["read", "write"] });
    expect(authorize(capabilityGate, capId, { kind: "write", target_id: "doc_1", capability_id: capId }, { actionDef: def("write") }).allowed).toBe(true);
  });

  test("required capabilities deny missing grant and allow granted labels", () => {
    const capabilityGate = gate();
    const missing = issue(capabilityGate, { allowed_actions: ["send_reply"] });
    const granted = issue(capabilityGate, {
      allowed_actions: ["send_reply"],
      granted_capabilities: ["triage:send_external"],
    });
    const action = { kind: "send_reply", target_id: "msg_1" };
    const actionDef = def("send_reply", { required_capabilities: ["triage:send_external"] });
    expect(authorize(capabilityGate, missing, { ...action, capability_id: missing }, { actionDef }).reason).toContain("missing required_capabilities");
    expect(authorize(capabilityGate, granted, { ...action, capability_id: granted }, { actionDef }).allowed).toBe(true);
  });

  test("required capabilities can be carried in allowed_actions for backcompat", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["send_reply", "triage:send_external"] });
    const decision = authorize(
      capabilityGate,
      capId,
      { kind: "send_reply", target_id: "msg_1", capability_id: capId },
      { actionDef: def("send_reply", { required_capabilities: ["triage:send_external"] }) },
    );
    expect(decision.allowed).toBe(true);
  });

  test("required capabilities fail on subset coverage", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, {
      allowed_actions: ["send_reply"],
      granted_capabilities: ["triage:send_external"],
    });
    const decision = authorize(
      capabilityGate,
      capId,
      { kind: "send_reply", target_id: "msg_1", capability_id: capId },
      { actionDef: def("send_reply", { required_capabilities: ["triage:send_external", "triage:write_internal"] }) },
    );
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toContain("triage:write_internal");
  });

  test("required capabilities existing triage-shaped actions authorize with demo grants", () => {
    const capabilityGate = gate();
    const defs = [
      def("draft_reply", { required_capabilities: ["triage:write_draft"] }),
      def("send_reply", { required_capabilities: ["triage:send_external"] }),
      def("add_internal_note", { required_capabilities: ["triage:write_internal"] }),
    ];
    const capId = issue(capabilityGate, {
      allowed_actions: defs.map((definition) => definition.kind),
      granted_capabilities: ["triage:write_draft", "triage:send_external", "triage:write_internal"],
    });
    for (const actionDef of defs) {
      expect(authorize(capabilityGate, capId, { kind: actionDef.kind, target_id: "msg_1", capability_id: capId }, { actionDef }).allowed).toBe(true);
    }
  });

  test("authorization allows target in target ids and no caveats", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { target_ids: ["doc_1", "doc_2"], caveats: [] });
    expect(authorize(capabilityGate, capId).allowed).toBe(true);
  });

  test("authorization allows when all caveats satisfied", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, {
      caveats: [
        "no_irreversible",
        "no_sensitive_export",
        "no_external_communication",
        "no_schedule_change",
        "no_financial",
        "deny_action:delete",
        "deny_tag:dangerous",
        "require_param:reviewed=true",
      ],
    });
    const action = { kind: "read", target_id: "doc_1", params: { reviewed: true }, capability_id: capId };
    expect(authorize(capabilityGate, capId, action, { actionDef: def("read") }).allowed).toBe(true);
  });

  test("no_irreversible denies non reversible action", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["delete"], caveats: ["no_irreversible"] });
    const decision = authorize(capabilityGate, capId, { kind: "delete", target_id: "doc_1", capability_id: capId }, { actionDef: def("delete", { reversible: false }) });
    expect(decision.allowed).toBe(false);
    expect(decision.caveat).toBe("no_irreversible");
  });

  test("no_sensitive_export denies sensitive params and sensitive tag", () => {
    const capabilityGate = gate();
    const capSend = issue(capabilityGate, { allowed_actions: ["send"], caveats: ["no_sensitive_export"] });
    const capExport = issue(capabilityGate, { allowed_actions: ["export"], caveats: ["no_sensitive_export"] });
    expect(authorize(capabilityGate, capSend, { kind: "send", target_id: "msg_1", params: { sensitive: true }, capability_id: capSend }, { actionDef: def("send") }).caveat).toBe("no_sensitive_export");
    expect(authorize(capabilityGate, capExport, { kind: "export", target_id: "acct_1", capability_id: capExport }, { actionDef: def("export", { tags: [TAG_SENSITIVE_DATA] }) }).caveat).toBe("no_sensitive_export");
  });

  test("tag caveats deny external schedule and financial tags", () => {
    const capabilityGate = gate();
    const ext = issue(capabilityGate, { allowed_actions: ["send"], caveats: ["no_external_communication"] });
    const schedule = issue(capabilityGate, { allowed_actions: ["reschedule"], caveats: ["no_schedule_change"] });
    const finance = issue(capabilityGate, { allowed_actions: ["transfer"], caveats: ["no_financial"] });
    expect(authorize(capabilityGate, ext, { kind: "send", target_id: "msg_1", capability_id: ext }, { actionDef: def("send", { tags: [TAG_EXTERNAL_COMMUNICATION] }) }).caveat).toBe("no_external_communication");
    expect(authorize(capabilityGate, schedule, { kind: "reschedule", target_id: "event_1", capability_id: schedule }, { actionDef: def("reschedule", { tags: [TAG_SCHEDULE_CHANGE] }) }).caveat).toBe("no_schedule_change");
    expect(authorize(capabilityGate, finance, { kind: "transfer", target_id: "acct_1", capability_id: finance }, { actionDef: def("transfer", { tags: [TAG_FINANCIAL] }) }).caveat).toBe("no_financial");
  });

  test("deny_action and deny_tag caveats deny matching actions", () => {
    const capabilityGate = gate();
    const capDelete = issue(capabilityGate, { allowed_actions: ["read", "delete"], caveats: ["deny_action:delete"] });
    const capArchive = issue(capabilityGate, { allowed_actions: ["archive"], caveats: ["deny_tag:irreversible"] });
    expect(authorize(capabilityGate, capDelete, { kind: "delete", target_id: "doc_1", capability_id: capDelete }, { actionDef: def("delete") }).caveat).toBe("deny_action:delete");
    expect(authorize(capabilityGate, capArchive, { kind: "archive", target_id: "doc_1", capability_id: capArchive }, { actionDef: def("archive", { tags: [TAG_IRREVERSIBLE] }) }).caveat).toBe("deny_tag:irreversible");
  });

  test("require_param denies missing or wrong value", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { caveats: ["require_param:identity_verified=true"] });
    const decision = authorize(capabilityGate, capId, { kind: "read", target_id: "doc_1", params: { identity_verified: false }, capability_id: capId });
    expect(decision.allowed).toBe(false);
    expect(decision.caveat).toBe("require_param:identity_verified=true");
  });

  test("max_actions denies at plan level", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { caveats: ["max_actions:1"] });
    const [allowed, decisions] = capabilityGate.authorizePlan(
      [
        { kind: "read", target_id: "doc_1", capability_id: capId },
        { kind: "read", target_id: "doc_2", capability_id: capId },
      ],
      "fixture",
      registry(def("read")),
    );
    expect(allowed).toBe(false);
    expect(decisions.every((decision) => decision.caveat === "max_actions:1")).toBe(true);
  });

  test("unknown caveat fails safe deny", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { caveats: ["only_on_tuesdays"] });
    const decision = authorize(capabilityGate, capId);
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toContain("unknown caveat");
  });

  test("adapter wildcard and mismatch behavior matches Python", () => {
    const capabilityGate = gate();
    const wildcard = issue(capabilityGate, { adapter: "*" });
    const gmail = issue(capabilityGate, { adapter: "gmail" });
    expect(authorize(capabilityGate, wildcard, undefined, { adapter: "calendar" }).allowed).toBe(true);
    expect(authorize(capabilityGate, gmail, undefined, { adapter: "calendar" }).reason).toContain("not permitted");
  });

  test("allowed_actions wildcard authorizes any kind and narrow list denies others", () => {
    const capabilityGate = gate();
    const wildcard = issue(capabilityGate, { allowed_actions: ["*"] });
    const readOnly = issue(capabilityGate, { allowed_actions: ["read"] });
    expect(authorize(capabilityGate, wildcard, { kind: "delete", target_id: "doc_1", capability_id: wildcard }, { actionDef: def("delete") }).allowed).toBe(true);
    expect(authorize(capabilityGate, readOnly, { kind: "write", target_id: "doc_1", capability_id: readOnly }, { actionDef: def("write") }).reason).toContain("not in allowed_actions");
  });

  test("target ids none means any target but target mismatch is denied", () => {
    const capabilityGate = gate();
    const anyTarget = issue(capabilityGate, { target_ids: null });
    const scoped = issue(capabilityGate, { target_ids: ["doc_1"] });
    expect(authorize(capabilityGate, anyTarget, { kind: "read", target_id: "anything", capability_id: anyTarget }).allowed).toBe(true);
    expect(authorize(capabilityGate, scoped, { kind: "read", target_id: "doc_2", capability_id: scoped }).reason).toContain("not in capability target_ids");
  });

  test("expiry valid expired and malformed branches", () => {
    const capabilityGate = gate();
    const valid = issue(capabilityGate, { expires_at: utc(30) });
    const expired = issue(capabilityGate, { expires_at: utc(-1) });
    const malformed = issue(capabilityGate, { expires_at: "not-a-date" });
    expect(authorize(capabilityGate, valid).allowed).toBe(true);
    expect(authorize(capabilityGate, expired).reason).toMatch(/^capability expired at/);
    expect(authorize(capabilityGate, malformed).reason).toBe("capability expiry malformed");
  });

  test("expires caveat malformed expired and valid branches", () => {
    const capabilityGate = gate();
    const malformed = issue(capabilityGate, { caveats: ["expires:not-a-date"] });
    const expiredCaveat = `expires:${utc(-1)}`;
    const expired = issue(capabilityGate, { expires_at: utc(3600), caveats: [expiredCaveat] });
    const valid = issue(capabilityGate, { expires_at: utc(3600), caveats: [`expires:${utc(30)}`] });
    expect(authorize(capabilityGate, malformed).reason).toContain("malformed");
    expect(authorize(capabilityGate, expired).caveat).toBe(expiredCaveat);
    expect(authorize(capabilityGate, expired).allowed).toBe(false);
    expect(authorize(capabilityGate, valid).allowed).toBe(true);
  });

  test("expires caveat tighter than token level wins", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { expires_at: utc(3600), caveats: [`expires:${utc(-1)}`] });
    const decision = authorize(capabilityGate, capId);
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toContain("expired at");
  });

  test("direct revocation is denied and persists", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate);
    capabilityGate.revoke(capId);
    expect(authorize(capabilityGate, capId).reason).toBe("capability revoked");
    expect(authorize(capabilityGate, capId).allowed).toBe(false);
  });

  test("ancestor revocation propagates to child", () => {
    const capabilityGate = gate();
    const parent = capabilityGate.issue({ subject: "agent:test", allowed_actions: ["read"], ttl_seconds: 3600 });
    const child = capabilityGate.attenuate(parent.token_id, { target_ids: ["doc_1"] });
    capabilityGate.revoke(parent.token_id);
    expect(authorize(capabilityGate, child.token_id).reason).toBe("capability revoked");
  });

  test("attenuation cannot expand allowed actions or targets", () => {
    const capabilityGate = gate();
    const parentActions = capabilityGate.issue({ subject: "agent:test", allowed_actions: ["read"] });
    const parentTargets = capabilityGate.issue({ subject: "agent:test", target_ids: ["doc_1"] });
    expect(() => capabilityGate.attenuate(parentActions.token_id, { allowed_actions: ["read", "write"] })).toThrow(/cannot expand allowed_actions/);
    expect(() => capabilityGate.attenuate(parentTargets.token_id, { target_ids: ["doc_1", "doc_2"] })).toThrow(/cannot expand target_ids/);
  });

  test("attenuation cannot extend ttl beyond parent", () => {
    const capabilityGate = gate();
    const parent = capabilityGate.issue({ subject: "agent:test", ttl_seconds: 30 });
    const child = capabilityGate.attenuate(parent.token_id, { ttl_seconds: 3600 });
    expect(Date.parse(child.expires_at)).toBeLessThanOrEqual(Date.parse(parent.expires_at));
  });

  test("attenuation narrows actions and targets", () => {
    const capabilityGate = gate();
    const parent = capabilityGate.issue({ subject: "agent:test", allowed_actions: ["read", "write"], target_ids: ["doc_1", "doc_2"] });
    const child = capabilityGate.attenuate(parent.token_id, { allowed_actions: ["read"], target_ids: ["doc_2"] });
    expect(child.allowed_actions).toEqual(["read"]);
    expect(child.target_ids).toEqual(["doc_2"]);
  });

  test("attenuation adds caveats and inherits parent caveats", () => {
    const capabilityGate = gate();
    const parent = capabilityGate.issue({ subject: "agent:test", caveats: ["no_irreversible"] });
    const child = capabilityGate.attenuate(parent.token_id, { add_caveats: ["deny_action:delete"] });
    expect(child.caveats).toEqual(["no_irreversible", "deny_action:delete"]);
    expect(child.parent_id).toBe(parent.token_id);
  });

  test("all or nothing plan reports whole plan denied on single denial", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["read"] });
    const [allowed, decisions] = capabilityGate.authorizePlan(
      [
        { kind: "read", target_id: "doc_1", capability_id: capId },
        { kind: "write", target_id: "doc_1", capability_id: capId },
      ],
      "fixture",
      registry(def("read"), def("write")),
    );
    expect(allowed).toBe(false);
    expect(decisions.map((decision) => decision.allowed)).toEqual([true, false]);
  });

  test("plan level max_actions counts per token", () => {
    const capabilityGate = gate();
    const capA = issue(capabilityGate, { caveats: ["max_actions:1"] });
    const capB = issue(capabilityGate, { caveats: ["max_actions:2"] });
    const [allowed, decisions] = capabilityGate.authorizePlan(
      [
        { kind: "read", target_id: "a1", capability_id: capA },
        { kind: "read", target_id: "a2", capability_id: capA },
        { kind: "read", target_id: "b1", capability_id: capB },
      ],
      "fixture",
      registry(def("read")),
    );
    expect(allowed).toBe(false);
    expect(decisions.map((decision) => decision.allowed)).toEqual([false, false, true]);
  });

  test("authorization matrix properties are stable", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { allowed_actions: ["read", "write", "archive"], target_ids: ["doc_1", "doc_2"] });
    const actionRegistry = registry(def("read"), def("write"), def("archive"), def("delete"));
    for (const kind of ["read", "write", "archive", "delete"]) {
      for (const target of ["doc_1", "doc_2", "doc_3"]) {
        const [allowed, decisions] = capabilityGate.authorizePlan([{ kind, target_id: target, capability_id: capId }], "fixture", actionRegistry);
        expect(allowed).toBe(["read", "write", "archive"].includes(kind) && ["doc_1", "doc_2"].includes(target));
        expect(decisions).toHaveLength(1);
      }
    }
  });

  test("malformed max_actions values fail closed", () => {
    const capabilityGate = gate();
    for (const caveat of ["max_actions:abc", "max_actions:-3"]) {
      const capId = issue(capabilityGate, { caveats: [caveat] });
      const decision = authorize(capabilityGate, capId, { kind: "read", target_id: "doc_1", capability_id: capId });
      expect(decision.allowed).toBe(false);
      expect(decision.reason.toLowerCase()).toContain("malformed");
    }
  });

  test("max_actions zero denies all actions", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { caveats: ["max_actions:0"] });
    const decision = authorize(capabilityGate, capId, { kind: "read", target_id: "doc_1", capability_id: capId });
    expect(decision.allowed).toBe(false);
    expect(decision.reason).toContain("max_actions:0");
  });

  test("target scoped token denies targetless action but allows matching target", () => {
    const capabilityGate = gate();
    const capId = issue(capabilityGate, { target_ids: ["doc_1"] });
    expect(authorize(capabilityGate, capId, { kind: "read", target_id: null, capability_id: capId }).reason.toLowerCase()).toContain("targetless");
    expect(authorize(capabilityGate, capId, { kind: "read", target_id: "doc_1", capability_id: capId }).allowed).toBe(true);
  });

  test("cross-language Python fixture signature verifies and authorizes", () => {
    const fixture = loadFixture("./fixtures/cross_lang_token.json");
    const token = fixture.token;
    const expected = signCanonical(canonical({ ...token, signature: "" }), Buffer.from(fixture.key_hex, "hex"));
    expect(expected).toBe(token.signature);

    const capabilityGate = new CapabilityGate(Buffer.from(fixture.key_hex, "hex"));
    replaceStoredToken(capabilityGate, token);
    const decision = authorize(
      capabilityGate,
      token.token_id,
      { kind: "send_reply", target_id: "msg_cross", params: { reviewed: true }, capability_id: token.token_id },
      { actionDef: def("send_reply", { required_capabilities: ["triage:send_external"] }) },
    );
    expect(decision.allowed).toBe(true);
  });

  test("cross-language TypeScript fixture signature verifies", () => {
    const fixture = loadFixture("../../tests/fixtures/cross_lang_token_from_ts.json");
    const token = fixture.token;
    const expected = signCanonical(canonical({ ...token, signature: "" }), Buffer.from(fixture.key_hex, "hex"));
    expect(expected).toBe(token.signature);
  });

  test("cross-language Python EdDSA fixture verifies and authorizes", () => {
    const fixture = loadEdDsaFixture("./fixtures/cross_lang_eddsa_token.json");
    const token = fixture.token;
    const issuerRegistry = new IssuerRegistry();
    issuerRegistry.register_issuer(token.iss ?? "", token.kid ?? "", "EdDSA", Buffer.from(fixture.public_key_hex, "hex"));
    const capabilityGate = new CapabilityGate({ issuer_registry: issuerRegistry, audience: "fixture" });
    replaceStoredToken(capabilityGate, token);
    const decision = authorize(
      capabilityGate,
      token.token_id,
      { kind: "send_reply", target_id: "msg_cross", params: { reviewed: true }, capability_id: token.token_id },
      { actionDef: def("send_reply", { required_capabilities: ["triage:send_external"] }) },
    );
    expect(decision.allowed).toBe(true);
  });

  test("cross-language TypeScript EdDSA fixture verifies and authorizes", () => {
    const fixture = loadEdDsaFixture("../../tests/fixtures/cross_lang_eddsa_token_from_ts.json");
    const token = fixture.token;
    const issuerRegistry = new IssuerRegistry();
    issuerRegistry.register_issuer(token.iss ?? "", token.kid ?? "", "EdDSA", Buffer.from(fixture.public_key_hex, "hex"));
    const capabilityGate = new CapabilityGate({ issuer_registry: issuerRegistry, audience: "fixture" });
    replaceStoredToken(capabilityGate, token);
    const decision = authorize(
      capabilityGate,
      token.token_id,
      { kind: "send_reply", target_id: "msg_cross", params: { reviewed: true }, capability_id: token.token_id },
      { actionDef: def("send_reply", { required_capabilities: ["triage:send_external"] }) },
    );
    expect(decision.allowed).toBe(true);
  });
});
