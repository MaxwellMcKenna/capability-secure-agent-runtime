#!/usr/bin/env tsx
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { cpus, platform, arch, release } from "node:os";
import { dirname, join, relative, resolve } from "node:path";
import {
  Action,
  ActionDefinition,
  ActionRegistry,
  CapabilityGate,
  CapabilityToken,
  FileBackedRevocationStore,
  InMemoryRevocationStore,
  IssuerRegistry,
  SignatureAlgorithm,
  ed25519PublicKeyFromSeed,
} from "../src/capabilities.js";

type Operation = () => unknown;
type MakeOperation = () => Operation | Promise<Operation>;

interface BenchmarkCase {
  name: string;
  make: MakeOperation;
  iterations: number;
}

interface BenchResult {
  case: string;
  iterations: number;
  median_ns: number;
  p50_ns: number;
  p90_ns: number;
  p99_ns: number;
}

interface Metadata {
  language: "typescript";
  iterations: number;
  warmup_iterations: number;
  platform: string;
  processor: string;
  node: string;
  timestamp: string;
}

type GateInternals = CapabilityGate & {
  verifySignature(token: CapabilityToken, verifyingKey: Buffer): boolean;
  checkCaveat(caveat: string, action: Action & { target_id: string | null; params: Record<string, unknown> }, actionDef: ActionDefinition): string | null;
};

const DEFAULT_ITERATIONS = 10_000;
const BENCH_N = Number.parseInt(process.env.BENCH_N ?? String(DEFAULT_ITERATIONS), 10);
const WARMUP_N = Math.min(1_000, Math.max(100, Math.floor(BENCH_N / 10)));
const ROOT = resolve(dirname(new URL(import.meta.url).pathname), "..");
const RESULTS_DIR = join(ROOT, "benchmarks", "results");
const TMP_DIR = join(ROOT, "benchmarks", ".tmp");
const FIXED_EXPIRES = "2035-01-01T00:00:00Z";
const ADAPTER = "triage";
const HS_KEY = Buffer.alloc(32, "h");
const ED_SEED = Buffer.from([...Array(32).keys()]);
const ED_PUBLIC = ed25519PublicKeyFromSeed(ED_SEED);

function noopSchema(): Action[] {
  return [];
}

function noopEffect(): void {
  return undefined;
}

const SAFE_DEF: ActionDefinition = {
  kind: "safe_action",
  schema: noopSchema,
  effect: noopEffect,
  reversible: true,
  metadata: { tags: [] },
  required_capabilities: [],
};

const DENIED_DEF: ActionDefinition = {
  kind: "denied_action",
  schema: noopSchema,
  effect: noopEffect,
  reversible: true,
  metadata: { tags: [] },
  required_capabilities: [],
};

const SAFE_ACTION: Action & { target_id: string; params: Record<string, unknown> } = {
  kind: "safe_action",
  target_id: "target_ok",
  params: { identity_verified: true, contains_export: false, sensitive: false },
};

function percentile(sortedValues: number[], pct: number): number {
  if (sortedValues.length === 0) return 0;
  const index = Math.round((sortedValues.length - 1) * pct);
  return sortedValues[index] ?? 0;
}

async function measure(benchCase: BenchmarkCase): Promise<BenchResult> {
  const operation = await benchCase.make();
  for (let index = 0; index < WARMUP_N; index += 1) {
    operation();
  }

  const samples: number[] = [];
  for (let index = 0; index < benchCase.iterations; index += 1) {
    const start = process.hrtime.bigint();
    operation();
    samples.push(Number(process.hrtime.bigint() - start));
  }

  samples.sort((left, right) => left - right);
  return {
    case: benchCase.name,
    iterations: benchCase.iterations,
    median_ns: percentile(samples, 0.5),
    p50_ns: percentile(samples, 0.5),
    p90_ns: percentile(samples, 0.9),
    p99_ns: percentile(samples, 0.99),
  };
}

function fmtUs(ns: number): string {
  return (ns / 1_000).toFixed(2);
}

function markdownTable(results: BenchResult[], metadata: Metadata): string {
  const lines = [
    `Hardware: ${metadata.platform} / ${metadata.processor || "unknown processor"}`,
    "",
    "| Case | Iterations | Median us | p50 us | p90 us | p99 us |",
    "| --- | ---: | ---: | ---: | ---: | ---: |",
  ];
  for (const result of results) {
    lines.push(
      `| ${result.case} | ${result.iterations} | ${fmtUs(result.median_ns)} | ${fmtUs(result.p50_ns)} | ${fmtUs(result.p90_ns)} | ${fmtUs(result.p99_ns)} |`,
    );
  }
  return lines.join("\n");
}

function fixedStamp(offset: number): string {
  return `2035-01-01T00:00:${String(offset % 60).padStart(2, "0")}Z`;
}

function makeRegistry(): ActionRegistry {
  const registry = new ActionRegistry();
  registry.register(SAFE_DEF);
  registry.register(DENIED_DEF);
  return registry;
}

function makeGate(alg: SignatureAlgorithm = "HS256", caveats: string[] = []): [CapabilityGate, string] {
  const key = alg === "EdDSA" ? ED_SEED : HS_KEY;
  const gate = new CapabilityGate(key);
  const token = gate.issue({
    subject: "agent",
    adapter: ADAPTER,
    allowed_actions: ["safe_action"],
    target_ids: ["target_ok"],
    caveats,
    expires_at: FIXED_EXPIRES,
    token_id: `${alg.toLowerCase()}_token`,
    alg,
  });
  return [gate, token.token_id];
}

function issueHs256(): Operation {
  const gate = new CapabilityGate(HS_KEY);
  return () =>
    gate.issue({
      subject: "agent",
      adapter: ADAPTER,
      allowed_actions: ["safe_action"],
      target_ids: ["target_ok"],
      expires_at: FIXED_EXPIRES,
      token_id: "bench_hs256_issue",
      alg: "HS256",
    });
}

function issueEddsa(): Operation {
  const gate = new CapabilityGate(ED_SEED);
  return () =>
    gate.issue({
      subject: "agent",
      adapter: ADAPTER,
      allowed_actions: ["safe_action"],
      target_ids: ["target_ok"],
      expires_at: FIXED_EXPIRES,
      token_id: "bench_eddsa_issue",
      alg: "EdDSA",
    });
}

function verifyHs256(): Operation {
  const [gate, tokenId] = makeGate("HS256");
  const token = gate.get(tokenId);
  if (token === undefined) throw new Error("missing HS256 token");
  return () => (gate as GateInternals).verifySignature(token, HS_KEY);
}

function verifyEddsa(): Operation {
  const [gate, tokenId] = makeGate("EdDSA");
  const token = gate.get(tokenId);
  if (token === undefined) throw new Error("missing EdDSA token");
  return () => (gate as GateInternals).verifySignature(token, ED_PUBLIC);
}

function planActions(capId: string, count: number, denied: boolean): Action[] {
  const actions = Array.from({ length: count }, () => ({
    kind: "safe_action",
    target_id: "target_ok",
    params: { identity_verified: true },
    capability_id: capId,
  }));
  if (denied) {
    actions[actions.length - 1] = {
      kind: "safe_action",
      target_id: "target_denied",
      params: { identity_verified: true },
      capability_id: capId,
    };
  }
  return actions;
}

function authorizePlanCase(count: number, denied: boolean): Operation {
  const [gate, capId] = makeGate("HS256");
  const registry = makeRegistry();
  const actions = planActions(capId, count, denied);
  return () => gate.authorizePlan(actions, ADAPTER, registry);
}

function caveatCase(caveat: string): Operation {
  const gate = new CapabilityGate(HS_KEY);
  return () => (gate as GateInternals).checkCaveat(caveat, SAFE_ACTION, SAFE_DEF);
}

function attenuationChainCase(depth: number): Operation {
  const [gate, rootCapId] = makeGate("HS256");
  let capId = rootCapId;
  for (let index = 0; index < depth; index += 1) {
    capId = gate.attenuate(capId, { add_caveats: ["no_irreversible"] }).token_id;
  }
  const action: Action = {
    kind: "safe_action",
    target_id: "target_ok",
    params: { identity_verified: true },
    capability_id: capId,
  };
  return () => gate.authorizeAction(action, ADAPTER, SAFE_DEF, capId);
}

function memoryRevocationCase(size: number): Operation {
  const revoked = new Set(Array.from({ length: size }, (_, index) => `revoked_${index}`));
  const store = new InMemoryRevocationStore(revoked);
  return () => store.is_revoked("not_revoked");
}

function writeRevocations(path: string, size: number): void {
  mkdirSync(dirname(path), { recursive: true });
  let body = "";
  for (let index = 0; index < size; index += 1) {
    body += `${JSON.stringify({ token_id: `revoked_${index}`, reason: "benchmark", ts: fixedStamp(index) })}\n`;
  }
  writeFileSync(path, body, "utf8");
}

async function fileRevocationCase(size: number): Promise<Operation> {
  const path = join(TMP_DIR, `typescript_revocations_${size}.jsonl`);
  writeRevocations(path, size);
  const store = await FileBackedRevocationStore.open(path);
  return () => store.is_revoked("not_revoked");
}

function issuerLookupCase(size: number): Operation {
  const registry = new IssuerRegistry(() => new Date("2035-01-01T00:00:00Z"));
  for (let index = 0; index < size; index += 1) {
    registry.register_issuer(`https://issuer-${index}.example`, "key-1", "HS256", HS_KEY);
  }
  const target = `https://issuer-${size - 1}.example`;
  return () => registry.lookupStatus(target, "key-1");
}

function benchmarkCases(): BenchmarkCase[] {
  const caveats: Array<[string, string]> = [
    ["Caveat: no_irreversible", "no_irreversible"],
    ["Caveat: no_sensitive_export", "no_sensitive_export"],
    ["Caveat: no_external_communication", "no_external_communication"],
    ["Caveat: no_schedule_change", "no_schedule_change"],
    ["Caveat: no_financial", "no_financial"],
    ["Caveat: deny_action", "deny_action:blocked_action"],
    ["Caveat: deny_tag", "deny_tag:blocked_tag"],
    ["Caveat: require_param", "require_param:identity_verified=true"],
    ["Caveat: expires", "expires:2035-01-01T00:00:00Z"],
    ["Caveat: max_actions", "max_actions:50"],
  ];
  const cases: BenchmarkCase[] = [
    { name: "Token issuance: HS256", make: issueHs256, iterations: BENCH_N },
    { name: "Token issuance: EdDSA", make: issueEddsa, iterations: BENCH_N },
    { name: "Signature verify: HS256", make: verifyHs256, iterations: BENCH_N },
    { name: "Signature verify: EdDSA", make: verifyEddsa, iterations: BENCH_N },
  ];
  for (const count of [1, 5, 50]) {
    cases.push({ name: `Plan authorization all-allowed: ${count} action(s)`, make: () => authorizePlanCase(count, false), iterations: BENCH_N });
  }
  for (const count of [1, 5, 50]) {
    cases.push({ name: `Plan authorization one-denial: ${count} action(s)`, make: () => authorizePlanCase(count, true), iterations: BENCH_N });
  }
  for (const [name, caveat] of caveats) {
    cases.push({ name, make: () => caveatCase(caveat), iterations: BENCH_N });
  }
  for (const depth of [1, 5, 20]) {
    cases.push({ name: `Attenuation chain authorization: depth ${depth}`, make: () => attenuationChainCase(depth), iterations: BENCH_N });
  }
  for (const size of [0, 100, 10_000]) {
    cases.push({ name: `Revocation lookup in-memory: ${size} revoked`, make: () => memoryRevocationCase(size), iterations: BENCH_N });
  }
  for (const size of [0, 100, 10_000]) {
    cases.push({ name: `Revocation lookup file-backed: ${size} revoked`, make: () => fileRevocationCase(size), iterations: BENCH_N });
  }
  for (const size of [1, 100, 1_000]) {
    cases.push({ name: `IssuerRegistry lookup: ${size} issuer(s)`, make: () => issuerLookupCase(size), iterations: BENCH_N });
  }
  return cases;
}

function metadata(): Metadata {
  return {
    language: "typescript",
    iterations: BENCH_N,
    warmup_iterations: WARMUP_N,
    platform: `${platform()}-${arch()} ${release()}`,
    processor: cpus()[0]?.model ?? "",
    node: process.version,
    timestamp: new Date().toISOString(),
  };
}

async function main(): Promise<void> {
  mkdirSync(RESULTS_DIR, { recursive: true });
  rmSync(TMP_DIR, { recursive: true, force: true });
  mkdirSync(TMP_DIR, { recursive: true });

  const meta = metadata();
  const results: BenchResult[] = [];
  for (const benchCase of benchmarkCases()) {
    results.push(await measure(benchCase));
  }

  const table = markdownTable(results, meta);
  console.log(table);

  const stamp = new Date().toISOString().replaceAll(/[-:]/g, "").replace(/\.\d{3}Z$/u, "Z");
  const outPath = join(RESULTS_DIR, `typescript_${stamp}.json`);
  writeFileSync(outPath, `${JSON.stringify({ metadata: meta, results }, null, 2)}\n`, "utf8");

  rmSync(TMP_DIR, { recursive: true, force: true });
  console.log(`\nJSON results: ${relative(ROOT, outPath)}`);
}

await main();
