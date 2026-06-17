import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { Action, CapabilityGate } from "./capabilities.js";
import { MEMORY_ADAPTER, MemoryPermissionDenied } from "./bitemporal.js";

export class VectorIndex {
  private vectors = new Map<string, number[]>();

  constructor(private readonly path: string) {
    mkdirSync(dirname(path), { recursive: true });
    this.load();
  }

  add(factId: string, embedding: number[]): void {
    if (factId === "") throw new Error("fact_id is required");
    const vector = cleanVector(embedding);
    if (vector.length === 0) throw new Error("embedding must contain at least one finite number");
    this.vectors.set(factId, vector);
    this.save();
  }

  search(
    query: number[],
    k = 10,
    options: { gate?: CapabilityGate | null; capability_id?: string | null } = {},
  ): [string, number][] {
    if (options.gate !== undefined && options.gate !== null) {
      authorizeVectorSearch(options.gate, options.capability_id ?? null);
    }
    if (k < 0) throw new Error("k must be non-negative");
    const q = cleanVector(query);
    if (q.length === 0 || k === 0) return [];
    return [...this.vectors.entries()]
      .filter(([, vector]) => vector.length === q.length)
      .map(([factId, vector]) => [factId, cosine(q, vector)] as [string, number])
      .sort((left, right) => right[1] - left[1] || (left[0] < right[0] ? -1 : left[0] > right[0] ? 1 : 0))
      .slice(0, k);
  }

  get(factId: string): number[] | null {
    const found = this.vectors.get(factId);
    return found === undefined ? null : [...found];
  }

  ids(): string[] {
    return [...this.vectors.keys()].sort();
  }

  private load(): void {
    let text = "";
    try {
      text = readFileSync(this.path, "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
      throw error;
    }
    const raw = JSON.parse(text) as Record<string, unknown>;
    for (const [factId, vector] of Object.entries(raw)) {
      if (!Array.isArray(vector)) throw new Error(`vector for ${factId} must be a list`);
      this.vectors.set(factId, cleanVector(vector.map(Number)));
    }
  }

  private save(): void {
    const raw = Object.fromEntries([...this.vectors.entries()].sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0)));
    writeFileSync(this.path, `${JSON.stringify(raw)}\n`, "utf8");
  }
}

export function toyEmbed(text: string, dimensions = 16): number[] {
  if (dimensions <= 0) throw new Error("dimensions must be positive");
  const buckets = Array.from({ length: dimensions }, () => 0);
  const words = text.toLowerCase().split(/\s+/u).filter(Boolean);
  for (const word of words.length === 0 ? [text.toLowerCase()] : words) {
    const digest = createHash("sha256").update(word, "utf8").digest();
    for (let i = 0; i < dimensions; i += 1) {
      buckets[i] = buckets[i]! + (digest[i]! / 255) - 0.5;
    }
  }
  const norm = Math.sqrt(buckets.reduce((total, value) => total + value * value, 0));
  return norm === 0 ? buckets : buckets.map((value) => value / norm);
}

function cleanVector(values: Iterable<number>): number[] {
  const out = [...values].map(Number);
  if (out.some((value) => !Number.isFinite(value))) throw new Error("embedding values must be finite");
  return out;
}

function cosine(left: number[], right: number[]): number {
  const leftNorm = Math.sqrt(left.reduce((total, value) => total + value * value, 0));
  const rightNorm = Math.sqrt(right.reduce((total, value) => total + value * value, 0));
  if (leftNorm === 0 || rightNorm === 0) return 0;
  return left.reduce((total, value, index) => total + value * right[index]!, 0) / (leftNorm * rightNorm);
}

function authorizeVectorSearch(gate: CapabilityGate, capabilityId: string | null): void {
  const action: Action = {
    kind: "memory:vector_search",
    target_id: "memory/vector",
    params: {},
    capability_id: capabilityId,
  };
  const decision = gate.authorizeAction(action, MEMORY_ADAPTER, null, capabilityId);
  if (!decision.allowed) throw new MemoryPermissionDenied(decision.reason);
}
