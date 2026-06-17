import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { randomUUID } from "node:crypto";
import { Action, CapabilityGate } from "./capabilities.js";

export const MEMORY_ADAPTER = "memory";

export interface MemoryFact {
  fact_id: string;
  subject: string;
  predicate: string;
  object_value: unknown;
  valid_from: string;
  valid_to: string | null;
  tx_from: string;
  tx_to: string | null;
  source: string;
  confidence: number;
  tags: string[];
}

export class MemoryPermissionDenied extends Error {}
export class MemoryFactNotFound extends Error {}

type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

export function utcNow(): string {
  return new Date().toISOString();
}

export function serializeFact(fact: MemoryFact): string {
  return canonicalJson(fact as unknown as JsonValue);
}

export function parseFact(text: string): MemoryFact {
  const raw = JSON.parse(text) as Partial<MemoryFact>;
  return factFromRaw(raw);
}

export class BitemporalStore {
  private facts: MemoryFact[] = [];

  constructor(private readonly path: string) {
    mkdirSync(dirname(path), { recursive: true });
    this.load();
  }

  insert(fact: MemoryFact, gate: CapabilityGate, capabilityId: string): MemoryFact {
    this.authorize("memory:write", fact.fact_id, gate, capabilityId);
    const stored: MemoryFact = {
      ...fact,
      fact_id: fact.fact_id || `fact_${randomUUID().replaceAll("-", "").slice(0, 16)}`,
      tx_from: utcNow(),
      tx_to: null,
      source: capabilityId || fact.source || "system",
      tags: [...fact.tags],
    };
    validateFact(stored);
    this.facts.push(stored);
    this.save();
    return cloneFact(stored);
  }

  update(
    factId: string,
    newObjectValue: unknown,
    validFrom: string,
    gate: CapabilityGate,
    capabilityId: string,
  ): MemoryFact {
    this.authorize("memory:update", factId, gate, capabilityId);
    parseIso(validFrom);
    const index = this.currentIndex(factId);
    if (index === -1) throw new MemoryFactNotFound(factId);
    const old = this.facts[index]!;
    if (Date.parse(validFrom) < Date.parse(old.valid_from)) {
      throw new Error("update valid_from cannot precede current valid_from");
    }
    const tx = utcNow();
    this.facts[index] = { ...old, valid_to: validFrom, tx_to: tx };
    const successor: MemoryFact = {
      fact_id: old.fact_id,
      subject: old.subject,
      predicate: old.predicate,
      object_value: newObjectValue,
      valid_from: validFrom,
      valid_to: old.valid_to,
      tx_from: tx,
      tx_to: null,
      source: capabilityId || old.source,
      confidence: old.confidence,
      tags: [...old.tags],
    };
    validateFact(successor);
    this.facts.push(successor);
    this.save();
    return cloneFact(successor);
  }

  delete(factId: string, gate: CapabilityGate, capabilityId: string): MemoryFact {
    this.authorize("memory:delete", factId, gate, capabilityId);
    const index = this.currentIndex(factId);
    if (index === -1) throw new MemoryFactNotFound(factId);
    const old = this.facts[index]!;
    const tx = utcNow();
    const closed = { ...old, valid_to: old.valid_to ?? tx, tx_to: tx };
    this.facts[index] = closed;
    this.save();
    return cloneFact(closed);
  }

  query(options: {
    subject?: string | null;
    predicate?: string | null;
    valid_at?: string | null;
    tx_at?: string | null;
    gate?: CapabilityGate | null;
    capability_id?: string | null;
  } = {}): MemoryFact[] {
    if (options.gate !== undefined && options.gate !== null) {
      this.authorize("memory:read", options.subject ?? options.predicate ?? "facts", options.gate, options.capability_id ?? null);
    }
    const validAt = options.valid_at ?? utcNow();
    const txAt = options.tx_at ?? utcNow();
    parseIso(validAt);
    parseIso(txAt);
    return this.facts
      .filter((fact) => options.subject === undefined || options.subject === null || fact.subject === options.subject)
      .filter((fact) => options.predicate === undefined || options.predicate === null || fact.predicate === options.predicate)
      .filter((fact) => contains(fact.valid_from, fact.valid_to, validAt))
      .filter((fact) => contains(fact.tx_from, fact.tx_to, txAt))
      .sort(compareFacts)
      .map(cloneFact);
  }

  history(factId: string, gate: CapabilityGate, capabilityId: string): MemoryFact[] {
    this.authorize("memory:read", factId, gate, capabilityId);
    return this.facts
      .filter((fact) => fact.fact_id === factId)
      .sort(compareHistory)
      .map(cloneFact);
  }

  allKnownAt(txAt: string, gate: CapabilityGate, capabilityId: string): MemoryFact[] {
    this.authorize("memory:read", "all_known_at", gate, capabilityId);
    parseIso(txAt);
    return this.facts
      .filter((fact) => contains(fact.tx_from, fact.tx_to, txAt))
      .sort(compareFacts)
      .map(cloneFact);
  }

  getCurrent(factId: string, gate: CapabilityGate, capabilityId: string): MemoryFact {
    this.authorize("memory:read", factId, gate, capabilityId);
    const found = this.facts
      .filter((fact) => fact.fact_id === factId && fact.tx_to === null && fact.valid_to === null)
      .sort((left, right) => compareStrings(right.valid_from, left.valid_from) || compareStrings(right.tx_from, left.tx_from))[0];
    if (found === undefined) throw new MemoryFactNotFound(factId);
    return cloneFact(found);
  }

  listFactIds(): string[] {
    return [...new Set(this.facts.map((fact) => fact.fact_id))].sort();
  }

  auditRows(): MemoryFact[] {
    return this.facts.map(cloneFact);
  }

  private currentIndex(factId: string): number {
    let best = -1;
    for (let i = 0; i < this.facts.length; i += 1) {
      const fact = this.facts[i]!;
      if (fact.fact_id !== factId || fact.tx_to !== null) continue;
      if (best === -1 || compareHistory(this.facts[best]!, fact) < 0) best = i;
    }
    return best;
  }

  private authorize(actionKind: string, targetId: string | null, gate: CapabilityGate, capabilityId: string | null): void {
    const action: Action = { kind: actionKind, target_id: targetId, params: {}, capability_id: capabilityId };
    const decision = gate.authorizeAction(action, MEMORY_ADAPTER, null, capabilityId);
    if (!decision.allowed) throw new MemoryPermissionDenied(decision.reason);
  }

  private load(): void {
    let text = "";
    try {
      text = readFileSync(this.path, "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return;
      throw error;
    }
    const raw = JSON.parse(text) as unknown;
    if (!Array.isArray(raw)) throw new Error("bitemporal JSON store must be an array");
    this.facts = raw.map((item) => factFromRaw(item as Partial<MemoryFact>));
  }

  private save(): void {
    const ordered = [...this.facts].sort(compareHistory);
    writeFileSync(this.path, `${JSON.stringify(ordered, null, 2)}\n`, "utf8");
  }
}

function factFromRaw(raw: Partial<MemoryFact>): MemoryFact {
  const tags = Array.isArray(raw.tags) ? raw.tags.map(String) : [];
  const fact: MemoryFact = {
    fact_id: String(raw.fact_id ?? `fact_${randomUUID().replaceAll("-", "").slice(0, 16)}`),
    subject: String(raw.subject),
    predicate: String(raw.predicate),
    object_value: raw.object_value,
    valid_from: String(raw.valid_from),
    valid_to: raw.valid_to === undefined || raw.valid_to === null ? null : String(raw.valid_to),
    tx_from: String(raw.tx_from ?? utcNow()),
    tx_to: raw.tx_to === undefined || raw.tx_to === null ? null : String(raw.tx_to),
    source: String(raw.source ?? "system"),
    confidence: Number(raw.confidence ?? 1.0),
    tags,
  };
  validateFact(fact);
  return fact;
}

function validateFact(fact: MemoryFact): void {
  if (fact.fact_id === "") throw new Error("fact_id is required");
  if (fact.subject === "" || fact.subject === "undefined") throw new Error("subject is required");
  if (fact.predicate === "" || fact.predicate === "undefined") throw new Error("predicate is required");
  checkInterval(fact.valid_from, fact.valid_to, "valid interval");
  checkInterval(fact.tx_from, fact.tx_to, "transaction interval");
  if (fact.confidence < 0 || fact.confidence > 1) throw new Error("confidence must be between 0.0 and 1.0");
}

function checkInterval(start: string, end: string | null, name: string): void {
  const startMillis = parseIso(start);
  if (end !== null && parseIso(end) <= startMillis) throw new Error(`${name} end must be after start`);
}

function parseIso(value: string): number {
  if (!/[zZ]|[+-]\d\d:\d\d$/u.test(value)) throw new Error(`timestamp must include timezone: ${value}`);
  const millis = Date.parse(value);
  if (Number.isNaN(millis)) throw new Error(`timestamp must be ISO-8601: ${value}`);
  return millis;
}

function contains(start: string, end: string | null, point: string): boolean {
  const value = parseIso(point);
  return parseIso(start) <= value && (end === null || parseIso(end) > value);
}

function cloneFact(fact: MemoryFact): MemoryFact {
  return JSON.parse(JSON.stringify(fact)) as MemoryFact;
}

function compareFacts(left: MemoryFact, right: MemoryFact): number {
  return (
    compareStrings(left.subject, right.subject) ||
    compareStrings(left.predicate, right.predicate) ||
    compareStrings(left.valid_from, right.valid_from) ||
    compareStrings(left.tx_from, right.tx_from) ||
    compareStrings(left.fact_id, right.fact_id)
  );
}

function compareHistory(left: MemoryFact, right: MemoryFact): number {
  return compareStrings(left.tx_from, right.tx_from) || compareStrings(left.valid_from, right.valid_from) || compareStrings(left.fact_id, right.fact_id);
}

function compareStrings(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0;
}

function pyEscapeCodePoint(codePoint: number): string {
  if (codePoint <= 0xffff) return `\\u${codePoint.toString(16).padStart(4, "0")}`;
  const shifted = codePoint - 0x10000;
  return `${pyEscapeCodePoint(0xd800 + (shifted >> 10))}${pyEscapeCodePoint(0xdc00 + (shifted & 0x3ff))}`;
}

function jsonString(value: string): string {
  return JSON.stringify(value).replace(/[^\x00-\x7f]/gu, (char) => pyEscapeCodePoint(char.codePointAt(0)!));
}

function canonicalJson(value: JsonValue): string {
  if (value === null) return "null";
  if (typeof value === "string") return jsonString(value);
  if (typeof value === "number") return JSON.stringify(value);
  if (typeof value === "boolean") return value ? "true" : "false";
  if (Array.isArray(value)) return `[${value.map((item) => canonicalJson(item)).join(",")}]`;
  const entries = Object.entries(value).sort(([left], [right]) => compareStrings(left, right));
  return `{${entries.map(([key, entry]) => `${jsonString(key)}:${canonicalJson(entry)}`).join(",")}}`;
}
