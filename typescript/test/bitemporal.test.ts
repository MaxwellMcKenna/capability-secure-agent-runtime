import { describe, expect, test } from "vitest";
import { mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { BitemporalStore, MemoryFact, MemoryFactNotFound, MemoryPermissionDenied, parseFact, serializeFact } from "../src/bitemporal.js";
import { CapabilityGate } from "../src/capabilities.js";
import { VectorIndex, toyEmbed } from "../src/memoryVector.js";

function gate(): CapabilityGate {
  return new CapabilityGate(Buffer.from("memory-test-key-32-bytes-long!!!"));
}

function cap(capabilityGate: CapabilityGate, ...actions: string[]): string {
  return capabilityGate.issue({
    subject: "agent:test",
    adapter: "memory",
    allowed_actions: actions,
    granted_capabilities: actions,
  }).token_id;
}

function fact(options: Partial<MemoryFact> = {}): MemoryFact {
  return {
    fact_id: "fact_alice_work",
    subject: "alice",
    predicate: "works_at",
    object_value: "Acme",
    valid_from: "2024-01-01T00:00:00Z",
    valid_to: null,
    tx_from: "1970-01-01T00:00:00Z",
    tx_to: null,
    source: "system",
    confidence: 0.8,
    tags: ["test"],
    ...options,
  };
}

async function withTempDir<T>(fn: (dir: string) => Promise<T> | T): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), "bitemporal-"));
  try {
    return await fn(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

async function tick(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 3));
}

describe("BitemporalStore", () => {
  test("insert query round trips", async () => {
    await withTempDir((dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      const inserted = store.insert(fact({ object_value: { company: "Acme" } }), capabilityGate, cap(capabilityGate, "memory:write"));
      const rows = store.query({ subject: "alice", predicate: "works_at", valid_at: "2024-06-01T00:00:00Z", gate: capabilityGate, capability_id: cap(capabilityGate, "memory:read") });
      expect(rows).toEqual([inserted]);
      expect(rows[0]!.source).toMatch(/^cap_/u);
    });
  });

  test("valid as-of returns old then new employer", async () => {
    await withTempDir((dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      const write = cap(capabilityGate, "memory:write");
      const read = cap(capabilityGate, "memory:read");
      store.insert(fact({ fact_id: "f1", object_value: "Acme", valid_to: "2026-01-01T00:00:00Z" }), capabilityGate, write);
      store.insert(fact({ fact_id: "f2", object_value: "Beta", valid_from: "2026-01-01T00:00:00Z" }), capabilityGate, write);
      expect(store.query({ subject: "alice", predicate: "works_at", valid_at: "2025-06-01T00:00:00Z", gate: capabilityGate, capability_id: read })[0]!.object_value).toBe("Acme");
      expect(store.query({ subject: "alice", predicate: "works_at", valid_at: "2026-04-01T00:00:00Z", gate: capabilityGate, capability_id: read })[0]!.object_value).toBe("Beta");
    });
  });

  test("valid intervals are half-open", async () => {
    await withTempDir((dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      const write = cap(capabilityGate, "memory:write");
      const read = cap(capabilityGate, "memory:read");
      store.insert(fact({ valid_to: "2025-01-01T00:00:00Z" }), capabilityGate, write);
      expect(store.query({ valid_at: "2024-12-31T23:59:59Z", gate: capabilityGate, capability_id: read })).toHaveLength(1);
      expect(store.query({ valid_at: "2025-01-01T00:00:00Z", gate: capabilityGate, capability_id: read })).toHaveLength(0);
    });
  });

  test("transaction as-of before insert is empty", async () => {
    await withTempDir((dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      store.insert(fact(), capabilityGate, cap(capabilityGate, "memory:write"));
      expect(store.query({ tx_at: "1970-01-01T00:00:00Z", gate: capabilityGate, capability_id: cap(capabilityGate, "memory:read") })).toEqual([]);
    });
  });

  test("update closes old valid and transaction ranges", async () => {
    await withTempDir(async (dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      const write = cap(capabilityGate, "memory:write");
      const read = cap(capabilityGate, "memory:read");
      const update = cap(capabilityGate, "memory:update");
      const inserted = store.insert(fact(), capabilityGate, write);
      await tick();
      const successor = store.update(inserted.fact_id, "Beta", "2025-01-01T00:00:00Z", capabilityGate, update);
      const history = store.history(inserted.fact_id, capabilityGate, read);
      expect(history).toHaveLength(2);
      expect(history[0]!.valid_to).toBe("2025-01-01T00:00:00Z");
      expect(history[0]!.tx_to).toBe(successor.tx_from);
      expect(history[1]!.object_value).toBe("Beta");
    });
  });

  test("bitemporal valid and tx as-of after update", async () => {
    await withTempDir(async (dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      const inserted = store.insert(fact(), capabilityGate, cap(capabilityGate, "memory:write"));
      await tick();
      const successor = store.update(inserted.fact_id, "Beta", "2025-01-01T00:00:00Z", capabilityGate, cap(capabilityGate, "memory:update"));
      expect(store.query({ valid_at: "2024-06-01T00:00:00Z", tx_at: successor.tx_from, gate: capabilityGate, capability_id: cap(capabilityGate, "memory:read") })).toHaveLength(0);
      expect(store.query({ valid_at: "2025-06-01T00:00:00Z", tx_at: successor.tx_from, gate: capabilityGate, capability_id: cap(capabilityGate, "memory:read") })[0]!.object_value).toBe("Beta");
    });
  });

  test("delete closes ranges without removing history", async () => {
    await withTempDir(async (dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      const inserted = store.insert(fact(), capabilityGate, cap(capabilityGate, "memory:write"));
      await tick();
      const closed = store.delete(inserted.fact_id, capabilityGate, cap(capabilityGate, "memory:delete"));
      expect(closed.valid_to).not.toBeNull();
      expect(store.history(inserted.fact_id, capabilityGate, cap(capabilityGate, "memory:read"))).toHaveLength(1);
      expect(store.query({ gate: capabilityGate, capability_id: cap(capabilityGate, "memory:read") })).toHaveLength(0);
    });
  });

  test("allKnownAt returns transaction snapshot", async () => {
    await withTempDir(async (dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      const write = cap(capabilityGate, "memory:write");
      const first = store.insert(fact({ fact_id: "f1" }), capabilityGate, write);
      await tick();
      store.insert(fact({ fact_id: "f2" }), capabilityGate, write);
      expect(store.allKnownAt(first.tx_from, capabilityGate, cap(capabilityGate, "memory:read")).map((row) => row.fact_id)).toEqual(["f1"]);
    });
  });

  test("write read update and delete capabilities are enforced", async () => {
    await withTempDir((dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      expect(() => store.insert(fact(), capabilityGate, cap(capabilityGate, "memory:read"))).toThrow(MemoryPermissionDenied);
      const inserted = store.insert(fact(), capabilityGate, cap(capabilityGate, "memory:write"));
      expect(() => store.query({ gate: capabilityGate, capability_id: cap(capabilityGate, "memory:write") })).toThrow(MemoryPermissionDenied);
      expect(() => store.update(inserted.fact_id, "Beta", "2025-01-01T00:00:00Z", capabilityGate, cap(capabilityGate, "memory:read"))).toThrow(MemoryPermissionDenied);
      expect(() => store.delete(inserted.fact_id, capabilityGate, cap(capabilityGate, "memory:read"))).toThrow(MemoryPermissionDenied);
    });
  });

  test("missing update raises", async () => {
    await withTempDir((dir) => {
      const capabilityGate = gate();
      const store = new BitemporalStore(join(dir, "memory.json"));
      expect(() => store.update("missing", "x", "2025-01-01T00:00:00Z", capabilityGate, cap(capabilityGate, "memory:update"))).toThrow(MemoryFactNotFound);
    });
  });

  test("revoked capability is denied", async () => {
    await withTempDir((dir) => {
      const capabilityGate = gate();
      const write = cap(capabilityGate, "memory:write");
      capabilityGate.revoke(write, "test");
      const store = new BitemporalStore(join(dir, "memory.json"));
      expect(() => store.insert(fact(), capabilityGate, write)).toThrow(MemoryPermissionDenied);
    });
  });

  test("canonical fact JSON matches Python fixture string", () => {
    const payload = fact({ object_value: { b: 2, a: [1, true] } });
    const expected = '{"confidence":0.8,"fact_id":"fact_alice_work","object_value":{"a":[1,true],"b":2},"predicate":"works_at","source":"system","subject":"alice","tags":["test"],"tx_from":"1970-01-01T00:00:00Z","tx_to":null,"valid_from":"2024-01-01T00:00:00Z","valid_to":null}';
    expect(serializeFact(payload)).toBe(expected);
    expect(parseFact(expected)).toEqual(payload);
  });
});

describe("VectorIndex", () => {
  test("add search and persist", async () => {
    await withTempDir((dir) => {
      const index = new VectorIndex(join(dir, "vectors.json"));
      index.add("f1", [1, 0]);
      index.add("f2", [0, 1]);
      expect(index.search([1, 0], 1)).toEqual([["f1", 1]]);
      expect(new VectorIndex(join(dir, "vectors.json")).get("f2")).toEqual([0, 1]);
    });
  });

  test("vector search capability is enforced", async () => {
    await withTempDir((dir) => {
      const capabilityGate = gate();
      const index = new VectorIndex(join(dir, "vectors.json"));
      index.add("f1", toyEmbed("alice works acme"));
      expect(() => index.search(toyEmbed("alice"), 10, { gate: capabilityGate, capability_id: cap(capabilityGate, "memory:read") })).toThrow(MemoryPermissionDenied);
      expect(index.search(toyEmbed("alice"), 1, { gate: capabilityGate, capability_id: cap(capabilityGate, "memory:vector_search") })).toHaveLength(1);
    });
  });

  test("toy embed is deterministic", () => {
    expect(toyEmbed("Alice Works")).toEqual(toyEmbed("Alice Works"));
    expect(toyEmbed("Alice Works", 8)).toHaveLength(8);
  });
});
