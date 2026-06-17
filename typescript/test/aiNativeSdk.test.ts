/**
 * Tests for the AI-native TypeScript SDK.
 *
 * Exercises success, denial/failure, serialization, and edge cases.
 */

import { describe, it, expect, beforeEach } from "vitest";
import {
  AINativeSDK,
  AgentSDK,
  AgentConfig,
  AgentHandle,
  InstrumentSDK,
  InstrumentConfig,
  InstrumentHandle,
  VerifierSDK,
  VerifierConfig,
  VerifierHandle,
  StoreSDK,
  ProofSDK,
  EventSDK,
  PolicyRequiredError,
  SDKError,
  makeObjectRef,
  parseObjectRef,
  createEnvelope,
  signEnvelope,
  verifyEnvelope,
} from "../src/aiNativeSdk.js";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function createSDK(): AINativeSDK {
  return AINativeSDK.create();
}

// ---------------------------------------------------------------------------
// Object Reference Tests
// ---------------------------------------------------------------------------

describe("makeObjectRef", () => {
  it("creates a valid object reference", () => {
    const ref = makeObjectRef("agent", "test-1");
    expect(ref).toBe("ai://agent/test-1");
  });

  it("throws for unknown kind", () => {
    expect(() => makeObjectRef("unknown", "id")).toThrow(SDKError);
  });

  it("throws for empty id", () => {
    expect(() => makeObjectRef("agent", "")).toThrow(SDKError);
  });

  it("throws for id with invalid characters", () => {
    expect(() => makeObjectRef("agent", "a/b")).toThrow(SDKError);
    expect(() => makeObjectRef("agent", "a?b")).toThrow(SDKError);
    expect(() => makeObjectRef("agent", "a#b")).toThrow(SDKError);
    expect(() => makeObjectRef("agent", "..")).toThrow(SDKError);
  });
});

describe("parseObjectRef", () => {
  it("parses a valid object reference", () => {
    const parsed = parseObjectRef("ai://agent/test-1");
    expect(parsed.kind).toBe("agent");
    expect(parsed.objectId).toBe("test-1");
  });

  it("throws for invalid scheme", () => {
    expect(() => parseObjectRef("http://agent/x")).toThrow(SDKError);
  });

  it("throws for missing kind", () => {
    expect(() => parseObjectRef("ai:///x")).toThrow(SDKError);
  });

  it("throws for unknown kind", () => {
    expect(() => parseObjectRef("ai://unknown/x")).toThrow(SDKError);
  });
});

// ---------------------------------------------------------------------------
// Protocol Envelope Tests
// ---------------------------------------------------------------------------

describe("createEnvelope", () => {
  it("creates a valid envelope", () => {
    const env = createEnvelope(
      "agent_port",
      "ping",
      "ai://agent/alice",
      "ai://agent/bob",
      { data: 42 },
    );
    expect(env.protocol).toBe("agent_port");
    expect(env.messageType).toBe("ping");
    expect(env.body.data).toBe(42);
    expect(env.signature).toBe("");
  });

  it("throws for unknown protocol", () => {
    expect(() =>
      createEnvelope("unknown", "t", "ai://agent/a", "ai://agent/b", {}),
    ).toThrow(SDKError);
  });

  it("throws for invalid sender ref", () => {
    expect(() =>
      createEnvelope("agent_port", "t", "invalid", "ai://agent/b", {}),
    ).toThrow(SDKError);
  });
});

describe("signEnvelope and verifyEnvelope", () => {
  it("signs and verifies an envelope", async () => {
    const env = createEnvelope(
      "agent_port",
      "ping",
      "ai://agent/alice",
      "ai://agent/bob",
      { data: 42 },
    );
    const secret = new TextEncoder().encode("test-secret-32-bytes-long-for-hmac!!");
    const signed = await signEnvelope(env, secret);
    expect(signed.signature).not.toBe("");

    const valid = await verifyEnvelope(signed, secret);
    expect(valid).toBe(true);
  });

  it("fails verification with wrong secret", async () => {
    const env = createEnvelope(
      "agent_port",
      "ping",
      "ai://agent/alice",
      "ai://agent/bob",
      { data: 42 },
    );
    const secret = new TextEncoder().encode("correct-secret");
    const wrongSecret = new TextEncoder().encode("wrong-secret");
    const signed = await signEnvelope(env, secret);
    const valid = await verifyEnvelope(signed, wrongSecret);
    expect(valid).toBe(false);
  });

  it("fails verification for unsigned envelope", async () => {
    const env = createEnvelope(
      "agent_port",
      "ping",
      "ai://agent/alice",
      "ai://agent/bob",
      { data: 42 },
    );
    const secret = new TextEncoder().encode("secret");
    const valid = await verifyEnvelope(env, secret);
    expect(valid).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Agent SDK Tests
// ---------------------------------------------------------------------------

describe("AgentSDK", () => {
  let sdk: AINativeSDK;

  beforeEach(() => {
    sdk = createSDK();
  });

  it("creates an agent with policy", () => {
    const config: AgentConfig = { agentId: "test-agent-1", displayName: "Test" };
    const handle = sdk.agents.createAgent(config, "admin");
    expect(handle.agentId).toBe("test-agent-1");
    expect(handle).toBeInstanceOf(AgentHandle);
  });

  it("throws PolicyRequiredError when creating agent without policy", () => {
    const config: AgentConfig = { agentId: "test-agent-2" };
    expect(() => sdk.agents.createAgent(config, null)).toThrow(PolicyRequiredError);
  });

  it("sends and receives messages", () => {
    const alice = sdk.agents.createAgent({ agentId: "alice" }, "admin");
    const bob = sdk.agents.createAgent({ agentId: "bob" }, "admin");

    const envelope = alice.sendMessage("bob", "greeting", { text: "hello" }, "allowed");
    expect(envelope.senderId).toBe("alice");
    expect(envelope.recipientId).toBe("bob");
    expect(envelope.payload.text).toBe("hello");

    const messages = bob.receiveMessages("allowed");
    expect(messages.length).toBe(1);
    expect(messages[0]!.payload.text).toBe("hello");
  });

  it("throws PolicyRequiredError on sendMessage without policy", () => {
    const alice = sdk.agents.createAgent({ agentId: "alice" }, "admin");
    expect(() =>
      alice.sendMessage("bob", "test", {}, null),
    ).toThrow(PolicyRequiredError);
  });

  it("throws PolicyRequiredError on receiveMessages without policy", () => {
    const alice = sdk.agents.createAgent({ agentId: "alice" }, "admin");
    expect(() => alice.receiveMessages(null)).toThrow(PolicyRequiredError);
  });

  it("sends protocol envelopes", async () => {
    const alice = sdk.agents.createAgent({ agentId: "alice" }, "admin");
    const secret = new TextEncoder().encode("test-secret-32-bytes-long-for-hmac!!");

    const env = await alice.sendProtocolEnvelope(
      "ai://agent/bob",
      "agent_port",
      "ping",
      { data: 42 },
      secret,
      undefined,
      "allowed",
    );
    expect(env.protocol).toBe("agent_port");
    expect(env.body.data).toBe(42);
    const valid = await verifyEnvelope(env, secret);
    expect(valid).toBe(true);
  });

  it("throws PolicyRequiredError on sendProtocolEnvelope without policy", async () => {
    const alice = sdk.agents.createAgent({ agentId: "alice" }, "admin");
    await expect(
      alice.sendProtocolEnvelope(
        "ai://agent/bob",
        "agent_port",
        "ping",
        {},
        new TextEncoder().encode("secret"),
        undefined,
        null,
      ),
    ).rejects.toThrow(PolicyRequiredError);
  });

  it("serializes and deserializes agent handle", () => {
    const handle = sdk.agents.createAgent({ agentId: "serial-agent" }, "admin");
    const data = handle.toDict();
    const restored = AgentHandle.fromDict(data, (sdk.agents as any).transport, (sdk.agents as any).agents.get("serial-agent").secret);
    expect(restored.agentId).toBe("serial-agent");
  });

  it("serializes and deserializes AgentSDK", () => {
    const data = sdk.agents.toDict();
    const restored = AgentSDK.fromDict(data);
    expect(restored).toBeInstanceOf(AgentSDK);
  });
});

// ---------------------------------------------------------------------------
// Instrument SDK Tests
// ---------------------------------------------------------------------------

describe("InstrumentSDK", () => {
  let sdk: AINativeSDK;

  beforeEach(() => {
    sdk = createSDK();
  });

  it("registers an instrument with policy", () => {
    const config: InstrumentConfig = {
      name: "test-instrument",
      verifier: "test_verifier",
    };
    const handle = sdk.instruments.registerInstrument(config, "admin");
    expect(handle.instrumentId).not.toBe("");
    const manifest = handle.getManifest();
    expect(manifest.name).toBe("test-instrument");
    expect(manifest.verifier).toBe("test_verifier");
  });

  it("throws PolicyRequiredError when registering without policy", () => {
    const config: InstrumentConfig = { name: "no-policy" };
    expect(() => sdk.instruments.registerInstrument(config, null)).toThrow(PolicyRequiredError);
  });

  it("records a run", () => {
    const config: InstrumentConfig = { name: "run-test", verifier: "v1" };
    const handle = sdk.instruments.registerInstrument(config, "admin");
    const run = handle.recordRun('{"x":1}', '{"y":2}', true, 0.5, "allowed");
    expect(run.passed).toBe(true);
    expect(run.cost).toBe(0.5);
    expect(run.instrumentId).toBe(handle.instrumentId);
  });

  it("throws PolicyRequiredError on recordRun without policy", () => {
    const config: InstrumentConfig = { name: "run-fail", verifier: "v1" };
    const handle = sdk.instruments.registerInstrument(config, "admin");
    expect(() => handle.recordRun("{}", "{}", true, 0, null)).toThrow(PolicyRequiredError);
  });

  it("returns empty runs for new instrument", () => {
    const config: InstrumentConfig = { name: "no-runs", verifier: "v1" };
    const handle = sdk.instruments.registerInstrument(config, "admin");
    expect(handle.getRuns()).toEqual([]);
  });

  it("lists instruments", () => {
    sdk.instruments.registerInstrument({ name: "a", verifier: "v1" }, "admin");
    sdk.instruments.registerInstrument({ name: "b", verifier: "v2" }, "admin");
    expect(sdk.instruments.listInstruments().length).toBe(2);
  });

  it("serializes and deserializes instrument handle", () => {
    const config: InstrumentConfig = { name: "serial-instr", verifier: "v1" };
    const handle = sdk.instruments.registerInstrument(config, "admin");
    const data = handle.toDict();
    const restored = InstrumentHandle.fromDict(data, (sdk.instruments as any).registry);
    expect(restored.instrumentId).toBe(handle.instrumentId);
  });

  it("serializes and deserializes InstrumentSDK", () => {
    const data = sdk.instruments.toDict();
    const restored = InstrumentSDK.fromDict(data);
    expect(restored).toBeInstanceOf(InstrumentSDK);
  });
});

// ---------------------------------------------------------------------------
// Verifier SDK Tests
// ---------------------------------------------------------------------------

describe("VerifierSDK", () => {
  let sdk: AINativeSDK;

  beforeEach(() => {
    sdk = createSDK();
  });

  it("registers a verifier with policy", () => {
    const config: VerifierConfig = {
      name: "test-verifier",
      verifierType: "static_check",
      checkData: "ok",
    };
    const handle = sdk.verifiers.registerVerifier(config, "admin");
    expect(handle.verifierId).not.toBe("");
  });

  it("throws PolicyRequiredError when registering without policy", () => {
    const config: VerifierConfig = { name: "no-policy" };
    expect(() => sdk.verifiers.registerVerifier(config, null)).toThrow(PolicyRequiredError);
  });

  it("runs a passing verifier", () => {
    const config: VerifierConfig = {
      name: "pass-verifier",
      verifierType: "static_check",
      checkData: "truthy",
    };
    const handle = sdk.verifiers.registerVerifier(config, "admin");
    const run = handle.run(undefined, undefined, "allowed");
    expect(run.passed).toBe(true);
    expect(run.returncode).toBe(0);
  });

  it("runs a failing verifier", () => {
    const config: VerifierConfig = {
      name: "fail-verifier",
      verifierType: "static_check",
      checkData: "",
    };
    const handle = sdk.verifiers.registerVerifier(config, "admin");
    const run = handle.run(undefined, undefined, "allowed");
    expect(run.passed).toBe(false);
    expect(run.returncode).toBe(1);
  });

  it("throws PolicyRequiredError on run without policy", () => {
    const config: VerifierConfig = {
      name: "fail-verifier",
      verifierType: "static_check",
      checkData: "ok",
    };
    const handle = sdk.verifiers.registerVerifier(config, "admin");
    expect(() => handle.run(undefined, undefined, null)).toThrow(PolicyRequiredError);
  });

  it("returns empty run history for new verifier", () => {
    const config: VerifierConfig = {
      name: "no-runs",
      verifierType: "static_check",
      checkData: "ok",
    };
    const handle = sdk.verifiers.registerVerifier(config, "admin");
    expect(handle.getRunHistory()).toEqual([]);
  });

  it("lists verifiers", () => {
    sdk.verifiers.registerVerifier({ name: "a", verifierType: "static_check", checkData: "x" }, "admin");
    sdk.verifiers.registerVerifier({ name: "b", verifierType: "static_check", checkData: "y" }, "admin");
    expect(sdk.verifiers.listVerifiers().length).toBe(2);
  });

  it("serializes and deserializes verifier handle", () => {
    const config: VerifierConfig = {
      name: "serial-ver",
      verifierType: "static_check",
      checkData: "ok",
    };
    const handle = sdk.verifiers.registerVerifier(config, "admin");
    const data = handle.toDict();
    const restored = VerifierHandle.fromDict(data, (sdk.verifiers as any).mesh);
    expect(restored.verifierId).toBe(handle.verifierId);
  });

  it("serializes and deserializes VerifierSDK", () => {
    const data = sdk.verifiers.toDict();
    const restored = VerifierSDK.fromDict(data);
    expect(restored).toBeInstanceOf(VerifierSDK);
  });
});

// ---------------------------------------------------------------------------
// Store SDK Tests
// ---------------------------------------------------------------------------

describe("StoreSDK", () => {
  it("puts and gets an entry", () => {
    const store = new StoreSDK();
    const entry = store.put("key1", { value: 42 }, "admin");
    expect(entry.key).toBe("key1");
    expect(entry.value.value).toBe(42);

    const retrieved = store.get("key1");
    expect(retrieved).not.toBeUndefined();
    expect(retrieved!.value.value).toBe(42);
  });

  it("throws PolicyRequiredError on put without policy", () => {
    const store = new StoreSDK();
    expect(() => store.put("key", { v: 1 }, null)).toThrow(PolicyRequiredError);
  });

  it("deletes an existing entry", () => {
    const store = new StoreSDK();
    store.put("key1", { v: 1 }, "admin");
    expect(store.delete("key1", "admin")).toBe(true);
    expect(store.get("key1")).toBeUndefined();
  });

  it("throws PolicyRequiredError on delete without policy", () => {
    const store = new StoreSDK();
    expect(() => store.delete("key", null)).toThrow(PolicyRequiredError);
  });

  it("returns false when deleting non-existent key", () => {
    const store = new StoreSDK();
    expect(store.delete("nonexistent", "admin")).toBe(false);
  });

  it("lists keys", () => {
    const store = new StoreSDK();
    store.put("a", { v: 1 }, "admin");
    store.put("b", { v: 2 }, "admin");
    const keys = store.listKeys();
    expect(keys.sort()).toEqual(["a", "b"]);
  });

  it("serializes and deserializes", () => {
    const store = new StoreSDK();
    store.put("k1", { x: 1 }, "admin");
    store.put("k2", { y: 2 }, "admin");
    const data = store.toDict();
    const restored = StoreSDK.fromDict(data);
    expect(restored.get("k1")).not.toBeUndefined();
    expect(restored.get("k1")!.value.x).toBe(1);
    expect(restored.get("k2")!.value.y).toBe(2);
  });
});

// ---------------------------------------------------------------------------
// Proof SDK Tests
// ---------------------------------------------------------------------------

describe("ProofSDK", () => {
  it("creates a proof with policy", () => {
    const proofSdk = new ProofSDK();
    const proof = proofSdk.createProof("test claim", "commit", undefined, "admin");
    expect(proof.claim).toBe("test claim");
    expect(proof.state).toBe("pending");
    expect(proof.proofId).not.toBe("");
  });

  it("throws PolicyRequiredError when creating without policy", () => {
    const proofSdk = new ProofSDK();
    expect(() => proofSdk.createProof("test", undefined, undefined, null)).toThrow(PolicyRequiredError);
  });

  it("returns undefined for non-existent proof", () => {
    const proofSdk = new ProofSDK();
    expect(proofSdk.getProof("nonexistent")).toBeUndefined();
  });

  it("lists proofs", () => {
    const proofSdk = new ProofSDK();
    proofSdk.createProof("a", undefined, undefined, "admin");
    proofSdk.createProof("b", undefined, undefined, "admin");
    expect(proofSdk.listProofs().length).toBe(2);
  });

  it("serializes and deserializes", () => {
    const proofSdk = new ProofSDK();
    const p1 = proofSdk.createProof("c1", undefined, undefined, "admin");
    const p2 = proofSdk.createProof("c2", undefined, undefined, "admin");
    const data = proofSdk.toDict();
    const restored = ProofSDK.fromDict(data);
    expect(restored.listProofs().length).toBe(2);
    expect(restored.getProof(p1.proofId)).not.toBeUndefined();
    expect(restored.getProof(p2.proofId)).not.toBeUndefined();
  });
});

// ---------------------------------------------------------------------------
// Event SDK Tests
// ---------------------------------------------------------------------------

describe("EventSDK", () => {
  it("emits an event with policy", () => {
    const eventSdk = new EventSDK();
    const event = eventSdk.emitEvent(
      "test.event",
      "agent-1",
      "intent-1",
      "ai://capsule/cap-1",
      "ai://capability/cap-1",
      { result: "ok" },
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      "admin",
    );
    expect(event.eventType).toBe("test.event");
    expect(event.actorId).toBe("agent-1");
    expect(event.correlationId).not.toBe("");
  });

  it("throws PolicyRequiredError when emitting without policy", () => {
    const eventSdk = new EventSDK();
    expect(() =>
      eventSdk.emitEvent(
        "test",
        "a",
        "i",
        "ai://capsule/c",
        "ai://capability/c",
        undefined,
        undefined,
        undefined,
        undefined,
        undefined,
        undefined,
        null,
      ),
    ).toThrow(PolicyRequiredError);
  });

  it("returns empty list when no events", () => {
    const eventSdk = new EventSDK();
    expect(eventSdk.listEvents()).toEqual([]);
  });

  it("lists events", () => {
    const eventSdk = new EventSDK();
    eventSdk.emitEvent(
      "e1", "a", "i", "ai://capsule/c1", "ai://capability/c",
      undefined, undefined, undefined, undefined, undefined, undefined, "admin",
    );
    eventSdk.emitEvent(
      "e2", "b", "i", "ai://capsule/c2", "ai://capability/c",
      undefined, undefined, undefined, undefined, undefined, undefined, "admin",
    );
    expect(eventSdk.listEvents().length).toBe(2);
  });

  it("serializes and deserializes", () => {
    const eventSdk = new EventSDK();
    const e1 = eventSdk.emitEvent(
      "test", "a", "i", "ai://capsule/c", "ai://capability/c",
      undefined, undefined, undefined, undefined, undefined, undefined, "admin",
    );
    const data = eventSdk.toDict();
    const restored = EventSDK.fromDict(data);
    expect(restored.listEvents().length).toBe(1);
    expect(restored.listEvents()[0]!.eventId).toBe(e1.eventId);
  });
});

// ---------------------------------------------------------------------------
// Unified SDK Tests
// ---------------------------------------------------------------------------

describe("AINativeSDK", () => {
  it("creates a unified SDK instance", () => {
    const sdk = AINativeSDK.create();
    expect(sdk.agents).toBeInstanceOf(AgentSDK);
    expect(sdk.instruments).toBeInstanceOf(InstrumentSDK);
    expect(sdk.verifiers).toBeInstanceOf(VerifierSDK);
    expect(sdk.stores).toBeInstanceOf(StoreSDK);
    expect(sdk.proofs).toBeInstanceOf(ProofSDK);
    expect(sdk.events).toBeInstanceOf(EventSDK);
  });

  it("serializes and deserializes full state", () => {
    const sdk = AINativeSDK.create();
    // Add some data
    sdk.agents.createAgent({ agentId: "test-agent" }, "admin");
    sdk.instruments.registerInstrument({ name: "test-instr", verifier: "v1" }, "admin");
    sdk.verifiers.registerVerifier({ name: "test-ver", verifierType: "static_check", checkData: "ok" }, "admin");
    sdk.stores.put("k", { v: 1 }, "admin");
    sdk.proofs.createProof("test", undefined, undefined, "admin");
    sdk.events.emitEvent(
      "test", "a", "i", "ai://capsule/c", "ai://capability/c",
      undefined, undefined, undefined, undefined, undefined, undefined, "admin",
    );

    const data = sdk.toDict();
    const restored = AINativeSDK.fromDict(data);
    expect(restored.agents).toBeInstanceOf(AgentSDK);
    expect(restored.instruments).toBeInstanceOf(InstrumentSDK);
    expect(restored.verifiers).toBeInstanceOf(VerifierSDK);
    expect(restored.stores).toBeInstanceOf(StoreSDK);
    expect(restored.proofs).toBeInstanceOf(ProofSDK);
    expect(restored.events).toBeInstanceOf(EventSDK);
    // Verify data survived roundtrip
    expect(restored.stores.get("k")).not.toBeUndefined();
    expect(restored.stores.get("k")!.value.v).toBe(1);
    expect(restored.proofs.listProofs().length).toBe(1);
    expect(restored.events.listEvents().length).toBe(1);
  });
});
