# AI-Native Protocol Objects

This document describes the canonical schema and protocol foundation for the AI-native computer 1.0 system. It covers all object kinds, reference format, protocol envelopes, bundle format, migrations, event correlation, diff/patch operations, and conformance expectations.

## Canonical Schema Kinds

The system defines the following canonical object kinds, each with a registered schema:

| Kind | Description |
|------|-------------|
| `principal` | An entity that can hold authority |
| `intent` | A durable goal with owner, constraints, budget, priority, state |
| `capsule` | A portable unit of work state |
| `capability` | An unforgeable or cryptographically verifiable authority grant |
| `agent` | An executable reasoning and acting actor with identity, capabilities, memory access, instruments, budget, policy, reputation, and communication ports |
| `instrument` | A reusable executable power with manifest, schemas, required capabilities, cost model, risk model, verifier, provenance, versions, and published affordances |
| `contract` | A state machine for work between principals |
| `proof` | Evidence that a claim about work, state, cost, safety, or outcome is true enough for a verifier and policy context |
| `event` | An append-only causal record of state transitions, authority decisions, tool calls, contract transitions, market events, verifier results, and human approvals |
| `memory` | Durable, queryable, scoped knowledge derived from state, events, outcomes, humans, and prior work |
| `constraint` | A rule over intent, authority, state, execution, network, budget, privacy, irreversibility, or human approval |
| `resource` | Compute, model calls, wall time, money, devices, storage, network access, human attention, data access, and external authority |
| `route` | A decision about which agent, instrument, verifier, resource, or peer should handle a request |
| `commit` | A gated transition from proposed state to accepted state |

## Required Object Fields

Every object kind has a set of required fields. For example, an `intent` object requires:

- `intent_id` (string, non-empty)
- `owner` (string, non-empty)
- `goal` (string, non-empty)
- `state` (string, non-empty)
- `priority` (number)
- `constraints` (list)
- `capsule_refs` (list)

Optional fields include `delegated_to` (string or null).

All canonicalized objects include `schema_version` and `kind` fields automatically.

## Object Refs

Object references use the canonical `ai://` URI scheme:

```
ai://<kind>/<id>
```

Examples:

- `ai://intent/abc-123`
- `ai://capsule/work-state-42`
- `ai://agent/agent-007`
- `ai://contract/contract-99`

The `ObjectRef` dataclass provides a parsed representation with `kind` and `object_id` fields. The `make_object_ref()` function creates a canonical reference string, and `parse_object_ref()` validates and parses a reference.

## Protocol Envelopes

All AI-native communication uses a signed `ProtocolEnvelope` with the following structure:

```json
{
  "envelope_id": "uuid",
  "protocol": "intent",
  "message_type": "request",
  "sender_ref": "ai://agent/sender-1",
  "recipient_ref": "ai://agent/recipient-2",
  "body": { ... },
  "object_refs": ["ai://intent/abc-123"],
  "nonce": "random-nonce",
  "created_at": "2025-01-01T00:00:00.000000Z",
  "signature": "hmac-sha256-hex"
}
```

Valid protocols include: `intent`, `capsule`, `capability`, `agent_port`, `contract`, `proof`, `mesh`, `instrument`, `memory`, `economy`, `human_control`, `oldworld_adapter`.

Envelopes are signed using HMAC-SHA256 over deterministic canonical JSON of all fields except `signature`.

## Bundle Format

An `AINativeBundle` is a portable collection of AI-native objects:

```json
{
  "bundle_id": "uuid",
  "schema_version": "1.0.0",
  "created_at": "2025-01-01T00:00:00.000000Z",
  "objects": {
    "ai://intent/abc-123": { ... },
    "ai://capsule/work-42": { ... }
  },
  "metadata": { "source": "agent-1" }
}
```

Bundles support adding objects with schema validation, serialization to/from JSON, validation reports, and deterministic SHA-256 hashing.

## Migrations

Schema migrations are handled by the `MigrationRunner`. Each migration has a version and an `up()` method that transforms a bundle. The runner applies migrations in order, tracking which versions have been applied. This allows bundles to be upgraded across schema versions without data loss.

## Event Correlation IDs

Events carry a `correlation_id` field that links related events across the system. When an event is created in response to another event, the `correlation_id` is propagated. This enables tracing causal chains across agents, contracts, and instruments.

Example:

```json
{
  "event_id": "evt-456",
  "kind": "contract_state_change",
  "source": "ai://contract/contract-99",
  "timestamp": "2025-01-01T00:00:00.000000Z",
  "data": { "new_state": "active" },
  "causal_parents": ["evt-123"],
  "correlation_id": "corr-789"
}
```

## Diff/Patch Operations

The `PatchOp` type defines atomic operations for modifying objects:

- `add`: Add a new field or element
- `remove`: Remove a field or element
- `replace`: Replace a field value
- `move`: Move a value from one path to another
- `copy`: Copy a value from one path to another
- `test`: Verify a value at a path

Patch operations are applied in order and can be used for incremental updates, conflict resolution, and synchronization.

## Conformance Expectations

All implementations MUST:

1. Use canonical `ai://` references for all object identifiers
2. Validate objects against their registered schema before storage or transmission
3. Sign protocol envelopes with HMAC-SHA256 using a shared secret
4. Support bundle serialization and deserialization
5. Propagate `correlation_id` across related events
6. Apply migrations in order when upgrading schema versions
7. Support diff/patch operations for incremental updates

Implementations SHOULD:

1. Use deterministic canonical JSON for signing and hashing
2. Include `schema_version` and `kind` in all serialized objects
3. Validate references on envelope creation and deserialization
4. Provide validation reports for bundles

Implementations MAY:

1. Extend the schema registry with custom kinds
2. Add additional metadata to bundles
3. Use alternative signing algorithms for non-HMAC use cases

## Object Kind Descriptions

### Intent
A durable goal with owner, constraints, budget, priority, and state. Intents are the primary unit of work in the system, representing what an agent wants to achieve.

### StateCapsule
A portable unit of work state that can be transferred between agents. StateCapsules contain artifacts, provenance information, and export policies.

### Capability
An unforgeable or cryptographically verifiable authority grant. Capabilities define what actions a holder can perform on a target resource.

### Agent
An executable reasoning and acting actor with identity, capabilities, memory access, instruments, budget, policy, reputation, and communication ports.

### Instrument
A reusable executable power with manifest, schemas, required capabilities, cost model, risk model, verifier, provenance, versions, and published affordances.

### Contract
A state machine for work between principals. Contracts define the terms, deadlines, and verification requirements for agent interactions.

### Proof
Evidence that a claim about work, state, cost, safety, or outcome is true enough for a verifier and policy context.

### Event
An append-only causal record of state transitions, authority decisions, tool calls, contract transitions, market events, verifier results, and human approvals.

### Memory
Durable, queryable, scoped knowledge derived from state, events, outcomes, humans, and prior work.

### Constraint
A rule over intent, authority, state, execution, network, budget, privacy, irreversibility, or human approval.

### Resource
Compute, model calls, wall time, money, devices, storage, network access, human attention, data access, and external authority.

### Route
A decision about which agent, instrument, verifier, resource, or peer should handle a request.

### Commit
A gated transition from proposed state to accepted state, verified by constraint evaluation and proof requirements.

### MigrationRunner
The `MigrationRunner` class manages schema migrations. Each migration has a version and an `up()` method that transforms a bundle. The runner applies migrations in order, tracking which versions have been applied. This allows bundles to be upgraded across schema versions without data loss.

### PatchOp
The `PatchOp` type defines atomic operations for modifying objects. Supported operations include `add`, `remove`, `replace`, `move`, `copy`, and `test`. Patch operations are applied in order and can be used for incremental updates, conflict resolution, and synchronization.

### ObjectRef
The `ObjectRef` dataclass provides a parsed representation of an `ai://` reference with `kind` and `object_id` fields. The `make_object_ref()` function creates a canonical reference string, and `parse_object_ref()` validates and parses a reference.

### ProtocolEnvelope
The `ProtocolEnvelope` dataclass represents a signed message wrapper for AI-native communication. It includes fields for envelope ID, protocol, message type, sender/recipient references, body, object references, nonce, timestamp, and signature.

### AINativeBundle
The `AINativeBundle` dataclass represents a portable collection of AI-native objects. It supports adding objects with schema validation, serialization to/from JSON, validation reports, and deterministic SHA-256 hashing.

### correlation_id
The `correlation_id` field links related events across the system. When an event is created in response to another event, the `correlation_id` is propagated. This enables tracing causal chains across agents, contracts, and instruments.
