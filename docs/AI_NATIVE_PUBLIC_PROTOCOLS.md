# AI-Native Public Protocol Specifications

**Version:** 1.0.0  
**Status:** Draft  
**Last Updated:** 2025-01-01  

This document defines the public protocol specifications for the AI-native substrate. These protocols enable third-party interoperability without requiring private implementation knowledge. Each protocol is versioned, has explicit state transitions, and requires explicit policy/capability/proof inputs where authority, money, side effects, memory, or cross-peer communication appear.

---

## Table of Contents

1. [Intent Protocol](#1-intent-protocol)
2. [Capsule Protocol](#2-capsule-protocol)
3. [Capability Protocol](#3-capability-protocol)
4. [Agent Port Protocol](#4-agent-port-protocol)
5. [Proof Protocol](#5-proof-protocol)
6. [Contract Protocol](#6-contract-protocol)
7. [Mesh Protocol](#7-mesh-protocol)
8. [Memory Protocol](#8-memory-protocol)
9. [Economy Protocol](#9-economy-protocol)

---

## 1. Intent Protocol

### Purpose
A durable goal actor that replaces the "app/process" mental model. An IntentCell represents a long-lived goal that an agent is working toward.

### Schema Version
`1.0.0`

### Object Reference Format
`ai://intent/<intent_id>`

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `intent_id` | string | yes | Unique identifier |
| `owner` | string | yes | Principal that owns this intent |
| `goal` | string | yes | Description of the goal |
| `state` | string | yes | Current state (see state machine below) |
| `priority` | number | yes | Priority value (-100 to 100) |
| `constraints` | list | yes | List of constraint references |
| `capsule_refs` | list | yes | References to associated capsules |
| `delegated_to` | string or null | no | Agent ID if delegated |

### State Machine

```
                    +-----------+
                    |  active   |
                    +-----+-----+
                          |
              +-----------+-----------+
              |           |           |
              v           v           v
         +-------+   +-------+   +---------+
         |paused |   |completed|  | failed  |
         +-------+   +-------+   +---------+
              |                     |
              +----------+----------+
                         |
                         v
                    +---------+
                    | revoked |
                    +---------+
```

**Valid transitions:**
- `active` → `paused`, `completed`, `failed`, `revoked`
- `paused` → `active`, `revoked`
- `completed` → (terminal)
- `failed` → (terminal)
- `revoked` → (terminal)

### Events
- `intent.created` — Intent created
- `intent.transitioned` — State transition occurred

### Authority Requirements
- Creating an intent requires `intent:create` capability
- Transitioning state requires `intent:transition` capability
- Delegation requires `intent:delegate` capability

---

## 2. Capsule Protocol

### Purpose
A portable unit of work state that replaces the "file/folder" mental model. A StateCapsule is a self-contained unit of context that can be exported, imported, and shared between agents or sessions.

### Schema Version
`1.0.0`

### Object Reference Format
`ai://capsule/<capsule_id>`

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `capsule_id` | string | yes | Unique identifier |
| `owner` | string | yes | Principal that owns this capsule |
| `artifacts` | dict | yes | Key-value store of artifacts |
| `provenance` | list | yes | List of provenance records |
| `constraints` | list | yes | List of constraint references |
| `export_policy` | dict | yes | Policy controlling export/import |

### State Machine

Capsules are not stateful in the same way as intents. They are created, modified, exported, imported, and deleted. The key state transitions are:

```
+----------+     export     +----------+
|  local   | -------------> | exported |
+----------+                +----------+
     |                            |
     | import                     | import
     v                            v
+----------+                +----------+
|  local   |                |  local   |
+----------+                +----------+
```

### Events
- `capsule.created` — Capsule created
- `capsule.artifact_attached` — Artifact added
- `capsule.entity_attached` — Entity added
- `capsule.belief_attached` — Belief added
- `capsule.provenance_added` — Provenance record added

### Authority Requirements
- Creating a capsule requires `capsule:create` capability
- Modifying artifacts requires `capsule:modify` capability
- Exporting requires `capsule:export` capability
- Importing requires `capsule:import` capability

### Conflict Detection
When importing a capsule, the system detects conflicts by comparing `updated_at` timestamps and SHA-256 hashes. Conflicts are recorded in the sync journal.

---

## 3. Capability Protocol

### Purpose
An unforgeable or cryptographically verifiable authority grant. Capabilities are the unit of bounded authority: they name a subject, adapter scope, allowed actions, optional target restrictions, caveats that narrow scope further, and an expiry.

### Schema Version
`1.0.0`

### Object Reference Format
`ai://capability/<capability_id>`

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `capability_id` | string | yes | Unique identifier |
| `issuer` | string | yes | Principal that issued this capability |
| `holder` | string | yes | Principal that holds this capability |
| `target` | string | yes | Target resource or adapter |
| `action` | string | yes | Allowed action kind |
| `caveats` | list | yes | List of caveats narrowing scope |
| `expires_at` | string or null | no | Expiration timestamp |
| `revoked` | bool | yes | Whether the capability is revoked |

### State Machine

```
+---------+     issue     +----------+     revoke     +----------+
| unsigned| ----------->  |  active  | -------------> | revoked  |
+---------+               +----------+                +----------+
                               |
                               | expire
                               v
                          +----------+
                          | expired  |
                          +----------+
```

**Valid transitions:**
- `unsigned` → `active` (via issue)
- `active` → `revoked` (via revoke)
- `active` → `expired` (via time)
- `revoked` → (terminal)
- `expired` → (terminal)

### Attenuation
Capabilities can be attenuated (narrowed) to produce child capabilities. Attenuation cannot expand scope:
- `allowed_actions` must be a subset of parent
- `granted_capabilities` must be a subset of parent
- `target_ids` must be a subset of parent
- `caveats` are additive (child inherits parent caveats plus new ones)
- Expiry cannot exceed parent expiry

### Supported Caveats
- `no_irreversible` — Denies irreversible actions
- `no_sensitive_export` — Denies actions with sensitive payloads
- `no_external_communication` — Denies external communication
- `no_schedule_change` — Denies schedule changes
- `no_financial` — Denies financial actions
- `deny_action:<kind>` — Denies a specific action kind
- `deny_tag:<tag>` — Denies actions with a specific tag
- `require_param:<key>=<value>` — Requires a specific parameter
- `expires:<timestamp>` — Caveat-level expiry
- `max_actions:<count>` — Limits total actions
- `target_node:<node_id>` — Restricts to a specific target node

### Signature Algorithms
- `HS256` — HMAC-SHA256 (symmetric)
- `EdDSA` — Ed25519 (asymmetric)

### Authority Requirements
- Issuing requires `capability:issue` capability
- Attenuating requires `capability:attenuate` capability
- Revoking requires `capability:revoke` capability

---

## 4. Agent Port Protocol

### Purpose
Machine-to-machine interface for agent communication. Provides signed message exchange, contract proposals, proof submissions, and state capsule transfers between agents.

### Schema Version
`1.0.0`

### Object Reference Format
`ai://agent/<agent_id>`

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `agent_id` | string | yes | Unique identifier |
| `identity` | dict | yes | Identity information (public key, etc.) |
| `capabilities` | list | yes | List of capability references |
| `instruments` | list | yes | List of instrument references |
| `budget` | dict | yes | Budget constraints |
| `policy_refs` | list | yes | Policy references |
| `reputation` | number | yes | Reputation score |
| `ports` | dict | yes | Communication port configurations |

### Message Envelope Format

```json
{
  "envelope_id": "uuid",
  "protocol": "agent_port",
  "message_type": "contract.proposed",
  "sender_ref": "ai://agent/sender_id",
  "recipient_ref": "ai://agent/recipient_id",
  "body": { ... },
  "object_refs": ["ai://capsule/capsule_id"],
  "nonce": "uuid",
  "created_at": "ISO timestamp",
  "signature": "HMAC-SHA256 hex"
}
```

### Standard Message Types
- `contract.proposed` — Contract proposal
- `contract.accepted` — Contract acceptance
- `proof.submitted` — Proof submission
- `capsule.transferred` — Capsule transfer

### Reliable Delivery
The ReliableAgentPort extends the base AgentPort with:
- **Delivery IDs** — Each message gets a unique delivery ID
- **Acknowledgements** — Recipients send back acknowledgement envelopes
- **Retry** — Senders can retry unacknowledged messages (configurable retry limit)
- **Deduplication** — Prevents processing the same message twice
- **Replay Protection** — Rejects messages with stale timestamps or reused nonces

### Authority Requirements
- Sending messages requires `agent_port:send` capability
- Receiving messages requires `agent_port:receive` capability
- Registering agents requires `agent_port:register` capability

---

## 5. Proof Protocol

### Purpose
Evidence that a claim about work, state, cost, safety, or outcome is true enough for a verifier and policy context.

### Schema Version
`1.0.0`

### Object Reference Format
`ai://proof/<proof_id>`

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `proof_id` | string | yes | Unique identifier |
| `claim` | string | yes | The claim being proven |
| `evidence` | dict | yes | Supporting evidence |
| `verifier` | string | yes | Verifier that evaluated this proof |
| `confidence` | number | yes | Confidence score (0.0 to 1.0) |
| `timestamp` | string | yes | When the proof was created |

### State Machine

```
+---------+     start      +------------+     pass     +--------+
| pending | -------------> | verifying  | -----------> | passed |
+---------+                +------------+              +--------+
     |                          |                           |
     | expire                   | fail                      | revoke
     v                          v                           v
+---------+                +---------+                +---------+
| expired |                | failed  |                | revoked |
+---------+                +---------+                +---------+
     |                          |
     | revoke                   | revoke
     v                          v
+---------+                +---------+
| revoked |                | revoked |
+---------+                +---------+
```

**Valid transitions:**
- `pending` → `verifying`, `expired`, `revoked`
- `verifying` → `passed`, `failed`, `expired`, `revoked`
- `passed` → `revoked`
- `failed` → `revoked`
- `expired` → `revoked`
- `revoked` → (terminal)

### Scope Kinds
- `commit` — Proof for a commit
- `settlement` — Proof for a settlement
- `rollback` — Proof for a rollback
- `human_approval` — Proof of human approval
- `verification` — Proof of verification
- `audit` — Proof for audit

### Authority Requirements
- Creating a proof requires `proof:create` capability
- Verifying a proof requires `proof:verify` capability
- Revoking a proof requires `proof:revoke` capability

---

## 6. Contract Protocol

### Purpose
A state machine for work between principals. Contracts represent agreements between agents with explicit state transitions, proof requirements, and settlement.

### Schema Version
`1.0.0`

### Object Reference Format
`ai://contract/<contract_id>`

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `contract_id` | string | yes | Unique identifier |
| `requester` | string | yes | Principal requesting the work |
| `provider` | string | yes | Principal providing the work |
| `task` | string | yes | Description of the work |
| `price` | dict | yes | Price and currency |
| `deadline` | string | yes | Deadline for completion |
| `state` | string | yes | Current state (see state machine below) |
| `proofs` | list | yes | List of proof references |
| `verifier_refs` | list | yes | Verifier references |

### State Machine

```
+---------+   offer    +---------+   accept    +---------+   start    +---------+
|  draft  | --------> | offered | ----------> | accepted | --------> | running |
+---------+           +---------+             +---------+           +---------+
    |                      |                       |                     |
    | reject               | reject                | reject              | submit_proof
    v                      v                       v                     v
+---------+           +---------+             +---------+           +--------------+
| rejected|           | rejected|             | rejected|           | proof_submitted|
+---------+           +---------+             +---------+           +--------------+
    |                      |                       |                     |
    | revoke               | revoke                | revoke              | verify
    v                      v                       v                     v
+---------+           +---------+             +---------+           +----------+
| revoked |           | revoked |             | revoked |           | verified |
+---------+           +---------+             +---------+           +----------+
                                                                        |
                                                                  +-----+-----+
                                                                  |           |
                                                                  v           v
                                                             +---------+ +---------+
                                                             | settled | |disputed|
                                                             +---------+ +---------+
                                                                          |
                                                                    +-----+-----+
                                                                    |           |
                                                                    v           v
                                                               +---------+ +---------+
                                                               | verified| | failed  |
                                                               +---------+ +---------+
```

**Valid transitions:**
- `draft` → `offered`, `rejected`, `revoked`
- `offered` → `accepted`, `rejected`, `revoked`
- `accepted` → `running`, `rejected`, `revoked`
- `running` → `proof_submitted`, `failed`, `revoked`, `disputed`
- `proof_submitted` → `verified`, `failed`, `revoked`, `disputed`
- `verified` → `settled`, `disputed`
- `settled` → (terminal)
- `rejected` → (terminal)
- `failed` → (terminal)
- `revoked` → (terminal)
- `disputed` → `verified`, `failed`, `revoked`

### Events
- `contract.created` — Contract created
- `contract.offered` — Contract offered
- `contract.accepted` — Contract accepted
- `contract.running` — Work started
- `contract.proof_submitted` — Proof submitted
- `contract.verified` — Proof verified
- `contract.settled` — Contract settled
- `contract.rejected` — Contract rejected
- `contract.failed` — Contract failed
- `contract.revoked` — Contract revoked
- `contract.disputed` — Contract disputed

### Authority Requirements
- Creating a contract requires `contract:create` capability
- Offering requires `contract:offer` capability
- Accepting requires `contract:accept` capability
- Submitting proof requires `contract:submit_proof` capability
- Settling requires `contract:settle` capability
- Disputing requires `contract:dispute` capability

---

## 7. Mesh Protocol

### Purpose
A decision about which agent, instrument, verifier, resource, or peer should handle a request. The mesh protocol enables peer discovery, routing, and capability-based selection.

### Schema Version
`1.0.0`

### Object Reference Format
`ai://route/<route_id>`

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `route_id` | string | yes | Unique identifier |
| `request` | string | yes | Description of the request |
| `target` | string | yes | Selected target |
| `reason` | string | yes | Explanation for the selection |
| `confidence` | number | yes | Confidence in the selection (0.0 to 1.0) |
| `cost_estimate` | dict | yes | Estimated cost |

### Peer Discovery

Peers are represented by signed AgentCards containing:
- `agent_id` — Unique identifier
- `display_name` — Human-readable name
- `endpoint` — Network endpoint
- `capabilities` — List of capabilities
- `public_metadata` — Public metadata
- `created_at` — Timestamp
- `signature` — HMAC-SHA256 signature

### Routing Algorithm

The MeshRouter ranks candidates using:
```
rank_score = reputation_score * 10.0 - listing_price
```

Higher is better. Only reachable peers with matching capability and within price/reputation bounds are considered.

### Authority Requirements
- Publishing a card requires `mesh:publish` capability
- Discovering peers requires `mesh:discover` capability
- Routing requires `mesh:route` capability

---

## 8. Memory Protocol

### Purpose
Durable, queryable, scoped knowledge derived from state, events, outcomes, humans, and prior work. Memory is stored with provenance and confidence scores.

### Schema Version
`1.0.0`

### Object Reference Format
`ai://memory/<memory_id>`

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `memory_id` | string | yes | Unique identifier |
| `scope` | string | yes | Scope of the memory (e.g., "agent", "intent", "global") |
| `content` | dict | yes | Memory content |
| `provenance` | list | yes | Provenance records |
| `confidence` | number | yes | Confidence score (0.0 to 1.0) |
| `timestamp` | string | yes | When the memory was created |

### Memory Types
- **Observations** — Direct observations from events
- **Beliefs** — Inferred knowledge
- **Procedures** — Known procedures
- **Preferences** — Agent preferences
- **Failures** — Recorded failures
- **Outcomes** — Recorded outcomes

### Causal Memory Graph

The CausalMemoryGraph represents memory as a directed graph with:
- **Nodes** — Observations, beliefs, procedures, preferences, failures, outcomes
- **Edges** — Causes, leads_to, supports, contradicts, derived_from, instance_of
- **Provenance** — Every node and edge has provenance metadata

### Authority Requirements
- Writing memory requires `memory:write` capability
- Reading memory requires `memory:read` capability
- Querying memory requires `memory:query` capability

---

## 9. Economy Protocol

### Purpose
Fake-credit economy for AI-native capabilities. Provides escrow accounts, holds, releases, refunds, market listings, bids, and clearing.

### Schema Version
`1.0.0`

### Object Reference Format
`ai://resource/<resource_id>`

### Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `resource_id` | string | yes | Unique identifier |
| `type` | string | yes | Resource type |
| `amount` | number | yes | Amount of resource |
| `unit` | string | yes | Unit of measurement |
| `allocated_to` | string | yes | Principal allocated to |
| `constraints` | list | yes | List of constraint references |

### Escrow State Machine

```
+---------+    hold     +-------+   release    +----------+
|  funds  | ----------> | held  | -----------> | released |
+---------+             +-------+              +----------+
                             |
                             | refund
                             v
                        +----------+
                        | refunded |
                        +----------+
```

**Valid transitions:**
- `funds` → `held` (via hold)
- `held` → `released` (via release)
- `held` → `refunded` (via refund)
- `released` → (terminal)
- `refunded` → (terminal)

### Market Operations
- **Listings** — Agents can list capabilities with prices
- **Bids** — Agents can bid on listings
- **Matching** — Market clearing engine matches bids to listings
- **Settlement** — Escrow holds are released or refunded

### Authority Requirements
- Creating an account requires `economy:create_account` capability
- Holding funds requires `economy:hold` capability
- Releasing funds requires `economy:release` capability
- Refunding requires `economy:refund` capability
- Listing requires `economy:list` capability
- Bidding requires `economy:bid` capability

---

## Protocol Envelope

All protocols use a common envelope format for signed, verifiable messages.

### Envelope Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `envelope_id` | string | yes | Unique identifier |
| `protocol` | string | yes | Protocol name (one of the nine protocols) |
| `message_type` | string | yes | Message type within the protocol |
| `sender_ref` | string | yes | `ai://` reference for sender |
| `recipient_ref` | string | yes | `ai://` reference for recipient |
| `body` | dict | yes | Message payload |
| `object_refs` | list | no | List of `ai://` references |
| `nonce` | string | yes | Unique nonce for replay protection |
| `created_at` | string | yes | ISO timestamp |
| `signature` | string | yes | HMAC-SHA256 hex digest |

### Signing
Signatures are computed over deterministic canonical JSON (sorted keys, no whitespace) of all fields except `signature` itself.

### Valid Protocol Names
- `intent`
- `capsule`
- `capability`
- `agent_port`
- `contract`
- `proof`
- `mesh`
- `instrument`
- `memory`
- `economy`
- `human_control`
- `oldworld_adapter`

---

## Object References

All objects use the canonical `ai://<kind>/<id>` format.

### Valid Kinds
- `principal`
- `intent`
- `capsule`
- `capability`
- `agent`
- `instrument`
- `contract`
- `proof`
- `event`
- `memory`
- `constraint`
- `resource`
- `route`
- `commit`

### Reference Validation
- Scheme must be `ai`
- Kind must be one of the valid kinds
- ID must be non-empty and contain only alphanumeric characters, underscores, dots, and hyphens
- No path traversal (`..`), query strings (`?`), fragments (`#`), or extra path segments

---

## Versioning

All protocols follow semantic versioning (`MAJOR.MINOR.PATCH`):
- **MAJOR** — Incompatible protocol changes
- **MINOR** — Backward-compatible additions
- **PATCH** — Backward-compatible bug fixes

The current schema version is `1.0.0`.

---

## Security Considerations

1. **Capability-based security** — All operations require explicit capability tokens
2. **HMAC signatures** — All messages are signed with HMAC-SHA256
3. **Replay protection** — Nonces and timestamps prevent replay attacks
4. **Deduplication** — Delivery IDs prevent duplicate processing
5. **Revocation** — Capabilities and proofs can be revoked
6. **Attenuation** — Capabilities can only be narrowed, never expanded
7. **Fail-safe defaults** — Unknown caveats result in denial
8. **Audit trail** — All state transitions are recorded as events

---

## Interoperability

Third parties can interoperate with the AI-native substrate by:
1. Implementing the protocol envelope format
2. Using the canonical `ai://` reference format
3. Adhering to the state machine transitions
4. Presenting valid capability tokens for authorized operations
5. Producing proofs with verifiable evidence
6. Following the event recording conventions

No private implementation knowledge is required.
