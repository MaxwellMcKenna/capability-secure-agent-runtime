# AI-Native Ecosystem Guide

**Version:** 1.0.0  
**Wave:** Standards And Ecosystem (DS-141 to DS-150)  
**Question:** Can third parties interoperate without private implementation knowledge?

This guide provides implementer documentation, examples, threat notes, and migration guidance for third parties building on the AI-native substrate. It covers the public protocol specifications, SDK wrappers, reference implementations, conformance testing, and marketplace publishing.

---

## Table of Contents

1. [Overview](#overview)
2. [Core Concepts](#core-concepts)
3. [Public Protocol Specifications](#public-protocol-specifications)
   - [Object References](#object-references)
   - [Protocol Envelopes](#protocol-envelopes)
   - [Event Envelopes](#event-envelopes)
   - [Proof Model](#proof-model)
4. [Python SDK](#python-sdk)
   - [Agent SDK](#agent-sdk)
   - [Instrument SDK](#instrument-sdk)
   - [Verifier SDK](#verifier-sdk)
   - [Store SDK](#store-sdk)
   - [Proof SDK](#proof-sdk)
   - [Event SDK](#event-sdk)
5. [Reference Implementations](#reference-implementations)
   - [Reference Agent](#reference-agent)
   - [Reference Verifier](#reference-verifier)
   - [Reference Instrument Pack](#reference-instrument-pack)
6. [Conformance Testing](#conformance-testing)
7. [Marketplace Publishing](#marketplace-publishing)
8. [Third-Party Simulation](#third-party-simulation)
9. [Threat Notes](#threat-notes)
10. [Migration Guidance](#migration-guidance)
11. [Appendix: State Transition Tables](#appendix-state-transition-tables)

---

## Overview

The AI-native substrate defines a set of public protocol specifications that enable third parties to build interoperable agents, instruments, verifiers, and other components without requiring private implementation knowledge. The ecosystem is built on:

- **Canonical object references** (`ai://<kind>/<id>`) for all primitives
- **Signed protocol envelopes** for authenticated communication
- **Normalized event envelopes** for causal event tracking
- **Proof model** for verifiable claims about work
- **SDK wrappers** for Python and TypeScript (TypeScript coming in a later wave)
- **Reference implementations** that demonstrate compliant behavior
- **Conformance runner** for verifying implementation correctness
- **Marketplace publishing** for distributing artifacts

---

## Core Concepts

### Primitives

The substrate defines 14 canonical object kinds:

| Kind | Description |
|------|-------------|
| `principal` | An entity that can hold authority |
| `intent` | A durable goal with owner, constraints, budget, priority, state |
| `capsule` | A portable unit of work state |
| `capability` | An unforgeable or cryptographically verifiable authority grant |
| `agent` | An executable reasoning and acting actor |
| `instrument` | A reusable executable power with manifest, schemas, required capabilities |
| `contract` | A state machine for work between principals |
| `proof` | Evidence that a claim about work, state, cost, safety, or outcome is true |
| `event` | An append-only causal record of state transitions |
| `memory` | Durable, queryable, scoped knowledge |
| `constraint` | A rule over intent, authority, state, execution, network, budget, privacy |
| `resource` | Compute, model calls, wall time, money, devices, storage, network access |
| `route` | A decision about which agent, instrument, verifier, resource, or peer should handle a request |
| `commit` | A gated transition from proposed state to accepted state |

### Authority and Policy

Where authority, money, side effects, memory, or cross-peer communication appear, explicit policy/capability/proof inputs are required. The SDK enforces this by requiring a `policy` parameter (which can be any non-None value) for all side-effect operations.

---

## Public Protocol Specifications

### Object References

Object references use the format `ai://<kind>/<id>`.

**Valid kinds:** `principal`, `intent`, `capsule`, `capability`, `agent`, `instrument`, `contract`, `proof`, `event`, `memory`, `constraint`, `resource`, `route`, `commit`

**ID constraints:** Must be non-empty and contain only alphanumeric characters, underscores, dots, and hyphens. No path traversal (`..`), query strings (`?`), fragments (`#`), or extra path segments.

**Examples:**
- `ai://agent/alice`
- `ai://capsule/cap-123`
- `ai://intent/my_intent.1`

**API:**
```python
from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    is_object_ref,
    normalize_object_ref,
    ObjectRef,
)

# Create a reference
ref = make_object_ref("agent", "test-1")  # Returns "ai://agent/test-1"

# Parse a reference
parsed = parse_object_ref("ai://agent/test-1")  # Returns ObjectRef(kind='agent', object_id='test-1')

# Check if a string is a valid reference
is_object_ref("ai://agent/test-1")  # Returns True
is_object_ref("invalid")  # Returns False

# Normalize a reference
normalize_object_ref("ai://agent/test-1")  # Returns "ai://agent/test-1"
```

### Protocol Envelopes

Protocol envelopes provide signed, verifiable message wrappers for AI-native communication.

**Valid protocols:** `intent`, `capsule`, `capability`, `agent_port`, `contract`, `proof`, `mesh`, `instrument`, `memory`, `economy`, `human_control`, `oldworld_adapter`

**Signing:** HMAC-SHA256 over deterministic canonical JSON.

**API:**
```python
from agent_environment_lab.ai_native.protocol_envelope import (
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
)

# Create an envelope
env = create_envelope(
    protocol="agent_port",
    message_type="ping",
    sender_ref="ai://agent/alice",
    recipient_ref="ai://agent/bob",
    body={"data": 42},
    object_refs=["ai://capsule/cap-1"],
)

# Sign the envelope
secret = b"my-secret-key-32-bytes-long-for-hmac!!"
signed = sign_envelope(env, secret)

# Verify the signature
is_valid = verify_envelope(signed, secret)  # Returns True

# Serialize/deserialize
data = envelope_to_dict(signed)
restored = envelope_from_dict(data)
```

### Event Envelopes

Normalized event envelopes provide standardized causal event tracking with correlation IDs.

**API:**
```python
from agent_environment_lab.ai_native.event_envelope import (
    normalize_event,
    NormalizedEventEnvelope,
    generate_correlation_id,
)

# Create a normalized event
event = normalize_event(
    event_type="capsule.transfer",
    actor_id="agent-1",
    intent_id="intent-1",
    object_ref="ai://capsule/cap-1",
    authority_ref="ai://capability/cap-1",
    evidence={"result": "ok"},
    before_state={"count": 0},
    after_state={"count": 1},
    verifier="v1",
    passed=True,
    metadata={"source": "test"},
)

# Access fields
print(event.event_id)
print(event.correlation_id)
print(event.created_at)
```

### Proof Model

The proof model supports state transitions: `PENDING -> VERIFYING -> PASSED/FAILED/EXPIRED -> REVOKED`.

**API:**
```python
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
    Evidence,
    Witness,
    VerifierResult,
    aggregate_confidence,
    proofs_all_passed,
    proofs_any_failed,
    filter_proofs_by_scope,
    filter_proofs_by_state,
)

# Create a proof
proof = create_proof(
    claim="Goal completed successfully",
    scope_kind="commit",
    metadata={"agent_id": "agent-1"},
)

# State transitions
proof.start_verification()
proof.mark_passed()  # or proof.mark_failed()

# Add evidence
evidence = Evidence(
    description="Execution evidence",
    data={"result": "success"},
    source="agent-1",
)
proof.add_evidence(evidence)

# Add verifier result
vr = VerifierResult(
    verifier_id="v1",
    passed=True,
    confidence=0.95,
)
proof.add_verifier_result(vr)

# Serialization
data = proof.to_dict()
json_str = proof.to_json()
restored = Proof.from_dict(data)
restored = Proof.from_json(json_str)

# Utility functions
avg = aggregate_confidence([proof1, proof2])
all_passed = proofs_all_passed([proof1, proof2])
any_failed = proofs_any_failed([proof1, proof2])
commit_proofs = filter_proofs_by_scope(proofs, "commit")
passed_proofs = filter_proofs_by_state(proofs, ProofState.PASSED.value)
```

---

## Python SDK

The Python SDK provides high-level, typed wrappers around the AI-native primitives. All side-effect operations require an explicit `policy` parameter.

### Agent SDK

```python
from agent_environment_lab.ai_native.python_sdk import AINativeSDK, AgentConfig
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh

# Create SDK
registry = InstrumentRegistry(":memory:")
mesh = VerifierMesh(":memory:")
sdk = AINativeSDK.create(registry, mesh)

# Create an agent
config = AgentConfig(agent_id="my-agent", display_name="My Agent")
handle = sdk.agents.create_agent(config, policy="admin")

# Send a message
envelope = handle.send_message(
    recipient_id="other-agent",
    message_type="greeting",
    payload={"text": "hello"},
    policy="allowed",
)

# Receive messages
messages = handle.receive_messages(policy="allowed")

# Send a protocol envelope
protocol_env = handle.send_protocol_envelope(
    recipient_ref="ai://agent/other-agent",
    protocol="agent_port",
    message_type="ping",
    body={"data": 42},
    secret=b"my-secret",
    policy="allowed",
)
```

### Instrument SDK

```python
from agent_environment_lab.ai_native.python_sdk import InstrumentConfig

# Register an instrument
config = InstrumentConfig(
    name="my-instrument",
    version="1.0.0",
    description="My custom instrument",
    verifier="my_verifier",
    input_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
    output_schema={"type": "object", "properties": {"y": {"type": "integer"}}},
)
handle = sdk.instruments.register_instrument(config, policy="admin")

# Record a run
run = handle.record_run(
    input_data='{"x": 1}',
    output_data='{"y": 2}',
    passed=True,
    cost=0.5,
    policy="allowed",
)

# Get runs
runs = handle.get_runs()

# List all instruments
manifests = sdk.instruments.list_instruments()
```

### Verifier SDK

```python
from agent_environment_lab.ai_native.python_sdk import VerifierConfig

# Register a verifier
config = VerifierConfig(
    name="my-verifier",
    verifier_type="static_check",
    check_data="truthy",
)
handle = sdk.verifiers.register_verifier(config, policy="admin")

# Run the verifier
run = handle.run(policy="allowed")

# Get run history
history = handle.get_run_history()

# List all verifiers
specs = sdk.verifiers.list_verifiers()
```

### Store SDK

```python
# Put a value
entry = sdk.stores.put("my-key", {"value": 42}, policy="admin")

# Get a value
entry = sdk.stores.get("my-key")

# Delete a value
deleted = sdk.stores.delete("my-key", policy="admin")

# List all keys
keys = sdk.stores.list_keys()
```

### Proof SDK

```python
# Create a proof
proof = sdk.proofs.create_proof(
    claim="My claim",
    scope_kind="commit",
    policy="admin",
)

# Get a proof
proof = sdk.proofs.get_proof(proof.proof_id)

# List all proofs
proofs = sdk.proofs.list_proofs()
```

### Event SDK

```python
# Emit an event
event = sdk.events.emit_event(
    event_type="my.event",
    actor_id="agent-1",
    intent_id="intent-1",
    object_ref="ai://capsule/cap-1",
    authority_ref="ai://capability/cap-1",
    evidence={"result": "ok"},
    policy="admin",
)

# List all events
events = sdk.events.list_events()
```

---

## Reference Implementations

### Reference Agent

The `ReferenceAgent` provides a minimal compliant agent implementation with:
- Identity and capability wallet
- Signed message sending/receiving via AgentPort
- Goal management with explicit state transitions
- Proof generation for completed work
- Activity logging for audit/inspection

**State transitions:**
- Agent: `IDLE -> WORKING -> VERIFYING -> COMPLETED`
- Agent: `IDLE -> SUSPENDED -> IDLE`
- Agent: `WORKING/VERIFYING -> FAILED`
- Goal: `PENDING -> IN_PROGRESS -> VERIFYING -> ACHIEVED`
- Goal: `IN_PROGRESS/VERIFYING -> FAILED`
- Goal: `any -> ABANDONED`

**Example:**
```python
from agent_environment_lab.ai_native.reference_agent import (
    ReferenceAgent,
    Goal,
    create_reference_agent,
)
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant

# Create agent
port = AgentPort(InProcessAgentTransport())
port.register_agent("my-agent", b"secret")
agent = create_reference_agent("my-agent", port)

# Add capabilities
agent.add_capability(WalletGrant(
    grant_id="g1",
    capability_id="goal:add",
    issuer="system",
    holder="my-agent",
    target="*",
    caveats=[],
))
agent.add_capability(WalletGrant(
    grant_id="g2",
    capability_id="goal:execute",
    issuer="system",
    holder="my-agent",
    target="*",
    caveats=[],
))

# Add and execute a goal
goal = Goal(description="My first goal")
agent.add_goal(goal)
agent.execute_goal(goal.goal_id)

# Check results
print(agent.state)  # "completed"
print(agent.list_proofs())  # [Proof(...)]
```

### Reference Verifier

The `ReferenceVerifier` validates AI-native object references (`ai://<kind>/<id>`).

**State transitions:** `INPUT_RECEIVED -> VALIDATING -> VALID / INVALID / ERROR`

**Policy levels:**
- `strict`: Reject any invalid reference (including unknown kinds)
- `permissive`: Accept references with unknown kinds (still must parse)
- `none`: No policy enforcement (passthrough)

**Example:**
```python
from agent_environment_lab.ai_native.reference_verifier import (
    ReferenceVerifier,
    VerificationPolicyInput,
    VerificationPolicy,
    verify_reference,
    is_valid_reference,
)

# Create verifier with strict policy
verifier = ReferenceVerifier()

# Verify a reference
result = verifier.verify("ai://agent/test-1")
print(result.is_valid)  # True
print(result.kind)  # "agent"
print(result.object_id)  # "test-1"

# Verify with custom policy
policy = VerificationPolicyInput(
    allowed_kinds={"agent", "capsule"},
    max_id_length=50,
)
result = verifier.verify("ai://intent/my-intent", policy=policy)
print(result.is_valid)  # False (kind not allowed)

# Convenience functions
result = verify_reference("ai://agent/test-1")
is_valid = is_valid_reference("ai://agent/test-1")

# Batch verification
results = verifier.verify_batch([
    "ai://agent/a",
    "ai://capsule/b",
    "invalid",
])
```

### Reference Instrument Pack

The reference instrument pack provides five safe, stateless instruments with manifests, implementations, and verifiers:

| Instrument | Description | Input | Output |
|------------|-------------|-------|--------|
| `echo` | Echoes input message | `{"message": "..."}` | `{"echo": "...", "length": N}` |
| `reverse` | Reverses a string | `{"text": "..."}` | `{"original": "...", "reversed": "...", "length": N}` |
| `count_tokens` | Counts words as tokens | `{"text": "..."}` | `{"text": "...", "token_count": N, "char_count": N}` |
| `validate_json` | Validates JSON against a schema | `{"json_string": "...", "schema": {...}}` | `{"valid": bool, "error": "...", "json_string": "..."}` |
| `noop` | No-operation, always succeeds | `{}` | `{"status": "ok", "message": "..."}` |

**Example:**
```python
from agent_environment_lab.ai_native.reference_instrument_pack import (
    execute_reference_instrument,
    verify_reference_instrument,
    register_reference_instruments,
    build_reference_pack,
)
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh

# Build a complete pack
registry, mesh, ids = build_reference_pack()

# Execute an instrument
result = execute_reference_instrument(
    "ref-instrument-echo-001",
    {"message": "hello"},
)
print(result.success)  # True
print(result.output)  # {"echo": "hello", "length": 5}
print(result.proof)  # Proof object

# Verify an instrument
is_valid = verify_reference_instrument(
    "ref-instrument-echo-001",
    {"message": "hello"},
)
print(is_valid)  # True
```

---

## Conformance Testing

The conformance runner verifies that implementations adhere to the public protocol specifications.

**Levels:**
- `core`: Essential checks (object references, protocol envelopes, event envelopes, proof model)
- `full`: Core + additional checks (all protocols, explicit nonce/created_at, evidence/witness)
- `extended`: Full + comprehensive checks (all known kinds, verifier result confidence, expiry)

**Example:**
```python
from agent_environment_lab.ai_native.conformance_runner import (
    ConformanceRunner,
    ConformanceLevel,
    run_conformance,
)

# Run all core checks
runner = ConformanceRunner(level=ConformanceLevel.CORE.value)
report = runner.run()

print(f"Passed: {report.passed}/{report.total_checks}")
print(f"Failed: {report.failed}")
print(f"Summary: {report.summary}")

# Run a single check
result = runner.run_check("object-ref-001")
print(result.status)  # "pass" or "fail"

# List all checks
checks = runner.list_checks()
for check in checks:
    print(f"{check['check_id']}: {check['name']} ({check['level']})")

# Convenience function
report = run_conformance(level=ConformanceLevel.FULL.value)

# Serialize report
json_str = report.to_json()
```

---

## Marketplace Publishing

The marketplace publishing system defines how instruments, verifiers, and agents are published and reviewed.

**Artifact kinds:** `instrument`, `verifier`, `agent`

**Publishing lifecycle:** `DRAFT -> SUBMITTED -> UNDER_REVIEW -> APPROVED -> PUBLISHED`

**Alternative paths:**
- `UNDER_REVIEW -> REJECTED`
- `UNDER_REVIEW -> DRAFT` (request changes)
- `PUBLISHED -> UNPUBLISHED`
- `any -> ARCHIVED`

**Example:**
```python
from agent_environment_lab.ai_native.marketplace_publishing import (
    MarketplacePublisher,
    ArtifactMetadata,
    PolicyCheck,
    ReviewDecision,
    create_instrument_artifact,
    full_publish_flow,
)

# Create publisher
publisher = MarketplacePublisher()

# Create an instrument artifact
artifact = create_instrument_artifact(
    publisher=publisher,
    owner_id="agent-1",
    name="my-instrument",
    version="1.0.0",
    description="My published instrument",
    content_ref="ai://instrument/my-inst-001",
    tags=["demo", "test"],
    required_capabilities=["cap:compute"],
    verifier_refs=["ai://verifier/v1"],
)

# Full publish flow
capability_proof = {"proof_type": "capability_token", "token": "pub-token-123"}
artifact = full_publish_flow(
    publisher=publisher,
    artifact_id=artifact.artifact_id,
    owner_id="agent-1",
    reviewer_id="reviewer-1",
    capability_proof=capability_proof,
    policy_checks=[
        PolicyCheck(policy_name="scan", passed=True, reason="Clean"),
    ],
)

print(artifact.state)  # "published"

# List artifacts
instruments = publisher.list_artifacts(kind="instrument")
my_artifacts = publisher.list_artifacts(owner_id="agent-1")
published = publisher.list_artifacts(state="published")

# Get events and reviews
events = publisher.get_events(artifact.artifact_id)
reviews = publisher.get_reviews(artifact.artifact_id)
```

---

## Third-Party Simulation

The `ThirdPartySimulation` class orchestrates the full lifecycle of a third-party agent joining the mesh.

**Lifecycle:** `CREATED -> JOINED -> CONFORMANCE_PASSED -> INSTRUMENTS_REGISTERED -> INSTRUMENTS_EXECUTED -> ARTIFACTS_PUBLISHED -> COMPLETED`

**Example:**
```python
from agent_environment_lab.ai_native.third_party_simulation import (
    ThirdPartySimulation,
    run_full_simulation,
)
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh

# Create simulation
sim = ThirdPartySimulation(
    peer_registry=PeerRegistry(":memory:"),
    instrument_registry=InstrumentRegistry(":memory:"),
    verifier_mesh=VerifierMesh(":memory:"),
)

# Create and join agent
agent = sim.create_agent(
    agent_id="third-party-1",
    display_name="Third Party Agent",
    capabilities=["echo", "reverse"],
    policy="admin",
)
sim.join_mesh("third-party-1", policy="admin")

# Run conformance
report = sim.run_conformance("third-party-1", policy="admin")

# Register and execute instruments
sim.register_reference_instruments("third-party-1", policy="admin")
sim.execute_instrument("third-party-1", "ref-instrument-echo-001", {"message": "hello"}, policy="admin")

# Publish artifact
capability_proof = {"proof_type": "capability_token", "token": "pub-token"}
sim.publish_instrument_artifact(
    agent_id="third-party-1",
    name="my-instrument",
    version="1.0.0",
    description="My published instrument",
    content_ref="ai://instrument/my-inst",
    capability_proof=capability_proof,
    policy="admin",
)

# Complete
sim.complete_simulation("third-party-1", policy="admin")

# Convenience: run full simulation in one call
sim = run_full_simulation(
    agent_id="my-agent",
    display_name="My Agent",
    capabilities=["echo"],
    conformance_level="core",
    publish_artifacts=True,
    capability_proof={"proof": "x"},
    policy="admin",
)
```

---

## Threat Notes

### 1. Replay Attacks

**Threat:** An attacker captures a valid signed envelope and replays it to the recipient.

**Mitigation:** Each envelope includes a unique nonce and timestamp. The `ReliableAgentPort` rejects messages with reused nonces or messages outside the replay window (default: 5 minutes).

### 2. Signature Forgery

**Threat:** An attacker forges a signature on a protocol envelope.

**Mitigation:** HMAC-SHA256 with a secret key known only to the sender and recipient. The `verify_envelope` function uses constant-time comparison to prevent timing attacks.

### 3. Object Reference Injection

**Threat:** An attacker crafts a malicious object reference with path traversal (`../`), query strings, or fragments.

**Mitigation:** The `parse_object_ref` function rejects references with extra path segments, query strings, fragments, or path traversal characters. The `ReferenceVerifier` validates all references before use.

### 4. Unauthorized State Transitions

**Threat:** An attacker attempts to transition an artifact or agent to an invalid state.

**Mitigation:** All state machines enforce valid transitions via `_VALID_TRANSITIONS` dictionaries. Invalid transitions raise `InvalidStateTransitionError`.

### 5. Missing Policy/Capability Checks

**Threat:** An operation is performed without the required authority.

**Mitigation:** All side-effect operations in the SDK require an explicit `policy` parameter. The `_require_policy` function raises `PolicyRequiredError` if policy is None. Publishing requires explicit `capability_proof`.

### 6. Duplicate Delivery

**Threat:** A message is delivered twice, causing duplicate processing.

**Mitigation:** The `ReliableAgentPort` tracks delivery IDs and rejects duplicates. Acknowledgements are sent for each delivery.

### 7. Malicious Instruments

**Threat:** A published instrument contains malicious code.

**Mitigation:** The reference instrument pack only includes stateless, no-side-effect instruments. The marketplace publishing system requires policy checks and review before publishing. Verifiers can be used to validate instrument behavior.

### 8. Conformance Evasion

**Threat:** A third-party implementation claims conformance but does not actually pass the checks.

**Mitigation:** The conformance runner produces a signed report with detailed results. Third parties must run the conformance suite and provide the report as evidence.

---

## Migration Guidance

### From v0.x to v1.0.0

1. **Object References:** Replace ad-hoc reference formats with `ai://<kind>/<id>`. Use `make_object_ref` and `parse_object_ref` for creation and parsing.

2. **Protocol Envelopes:** Replace custom message formats with `ProtocolEnvelope`. Use `create_envelope`, `sign_envelope`, and `verify_envelope` for all agent communication.

3. **Event Logging:** Replace ordinary logs with `NormalizedEventEnvelope`. Use `normalize_event` to create events with correlation IDs.

4. **Proofs:** Replace ad-hoc attestations with the `Proof` model. Use `create_proof`, state transitions, and verifier results.

5. **SDK:** Replace direct usage of primitives with the `AINativeSDK` wrappers. All side-effect operations now require explicit `policy` parameters.

6. **Conformance:** Run the conformance suite (`run_conformance()`) to verify your implementation. Fix any failing checks before deploying.

7. **Marketplace:** Use `MarketplacePublisher` for publishing artifacts. The full publish flow requires policy checks, review, and capability proof.

### Breaking Changes

- All side-effect operations now require a `policy` parameter (can be any non-None value)
- Object references must use the `ai://` scheme
- Protocol envelopes must be signed with HMAC-SHA256
- Event envelopes must include correlation IDs
- Proofs must follow the state machine model

### Compatibility Layer

For existing code that cannot be immediately migrated, a compatibility layer is available:

```python
# Legacy reference format
legacy_ref = "agent:test-1"

# Convert to new format
from agent_environment_lab.ai_native.object_ref import make_object_ref
new_ref = make_object_ref("agent", "test-1")  # "ai://agent/test-1"
```

---

## Appendix: State Transition Tables

### Agent State Transitions (ReferenceAgent)

| From | To | Method |
|------|----|--------|
| IDLE | WORKING | `start_working()` |
| IDLE | SUSPENDED | `suspend()` |
| WORKING | VERIFYING | `start_verifying()` |
| WORKING | FAILED | `mark_failed()` |
| WORKING | SUSPENDED | `suspend()` |
| VERIFYING | COMPLETED | `mark_completed()` |
| VERIFYING | FAILED | `mark_failed()` |
| VERIFYING | WORKING | (not supported) |
| COMPLETED | IDLE | (not supported) |
| COMPLETED | SUSPENDED | `suspend()` |
| FAILED | IDLE | (not supported) |
| FAILED | SUSPENDED | `suspend()` |
| SUSPENDED | IDLE | `resume()` |
| SUSPENDED | WORKING | (not supported) |

### Goal State Transitions

| From | To | Method |
|------|----|--------|
| PENDING | IN_PROGRESS | `start()` |
| PENDING | ABANDONED | `abandon()` |
| IN_PROGRESS | VERIFYING | `mark_verifying()` |
| IN_PROGRESS | FAILED | `mark_failed()` |
| IN_PROGRESS | ABANDONED | `abandon()` |
| VERIFYING | ACHIEVED | `mark_achieved()` |
| VERIFYING | FAILED | `mark_failed()` |
| VERIFYING | IN_PROGRESS | (not supported) |
| ACHIEVED | ABANDONED | `abandon()` |
| FAILED | ABANDONED | `abandon()` |
| FAILED | PENDING | (not supported) |
| ABANDONED | (terminal) | - |

### Publishing State Transitions

| From | To | Method |
|------|----|--------|
| DRAFT | SUBMITTED | `submit()` |
| DRAFT | ARCHIVED | `archive()` |
| SUBMITTED | UNDER_REVIEW | `start_review()` |
| SUBMITTED | DRAFT | `return_to_draft()` |
| SUBMITTED | ARCHIVED | `archive()` |
| UNDER_REVIEW | APPROVED | `approve()` |
| UNDER_REVIEW | REJECTED | `reject()` |
| UNDER_REVIEW | DRAFT | `return_to_draft()` |
| APPROVED | PUBLISHED | `publish()` |
| APPROVED | UNPUBLISHED | (not supported) |
| APPROVED | ARCHIVED | `archive()` |
| REJECTED | DRAFT | `return_to_draft()` |
| REJECTED | ARCHIVED | `archive()` |
| PUBLISHED | UNPUBLISHED | `unpublish()` |
| PUBLISHED | ARCHIVED | `archive()` |
| UNPUBLISHED | DRAFT | `return_to_draft()` |
| UNPUBLISHED | PUBLISHED | `publish()` |
| UNPUBLISHED | ARCHIVED | `archive()` |
| ARCHIVED | (terminal) | - |

### Simulation State Transitions

| From | To | Method |
|------|----|--------|
| CREATED | JOINED | `join_mesh()` |
| CREATED | FAILED | `fail_simulation()` |
| JOINED | CONFORMANCE_PASSED | `run_conformance()` (all pass) |
| JOINED | CONFORMANCE_FAILED | `run_conformance()` (some fail) |
| JOINED | FAILED | `fail_simulation()` |
| CONFORMANCE_PASSED | INSTRUMENTS_REGISTERED | `register_reference_instruments()` |
| CONFORMANCE_PASSED | FAILED | `fail_simulation()` |
| CONFORMANCE_FAILED | JOINED | (retry) |
| CONFORMANCE_FAILED | FAILED | `fail_simulation()` |
| INSTRUMENTS_REGISTERED | INSTRUMENTS_EXECUTED | `execute_instrument()` |
| INSTRUMENTS_REGISTERED | FAILED | `fail_simulation()` |
| INSTRUMENTS_EXECUTED | ARTIFACTS_PUBLISHED | `publish_*_artifact()` |
| INSTRUMENTS_EXECUTED | FAILED | `fail_simulation()` |
| ARTIFACTS_PUBLISHED | COMPLETED | `complete_simulation()` |
| ARTIFACTS_PUBLISHED | FAILED | `fail_simulation()` |
| COMPLETED | (terminal) | - |
| FAILED | (terminal) | - |

### Proof State Transitions

| From | To | Method |
|------|----|--------|
| PENDING | VERIFYING | `start_verification()` |
| PENDING | EXPIRED | `mark_expired()` |
| PENDING | REVOKED | `revoke()` |
| VERIFYING | PASSED | `mark_passed()` |
| VERIFYING | FAILED | `mark_failed()` |
| VERIFYING | EXPIRED | `mark_expired()` |
| VERIFYING | REVOKED | `revoke()` |
| PASSED | REVOKED | `revoke()` |
| FAILED | REVOKED | `revoke()` |
| EXPIRED | REVOKED | `revoke()` |
| REVOKED | (terminal) | - |

### Verification State Transitions (ReferenceVerifier)

| From | To |
|------|----|
| INPUT_RECEIVED | VALIDATING |
| INPUT_RECEIVED | ERROR |
| VALIDATING | VALID |
| VALIDATING | INVALID |
| VALIDATING | ERROR |
| VALID | (terminal) |
| INVALID | (terminal) |
| ERROR | (terminal) |
