# AI-Native Threat Model V1

## 1. Scope

This document describes the threat model for the AI-native substrate as of wave DS-071–DS-080. It covers distributed agents, markets, self-improvement loops, and adapters to old-world (non-AI-native) systems.

The model is intended to guide capability design, policy enforcement, audit, and verification. It is not a security policy; it is a structured enumeration of threats that the substrate must resist or mitigate.

## 2. Trust Assumptions

- **Principals** (agents, humans, services) have persistent identities backed by Ed25519 keys.
- **Capability tokens** are unforgeable (HMAC-signed) and bound to an intent.
- **Causal ledger** is append-only and tamper-evident within a trust domain.
- **Verifier mesh** is honest-but-curious; verifiers may be compromised but their results are recorded.
- **Old-world adapters** (filesystem, git, command sandbox) are read-only or capability-gated; they do not introduce new attack surface beyond what they expose.
- **Network** is untrusted; all agent-port messages are signed and verified.
- **Market** operates on fake credit; no real money is involved, but reputation and capability grants have real authority consequences.

## 3. Assets

| Asset | Description | Confidentiality | Integrity | Availability |
|-------|-------------|----------------|-----------|--------------|
| Agent identity keys | Ed25519 private keys | High | High | Medium |
| Capability tokens | Signed grants of authority | High | High | Medium |
| Causal ledger | Append-only event log | Low | High | Medium |
| Intent cells | Persistent goal state | Medium | High | High |
| State capsules | Portable work state | Medium | High | Medium |
| Market listings/bids | Fake-credit offers | Low | High | Medium |
| Reputation scores | Agent trust metrics | Low | High | Medium |
| Old-world files | Read-only file content | Medium | Medium | Low |
| Command sandbox | Capability-gated execution | Low | High | Medium |
| Instrument registry | Tool definitions | Low | High | Medium |
| Verifier results | Proof outcomes | Low | High | Medium |

## 4. Threat Agents

| Agent | Motivation | Capability | Access |
|-------|------------|------------|--------|
| Compromised agent | Escalate authority, steal data, disrupt | Full control of one agent identity | Network, local DB, wallet |
| Malicious insider (human) | Abuse authority, exfiltrate | Admin-level capability grants | All systems |
| External attacker | Replay, forge, DoS | Network access, no keys | Agent ports, HTTP endpoints |
| Rogue verifier | Produce false proofs | Verifier identity, signing key | Verifier mesh |
| Self-improving agent | Escape constraints, gain resources | Instrument evolution, memory mining | Own intent, wallet, ledger |
| Old-world adapter | Leak files, execute commands | Filesystem/git/command access | Local OS |

## 5. Threats

### T1: Capability token forgery or replay

**Description:** An attacker creates a fake capability token or replays a captured token to gain unauthorized authority.

**Mitigations:**
- All tokens are HMAC-SHA256 signed with a per-agent secret.
- Tokens are bound to an intent ID; replay requires the same intent context.
- Wallet grants have expiry and can be revoked.
- Causal ledger records every authorization decision.

**Residual risk:** If the signing secret is compromised, all tokens issued under that secret can be forged. Rotation and audit mitigate this.

### T2: Stale grant exploitation

**Description:** A grant that was revoked or expired is still accepted because the checking system has stale state.

**Mitigations:**
- Wallet checks grant status and expiry on every authorization.
- Expired grants are automatically marked in the DB.
- Revoked grants are checked against the gate's revocation list.
- Policy engine evaluates all enabled rules on every action.

**Residual risk:** Race condition between revocation and check; mitigated by synchronous DB writes.

### T3: Compromised agent escalates authority

**Description:** An agent whose identity key is stolen or whose intent is hijacked uses its capabilities to issue new grants or attenuate existing ones.

**Mitigations:**
- CapabilityWallet.issue_for_intent requires an intent_id; the wallet does not issue tokens without a valid intent.
- Attenuation produces a child grant with narrower scope; the parent is not modified.
- AuthorityAudit scans for broad wildcards, high-risk actions, and revoked parent references.
- Causal ledger records all grant issuances and revocations.

**Residual risk:** If the wallet's signing key is compromised, all tokens can be forged. Key rotation and hardware-backed storage are future work.

### T4: Distributed replay across peers

**Description:** An attacker captures a signed agent-port message and replays it to multiple peers, causing duplicate contract proposals, capsule transfers, or market bids.

**Mitigations:**
- Every envelope has a unique envelope_id and nonce.
- Recipients should deduplicate by envelope_id (not enforced by the transport; left to the application).
- Contracts and market bids have unique IDs and state machines that reject duplicate transitions.
- Causal ledger records every message; replay would create duplicate events but not duplicate state transitions.

**Residual risk:** Application-level deduplication is not enforced by the transport layer. Future waves may add a global deduplication service.

### T5: Self-improving agent escapes constraints

**Description:** An agent uses instrument evolution or memory mining to create a new instrument that bypasses capability checks, or to learn secrets from the causal ledger.

**Mitigations:**
- InstrumentEvolution requires a verifier to pass before a variant is registered.
- CausalMemoryMiner only mines from events the agent has authority to read (not implemented yet; future wave).
- Policy engine evaluates all instrument executions against domain policies.
- CommandSandbox blocks dangerous commands regardless of capability.

**Residual risk:** If the verifier is compromised, a malicious instrument variant could be registered. Verifier diversity and human approval gates mitigate this.

### T6: Old-world adapter leaks sensitive data

**Description:** An agent uses the filesystem or git adapter to read files outside its authorized scope, or uses the command sandbox to execute a command that exfiltrates data.

**Mitigations:**
- OldworldFilesystem is read-only and scoped to a configurable root directory.
- OldworldGit is read-only and scoped to the repository.
- CommandSandbox blocks dangerous commands (e.g., `rm -rf`, `curl | bash`) by default.
- SideEffectGateway checks capability grants before allowing any operation.
- Causal ledger records every side-effect operation.

**Residual risk:** If the root directory is misconfigured, the agent could read sensitive files. Policy rules and audit mitigate this.

### T7: Market manipulation via fake reputation

**Description:** An agent creates multiple identities to bid on its own listings, artificially inflating reputation or manipulating prices.

**Mitigations:**
- ReputationLedger records score deltas with evidence; each event has a subject_ref.
- MarketClearingEngine ranks by capability match, price, verifier presence, and reputation.
- DisputeResolver allows challenging market outcomes.
- Causal ledger records all market events.

**Residual risk:** Sybil attacks are not fully prevented; future waves may add identity verification or stake requirements.

### T8: Denial of service via contract or market spam

**Description:** An attacker creates many contracts or market listings to exhaust storage or processing resources.

**Mitigations:**
- All stores are SQLite-backed with bounded queries.
- Policy engine can deny actions based on rate (not implemented yet; future wave).
- Supervisor can restart workers that exceed resource limits.

**Residual risk:** No built-in rate limiting; application-level quotas are needed.

### T9: Verifier produces false proof

**Description:** A compromised verifier signs a proof that does not match the actual state, allowing an invalid commit or contract completion.

**Mitigations:**
- VerifierMesh records every verifier run with input, output, and signature.
- CommitProtocol requires multiple verifiers to pass (configurable threshold).
- DisputeResolver can re-run verifiers on challenged outcomes.
- Causal ledger records verifier results.

**Residual risk:** If all verifiers for a given check are compromised, the system can be fooled. Verifier diversity and human approval gates mitigate this.

### T10: Human approval bypass

**Description:** An agent or attacker finds a way to execute an action that requires human approval without actually obtaining it.

**Mitigations:**
- Policy engine's `require_human_approval` evaluator checks a boolean in the context.
- The context is built from the actual human approval workflow (not implemented yet; future wave).
- Causal ledger records all policy evaluations.

**Residual risk:** If the context is forged, the check can be bypassed. The context must be populated by a trusted component.

## 6. Mitigation Mapping

| Threat | Primary Mitigation | Secondary Mitigation | Verification |
|--------|-------------------|---------------------|--------------|
| T1 | HMAC signing | Intent binding, expiry, revocation | Wallet tests, gate tests |
| T2 | Synchronous status check | Auto-expiry marking | Wallet tests |
| T3 | Intent-bound issuance | Attenuation, audit | AuthorityAudit tests |
| T4 | Unique envelope_id, nonce | Application dedup | AgentPort tests |
| T5 | Verifier gating | Policy evaluation | Evolution tests, policy tests |
| T6 | Read-only adapters | Capability checks, sandbox | SideEffectGateway tests |
| T7 | Evidence recording | Dispute resolution | Market tests, dispute tests |
| T8 | Bounded queries | Supervisor | Policy engine tests |
| T9 | Multiple verifiers | Dispute re-run | VerifierMesh tests, commit tests |
| T10 | Context integrity | Ledger recording | Policy engine tests |

## 7. State Transition Model

The following state machines are critical to security:

### Capability Token
```
issued -> active -> revoked
                  -> expired
```

### Contract
```
proposed -> accepted -> in_progress -> completed
                                     -> failed
         -> rejected
```

### Market Listing
```
active -> in_progress -> completed
                      -> cancelled
```

### Market Bid
```
placed -> accepted -> completed
                   -> failed
       -> rejected
```

### Commit Proposal
```
proposed -> verified -> accepted
                     -> rejected
         -> expired
```

### Dispute Case
```
opened -> investigating -> resolved
                        -> escalated
```

## 8. Audit Points

Every security-relevant operation must be recorded in the causal ledger with:
- `event_type`: e.g., `capability.issue`, `policy.evaluate`, `side_effect.filesystem.read`
- `actor_id`: the agent or principal performing the action
- `intent_id`: the intent that authorized the action
- `object_ref`: the object being acted upon
- `authority_ref`: the grant or capability that authorized the action
- `evidence`: structured data about the action
- `before_state` / `after_state`: state snapshots where applicable
- `verifier`: the verifier that checked the action (if any)
- `passed`: whether the verifier passed

## 9. Future Threats (Post V1)

- **Side-channel attacks** via timing or resource consumption.
- **Model poisoning** via instrument evolution training data.
- **Cross-domain replay** where a message from one protocol is replayed in another.
- **Quantum compromise** of Ed25519 keys.
- **Supply chain attacks** on vendored dependencies.

## 10. References

- CapabilityWallet: `src/agent_environment_lab/ai_native/capability_wallet.py`
- PolicyEngine: `src/agent_environment_lab/ai_native/policy_engine.py`
- SideEffectGateway: `src/agent_environment_lab/ai_native/side_effect_gateway.py`
- AuthorityAudit: `src/agent_environment_lab/ai_native/authority_audit.py`
- AgentPort: `src/agent_environment_lab/ai_native/agent_port.py`
- ProtocolEnvelope: `src/agent_environment_lab/ai_native/protocol_envelope.py`
- EventEnvelope: `src/agent_environment_lab/ai_native/event_envelope.py`
- Schemas: `src/agent_environment_lab/ai_native/schemas.py`
- ObjectRef: `src/agent_environment_lab/ai_native/object_ref.py`
- AgentIdentity: `src/agent_environment_lab/agent_identity.py`
- Market: `src/agent_environment_lab/ai_native/market.py`
- MarketClearing: `src/agent_environment_lab/ai_native/market_clearing.py`
- Reputation: `src/agent_environment_lab/ai_native/reputation.py`
- InstrumentEvolution: `src/agent_environment_lab/ai_native/instrument_evolution.py`
- CausalMemoryMiner: `src/agent_environment_lab/ai_native/causal_memory_miner.py`
- VerifierMesh: `src/agent_environment_lab/ai_native/verifier_mesh.py`
- CommitProtocol: `src/agent_environment_lab/ai_native/commit_protocol.py`
- DisputeResolver: `src/agent_environment_lab/ai_native/dispute.py`
- CommandSandbox: `src/agent_environment_lab/ai_native/command_sandbox.py`
- OldworldFilesystem: `src/agent_environment_lab/ai_native/oldworld_filesystem.py`
- OldworldGit: `src/agent_environment_lab/ai_native/oldworld_git.py`
- DeviceBus: `src/agent_environment_lab/ai_native/device_bus.py`
- PolicyEngine: `src/agent_environment_lab/ai_native/policy_engine.py`
- ConstraintField: `src/agent_environment_lab/ai_native/constraint_field.py`
- Supervisor: `src/agent_environment_lab/ai_native/supervisor.py`
- EscrowLedger: `src/agent_environment_lab/ai_native/escrow.py`
- MeshRouter: `src/agent_environment_lab/ai_native/mesh_router.py`
- PeerDiscovery: `src/agent_environment_lab/ai_native/peer_discovery.py`
- AttentionScheduler: `src/agent_environment_lab/ai_native/attention_scheduler.py`
- CostModel: `src/agent_environment_lab/ai_native/cost_model.py`
- CapabilityGraph: `src/agent_environment_lab/ai_native/capability_graph.py`
- CausalMemoryMiner: `src/agent_environment_lab/ai_native/causal_memory_miner.py`
- InstrumentForge: `src/agent_environment_lab/ai_native/instrument_forge.py`
- EvalHarness: `src/agent_environment_lab/ai_native/eval_harness.py`
- CapsuleSync: `src/agent_environment_lab/ai_native/capsule_sync.py`
- CapsuleTransfer: `src/agent_environment_lab/ai_native/capsule_transfer.py`
- Daemon: `src/agent_environment_lab/ai_native/daemon.py`
- DaemonHTTP: `src/agent_environment_lab/ai_native/daemon_http.py`
- AgentPortHTTP: `src/agent_environment_lab/ai_native/agent_port_http.py`
- Namespace: `src/agent_environment_lab/ai_native/namespace.py`
- ShadowWorld: `src/agent_environment_lab/ai_native/shadow_world.py`
- AffordanceMiner: `src/agent_environment_lab/ai_native/affordance_miner.py`
- CausalLedger: `src/agent_environment_lab/ai_native/causal_ledger.py`
- Instrument: `src/agent_environment_lab/ai_native/instrument.py`
- Contract: `src/agent_environment_lab/ai_native/contract.py`
- IntentCell: `src/agent_environment_lab/ai_native/intent_cell.py`
- StateCapsule: `src/agent_environment_lab/ai_native/state_capsule.py`
- AgentIdentity: `src/agent_environment_lab/agent_identity.py`
- Capabilities: `src/agent_environment_lab/capabilities.py`
- Models: `src/agent_environment_lab/models.py`
