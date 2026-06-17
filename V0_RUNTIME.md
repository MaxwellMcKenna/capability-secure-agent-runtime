# V0 Runtime

`V0Runtime` is the day-30 bootable substrate assembly. It does not replace the
individual primitives; it wires them into the single object operators and demos
should use when running the lab as a runtime.

## Architecture

```text
                    v0_runtime_config.example.yaml
                                |
                                v
                         V0Runtime.boot()
                                |
      +-------------------------+-------------------------+
      |                         |                         |
      v                         v                         v
 CapabilityGate           PersistentRuntime          BitemporalStore
 IssuerRegistry           planner + policy gate      SQLite fact DB
 RevocationStore          EventStore audit log       VectorIndex sidecar
      |                         |                         |
      +------------+------------+------------+------------+
                   |                         |
                   v                         v
             CapabilityMiddleware      McpfsRoot namespace
             MCP tool-call edge        /agents /tools /memory
                                       /events /capabilities
```

The runtime composes:

- `CapabilityGate`, `IssuerRegistry`, and a durable revocation store.
- `PersistentRuntime`, the existing planner and commit gate runtime.
- `BitemporalStore` plus `VectorIndex` for durable `/memory`.
- `Mcpfs` with the canonical namespace and a real bitemporal `/memory` mount.
- `CapabilityMiddleware` for MCP-shaped tool-call authorization.

## Boot Flow

1. Load config from JSON, YAML subset, or an in-memory dict.
2. Resolve relative paths against the config file directory.
3. Build the issuer registry and revocation store.
4. Build and self-test the capability gate by issuing and verifying a probe.
5. Open the event log, memory DB, and vector sidecar.
6. Instantiate configured adapters and the persistent planner runtime.
7. Mount mcpfs and replace the placeholder notes memory with bitemporal memory.
8. Attach MCP capability middleware to the same gate and action registry.
9. Return a ready `V0Runtime` object.

Python:

```bash
PYTHONPATH=src python run_v0_runtime_demo.py
```

TypeScript:

```bash
cd typescript
node --import tsx example/v0_runtime_demo.ts
```

## Configuration Reference

`identity.agent_id`

Runtime-local agent identity shown under `/agents`.

`identity.default_subject`

Subject used when the runtime issues helper capabilities.

`gate.alg`

Default local signing algorithm. Supported values are `HS256` and `EdDSA`.

`gate.signing_key`

Local signing key. Plain strings, `hex:...`, `base64:...`, and
`base64url:...` are accepted by the Python loader. EdDSA keys must be 32-byte
private seeds.

`gate.audience`

Accepted audience identifiers for tokens that carry `aud`.

`gate.issuer_registry`

List of trusted issuer keys. Each entry has `iss`, `kid`, `alg`,
`verifying_key`, and optional `issuer_jwks_url` and
`rotation_grace_seconds`.

`gate.revocation_store`

Either `in_memory`, `file`, or an object with `kind` and optional `path` or
`url`. `file` stores JSONL revocation records. `feed` imports a JSONL feed
into the local file-backed store.

`memory.db_path`

SQLite path for Python bitemporal facts. The TypeScript counterpart uses the
same key for its dependency-free JSON store.

`memory.vector_index_path`

JSON sidecar path for vector embeddings.

`memory.vector_dim`

Dimension used by the deterministic demo embedder.

`mcpfs.recent_events`

Number of audit events shown by `/events/recent`.

`mcpfs.mount_paths`

Top-level namespace paths to expose. Use `/memory`, `/tools`, `/events`, and
similar root paths.

`adapters`

List of adapters to register. Supported Python kinds are `Fixture`, `CRM`,
`Gmail`, and `Calendar`. Entries with `enabled: false` are skipped.

`mcp.enabled`

Whether an MCP transport should be considered enabled by operators. The v0
runtime records readiness but does not force an SDK dependency.

`mcp.transport`

`stdio` or `http`.

`mcp.server_name`

Server name used in MCP readiness audit events.

`runtime.auto_commit_threshold`

Planner score threshold for auto-commit.

`runtime.max_staged`

Maximum staged decisions retained in memory.

`runtime.issue_default_capability`

If true, boot mints a broad local runtime token for demos and planner commits.

`runtime.default_capability_ttl_seconds`

TTL for the default runtime token.

`audit.event_log_path`

Append-only JSONL audit event log.

## Production Checklist

- Move signing keys into HSM or KMS-backed custody.
- Prefer `EdDSA` with public-key verification for separated issuers and
  verifiers.
- Define an `IssuerRegistry` refresh cadence and monitor JWKS failures.
- Deploy revocation feeds close to verifiers and set explicit freshness SLOs.
- Retain event logs according to incident-response and privacy policy.
- Back up the bitemporal DB and vector index together.
- Rotate issuer keys with a tested grace-period policy.
- Avoid logging bearer token IDs where proof-of-possession is not deployed.
- Run `verify.sh` before promoting config changes.
- Keep high-risk tools capability-bound even when OAuth already authorizes the
  MCP transport.

## Migration Guide

If you currently instantiate primitives directly:

1. Replace local gate setup with `V0Runtime.boot(config).gate`.
2. Replace direct `mount_mcpfs(...)` calls with `runtime.mcpfs`.
3. Replace ad hoc bitemporal store construction with `runtime.memory`.
4. Replace direct middleware construction with `runtime.middleware`.
5. Move event-log paths, memory paths, issuer keys, revocation paths, and
   adapter lists into config.
6. Use `runtime.status()` for health snapshots instead of private fields.
7. Use `runtime.shutdown()` in tests and demos to close DB handles.

The lower-level primitives remain useful for focused tests. `V0Runtime` is the
canonical way to run the substrate as one process.
## Agent Identity Components

`V0Runtime` can now compose three optional identity-layer parts:

- `AgentIdentityStore`: durable JSONL identities, Ed25519 keys, key history,
  attestations, capability bags, and audit rows.
- `WalletProvider`: the wallet interface used by agents. The runtime wires
  `MockWalletProvider`; production x402/Coinbase support belongs behind the
  `X402WalletProviderShim` boundary.
- `IntroductionService`: the in-process agent-to-agent introduction protocol
  that verifies signed requests and mints scoped capability tokens on accepted
  responses.

The layer is opt-in:

```yaml
identity_layer:
  enabled: true
  data_dir: data/v0_runtime
  initial_balance: 100000
  default_audience: fixture
```

When enabled, boot creates the store and wallet provider, bootstraps the runtime
agent identity if missing, and replaces the placeholder `/agents` mcpfs subtree
with the identity-backed namespace. Existing configs without
`identity_layer.enabled: true` keep prior behavior.

The runtime's default capability now includes identity and wallet actions so an
opted-in local demo can bootstrap itself. Production configs should issue
narrower operator capabilities.
