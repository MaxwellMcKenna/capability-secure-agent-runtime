# AI-Native Architecture V0

This document describes the primitives and module map for the AI-native userland.

## Primitives

The AI-native system is built on a set of core primitives that replace traditional OS and application concepts.

### IntentCell

- **Purpose**: Persistent goal actor. Replaces "app/process".
- **Key Features**:
  - Holds a goal (string description)
  - Tracks state (pending, running, completed, failed)
  - Emits events on state changes
  - Can be serialized and restored
- **Module**: `src/agent_environment_lab/ai_native/intent_cell.py`

### StateCapsule

- **Purpose**: Transferable live work state. Replaces "file/folder".
- **Key Features**:
  - Contains arbitrary data (bytes or dict)
  - Supports transfer between agents
  - Maintains a version history
  - Can be synced across nodes
- **Module**: `src/agent_environment_lab/ai_native/state_capsule.py`

### CapabilityWallet

- **Purpose**: Intent-bound capability wallet bridge.
- **Key Features**:
  - Holds capability grants
  - Supports transfer of capabilities
  - Auditable grant history
- **Module**: `src/agent_environment_lab/ai_native/capability_wallet.py`

### AgentPort

- **Purpose**: Machine-to-machine agent communication.
- **Key Features**:
  - Supports signed envelopes
  - In-process and HTTP transports
  - Message routing
- **Module**: `src/agent_environment_lab/ai_native/agent_port.py`

### Contract

- **Purpose**: Work between agents as a first-class state machine.
- **Key Features**:
  - Defines parties and terms
  - Supports proofs and verification
  - State machine lifecycle
- **Module**: `src/agent_environment_lab/ai_native/contract.py`

### InstrumentRegistry

- **Purpose**: Instrument registration and execution recording.
- **Key Features**:
  - Register instruments by name
  - Execute instruments with arguments
  - Record execution history
- **Module**: `src/agent_environment_lab/ai_native/instrument.py`

### ShadowWorld

- **Purpose**: Branch-before-commit execution environment.
- **Key Features**:
  - Create shadow branches
  - Run operations in isolation
  - Merge or discard changes
- **Module**: `src/agent_environment_lab/ai_native/shadow_world.py`

### AffordanceMiner

- **Purpose**: VM-facing capability discovery.
- **Key Features**:
  - Scans VM for available affordances
  - Returns structured affordance descriptions
- **Module**: `src/agent_environment_lab/ai_native/affordance_miner.py`

### CausalLedger

- **Purpose**: Causal event log. Replaces ordinary logs.
- **Key Features**:
  - Append-only event store
  - Causal ordering of events
  - Queryable by event type and time
- **Module**: `src/agent_environment_lab/ai_native/causal_ledger.py`

### NamespaceCatalog

- **Purpose**: Namespace catalog for logical paths.
- **Key Features**:
  - Maps logical paths to physical locations
  - Supports canonical roots
- **Module**: `src/agent_environment_lab/ai_native/namespace.py`

### AIDaemon

- **Purpose**: Local AI-native daemon facade.
- **Key Features**:
  - HTTP server for external access
  - Manages lifecycle of other primitives
- **Module**: `src/agent_environment_lab/ai_native/daemon.py`

### InstrumentForge

- **Purpose**: Synthesize, test, and register instruments.
- **Key Features**:
  - Forge instruments from descriptions
  - Test instruments in sandbox
  - Register forged instruments
- **Module**: `src/agent_environment_lab/ai_native/instrument_forge.py`

### AgentMarket

- **Purpose**: Local fake-credit market for AI-native capabilities.
- **Key Features**:
  - List capabilities for sale
  - Bid on listings
  - Track market events
- **Module**: `src/agent_environment_lab/ai_native/market.py`

### ReputationLedger

- **Purpose**: Agent reputation score tracking.
- **Key Features**:
  - Record reputation scores
  - Query agent reputation
- **Module**: `src/agent_environment_lab/ai_native/reputation.py`

### VerifierMesh

- **Purpose**: Registry and runner for test/proof/check units.
- **Key Features**:
  - Register verifier specs
  - Run verifiers against proposals
  - Record verifier results
- **Module**: `src/agent_environment_lab/ai_native/verifier_mesh.py`

### ConstraintField

- **Purpose**: AI-native constraint field for commit policies.
- **Key Features**:
  - Define constraint rules
  - Evaluate constraints against context
  - Support multiple rule types
- **Module**: `src/agent_environment_lab/ai_native/constraint_field.py`

### CommitProtocol

- **Purpose**: Branch commit protocol with verifier gating.
- **Key Features**:
  - Create commit proposals
  - Gate commits on verifier success
  - Record commit decisions
- **Module**: `src/agent_environment_lab/ai_native/commit_protocol.py`

### AuthorityAudit

- **Purpose**: Lightweight authority auditor and secret scanner.
- **Key Features**:
  - Audit wallets for suspicious grants
  - Scan text and files for secrets
- **Module**: `src/agent_environment_lab/ai_native/authority_audit.py`

### Supervisor

- **Purpose**: Actor-style supervisor for local AI-native workers.
- **Key Features**:
  - Manage worker lifecycle
  - Support restart policies
- **Module**: `src/agent_environment_lab/ai_native/supervisor.py`

### PeerDiscovery

- **Purpose**: Peer discovery and agent cards.
- **Key Features**:
  - Create and verify agent cards
  - Register peers
- **Module**: `src/agent_environment_lab/ai_native/peer_discovery.py`

### MeshRouter

- **Purpose**: Mesh router for peer selection by capability/reputation/cost.
- **Key Features**:
  - Route requests to best peer
  - Consider capability, reputation, cost
- **Module**: `src/agent_environment_lab/ai_native/mesh_router.py`

### AttentionScheduler

- **Purpose**: Attention scheduler for human and model work queues.
- **Key Features**:
  - Queue attention items
  - Schedule based on priority
- **Module**: `src/agent_environment_lab/ai_native/attention_scheduler.py`

### EscrowLedger

- **Purpose**: Fake-credit escrow ledger for agent contracts and market bids.
- **Key Features**:
  - Create accounts
  - Hold escrow for contracts
  - Record ledger entries
- **Module**: `src/agent_environment_lab/ai_native/escrow.py`

### DisputeResolver

- **Purpose**: Dispute records and simple verifier-backed resolution.
- **Key Features**:
  - Record dispute cases
  - Resolve disputes using verifiers
- **Module**: `src/agent_environment_lab/ai_native/dispute.py`

### MarketClearingEngine

- **Purpose**: Market matching over listings and bids.
- **Key Features**:
  - Match bids to listings
  - Execute trades
- **Module**: `src/agent_environment_lab/ai_native/market_clearing.py`

### CostModel

- **Purpose**: Cost and risk estimation for affordances, instruments, and routes.
- **Key Features**:
  - Estimate cost of operations
  - Estimate risk
- **Module**: `src/agent_environment_lab/ai_native/cost_model.py`

### OldworldFilesystem

- **Purpose**: Read-only filesystem affordance adapter.
- **Key Features**:
  - Scan files and directories
  - Read file contents
- **Module**: `src/agent_environment_lab/ai_native/oldworld_filesystem.py`

### OldworldGit

- **Purpose**: Read-only git repository affordance adapter.
- **Key Features**:
  - Get git status
  - Get diff summary
- **Module**: `src/agent_environment_lab/ai_native/oldworld_git.py`

### DeviceBus

- **Purpose**: Local device/resource affordance bus.
- **Key Features**:
  - List device affordances
  - Snapshot system resources
- **Module**: `src/agent_environment_lab/ai_native/device_bus.py`

### CommandSandbox

- **Purpose**: Capability-gated command sandbox wrapper.
- **Key Features**:
  - Define command policies
  - Execute commands with restrictions
  - Block dangerous commands
- **Module**: `src/agent_environment_lab/ai_native/command_sandbox.py`

### EvalHarness

- **Purpose**: Lightweight eval harness for AI-native tasks.
- **Key Features**:
  - Define eval tasks
  - Run evaluations
  - Score results
- **Module**: `src/agent_environment_lab/ai_native/eval_harness.py`

### InstrumentEvolution

- **Purpose**: Evolution engine for instrument variants.
- **Key Features**:
  - Create instrument variants
  - Run evolution experiments
- **Module**: `src/agent_environment_lab/ai_native/instrument_evolution.py`

### CapabilityGraph

- **Purpose**: Graph of capabilities, instruments, agents, and outcomes.
- **Key Features**:
  - Build capability graph
  - Query edges and nodes
- **Module**: `src/agent_environment_lab/ai_native/capability_graph.py`

### CausalMemoryMiner

- **Purpose**: Mine summaries from causal ledger traces.
- **Key Features**:
  - Mine insights from ledger
  - Generate summaries
- **Module**: `src/agent_environment_lab/ai_native/causal_memory_miner.py`

## Module Map

```
src/agent_environment_lab/ai_native/
├── __init__.py              # Package exports
├── cli.py                   # Unified CLI
├── daemon.py                # AIDaemon
├── daemon_http.py           # HTTP server/client for daemon
├── governance_cli.py        # Governance CLI
├── intent_cell.py           # IntentCell
├── state_capsule.py         # StateCapsule
├── capsule_transfer.py      # CapsuleTransferService
├── capsule_sync.py          # CapsuleSyncJournal
├── capability_wallet.py     # CapabilityWallet
├── agent_port.py            # AgentPort (in-process)
├── agent_port_http.py       # AgentPort HTTP transport
├── contract.py              # Contract
├── instrument.py            # InstrumentRegistry
├── instrument_forge.py      # InstrumentForge
├── instrument_evolution.py  # InstrumentEvolution
├── shadow_world.py          # ShadowWorld
├── affordance_miner.py      # AffordanceMiner
├── causal_ledger.py         # CausalLedger
├── causal_memory_miner.py   # CausalMemoryMiner
├── namespace.py             # NamespaceCatalog
├── market.py                # AgentMarket
├── market_clearing.py       # MarketClearingEngine
├── reputation.py            # ReputationLedger
├── verifier_mesh.py         # VerifierMesh
├── constraint_field.py      # ConstraintField
├── commit_protocol.py       # CommitProtocol
├── authority_audit.py       # AuthorityAudit
├── supervisor.py            # Supervisor
├── peer_discovery.py        # PeerDiscovery
├── mesh_router.py           # MeshRouter
├── attention_scheduler.py   # AttentionScheduler
├── escrow.py                # EscrowLedger
├── dispute.py               # DisputeResolver
├── cost_model.py            # CostModel
├── oldworld_filesystem.py   # OldworldFilesystem
├── oldworld_git.py          # OldworldGit
├── device_bus.py            # DeviceBus
├── command_sandbox.py       # CommandSandbox
├── eval_harness.py          # EvalHarness
├── capability_graph.py      # CapabilityGraph
└── tests/                   # Unit tests
```

## Data Flow

1. **Agent creates IntentCell** → IntentCell registers with AIDaemon
2. **IntentCell needs capability** → Queries CapabilityWallet
3. **Capability not available** → AgentMarket lists or bids
4. **Work requires contract** → Contract created between agents
5. **Contract execution** → VerifierMesh runs verifiers
6. **Commit proposal** → ConstraintField evaluates, CommitProtocol gates
7. **All operations logged** → CausalLedger records events
8. **Disputes** → DisputeResolver handles resolution
9. **Reputation updated** → ReputationLedger tracks scores
10. **Insights mined** → CausalMemoryMiner generates summaries
