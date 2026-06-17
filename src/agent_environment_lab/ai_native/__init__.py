"""
AI-native primitives for the agent-environment-lab.

This package provides the first AI-native computer objects:
- IntentCell: persistent goal actor (replaces "app/process")
- StateCapsule: transferable live work state (replaces "file/folder")
- CapabilityWallet: intent-bound capability wallet bridge
- AgentPort: machine-to-machine agent communication
- Contract Runtime: work between agents as a first-class state machine
- InstrumentRegistry: instrument registration and execution recording
- ShadowWorld: branch-before-commit execution environment
- AffordanceMiner: VM-facing capability discovery
- CausalLedger: causal event log (replaces ordinary logs)
- NamespaceCatalog: namespace catalog for logical paths
- AIDaemon: local AI-native daemon facade
- InstrumentForge: synthesize, test, and register instruments
- AgentMarket: local fake-credit market for AI-native capabilities
- ReputationLedger: agent reputation score tracking
- VerifierMesh: registry and runner for test/proof/check units
- ConstraintField: AI-native constraint field for commit policies
- CommitProtocol: branch commit protocol with verifier gating
- AuthorityAudit: lightweight authority auditor and secret scanner
- Supervisor: actor-style supervisor for local AI-native workers
- PeerDiscovery: peer discovery and agent cards
- MeshRouter: mesh router for peer selection by capability/reputation/cost
- AttentionScheduler: attention scheduler for human and model work queues
- EscrowLedger: fake-credit escrow ledger for agent contracts and market bids
- DisputeResolver: dispute records and simple verifier-backed resolution
- MarketClearingEngine: market matching over listings and bids
- CostModel: cost and risk estimation for affordances, instruments, and routes
- OldworldFilesystem: read-only filesystem affordance adapter
- OldworldGit: read-only git repository affordance adapter
- DeviceBus: local device/resource affordance bus
- CommandSandbox: capability-gated command sandbox wrapper
- EvalHarness: lightweight eval harness for AI-native tasks
- InstrumentEvolution: evolution engine for instrument variants
- CapabilityGraph: graph of capabilities, instruments, agents, and outcomes
- CausalMemoryMiner: mine summaries from causal ledger traces
- MemoryContradictionResolver: detect and resolve conflicting claims in memory
- LocalCommandSurfaceService: local reference service for command-plane state
- MemoryDecayAndExpiryEngine: apply decay, expiry, revalidation, tombstone, and retention policies to memory nodes
- InstrumentSandboxProfile: typed boundaries (command, filesystem, network, package, env, device) for instrument execution
- PortableSessionReplacement: capture, export, import and restore sessions as substrate state
"""

from .intent_cell import IntentCell, IntentEvent, IntentCellStore
from .state_capsule import StateCapsule, CapsuleEvent, StateCapsuleStore
from .capability_wallet import CapabilityWallet, WalletGrant
from .agent_port import AgentPort, SignedEnvelope, AgentPortMessage, InProcessAgentTransport
from .agent_port_http import AgentPortHTTPServer, AgentPortHTTPClient
from .contract import Contract, ContractProof, ContractEvent, ContractStore
from .instrument import InstrumentManifest, InstrumentRun, InstrumentRegistry
from .shadow_world import ShadowBranch, ShadowRunResult, ShadowWorld
from .affordance_miner import Affordance, AffordanceMiner
from .causal_ledger import CausalEvent, CausalLedger
from .namespace import NamespaceEntry, NamespaceCatalog, CANONICAL_ROOTS
from .daemon import AIDaemon
from .governance_cli import main as governance_cli_main
from .instrument_forge import ForgeRequest, ForgeResult, InstrumentForge, DeepSeekInstrumentProvider
from .capsule_transfer import CapsuleTransferRequest, CapsuleTransferResult, CapsuleTransferService
from .market import MarketListing, MarketBid, MarketEvent, AgentMarket
from .reputation import ReputationRecord, ReputationLedger
from .daemon_http import AIDaemonHTTPServer, AIDaemonHTTPClient
from .verifier_mesh import VerifierSpec, VerifierRun, VerifierMesh
from .constraint_field import (
    ConstraintField,
    ConstraintRule,
    ConstraintDecision,
    ConstraintContext,
    VALID_RULE_TYPES,
)
from .commit_protocol import (
    CommitProposal,
    CommitDecision,
    CommitRecord,
    CommitProtocol,
)
from .authority_audit import (
    AuditFinding,
    AuthorityAuditReport,
    audit_wallet,
    audit_text,
    audit_file,
    audit_files,
)
from .supervisor import Supervisor, WorkerSpec, WorkerRun, RestartPolicy
from .peer_discovery import (
    AgentCard,
    PeerRecord,
    PeerRegistry,
    create_card,
    verify_card,
    card_to_dict,
    card_from_dict,
)
from .mesh_router import (
    RouteRequest,
    RouteCandidate,
    RouteDecision,
    MeshRouter,
)
from .capsule_sync import (
    CapsuleSyncRecord,
    CapsuleConflict,
    CapsuleSyncJournal,
)
from .attention_scheduler import (
    AttentionItem,
    AttentionDecision,
    AttentionScheduler,
)
from .escrow import (
    Account,
    EscrowHold,
    LedgerEntry,
    EscrowLedger,
)
from .dispute import (
    DisputeCase,
    DisputeResolution,
    DisputeOutcome,
    DisputeResolver,
)
from .market_clearing import (
    MatchRequest,
    MatchResult,
    MarketClearingEngine,
)
from .cost_model import (
    CostEstimate,
    RiskEstimate,
    CostModel,
)
from .oldworld_filesystem import (
    OldworldFilesystem,
    FileObject,
    FileScanResult,
)
from .oldworld_git import (
    OldworldGit,
    GitStatus,
    GitDiffSummary,
)
from .device_bus import (
    DeviceAffordance,
    ResourceSnapshot,
    snapshot_resources,
)
from .command_sandbox import (
    CommandSandbox,
    CommandPolicy,
    CommandResult,
    DEFAULT_BLOCKED_COMMANDS,
)
from .eval_harness import (
    EvalTask,
    EvalRun,
    EvalScore,
    EvalHarness,
)
from .instrument_evolution import (
    InstrumentVariant,
    EvolutionRun,
    EvolutionEngine,
)
from .capability_graph import (
    CapabilityNode,
    CapabilityEdge,
    CapabilityGraph,
    EDGE_TYPES,
)
from .causal_memory_miner import (
    MinedInsight,
    CausalMemoryMiner,
)
from .memory_contradiction_resolver import (
    MemoryContradictionResolver,
    ResolutionPolicy,
    ResolutionStrategy,
    ResolutionOutcomeKind,
    Contradiction,
    ResolutionOutcome,
    ContradictionDetectionError,
    ContradictionResolutionError,
    NoContradictionsFoundError,
    ResolutionStrategyNotFoundError,
    ResolutionDeferredError,
    InsufficientEvidenceError,
)
from .multi_peer_mesh_simulator import (
    MultiPeerMeshSimulator,
    PeerConfig,
    PeerState,
    TransitionRecord,
    DuplicatePeerError,
    UnknownPeerError,
    InvalidProofError,
    InsufficientCapabilityError,
    RoutingFailedError,
    MeshSimulatorError,
)

from .resource_and_capital_allocation_controls import (
    ResourceAndCapitalAllocationControls,
    AllocationRecord,
    AllocationError,
    InsufficientAuthorityError,
    InvalidTrustZoneError,
    InvalidResourceTypeError,
    MissingProofError,
    InvalidAllocationStateError,
    AllocationNotFoundError,
)

from .local_command_surface_service import (
    LocalCommandSurfaceService,
    CommandSurfaceItem,
    ItemNotFoundError,
    InvalidStatusTransitionError,
    AuthorityDeniedError,
)

from .intent_preemption_model import (
    PreemptionContext,
    PreemptionDecision,
    PreemptionState,
    PreemptionEvent,
    PreemptionModel,
    PreemptionStateStore,
    InvalidPreemptionDecisionError,
    InvalidPreemptionTransitionError,
    PreemptionStateNotFoundError,
    DECISION_TYPES,
    PREEMPTION_STATUSES,
)

from .memory_decay_and_expiry_engine import (
    MemoryDecayAndExpiryEngine,
    DecayPolicy,
    DecayType,
    ExpiryPolicy,
    RetentionPolicy,
    RevalidationPolicy,
    DecayEngineConfig,
    MemoryNodeLifecycleState,
    PermissionDeniedError,
    DecayStateError,
    MemoryNotFoundError,
    MemoryDecayEngineError,
    InvalidConfigurationError,
)

from .instrument_sandbox_profile import (
    InstrumentSandboxProfile,
    InstrumentSandboxEnforcer,
    SandboxPolicyViolation,
    InvalidProfileError,
    InstrumentSandboxError,
)

from .capsule_delta_stream import (
    ADD,
    REMOVE,
    MODIFY,
    VALID_OPERATIONS,
    CapsuleDeltaError,
    InvalidDeltaError,
    ConflictError,
    DeltaEntry,
    hash_value,
    hash_capsule_state,
    compute_diff,
    CapsuleDeltaStream,
    stream_deltas,
)

from .portable_session_replacement import (
    SessionState,
    SessionError,
    SessionConflictError,
    SessionNotFoundError,
    SessionExpiredError,
    CapabilityDeniedError as SessionCapabilityDeniedError,
    VerificationFailureError as SessionVerificationFailureError,
    TransferRequirement,
    PortableSessionSnapshot,
    SessionSnapshotStore,
    PortableSessionManager,
    PortableSessionReplacementTask,
)

# Export the unified CLI main function
from .cli import main as cli_main

__all__ = [
    "IntentCell",
    "IntentEvent",
    "IntentCellStore",
    "StateCapsule",
    "CapsuleEvent",
    "StateCapsuleStore",
    "AgentPort",
    "SignedEnvelope",
    "AgentPortMessage",
    "InProcessAgentTransport",
    "AgentPortHTTPServer",
    "AgentPortHTTPClient",
    "Contract",
    "ContractProof",
    "ContractEvent",
    "ContractStore",
    "InstrumentManifest",
    "InstrumentRun",
    "InstrumentRegistry",
    "ShadowBranch",
    "ShadowRunResult",
    "ShadowWorld",
    "Affordance",
    "AffordanceMiner",
    "CausalEvent",
    "CausalLedger",
    "NamespaceEntry",
    "NamespaceCatalog",
    "CANONICAL_ROOTS",
    "AIDaemon",
    "governance_cli_main",
    "ForgeRequest",
    "ForgeResult",
    "InstrumentForge",
    "DeepSeekInstrumentProvider",
    "CapsuleTransferRequest",
    "CapsuleTransferResult",
    "CapsuleTransferService",
    "MarketListing",
    "MarketBid",
    "MarketEvent",
    "AgentMarket",
    "ReputationRecord",
    "ReputationLedger",
    "AIDaemonHTTPServer",
    "AIDaemonHTTPClient",
    "VerifierSpec",
    "VerifierRun",
    "VerifierMesh",
    "ConstraintField",
    "ConstraintRule",
    "ConstraintDecision",
    "ConstraintContext",
    "VALID_RULE_TYPES",
    "CommitProposal",
    "CommitDecision",
    "CommitRecord",
    "CommitProtocol",
    "AuditFinding",
    "AuthorityAuditReport",
    "audit_wallet",
    "audit_text",
    "audit_file",
    "audit_files",
    "Supervisor",
    "WorkerSpec",
    "WorkerRun",
    "RestartPolicy",
    "AgentCard",
    "PeerRecord",
    "PeerRegistry",
    "create_card",
    "verify_card",
    "card_to_dict",
    "card_from_dict",
    "RouteRequest",
    "RouteCandidate",
    "RouteDecision",
    "MeshRouter",
    "CapsuleSyncRecord",
    "CapsuleConflict",
    "CapsuleSyncJournal",
    "AttentionItem",
    "AttentionDecision",
    "AttentionScheduler",
    "Account",
    "EscrowHold",
    "LedgerEntry",
    "EscrowLedger",
    "DisputeCase",
    "DisputeResolution",
    "DisputeOutcome",
    "DisputeResolver",
    "MatchRequest",
    "MatchResult",
    "MarketClearingEngine",
    "CostEstimate",
    "RiskEstimate",
    "CostModel",
    "OldworldFilesystem",
    "FileObject",
    "FileScanResult",
    "OldworldGit",
    "GitStatus",
    "GitDiffSummary",
    "DeviceAffordance",
    "ResourceSnapshot",
    "snapshot_resources",
    "CommandSandbox",
    "CommandPolicy",
    "CommandResult",
    "DEFAULT_BLOCKED_COMMANDS",
    "EvalTask",
    "EvalRun",
    "EvalScore",
    "EvalHarness",
    "InstrumentVariant",
    "EvolutionRun",
    "EvolutionEngine",
    "CapabilityNode",
    "CapabilityEdge",
    "CapabilityGraph",
    "EDGE_TYPES",
    "MinedInsight",
    "CausalMemoryMiner",
    "MemoryContradictionResolver",
    "ResolutionPolicy",
    "ResolutionStrategy",
    "ResolutionOutcomeKind",
    "Contradiction",
    "ResolutionOutcome",
    "ContradictionDetectionError",
    "ContradictionResolutionError",
    "NoContradictionsFoundError",
    "ResolutionStrategyNotFoundError",
    "ResolutionDeferredError",
    "InsufficientEvidenceError",
    "MultiPeerMeshSimulator",
    "PeerConfig",
    "PeerState",
    "TransitionRecord",
    "DuplicatePeerError",
    "UnknownPeerError",
    "InvalidProofError",
    "InsufficientCapabilityError",
    "RoutingFailedError",
    "MeshSimulatorError",
    "ResourceAndCapitalAllocationControls",
    "AllocationRecord",
    "AllocationError",
    "InsufficientAuthorityError",
    "InvalidTrustZoneError",
    "InvalidResourceTypeError",
    "MissingProofError",
    "InvalidAllocationStateError",
    "AllocationNotFoundError",
    "LocalCommandSurfaceService",
    "CommandSurfaceItem",
    "ItemNotFoundError",
    "InvalidStatusTransitionError",
    "AuthorityDeniedError",
    "PreemptionContext",
    "PreemptionDecision",
    "PreemptionState",
    "PreemptionEvent",
    "PreemptionModel",
    "PreemptionStateStore",
    "InvalidPreemptionDecisionError",
    "InvalidPreemptionTransitionError",
    "PreemptionStateNotFoundError",
    "DECISION_TYPES",
    "PREEMPTION_STATUSES",
    "MemoryDecayAndExpiryEngine",
    "DecayPolicy",
    "DecayType",
    "ExpiryPolicy",
    "RetentionPolicy",
    "RevalidationPolicy",
    "DecayEngineConfig",
    "MemoryNodeLifecycleState",
    "PermissionDeniedError",
    "DecayStateError",
    "MemoryNotFoundError",
    "MemoryDecayEngineError",
    "InvalidConfigurationError",
    "InstrumentSandboxProfile",
    "InstrumentSandboxEnforcer",
    "SandboxPolicyViolation",
    "InvalidProfileError",
    "InstrumentSandboxError",
    # capsule delta stream exports
    "ADD",
    "REMOVE",
    "MODIFY",
    "VALID_OPERATIONS",
    "CapsuleDeltaError",
    "InvalidDeltaError",
    "ConflictError",
    "DeltaEntry",
    "hash_value",
    "hash_capsule_state",
    "compute_diff",
    "CapsuleDeltaStream",
    "stream_deltas",
    # portable session replacement exports
    "SessionState",
    "SessionError",
    "SessionConflictError",
    "SessionNotFoundError",
    "SessionExpiredError",
    "SessionCapabilityDeniedError",
    "SessionVerificationFailureError",
    "TransferRequirement",
    "PortableSessionSnapshot",
    "SessionSnapshotStore",
    "PortableSessionManager",
    "PortableSessionReplacementTask",
    "cli_main",
]
