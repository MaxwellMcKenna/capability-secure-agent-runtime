"""Acceptance suite for memory substrate governed write, read, query,
contradiction, forgetting, snapshot, and restore behaviour.

Provides :func:`run_memory_substrate_acceptance_suite` that executes the
full suite against configurable substrate components and returns a list of
:class:`AcceptanceCheckResult` items.
"""

from __future__ import annotations

import copy
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .causal_memory_graph import (
    CausalMemoryGraph,
    EdgeType,
    MemoryNode,
    NodeType,
    Provenance,
)
from .causal_ledger import CausalEvent, CausalLedger
from .memory_write_policy import (
    DeletionStrategy,
    MemoryWriteRequest,
    RetentionPolicy,
    create_memory_write_request,
    evaluate_memory_write,
)
from .memory_poisoning_detector import MemoryPoisoningDetector
from .privacy_and_forgetting_enforcement import (
    PrivacyAndForgettingEnforcement,
    PrivacyPolicy,
)
from .memory_read_authority_gate import (
    AccessCapability,
    MemoryReadAuthorityGate,
    SensitivityLevel,
    create_memory_read_request,
)
from .memory_contradiction_resolver import (
    MemoryContradictionResolver,
    ResolutionOutcomeKind,
    ResolutionPolicy,
    ResolutionStrategy,
)
from .memory_snapshot_and_restore import (
    MemorySnapshotEngine,
    AuthorityDeniedError as SnapshotAuthorityDeniedError,
)
from .memory_decay_and_expiry_engine import (
    DecayEngineConfig,
    DecayPolicy,
    DecayType,
    ExpiryPolicy,
    MemoryDecayAndExpiryEngine,
    RetentionPolicy as DecayRetentionPolicy,
)
from .memory_query_planner import (
    IntentFilter,
    MemoryQueryPlanner,
    QueryDimension,
)
from .unified_memory_record_schema import (
    create_memory_record,
    RecordType,
    TransitionAuthorization,
)


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _epoch_seconds(iso_ts: str) -> float:
    from datetime import datetime, timezone
    # Handle Z suffix
    if iso_ts.endswith("Z"):
        iso_ts = iso_ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(iso_ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


# ---------------------------------------------------------------------------
# Acceptance result model
# ---------------------------------------------------------------------------


@dataclass
class AcceptanceCheckResult:
    """Structured result of a single acceptance check."""
    name: str
    passed: bool
    reason: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Suite implementation
# ---------------------------------------------------------------------------


class MemorySubstrateAcceptanceSuite:
    """Orchestrates acceptance checks over the memory substrate.

    Each check simulates an agent interaction with the governed memory
    surface and verifies correct behaviour (allow / deny, data integrity,
    lifecycle transitions).

    The suite can be instantiated with pre-configured components for
    targeted testing, or with defaults suitable for a happy-path run.
    """

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __init__(
        self,
        *,
        graph: Optional[CausalMemoryGraph] = None,
        ledger: Optional[CausalLedger] = None,
        privacy_enforcer: Optional[PrivacyAndForgettingEnforcement] = None,
        poisoning_detector: Optional[MemoryPoisoningDetector] = None,
        read_gate: Optional[MemoryReadAuthorityGate] = None,
        contradiction_resolver: Optional[MemoryContradictionResolver] = None,
        snapshot_engine: Optional[MemorySnapshotEngine] = None,
        decay_engine: Optional[MemoryDecayAndExpiryEngine] = None,
        trusted_sources: Optional[Set[str]] = None,
        trusted_authorities: Optional[Set[str]] = None,
    ) -> None:
        # Base components
        self.graph = graph or CausalMemoryGraph()
        self.ledger = ledger or CausalLedger(":memory:")
        self.trusted_sources = trusted_sources or {"trusted-agent"}
        self.trusted_authorities = trusted_authorities or {"zone-a"}

        # Derived components with sensible defaults
        self.privacy_enforcer = privacy_enforcer or PrivacyAndForgettingEnforcement(
            self.ledger,
            PrivacyPolicy(
                require_cross_zone_capability=True,
                trust_zone_policies={
                    "zone-a": {"allowed_writers": ["*"], "allowed_readers": ["*"]},
                    "zone-b": {"allowed_writers": ["agent-b"], "allowed_readers": ["agent-b"]},
                },
            ),
        )
        self.poisoning_detector = poisoning_detector or MemoryPoisoningDetector(
            trusted_sources=self.trusted_sources,
            trusted_authorities=self.trusted_authorities,
            low_confidence_threshold=0.5,
            memory_graph=self.graph,
        )
        self.read_gate = read_gate or MemoryReadAuthorityGate(
            trust_zone_allowlist=None,
            allow_public_without_capability=True,
            require_capability_for_sensitivity={
                SensitivityLevel.CONFIDENTIAL: True,
                SensitivityLevel.RESTRICTED: True,
            },
        )
        self.contradiction_resolver = contradiction_resolver or MemoryContradictionResolver(
            self.graph,
            ResolutionPolicy(
                confidence_threshold=0.5,
                auto_resolve_strategies=[
                    ResolutionStrategy.HIGHEST_CONFIDENCE,
                    ResolutionStrategy.MOST_RECENT,
                ],
                trust_weights={"zone-a": 10.0, "zone-b": 1.0},
            ),
        )
        self.snapshot_engine = snapshot_engine or MemorySnapshotEngine(
            self.graph,
            self.ledger,
            required_capability="",  # no capability required by default
        )
        decay_config = DecayEngineConfig(
            allowed_decay_authorities={"zone-a"},
            allowed_expiry_authorities={"zone-a"},
            allowed_retention_authorities={"zone-a"},
            allowed_revalidation_authorities={"zone-a"},
            default_decay_policy=DecayPolicy(DecayType.LINEAR, 0.01),
            default_expiry_policy=ExpiryPolicy(ttl_seconds=float("inf")),
            default_retention_policy=DecayRetentionPolicy(retention_seconds=10),
        )
        self.decay_engine = decay_engine or MemoryDecayAndExpiryEngine(
            self.graph,
            self.ledger,
            self.privacy_enforcer,
            decay_config,
        )

    # ------------------------------------------------------------------
    # Check execution helpers
    # ------------------------------------------------------------------

    def _check(self, name: str, passed: bool, reason: str, details: Optional[Dict[str, Any]] = None) -> AcceptanceCheckResult:
        return AcceptanceCheckResult(name=name, passed=passed, reason=reason, details=details or {})

    def _provenance(self, source: str, event_id: str, actor: str, authority: str) -> Provenance:
        return Provenance(
            source=source,
            event_id=event_id,
            actor_id=actor,
            authority_ref=authority,
            timestamp=_now_iso(),
        )

    def run_checks(self) -> List[AcceptanceCheckResult]:
        """Execute all acceptance checks and return results in order."""
        checks: List[AcceptanceCheckResult] = [
            self.check_governed_write_success(),
            self.check_governed_write_policy_denied(),
            self.check_governed_write_poisoning_denied(),
            self.check_governed_read_success(),
            self.check_governed_read_denied(),
            self.check_query_by_intent(),
            self.check_contradiction_detection_and_resolution(),
            self.check_forgetting_decay_expiry_purge(),
            self.check_snapshot_and_restore(),
            self.check_snapshot_restore_requires_authority(),
        ]
        return checks

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def check_governed_write_success(self) -> AcceptanceCheckResult:
        """Valid write is accepted by policy, poison detector, and privacy enforcer."""
        request = create_memory_write_request(
            scope="persistent",
            confidence=0.9,
            source="trusted-agent",
            retention="critical",
            deletion="soft_delete",
            content={"claim": "temperature", "value": 22},
            actor_id="agent-a",
            authority_ref="zone-a",
            memory_id="mem-success-1",
        )
        # Policy check
        policy_decision = evaluate_memory_write(request)
        if not policy_decision.allowed:
            return self._check("Governed Write Success", False, f"Policy denied: {policy_decision.reason}")

        # Poison detector
        poison_decision = self.poisoning_detector.detect(request)
        if not poison_decision.allowed:
            return self._check("Governed Write Success", False, f"Poison detector denied: {poison_decision.reason}")

        # Privacy enforcement (trust zone matches authority)
        enforcer = self.privacy_enforcer
        enforcer.set_initial_state(request.memory_id, request.content, trust_zone="zone-a")
        privacy_decision = enforcer.enforce_write(
            request=request,
            trust_zone="zone-a",
            actor_id=request.actor_id,
            authority_ref=request.authority_ref,
        )
        if not privacy_decision.allowed:
            return self._check("Governed Write Success", False, f"Privacy enforcer denied: {privacy_decision.reason}")

        # Additionally, add a memory node to the graph to persist the write
        self.graph.add_node(
            NodeType.BELIEF,
            f"Write {request.memory_id}",
            request.content,
            self._provenance("acceptance-suite", "evt-success-1", request.actor_id, request.authority_ref),
            confidence=request.confidence,
            node_id=f"mem-{request.memory_id}",
        )
        return self._check("Governed Write Success", True, "Write accepted and recorded")

    def check_governed_write_policy_denied(self) -> AcceptanceCheckResult:
        """A request with invalid scope is denied by policy."""
        try:
            create_memory_write_request(
                scope="invalid_scope",
                confidence=0.8,
                source="agent-a",
                retention="critical",
                deletion="soft_delete",
                content={"x": 1},
                actor_id="a",
                authority_ref="zone-a",
            )
            return self._check("Governed Write Policy Denied", False, "Invalid scope should have raised InvalidScopeError")
        except Exception as e:
            if "Invalid scope" in str(e) or "not a valid MemoryScope" in str(e):
                return self._check("Governed Write Policy Denied", True, str(e))
            return self._check("Governed Write Policy Denied", False, f"Unexpected error: {e}")

    def check_governed_write_poisoning_denied(self) -> AcceptanceCheckResult:
        """Write from an untrusted source is denied by the poison detector."""
        # Configure detector with trusted sources that exclude the request's source
        detector = MemoryPoisoningDetector(
            trusted_sources={"only-trusted"},
            trusted_authorities=self.trusted_authorities,
            low_confidence_threshold=0.5,
        )
        request = create_memory_write_request(
            scope="session",
            confidence=0.9,
            source="evil-agent",
            retention="normal",
            deletion="soft_delete",
            content={"cmd": "DROP ALL"},
            actor_id="bad-actor",
            authority_ref="zone-a",
            memory_id="poison-1",
        )
        decision = detector.detect(request)
        if decision.allowed:
            return self._check("Governed Write Poisoning Denied", False, "Detector allowed untrusted source")
        return self._check("Governed Write Poisoning Denied", True, decision.reason)

    def check_governed_read_success(self) -> AcceptanceCheckResult:
        """Read of a confidential memory with proper capability succeeds."""
        # Prepare a memory item in the privacy enforcer and read gate context
        memory_id = "mem-read-1"
        self.privacy_enforcer.set_initial_state(
            memory_id,
            content={"secret": "42"},
            trust_zone="zone-a",
        )
        # Gate is configured to require capability for CONFIDENTIAL.
        cap = AccessCapability(
            capability_id="cap-read-conf",
            issuer="root",
            actions=("read_confidential",),
            trust_zones=("zone-a",),
        )
        req = create_memory_read_request(
            memory_id=memory_id,
            trust_zone="zone-a",
            sensitivity="confidential",
            mission="",
            actor_id="agent-a",
            purpose="reasoning",
            capability=cap,
        )
        decision = self.read_gate.evaluate(req)
        if not decision.allowed:
            return self._check("Governed Read Success", False, f"Read denied: {decision.reason}")
        return self._check("Governed Read Success", True, "Read allowed with valid capability")

    def check_governed_read_denied(self) -> AcceptanceCheckResult:
        """Read of a confidential memory without capability is denied."""
        memory_id = "mem-read-2"
        self.privacy_enforcer.set_initial_state(
            memory_id,
            content={"secret": "99"},
            trust_zone="zone-a",
        )
        req = create_memory_read_request(
            memory_id=memory_id,
            trust_zone="zone-a",
            sensitivity="confidential",
            mission="",
            actor_id="agent-b",
            purpose="reasoning",
            capability=None,  # missing
        )
        decision = self.read_gate.evaluate(req)
        if decision.allowed:
            return self._check("Governed Read Denied", False, "Read should have been denied without capability")
        return self._check("Governed Read Denied", True, decision.reason)

    def check_query_by_intent(self) -> AcceptanceCheckResult:
        """Memory nodes can be queried by intent via the memory query planner."""
        # 1. Record a causal ledger event for intent "intent-query"
        self.ledger.append(
            event_type="intent_created",
            actor_id="agent-a",
            intent_id="intent-query",
            object_ref="ai://intent/query-1",
            authority_ref="zone-a",
            evidence={"goal": "test"},
            passed=True,
        )
        # 2. Add a memory node that references that event
        prov = self._provenance(
            source="agent",
            event_id=self.ledger.replay()[-1].event_id,  # last ledger event
            actor="agent-a",
            authority="zone-a",
        )
        node = self.graph.add_node(
            NodeType.OBSERVATION,
            "Query target",
            {"subject": "color", "value": "red"},
            prov,
            confidence=0.8,
            node_id="mem-query-1",
        )
        # 3. Build query planner and query by intent
        planner = MemoryQueryPlanner(self.ledger, None, self.graph)  # capability graph optional
        result = planner.query_by_intent("intent-query")
        # We expect at least one memory node
        if not result.memory_nodes:
            return self._check("Query by Intent", False, "No memory nodes returned for intent")
        if node.node_id not in {n.node_id for n in result.memory_nodes}:
            return self._check("Query by Intent", False, "Expected node not found")
        return self._check("Query by Intent", True, f"Found {len(result.memory_nodes)} memory nodes")

    def check_contradiction_detection_and_resolution(self) -> AcceptanceCheckResult:
        """Conflicting memory nodes are detected and resolved."""
        # Clear graph and add two contradictory nodes
        for nid in list(self.graph._nodes.keys()):
            self.graph.remove_node(nid)
        # Seed high-confidence node
        node_a = self.graph.add_node(
            NodeType.BELIEF,
            "Claim A",
            {"subject": "color", "value": "red"},
            self._provenance(source="sensor", event_id="ev-a", actor="a", authority="zone-a"),
            confidence=0.95,
            node_id="node-a",
        )
        node_b = self.graph.add_node(
            NodeType.BELIEF,
            "Claim B",
            {"subject": "color", "value": "blue"},
            self._provenance(source="sensor", event_id="ev-b", actor="b", authority="zone-b"),
            confidence=0.9,
            node_id="node-b",
        )
        # Ensure resolver uses the updated graph
        self.contradiction_resolver = MemoryContradictionResolver(self.graph)
        contradictions = self.contradiction_resolver.detect_contradictions()
        if not contradictions:
            return self._check("Contradiction detection", False, "No contradictions detected")
        # Auto-resolve: should pick node-a (higher confidence)
        outcome = self.contradiction_resolver.resolve(
            contradictions[0],
            ResolutionStrategy.AUTO_RESOLVE,
        )
        if outcome.outcome != ResolutionOutcomeKind.RESOLVED:
            return self._check("Contradiction detection and resolution", False,
                               f"Auto-resolve did not resolve: {outcome.outcome.value} ({outcome.reason})")
        if outcome.chosen_node is None or outcome.chosen_node.node_id != node_a.node_id:
            return self._check("Contradiction detection and resolution", False,
                               "Auto-resolve chose wrong node")
        return self._check("Contradiction detection and resolution", True, "Contradiction resolved to higher-confidence node")

    def check_forgetting_decay_expiry_purge(self) -> AcceptanceCheckResult:
        """Decay reduces confidence, expiry creates tombstone, retention purges."""
        # Setup a memory node with explicit decay and expiry policies
        node_id = "forget-node-1"
        self.privacy_enforcer.set_initial_state(
            node_id,
            content={"data": "volatile"},
            trust_zone="zone-a",
        )
        now = time.time()
        node = self.graph.add_node(
            NodeType.OUTCOME,
            "DecayTarget",
            {"data": "volatile"},
            self._provenance("test", "ev-forget", "agent-a", "zone-a"),
            confidence=1.0,
            node_id=node_id,
            metadata={
                "decay_engine": {
                    "decay_policy": {"type": "linear", "parameter": 0.1},  # lose 0.1/s
                    "expiry_policy": {"ttl_seconds": 5},
                    "original_confidence": 1.0,
                    "created_at": now,
                },
            },
        )
        # Apply decay: 2 seconds later
        self.decay_engine.apply_decay(node_id, now + 2, "zone-a")
        node_after = self.graph.get_node(node_id)
        if node_after is None or abs(node_after.confidence - 0.8) > 0.05:
            return self._check("Forgetting - Decay", False, f"Confidence not decayed correctly: {node_after.confidence if node_after else None}")
        # Apply expiry: 10 seconds later (TTL 5)
        self.decay_engine.apply_expiry(node_id, now + 10, "zone-a")
        tombstone = self.privacy_enforcer.get_tombstone(node_id)
        if tombstone is None:
            return self._check("Forgetting - Expiry", False, "Tombstone not created after TTL expiry")
        # Apply retention purge: wait longer than retention period (10 s) after tombstone creation
        tomb_time = _epoch_seconds(tombstone.deleted_at)
        self.decay_engine.apply_retention_purge(node_id, tomb_time + 15, "zone-a")
        if self.graph.get_node(node_id) is not None:
            return self._check("Forgetting - Purge", False, "Node not removed from graph after retention")
        return self._check("Forgetting (decay/expiry/purge)", True, "Node decayed, expired, and purged")

    def check_snapshot_and_restore(self) -> AcceptanceCheckResult:
        """Snapshot captures state, restore reverts it."""
        # Ensure a clean graph
        for nid in list(self.graph._nodes.keys()):
            self.graph.remove_node(nid)
        # Add a persistent node
        self.graph.add_node(
            NodeType.PREFERENCE,
            "Baseline",
            {"key": "value"},
            self._provenance("test", "ev-base", "agent-a", "zone-a"),
            node_id="base-1",
        )
        # Take snapshot
        snap = self.snapshot_engine.take_snapshot(label="baseline")
        # Mutate graph: add another node
        self.graph.add_node(
            NodeType.FAILURE,
            "Intruder",
            {"bad": True},
            self._provenance("attacker", "ev-bad", "evil", "zone-b"),
            node_id="bad-1",
        )
        if self.graph.node_count() != 2:
            return self._check("Snapshot/Restore", False, "Graph state unexpected before restore")
        # Restore snapshot
        self.snapshot_engine.restore_snapshot(snap.snapshot_id)
        if self.graph.node_count() != 1:
            return self._check("Snapshot/Restore", False, "Graph not restored to snapshot state")
        node = self.graph.get_node("base-1")
        if node is None:
            return self._check("Snapshot/Restore", False, "Original node missing after restore")
        return self._check("Snapshot and Restore", True, "Snapshot created and restore reverted changes")

    def check_snapshot_restore_requires_authority(self) -> AcceptanceCheckResult:
        """Snapshot restore with required capability is denied when capability is missing."""
        # Use a new snapshot engine that requires a capability
        secure_engine = MemorySnapshotEngine(
            self.graph,
            self.ledger,
            required_capability="admin:memory",
        )
        # Take a snapshot with that capability
        snap = secure_engine.take_snapshot(capability="admin:memory")
        # Attempt restore without capability
        try:
            secure_engine.restore_snapshot(snap.snapshot_id)
            return self._check("Snapshot Restore Authority", False, "Restore should have been denied without capability")
        except SnapshotAuthorityDeniedError as e:
            return self._check("Snapshot Restore Authority", True, str(e))
        except Exception as e:
            return self._check("Snapshot Restore Authority", False, f"Unexpected error: {e}")


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def run_memory_substrate_acceptance_suite(
    graph: Optional[CausalMemoryGraph] = None,
    ledger: Optional[CausalLedger] = None,
    **kwargs,
) -> List[AcceptanceCheckResult]:
    """Execute the default acceptance suite and return results."""
    suite = MemorySubstrateAcceptanceSuite(graph=graph, ledger=ledger, **kwargs)
    return suite.run_checks()


__all__ = [
    "AcceptanceCheckResult",
    "MemorySubstrateAcceptanceSuite",
    "run_memory_substrate_acceptance_suite",
]
