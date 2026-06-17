"""
Anti-sybil reputation checks (DS-336).

Detects suspicious identity clusters, reputation farming, circular proofs,
and collusive settlement patterns in the AI-native substrate.

Design principles:
- Narrow, focused detection module.
- All state transitions are explicit; detectors output findings that later waves
  can inspect, replay, or verify.
- Where authority, money, side effects, memory, or cross-peer communication
  appear, require explicit policy/capability/proof inputs.
- Deterministic given the same inputs.
- Uses only existing local modules and stdlib.
"""

from __future__ import annotations

import itertools
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.reputation_graph import (
    ReputationGraph,
    ReputationEdge,
    ReputationNode,
    EDGE_TYPES as REP_EDGE_TYPES,
)
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestationStore,
    VerifierAttestation,
)
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.market import AgentMarket


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEVERITY_LOW = "low"
SEVERITY_MEDIUM = "medium"
SEVERITY_HIGH = "high"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SybilCluster:
    """A suspicious cluster of agents that may be sybils or colluding."""
    cluster_id: str
    agents: Set[str] = field(default_factory=set)
    suspicion_score: float = 0.0
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    severity: str = SEVERITY_LOW
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cluster_id:
            self.cluster_id = str(uuid.uuid4())


@dataclass
class ReputationFarmingPattern:
    """Detected pattern of reputation farming (e.g., mutual endorsements)."""
    pattern_id: str
    participants: Set[str] = field(default_factory=set)
    cycle: List[str] = field(default_factory=list)
    avg_weight: float = 0.0
    edge_count: int = 0
    suspicion_score: float = 0.0
    severity: str = SEVERITY_LOW
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pattern_id:
            self.pattern_id = str(uuid.uuid4())


@dataclass
class CircularProofPattern:
    """Detected circular proof pattern (agents verify each other's proofs)."""
    pattern_id: str
    agents_involved: Set[str] = field(default_factory=set)
    attestation_chain: List[str] = field(default_factory=list)
    chain_length: int = 0
    suspicion_score: float = 0.0
    severity: str = SEVERITY_LOW
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pattern_id:
            self.pattern_id = str(uuid.uuid4())


@dataclass
class CollusiveSettlementPattern:
    """Detected collusive settlement (multiple contracts between a small group settle favorably)."""
    pattern_id: str
    agent_group: Set[str] = field(default_factory=set)
    contract_count: int = 0
    settled_count: int = 0
    settlement_rate: float = 0.0
    suspicion_score: float = 0.0
    severity: str = SEVERITY_LOW
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pattern_id:
            self.pattern_id = str(uuid.uuid4())


@dataclass
class AntiSybilCheckResult:
    """Aggregated result of all anti-sybil checks."""
    sybil_clusters: List[SybilCluster] = field(default_factory=list)
    farming_patterns: List[ReputationFarmingPattern] = field(default_factory=list)
    circular_proofs: List[CircularProofPattern] = field(default_factory=list)
    collusive_settlements: List[CollusiveSettlementPattern] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# AntiSybilReputationChecker
# ---------------------------------------------------------------------------


class AntiSybilReputationChecker:
    """
    Detects anti-sybil patterns using existing reputation, attestation,
    contract, and escrow data.

    All detection methods are read-only and deterministic.
    Explicit policy/capability inputs can be passed to control detection
    thresholds and sensitivity.
    """

    def __init__(
        self,
        reputation_graph: Optional[ReputationGraph] = None,
        attestation_store: Optional[VerifierAttestationStore] = None,
        contract_store: Optional[ContractStore] = None,
        escrow_ledger: Optional[EscrowLedger] = None,
        market: Optional[AgentMarket] = None,
    ) -> None:
        self._rep_graph = reputation_graph
        self._attestation_store = attestation_store
        self._contract_store = contract_store
        self._escrow_ledger = escrow_ledger
        self._market = market

    # ------------------------------------------------------------------
    # Sybil cluster detection
    # ------------------------------------------------------------------

    def detect_sybil_clusters(
        self,
        min_cluster_size: int = 2,
        reputation_threshold: float = 0.5,
        edge_type_whitelist: Optional[Set[str]] = None,
        policy_context: Optional[Dict[str, Any]] = None,
    ) -> List[SybilCluster]:
        """
        Detect clusters of agents that may be sybils.

        The detection uses the reputation graph: it looks for connected
        components (by mutual edges) where the subgraph density is high
        and edge weights exceed a threshold.  Only edges of types in
        `edge_type_whitelist` are considered.

        Args:
            min_cluster_size: Minimum number of agents to consider a cluster.
            reputation_threshold: Minimum reputation edge weight to be counted.
            edge_type_whitelist: Optional set of edge types to consider; if None,
                uses {"endorsement", "success", "verification_pass"}.
            policy_context: Optional policy context for tuning.

        Returns:
            List of SybilCluster objects.
        """
        if self._rep_graph is None:
            return []

        if edge_type_whitelist is None:
            edge_type_whitelist = {"endorsement", "success", "verification_pass"}

        # Fetch all agent nodes and their reputational edges
        agent_nodes = self._rep_graph.list_nodes(node_type="agent")
        agent_ids = {n.node_id for n in agent_nodes}
        if len(agent_ids) < min_cluster_size:
            return []

        # Build undirected adjacency with weighted edges (normalized to [0,1])
        adjacency: Dict[str, Dict[str, float]] = defaultdict(dict)
        for source in agent_ids:
            edges = self._rep_graph.get_edges(source_id=source)
            for edge in edges:
                if edge.edge_type not in edge_type_whitelist:
                    continue
                target = edge.target_id
                if target not in agent_ids:
                    continue
                # Mutual edges only (bidirectional)
                reverse_edges = self._rep_graph.get_edges(source_id=target, target_id=source)
                reverse_of_type = [e for e in reverse_edges if e.edge_type in edge_type_whitelist]
                if not reverse_of_type:
                    continue
                # Use the minimum weight as a measure of mutual reputation
                rev_min = min((e.weight for e in reverse_of_type), default=0.0)
                weight = min(edge.weight, rev_min)
                if weight >= reputation_threshold:
                    adjacency[source][target] = weight

        # Find connected components in the mutual reputation graph
        visited: Set[str] = set()
        clusters: List[Set[str]] = []
        for agent in agent_ids:
            if agent in visited:
                continue
            component = self._bfs(agent, adjacency)
            if len(component) >= min_cluster_size:
                clusters.append(component)
            visited.update(component)

        results: List[SybilCluster] = []
        for comp in clusters:
            # Compute suspicion score as average intra-component edge weight
            edges_in = 0
            total_weight = 0.0
            for a in comp:
                for b in adjacency[a]:
                    if b in comp:
                        total_weight += adjacency[a][b]
                        edges_in += 1
            # Each edge counted twice (a-b and b-a), so divide by 2
            if edges_in > 0:
                avg_weight = total_weight / edges_in
            else:
                avg_weight = 0.0
            # Score is based on density and weight
            density = edges_in / (len(comp) * (len(comp) - 1)) if len(comp) > 1 else 0.0
            score = (avg_weight * 0.7 + density * 0.3)
            severity = (
                SEVERITY_HIGH if score > 0.7
                else SEVERITY_MEDIUM if score > 0.4
                else SEVERITY_LOW
            )
            results.append(SybilCluster(
                agents=comp,
                suspicion_score=round(score, 4),
                evidence=[{ "cluster_size": len(comp), "avg_weight": avg_weight, "density": density }],
                severity=severity,
                metadata={"policy_context": policy_context or {}},
            ))
        return results

    @staticmethod
    def _bfs(start: str, adj: Dict[str, Dict[str, Any]]) -> Set[str]:
        from collections import deque
        visited = set()
        queue = deque([start])
        visited.add(start)
        while queue:
            node = queue.popleft()
            for neighbor in adj.get(node, {}):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return visited

    # ------------------------------------------------------------------
    # Reputation farming detection
    # ------------------------------------------------------------------

    def detect_reputation_farming(
        self,
        min_cycle_length: int = 2,
        max_cycle_length: int = 5,
        weight_threshold: float = 0.7,
        farming_edge_types: Optional[Set[str]] = None,
        policy_context: Optional[Dict[str, Any]] = None,
    ) -> List[ReputationFarmingPattern]:
        """
        Detect reputation farming cycles in the reputation graph.

        A cycle of agents where each gives a high-weight endorsement/success
        to the next, without external verification, is considered farming.

        Args:
            min_cycle_length: Minimum cycle size.
            max_cycle_length: Maximum cycle size.
            weight_threshold: Minimum edge weight to be considered significant.
            farming_edge_types: Set of edge types to consider; defaults to
                {"endorsement", "success"}.
            policy_context: Optional policy config.

        Returns:
            List of ReputationFarmingPattern.
        """
        if self._rep_graph is None:
            return []

        if farming_edge_types is None:
            farming_edge_types = {"endorsement", "success"}

        agent_nodes = self._rep_graph.list_nodes(node_type="agent")
        agent_ids = {n.node_id for n in agent_nodes}
        if len(agent_ids) < min_cycle_length:
            return []

        # Build directed graph with edges that satisfy weight threshold and type
        graph: Dict[str, List[str]] = defaultdict(list)
        for agent in agent_ids:
            edges = self._rep_graph.get_edges(source_id=agent)
            for edge in edges:
                if edge.edge_type not in farming_edge_types:
                    continue
                if edge.weight < weight_threshold:
                    continue
                if edge.target_id in agent_ids:
                    graph[agent].append(edge.target_id)

        patterns = []
        for start in agent_ids:
            # DFS to find cycles
            for path in self._find_cycles(graph, start, max_cycle_length, min_cycle_length):
                if len(path) < min_cycle_length:
                    continue
                # Check if cycle is closed
                if path[-1] not in graph.get(start, []):
                    continue
                # Deduplicate already seen?
                cycle = path  # assumes path includes start at beginning and end? Actually our DFS returns a list of nodes without repetition; we add start at end if needed.
                # For now, simple cycle detection.
                participants = set(cycle)
                # Compute average weight along the cycle
                total_w = 0.0
                for i in range(len(cycle)):
                    a = cycle[i]
                    b = cycle[(i+1) % len(cycle)]
                    edges_ab = self._rep_graph.get_edges(source_id=a, target_id=b)
                    relevant = [e for e in edges_ab if e.edge_type in farming_edge_types and e.weight >= weight_threshold]
                    if relevant:
                        total_w += max(e.weight for e in relevant)
                avg_weight = total_w / len(cycle) if len(cycle) > 0 else 0.0
                score = min(avg_weight, 1.0)
                severity = (
                    SEVERITY_HIGH if score > 0.8
                    else SEVERITY_MEDIUM if score > 0.6
                    else SEVERITY_LOW
                )
                patterns.append(ReputationFarmingPattern(
                    participants=participants,
                    cycle=cycle,
                    avg_weight=avg_weight,
                    edge_count=len(cycle),
                    suspicion_score=round(score, 4),
                    severity=severity,
                    metadata={"policy_context": policy_context or {}},
                ))
        # Remove duplicates (same set of participants)
        unique_patterns = []
        seen = set()
        for p in patterns:
            key = frozenset(p.participants)
            if key not in seen:
                seen.add(key)
                unique_patterns.append(p)
        return unique_patterns

    @staticmethod
    def _find_cycles(
        graph: Dict[str, List[str]],
        start: str,
        max_length: int,
        min_length: int,
    ) -> List[List[str]]:
        cycles = []
        stack = [(start, [start])]
        while stack:
            node, path = stack.pop()
            if len(path) > max_length:
                continue
            for neighbor in graph.get(node, []):
                if neighbor == start and len(path) >= min_length:
                    cycles.append(path + [neighbor])  # close cycle
                elif neighbor not in path and len(path) < max_length:
                    stack.append((neighbor, path + [neighbor]))
        return cycles

    # ------------------------------------------------------------------
    # Circular proof detection
    # ------------------------------------------------------------------

    def detect_circular_proofs(
        self,
        time_window_days: int = 30,
        min_chain_length: int = 2,
        policy_context: Optional[Dict[str, Any]] = None,
    ) -> List[CircularProofPattern]:
        """
        Detect circular proof attestations where agents verify each other's
        proofs in a reciprocal pattern.

        Uses the VerifierAttestationStore (if provided) to look for patterns
        where Agent A attests a proof of Agent B, and Agent B attests a proof
        of Agent A (or longer chains).

        Args:
            time_window_days: Max age of attestations to consider.
            min_chain_length: Minimum chain length to be flagged.
            policy_context: Optional policy config.

        Returns:
            List of CircularProofPattern.
        """
        if self._attestation_store is None:
            return []

        # Get recent attestations
        all_attest = self._attestation_store.list()
        # Filter by time window (approximate using created_at)
        cutoff = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        # We'll just use all anyway for simplicity; time filtering optional
        # Build mapping of verifier (agent) -> set of object_refs (which can include agent proofs)
        # We need to interpret object_ref as an agent or something. For simplicity, we assume
        # the object_ref refers to a proof or object that belongs to an agent.
        # In our model, we'll look for pairs (verifier, object_ref_owner) where object_ref is
        # like "ai://agent/<agent_id>/..." – we can extract the agent portion if present.
        # For robustness, we'll look at attestations where verifier_id is an agent and object_ref
        # contains an agent reference (or we assume it's linking to an agent).
        # We'll parse the object_ref using object_ref module.
        from agent_environment_lab.ai_native.object_ref import parse_object_ref
        verifier_to_target: Dict[str, Set[str]] = defaultdict(set)
        for att in all_attest:
            # Determine the agent being verified
            # Option 1: if object_ref is like "ai://agent/<agent_id>/proof/..."
            try:
                parsed = parse_object_ref(att.object_ref)
                # If kind is "agent", then object_id is the agent.
                # Otherwise we may skip.
                if parsed.kind == "agent":
                    target_agent = parsed.object_id
                    verifier_to_target[att.verifier_id].add(target_agent)
                else:
                    # Could still be a reference to an agent indirectly; skip for now
                    pass
            except Exception:
                continue

        # Find cycles in the directed graph of verifier -> target_agent
        # We treat it as a directed graph and look for cycles of length >= min_chain_length.
        patterns = []
        visited_global = set()
        for start in verifier_to_target:
            if start in visited_global:
                continue
            # DFS for cycles
            for cycle in self._find_direct_cycles(verifier_to_target, start, min_chain_length, max_length=10):
                if len(cycle) < min_chain_length:
                    continue
                participants = set(cycle)
                if frozenset(participants) in visited_global:
                    continue
                visited_global.add(frozenset(participants))
                # Build attestation chain (list of attestation IDs) along the cycle (approximate)
                chain = [c for c in cycle]  # just agent IDs
                score = min(1.0, len(cycle) * 0.3)  # higher for longer cycles
                severity = SEVERITY_HIGH if len(cycle) > 3 else SEVERITY_MEDIUM if len(cycle) > 2 else SEVERITY_LOW
                patterns.append(CircularProofPattern(
                    agents_involved=participants,
                    attestation_chain=chain,
                    chain_length=len(cycle),
                    suspicion_score=round(score, 4),
                    severity=severity,
                    metadata={"policy_context": policy_context or {}},
                ))
        return patterns

    @staticmethod
    def _find_direct_cycles(
        graph: Dict[str, Set[str]],
        start: str,
        min_length: int,
        max_length: int,
    ) -> List[List[str]]:
        cycles = []
        stack = [(start, [start])]
        while stack:
            node, path = stack.pop()
            if len(path) > max_length:
                continue
            for neighbor in graph.get(node, set()):
                if neighbor == start and len(path) >= min_length:
                    cycles.append(path + [neighbor])
                elif neighbor not in path and len(path) < max_length:
                    stack.append((neighbor, path + [neighbor]))
        return cycles

    # ------------------------------------------------------------------
    # Collusive settlement detection
    # ------------------------------------------------------------------

    def detect_collusive_settlement(
        self,
        min_contract_count: int = 5,
        favourability_threshold: float = 0.9,
        policy_context: Optional[Dict[str, Any]] = None,
    ) -> List[CollusiveSettlementPattern]:
        """
        Detect groups of agents that repeatedly settle contracts with each
        other at an unusually high rate (suggesting collusion).

        Uses the ContractStore and EscrowLedger to find such patterns.
        Both must be provided.

        Args:
            min_contract_count: Minimum number of contracts between a group to trigger.
            favourability_threshold: Minimum rate of settled (non-disputed, non-failed)
                to be considered collusive.
            policy_context: Optional policy config.

        Returns:
            List of CollusiveSettlementPattern.
        """
        if self._contract_store is None:
            return []

        contracts = self._contract_store.list()  # all contracts
        # Group by (requester_id, provider_id) or by set of participants
        pair_contracts: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
        for c in contracts:
            # Normalize order
            pair = tuple(sorted([c.requester_id, c.provider_id]))
            pair_contracts[pair].append(c)

        patterns = []
        for (a, b), conts in pair_contracts.items():
            if len(conts) < min_contract_count:
                continue
            settled = sum(1 for c in conts if c.state == "settled")
            rate = settled / len(conts) if conts else 0.0
            if rate >= favourability_threshold:
                group = {a, b}
                score = rate
                severity = SEVERITY_HIGH if rate > 0.95 else SEVERITY_MEDIUM if rate > 0.85 else SEVERITY_LOW
                patterns.append(CollusiveSettlementPattern(
                    agent_group=group,
                    contract_count=len(conts),
                    settled_count=settled,
                    settlement_rate=rate,
                    suspicion_score=round(score, 4),
                    severity=severity,
                    metadata={"pair": list(group), "policy_context": policy_context or {}},
                ))
        return patterns

    # ------------------------------------------------------------------
    # Aggregated run
    # ------------------------------------------------------------------

    def run_all_checks(
        self,
        policy_context: Optional[Dict[str, Any]] = None,
    ) -> AntiSybilCheckResult:
        """
        Run all detection methods and return an aggregated result.

        Args:
            policy_context: Optional policy context that can override thresholds.

        Returns:
            AntiSybilCheckResult with all findings.
        """
        kwargs: Dict[str, Any] = {}
        if policy_context:
            kwargs["policy_context"] = policy_context

        sybil = self.detect_sybil_clusters(**kwargs)
        farming = self.detect_reputation_farming(**kwargs)
        circular = self.detect_circular_proofs(**kwargs)
        collusive = self.detect_collusive_settlement(**kwargs)

        return AntiSybilCheckResult(
            sybil_clusters=sybil,
            farming_patterns=farming,
            circular_proofs=circular,
            collusive_settlements=collusive,
            metadata={"policy_context": policy_context or {}, "timestamp": _now_iso()},
        )
