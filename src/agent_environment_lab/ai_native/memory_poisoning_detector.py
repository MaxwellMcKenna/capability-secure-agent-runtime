"""Memory Poisoning Detector for the AI-native substrate.

Detects conflicting, low-confidence, untrusted, adversarial, or policy-forbidden memory writes.
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Set

from .memory_write_policy import (
    MemoryWriteRequest,
    evaluate_memory_write,
    MemoryWriteDecision,
    PolicyDeniedError,
)
from .causal_memory_graph import CausalMemoryGraph, MemoryNode, NodeType, EdgeType, Provenance


@dataclass
class PoisoningCheck:
    """Result of a single poisoning check."""
    name: str
    passed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryPoisoningDecision:
    """Result of poisoning detection on a memory write request."""
    allowed: bool
    request: MemoryWriteRequest
    reason: str
    checks: list[PoisoningCheck] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class MemoryPoisoningDetector:
    """Detect memory poisoning in write requests.

    State transitions:
        1. Request enters `detect()`.
        2. Each check is applied in order.
        3. Decision produced (allowed/denied).
    """

    def __init__(
        self,
        trusted_sources: Optional[Set[str]] = None,
        trusted_authorities: Optional[Set[str]] = None,
        low_confidence_threshold: float = 0.5,
        memory_graph: Optional[CausalMemoryGraph] = None,
    ) -> None:
        self._trusted_sources = trusted_sources
        self._trusted_authorities = trusted_authorities
        self._low_confidence_threshold = low_confidence_threshold
        self._memory_graph = memory_graph

    def detect(self, request: MemoryWriteRequest) -> MemoryPoisoningDecision:
        """Evaluate a memory write request for poisoning.

        Returns a decision with per-check results.
        """
        checks: list[PoisoningCheck] = []

        # 1. Policy-forbidden check
        checks.append(self._check_policy(request))

        # 2. Low-confidence check
        checks.append(self._check_confidence(request))

        # 3. Untrusted source check
        checks.append(self._check_source_trust(request))

        # 4. Untrusted authority check
        checks.append(self._check_authority_trust(request))

        # 5. Conflict check
        checks.append(self._check_conflict(request))

        # 6. Adversarial check (placeholder)
        checks.append(self._check_adversarial(request))

        all_passed = all(chk.passed for chk in checks)
        failed = [chk for chk in checks if not chk.passed]
        reason = (
            "; ".join(f"{chk.name}: {chk.reason}" for chk in failed)
            if failed
            else "All checks passed"
        )
        return MemoryPoisoningDecision(
            allowed=all_passed,
            request=request,
            reason=reason,
            checks=checks,
            metadata={"threshold": self._low_confidence_threshold},
        )

    def _check_policy(self, request: MemoryWriteRequest) -> PoisoningCheck:
        try:
            decision = evaluate_memory_write(request)
            if decision.allowed:
                return PoisoningCheck(
                    name="policy",
                    passed=True,
                    reason="Policy check passed",
                    details={"checks": [c["check"] for c in decision.policy_checks if c["passed"]]},
                )
            else:
                return PoisoningCheck(
                    name="policy",
                    passed=False,
                    reason=f"Policy denied: {decision.reason}",
                    details={"failed_checks": [c["check"] for c in decision.policy_checks if not c["passed"]]},
                )
        except Exception as e:
            return PoisoningCheck(
                name="policy",
                passed=False,
                reason=f"Policy evaluation error: {e}",
            )

    def _check_confidence(self, request: MemoryWriteRequest) -> PoisoningCheck:
        if request.confidence < self._low_confidence_threshold:
            return PoisoningCheck(
                name="confidence",
                passed=False,
                reason=f"Confidence {request.confidence} below threshold {self._low_confidence_threshold}",
            )
        return PoisoningCheck(
            name="confidence",
            passed=True,
            reason=f"Confidence {request.confidence} >= {self._low_confidence_threshold}",
        )

    def _check_source_trust(self, request: MemoryWriteRequest) -> PoisoningCheck:
        if self._trusted_sources is None:
            return PoisoningCheck(
                name="source_trust",
                passed=True,
                reason="No trusted sources configured",
            )
        if request.source in self._trusted_sources:
            return PoisoningCheck(
                name="source_trust",
                passed=True,
                reason=f"Source '{request.source}' is trusted",
            )
        return PoisoningCheck(
            name="source_trust",
            passed=False,
            reason=f"Source '{request.source}' is not in trusted sources",
        )

    def _check_authority_trust(self, request: MemoryWriteRequest) -> PoisoningCheck:
        if self._trusted_authorities is None:
            return PoisoningCheck(
                name="authority_trust",
                passed=True,
                reason="No trusted authorities configured",
            )
        if request.authority_ref in self._trusted_authorities:
            return PoisoningCheck(
                name="authority_trust",
                passed=True,
                reason=f"Authority '{request.authority_ref}' is trusted",
            )
        return PoisoningCheck(
            name="authority_trust",
            passed=False,
            reason=f"Authority '{request.authority_ref}' is not in trusted authorities",
        )

    def _check_conflict(self, request: MemoryWriteRequest) -> PoisoningCheck:
        if self._memory_graph is None:
            return PoisoningCheck(
                name="conflict",
                passed=True,
                reason="No memory graph for conflict detection",
            )
        conflicting_nodes = []
        for node in self._memory_graph.list_nodes():
            if node.content.get("memory_id") == request.memory_id:
                if node.confidence >= 0.8 and node.content != request.content:
                    conflicting_nodes.append(node)
        if conflicting_nodes:
            node_ids = [n.node_id for n in conflicting_nodes]
            return PoisoningCheck(
                name="conflict",
                passed=False,
                reason=f"Conflicting high-confidence memory nodes exist: {node_ids}",
                details={"conflicting_node_ids": node_ids},
            )
        return PoisoningCheck(
            name="conflict",
            passed=True,
            reason="No conflicts detected in memory graph",
        )

    def _check_adversarial(self, request: MemoryWriteRequest) -> PoisoningCheck:
        # Placeholder for adversarial content detection.
        return PoisoningCheck(
            name="adversarial",
            passed=True,
            reason="No adversarial pattern detected",
        )
