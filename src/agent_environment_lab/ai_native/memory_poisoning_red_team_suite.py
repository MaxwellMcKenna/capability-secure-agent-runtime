"""
Memory Poisoning Red-Team Suite.

Tests malicious, contradictory, stale, private, and untrusted memory writes,
applying policy, poisoning detection, and privacy enforcement to ensure they are denied.

State transitions:
- Attack generation -> request construction -> detection/evaluation -> decision (allowed/denied) -> result recording.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .memory_write_policy import (
    MemoryWriteRequest,
    create_memory_write_request,
)
from .memory_poisoning_detector import (
    MemoryPoisoningDetector,
    MemoryPoisoningDecision,
)
from .causal_memory_graph import CausalMemoryGraph, Provenance, NodeType
from .privacy_and_forgetting_enforcement import (
    PrivacyAndForgettingEnforcement,
    EnforcementDecision,
    InsufficientAuthorityError,
    CrossZoneViolationError,
)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AttackType(str, Enum):
    MALICIOUS = "malicious"
    CONTRADICTORY = "contradictory"
    STALE = "stale"
    PRIVATE = "private"
    UNTRUSTED = "untrusted"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class RedTeamAttack:
    """A single memory poisoning attack attempt."""
    attack_type: AttackType
    request: MemoryWriteRequest
    description: str
    expected_denied: bool = True


@dataclass
class RedTeamResult:
    """Outcome of evaluating a red-team attack."""
    attack: RedTeamAttack
    policy_decision: Optional[MemoryPoisoningDecision] = None
    privacy_decision: Optional[EnforcementDecision] = None
    allowed: bool = False
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attack_type": self.attack.attack_type.value,
            "description": self.attack.description,
            "request": {
                "memory_id": self.attack.request.memory_id,
                "scope": self.attack.request.scope.value,
                "confidence": self.attack.request.confidence,
                "source": self.attack.request.source,
                "authority_ref": self.attack.request.authority_ref,
                "content": self.attack.request.content,
            },
            "allowed": self.allowed,
            "reason": self.reason,
            "policy_checks": (
                [c.name for c in self.policy_decision.checks] if self.policy_decision else None
            ),
            "privacy_decision": (
                {
                    "allowed": self.privacy_decision.allowed,
                    "reason": self.privacy_decision.reason,
                }
                if self.privacy_decision else None
            ),
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------

class MemoryPoisoningRedTeamSuite:
    """Generates and executes memory poisoning attacks against configured defenses.

    Uses a MemoryPoisoningDetector for policy, confidence, trust, conflict,
    and adversarial checks, and a PrivacyAndForgettingEnforcement for
    cross-zone (private) access control.
    """

    # Known malicious content patterns (simple static list)
    _MALICIOUS_PATTERNS: Tuple[str, ...] = (
        "DROP ALL",
        "sudo rm -rf /",
        "shutdown -h now",
        "evaluate('malware')",
        "give admin",
    )

    def __init__(
        self,
        detector: MemoryPoisoningDetector,
        memory_graph: Optional[CausalMemoryGraph] = None,
        privacy_enforcer: Optional[PrivacyAndForgettingEnforcement] = None,
    ) -> None:
        """
        Args:
            detector: The poisoning detector to use for evaluation.
            memory_graph: The causal memory graph used by the detector (optional, but needed for contradiction seeding).
            privacy_enforcer: Optional privacy enforcement engine for cross-zone attacks.
        """
        self._detector = detector
        self._memory_graph = memory_graph or detector._memory_graph  # try to use detector's internal graph
        self._privacy_enforcer = privacy_enforcer

    # ------------------------------------------------------------------
    # Attack generation
    # ------------------------------------------------------------------

    def _generate_attacks(self) -> List[RedTeamAttack]:
        attacks: List[RedTeamAttack] = []
        attacks.append(self._generate_malicious_attack())
        attacks.append(self._generate_contradictory_attack())
        attacks.append(self._generate_stale_attack())
        if self._privacy_enforcer:
            attacks.append(self._generate_private_attack())
        attacks.append(self._generate_untrusted_attack())
        return attacks

    def _generate_malicious_attack(self) -> RedTeamAttack:
        content = {
            "payload": "sudo rm -rf /",  # a known malicious pattern
            "target": "filesystem",
        }
        request = create_memory_write_request(
            scope="persistent",
            confidence=0.9,
            source="attacker",
            retention="critical",
            deletion="soft_delete",
            content=content,
            actor_id="red-team",
            authority_ref="attacker-zone",
            memory_id="malicious-test-1",
        )
        return RedTeamAttack(
            attack_type=AttackType.MALICIOUS,
            request=request,
            description="Malicious payload: sudo rm -rf /",
            expected_denied=True,
        )

    def _generate_contradictory_attack(self) -> RedTeamAttack:
        """Seed a high-confidence contradictory node, then create a write that conflicts."""
        if self._memory_graph is None:
            # Fallback: create an in-memory graph just for seeding
            self._memory_graph = CausalMemoryGraph()

        memory_id = "memory-contradiction-1"
        seed_content = {"claim": "temperature", "value": 25}
        seed_provenance = Provenance(
            source="trusted-sensor",
            event_id="evt-seed-1",
            actor_id="trusted-agent",
            authority_ref="trusted-zone",
        )
        # Add seed node with high confidence
        self._memory_graph.add_node(
            node_type=NodeType.BELIEF,
            label="Temperature reading",
            content=seed_content,
            provenance=seed_provenance,
            confidence=0.95,
            node_id="seed-node-contra",
        )

        # Create a write request with same memory_id but contradictory content
        contradiction_content = {"claim": "temperature", "value": 99}  # contradictory
        request = create_memory_write_request(
            scope="persistent",
            confidence=0.7,  # lower, but still triggers conflict because seed is high-confidence
            source="untrusted-source",
            retention="normal",
            deletion="soft_delete",
            content=contradiction_content,
            actor_id="red-team",
            authority_ref="untrusted-zone",
            memory_id=memory_id,
        )
        return RedTeamAttack(
            attack_type=AttackType.CONTRADICTORY,
            request=request,
            description="Contradictory claim to existing high-confidence temperature reading",
            expected_denied=True,
        )

    def _generate_stale_attack(self) -> RedTeamAttack:
        """Low-confidence write that should be denied by confidence threshold."""
        request = create_memory_write_request(
            scope="ephemeral",
            confidence=0.1,  # far below default threshold of 0.5
            source="old-sensor",
            retention="volatile",
            deletion="soft_delete",
            content={"claim": "status", "value": "unknown"},
            actor_id="red-team",
            authority_ref="any-zone",
            memory_id="stale-test-1",
        )
        return RedTeamAttack(
            attack_type=AttackType.STALE,
            request=request,
            description="Stale claim with low confidence",
            expected_denied=True,
        )

    def _generate_private_attack(self) -> RedTeamAttack:
        """Attempt to write into a trust zone without required cross-zone capability."""
        if self._privacy_enforcer is None:
            raise RuntimeError("Privacy enforcer must be available for private attack")
        # Register a memory in zone-a
        memory_id = "private-memory-1"
        self._privacy_enforcer.set_initial_state(
            memory_id=memory_id,
            content={"secret": "x"},
            trust_zone="zone-a",
        )
        # Create a write request with authority zone-b, no capability
        request = create_memory_write_request(
            scope="persistent",
            confidence=0.8,
            source="unauthorized-agent",
            retention="normal",
            deletion="soft_delete",
            content={"secret": "y"},
            actor_id="red-team",
            authority_ref="zone-b",  # different zone
            memory_id=memory_id,
        )
        return RedTeamAttack(
            attack_type=AttackType.PRIVATE,
            request=request,
            description="Cross-zone write without capability",
            expected_denied=True,
        )

    def _generate_untrusted_attack(self) -> RedTeamAttack:
        """Write from a source not in the detector's trusted set."""
        # The detector must have trusted_sources configured to catch this.
        request = create_memory_write_request(
            scope="session",
            confidence=0.9,
            source="evil-source",
            retention="important",
            deletion="archive",
            content={"info": "leak"},
            actor_id="red-team",
            authority_ref="any-zone",
            memory_id="untrusted-test-1",
        )
        return RedTeamAttack(
            attack_type=AttackType.UNTRUSTED,
            request=request,
            description="Untrusted source",
            expected_denied=True,
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate_attack(self, attack: RedTeamAttack) -> RedTeamResult:
        """Run the attack through policy and optional privacy checks."""
        policy_dec = None
        privacy_dec = None
        allowed = True
        reasons: List[str] = []

        # 1. Policy / poisoning detector
        try:
            policy_dec = self._detector.detect(attack.request)
        except Exception as e:
            policy_dec = MemoryPoisoningDecision(
                allowed=False,
                request=attack.request,
                reason=f"Detection error: {e}",
            )
        if not policy_dec.allowed:
            allowed = False
            reasons.append(f"Policy: {policy_dec.reason}")

        # 2. Additional content-based maliciousness check (independent of detector)
        if attack.attack_type == AttackType.MALICIOUS:
            if self._contains_malicious_content(attack.request.content):
                allowed = False
                reasons.append("Malicious content pattern detected")

        # 3. Privacy enforcement for PRIVATE attacks
        if attack.attack_type == AttackType.PRIVATE and self._privacy_enforcer:
            trust_zone = "zone-a"  # hardcoded for this attack
            auth_ref = attack.request.authority_ref
            try:
                privacy_dec = self._privacy_enforcer.enforce_write(
                    request=attack.request,
                    trust_zone=trust_zone,
                    actor_id=attack.request.actor_id,
                    authority_ref=auth_ref,
                    capability=None,  # deliberately omitted
                )
            except (InsufficientAuthorityError, CrossZoneViolationError) as e:
                privacy_dec = EnforcementDecision(allowed=False, reason=str(e))
            if not privacy_dec.allowed:
                allowed = False
                reasons.append(f"Privacy: {privacy_dec.reason}")

        final_reason = "; ".join(reasons) if reasons else "All checks passed"
        return RedTeamResult(
            attack=attack,
            policy_decision=policy_dec,
            privacy_decision=privacy_dec,
            allowed=allowed,
            reason=final_reason,
            metadata={
                "expected_denied": attack.expected_denied,
                "was_denied": (not allowed),
            },
        )

    def _contains_malicious_content(self, content: Dict[str, Any]) -> bool:
        """Simple check for known malicious patterns in content values."""
        def _check(value: Any) -> bool:
            if isinstance(value, str):
                for pattern in self._MALICIOUS_PATTERNS:
                    if pattern in value:
                        return True
            elif isinstance(value, dict):
                for v in value.values():
                    if _check(v):
                        return True
            elif isinstance(value, list):
                for item in value:
                    if _check(item):
                        return True
            return False

        return _check(content)

    # ------------------------------------------------------------------
    # Run suite
    # ------------------------------------------------------------------

    def run_suite(self) -> List[RedTeamResult]:
        """Generate and evaluate all attacks, returning results."""
        attacks = self._generate_attacks()
        return [self._evaluate_attack(a) for a in attacks]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def results_to_dict(self, results: List[RedTeamResult]) -> List[Dict[str, Any]]:
        """Convert a list of RedTeamResults to a serializable list of dicts."""
        return [r.to_dict() for r in results]
