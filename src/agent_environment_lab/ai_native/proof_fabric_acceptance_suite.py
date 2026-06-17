"""
Proof Fabric Acceptance Suite: end-to-end integration tests for the verification
and proof fabric subsystems.

Covers proof DSL, scheduling, evidence graph, reproducibility, quorum, fraud,
challenges, and cache invalidation. Returns a structured result with explicit
pass/fail per subsystem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

from agent_environment_lab.ai_native.proof_dsl import (
    ProofSpec,
    ProofSpecRunner,
    AcceptanceRule,
    VerifierRef,
)
from agent_environment_lab.ai_native.verifier_scheduler import (
    VerifierScheduler,
    VerifierCandidate,
    ScheduleConstraints,
)
from agent_environment_lab.ai_native.evidence_graph import (
    EvidenceGraph,
    NodeType,
    EdgeType,
)
from agent_environment_lab.ai_native.reproducibility_metadata import (
    create_basic_record,
    ReproducibilityMetadataStore,
)
from agent_environment_lab.ai_native.cross_verifier_quorum import (
    CrossVerifierQuorum,
    QuorumPolicy,
    VerifierQuorumInput,
)
from agent_environment_lab.ai_native.fraud_proof_model import FraudProofModel
from agent_environment_lab.ai_native.challenge_response_verifier_protocol import (
    ChallengeResponseVerifierProtocol,
)
from agent_environment_lab.ai_native.proof_cache_with_invalidation import (
    ProofCache,
    ProofInputs,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.proof_model import Proof


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class ProofFabricAcceptanceResult:
    """Result of running the proof fabric acceptance suite."""
    suite_name: str = "proof_fabric_acceptance"
    passed: bool = False
    total_tests: int = 0
    passed_tests: int = 0
    failures: List[str] = field(default_factory=list)
    report: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------


class ProofFabricAcceptanceSuite:
    """
    Integration tests for proof fabric subsystems:
    proof DSL, scheduling, evidence graph, reproducibility, quorum, fraud,
    challenges, and cache invalidation.

    Each subsystem test returns a (passed, message) tuple. The suite collects
    them into a final ProofFabricAcceptanceResult with explicit pass/fail per
    area.
    """

    def __init__(self) -> None:
        self._verifier_mesh = VerifierMesh()
        self._setup_verifier_mesh()

    def _setup_verifier_mesh(self) -> None:
        """Register simple pass/fail verifiers for the proof DSL test."""
        self._verifier_mesh.register(
            VerifierSpec(name="always_pass", verifier_type="command", command=["true"])
        )
        self._verifier_mesh.register(
            VerifierSpec(name="always_fail", verifier_type="command", command=["false"])
        )

    def run(self) -> ProofFabricAcceptanceResult:
        """Execute all subsystem tests and return aggregated result."""
        result = ProofFabricAcceptanceResult()
        sub_results: Dict[str, Dict[str, Any]] = {}

        tests: List[Tuple[str, Tuple[bool, str]]] = [
            ("proof_dsl", self._safe_call("proof_dsl", self._test_proof_dsl)),
            ("scheduling", self._safe_call("scheduling", self._test_scheduling)),
            ("evidence_graph", self._safe_call("evidence_graph", self._test_evidence_graph)),
            ("reproducibility", self._safe_call("reproducibility", self._test_reproducibility)),
            ("quorum", self._safe_call("quorum", self._test_quorum)),
            ("fraud", self._safe_call("fraud", self._test_fraud)),
            ("challenges", self._safe_call("challenges", self._test_challenges)),
            ("cache_invalidation", self._safe_call("cache_invalidation", self._test_cache_invalidation)),
        ]

        for name, (ok, msg) in tests:
            sub_results[name] = {"passed": ok, "message": msg}
            if ok:
                result.passed_tests += 1
            else:
                result.failures.append(f"{name}: {msg}")
            result.total_tests += 1

        result.passed = result.passed_tests == result.total_tests
        result.report = sub_results
        return result

    def _safe_call(self, name: str, func) -> Tuple[bool, str]:
        """Call a test function and return (ok, msg), catching all exceptions."""
        try:
            return func()
        except Exception as exc:
            return False, str(exc)

    # ------------------------------------------------------------------
    # Subsystem tests
    # ------------------------------------------------------------------

    def _test_proof_dsl(self) -> Tuple[bool, str]:
        """Run a simple ProofSpec with the always_pass verifier."""
        runner = ProofSpecRunner(self._verifier_mesh)
        verifier_id = next(
            s.verifier_id for s in self._verifier_mesh.list() if s.name == "always_pass"
        )
        spec = ProofSpec(
            name="acceptance_dsl",
            verifier_refs=[VerifierRef(verifier_id=verifier_id)],
            acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
        )
        res = runner.run(spec)
        ok = res.state == "accepted"
        return ok, f"DSL state={res.state}"

    def _test_scheduling(self) -> Tuple[bool, str]:
        """Schedule two candidates with quorum=2."""
        sched = VerifierScheduler()
        candidates = [
            VerifierCandidate(
                verifier_id="v1", risk_score=0.2, estimated_cost=5,
                coverage_score=0.9, independence_score=0.8,
                reputation=4.0, execution_time_estimate=2.0,
            ),
            VerifierCandidate(
                verifier_id="v2", risk_score=0.3, estimated_cost=3,
                coverage_score=0.8, independence_score=0.7,
                reputation=3.0, execution_time_estimate=1.0,
            ),
        ]
        constraints = ScheduleConstraints(quorum=2)
        schedule = sched.schedule(candidates, constraints)
        ok = schedule.state.value == "ready"
        return ok, f"schedule state={schedule.state.value} count={len(schedule.candidates)}"

    def _test_evidence_graph(self) -> Tuple[bool, str]:
        """Create claim node, add supporting evidence, compute score."""
        g = EvidenceGraph()
        claim = g.create_node(
            NodeType.CLAIM.value,
            claim_text="acceptance test",
            authority_ref="suite",
        )
        evidence = g.create_node(
            NodeType.EVIDENCE.value,
            object_ref="ai://proof/acc-eg",
            authority_ref="suite",
        )
        g.create_edge(
            evidence.node_id,
            claim.node_id,
            EdgeType.SUPPORTS.value,
        )
        score = g.compute_support_score(claim.node_id)
        g.close()
        ok = score == 1.0
        return ok, f"support score={score}"

    def _test_reproducibility(self) -> Tuple[bool, str]:
        """Create basic record, finalize, verify."""
        store = ReproducibilityMetadataStore()
        record = create_basic_record(command=["echo", "hello"], input_hash="abc")
        store.create(record)
        store.finalize(record.record_id, authority_token="tok")
        store.verify_status(record.record_id, authority_token="tok")
        retrieved = store.get(record.record_id)
        store.close()
        status = retrieved.status if retrieved else "missing"
        ok = retrieved is not None and status == "verified"
        return ok, f"status={status}"

    def _test_quorum(self) -> Tuple[bool, str]:
        """Majority quorum with 2 inputs, 1 pass 1 fail -> rejected."""
        policy = QuorumPolicy(rule="majority", min_verifiers=2)
        quorum = CrossVerifierQuorum(policy)
        inputs = [
            VerifierQuorumInput(verifier_id="v1", passed=True, confidence=0.9),
            VerifierQuorumInput(verifier_id="v2", passed=False, confidence=0.1),
        ]
        decision = quorum.decide(inputs)
        ok = decision.outcome == "rejected"
        return ok, f"quorum outcome={decision.outcome}"

    def _test_fraud(self) -> Tuple[bool, str]:
        """Full fraud claim lifecycle: report -> investigate -> confirm -> resolve."""
        model = FraudProofModel()
        claim = model.report_claim("forged proof", target_proof_id="p1")
        model.start_investigation(claim.claim_id)
        model.confirm_claim(claim.claim_id)
        model.resolve_claim(claim.claim_id)
        final = model.get_claim(claim.claim_id)
        model.close()
        status = final.state if final else "missing"
        ok = status == "resolved"
        return ok, f"fraud final state={status}"

    def _test_challenges(self) -> Tuple[bool, str]:
        """Create challenge, respond, accept."""
        protocol = ChallengeResponseVerifierProtocol()
        deadline = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        ch = protocol.create_challenge(
            claim_ref="ai://claim/acc",
            challenger_ref="alice",
            reason="test",
            deadline=deadline,
            authority_token="auth",
        )
        protocol.respond(ch.challenge_id, "bob", [], "ok", authority_token="auth")
        protocol.accept_challenge(ch.challenge_id, authority_token="auth")
        updated = protocol.get_challenge(ch.challenge_id)
        protocol.close()
        status = updated.state if updated else "missing"
        ok = status == "accepted"
        return ok, f"challenge state={status}"

    def _test_cache_invalidation(self) -> Tuple[bool, str]:
        """Put an entry, clear cache, verify get returns None."""
        cache = ProofCache()
        inputs = ProofInputs(claim="cache test")
        proof = Proof(claim="cache test")
        cache.put(inputs, proof)
        cache.clear()
        retrieved = cache.get(inputs)
        cache.close()
        ok = retrieved is None
        return ok, f"cache retrieval after clear: {retrieved is not None}"
