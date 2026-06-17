"""
Protocol Ecosystem Acceptance Suite.

An acceptance suite that tests the integration of the AI‑native protocol
ecosystem components: spec generation, schema registry, conformance badges,
third‑party manifests, compatibility bridges, reference vectors, external
verifier adapters, and onboarding.

Third parties can run this suite to verify that their implementations
compose correctly with the public substrate interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from agent_environment_lab.ai_native.protocol_spec_generator import generate_protocol_spec
from agent_environment_lab.ai_native.schema_registry_model import (
    SchemaRegistry,
    SchemaStatus,
)
from agent_environment_lab.ai_native.conformance_badge_model import (
    ConformanceBadgeStore,
    BadgeStatus,
    EntityType,
    BadgeLevel,
)
from agent_environment_lab.ai_native.third_party_package_manifest import (
    ManifestStore,
    sample_manifest,
    verify_manifest_structural,
)
from agent_environment_lab.ai_native.compatibility_bridge_planner import plan_bridge, ProtocolSpec
from agent_environment_lab.ai_native.reference_vectors_expansion import get_all_expanded_vectors
from agent_environment_lab.ai_native.external_verifier_adapter_kit import (
    VerifierHost,
    ExternalVerifier,
    ExternalVerifierSpec,
    VerifierResult,
)
from agent_environment_lab.ai_native.ecosystem_onboarding_scenario import (
    EcosystemOnboardingScenario,
    OnboardingState,
)
from agent_environment_lab.ai_native.reference_adapter_interface import PolicyInput
from agent_environment_lab.ai_native.schemas import known_schema_kinds, canonicalize_object
from agent_environment_lab.ai_native.proof_model import ProofState


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """Result of a single acceptance check."""
    check_name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_name": self.check_name,
            "passed": self.passed,
            "details": self.details,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Acceptance Suite
# ---------------------------------------------------------------------------


class ProtocolEcosystemAcceptanceSuite:
    """
    Acceptance suite for the protocol ecosystem.

    Verifies that third parties can build compatible agents,
    instruments, verifiers, and stores using the public substrate
    interfaces.
    """

    def __init__(self) -> None:
        self.results: List[CheckResult] = []

    def run(self) -> Dict[str, Any]:
        """
        Execute all acceptance checks and return a summary dict.

        Returns a dict with:
            total, passed, failed, results, all_passed.
        """
        self.results = []
        # Map of check name -> method
        checks = [
            ("spec_generation", self.check_spec_generation),
            ("schema_registry", self.check_schema_registry),
            ("badges", self.check_badges),
            ("manifests", self.check_manifests),
            ("bridges", self.check_bridges),
            ("vectors", self.check_vectors),
            ("verifier_adapters", self.check_verifier_adapters),
            ("onboarding", self.check_onboarding),
        ]

        for name, method in checks:
            try:
                result = method()
                self.results.append(result)
            except Exception as exc:
                self.results.append(
                    CheckResult(
                        check_name=name,
                        passed=False,
                        error=f"Unexpected error: {exc}",
                    )
                )

        passed_count = sum(1 for r in self.results if r.passed)
        failed_count = len(self.results) - passed_count
        return {
            "total": len(self.results),
            "passed": passed_count,
            "failed": failed_count,
            "results": [r.to_dict() for r in self.results],
            "all_passed": failed_count == 0 and len(self.results) > 0,
        }

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def check_spec_generation(self) -> CheckResult:
        """Verify protocol spec generation produces a valid spec."""
        try:
            spec = generate_protocol_spec()
        except Exception as exc:
            return CheckResult(
                check_name="spec_generation",
                passed=False,
                error=f"Generation failed: {exc}",
            )

        # Must have required sections
        required_sections = [
            "schemas",
            "sample_objects",
            "lifecycle_rules",
            "conformance_descriptions",
            "examples",
        ]
        missing = [s for s in required_sections if not getattr(spec, s, None)]
        if missing:
            return CheckResult(
                check_name="spec_generation",
                passed=False,
                error=f"Missing sections: {missing}",
            )

        # Schemas must cover all known kinds
        kinds_in_spec = {s["kind"] for s in spec.schemas}
        all_kinds = set(known_schema_kinds())
        if not kinds_in_spec.issuperset(all_kinds):
            return CheckResult(
                check_name="spec_generation",
                passed=False,
                error="Spec schemas do not cover all known schema kinds",
            )

        # A sample object must validate
        try:
            sample_agent = spec.sample_objects.get("agent")
            if sample_agent is None:
                return CheckResult(
                    check_name="spec_generation",
                    passed=False,
                    error="No sample for agent kind",
                )
            canonicalize_object("agent", sample_agent)
        except Exception as exc:
            return CheckResult(
                check_name="spec_generation",
                passed=False,
                error=f"Sample object validation failed: {exc}",
            )

        return CheckResult(
            check_name="spec_generation",
            passed=True,
            details={"spec_version": spec.spec_version},
        )

    def check_schema_registry(self) -> CheckResult:
        """Verify schema registry lifecycle (register, publish, deprecate)."""
        registry = SchemaRegistry()
        schema_data = {"kind": "agent", "schema_version": "1.0.0", "fields": []}
        try:
            entry = registry.register_schema("agent", "1.0.0", schema_data)
            if entry.status != SchemaStatus.DRAFT:
                return CheckResult(
                    check_name="schema_registry",
                    passed=False,
                    error="Initial status is not DRAFT",
                )

            registry.publish_schema("agent", "1.0.0", "2025-01-01T00:00:00Z")
            entry = registry.get_entry("agent", "1.0.0")
            if entry.status != SchemaStatus.PUBLISHED:
                return CheckResult(
                    check_name="schema_registry",
                    passed=False,
                    error="Status did not transition to PUBLISHED",
                )

            registry.deprecate_schema("agent", "1.0.0", "2025-01-02T00:00:00Z")
            entry = registry.get_entry("agent", "1.0.0")
            if entry.status != SchemaStatus.DEPRECATED:
                return CheckResult(
                    check_name="schema_registry",
                    passed=False,
                    error="Status did not transition to DEPRECATED",
                )
        except Exception as exc:
            return CheckResult(
                check_name="schema_registry",
                passed=False,
                error=f"Unexpected error: {exc}",
            )

        return CheckResult(
            check_name="schema_registry",
            passed=True,
            details={"final_status": entry.status.value},
        )

    def check_badges(self) -> CheckResult:
        """Verify conformance badge lifecycle (request, grant, revoke)."""
        store = ConformanceBadgeStore()
        policy = PolicyInput(capabilities=("issue_badge",))
        try:
            badge = store.request_badge(
                entity_ref="ai://agent/example",
                entity_type=EntityType.AGENT,
                level=BadgeLevel.CORE,
            )
            store.grant_badge(badge.badge_id, policy)
            granted = store.require_badge(badge.badge_id)
            if granted.status != BadgeStatus.ACTIVE:
                return CheckResult(
                    check_name="badges",
                    passed=False,
                    error="Grant did not set status to ACTIVE",
                )
            store.revoke_badge(badge.badge_id, policy, reason="test")
            revoked = store.require_badge(badge.badge_id)
            if revoked.status != BadgeStatus.REVOKED:
                return CheckResult(
                    check_name="badges",
                    passed=False,
                    error="Revoke did not set status to REVOKED",
                )
        except Exception as exc:
            return CheckResult(
                check_name="badges",
                passed=False,
                error=f"Unexpected error: {exc}",
            )

        return CheckResult(
            check_name="badges",
            passed=True,
            details={"final_status": revoked.status.value},
        )

    def check_manifests(self) -> CheckResult:
        """Verify third-party manifest creation, store, and verification."""
        try:
            manifest = sample_manifest()
            issues = manifest.validate()
            if issues:
                return CheckResult(
                    check_name="manifests",
                    passed=False,
                    error=f"Sample manifest invalid: {issues}",
                )

            store = ManifestStore()
            store.put(manifest)
            fetched = store.get(manifest.manifest_id)
            if fetched is None:
                return CheckResult(
                    check_name="manifests",
                    passed=False,
                    error="Failed to retrieve manifest from store",
                )

            verif = verify_manifest_structural(manifest)
            if not verif["passed"]:
                return CheckResult(
                    check_name="manifests",
                    passed=False,
                    error=f"Structural verification failed: {verif.get('issues', [])}",
                )
        except Exception as exc:
            return CheckResult(
                check_name="manifests",
                passed=False,
                error=f"Unexpected error: {exc}",
            )

        return CheckResult(
            check_name="manifests",
            passed=True,
            details={"manifest_id": manifest.manifest_id},
        )

    def check_bridges(self) -> CheckResult:
        """Verify compatibility bridge planning and state transitions."""
        policy = PolicyInput(
            capabilities=(
                "compatibility_bridge_planning",
                "compatibility_bridge_submit",
                "compatibility_bridge_approve",
            )
        )
        source = ProtocolSpec(
            "agent_port", "2.0.0",
            frozenset({"capsule.transfer"}),
            frozenset({"v1"}),
        )
        target = ProtocolSpec(
            "agent_port", "2.1.0",
            frozenset({"capsule.transfer"}),
            frozenset({"v1"}),
        )
        try:
            plan = plan_bridge(source, target, policy)
            if plan.status != "DRAFT":
                return CheckResult(
                    check_name="bridges",
                    passed=False,
                    error=f"Initial status not DRAFT: {plan.status}",
                )
            plan.submit_for_review(policy)
            if plan.status != "REVIEW":
                return CheckResult(
                    check_name="bridges",
                    passed=False,
                    error=f"Status after submit not REVIEW: {plan.status}",
                )
            plan.approve(policy)
            if plan.status != "APPROVED":
                return CheckResult(
                    check_name="bridges",
                    passed=False,
                    error=f"Status after approve not APPROVED: {plan.status}",
                )
        except Exception as exc:
            return CheckResult(
                check_name="bridges",
                passed=False,
                error=f"Unexpected error: {exc}",
            )

        return CheckResult(
            check_name="bridges",
            passed=True,
            details={"risk_score": plan.risk_score},
        )

    def check_vectors(self) -> CheckResult:
        """Verify reference vectors consistency."""
        try:
            all_vectors = get_all_expanded_vectors()
        except Exception as exc:
            return CheckResult(
                check_name="vectors",
                passed=False,
                error=f"Failed to get vectors: {exc}",
            )

        if not all_vectors.get("objects"):
            return CheckResult(
                check_name="vectors",
                passed=False,
                error="object vectors empty",
            )
        if "agent_port" not in all_vectors.get("envelopes", {}):
            return CheckResult(
                check_name="vectors",
                passed=False,
                error="agent_port envelope vector missing",
            )
        proof_vec = all_vectors.get("proofs", {})
        transitions = proof_vec.get("transitions", {})
        if "passed" not in transitions or transitions["passed"].get("after_pass") != ProofState.PASSED.value:
            return CheckResult(
                check_name="vectors",
                passed=False,
                error="Proof vector transition invalid",
            )

        return CheckResult(
            check_name="vectors",
            passed=True,
            details={"objects_count": len(all_vectors["objects"])},
        )

    def check_verifier_adapters(self) -> CheckResult:
        """Verify external verifier adapter: register, run, proof generation."""

        class _SimpleVerifier(ExternalVerifier):
            def get_spec(self) -> ExternalVerifierSpec:
                return ExternalVerifierSpec(
                    verifier_id="simple", name="Simple", verifier_type="test"
                )

            def verify(self, input_data: Any, policy: PolicyInput) -> VerifierResult:
                return VerifierResult(
                    passed=True,
                    evidence=[{"claim": "all good", "confidence": 1.0}],
                )

        host = VerifierHost()
        policy = PolicyInput(capabilities=("register-verifier", "run-verifier"))
        try:
            host.register_verifier(_SimpleVerifier(), policy)
            record = host.run_verifier("simple", {}, policy)
            if record.state != "completed" or not record.result or not record.result.passed:
                return CheckResult(
                    check_name="verifier_adapters",
                    passed=False,
                    error="Verifier run failed or not passed",
                )
            if len(record.proofs) != 1:
                return CheckResult(
                    check_name="verifier_adapters",
                    passed=False,
                    error=f"Expected 1 proof, got {len(record.proofs)}",
                )
            proof = record.proofs[0]
            if proof.state != ProofState.PASSED.value:
                return CheckResult(
                    check_name="verifier_adapters",
                    passed=False,
                    error=f"Proof state is {proof.state}, expected passed",
                )
        except Exception as exc:
            return CheckResult(
                check_name="verifier_adapters",
                passed=False,
                error=f"Unexpected error: {exc}",
            )

        return CheckResult(
            check_name="verifier_adapters",
            passed=True,
            details={"run_id": record.run_id},
        )

    def check_onboarding(self) -> CheckResult:
        """Verify ecosystem onboarding scenario runs to completion."""
        scenario = EcosystemOnboardingScenario()
        try:
            scenario.create_agent_card(
                agent_id="outsider",
                display_name="External Agent",
                endpoint="http://localhost:9000",
                capabilities=["compute"],
            )
            scenario.publish_card(PolicyInput(capabilities=("publish",)))
            scenario.run_conformance(PolicyInput(capabilities=("conform",)))
            scenario.join_mesh(PolicyInput(capabilities=("join",)))
            scenario.earn_reputation(PolicyInput(capabilities=("repute",)))
        except Exception as exc:
            return CheckResult(
                check_name="onboarding",
                passed=False,
                error=f"Onboarding failed: {exc}",
            )

        if scenario.current_state != OnboardingState.REPUTATION_EARNED:
            return CheckResult(
                check_name="onboarding",
                passed=False,
                error=f"Final state is {scenario.current_state}, expected REPUTATION_EARNED",
            )

        return CheckResult(
            check_name="onboarding",
            passed=True,
            details={"state": scenario.current_state.value},
        )


__all__ = [
    "ProtocolEcosystemAcceptanceSuite",
    "CheckResult",
]
