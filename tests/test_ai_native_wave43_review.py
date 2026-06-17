"""
Tests for Wave 43 ecosystem protocol review.

These tests validate the claims made in the Ralph review:
- The acceptance suite passes entirely.
- Policy gating works (authority is not bypassed).
- Openness does not leak secrets or weaken security.
"""

import pytest

from agent_environment_lab.ai_native.protocol_ecosystem_acceptance_suite import (
    ProtocolEcosystemAcceptanceSuite,
)
from agent_environment_lab.ai_native.ecosystem_onboarding_scenario import (
    EcosystemOnboardingScenario,
    OnboardingState,
    InvalidOnboardingTransitionError,
    OnboardingError,
)
from agent_environment_lab.ai_native.reference_adapter_interface import (
    PolicyInput,
    PolicyRequiredError,
)


class TestEcosystemProtocolReview:
    """Group of tests proving the openness is safe."""

    def test_acceptance_suite_all_checks_pass(self) -> None:
        """The full acceptance suite must pass without failures or errors."""
        suite = ProtocolEcosystemAcceptanceSuite()
        summary = suite.run()
        assert summary["all_passed"], (
            f"Not all checks passed: total={summary['total']}, "
            f"passed={summary['passed']}, failed={summary['failed']}"
        )
        assert summary["total"] == 8, "Unexpected number of acceptance checks"
        assert summary["passed"] == 8

    def test_policy_required_for_publish_card(self) -> None:
        """Onboarding publish step must require a non-null PolicyInput."""
        scenario = EcosystemOnboardingScenario()
        scenario.create_agent_card("a", "A", "http://a")
        # Attempt to publish without a policy
        with pytest.raises(PolicyRequiredError):
            scenario.publish_card(None)  # type: ignore

    def test_policy_required_for_run_conformance(self) -> None:
        """Onboarding conformance step must require a valid policy."""
        scenario = EcosystemOnboardingScenario()
        scenario.create_agent_card("a", "A", "http://a")
        scenario.publish_card(PolicyInput(capabilities=("publish",)))
        with pytest.raises(PolicyRequiredError):
            scenario.run_conformance(None)  # type: ignore

    def test_policy_required_for_join_mesh(self) -> None:
        """Joining the mesh requires a policy."""
        scenario = EcosystemOnboardingScenario()
        scenario.create_agent_card("a", "A", "http://a")
        scenario.publish_card(PolicyInput(capabilities=("publish",)))
        scenario.run_conformance(PolicyInput(capabilities=("conform",)))
        with pytest.raises(PolicyRequiredError):
            scenario.join_mesh(None)  # type: ignore

    def test_policy_required_for_earn_reputation(self) -> None:
        """Earning reputation requires a policy."""
        scenario = EcosystemOnboardingScenario()
        scenario.create_agent_card("a", "A", "http://a")
        scenario.publish_card(PolicyInput(capabilities=("publish",)))
        scenario.run_conformance(PolicyInput(capabilities=("conform",)))
        scenario.join_mesh(PolicyInput(capabilities=("join",)))
        with pytest.raises(PolicyRequiredError):
            scenario.earn_reputation(None)  # type: ignore

    def test_invalid_transition_is_rejected(self) -> None:
        """Skipping steps in the onboarding flow raises an error."""
        scenario = EcosystemOnboardingScenario()
        scenario.create_agent_card("a", "A", "http://a")
        # try to join mesh before conformance is not allowed
        with pytest.raises(InvalidOnboardingTransitionError):
            scenario.join_mesh(PolicyInput(capabilities=("join",)))

    def test_no_secrets_leaked_in_spec_dumping(self) -> None:
        """The protocol spec can be generated without exposing secrets."""
        from agent_environment_lab.ai_native.protocol_spec_generator import generate_protocol_spec

        spec = generate_protocol_spec()
        spec_dict = spec.to_json()
        # The spec should not contain any base64-encoded secrets or private keys
        prohibited = ("PRIVATE KEY", "-----BEGIN", "secret bytes")
        for p in prohibited:
            assert p not in spec_dict, f"Possible secret leak: found {p!r} in spec"

    def test_test_vectors_do_not_contain_live_keys(self) -> None:
        """Reference vectors must use fixed test secrets only."""
        from agent_environment_lab.ai_native.reference_vectors_expansion import get_all_expanded_vectors

        vectors = get_all_expanded_vectors()
        # Check envelope vectors for known test secret
        for protocol, data in vectors["envelopes"].items():
            secret_hex = data.get("secret_hex", "")
            # The fixed interop secret hex
            assert secret_hex, f"No secret_hex in envelope vector for {protocol}"
            secret = bytes.fromhex(secret_hex)
            # The interop secret is a fixed test key, not a production key
            assert secret == b"vector-secret-for-sdk-testing-0123456789", (
                f"Unexpected secret in envelope vector for {protocol}"
            )

    def test_badge_model_enforces_policy(self) -> None:
        """The conformance badge model rejects operations without proper policy."""
        from agent_environment_lab.ai_native.conformance_badge_model import (
            ConformanceBadgeStore,
            BadgePolicyDeniedError,
            EntityType,
            BadgeLevel,
        )

        # Create a store with a validator that requires 'admin' capability for grants
        def validator(action, entity_ref, entity_type, level, policy):
            return "admin" in policy.capabilities

        store = ConformanceBadgeStore(policy_validator=validator)
        badge = store.request_badge(
            entity_ref="ai://agent/test",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        # Attempt to grant without admin cap
        with pytest.raises(BadgePolicyDeniedError):
            store.grant_badge(badge.badge_id, PolicyInput(capabilities=("regular",)))

        # Grant with admin cap succeeds
        store.grant_badge(badge.badge_id, PolicyInput(capabilities=("admin",)))
        assert store.require_badge(badge.badge_id).status.value == "active"

    def test_compatibility_bridge_requires_capability(self) -> None:
        """The bridge planner enforces capability requirements."""
        from agent_environment_lab.ai_native.compatibility_bridge_planner import (
            plan_bridge,
            ProtocolSpec,
            AuthorizationError,
        )

        src = ProtocolSpec("demo", "1.0")
        tgt = ProtocolSpec("demo", "2.0")
        # policy without the required capability should raise
        with pytest.raises(AuthorizationError):
            plan_bridge(src, tgt, PolicyInput(capabilities=("wrong",)))
