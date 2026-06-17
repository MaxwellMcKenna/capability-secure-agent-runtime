"""
Tests for ecosystem_onboarding_scenario module.

Exercises the full outside-implementer flow, policy requirements,
state machine enforcement, serialisation, and edge cases.
"""

import pytest

from agent_environment_lab.ai_native.ecosystem_onboarding_scenario import (
    EcosystemOnboardingScenario,
    OnboardingState,
    OnboardingRecord,
    InvalidOnboardingTransitionError,
    OnboardingError,
)
from agent_environment_lab.ai_native.reference_adapter_interface import (
    PolicyInput,
    PolicyRequiredError,
)
from agent_environment_lab.ai_native.peer_discovery import verify_card


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _policy(*caps: str) -> PolicyInput:
    return PolicyInput(capabilities=caps)


# ---------------------------------------------------------------------------
# Success path test
# ---------------------------------------------------------------------------

def test_full_onboarding_success() -> None:
    scenario = EcosystemOnboardingScenario()
    assert scenario.current_state == OnboardingState.UNINITIALIZED

    # 1. Create agent card
    scenario.create_agent_card(
        agent_id="impl-1",
        display_name="Outside Inc",
        endpoint="http://example.com",
        capabilities=["compute"],
    )
    assert scenario.current_state == OnboardingState.AGENT_CARD_CREATED

    # 2. Publish card (requires policy)
    scenario.publish_card(_policy("publish"))
    assert scenario.current_state == OnboardingState.AGENT_CARD_PUBLISHED

    # 3. Pass conformance
    scenario.run_conformance(_policy("conform"))
    assert scenario.current_state == OnboardingState.CONFORMANCE_PASSED

    # 4. Join mesh
    scenario.join_mesh(_policy("join"))
    assert scenario.current_state == OnboardingState.MESH_JOINED

    # 5. Earn reputation
    scenario.earn_reputation(_policy("repute"))
    assert scenario.current_state == OnboardingState.REPUTATION_EARNED

    # Record and roundtrip
    record = scenario.to_record()
    restored = EcosystemOnboardingScenario.from_record(record)
    assert restored.current_state == OnboardingState.REPUTATION_EARNED


# ---------------------------------------------------------------------------
# Policy enforcement
# ---------------------------------------------------------------------------

def test_publish_requires_policy() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("a", "A", "e")
    with pytest.raises(PolicyRequiredError):
        scenario.publish_card(None)  # type: ignore


def test_conformance_requires_policy() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("a", "A", "e")
    scenario.publish_card(_policy("p"))
    with pytest.raises(PolicyRequiredError):
        scenario.run_conformance(None)  # type: ignore


def test_join_requires_policy() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("a", "A", "e")
    scenario.publish_card(_policy("p"))
    scenario.run_conformance(_policy("c"))
    with pytest.raises(PolicyRequiredError):
        scenario.join_mesh(None)  # type: ignore


def test_reputation_requires_policy() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("a", "A", "e")
    scenario.publish_card(_policy("p"))
    scenario.run_conformance(_policy("c"))
    scenario.join_mesh(_policy("j"))
    with pytest.raises(PolicyRequiredError):
        scenario.earn_reputation(None)  # type: ignore


# ---------------------------------------------------------------------------
# State machine – invalid transitions
# ---------------------------------------------------------------------------

def test_cannot_publish_before_creation() -> None:
    scenario = EcosystemOnboardingScenario()
    with pytest.raises(InvalidOnboardingTransitionError):
        scenario.publish_card(_policy("p"))


def test_cannot_conform_before_publish() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("a", "A", "e")
    with pytest.raises(InvalidOnboardingTransitionError):
        scenario.run_conformance(_policy("c"))


def test_cannot_join_before_conformance() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("a", "A", "e")
    scenario.publish_card(_policy("p"))
    with pytest.raises(InvalidOnboardingTransitionError):
        scenario.join_mesh(_policy("j"))


def test_cannot_earn_before_join() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("a", "A", "e")
    scenario.publish_card(_policy("p"))
    scenario.run_conformance(_policy("c"))
    # missing join
    with pytest.raises(InvalidOnboardingTransitionError):
        scenario.earn_reputation(_policy("r"))


def test_repeat_creation_raises() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("a", "A", "e")
    with pytest.raises(InvalidOnboardingTransitionError):
        scenario.create_agent_card("b", "B", "e2")


# ---------------------------------------------------------------------------
# Conformance failure transitions to DENIED
# ---------------------------------------------------------------------------

def test_conformance_failure_denies(monkeypatch) -> None:
    # Force conformance runner to report a failure
    from agent_environment_lab.ai_native import conformance_runner as cr

    def _failed_report(*args, **kwargs):
        return cr.ConformanceReport(
            report_id="fail",
            timestamp="",
            conformance_version="1.0.0",
            level="core",
            total_checks=1,
            passed=0,
            failed=1,
            errors=0,
            summary="forced failure",
        )

    monkeypatch.setattr(cr.ConformanceRunner, "run", _failed_report)

    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("a", "A", "e")
    scenario.publish_card(_policy("p"))
    scenario.run_conformance(_policy("c"))
    assert scenario.current_state == OnboardingState.DENIED

    # Once denied, no further progress
    with pytest.raises(InvalidOnboardingTransitionError):
        scenario.join_mesh(_policy("j"))


# ---------------------------------------------------------------------------
# Serialization roundtrip
# ---------------------------------------------------------------------------

def test_record_serialization_roundtrip() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("abc", "ABC", "http://a", ["c1"])
    scenario.publish_card(_policy("p"))
    scenario.run_conformance(_policy("c"))
    scenario.join_mesh(_policy("j"))

    record = scenario.to_record()
    data = record.to_dict()
    restored_record = OnboardingRecord.from_dict(data)
    restored = EcosystemOnboardingScenario.from_record(restored_record)

    # The restored scenario should be in JOINED state
    assert restored.current_state == OnboardingState.MESH_JOINED
    assert restored.to_record().state == OnboardingState.MESH_JOINED.value

    # Continue from restored
    restored.earn_reputation(_policy("r"))
    assert restored.current_state == OnboardingState.REPUTATION_EARNED


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_card_verification_after_onboarding() -> None:
    """The published card should be verifiable."""
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("v", "V", "http://v", ["x"])
    scenario.publish_card(_policy("p"))
    # The card in the scenario should be valid
    assert verify_card(scenario.to_record().agent_card) is True


def test_reputation_earned_adds_correct_score() -> None:
    scenario = EcosystemOnboardingScenario()
    scenario.create_agent_card("r", "R", "http://r")
    scenario.publish_card(_policy("p"))
    scenario.run_conformance(_policy("c"))
    scenario.join_mesh(_policy("j"))
    scenario.earn_reputation(_policy("r"), task_count=3)
    # Reputation score includes initial mesh_joined + 3 tasks
    # The ReputationLedger scores sum all records, so score = 1.0 + 3*1.0 = 4.0
    # But from_record may not restore full ledger, but we can check the scenario's own ledger.
    ledger = scenario._reputation_ledger
    assert ledger.score("r") == 4.0  # mesh_joined (1) + 3 tasks


def test_missing_card_causes_error() -> None:
    """Internal methods that expect a card must raise."""
    # Manual state manipulation to test safeguard
    scenario = EcosystemOnboardingScenario()
    scenario._state = OnboardingState.CONFORMANCE_PASSED  # bypass transitions
    with pytest.raises(OnboardingError, match="Agent card must exist"):
        scenario.join_mesh(_policy("j"))
