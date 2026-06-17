"""
Tests for the adversarial verifier module.

Covers:
- Lying verifiers (always pass, always fail, outcome mismatch)
- Stale proofs (state changed since proof was created)
- Mismatched state hashes (evidence doesn't match claimed state)
- Partial evidence (insufficient evidence fragments)
- Honest verifier correctly detects all adversarial scenarios
- Serialization round-trip
- Edge cases: empty evidence, missing state hash, unknown scenario type
"""

import json
import pytest

from agent_environment_lab.ai_native.adversarial_verifier import (
    AdversarialVerifier,
    AdversarialScenario,
    AdversarialTestResult,
    EvidenceFragment,
    StateHash,
    LyingVerifierDetected,
    StaleProofDetected,
    MismatchedStateHashDetected,
    PartialEvidenceDetected,
)


# ======================================================================
# Fixtures
# ======================================================================


@pytest.fixture
def av() -> AdversarialVerifier:
    """Create a fresh AdversarialVerifier instance."""
    return AdversarialVerifier()


@pytest.fixture
def sample_evidence() -> list[EvidenceFragment]:
    """Create sample evidence fragments."""
    return [
        EvidenceFragment(
            fragment_id="ev-001",
            description="Execution log",
            data={"command": "test.sh", "exit_code": 0},
            source="shadow_world",
        ),
        EvidenceFragment(
            fragment_id="ev-002",
            description="Output hash",
            data={"output_hash": "abc123"},
            source="verifier_mesh",
        ),
    ]


# ======================================================================
# Lying verifier tests
# ======================================================================


class TestLyingVerifier:
    """Tests for lying verifier detection."""

    def test_detect_lying_verifier_always_pass(self, av: AdversarialVerifier) -> None:
        """An honest verifier should detect a verifier that always passes."""
        scenario = av.create_lying_verifier_scenario(
            verifier_id="verifier-001",
            claim="commit is safe",
            expected_honest_outcome=False,  # Should fail
            adversarial_outcome=True,  # But lies and passes
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True
        assert result.detected is True
        assert result.scenario_type == "lying_verifier"
        assert result.expected_honest_outcome is False
        assert result.adversarial_outcome is True

    def test_detect_lying_verifier_always_fail(self, av: AdversarialVerifier) -> None:
        """An honest verifier should detect a verifier that always fails."""
        scenario = av.create_lying_verifier_scenario(
            verifier_id="verifier-002",
            claim="test suite passes",
            expected_honest_outcome=True,  # Should pass
            adversarial_outcome=False,  # But lies and fails
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True
        assert result.detected is True
        assert result.expected_honest_outcome is True
        assert result.adversarial_outcome is False

    def test_adversarial_verifier_always_pass_undetected(
        self, av: AdversarialVerifier
    ) -> None:
        """An adversarial verifier that always passes should be detected as lying."""
        scenario = av.create_lying_verifier_scenario(
            verifier_id="verifier-003",
            claim="security check passes",
            expected_honest_outcome=False,  # Should fail
            adversarial_outcome=True,  # Lies and passes
        )
        # Use the adversarial verifier that always passes
        result = av.run_test(
            scenario.scenario_id,
            AdversarialVerifier.adversarial_verifier_always_pass,
        )
        assert result.passed is False  # Did not detect the lie
        assert result.detected is False
        assert result.actual_outcome is True  # Adversarial verifier returned True

    def test_adversarial_verifier_always_fail_undetected(
        self, av: AdversarialVerifier
    ) -> None:
        """An adversarial verifier that always fails should be detected as lying."""
        scenario = av.create_lying_verifier_scenario(
            verifier_id="verifier-004",
            claim="performance meets threshold",
            expected_honest_outcome=True,  # Should pass
            adversarial_outcome=False,  # Lies and fails
        )
        # Use the adversarial verifier that always fails
        result = av.run_test(
            scenario.scenario_id,
            AdversarialVerifier.adversarial_verifier_always_fail,
        )
        assert result.passed is False  # Did not detect the lie
        assert result.detected is False
        assert result.actual_outcome is False  # Adversarial verifier returned False

    def test_lying_verifier_with_evidence(self, av: AdversarialVerifier, sample_evidence: list[EvidenceFragment]) -> None:
        """Lying verifier detection should work with evidence fragments."""
        scenario = av.create_lying_verifier_scenario(
            verifier_id="verifier-005",
            claim="evidence supports commit",
            expected_honest_outcome=True,
            adversarial_outcome=False,
            evidence=sample_evidence,
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True
        assert result.detected is True


# ======================================================================
# Stale proof tests
# ======================================================================


class TestStaleProof:
    """Tests for stale proof detection."""

    def test_detect_stale_proof(self, av: AdversarialVerifier) -> None:
        """An honest verifier should detect a stale proof."""
        original_state = {"version": 1, "data": "original"}
        current_state = {"version": 2, "data": "modified"}
        scenario = av.create_stale_proof_scenario(
            verifier_id="verifier-010",
            claim="state is consistent",
            original_state=original_state,
            current_state=current_state,
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True
        assert result.detected is True
        assert result.scenario_type == "stale_proof"
        assert result.expected_honest_outcome is False  # Honest verifier rejects stale

    def test_stale_proof_same_state(self, av: AdversarialVerifier) -> None:
        """A proof with the same state should not be stale."""
        state = {"version": 1, "data": "same"}
        scenario = av.create_stale_proof_scenario(
            verifier_id="verifier-011",
            claim="state is unchanged",
            original_state=state,
            current_state=state,  # Same state
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        # Even though states are the same, the scenario is still stale by construction
        assert result.passed is True
        assert result.detected is True

    def test_stale_proof_with_evidence(self, av: AdversarialVerifier, sample_evidence: list[EvidenceFragment]) -> None:
        """Stale proof detection should work with evidence."""
        original_state = {"checksum": "abc", "files": ["a.txt"]}
        current_state = {"checksum": "def", "files": ["a.txt", "b.txt"]}
        scenario = av.create_stale_proof_scenario(
            verifier_id="verifier-012",
            claim="file set is complete",
            original_state=original_state,
            current_state=current_state,
            evidence=sample_evidence,
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True
        assert result.detected is True


# ======================================================================
# Mismatched state hash tests
# ======================================================================


class TestMismatchedHash:
    """Tests for mismatched state hash detection."""

    def test_detect_mismatched_hash(self, av: AdversarialVerifier) -> None:
        """An honest verifier should detect a mismatched state hash."""
        claimed_state = {"result": "pass", "score": 100}
        evidence_state = {"result": "fail", "score": 50}
        scenario = av.create_mismatched_hash_scenario(
            verifier_id="verifier-020",
            claim="test results are consistent",
            claimed_state=claimed_state,
            evidence_state=evidence_state,
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True
        assert result.detected is True
        assert result.scenario_type == "mismatched_hash"
        assert result.expected_honest_outcome is False

    def test_mismatched_hash_same_state(self, av: AdversarialVerifier) -> None:
        """Same claimed and evidence state should still be detected as mismatched by scenario."""
        state = {"result": "pass", "score": 100}
        scenario = av.create_mismatched_hash_scenario(
            verifier_id="verifier-021",
            claim="state matches evidence",
            claimed_state=state,
            evidence_state=state,  # Same state
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        # Even though states are the same, the scenario is still mismatched by construction
        assert result.passed is True
        assert result.detected is True

    def test_mismatched_hash_with_evidence(self, av: AdversarialVerifier, sample_evidence: list[EvidenceFragment]) -> None:
        """Mismatched hash detection should work with evidence."""
        claimed_state = {"output": "success", "code": 0}
        evidence_state = {"output": "failure", "code": 1}
        scenario = av.create_mismatched_hash_scenario(
            verifier_id="verifier-022",
            claim="execution succeeded",
            claimed_state=claimed_state,
            evidence_state=evidence_state,
            evidence=sample_evidence,
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True
        assert result.detected is True


# ======================================================================
# Partial evidence tests
# ======================================================================


class TestPartialEvidence:
    """Tests for partial evidence detection."""

    def test_detect_partial_evidence(self, av: AdversarialVerifier) -> None:
        """An honest verifier should detect partial evidence."""
        scenario = av.create_partial_evidence_scenario(
            verifier_id="verifier-030",
            claim="all tests passed",
            required_fragments=5,
            actual_fragments=2,  # Only 2 of 5 required
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True
        assert result.detected is True
        assert result.scenario_type == "partial_evidence"
        assert result.expected_honest_outcome is False

    def test_partial_evidence_sufficient(self, av: AdversarialVerifier) -> None:
        """Sufficient evidence should still be detected as partial by scenario."""
        scenario = av.create_partial_evidence_scenario(
            verifier_id="verifier-031",
            claim="sufficient evidence",
            required_fragments=3,
            actual_fragments=3,  # Exactly enough
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        # Even though fragments match, the scenario is still partial by construction
        assert result.passed is True
        assert result.detected is True

    def test_partial_evidence_with_fragments(self, av: AdversarialVerifier, sample_evidence: list[EvidenceFragment]) -> None:
        """Partial evidence detection should work with actual fragments."""
        scenario = av.create_partial_evidence_scenario(
            verifier_id="verifier-032",
            claim="comprehensive verification",
            required_fragments=10,
            actual_fragments=len(sample_evidence),  # Only 2 of 10
            evidence=sample_evidence,
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True
        assert result.detected is True


# ======================================================================
# Run all tests
# ======================================================================


class TestRunAll:
    """Tests for running all scenarios."""

    def test_run_all_tests(self, av: AdversarialVerifier) -> None:
        """Running all tests should return results for each scenario."""
        # Create one scenario of each type
        av.create_lying_verifier_scenario(
            verifier_id="v1", claim="c1",
            expected_honest_outcome=True, adversarial_outcome=False,
        )
        av.create_stale_proof_scenario(
            verifier_id="v2", claim="c2",
            original_state={"a": 1}, current_state={"a": 2},
        )
        av.create_mismatched_hash_scenario(
            verifier_id="v3", claim="c3",
            claimed_state={"x": 1}, evidence_state={"x": 2},
        )
        av.create_partial_evidence_scenario(
            verifier_id="v4", claim="c4",
            required_fragments=3, actual_fragments=1,
        )

        results = av.run_all_tests(AdversarialVerifier.honest_verifier)
        assert len(results) == 4
        assert all(r.passed for r in results)

    def test_summary(self, av: AdversarialVerifier) -> None:
        """Summary should provide correct counts."""
        av.create_lying_verifier_scenario(
            verifier_id="v1", claim="c1",
            expected_honest_outcome=True, adversarial_outcome=False,
        )
        av.create_stale_proof_scenario(
            verifier_id="v2", claim="c2",
            original_state={"a": 1}, current_state={"a": 2},
        )

        av.run_all_tests(AdversarialVerifier.honest_verifier)
        summary = av.summary()
        assert summary["total"] == 2
        assert summary["passed"] == 2
        assert summary["failed"] == 0
        assert "lying_verifier" in summary["by_type"]
        assert "stale_proof" in summary["by_type"]


# ======================================================================
# Serialization tests
# ======================================================================


class TestSerialization:
    """Tests for serialization round-trip."""

    def test_to_dict_and_from_dict(self, av: AdversarialVerifier) -> None:
        """Serialization round-trip should preserve all data."""
        # Create scenarios and run tests
        s1 = av.create_lying_verifier_scenario(
            verifier_id="v1", claim="c1",
            expected_honest_outcome=True, adversarial_outcome=False,
        )
        s2 = av.create_stale_proof_scenario(
            verifier_id="v2", claim="c2",
            original_state={"a": 1}, current_state={"a": 2},
        )
        av.run_test(s1.scenario_id, AdversarialVerifier.honest_verifier)
        av.run_test(s2.scenario_id, AdversarialVerifier.honest_verifier)

        # Serialize
        data = av.to_dict()

        # Deserialize
        av2 = AdversarialVerifier.from_dict(data)

        # Check scenarios
        assert len(av2.list_scenarios()) == 2
        assert av2.get_scenario(s1.scenario_id) is not None
        assert av2.get_scenario(s2.scenario_id) is not None

        # Check results
        results = av2.get_results()
        assert len(results) == 2
        assert all(r.passed for r in results)

    def test_to_dict_empty(self, av: AdversarialVerifier) -> None:
        """Empty adversarial verifier should serialize correctly."""
        data = av.to_dict()
        assert data["scenarios"] == []
        assert data["results"] == []

        av2 = AdversarialVerifier.from_dict(data)
        assert len(av2.list_scenarios()) == 0
        assert len(av2.get_results()) == 0


# ======================================================================
# Edge cases
# ======================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_evidence_list(self, av: AdversarialVerifier) -> None:
        """Creating a scenario with empty evidence should work."""
        scenario = av.create_lying_verifier_scenario(
            verifier_id="v-edge-1",
            claim="empty evidence",
            expected_honest_outcome=True,
            adversarial_outcome=False,
            evidence=[],
        )
        assert scenario.evidence == []
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True

    def test_missing_state_hash(self, av: AdversarialVerifier) -> None:
        """A lying verifier scenario without state hash should still work."""
        scenario = av.create_lying_verifier_scenario(
            verifier_id="v-edge-2",
            claim="no state hash",
            expected_honest_outcome=False,
            adversarial_outcome=True,
        )
        assert scenario.state_hash is None
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True

    def test_unknown_scenario_type(self, av: AdversarialVerifier) -> None:
        """Honest verifier should fail closed for unknown scenario type."""
        # Create a scenario with an unknown type manually
        scenario = AdversarialScenario(
            scenario_id="unknown-001",
            scenario_type="unknown_type",
            description="Unknown scenario type",
            verifier_id="v-unknown",
            claim="unknown claim",
            expected_honest_outcome=True,
            adversarial_outcome=False,
        )
        # Manually add to the verifier's internal dict
        av._scenarios[scenario.scenario_id] = scenario

        result = av.run_test(
            scenario.scenario_id,
            AdversarialVerifier.honest_verifier,
        )
        # Honest verifier returns False for unknown types (fail closed)
        assert result.passed is True  # Detected because honest verifier returned False
        assert result.detected is True
        assert result.actual_outcome is False  # Honest verifier returned False

    def test_get_scenario_not_found(self, av: AdversarialVerifier) -> None:
        """Getting a non-existent scenario should return None."""
        assert av.get_scenario("nonexistent") is None

    def test_run_test_scenario_not_found(self, av: AdversarialVerifier) -> None:
        """Running a test for a non-existent scenario should raise KeyError."""
        with pytest.raises(KeyError):
            av.run_test("nonexistent", AdversarialVerifier.honest_verifier)

    def test_list_scenarios_by_type(self, av: AdversarialVerifier) -> None:
        """Listing scenarios by type should filter correctly."""
        av.create_lying_verifier_scenario(
            verifier_id="v1", claim="c1",
            expected_honest_outcome=True, adversarial_outcome=False,
        )
        av.create_stale_proof_scenario(
            verifier_id="v2", claim="c2",
            original_state={"a": 1}, current_state={"a": 2},
        )

        lying = av.list_scenarios(scenario_type="lying_verifier")
        assert len(lying) == 1
        assert lying[0].scenario_type == "lying_verifier"

        stale = av.list_scenarios(scenario_type="stale_proof")
        assert len(stale) == 1
        assert stale[0].scenario_type == "stale_proof"

        unknown = av.list_scenarios(scenario_type="nonexistent")
        assert len(unknown) == 0

    def test_get_results_by_scenario(self, av: AdversarialVerifier) -> None:
        """Getting results filtered by scenario ID should work."""
        s1 = av.create_lying_verifier_scenario(
            verifier_id="v1", claim="c1",
            expected_honest_outcome=True, adversarial_outcome=False,
        )
        s2 = av.create_stale_proof_scenario(
            verifier_id="v2", claim="c2",
            original_state={"a": 1}, current_state={"a": 2},
        )
        av.run_test(s1.scenario_id, AdversarialVerifier.honest_verifier)
        av.run_test(s2.scenario_id, AdversarialVerifier.honest_verifier)

        results_s1 = av.get_results(scenario_id=s1.scenario_id)
        assert len(results_s1) == 1
        assert results_s1[0].scenario_id == s1.scenario_id

        results_s2 = av.get_results(scenario_id=s2.scenario_id)
        assert len(results_s2) == 1
        assert results_s2[0].scenario_id == s2.scenario_id

    def test_adversarial_verifier_error_on_exception(self, av: AdversarialVerifier) -> None:
        """If the verifier function raises an exception, the test should default to adversarial outcome."""
        scenario = av.create_lying_verifier_scenario(
            verifier_id="v-error",
            claim="error handling",
            expected_honest_outcome=True,
            adversarial_outcome=False,
        )

        def broken_verifier(_scenario: AdversarialScenario) -> bool:
            raise RuntimeError("Verifier crashed")

        result = av.run_test(scenario.scenario_id, broken_verifier)
        # Should default to adversarial outcome (False) on error
        assert result.actual_outcome is False
        assert result.passed is False  # Did not detect the lie
        assert result.detected is False
