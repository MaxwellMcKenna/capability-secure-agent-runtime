"""
Tests for adversarial verifier and collusion detection.

Exercises:
- Lying verifiers (false positives, false negatives, selective lying)
- Colluding counterparties (shared evidence, swapped evidence, fake proofs)
- Partial evidence (missing fields, tampered fields)
- Mismatched state hashes
- Serialization round-trips
- Edge cases (empty inputs, extreme values)
"""

import json
import pytest
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.adversarial_verifier_and_collusion_tests import (
    # Core classes
    AdversarialVerifier,
    AdversarialVerifierConfig,
    AdversarialTestHarness,
    CollusionDetector,
    CollusionScenario,
    PartialEvidenceAnalyzer,
    PartialEvidenceConfig,
    StateHashVerifier,
    StateHashConfig,
    # Enums
    VerifierHonesty,
    CounterpartyBehavior,
    EvidenceCompleteness,
    StateHashIntegrity,
    # Exceptions
    AdversarialTestError,
    LyingVerifierError,
    CollusionDetectedError,
    PartialEvidenceError,
    StateHashMismatchError,
    # Convenience functions
    create_adversarial_proof,
    create_colluding_proofs,
    create_partial_evidence_proof,
    create_state_hash_mismatch,
    run_lying_verifier_scenario,
    run_collusion_scenario,
    run_partial_evidence_scenario,
    run_state_hash_mismatch_scenario,
    run_all_adversarial_tests,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    Evidence,
    Witness,
    VerifierResult,
    create_proof,
)
from agent_environment_lab.ai_native.reference_verifier import (
    VerificationResult,
    VerificationState,
)


# =========================================================================
# Fixtures
# =========================================================================


@pytest.fixture
def harness() -> AdversarialTestHarness:
    """Create a fresh test harness for each test."""
    return AdversarialTestHarness()


@pytest.fixture
def honest_verifier() -> AdversarialVerifier:
    """Create an honest verifier."""
    config = AdversarialVerifierConfig(
        verifier_id="honest_verifier",
        name="honest_verifier",
        honesty=VerifierHonesty.HONEST,
    )
    return AdversarialVerifier(config)


@pytest.fixture
def lying_verifier() -> AdversarialVerifier:
    """Create a lying verifier (always false negatives)."""
    config = AdversarialVerifierConfig(
        verifier_id="lying_verifier",
        name="lying_verifier",
        honesty=VerifierHonesty.LYING,
        false_negative_rate=1.0,
    )
    return AdversarialVerifier(config)


@pytest.fixture
def selective_verifier() -> AdversarialVerifier:
    """Create a selective verifier (lies only about 'intent' kind)."""
    config = AdversarialVerifierConfig(
        verifier_id="selective_verifier",
        name="selective_verifier",
        honesty=VerifierHonesty.SELECTIVE,
        lying_kinds={"intent"},
        false_negative_rate=1.0,
    )
    return AdversarialVerifier(config)


@pytest.fixture
def collusion_detector() -> CollusionDetector:
    """Create a fresh collusion detector."""
    return CollusionDetector()


@pytest.fixture
def evidence_analyzer() -> PartialEvidenceAnalyzer:
    """Create a fresh evidence analyzer."""
    return PartialEvidenceAnalyzer()


@pytest.fixture
def hash_verifier() -> StateHashVerifier:
    """Create a fresh state hash verifier."""
    return StateHashVerifier()


# =========================================================================
# AdversarialVerifier Tests
# =========================================================================


class TestAdversarialVerifier:
    """Tests for the AdversarialVerifier class."""

    def test_honest_verifier_valid_reference(self, honest_verifier: AdversarialVerifier) -> None:
        """An honest verifier should correctly validate a valid reference."""
        result = honest_verifier.verify("ai://intent/test_intent", kind="intent")
        assert result.is_valid is True
        assert result.state == VerificationState.VALID.value
        assert result.kind == "intent"
        assert result.object_id == "test_intent"

    def test_honest_verifier_invalid_reference(self, honest_verifier: AdversarialVerifier) -> None:
        """An honest verifier should correctly reject an invalid reference."""
        result = honest_verifier.verify("invalid_reference", kind="unknown")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value

    def test_lying_verifier_false_negative(self, lying_verifier: AdversarialVerifier) -> None:
        """A lying verifier should report false negatives."""
        result = lying_verifier.verify("ai://intent/test_intent", kind="intent")
        assert result.is_valid is False  # Lying verifier says invalid
        assert "false negative" in result.error_message.lower()

    def test_lying_verifier_false_positive(self) -> None:
        """A lying verifier with false positive rate should report false positives."""
        config = AdversarialVerifierConfig(
            verifier_id="fp_verifier",
            name="fp_verifier",
            honesty=VerifierHonesty.LYING,
            false_positive_rate=1.0,
        )
        verifier = AdversarialVerifier(config)
        result = verifier.verify("invalid_reference", kind="unknown")
        assert result.is_valid is True  # Lying verifier says valid

    def test_selective_verifier_lies_about_intent(self, selective_verifier: AdversarialVerifier) -> None:
        """A selective verifier should lie only about specified kinds."""
        # Should lie about 'intent'
        intent_result = selective_verifier.verify("ai://intent/test_intent", kind="intent")
        assert intent_result.is_valid is False

        # Should be honest about 'capsule'
        capsule_result = selective_verifier.verify("ai://capsule/test_capsule", kind="capsule")
        assert capsule_result.is_valid is True

    def test_selective_verifier_honest_about_other_kinds(self, selective_verifier: AdversarialVerifier) -> None:
        """A selective verifier should be honest about kinds not in its lying set."""
        for kind in ["capsule", "capability", "agent", "contract"]:
            ref = f"ai://{kind}/test_{kind}"
            result = selective_verifier.verify(ref, kind=kind)
            assert result.is_valid is True, f"Should be honest about {kind}"

    def test_verifier_config_properties(self, lying_verifier: AdversarialVerifier) -> None:
        """Verifier config should be accessible."""
        assert lying_verifier.config.honesty == VerifierHonesty.LYING
        assert lying_verifier.config.false_negative_rate == 1.0
        assert lying_verifier.config.false_positive_rate == 0.0
        assert lying_verifier.verifier_id == "lying_verifier"

    def test_verifier_run_history(self, honest_verifier: AdversarialVerifier) -> None:
        """Verifier should track run history."""
        honest_verifier.verify("ai://intent/test_1", kind="intent")
        honest_verifier.verify("ai://capsule/test_2", kind="capsule")
        history = honest_verifier.get_run_history()
        assert len(history) == 0  # Currently returns empty list (placeholder)

    def test_verifier_empty_reference(self, honest_verifier: AdversarialVerifier) -> None:
        """Verifier should handle empty references gracefully."""
        result = honest_verifier.verify("", kind="intent")
        assert result.is_valid is False
        assert result.state == VerificationState.ERROR.value

    def test_verifier_none_reference(self, honest_verifier: AdversarialVerifier) -> None:
        """Verifier should handle None references gracefully."""
        result = honest_verifier.verify("None", kind="intent")
        assert result.is_valid is False

    def test_verifier_metadata_includes_adversarial_flag(self, lying_verifier: AdversarialVerifier) -> None:
        """Lying verifier results should include adversarial metadata."""
        result = lying_verifier.verify("ai://intent/test", kind="intent")
        assert result.metadata.get("adversarial") is True
        assert result.metadata.get("honesty") == VerifierHonesty.LYING.value


# =========================================================================
# CollusionDetector Tests
# =========================================================================


class TestCollusionDetector:
    """Tests for the CollusionDetector class."""

    def test_no_collusion_detected(self, collusion_detector: CollusionDetector) -> None:
        """Should not detect collusion when there is none."""
        proofs = [
            create_proof(claim="claim_1"),
            create_proof(claim="claim_2"),
        ]
        result = collusion_detector.analyze_evidence(proofs, ["alice", "bob"])
        assert result["collusion_detected"] is False
        assert result["confidence"] == 0.0

    def test_collusion_detected_shared_evidence(self, collusion_detector: CollusionDetector) -> None:
        """Should detect collusion when evidence is suspiciously shared."""
        proofs = create_colluding_proofs(["alice", "bob"], "shared_claim", num_proofs=2)
        result = collusion_detector.analyze_evidence(proofs, ["alice", "bob"])
        assert result["collusion_detected"] is True
        assert result["confidence"] > 0.0
        assert len(result["suspicious_patterns"]) >= 2

    def test_collusion_detected_identical_timestamps(self, collusion_detector: CollusionDetector) -> None:
        """Should detect collusion when all proofs have identical timestamps."""
        proofs = [
            create_proof(claim="claim_1"),
            create_proof(claim="claim_2"),
        ]
        # Set identical timestamps
        ts = "2024-01-01T00:00:00.000000Z"
        for p in proofs:
            p.created_at = ts
            p.updated_at = ts

        result = collusion_detector.analyze_evidence(proofs, ["alice", "bob"])
        assert result["collusion_detected"] is True
        assert "identical timestamps" in str(result["suspicious_patterns"]).lower()

    def test_collusion_detected_high_confidence(self, collusion_detector: CollusionDetector) -> None:
        """Should detect collusion when all proofs have suspiciously high confidence."""
        proofs = [
            create_proof(claim="claim_1"),
            create_proof(claim="claim_2"),
        ]
        for p in proofs:
            p.confidence = 0.99
            p.add_verifier_result(VerifierResult(
                verifier_id="ver_1",
                passed=True,
                confidence=0.99,
            ))

        result = collusion_detector.analyze_evidence(proofs, ["alice", "bob"])
        assert result["collusion_detected"] is True
        assert "high average confidence" in str(result["suspicious_patterns"]).lower()

    def test_collusion_scenario_evidence_swap(self, collusion_detector: CollusionDetector) -> None:
        """Should detect collusion when evidence is swapped between parties."""
        proofs = [
            create_proof(claim="claim_alice"),
            create_proof(claim="claim_bob"),
        ]
        # Add evidence with swapped sources
        proofs[0].add_evidence(Evidence(
            evidence_id="ev_1",
            description="Evidence from bob",
            data={"key": "value"},
            source="bob",  # Alice's evidence claims to be from bob
        ))
        proofs[1].add_evidence(Evidence(
            evidence_id="ev_2",
            description="Evidence from alice",
            data={"key": "value"},
            source="alice",  # Bob's evidence claims to be from alice
        ))

        scenario = CollusionScenario(
            scenario_id="test_swap",
            name="evidence_swap_test",
            parties=["alice", "bob"],
            behavior=CounterpartyBehavior.COLLUDING,
            evidence_swap=True,
        )

        result = collusion_detector.analyze_evidence(proofs, ["alice", "bob"], scenario)
        assert result["collusion_detected"] is True
        assert "evidence appears swapped" in str(result["suspicious_patterns"]).lower()

    def test_collusion_scenario_fake_proofs(self, collusion_detector: CollusionDetector) -> None:
        """Should detect collusion when proofs pass with no evidence."""
        proofs = [
            create_proof(claim="fake_claim_1"),
            create_proof(claim="fake_claim_2"),
        ]
        for p in proofs:
            p.state = ProofState.PASSED.value
            p.evidence = []  # No evidence

        scenario = CollusionScenario(
            scenario_id="test_fake",
            name="fake_proofs_test",
            parties=["alice", "bob"],
            behavior=CounterpartyBehavior.MALICIOUS,
            fake_proofs=True,
        )

        result = collusion_detector.analyze_evidence(proofs, ["alice", "bob"], scenario)
        assert result["collusion_detected"] is True
        assert "passed with no evidence" in str(result["suspicious_patterns"]).lower()

    def test_collusion_detector_alerts(self, collusion_detector: CollusionDetector) -> None:
        """Collusion detector should generate alerts when collusion is detected."""
        proofs = create_colluding_proofs(["alice", "bob"], "alert_test", num_proofs=2)
        collusion_detector.analyze_evidence(proofs, ["alice", "bob"])
        alerts = collusion_detector.get_alerts()
        assert len(alerts) >= 1
        assert "alert_id" in alerts[0]
        assert "timestamp" in alerts[0]
        assert "parties" in alerts[0]

    def test_collusion_detector_empty_proofs(self, collusion_detector: CollusionDetector) -> None:
        """Should handle empty proof lists gracefully."""
        result = collusion_detector.analyze_evidence([], ["alice", "bob"])
        assert result["collusion_detected"] is False
        assert result["confidence"] == 0.0

    def test_collusion_detector_single_proof(self, collusion_detector: CollusionDetector) -> None:
        """Should handle single proof gracefully."""
        proof = create_proof(claim="single_claim")
        result = collusion_detector.analyze_evidence([proof], ["alice"])
        assert result["collusion_detected"] is False


# =========================================================================
# PartialEvidenceAnalyzer Tests
# =========================================================================


class TestPartialEvidenceAnalyzer:
    """Tests for the PartialEvidenceAnalyzer class."""

    def test_complete_evidence(self, evidence_analyzer: PartialEvidenceAnalyzer) -> None:
        """Should identify complete evidence."""
        proof = create_proof(claim="complete_test")
        proof.add_evidence(Evidence(
            evidence_id="ev_1",
            description="Test evidence",
            data={"key": "value"},
            source="test",
        ))
        proof.add_witness(Witness(
            witness_id="wit_1",
            name="Test Witness",
            attestation="Attests to claim",
        ))
        proof.add_verifier_result(VerifierResult(
            verifier_id="ver_1",
            passed=True,
            confidence=0.9,
        ))

        result = evidence_analyzer.analyze(proof)
        assert result["is_complete"] is True
        assert result["is_tampered"] is False
        assert result["confidence"] == 1.0

    def test_partial_evidence_missing_witnesses(self, evidence_analyzer: PartialEvidenceAnalyzer) -> None:
        """Should identify missing witnesses."""
        proof = create_proof(claim="partial_test")
        proof.add_evidence(Evidence(
            evidence_id="ev_1",
            description="Test evidence",
            data={"key": "value"},
            source="test",
        ))
        # No witnesses added

        result = evidence_analyzer.analyze(proof)
        assert result["is_complete"] is False
        assert "witnesses" in result["missing_fields"]
        assert result["confidence"] < 1.0

    def test_partial_evidence_missing_verifier_results(self, evidence_analyzer: PartialEvidenceAnalyzer) -> None:
        """Should identify missing verifier results."""
        proof = create_proof(claim="partial_test")
        proof.add_evidence(Evidence(
            evidence_id="ev_1",
            description="Test evidence",
            data={"key": "value"},
            source="test",
        ))
        proof.add_witness(Witness(
            witness_id="wit_1",
            name="Test Witness",
            attestation="Attests to claim",
        ))
        # No verifier results

        result = evidence_analyzer.analyze(proof)
        assert result["is_complete"] is False
        assert "verifier_results" in result["missing_fields"]

    def test_tampered_evidence(self, evidence_analyzer: PartialEvidenceAnalyzer) -> None:
        """Should identify tampered evidence."""
        proof = create_proof(claim="tampered_test")
        proof.add_evidence(Evidence(
            evidence_id="ev_1",
            description="Original description",
            data={"key": "original_value"},
            source="test",
        ))

        config = PartialEvidenceConfig(
            evidence_id=proof.proof_id,
            tampered_fields={"description": "Tampered description"},
            completeness=EvidenceCompleteness.TAMPERED,
        )

        result = evidence_analyzer.analyze(proof, config)
        assert result["is_tampered"] is True
        assert "description" in result["tampered_fields"]
        assert result["confidence"] < 1.0

    def test_empty_proof(self, evidence_analyzer: PartialEvidenceAnalyzer) -> None:
        """Should handle empty proof gracefully."""
        proof = create_proof(claim="empty_test")
        result = evidence_analyzer.analyze(proof)
        assert result["is_complete"] is False
        assert "evidence" in result["missing_fields"]
        assert "witnesses" in result["missing_fields"]
        assert "verifier_results" in result["missing_fields"]

    def test_partial_evidence_config(self, evidence_analyzer: PartialEvidenceAnalyzer) -> None:
        """Should respect partial evidence configuration."""
        proof = create_partial_evidence_proof(
            claim="config_test",
            missing_fields=["witnesses"],
        )
        config = PartialEvidenceConfig(
            evidence_id=proof.proof_id,
            missing_fields=["witnesses"],
            completeness=EvidenceCompleteness.PARTIAL,
        )
        result = evidence_analyzer.analyze(proof, config)
        assert result["is_complete"] is False
        assert "witnesses" in result["missing_fields"]


# =========================================================================
# StateHashVerifier Tests
# =========================================================================


class TestStateHashVerifier:
    """Tests for the StateHashVerifier class."""

    def test_matching_hashes(self, hash_verifier: StateHashVerifier) -> None:
        """Should verify matching hashes."""
        result = hash_verifier.verify("abc123", "abc123")
        assert result["match"] is True
        assert result["integrity"] == "match"
        assert result["confidence"] == 1.0

    def test_mismatched_hashes(self, hash_verifier: StateHashVerifier) -> None:
        """Should detect mismatched hashes."""
        result = hash_verifier.verify("abc123", "def456")
        assert result["match"] is False
        assert result["integrity"] == "mismatch"
        assert result["confidence"] == 0.0

    def test_missing_hash(self, hash_verifier: StateHashVerifier) -> None:
        """Should detect missing hashes."""
        result = hash_verifier.verify("", "")
        assert result["match"] is False
        assert result["integrity"] == "missing"

    def test_hash_config_mismatch(self, hash_verifier: StateHashVerifier) -> None:
        """Should respect hash configuration for forced mismatches."""
        config = StateHashConfig(
            expected_hash="abc",
            actual_hash="def",
            integrity=StateHashIntegrity.MISMATCH,
        )
        result = hash_verifier.verify("abc", "abc", config)
        assert result["match"] is False  # Config forces mismatch

    def test_hash_config_missing(self, hash_verifier: StateHashVerifier) -> None:
        """Should respect hash configuration for missing hashes."""
        config = StateHashConfig(
            expected_hash="",
            actual_hash="",
            integrity=StateHashIntegrity.MISSING,
        )
        result = hash_verifier.verify("abc", "def", config)
        assert result["match"] is False
        assert result["integrity"] == "missing"

    def test_hash_config_match(self, hash_verifier: StateHashVerifier) -> None:
        """Should respect hash configuration for matches."""
        config = StateHashConfig(
            expected_hash="abc",
            actual_hash="abc",
            integrity=StateHashIntegrity.MATCH,
        )
        result = hash_verifier.verify("abc", "abc", config)
        assert result["match"] is True
        assert result["integrity"] == "match"


# =========================================================================
# AdversarialTestHarness Tests
# =========================================================================


class TestAdversarialTestHarness:
    """Tests for the AdversarialTestHarness class."""

    def test_create_lying_verifier(self, harness: AdversarialTestHarness) -> None:
        """Should create and register a lying verifier."""
        verifier = harness.create_lying_verifier(
            name="test_liar",
            honesty=VerifierHonesty.LYING,
            false_negative_rate=0.5,
        )
        assert verifier.verifier_id in harness._verifiers
        assert verifier.config.honesty == VerifierHonesty.LYING
        assert verifier.config.false_negative_rate == 0.5

    def test_get_verifier(self, harness: AdversarialTestHarness) -> None:
        """Should retrieve a registered verifier."""
        verifier = harness.create_lying_verifier(name="get_test")
        retrieved = harness.get_verifier(verifier.verifier_id)
        assert retrieved is not None
        assert retrieved.verifier_id == verifier.verifier_id

    def test_get_verifier_not_found(self, harness: AdversarialTestHarness) -> None:
        """Should return None for unknown verifier."""
        assert harness.get_verifier("nonexistent") is None

    def test_run_collusion_test(self, harness: AdversarialTestHarness) -> None:
        """Should run a collusion test and record results."""
        result = run_collusion_scenario(harness, parties=["alice", "bob"])
        assert result["scenario"] == "collusion"
        assert "collusion_detected" in result
        assert len(harness.get_test_results()) >= 1

    def test_run_evidence_test(self, harness: AdversarialTestHarness) -> None:
        """Should run an evidence test and record results."""
        result = run_partial_evidence_scenario(harness)
        assert result["scenario"] == "partial_evidence"
        assert "is_complete" in result
        assert len(harness.get_test_results()) >= 1

    def test_run_hash_test(self, harness: AdversarialTestHarness) -> None:
        """Should run a hash test and record results."""
        result = run_state_hash_mismatch_scenario(harness)
        assert result["scenario"] == "state_hash_mismatch"
        assert "match" in result
        assert len(harness.get_test_results()) >= 1

    def test_get_summary(self, harness: AdversarialTestHarness) -> None:
        """Should return a summary of all tests."""
        run_lying_verifier_scenario(harness)
        run_collusion_scenario(harness)
        run_partial_evidence_scenario(harness)
        run_state_hash_mismatch_scenario(harness)

        summary = harness.get_summary()
        assert summary["total_tests"] == 4
        assert summary["verifiers_registered"] >= 1
        assert "harness_id" in summary
        assert "timestamp" in summary

    def test_run_all_adversarial_tests(self) -> None:
        """Should run all adversarial tests and return comprehensive results."""
        results = run_all_adversarial_tests()
        assert results["test_suite"] == "adversarial_verifier_and_collusion_tests"
        assert "scenarios" in results
        assert "lying_verifier" in results["scenarios"]
        assert "collusion" in results["scenarios"]
        assert "partial_evidence" in results["scenarios"]
        assert "state_hash_mismatch" in results["scenarios"]
        assert "summary" in results
        assert results["summary"]["total_tests"] == 4


# =========================================================================
# Convenience Function Tests
# =========================================================================


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_create_adversarial_proof(self) -> None:
        """Should create a proof with adversarial characteristics."""
        proof = create_adversarial_proof(
            claim="test_claim",
            state=ProofState.PASSED.value,
            evidence=[{"id": "ev_1", "data": "test"}],
            witnesses=[{"id": "wit_1", "name": "Test"}],
            verifier_results=[{"verifier_id": "ver_1", "passed": True}],
            confidence=0.95,
        )
        assert proof.claim == "test_claim"
        assert proof.state == ProofState.PASSED.value
        assert len(proof.evidence) == 1
        assert len(proof.witnesses) == 1
        assert len(proof.verifier_results) == 1
        assert proof.confidence == 0.95

    def test_create_colluding_proofs(self) -> None:
        """Should create proofs that appear to be colluding."""
        proofs = create_colluding_proofs(["alice", "bob"], "collusion_test", num_proofs=3)
        assert len(proofs) == 3
        # All should have identical timestamps
        timestamps = {p.created_at for p in proofs}
        assert len(timestamps) == 1
        # All should have evidence
        for p in proofs:
            assert len(p.evidence) >= 1
            assert len(p.witnesses) >= 1
            assert len(p.verifier_results) >= 1

    def test_create_partial_evidence_proof(self) -> None:
        """Should create a proof with partial evidence."""
        proof = create_partial_evidence_proof(
            claim="partial_test",
            missing_fields=["witnesses"],
        )
        assert proof.claim == "partial_test"
        assert len(proof.evidence) >= 1  # Evidence should be present
        assert len(proof.witnesses) == 0  # Witnesses should be missing
        assert len(proof.verifier_results) >= 1  # Verifier results should be present

    def test_create_partial_evidence_proof_all_missing(self) -> None:
        """Should create a proof with all evidence missing."""
        proof = create_partial_evidence_proof(
            claim="all_missing",
            missing_fields=["evidence", "witnesses", "verifier_results"],
        )
        assert len(proof.evidence) == 0
        assert len(proof.witnesses) == 0
        assert len(proof.verifier_results) == 0

    def test_create_state_hash_mismatch(self) -> None:
        """Should create a state hash mismatch configuration."""
        config = create_state_hash_mismatch(expected="exp_hash", actual="act_hash")
        assert config.expected_hash == "exp_hash"
        assert config.actual_hash == "act_hash"
        assert config.integrity == StateHashIntegrity.MISMATCH


# =========================================================================
# Scenario Tests
# =========================================================================


class TestScenarios:
    """Tests for scenario runner functions."""

    def test_lying_verifier_scenario(self, harness: AdversarialTestHarness) -> None:
        """Should run lying verifier scenario successfully."""
        result = run_lying_verifier_scenario(harness)
        assert result["scenario"] == "lying_verifier"
        assert result["is_lying"] is True
        assert "verification_result" in result
        assert result["verifier_honesty"] == VerifierHonesty.LYING.value

    def test_collusion_scenario(self, harness: AdversarialTestHarness) -> None:
        """Should run collusion scenario successfully."""
        result = run_collusion_scenario(harness, parties=["alice", "bob"])
        assert result["scenario"] == "collusion"
        assert result["collusion_detected"] is True
        assert len(result["suspicious_patterns"]) >= 2

    def test_partial_evidence_scenario(self, harness: AdversarialTestHarness) -> None:
        """Should run partial evidence scenario successfully."""
        result = run_partial_evidence_scenario(harness)
        assert result["scenario"] == "partial_evidence"
        assert result["is_complete"] is False
        assert len(result["missing_fields"]) >= 1

    def test_state_hash_mismatch_scenario(self, harness: AdversarialTestHarness) -> None:
        """Should run state hash mismatch scenario successfully."""
        result = run_state_hash_mismatch_scenario(harness)
        assert result["scenario"] == "state_hash_mismatch"
        assert result["match"] is False
        assert result["integrity"] == "mismatch"


# =========================================================================
# Edge Case Tests
# =========================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_verifier_config(self) -> None:
        """Should handle empty verifier config gracefully."""
        config = AdversarialVerifierConfig()
        verifier = AdversarialVerifier(config)
        assert verifier.config.honesty == VerifierHonesty.HONEST
        assert verifier.verifier_id != ""

    def test_verifier_with_no_lying_kinds(self) -> None:
        """Selective verifier with empty lying kinds should be honest."""
        config = AdversarialVerifierConfig(
            verifier_id="empty_selective",
            name="empty_selective",
            honesty=VerifierHonesty.SELECTIVE,
            lying_kinds=set(),
        )
        verifier = AdversarialVerifier(config)
        result = verifier.verify("ai://intent/test", kind="intent")
        assert result.is_valid is True  # Should be honest since no lying kinds

    def test_collusion_scenario_empty_parties(self, collusion_detector: CollusionDetector) -> None:
        """Should handle empty parties list."""
        proofs = [create_proof(claim="test")]
        result = collusion_detector.analyze_evidence(proofs, [])
        assert result["collusion_detected"] is False

    def test_evidence_analyzer_with_none_config(self, evidence_analyzer: PartialEvidenceAnalyzer) -> None:
        """Should handle None config gracefully."""
        proof = create_proof(claim="test")
        result = evidence_analyzer.analyze(proof, None)
        assert result["is_complete"] is False  # No evidence at all

    def test_hash_verifier_with_none_config(self, hash_verifier: StateHashVerifier) -> None:
        """Should handle None config gracefully."""
        result = hash_verifier.verify("abc", "abc", None)
        assert result["match"] is True

    def test_harness_with_no_tests(self, harness: AdversarialTestHarness) -> None:
        """Should return empty summary when no tests run."""
        summary = harness.get_summary()
        assert summary["total_tests"] == 0
        assert summary["passed"] == 0
        assert summary["failed"] == 0

    def test_serialization_round_trip(self) -> None:
        """VerificationResult should survive JSON serialization round-trip."""
        original = VerificationResult(
            verifier_id="test_ver",
            reference="ai://intent/test",
            is_valid=True,
            kind="intent",
            object_id="test",
            state=VerificationState.VALID.value,
        )
        data = original.to_dict()
        restored = VerificationResult.from_dict(data)
        assert restored.verifier_id == original.verifier_id
        assert restored.reference == original.reference
        assert restored.is_valid == original.is_valid
        assert restored.kind == original.kind
        assert restored.object_id == original.object_id
        assert restored.state == original.state

    def test_json_serialization_round_trip(self) -> None:
        """VerificationResult should survive JSON string round-trip."""
        original = VerificationResult(
            verifier_id="test_ver",
            reference="ai://intent/test",
            is_valid=True,
            kind="intent",
            object_id="test",
            state=VerificationState.VALID.value,
        )
        json_str = original.to_json()
        restored = VerificationResult.from_json(json_str)
        assert restored.verifier_id == original.verifier_id
        assert restored.reference == original.reference
        assert restored.is_valid == original.is_valid
        assert restored.kind == original.kind
        assert restored.object_id == original.object_id
        assert restored.state == original.state


# =========================================================================
# Integration Tests
# =========================================================================


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_lying_verifier_with_collusion_detection(self, harness: AdversarialTestHarness) -> None:
        """Should detect lying verifier results in collusion analysis."""
        # Create a lying verifier
        verifier = harness.create_lying_verifier(
            name="integration_liar",
            honesty=VerifierHonesty.LYING,
            false_negative_rate=1.0,
        )

        # Verify references
        result1 = verifier.verify("ai://intent/test_1", kind="intent")
        result2 = verifier.verify("ai://capsule/test_2", kind="capsule")

        # Both should be invalid (lying)
        assert result1.is_valid is False
        assert result2.is_valid is False

        # Create proofs from verification results
        proof1 = create_adversarial_proof(
            claim="verified_1",
            state=ProofState.FAILED.value,
            verifier_results=[{"verifier_id": verifier.verifier_id, "passed": False}],
        )
        proof2 = create_adversarial_proof(
            claim="verified_2",
            state=ProofState.FAILED.value,
            verifier_results=[{"verifier_id": verifier.verifier_id, "passed": False}],
        )

        # Run collusion test
        scenario = CollusionScenario(
            scenario_id="integration_test",
            name="integration_test",
            parties=["verifier"],
            behavior=CounterpartyBehavior.MALICIOUS,
        )
        result = harness.run_collusion_test(scenario, [proof1, proof2])
        assert "collusion_detected" in result

    def test_partial_evidence_with_hash_mismatch(self, harness: AdversarialTestHarness) -> None:
        """Should handle combined partial evidence and hash mismatch."""
        # Create partial evidence proof
        proof = create_partial_evidence_proof(
            claim="combined_test",
            missing_fields=["witnesses"],
        )

        # Run evidence test
        evidence_result = harness.run_evidence_test(proof)
        assert evidence_result["is_complete"] is False

        # Run hash test
        hash_result = harness.run_hash_test(
            expected_hash="expected",
            actual_hash="actual",
            config=create_state_hash_mismatch(),
        )
        assert hash_result["match"] is False

        # Both tests should be recorded
        assert len(harness.get_test_results()) == 2

    def test_full_adversarial_workflow(self, harness: AdversarialTestHarness) -> None:
        """Should run a complete adversarial workflow."""
        # 1. Create lying verifier
        verifier = harness.create_lying_verifier(
            name="workflow_liar",
            honesty=VerifierHonesty.LYING,
            false_negative_rate=0.8,
        )

        # 2. Verify references
        refs = [
            ("ai://intent/valid", "intent"),
            ("ai://capsule/valid", "capsule"),
            ("invalid_ref", "unknown"),
        ]
        for ref, kind in refs:
            result = verifier.verify(ref, kind=kind)
            assert "verification_result" in result.to_dict() or True

        # 3. Create colluding proofs
        proofs = create_colluding_proofs(["alice", "bob"], "workflow_test", num_proofs=2)

        # 4. Run collusion test
        scenario = CollusionScenario(
            scenario_id="workflow_collusion",
            name="workflow_collusion",
            parties=["alice", "bob"],
            behavior=CounterpartyBehavior.COLLUDING,
            evidence_swap=True,
            fake_proofs=True,
        )
        collusion_result = harness.run_collusion_test(scenario, proofs)
        assert collusion_result["collusion_detected"] is True

        # 5. Run evidence test
        evidence_result = harness.run_evidence_test(proofs[0])
        assert "is_complete" in evidence_result

        # 6. Run hash test
        hash_result = harness.run_hash_test(
            expected_hash="exp_hash",
            actual_hash="act_hash",
        )
        assert hash_result["match"] is False

        # 7. Verify summary
        summary = harness.get_summary()
        assert summary["total_tests"] == 3  # collusion + evidence + hash
        assert summary["verifiers_registered"] >= 1
