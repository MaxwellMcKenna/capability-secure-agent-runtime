"""
Tests for the proof object model (DS-091).
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    ScopeKind,
    Evidence,
    Witness,
    VerifierResult,
    Scope,
    ProofError,
    InvalidStateTransitionError,
    SerializationError,
    create_proof,
    aggregate_confidence,
    proofs_all_passed,
    proofs_any_failed,
    filter_proofs_by_scope,
    filter_proofs_by_state,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def basic_proof() -> Proof:
    proof = create_proof("All tests passed for commit")
    proof.add_evidence(Evidence(description="Test suite passed", data={"tests": 42, "passed": 42}))
    proof.add_witness(Witness(name="ci-bot", attestation="All green"))
    return proof


# ---------------------------------------------------------------------------
# Creation tests
# ---------------------------------------------------------------------------


class TestProofCreation:
    def test_create_proof_defaults(self) -> None:
        proof = Proof(claim="Test claim")
        assert proof.claim == "Test claim"
        assert proof.state == ProofState.PENDING.value
        assert proof.schema_version == "1.0.0"
        assert proof.proof_id != ""
        assert proof.created_at != ""
        assert proof.updated_at != ""

    def test_create_proof_with_evidence(self) -> None:
        proof = Proof(claim="Test")
        evidence = Evidence(description="Evidence 1", data={"key": "value"})
        proof.add_evidence(evidence)
        assert len(proof.evidence) == 1
        assert proof.evidence[0]["description"] == "Evidence 1"

    def test_create_proof_with_witness(self) -> None:
        proof = Proof(claim="Test")
        witness = Witness(name="Alice", attestation="I confirm")
        proof.add_witness(witness)
        assert len(proof.witnesses) == 1
        assert proof.witnesses[0]["name"] == "Alice"

    def test_create_proof_with_scope(self) -> None:
        proof = Proof(
            claim="Test",
            scope={"kind": ScopeKind.COMMIT.value, "resource_ref": "ai://commit/abc", "constraints": {}},
        )
        assert proof.scope is not None
        assert proof.scope["kind"] == ScopeKind.COMMIT.value

    def test_create_proof_with_metadata(self) -> None:
        proof = create_proof(
            "Test",
            metadata={"intent_id": "intent-001"},
        )
        assert proof.metadata["intent_id"] == "intent-001"


# ---------------------------------------------------------------------------
# State transition tests
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_pending_to_verifying(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        assert proof.state == ProofState.VERIFYING.value

    def test_verifying_to_passed(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.mark_passed()
        assert proof.state == ProofState.PASSED.value

    def test_verifying_to_failed(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.mark_failed()
        assert proof.state == ProofState.FAILED.value

    def test_pending_to_expired(self) -> None:
        proof = Proof(claim="Test")
        proof.mark_expired()
        assert proof.state == ProofState.EXPIRED.value

    def test_verifying_to_expired(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.mark_expired()
        assert proof.state == ProofState.EXPIRED.value

    def test_passed_to_revoked(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.mark_passed()
        proof.revoke()
        assert proof.state == ProofState.REVOKED.value

    def test_failed_to_revoked(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.mark_failed()
        proof.revoke()
        assert proof.state == ProofState.REVOKED.value

    def test_expired_to_revoked(self) -> None:
        proof = Proof(claim="Test")
        proof.mark_expired()
        proof.revoke()
        assert proof.state == ProofState.REVOKED.value

    def test_invalid_transition_pending_to_passed(self) -> None:
        proof = Proof(claim="Test")
        with pytest.raises(InvalidStateTransitionError):
            proof.mark_passed()

    def test_invalid_transition_pending_to_failed(self) -> None:
        proof = Proof(claim="Test")
        with pytest.raises(InvalidStateTransitionError):
            proof.mark_failed()

    def test_invalid_transition_revoked_to_anything(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.mark_passed()
        proof.revoke()
        with pytest.raises(InvalidStateTransitionError):
            proof.start_verification()
        with pytest.raises(InvalidStateTransitionError):
            proof.mark_passed()
        with pytest.raises(InvalidStateTransitionError):
            proof.mark_failed()
        with pytest.raises(InvalidStateTransitionError):
            proof.mark_expired()
        with pytest.raises(InvalidStateTransitionError):
            proof.revoke()


# ---------------------------------------------------------------------------
# Confidence tests
# ---------------------------------------------------------------------------


class TestConfidence:
    def test_initial_confidence_zero(self) -> None:
        proof = Proof(claim="Test")
        assert proof.confidence == 0.0

    def test_confidence_after_verifier_results(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.add_verifier_result(
            VerifierResult(verifier_id="v1", passed=True, confidence=0.9)
        )
        proof.add_verifier_result(
            VerifierResult(verifier_id="v2", passed=True, confidence=0.8)
        )
        assert proof.confidence == pytest.approx(0.85, rel=1e-3)

    def test_confidence_with_failed_verifier(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.add_verifier_result(
            VerifierResult(verifier_id="v1", passed=True, confidence=0.9)
        )
        proof.add_verifier_result(
            VerifierResult(verifier_id="v2", passed=False, confidence=0.0)
        )
        # Only passed verifiers contribute to average
        assert proof.confidence == pytest.approx(0.9, rel=1e-3)

    def test_confidence_after_mark_failed(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.add_verifier_result(
            VerifierResult(verifier_id="v1", passed=True, confidence=0.9)
        )
        proof.mark_failed()
        assert proof.confidence == 0.0

    def test_confidence_after_mark_passed(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.add_verifier_result(
            VerifierResult(verifier_id="v1", passed=True, confidence=0.9)
        )
        proof.mark_passed()
        assert proof.confidence == pytest.approx(0.9, rel=1e-3)


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestProofSerialization:
    def test_to_dict(self, basic_proof) -> None:
        d = basic_proof.to_dict()
        assert d["claim"] == "All tests passed for commit"
        assert d["state"] == ProofState.PENDING.value
        assert len(d["evidence"]) == 1
        assert len(d["witnesses"]) == 1
        assert d["schema_version"] == "1.0.0"

    def test_from_dict(self, basic_proof) -> None:
        d = basic_proof.to_dict()
        proof = Proof.from_dict(d)
        assert proof.proof_id == basic_proof.proof_id
        assert proof.claim == basic_proof.claim
        assert proof.state == basic_proof.state
        assert len(proof.evidence) == 1
        assert len(proof.witnesses) == 1
        assert proof.scope is not None
        assert proof.scope["kind"] == ScopeKind.COMMIT.value

    def test_to_json(self, basic_proof) -> None:
        json_str = basic_proof.to_json()
        data = json.loads(json_str)
        assert data["claim"] == "All tests passed for commit"
        assert data["state"] == ProofState.PENDING.value

    def test_from_json(self, basic_proof) -> None:
        json_str = basic_proof.to_json()
        proof = Proof.from_json(json_str)
        assert proof.proof_id == basic_proof.proof_id
        assert proof.claim == basic_proof.claim

    def test_from_json_invalid(self) -> None:
        with pytest.raises(SerializationError):
            Proof.from_json("not json")

    def test_from_dict_missing_fields(self) -> None:
        proof = Proof.from_dict({})
        assert proof.proof_id != ""
        assert proof.claim == ""
        assert proof.state == ProofState.PENDING.value

    def test_round_trip_with_state_transitions(self, basic_proof) -> None:
        basic_proof.start_verification()
        basic_proof.add_verifier_result(
            VerifierResult(verifier_id="ai://verifier/v1", passed=True, confidence=0.95)
        )
        basic_proof.mark_passed()
        d = basic_proof.to_dict()
        proof2 = Proof.from_dict(d)
        assert proof2.state == ProofState.PASSED.value
        assert proof2.confidence == pytest.approx(0.95, rel=1e-3)
        assert len(proof2.verifier_results) == 1


# ---------------------------------------------------------------------------
# Utility function tests
# ---------------------------------------------------------------------------


class TestUtilityFunctions:
    def test_aggregate_confidence_empty(self) -> None:
        assert aggregate_confidence([]) == 0.0

    def test_aggregate_confidence(self) -> None:
        p1 = create_proof("p1")
        p1.confidence = 0.8
        p2 = create_proof("p2")
        p2.confidence = 0.6
        assert aggregate_confidence([p1, p2]) == pytest.approx(0.7, rel=1e-3)

    def test_proofs_all_passed_true(self) -> None:
        p1 = create_proof("p1")
        p1.start_verification()
        p1.mark_passed()
        p2 = create_proof("p2")
        p2.start_verification()
        p2.mark_passed()
        assert proofs_all_passed([p1, p2]) is True

    def test_proofs_all_passed_false(self) -> None:
        p1 = create_proof("p1")
        p1.start_verification()
        p1.mark_passed()
        p2 = create_proof("p2")
        p2.start_verification()
        p2.mark_failed()
        assert proofs_all_passed([p1, p2]) is False

    def test_proofs_any_failed_true(self) -> None:
        p1 = create_proof("p1")
        p1.start_verification()
        p1.mark_passed()
        p2 = create_proof("p2")
        p2.start_verification()
        p2.mark_failed()
        assert proofs_any_failed([p1, p2]) is True

    def test_proofs_any_failed_false(self) -> None:
        p1 = create_proof("p1")
        p1.start_verification()
        p1.mark_passed()
        p2 = create_proof("p2")
        p2.start_verification()
        p2.mark_passed()
        assert proofs_any_failed([p1, p2]) is False

    def test_filter_proofs_by_scope(self) -> None:
        p1 = create_proof("p1", ScopeKind.COMMIT.value)
        p2 = create_proof("p2", ScopeKind.SETTLEMENT.value)
        p3 = create_proof("p3", ScopeKind.COMMIT.value)
        result = filter_proofs_by_scope([p1, p2, p3], ScopeKind.COMMIT.value)
        assert len(result) == 2
        assert result[0].claim == "p1"
        assert result[1].claim == "p3"

    def test_filter_proofs_by_state(self) -> None:
        p1 = create_proof("p1")
        p1.start_verification()
        p1.mark_passed()
        p2 = create_proof("p2")
        p2.start_verification()
        p2.mark_failed()
        p3 = create_proof("p3")
        result = filter_proofs_by_state([p1, p2, p3], ProofState.PASSED.value)
        assert len(result) == 1
        assert result[0].claim == "p1"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_proof_with_empty_claim(self) -> None:
        proof = Proof(claim="")
        assert proof.claim == ""
        assert proof.state == ProofState.PENDING.value

    def test_proof_with_no_evidence_or_witnesses(self) -> None:
        proof = Proof(claim="Minimal proof")
        assert len(proof.evidence) == 0
        assert len(proof.witnesses) == 0
        assert proof.confidence == 0.0

    def test_proof_with_very_long_claim(self) -> None:
        long_claim = "x" * 10000
        proof = Proof(claim=long_claim)
        assert len(proof.claim) == 10000

    def test_proof_with_many_verifier_results(self) -> None:
        proof = Proof(claim="Many verifiers")
        for i in range(100):
            proof.add_verifier_result(
                VerifierResult(
                    verifier_id=f"ai://verifier/v{i}",
                    passed=True,
                    confidence=0.5 + (i / 200),
                )
            )
        assert len(proof.verifier_results) == 100
        assert 0.0 <= proof.confidence <= 1.0

    def test_proof_revoke_from_expired(self) -> None:
        proof = Proof(claim="Test")
        proof.mark_expired()
        proof.revoke()
        assert proof.state == ProofState.REVOKED.value

    def test_proof_cannot_revoke_twice(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.mark_passed()
        proof.revoke()
        with pytest.raises(InvalidStateTransitionError):
            proof.revoke()

    def test_proof_cannot_mark_passed_after_failed(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.mark_failed()
        with pytest.raises(InvalidStateTransitionError):
            proof.mark_passed()

    def test_proof_cannot_mark_failed_after_passed(self) -> None:
        proof = Proof(claim="Test")
        proof.start_verification()
        proof.mark_passed()
        with pytest.raises(InvalidStateTransitionError):
            proof.mark_failed()

    def test_proof_serialization_with_special_characters(self) -> None:
        proof = Proof(claim="Test with special chars: \n\t\r")
        json_str = proof.to_json()
        proof2 = Proof.from_json(json_str)
        assert proof2.claim == "Test with special chars: \n\t\r"

    def test_proof_serialization_with_unicode(self) -> None:
        proof = Proof(claim="测试证明")
        json_str = proof.to_json()
        proof2 = Proof.from_json(json_str)
        assert proof2.claim == "测试证明"

    def test_proof_serialization_empty_evidence_witnesses(self) -> None:
        proof = Proof(claim="Empty")
        d = proof.to_dict()
        assert d["evidence"] == []
        assert d["witnesses"] == []
        proof2 = Proof.from_dict(d)
        assert len(proof2.evidence) == 0
        assert len(proof2.witnesses) == 0
