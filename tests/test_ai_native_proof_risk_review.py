"""
Tests for the proof risk review module.

Covers:
- ProofRiskReview creation and state transitions
- Verifier confidence and risk assessment
- Rollback plan creation
- Serialization (to_dict, from_dict, to_json, from_json)
- Utility functions (create_review, compute_risk_level, default_rollback_plan, etc.)
- can_commit checks
- ProofRiskReviewStore CRUD and querying
- Edge cases: empty proofs, missing rollback plan, invalid transitions
"""

import json
import pytest
from datetime import datetime, timezone

from agent_environment_lab.ai_native.proof_risk_review import (
    ProofRiskReview,
    ProofRiskReviewStore,
    ReviewState,
    RiskLevel,
    VerifierConfidence,
    RiskAssessment,
    RollbackPlan,
    InvalidStateTransitionError,
    SerializationError,
    ReviewNotFoundError,
    create_review,
    compute_risk_level,
    default_rollback_plan,
    default_risk_assessment,
    review_summary,
    can_commit,
    SCHEMA_VERSION,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    Evidence,
    Witness,
    VerifierResult,
    ScopeKind,
    create_proof,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_proof() -> Proof:
    proof = create_proof(
        claim="All verifiers passed for commit",
        scope_kind=ScopeKind.COMMIT.value,
        metadata={"source": "test"},
    )
    proof.start_verification()
    proof.add_verifier_result(VerifierResult(
        verifier_id="verifier_1",
        passed=True,
        confidence=0.95,
        details={"check": "static_analysis"},
    ))
    proof.add_verifier_result(VerifierResult(
        verifier_id="verifier_2",
        passed=True,
        confidence=0.88,
        details={"check": "integration_test"},
    ))
    proof.mark_passed()
    return proof


@pytest.fixture
def sample_review(sample_proof: Proof) -> ProofRiskReview:
    review = create_review(
        intent_id="intent_001",
        claim="Review for commit of intent_001",
        proofs=[sample_proof],
        metadata={"source": "test"},
    )
    review.add_verifier_confidence(VerifierConfidence(
        verifier_id="verifier_1",
        verifier_name="Static Analysis",
        passed=True,
        confidence=0.95,
    ))
    review.add_verifier_confidence(VerifierConfidence(
        verifier_id="verifier_2",
        verifier_name="Integration Test",
        passed=True,
        confidence=0.88,
    ))
    review.set_risk_assessment(default_risk_assessment(
        fraud_risk=0.1,
        non_delivery_risk=0.2,
        privacy_risk=0.05,
        latency_risk=0.3,
        cost_risk=0.15,
    ))
    review.set_rollback_plan(default_rollback_plan(
        steps=["Revert database", "Restore files", "Notify users"],
        estimated_duration=120.0,
        requires_human=False,
    ))
    return review


# ---------------------------------------------------------------------------
# Test ProofRiskReview creation
# ---------------------------------------------------------------------------


class TestProofRiskReviewCreation:
    def test_create_review_defaults(self):
        review = ProofRiskReview()
        assert review.review_id != ""
        assert review.state == ReviewState.PENDING.value
        assert review.proofs == []
        assert review.verifier_confidences == []
        assert review.risk_assessment is None
        assert review.rollback_plan is None
        assert review.reviewer == ""
        assert review.review_notes == ""
        assert review.schema_version == SCHEMA_VERSION
        assert review.created_at != ""
        assert review.updated_at != ""

    def test_create_review_with_intent_and_claim(self):
        review = ProofRiskReview(intent_id="intent_001", claim="Test claim")
        assert review.intent_id == "intent_001"
        assert review.claim == "Test claim"

    def test_create_review_with_metadata(self):
        review = ProofRiskReview(metadata={"key": "value"})
        assert review.metadata == {"key": "value"}

    def test_create_review_via_utility(self, sample_proof):
        review = create_review(
            intent_id="intent_002",
            claim="Utility created review",
            proofs=[sample_proof],
            metadata={"source": "test"},
        )
        assert review.intent_id == "intent_002"
        assert review.claim == "Utility created review"
        assert len(review.proofs) == 1
        assert review.metadata == {"source": "test"}

    def test_create_review_without_proofs(self):
        review = create_review(intent_id="intent_003", claim="No proofs")
        assert len(review.proofs) == 0


# ---------------------------------------------------------------------------
# Test state transitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_pending_to_in_review(self):
        review = ProofRiskReview()
        review.start_review()
        assert review.state == ReviewState.IN_REVIEW.value

    def test_in_review_to_approved(self):
        review = ProofRiskReview(state=ReviewState.IN_REVIEW.value)
        review.approve(reviewer="alice", notes="Looks good")
        assert review.state == ReviewState.APPROVED.value
        assert review.reviewer == "alice"
        assert review.review_notes == "Looks good"

    def test_in_review_to_rejected(self):
        review = ProofRiskReview(state=ReviewState.IN_REVIEW.value)
        review.reject(reviewer="bob", notes="Failed checks")
        assert review.state == ReviewState.REJECTED.value
        assert review.reviewer == "bob"
        assert review.review_notes == "Failed checks"

    def test_pending_to_rejected(self):
        review = ProofRiskReview()
        review.reject(reviewer="carol", notes="Not needed")
        assert review.state == ReviewState.REJECTED.value

    def test_approved_to_rolled_back(self):
        review = ProofRiskReview(state=ReviewState.APPROVED.value)
        review.rollback(reviewer="dave", notes="Found issue post-approval")
        assert review.state == ReviewState.ROLLED_BACK.value

    def test_rejected_to_rolled_back(self):
        review = ProofRiskReview(state=ReviewState.REJECTED.value)
        review.rollback(reviewer="eve", notes="Cleanup")
        assert review.state == ReviewState.ROLLED_BACK.value

    def test_rejected_to_in_review(self):
        review = ProofRiskReview(state=ReviewState.REJECTED.value)
        review.start_review()
        assert review.state == ReviewState.IN_REVIEW.value

    def test_invalid_transition_from_pending_to_rolled_back(self):
        review = ProofRiskReview()
        with pytest.raises(InvalidStateTransitionError):
            review.rollback()

    def test_invalid_transition_from_approved_to_approved(self):
        review = ProofRiskReview(state=ReviewState.APPROVED.value)
        with pytest.raises(InvalidStateTransitionError):
            review.approve()

    def test_invalid_transition_from_rolled_back(self):
        review = ProofRiskReview(state=ReviewState.ROLLED_BACK.value)
        with pytest.raises(InvalidStateTransitionError):
            review.start_review()
        with pytest.raises(InvalidStateTransitionError):
            review.approve()
        with pytest.raises(InvalidStateTransitionError):
            review.reject()
        with pytest.raises(InvalidStateTransitionError):
            review.rollback()


# ---------------------------------------------------------------------------
# Test proof and verifier management
# ---------------------------------------------------------------------------


class TestProofAndVerifierManagement:
    def test_add_proof(self, sample_proof):
        review = ProofRiskReview()
        review.add_proof(sample_proof)
        assert len(review.proofs) == 1
        assert review.proofs[0]["claim"] == sample_proof.claim

    def test_add_multiple_proofs(self, sample_proof):
        review = ProofRiskReview()
        proof2 = create_proof(claim="Second proof")
        review.add_proof(sample_proof)
        review.add_proof(proof2)
        assert len(review.proofs) == 2

    def test_add_verifier_confidence(self):
        review = ProofRiskReview()
        vc = VerifierConfidence(
            verifier_id="v1",
            verifier_name="Test Verifier",
            passed=True,
            confidence=0.9,
        )
        review.add_verifier_confidence(vc)
        assert len(review.verifier_confidences) == 1
        assert review.verifier_confidences[0]["verifier_id"] == "v1"

    def test_aggregate_confidence_with_proofs(self, sample_proof):
        review = ProofRiskReview()
        review.add_proof(sample_proof)
        # sample_proof has two verifier results with confidence 0.95 and 0.88
        # aggregate_confidence averages passed verifier confidences: (0.95 + 0.88) / 2 = 0.915
        assert review.aggregate_confidence == pytest.approx(0.915, rel=1e-3)

    def test_aggregate_confidence_no_proofs(self):
        review = ProofRiskReview()
        assert review.aggregate_confidence == 0.0

    def test_all_proofs_passed(self, sample_proof):
        review = ProofRiskReview()
        review.add_proof(sample_proof)
        assert review.all_proofs_passed is True

    def test_all_proofs_passed_no_proofs(self):
        review = ProofRiskReview()
        assert review.all_proofs_passed is False

    def test_any_proof_failed(self, sample_proof):
        review = ProofRiskReview()
        review.add_proof(sample_proof)
        assert review.any_proof_failed is False

    def test_any_proof_failed_with_failed_proof(self):
        review = ProofRiskReview()
        failed_proof = create_proof(claim="Failed proof")
        failed_proof.start_verification()
        failed_proof.mark_failed()
        review.add_proof(failed_proof)
        assert review.any_proof_failed is True

    def test_average_verifier_confidence(self):
        review = ProofRiskReview()
        review.add_verifier_confidence(VerifierConfidence(
            verifier_id="v1", verifier_name="V1", passed=True, confidence=0.9,
        ))
        review.add_verifier_confidence(VerifierConfidence(
            verifier_id="v2", verifier_name="V2", passed=True, confidence=0.8,
        ))
        assert review.average_verifier_confidence == pytest.approx(0.85, rel=1e-3)

    def test_average_verifier_confidence_no_verifiers(self):
        review = ProofRiskReview()
        assert review.average_verifier_confidence == 0.0

    def test_all_verifiers_passed(self):
        review = ProofRiskReview()
        review.add_verifier_confidence(VerifierConfidence(
            verifier_id="v1", verifier_name="V1", passed=True, confidence=0.9,
        ))
        review.add_verifier_confidence(VerifierConfidence(
            verifier_id="v2", verifier_name="V2", passed=True, confidence=0.8,
        ))
        assert review.all_verifiers_passed is True

    def test_all_verifiers_passed_with_failure(self):
        review = ProofRiskReview()
        review.add_verifier_confidence(VerifierConfidence(
            verifier_id="v1", verifier_name="V1", passed=True, confidence=0.9,
        ))
        review.add_verifier_confidence(VerifierConfidence(
            verifier_id="v2", verifier_name="V2", passed=False, confidence=0.0,
        ))
        assert review.all_verifiers_passed is False

    def test_all_verifiers_passed_no_verifiers(self):
        review = ProofRiskReview()
        assert review.all_verifiers_passed is False


# ---------------------------------------------------------------------------
# Test risk assessment and rollback plan
# ---------------------------------------------------------------------------


class TestRiskAssessmentAndRollback:
    def test_set_risk_assessment(self):
        review = ProofRiskReview()
        ra = default_risk_assessment(
            fraud_risk=0.1,
            non_delivery_risk=0.2,
            privacy_risk=0.05,
            latency_risk=0.3,
            cost_risk=0.15,
        )
        review.set_risk_assessment(ra)
        assert review.risk_assessment is not None
        assert review.risk_assessment["overall_risk_level"] == "low"
        assert review.risk_assessment["overall_risk_score"] == pytest.approx(0.16, rel=1e-3)

    def test_set_rollback_plan(self):
        review = ProofRiskReview()
        rp = default_rollback_plan(
            steps=["Step 1", "Step 2"],
            estimated_duration=60.0,
            requires_human=True,
        )
        review.set_rollback_plan(rp)
        assert review.rollback_plan is not None
        assert len(review.rollback_plan["steps"]) == 2
        assert review.rollback_plan["estimated_duration_seconds"] == 60.0
        assert review.rollback_plan["requires_human_approval"] is True

    def test_default_rollback_plan_no_steps(self):
        rp = default_rollback_plan()
        assert len(rp.steps) == 3  # default steps
        assert rp.estimated_duration_seconds == 60.0
        assert rp.requires_human_approval is False
        assert len(rp.verification_steps) == 3

    def test_default_risk_assessment_high_risk(self):
        ra = default_risk_assessment(
            fraud_risk=0.9,
            non_delivery_risk=0.8,
            privacy_risk=0.7,
            latency_risk=0.6,
            cost_risk=0.5,
        )
        assert ra.overall_risk_level == "high"
        assert ra.overall_risk_score == pytest.approx(0.7, rel=1e-3)

    def test_default_risk_assessment_critical(self):
        ra = default_risk_assessment(
            fraud_risk=1.0,
            non_delivery_risk=1.0,
            privacy_risk=1.0,
            latency_risk=1.0,
            cost_risk=1.0,
        )
        assert ra.overall_risk_level == "critical"
        assert ra.overall_risk_score == 1.0


# ---------------------------------------------------------------------------
# Test compute_risk_level
# ---------------------------------------------------------------------------


class TestComputeRiskLevel:
    def test_low(self):
        assert compute_risk_level(0.0) == "low"
        assert compute_risk_level(0.24) == "low"

    def test_medium(self):
        assert compute_risk_level(0.25) == "medium"
        assert compute_risk_level(0.49) == "medium"

    def test_high(self):
        assert compute_risk_level(0.5) == "high"
        assert compute_risk_level(0.74) == "high"

    def test_critical(self):
        assert compute_risk_level(0.75) == "critical"
        assert compute_risk_level(1.0) == "critical"


# ---------------------------------------------------------------------------
# Test serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_dict(self, sample_review):
        d = sample_review.to_dict()
        assert d["review_id"] == sample_review.review_id
        assert d["intent_id"] == "intent_001"
        assert d["state"] == ReviewState.PENDING.value
        assert len(d["proofs"]) == 1
        assert len(d["verifier_confidences"]) == 2
        assert d["risk_assessment"] is not None
        assert d["rollback_plan"] is not None
        assert d["schema_version"] == SCHEMA_VERSION

    def test_from_dict(self, sample_review):
        d = sample_review.to_dict()
        restored = ProofRiskReview.from_dict(d)
        assert restored.review_id == sample_review.review_id
        assert restored.intent_id == sample_review.intent_id
        assert restored.claim == sample_review.claim
        assert restored.state == sample_review.state
        assert len(restored.proofs) == len(sample_review.proofs)
        assert len(restored.verifier_confidences) == len(sample_review.verifier_confidences)
        assert restored.risk_assessment is not None
        assert restored.rollback_plan is not None

    def test_from_dict_empty(self):
        restored = ProofRiskReview.from_dict({})
        assert restored.review_id == ""
        assert restored.state == ReviewState.PENDING.value
        assert restored.proofs == []
        assert restored.verifier_confidences == []
        assert restored.risk_assessment is None
        assert restored.rollback_plan is None

    def test_to_json(self, sample_review):
        json_str = sample_review.to_json()
        parsed = json.loads(json_str)
        assert parsed["review_id"] == sample_review.review_id
        assert parsed["intent_id"] == "intent_001"

    def test_from_json(self, sample_review):
        json_str = sample_review.to_json()
        restored = ProofRiskReview.from_json(json_str)
        assert restored.review_id == sample_review.review_id
        assert restored.intent_id == sample_review.intent_id

    def test_from_json_invalid(self):
        with pytest.raises(SerializationError):
            ProofRiskReview.from_json("not json")

    def test_round_trip(self, sample_review):
        json_str = sample_review.to_json()
        restored = ProofRiskReview.from_json(json_str)
        assert restored.to_dict() == sample_review.to_dict()


# ---------------------------------------------------------------------------
# Test review_summary
# ---------------------------------------------------------------------------


class TestReviewSummary:
    def test_summary_fields(self, sample_review):
        summary = review_summary(sample_review)
        assert summary["review_id"] == sample_review.review_id
        assert summary["intent_id"] == "intent_001"
        assert summary["state"] == ReviewState.PENDING.value
        assert summary["aggregate_confidence"] == pytest.approx(0.915, rel=1e-3)
        assert summary["all_proofs_passed"] is True
        assert summary["any_proof_failed"] is False
        assert summary["average_verifier_confidence"] == pytest.approx(0.915, rel=1e-3)
        assert summary["all_verifiers_passed"] is True
        assert summary["risk_level"] == "low"
        assert summary["risk_score"] == pytest.approx(0.16, rel=1e-3)
        assert summary["has_rollback_plan"] is True
        assert summary["rollback_steps"] == 3
        assert summary["rollback_requires_human"] is False

    def test_summary_no_risk_or_rollback(self):
        review = ProofRiskReview(intent_id="intent_001", claim="Test")
        summary = review_summary(review)
        assert summary["risk_level"] == "unknown"
        assert summary["risk_score"] == 0.0
        assert summary["has_rollback_plan"] is False
        assert summary["rollback_steps"] == 0


# ---------------------------------------------------------------------------
# Test can_commit
# ---------------------------------------------------------------------------


class TestCanCommit:
    def test_can_commit_approved(self, sample_review):
        sample_review.start_review()
        sample_review.approve()
        allowed, reason = can_commit(sample_review)
        assert allowed is True
        assert "passed" in reason

    def test_cannot_commit_pending(self, sample_review):
        allowed, reason = can_commit(sample_review)
        assert allowed is False
        assert "pending" in reason

    def test_cannot_commit_rejected(self, sample_review):
        sample_review.reject()
        allowed, reason = can_commit(sample_review)
        assert allowed is False
        assert "rejected" in reason

    def test_cannot_commit_no_proofs(self):
        review = ProofRiskReview(intent_id="intent_001", claim="Test")
        review.start_review()
        review.approve()
        allowed, reason = can_commit(review)
        assert allowed is False
        assert "proofs" in reason

    def test_cannot_commit_risk_too_high(self, sample_review):
        sample_review.start_review()
        sample_review.approve()
        # Set high risk
        ra = default_risk_assessment(
            fraud_risk=0.9,
            non_delivery_risk=0.9,
            privacy_risk=0.9,
            latency_risk=0.9,
            cost_risk=0.9,
        )
        sample_review.set_risk_assessment(ra)
        allowed, reason = can_commit(sample_review, max_risk_score=0.5)
        assert allowed is False
        assert "risk" in reason

    def test_cannot_commit_no_rollback_plan(self, sample_review):
        sample_review.start_review()
        sample_review.approve()
        sample_review.rollback_plan = None
        allowed, reason = can_commit(sample_review)
        assert allowed is False
        assert "rollback" in reason


# ---------------------------------------------------------------------------
# Test ProofRiskReviewStore
# ---------------------------------------------------------------------------


class TestProofRiskReviewStore:
    def test_save_and_get(self, sample_review):
        store = ProofRiskReviewStore()
        store.save(sample_review)
        retrieved = store.get(sample_review.review_id)
        assert retrieved is not None
        assert retrieved.review_id == sample_review.review_id

    def test_get_not_found(self):
        store = ProofRiskReviewStore()
        assert store.get("nonexistent") is None

    def test_require_found(self, sample_review):
        store = ProofRiskReviewStore()
        store.save(sample_review)
        retrieved = store.require(sample_review.review_id)
        assert retrieved is not None

    def test_require_not_found(self):
        store = ProofRiskReviewStore()
        with pytest.raises(ReviewNotFoundError):
            store.require("nonexistent")

    def test_delete(self, sample_review):
        store = ProofRiskReviewStore()
        store.save(sample_review)
        assert store.delete(sample_review.review_id) is True
        assert store.get(sample_review.review_id) is None

    def test_delete_not_found(self):
        store = ProofRiskReviewStore()
        assert store.delete("nonexistent") is False

    def test_list_all(self, sample_review):
        store = ProofRiskReviewStore()
        store.save(sample_review)
        review2 = ProofRiskReview(intent_id="intent_002", claim="Second")
        store.save(review2)
        all_reviews = store.all()
        assert len(all_reviews) == 2

    def test_list_filter_by_state(self, sample_review):
        store = ProofRiskReviewStore()
        sample_review.start_review()
        store.save(sample_review)
        review2 = ProofRiskReview(intent_id="intent_002", claim="Second")
        store.save(review2)
        pending = store.list(state=ReviewState.PENDING.value)
        assert len(pending) == 1
        assert pending[0].intent_id == "intent_002"

    def test_list_filter_by_intent_id(self, sample_review):
        store = ProofRiskReviewStore()
        store.save(sample_review)
        review2 = ProofRiskReview(intent_id="intent_002", claim="Second")
        store.save(review2)
        filtered = store.list(intent_id="intent_001")
        assert len(filtered) == 1
        assert filtered[0].intent_id == "intent_001"

    def test_list_filter_by_reviewer(self, sample_review):
        store = ProofRiskReviewStore()
        sample_review.start_review()
        sample_review.approve(reviewer="alice")
        store.save(sample_review)
        review2 = ProofRiskReview(intent_id="intent_002", claim="Second")
        review2.start_review()
        review2.approve(reviewer="bob")
        store.save(review2)
        filtered = store.list(reviewer="alice")
        assert len(filtered) == 1
        assert filtered[0].reviewer == "alice"

    def test_clear(self, sample_review):
        store = ProofRiskReviewStore()
        store.save(sample_review)
        store.clear()
        assert len(store.all()) == 0


# ---------------------------------------------------------------------------
# Test edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_proofs_aggregate_confidence(self):
        review = ProofRiskReview()
        assert review.aggregate_confidence == 0.0
        assert review.all_proofs_passed is False
        assert review.any_proof_failed is False

    def test_empty_verifier_confidences(self):
        review = ProofRiskReview()
        assert review.average_verifier_confidence == 0.0
        assert review.all_verifiers_passed is False

    def test_review_without_risk_assessment(self):
        review = ProofRiskReview(intent_id="intent_001", claim="Test")
        summary = review_summary(review)
        assert summary["risk_level"] == "unknown"
        assert summary["risk_score"] == 0.0

    def test_review_without_rollback_plan(self):
        review = ProofRiskReview(intent_id="intent_001", claim="Test")
        summary = review_summary(review)
        assert summary["has_rollback_plan"] is False
        assert summary["rollback_steps"] == 0

    def test_serialization_preserves_state_after_transition(self, sample_review):
        sample_review.start_review()
        sample_review.approve(reviewer="alice", notes="Approved")
        json_str = sample_review.to_json()
        restored = ProofRiskReview.from_json(json_str)
        assert restored.state == ReviewState.APPROVED.value
        assert restored.reviewer == "alice"
        assert restored.review_notes == "Approved"

    def test_multiple_verifier_confidences_average(self):
        review = ProofRiskReview()
        for i in range(5):
            review.add_verifier_confidence(VerifierConfidence(
                verifier_id=f"v{i}",
                verifier_name=f"Verifier {i}",
                passed=True,
                confidence=0.5 + i * 0.1,
            ))
        # Expected average: (0.5 + 0.6 + 0.7 + 0.8 + 0.9) / 5 = 0.7
        assert review.average_verifier_confidence == pytest.approx(0.7, rel=1e-3)

    def test_rollback_plan_with_verification_steps(self):
        rp = default_rollback_plan()
        assert len(rp.verification_steps) == 3
        assert "Verify state matches pre-change snapshot" in rp.verification_steps
        assert "Verify no orphaned resources" in rp.verification_steps
        assert "Verify all affected intents are notified" in rp.verification_steps
