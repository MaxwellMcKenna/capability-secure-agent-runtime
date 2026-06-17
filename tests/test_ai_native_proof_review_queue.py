"""
Tests for the Proof Review Queue module.

Covers:
- Enqueueing proofs for review
- Approving, denying, escalating, and expiring review items
- State transition validation
- Error cases (already completed, not found, missing reason)
- Statistics
- Serialization round-trip
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.proof_model import Proof, ProofState, ScopeKind, create_proof
from agent_environment_lab.ai_native.proof_review_queue import (
    ProofReviewQueue,
    ReviewQueueItem,
    ReviewState,
    ReviewerKind,
    ReviewPriority,
    ReviewAction,
    ReviewQueueStats,
    InvalidReviewStateError,
    ReviewNotFoundError,
    ProofNotInQueueError,
    ReviewAlreadyCompletedError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def queue() -> ProofReviewQueue:
    """Create an in-memory ProofReviewQueue."""
    return ProofReviewQueue(db_path=":memory:")


@pytest.fixture
def sample_proof() -> Proof:
    """Create a sample proof for testing."""
    proof = create_proof(
        claim="All verifiers passed for commit abc123",
        scope_kind=ScopeKind.COMMIT.value,
        metadata={"commit_id": "abc123", "branch": "main"},
    )
    proof.start_verification()
    return proof


@pytest.fixture
def sample_proof_settlement() -> Proof:
    """Create a sample settlement proof."""
    proof = create_proof(
        claim="Settlement verified for contract def456",
        scope_kind=ScopeKind.SETTLEMENT.value,
        metadata={"contract_id": "def456"},
    )
    return proof


# ---------------------------------------------------------------------------
# Enqueue tests
# ---------------------------------------------------------------------------


class TestEnqueue:
    def test_enqueue_basic(self, queue: ProofReviewQueue, sample_proof: Proof) -> None:
        """Test basic enqueue of a proof."""
        item = queue.enqueue(sample_proof)
        assert item.proof_id == sample_proof.proof_id
        assert item.proof_claim == sample_proof.claim
        assert item.state == ReviewState.PENDING.value
        assert item.priority == ReviewPriority.NORMAL.value
        assert item.assigned_reviewer == ""
        assert item.reviewer_kind == ReviewerKind.AGENT.value
        assert item.scope_kind == ScopeKind.COMMIT.value
        assert len(item.actions) == 0

    def test_enqueue_with_priority_and_reviewer(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test enqueue with custom priority and reviewer."""
        item = queue.enqueue(
            sample_proof,
            priority=ReviewPriority.CRITICAL.value,
            assigned_reviewer="human-001",
            reviewer_kind=ReviewerKind.HUMAN.value,
            metadata={"urgent": True},
        )
        assert item.priority == ReviewPriority.CRITICAL.value
        assert item.assigned_reviewer == "human-001"
        assert item.reviewer_kind == ReviewerKind.HUMAN.value
        assert item.metadata == {"urgent": True}

    def test_enqueue_duplicate_proof(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test that enqueueing the same proof twice raises ValueError."""
        queue.enqueue(sample_proof)
        with pytest.raises(ValueError, match="already in the review queue"):
            queue.enqueue(sample_proof)

    def test_enqueue_settlement_scope(
        self, queue: ProofReviewQueue, sample_proof_settlement: Proof
    ) -> None:
        """Test enqueue with settlement scope."""
        item = queue.enqueue(sample_proof_settlement)
        assert item.scope_kind == ScopeKind.SETTLEMENT.value
        assert item.proof_claim == sample_proof_settlement.claim


# ---------------------------------------------------------------------------
# Retrieve tests
# ---------------------------------------------------------------------------


class TestRetrieve:
    def test_get_by_id(self, queue: ProofReviewQueue, sample_proof: Proof) -> None:
        """Test retrieving a review item by ID."""
        item = queue.enqueue(sample_proof)
        retrieved = queue.get(item.item_id)
        assert retrieved is not None
        assert retrieved.item_id == item.item_id
        assert retrieved.proof_id == sample_proof.proof_id

    def test_get_by_proof_id(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test retrieving a review item by proof ID."""
        item = queue.enqueue(sample_proof)
        retrieved = queue.get_by_proof_id(sample_proof.proof_id)
        assert retrieved is not None
        assert retrieved.item_id == item.item_id

    def test_get_not_found(self, queue: ProofReviewQueue) -> None:
        """Test retrieving a non-existent item returns None."""
        assert queue.get("nonexistent") is None
        assert queue.get_by_proof_id("nonexistent") is None

    def test_require_found(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test require() returns the item when found."""
        item = queue.enqueue(sample_proof)
        retrieved = queue.require(item.item_id)
        assert retrieved.item_id == item.item_id

    def test_require_not_found(self, queue: ProofReviewQueue) -> None:
        """Test require() raises ReviewNotFoundError when not found."""
        with pytest.raises(ReviewNotFoundError):
            queue.require("nonexistent")

    def test_require_by_proof_id_found(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test require_by_proof_id() returns the item when found."""
        queue.enqueue(sample_proof)
        retrieved = queue.require_by_proof_id(sample_proof.proof_id)
        assert retrieved.proof_id == sample_proof.proof_id

    def test_require_by_proof_id_not_found(self, queue: ProofReviewQueue) -> None:
        """Test require_by_proof_id() raises ProofNotInQueueError when not found."""
        with pytest.raises(ProofNotInQueueError):
            queue.require_by_proof_id("nonexistent")


# ---------------------------------------------------------------------------
# List / Query tests
# ---------------------------------------------------------------------------


class TestList:
    def test_list_all(self, queue: ProofReviewQueue, sample_proof: Proof) -> None:
        """Test listing all items."""
        queue.enqueue(sample_proof)
        items = queue.list()
        assert len(items) == 1

    def test_list_filter_by_state(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test filtering by state."""
        queue.enqueue(sample_proof)
        pending = queue.list(state=ReviewState.PENDING.value)
        assert len(pending) == 1
        approved = queue.list(state=ReviewState.APPROVED.value)
        assert len(approved) == 0

    def test_list_filter_by_scope(
        self, queue: ProofReviewQueue, sample_proof: Proof, sample_proof_settlement: Proof
    ) -> None:
        """Test filtering by scope kind."""
        queue.enqueue(sample_proof)
        queue.enqueue(sample_proof_settlement)
        commit_items = queue.list(scope_kind=ScopeKind.COMMIT.value)
        assert len(commit_items) == 1
        settlement_items = queue.list(scope_kind=ScopeKind.SETTLEMENT.value)
        assert len(settlement_items) == 1

    def test_list_pending(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test list_pending returns only pending items."""
        queue.enqueue(sample_proof)
        pending = queue.list_pending()
        assert len(pending) == 1

    def test_list_pending_after_approve(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test list_pending excludes approved items."""
        item = queue.enqueue(sample_proof)
        queue.approve(item.item_id, "reviewer-001", "Looks good")
        pending = queue.list_pending()
        assert len(pending) == 0


# ---------------------------------------------------------------------------
# State transition tests
# ---------------------------------------------------------------------------


class TestApprove:
    def test_approve_basic(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test basic approval."""
        item = queue.enqueue(sample_proof)
        updated = queue.approve(item.item_id, "human-001", "All checks passed", reviewer_kind=ReviewerKind.HUMAN.value)
        assert updated.state == ReviewState.APPROVED.value
        assert len(updated.actions) == 1
        action = updated.actions[0]
        assert action["decision"] == "approved"
        assert action["reviewer_id"] == "human-001"
        assert action["reason"] == "All checks passed"
        assert action["reviewer_kind"] == ReviewerKind.HUMAN.value

    def test_approve_already_approved(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test approving an already approved item raises error."""
        item = queue.enqueue(sample_proof)
        queue.approve(item.item_id, "reviewer-001", "OK")
        with pytest.raises(ReviewAlreadyCompletedError):
            queue.approve(item.item_id, "reviewer-002", "Also OK")

    def test_approve_denied_item(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test approving a denied item raises error."""
        item = queue.enqueue(sample_proof)
        queue.deny(item.item_id, "reviewer-001", "Failed checks")
        with pytest.raises(ReviewAlreadyCompletedError):
            queue.approve(item.item_id, "reviewer-002", "Actually OK")


class TestDeny:
    def test_deny_basic(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test basic denial."""
        item = queue.enqueue(sample_proof)
        updated = queue.deny(item.item_id, "agent-001", "Verifier failed: unit_tests", evidence={"failed_verifier": "unit_tests"})
        assert updated.state == ReviewState.DENIED.value
        assert len(updated.actions) == 1
        action = updated.actions[0]
        assert action["decision"] == "denied"
        assert action["reason"] == "Verifier failed: unit_tests"
        assert action["evidence"] == {"failed_verifier": "unit_tests"}

    def test_deny_missing_reason(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test denial without reason raises ValueError."""
        item = queue.enqueue(sample_proof)
        with pytest.raises(ValueError, match="Reason is required"):
            queue.deny(item.item_id, "agent-001", "")

    def test_deny_already_denied(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test denying an already denied item raises error."""
        item = queue.enqueue(sample_proof)
        queue.deny(item.item_id, "reviewer-001", "Failed")
        with pytest.raises(ReviewAlreadyCompletedError):
            queue.deny(item.item_id, "reviewer-002", "Also failed")


class TestEscalate:
    def test_escalate_basic(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test basic escalation."""
        item = queue.enqueue(sample_proof)
        updated = queue.escalate(item.item_id, "agent-001", "Requires human judgment")
        assert updated.state == ReviewState.ESCALATED.value
        assert len(updated.actions) == 1
        action = updated.actions[0]
        assert action["decision"] == "escalated"
        assert action["reason"] == "Requires human judgment"

    def test_escalate_missing_reason(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test escalation without reason raises ValueError."""
        item = queue.enqueue(sample_proof)
        with pytest.raises(ValueError, match="Reason is required"):
            queue.escalate(item.item_id, "agent-001", "")

    def test_escalate_then_approve(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test escalating then approving by a higher authority."""
        item = queue.enqueue(sample_proof)
        queue.escalate(item.item_id, "agent-001", "Needs human review")
        updated = queue.approve(item.item_id, "human-001", "Approved after review", reviewer_kind=ReviewerKind.HUMAN.value)
        assert updated.state == ReviewState.APPROVED.value
        assert len(updated.actions) == 2

    def test_escalate_then_deny(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test escalating then denying by a higher authority."""
        item = queue.enqueue(sample_proof)
        queue.escalate(item.item_id, "agent-001", "Needs human review")
        updated = queue.deny(item.item_id, "human-001", "Rejected after review")
        assert updated.state == ReviewState.DENIED.value
        assert len(updated.actions) == 2


class TestExpire:
    def test_expire_basic(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test basic expiration."""
        item = queue.enqueue(sample_proof)
        updated = queue.expire(item.item_id, "Review timeout after 24h")
        assert updated.state == ReviewState.EXPIRED.value
        assert len(updated.actions) == 1
        action = updated.actions[0]
        assert action["decision"] == "expired"
        assert action["reviewer_id"] == "system"
        assert action["reviewer_kind"] == ReviewerKind.AUTOMATIC.value

    def test_expire_default_reason(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test expiration with default reason."""
        item = queue.enqueue(sample_proof)
        updated = queue.expire(item.item_id)
        assert updated.state == ReviewState.EXPIRED.value
        assert updated.actions[0]["reason"] == "Review timeout"

    def test_expire_approved_item(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test expiring an approved item raises error."""
        item = queue.enqueue(sample_proof)
        queue.approve(item.item_id, "reviewer-001", "OK")
        with pytest.raises(ReviewAlreadyCompletedError):
            queue.expire(item.item_id)


# ---------------------------------------------------------------------------
# Assign tests
# ---------------------------------------------------------------------------


class TestAssign:
    def test_assign_reviewer(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test assigning a reviewer."""
        item = queue.enqueue(sample_proof)
        updated = queue.assign(item.item_id, "human-002", reviewer_kind=ReviewerKind.HUMAN.value)
        assert updated.assigned_reviewer == "human-002"
        assert updated.reviewer_kind == ReviewerKind.HUMAN.value

    def test_assign_not_found(self, queue: ProofReviewQueue) -> None:
        """Test assigning to a non-existent item raises error."""
        with pytest.raises(ReviewNotFoundError):
            queue.assign("nonexistent", "reviewer-001")


# ---------------------------------------------------------------------------
# Remove tests
# ---------------------------------------------------------------------------


class TestRemove:
    def test_remove_by_id(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test removing an item by ID."""
        item = queue.enqueue(sample_proof)
        assert queue.remove(item.item_id) is True
        assert queue.get(item.item_id) is None

    def test_remove_by_proof_id(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test removing an item by proof ID."""
        queue.enqueue(sample_proof)
        assert queue.remove_by_proof_id(sample_proof.proof_id) is True
        assert queue.get_by_proof_id(sample_proof.proof_id) is None

    def test_remove_not_found(self, queue: ProofReviewQueue) -> None:
        """Test removing a non-existent item returns False."""
        assert queue.remove("nonexistent") is False
        assert queue.remove_by_proof_id("nonexistent") is False


# ---------------------------------------------------------------------------
# Statistics tests
# ---------------------------------------------------------------------------


class TestStats:
    def test_stats_empty(self, queue: ProofReviewQueue) -> None:
        """Test stats on empty queue."""
        stats = queue.stats()
        assert stats.total == 0
        assert stats.pending == 0
        assert stats.approved == 0
        assert stats.denied == 0
        assert stats.escalated == 0
        assert stats.expired == 0

    def test_stats_with_items(
        self, queue: ProofReviewQueue, sample_proof: Proof, sample_proof_settlement: Proof
    ) -> None:
        """Test stats with multiple items in various states."""
        item1 = queue.enqueue(sample_proof, priority=ReviewPriority.HIGH.value)
        item2 = queue.enqueue(sample_proof_settlement, priority=ReviewPriority.NORMAL.value)

        queue.approve(item1.item_id, "reviewer-001", "OK")
        queue.deny(item2.item_id, "reviewer-002", "Failed")

        stats = queue.stats()
        assert stats.total == 2
        assert stats.pending == 0
        assert stats.approved == 1
        assert stats.denied == 1
        assert stats.escalated == 0
        assert stats.expired == 0

    def test_stats_by_priority(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test stats by priority."""
        queue.enqueue(sample_proof, priority=ReviewPriority.CRITICAL.value)
        stats = queue.stats()
        assert stats.by_priority.get(str(ReviewPriority.CRITICAL.value)) == 1

    def test_stats_by_scope(
        self, queue: ProofReviewQueue, sample_proof: Proof, sample_proof_settlement: Proof
    ) -> None:
        """Test stats by scope."""
        queue.enqueue(sample_proof)
        queue.enqueue(sample_proof_settlement)
        stats = queue.stats()
        assert stats.by_scope.get(ScopeKind.COMMIT.value) == 1
        assert stats.by_scope.get(ScopeKind.SETTLEMENT.value) == 1


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_item_to_dict_round_trip(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test converting item to dict and back."""
        item = queue.enqueue(sample_proof)
        d = queue.item_to_dict(item)
        assert d["proof_id"] == sample_proof.proof_id
        assert d["state"] == ReviewState.PENDING.value

        restored = queue.item_from_dict(d)
        assert restored.proof_id == sample_proof.proof_id
        assert restored.state == ReviewState.PENDING.value
        assert restored.item_id == item.item_id

    def test_item_to_dict_with_actions(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test serialization with actions."""
        item = queue.enqueue(sample_proof)
        queue.approve(item.item_id, "reviewer-001", "Approved")
        updated = queue.get(item.item_id)
        assert updated is not None
        d = queue.item_to_dict(updated)
        assert len(d["actions"]) == 1
        assert d["actions"][0]["decision"] == "approved"

        restored = queue.item_from_dict(d)
        assert len(restored.actions) == 1
        assert restored.actions[0]["decision"] == "approved"

    def test_item_from_dict_defaults(self, queue: ProofReviewQueue) -> None:
        """Test creating item from dict with missing fields uses defaults."""
        d: dict[str, Any] = {
            "proof_id": "proof-001",
            "proof_claim": "Test claim",
        }
        item = queue.item_from_dict(d)
        assert item.proof_id == "proof-001"
        assert item.state == ReviewState.PENDING.value
        assert item.priority == ReviewPriority.NORMAL.value
        assert item.scope_kind == ScopeKind.COMMIT.value
        assert item.item_id != ""


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_multiple_actions_recorded(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test that multiple actions are recorded in order."""
        item = queue.enqueue(sample_proof)
        queue.escalate(item.item_id, "agent-001", "Needs human review")
        queue.approve(item.item_id, "human-001", "Approved", reviewer_kind=ReviewerKind.HUMAN.value)

        updated = queue.get(item.item_id)
        assert updated is not None
        assert len(updated.actions) == 2
        assert updated.actions[0]["decision"] == "escalated"
        assert updated.actions[1]["decision"] == "approved"

    def test_deny_with_evidence(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test denial with evidence dict."""
        item = queue.enqueue(sample_proof)
        evidence = {"failed_verifier": "security_scan", "risk_score": 0.9}
        updated = queue.deny(item.item_id, "agent-001", "Security scan failed", evidence=evidence)
        assert updated.actions[0]["evidence"] == evidence

    def test_approve_with_metadata_preserved(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test that metadata is preserved through approval."""
        metadata = {"commit_id": "abc123", "risk_level": "high"}
        item = queue.enqueue(sample_proof, metadata=metadata)
        updated = queue.approve(item.item_id, "reviewer-001", "OK")
        assert updated.metadata == metadata

    def test_persistence(
        self, sample_proof: Proof
    ) -> None:
        """Test that items persist across queue instances with file-based DB."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            q1 = ProofReviewQueue(db_path=db_path)
            item = q1.enqueue(sample_proof)
            q1.close()

            q2 = ProofReviewQueue(db_path=db_path)
            retrieved = q2.get(item.item_id)
            assert retrieved is not None
            assert retrieved.proof_id == sample_proof.proof_id
            assert retrieved.state == ReviewState.PENDING.value
            q2.close()
        finally:
            Path(db_path).unlink(missing_ok=True)

    def test_invalid_state_transition(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test that invalid state transitions raise error."""
        item = queue.enqueue(sample_proof)
        queue.expire(item.item_id, "Timeout")
        # Cannot approve an expired item
        with pytest.raises(InvalidReviewStateError):
            queue.approve(item.item_id, "reviewer-001", "Too late")

    def test_escalate_then_expire(
        self, queue: ProofReviewQueue, sample_proof: Proof
    ) -> None:
        """Test escalating then expiring is valid."""
        item = queue.enqueue(sample_proof)
        queue.escalate(item.item_id, "agent-001", "Needs human review")
        updated = queue.expire(item.item_id, "Human reviewer did not respond")
        assert updated.state == ReviewState.EXPIRED.value
        assert len(updated.actions) == 2
