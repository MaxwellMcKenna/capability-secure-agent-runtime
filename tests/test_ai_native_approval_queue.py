"""
Tests for the ApprovalQueue module.

Covers:
- Submission with consequence summaries and expiry
- Approve, deny, expire, revoke state transitions
- Invalid transitions raise errors
- Expired requests cannot be approved/denied
- Auto-expiry sweep
- Event history
- Stats
- Serialization of consequence summaries
"""

import json
import time
import uuid
from datetime import datetime, timezone

import pytest

from agent_environment_lab.ai_native.approval_queue import (
    ApprovalQueue,
    ApprovalRequest,
    ApprovalEvent,
    ConsequenceSummary,
    ApprovalNotFoundError,
    InvalidStatusTransitionError,
    ApprovalExpiredError,
    InvalidPriorityError,
    VALID_APPROVAL_STATUSES,
    VALID_APPROVAL_PRIORITIES,
    DEFAULT_EXPIRY_SECONDS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def queue() -> ApprovalQueue:
    """Create an in-memory ApprovalQueue for testing."""
    q = ApprovalQueue(db_path=":memory:")
    yield q
    q.close()


@pytest.fixture
def sample_consequence() -> ConsequenceSummary:
    return ConsequenceSummary(
        description="This will delete all files in /tmp",
        risk_level="high",
        affected_resources=["/tmp/*"],
        affected_agents=["agent-1"],
        cost_estimate=0.5,
        irreversibility="irreversible",
        details={"file_count": 100},
    )


@pytest.fixture
def sample_request(queue: ApprovalQueue, sample_consequence: ConsequenceSummary) -> ApprovalRequest:
    return queue.submit(
        title="Delete temp files",
        description="Delete all temporary files in /tmp to free space",
        requester="agent-1",
        intent_id="intent-123",
        action_type="command",
        target="/tmp/*",
        consequence_summary=sample_consequence,
        priority="high",
    )


# ---------------------------------------------------------------------------
# Submission tests
# ---------------------------------------------------------------------------


class TestSubmit:
    def test_submit_creates_pending_request(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        request = queue.submit(
            title="Test request",
            description="Test description",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
        )
        assert request.status == "pending"
        assert request.title == "Test request"
        assert request.requester == "agent-1"
        assert request.intent_id == "intent-123"
        assert request.action_type == "command"
        assert request.target == "/bin/rm"
        assert request.priority == "normal"
        assert request.expires_at is not None
        assert request.created_at > 0
        assert request.updated_at > 0

    def test_submit_sets_default_expiry(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
        )
        now = time.time()
        # Default expiry is now + 1 hour
        assert request.expires_at > now
        assert request.expires_at <= now + DEFAULT_EXPIRY_SECONDS + 1

    def test_submit_with_custom_expiry(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        future = time.time() + 7200
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
            expires_at=future,
        )
        assert request.expires_at == future

    def test_submit_with_priority(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
            priority="critical",
        )
        assert request.priority == "critical"

    def test_submit_invalid_priority(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        with pytest.raises(InvalidPriorityError):
            queue.submit(
                title="Test",
                description="Test",
                requester="agent-1",
                intent_id="intent-123",
                action_type="command",
                target="/bin/rm",
                consequence_summary=sample_consequence,
                priority="invalid",
            )

    def test_submit_empty_title(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        with pytest.raises(ValueError, match="title must be non-empty"):
            queue.submit(
                title="",
                description="Test",
                requester="agent-1",
                intent_id="intent-123",
                action_type="command",
                target="/bin/rm",
                consequence_summary=sample_consequence,
            )

    def test_submit_empty_requester(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        with pytest.raises(ValueError, match="requester must be non-empty"):
            queue.submit(
                title="Test",
                description="Test",
                requester="",
                intent_id="intent-123",
                action_type="command",
                target="/bin/rm",
                consequence_summary=sample_consequence,
            )

    def test_submit_empty_intent_id(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        with pytest.raises(ValueError, match="intent_id must be non-empty"):
            queue.submit(
                title="Test",
                description="Test",
                requester="agent-1",
                intent_id="",
                action_type="command",
                target="/bin/rm",
                consequence_summary=sample_consequence,
            )

    def test_submit_stores_consequence_summary(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
        )
        assert request.consequence_summary.description == sample_consequence.description
        assert request.consequence_summary.risk_level == sample_consequence.risk_level
        assert request.consequence_summary.affected_resources == sample_consequence.affected_resources
        assert request.consequence_summary.affected_agents == sample_consequence.affected_agents
        assert request.consequence_summary.cost_estimate == sample_consequence.cost_estimate
        assert request.consequence_summary.irreversibility == sample_consequence.irreversibility
        assert request.consequence_summary.details == sample_consequence.details

    def test_submit_with_metadata(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
            metadata={"source": "test", "version": 1},
        )
        assert request.metadata == {"source": "test", "version": 1}


# ---------------------------------------------------------------------------
# Get / require tests
# ---------------------------------------------------------------------------


class TestGet:
    def test_get_returns_request(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        retrieved = queue.get(sample_request.request_id)
        assert retrieved is not None
        assert retrieved.request_id == sample_request.request_id
        assert retrieved.title == sample_request.title

    def test_get_returns_none_for_missing(self, queue: ApprovalQueue):
        assert queue.get("nonexistent") is None

    def test_require_returns_request(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        retrieved = queue.require(sample_request.request_id)
        assert retrieved.request_id == sample_request.request_id

    def test_require_raises_for_missing(self, queue: ApprovalQueue):
        with pytest.raises(ApprovalNotFoundError):
            queue.require("nonexistent")


# ---------------------------------------------------------------------------
# List tests
# ---------------------------------------------------------------------------


class TestList:
    def test_list_all(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        r1 = queue.submit(title="A", description="", requester="agent-1", intent_id="i1", action_type="command", target="/a", consequence_summary=sample_consequence)
        r2 = queue.submit(title="B", description="", requester="agent-2", intent_id="i2", action_type="command", target="/b", consequence_summary=sample_consequence)
        all_reqs = queue.list()
        assert len(all_reqs) >= 2
        ids = {r.request_id for r in all_reqs}
        assert r1.request_id in ids
        assert r2.request_id in ids

    def test_list_by_status(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        r1 = queue.submit(title="A", description="", requester="agent-1", intent_id="i1", action_type="command", target="/a", consequence_summary=sample_consequence)
        r2 = queue.submit(title="B", description="", requester="agent-2", intent_id="i2", action_type="command", target="/b", consequence_summary=sample_consequence)
        queue.approve(r1.request_id, "approver-1")
        pending = queue.list(status="pending")
        approved = queue.list(status="approved")
        assert len(pending) >= 1
        assert len(approved) >= 1
        assert r2.request_id in {r.request_id for r in pending}
        assert r1.request_id in {r.request_id for r in approved}

    def test_list_by_requester(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        r1 = queue.submit(title="A", description="", requester="agent-1", intent_id="i1", action_type="command", target="/a", consequence_summary=sample_consequence)
        r2 = queue.submit(title="B", description="", requester="agent-2", intent_id="i2", action_type="command", target="/b", consequence_summary=sample_consequence)
        agent1_reqs = queue.list(requester="agent-1")
        assert len(agent1_reqs) == 1
        assert agent1_reqs[0].request_id == r1.request_id

    def test_list_by_intent(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        r1 = queue.submit(title="A", description="", requester="agent-1", intent_id="i1", action_type="command", target="/a", consequence_summary=sample_consequence)
        r2 = queue.submit(title="B", description="", requester="agent-2", intent_id="i2", action_type="command", target="/b", consequence_summary=sample_consequence)
        i1_reqs = queue.list(intent_id="i1")
        assert len(i1_reqs) == 1
        assert i1_reqs[0].request_id == r1.request_id

    def test_list_by_priority(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        r1 = queue.submit(title="A", description="", requester="agent-1", intent_id="i1", action_type="command", target="/a", consequence_summary=sample_consequence, priority="critical")
        r2 = queue.submit(title="B", description="", requester="agent-2", intent_id="i2", action_type="command", target="/b", consequence_summary=sample_consequence, priority="low")
        critical = queue.list(priority="critical")
        low = queue.list(priority="low")
        assert len(critical) == 1
        assert critical[0].request_id == r1.request_id
        assert len(low) == 1
        assert low[0].request_id == r2.request_id

    def test_list_pending(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        r1 = queue.submit(title="A", description="", requester="agent-1", intent_id="i1", action_type="command", target="/a", consequence_summary=sample_consequence)
        r2 = queue.submit(title="B", description="", requester="agent-2", intent_id="i2", action_type="command", target="/b", consequence_summary=sample_consequence)
        queue.approve(r1.request_id, "approver-1")
        pending = queue.list_pending()
        assert r2.request_id in {r.request_id for r in pending}
        assert r1.request_id not in {r.request_id for r in pending}


# ---------------------------------------------------------------------------
# State transition tests
# ---------------------------------------------------------------------------


class TestApprove:
    def test_approve_pending(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        result = queue.approve(sample_request.request_id, "approver-1", reason="Looks good")
        assert result.status == "approved"
        assert result.approved_by == "approver-1"
        assert result.reason == "Looks good"

    def test_approve_nonexistent(self, queue: ApprovalQueue):
        with pytest.raises(ApprovalNotFoundError):
            queue.approve("nonexistent", "approver-1")

    def test_approve_already_approved(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.approve(sample_request.request_id, "approver-1")
        with pytest.raises(InvalidStatusTransitionError):
            queue.approve(sample_request.request_id, "approver-2")

    def test_approve_denied(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.deny(sample_request.request_id, "denier-1")
        with pytest.raises(InvalidStatusTransitionError):
            queue.approve(sample_request.request_id, "approver-1")


class TestDeny:
    def test_deny_pending(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        result = queue.deny(sample_request.request_id, "denier-1", reason="Not authorized")
        assert result.status == "denied"
        assert result.denied_by == "denier-1"
        assert result.reason == "Not authorized"

    def test_deny_nonexistent(self, queue: ApprovalQueue):
        with pytest.raises(ApprovalNotFoundError):
            queue.deny("nonexistent", "denier-1")

    def test_deny_already_denied(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.deny(sample_request.request_id, "denier-1")
        with pytest.raises(InvalidStatusTransitionError):
            queue.deny(sample_request.request_id, "denier-2")


class TestExpire:
    def test_expire_pending(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        result = queue.expire(sample_request.request_id, reason="Timeout")
        assert result.status == "expired"
        assert result.reason == "Timeout"

    def test_expire_nonexistent(self, queue: ApprovalQueue):
        with pytest.raises(ApprovalNotFoundError):
            queue.expire("nonexistent")

    def test_expire_already_expired(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.expire(sample_request.request_id)
        with pytest.raises(InvalidStatusTransitionError):
            queue.expire(sample_request.request_id)


class TestRevoke:
    def test_revoke_approved(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.approve(sample_request.request_id, "approver-1")
        result = queue.revoke(sample_request.request_id, "revoker-1", reason="Mistake")
        assert result.status == "revoked"
        assert result.reason == "Mistake"

    def test_revoke_denied(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.deny(sample_request.request_id, "denier-1")
        result = queue.revoke(sample_request.request_id, "revoker-1")
        assert result.status == "revoked"

    def test_revoke_expired(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.expire(sample_request.request_id)
        result = queue.revoke(sample_request.request_id, "revoker-1")
        assert result.status == "revoked"

    def test_revoke_pending(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        result = queue.revoke(sample_request.request_id, "revoker-1")
        assert result.status == "revoked"

    def test_revoke_already_revoked(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.revoke(sample_request.request_id, "revoker-1")
        with pytest.raises(InvalidStatusTransitionError):
            queue.revoke(sample_request.request_id, "revoker-2")

    def test_revoke_nonexistent(self, queue: ApprovalQueue):
        with pytest.raises(ApprovalNotFoundError):
            queue.revoke("nonexistent", "revoker-1")


# ---------------------------------------------------------------------------
# Expiry tests
# ---------------------------------------------------------------------------


class TestExpiry:
    def test_expired_request_cannot_be_approved(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        # Create a request that expires immediately
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
            expires_at=time.time() - 1,  # already expired
        )
        with pytest.raises(ApprovalExpiredError):
            queue.approve(request.request_id, "approver-1")

    def test_expired_request_cannot_be_denied(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
            expires_at=time.time() - 1,
        )
        with pytest.raises(ApprovalExpiredError):
            queue.deny(request.request_id, "denier-1")

    def test_expired_request_can_be_revoked(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
            expires_at=time.time() - 1,
        )
        # Revoke should work on expired requests
        result = queue.revoke(request.request_id, "revoker-1")
        assert result.status == "revoked"

    def test_sweep_expired(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        # Create a request that expires immediately
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
            expires_at=time.time() - 1,
        )
        # Create a request that expires far in the future
        future_request = queue.submit(
            title="Future",
            description="Future",
            requester="agent-2",
            intent_id="intent-456",
            action_type="command",
            target="/bin/ls",
            consequence_summary=sample_consequence,
            expires_at=time.time() + 3600,
        )
        expired = queue.sweep_expired()
        assert len(expired) == 1
        assert expired[0].request_id == request.request_id

        # Verify the expired request is now expired
        retrieved = queue.get(request.request_id)
        assert retrieved is not None
        assert retrieved.status == "expired"

        # Future request should still be pending
        future_retrieved = queue.get(future_request.request_id)
        assert future_retrieved is not None
        assert future_retrieved.status == "pending"


# ---------------------------------------------------------------------------
# Event history tests
# ---------------------------------------------------------------------------


class TestEvents:
    def test_submit_creates_event(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
        )
        events = queue.events(request.request_id)
        assert len(events) == 1
        assert events[0].from_status == ""
        assert events[0].to_status == "pending"
        assert events[0].actor == "agent-1"
        assert events[0].reason == "submitted"

    def test_approve_creates_event(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.approve(sample_request.request_id, "approver-1", reason="OK")
        events = queue.events(sample_request.request_id)
        assert len(events) == 2
        assert events[1].from_status == "pending"
        assert events[1].to_status == "approved"
        assert events[1].actor == "approver-1"
        assert events[1].reason == "OK"

    def test_deny_creates_event(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.deny(sample_request.request_id, "denier-1", reason="No")
        events = queue.events(sample_request.request_id)
        assert len(events) == 2
        assert events[1].from_status == "pending"
        assert events[1].to_status == "denied"
        assert events[1].actor == "denier-1"
        assert events[1].reason == "No"

    def test_expire_creates_event(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.expire(sample_request.request_id, reason="Timeout")
        events = queue.events(sample_request.request_id)
        assert len(events) == 2
        assert events[1].from_status == "pending"
        assert events[1].to_status == "expired"
        assert events[1].actor == "system"
        assert events[1].reason == "Timeout"

    def test_revoke_creates_event(self, queue: ApprovalQueue, sample_request: ApprovalRequest):
        queue.revoke(sample_request.request_id, "revoker-1", reason="Mistake")
        events = queue.events(sample_request.request_id)
        assert len(events) == 2
        assert events[1].from_status == "pending"
        assert events[1].to_status == "revoked"
        assert events[1].actor == "revoker-1"
        assert events[1].reason == "Mistake"

    def test_all_events(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        r1 = queue.submit(title="A", description="", requester="agent-1", intent_id="i1", action_type="command", target="/a", consequence_summary=sample_consequence)
        r2 = queue.submit(title="B", description="", requester="agent-2", intent_id="i2", action_type="command", target="/b", consequence_summary=sample_consequence)
        queue.approve(r1.request_id, "approver-1")
        queue.deny(r2.request_id, "denier-1")
        all_events = queue.all_events()
        assert len(all_events) == 4  # 2 submit + 1 approve + 1 deny


# ---------------------------------------------------------------------------
# Stats tests
# ---------------------------------------------------------------------------


class TestStats:
    def test_stats_empty(self, queue: ApprovalQueue):
        stats = queue.stats()
        assert stats["total_requests"] == 0
        assert stats["total_events"] == 0
        assert stats["by_status"]["pending"] == 0

    def test_stats_with_requests(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        r1 = queue.submit(title="A", description="", requester="agent-1", intent_id="i1", action_type="command", target="/a", consequence_summary=sample_consequence)
        r2 = queue.submit(title="B", description="", requester="agent-2", intent_id="i2", action_type="command", target="/b", consequence_summary=sample_consequence)
        queue.approve(r1.request_id, "approver-1")
        queue.deny(r2.request_id, "denier-1")
        stats = queue.stats()
        assert stats["total_requests"] == 2
        assert stats["total_events"] == 4
        assert stats["by_status"]["pending"] == 0
        assert stats["by_status"]["approved"] == 1
        assert stats["by_status"]["denied"] == 1


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_concurrent_operations(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        """Test that multiple operations on the same request work correctly."""
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
        )
        # Approve then revoke
        queue.approve(request.request_id, "approver-1")
        queue.revoke(request.request_id, "revoker-1")
        retrieved = queue.get(request.request_id)
        assert retrieved is not None
        assert retrieved.status == "revoked"

    def test_deny_then_revoke(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        """Test deny then revoke."""
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
        )
        queue.deny(request.request_id, "denier-1")
        queue.revoke(request.request_id, "revoker-1")
        retrieved = queue.get(request.request_id)
        assert retrieved is not None
        assert retrieved.status == "revoked"

    def test_expire_then_revoke(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        """Test expire then revoke."""
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
        )
        queue.expire(request.request_id)
        queue.revoke(request.request_id, "revoker-1")
        retrieved = queue.get(request.request_id)
        assert retrieved is not None
        assert retrieved.status == "revoked"

    def test_multiple_requests_same_intent(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        """Test multiple approval requests for the same intent."""
        r1 = queue.submit(title="A", description="", requester="agent-1", intent_id="intent-123", action_type="command", target="/a", consequence_summary=sample_consequence)
        r2 = queue.submit(title="B", description="", requester="agent-2", intent_id="intent-123", action_type="command", target="/b", consequence_summary=sample_consequence)
        intent_reqs = queue.list(intent_id="intent-123")
        assert len(intent_reqs) == 2

    def test_consequence_summary_defaults(self):
        """Test that ConsequenceSummary has sensible defaults."""
        cs = ConsequenceSummary()
        assert cs.description == ""
        assert cs.risk_level == "unknown"
        assert cs.affected_resources == []
        assert cs.affected_agents == []
        assert cs.cost_estimate is None
        assert cs.irreversibility == "unknown"
        assert cs.details == {}

    def test_approval_request_defaults(self):
        """Test that ApprovalRequest has sensible defaults."""
        ar = ApprovalRequest(
            request_id="test-id",
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=ConsequenceSummary(),
        )
        assert ar.status == "pending"
        assert ar.priority == "normal"
        assert ar.expires_at is None
        assert ar.approved_by is None
        assert ar.denied_by is None
        assert ar.reason == ""
        assert ar.created_at == 0.0
        assert ar.updated_at == 0.0
        assert ar.metadata == {}

    def test_close_then_operations(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        """Test that operations after close raise an error."""
        queue.close()
        with pytest.raises(Exception):
            queue.submit(
                title="Test",
                description="Test",
                requester="agent-1",
                intent_id="intent-123",
                action_type="command",
                target="/bin/rm",
                consequence_summary=sample_consequence,
            )


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_consequence_summary_json_roundtrip(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        """Test that consequence summary survives JSON serialization via the database."""
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
        )
        retrieved = queue.get(request.request_id)
        assert retrieved is not None
        assert retrieved.consequence_summary.description == sample_consequence.description
        assert retrieved.consequence_summary.risk_level == sample_consequence.risk_level
        assert retrieved.consequence_summary.affected_resources == sample_consequence.affected_resources
        assert retrieved.consequence_summary.affected_agents == sample_consequence.affected_agents
        assert retrieved.consequence_summary.cost_estimate == sample_consequence.cost_estimate
        assert retrieved.consequence_summary.irreversibility == sample_consequence.irreversibility
        assert retrieved.consequence_summary.details == sample_consequence.details

    def test_metadata_json_roundtrip(self, queue: ApprovalQueue, sample_consequence: ConsequenceSummary):
        """Test that metadata survives JSON serialization via the database."""
        metadata = {"key1": "value1", "key2": 42, "key3": [1, 2, 3]}
        request = queue.submit(
            title="Test",
            description="Test",
            requester="agent-1",
            intent_id="intent-123",
            action_type="command",
            target="/bin/rm",
            consequence_summary=sample_consequence,
            metadata=metadata,
        )
        retrieved = queue.get(request.request_id)
        assert retrieved is not None
        assert retrieved.metadata == metadata
