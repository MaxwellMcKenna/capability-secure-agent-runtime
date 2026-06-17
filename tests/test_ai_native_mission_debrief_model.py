"""Tests for the mission debrief model."""

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.mission_debrief_model import (
    DebriefAuthorityDeniedError,
    DebriefNotFoundError,
    InvalidStatusTransitionError,
    MissionDebrief,
    DebriefService,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_wallet() -> CapabilityWallet:
    """Create an in-memory capability wallet."""
    return CapabilityWallet(":memory:")


def _issue_grant(wallet: CapabilityWallet, actions: list[str]) -> str:
    """Issue a grant with allowed actions and return the grant_id."""
    grant = wallet.issue(
        subject="test-user",
        allowed_actions=actions,
        ttl_seconds=3600,
    )
    return grant.grant_id


def _issue_expired_grant(wallet: CapabilityWallet) -> str:
    """Issue a grant that is already expired for authority denial tests."""
    grant = wallet.issue(
        subject="test-user",
        allowed_actions=["debrief:finalize"],
        ttl_seconds=-1,  # expire immediately
    )
    return grant.grant_id


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def wallet() -> CapabilityWallet:
    return _make_wallet()


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger(":memory:")


@pytest.fixture
def service(wallet, ledger) -> DebriefService:
    return DebriefService(wallet=wallet, ledger=ledger)


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------

class TestSuccess:
    def test_create_draft_and_finalize(self, service, wallet):
        gid = _issue_grant(wallet, ["debrief:create", "debrief:finalize"])
        debrief = service.create_draft(
            mission_id="mission-1",
            what_happened="Overall success",
            what_changed=["State A -> State B"],
            what_was_learned=["Learning 1"],
            what_failed=["Failure 1"],
            what_was_rolled_back=["Rollback 1"],
            what_remains=["Task 1"],
            grant_id=gid,
        )
        assert debrief.status == "draft"

        finalized = service.finalize(debrief.debrief_id, grant_id=gid)
        assert finalized.status == "final"
        assert finalized.debrief_id == debrief.debrief_id

    def test_create_draft_and_reject(self, service, wallet):
        gid = _issue_grant(wallet, ["debrief:create", "debrief:reject"])
        debrief = service.create_draft(
            mission_id="mission-1",
            what_happened="Testing rejection",
            grant_id=gid,
        )
        rejected = service.reject(
            debrief.debrief_id,
            grant_id=gid,
            reason="Not needed",
        )
        assert rejected.status == "rejected"
        assert rejected.metadata["rejection_reason"] == "Not needed"

    def test_list_by_mission(self, service, wallet):
        gid = _issue_grant(wallet, ["debrief:create"])
        d1 = service.create_draft(
            mission_id="mission-1",
            what_happened="Debrief 1",
            grant_id=gid,
        )
        d2 = service.create_draft(
            mission_id="mission-1",
            what_happened="Debrief 2",
            grant_id=gid,
        )
        # also create for another mission
        d3 = service.create_draft(
            mission_id="mission-2",
            what_happened="Other",
            grant_id=gid,
        )
        results = service.list_by_mission("mission-1")
        ids = [d.debrief_id for d in results]
        assert d2.debrief_id in ids
        assert d1.debrief_id in ids
        assert d3.debrief_id not in ids
        # newest first
        assert results[0].debrief_id == d2.debrief_id

    def test_serialization_roundtrip(self):
        original = MissionDebrief(
            debrief_id="db-1",
            mission_id="mission-1",
            what_happened="All good",
            what_changed=["changed"],
            what_was_learned=["learned"],
            what_failed=["failed"],
            what_was_rolled_back=["rollback"],
            what_remains=["remain"],
            status="draft",
        )
        data = original.to_dict()
        restored = MissionDebrief.from_dict(data)
        assert restored.debrief_id == original.debrief_id
        assert restored.what_happened == original.what_happened
        assert restored.what_changed == original.what_changed
        assert restored.status == original.status


# ---------------------------------------------------------------------------
# Denial / failure
# ---------------------------------------------------------------------------

class TestDenial:
    def test_finalize_without_required_action_fails(self, service, wallet):
        gid = _issue_grant(wallet, ["debrief:create"])  # no finalize
        d = service.create_draft(
            mission_id="mission-1",
            what_happened="test",
            grant_id=gid,
        )
        with pytest.raises(DebriefAuthorityDeniedError):
            service.finalize(d.debrief_id, grant_id=gid)

    def test_finalize_with_missing_grant_fails(self, service, wallet):
        gid = _issue_grant(wallet, ["debrief:create", "debrief:finalize"])
        d = service.create_draft(
            mission_id="mission-1",
            what_happened="test",
            grant_id=gid,
        )
        with pytest.raises(DebriefAuthorityDeniedError):
            service.finalize(d.debrief_id, grant_id="nonexistent")

    def test_finalize_with_expired_grant_fails(self, service, wallet):
        # create with valid grant
        create_gid = _issue_grant(wallet, ["debrief:create", "debrief:finalize"])
        d = service.create_draft(
            mission_id="mission-1",
            what_happened="test",
            grant_id=create_gid,
        )
        expired_gid = _issue_expired_grant(wallet)
        with pytest.raises(DebriefAuthorityDeniedError):
            service.finalize(d.debrief_id, grant_id=expired_gid)

    def test_finalize_already_final_raises_invalid_transition(self, service, wallet):
        gid = _issue_grant(wallet, ["debrief:create", "debrief:finalize"])
        d = service.create_draft(
            mission_id="mission-1",
            what_happened="test",
            grant_id=gid,
        )
        service.finalize(d.debrief_id, grant_id=gid)
        with pytest.raises(InvalidStatusTransitionError):
            service.finalize(d.debrief_id, grant_id=gid)

    def test_get_missing_debrief_raises(self, service):
        with pytest.raises(DebriefNotFoundError):
            service.require("nonexistent")


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_reject_then_finalize_fails(self, service, wallet):
        gid = _issue_grant(wallet, ["debrief:create", "debrief:reject", "debrief:finalize"])
        d = service.create_draft(
            mission_id="mission-1",
            what_happened="test",
            grant_id=gid,
        )
        service.reject(d.debrief_id, grant_id=gid)
        with pytest.raises(InvalidStatusTransitionError):
            service.finalize(d.debrief_id, grant_id=gid)

    def test_empty_fields_can_be_initialized(self, service, wallet):
        gid = _issue_grant(wallet, ["debrief:create"])
        d = service.create_draft(
            mission_id="mission-1",
            what_happened="Minimal",
            grant_id=gid,
        )
        assert d.what_changed == []
        assert d.what_was_learned == []
