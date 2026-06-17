"""
Tests for conformance_badge_model module.
"""

import copy
import threading
import time
from datetime import datetime, timezone

import pytest

from agent_environment_lab.ai_native.conformance_badge_model import (
    BadgeStatus,
    EntityType,
    BadgeLevel,
    ConformanceBadge,
    ConformanceBadgeStore,
    InvalidBadgeStateTransitionError,
    BadgeNotFoundError,
    BadgePolicyDeniedError,
    InvalidBadgeInputError,
)
from agent_environment_lab.ai_native.reference_adapter_interface import (
    PolicyInput,
    PolicyRequiredError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_policy(capabilities=None, proofs=None, authorities=None, metadata=None):
    return PolicyInput(
        capabilities=tuple(capabilities or []),
        proofs=tuple(proofs or []),
        authorities=tuple(authorities or []),
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store():
    return ConformanceBadgeStore()


@pytest.fixture
def sample_policy():
    return _make_policy(capabilities=["issue_badge"])


@pytest.fixture
def denied_policy():
    return _make_policy(capabilities=["nothing"])


@pytest.fixture
def restricted_store():
    """A store that requires a specific capability to grant/revoke/expire."""
    def validator(action, entity_ref, entity_type, level, policy):
        if action in ("grant", "revoke", "expire", "deny"):
            # Only allow if policy has capability "admin"
            return "admin" in policy.capabilities
        return True

    return ConformanceBadgeStore(policy_validator=validator)


# ---------------------------------------------------------------------------
# Request and grant badge (success)
# ---------------------------------------------------------------------------


class TestRequestAndGrant:

    def test_request_creates_badge_in_requested_state(self, store):
        badge = store.request_badge(
            entity_ref="ai://agent/test-agent",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        assert badge.badge_id
        assert badge.status == BadgeStatus.REQUESTED
        assert badge.entity_ref == "ai://agent/test-agent"

        # Retrieval
        fetched = store.get_badge(badge.badge_id)
        assert fetched is not None
        assert fetched.status == BadgeStatus.REQUESTED

    def test_grant_transitions_to_active(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://instrument/test-inst",
            entity_type=EntityType.INSTRUMENT,
            level=BadgeLevel.FULL,
        )
        store.grant_badge(badge.badge_id, sample_policy)

        updated = store.require_badge(badge.badge_id)
        assert updated.status == BadgeStatus.ACTIVE
        assert updated.granted_at  # non-empty

    def test_grant_requires_policy(self, store):
        badge = store.request_badge(
            entity_ref="ai://agent/x",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        with pytest.raises(PolicyRequiredError):
            store.grant_badge(badge.badge_id, None)

    def test_deny_transitions_to_denied(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://mesh/m1",
            entity_type=EntityType.MESH,
            level=BadgeLevel.EXTENDED,
        )
        store.deny_badge(badge.badge_id, sample_policy, reason="Not eligible")
        updated = store.require_badge(badge.badge_id)
        assert updated.status == BadgeStatus.DENIED
        assert updated.metadata.get("denial_reason") == "Not eligible"

    def test_deny_requires_policy(self, store):
        badge = store.request_badge(
            entity_ref="ai://agent/x",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        with pytest.raises(PolicyRequiredError):
            store.deny_badge(badge.badge_id, None)


# ---------------------------------------------------------------------------
# State transitions (invalid)
# ---------------------------------------------------------------------------


class TestInvalidTransitions:

    def test_cannot_grant_non_requested(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://verifier/v1",
            entity_type=EntityType.VERIFIER,
            level=BadgeLevel.CORE,
        )
        store.grant_badge(badge.badge_id, sample_policy)
        # Now active, try granting again
        with pytest.raises(InvalidBadgeStateTransitionError):
            store.grant_badge(badge.badge_id, sample_policy)

    def test_cannot_revoke_non_active(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://store/s1",
            entity_type=EntityType.STORE,
            level=BadgeLevel.CORE,
        )
        # REQUESTED -> revoke should fail
        with pytest.raises(InvalidBadgeStateTransitionError):
            store.revoke_badge(badge.badge_id, sample_policy)

    def test_cannot_expire_non_active(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://memory/m1",
            entity_type=EntityType.MEMORY,
            level=BadgeLevel.CORE,
        )
        with pytest.raises(InvalidBadgeStateTransitionError):
            store.expire_badge(badge.badge_id, sample_policy)

    def test_cannot_deny_after_active(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://market/m1",
            entity_type=EntityType.MARKET,
            level=BadgeLevel.FULL,
        )
        store.grant_badge(badge.badge_id, sample_policy)
        with pytest.raises(InvalidBadgeStateTransitionError):
            store.deny_badge(badge.badge_id, sample_policy)

    def test_cannot_grant_after_denied(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        store.deny_badge(badge.badge_id, sample_policy)
        with pytest.raises(InvalidBadgeStateTransitionError):
            store.grant_badge(badge.badge_id, sample_policy)


# ---------------------------------------------------------------------------
# Revoke and expire
# ---------------------------------------------------------------------------


class TestRevokeAndExpire:

    def test_revoke_active_sets_revoked(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        store.grant_badge(badge.badge_id, sample_policy)
        store.revoke_badge(badge.badge_id, sample_policy, reason="mistake")
        updated = store.require_badge(badge.badge_id)
        assert updated.status == BadgeStatus.REVOKED
        assert updated.metadata.get("revocation_reason") == "mistake"
        assert updated.revoked_at

    def test_expire_active_sets_expired(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://instrument/i",
            entity_type=EntityType.INSTRUMENT,
            level=BadgeLevel.CORE,
        )
        store.grant_badge(badge.badge_id, sample_policy)
        store.expire_badge(badge.badge_id, sample_policy)
        updated = store.require_badge(badge.badge_id)
        assert updated.status == BadgeStatus.EXPIRED
        assert updated.expired_at

    def test_revoked_cannot_be_revoked_again(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        store.grant_badge(badge.badge_id, sample_policy)
        store.revoke_badge(badge.badge_id, sample_policy)
        with pytest.raises(InvalidBadgeStateTransitionError):
            store.revoke_badge(badge.badge_id, sample_policy)


# ---------------------------------------------------------------------------
# Policy enforcement
# ---------------------------------------------------------------------------


class TestPolicyEnforcement:

    def test_restricted_store_grants_with_admin_cap(self, restricted_store):
        badge = restricted_store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        policy = _make_policy(capabilities=["admin"])
        restricted_store.grant_badge(badge.badge_id, policy)
        assert restricted_store.require_badge(badge.badge_id).status == BadgeStatus.ACTIVE

    def test_restricted_store_denies_without_admin_cap(self, restricted_store):
        badge = restricted_store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        policy = _make_policy(capabilities=["regular"])
        with pytest.raises(BadgePolicyDeniedError):
            restricted_store.grant_badge(badge.badge_id, policy)

    def test_restricted_store_revoke_needs_admin(self, restricted_store):
        badge = restricted_store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        admin_policy = _make_policy(capabilities=["admin"])
        restricted_store.grant_badge(badge.badge_id, admin_policy)
        # Try to revoke with non-admin policy
        with pytest.raises(BadgePolicyDeniedError):
            restricted_store.revoke_badge(badge.badge_id, _make_policy(capabilities=["regular"]))

    def test_restricted_store_deny_needs_admin(self, restricted_store):
        badge = restricted_store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        with pytest.raises(BadgePolicyDeniedError):
            restricted_store.deny_badge(badge.badge_id, _make_policy(capabilities=["regular"]))

    def test_restricted_store_expire_needs_admin(self, restricted_store):
        badge = restricted_store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        admin_policy = _make_policy(capabilities=["admin"])
        restricted_store.grant_badge(badge.badge_id, admin_policy)
        with pytest.raises(BadgePolicyDeniedError):
            restricted_store.expire_badge(badge.badge_id, _make_policy(capabilities=["regular"]))


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:

    def test_badge_roundtrip(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://store/s1",
            entity_type=EntityType.STORE,
            level=BadgeLevel.EXTENDED,
            proof_refs=("ai://proof/p1", "ai://proof/p2"),
            authority_ref="ai://principal/admin",
            expires_at="2025-12-31T23:59:59Z",
            metadata={"pid": 123},
        )
        store.grant_badge(badge.badge_id, sample_policy)
        badge = store.require_badge(badge.badge_id)

        data = badge.to_dict()
        restored = ConformanceBadge.from_dict(data)

        assert restored.badge_id == badge.badge_id
        assert restored.entity_ref == "ai://store/s1"
        assert restored.entity_type == EntityType.STORE
        assert restored.level == BadgeLevel.EXTENDED
        assert restored.status == BadgeStatus.ACTIVE
        assert restored.proof_refs == ("ai://proof/p1", "ai://proof/p2")
        assert restored.authority_ref == "ai://principal/admin"
        assert restored.expires_at == "2025-12-31T23:59:59Z"
        assert restored.metadata == {"pid": 123}
        assert restored.granted_at  # non-empty

    def test_from_dict_defaults(self):
        data = {
            "badge_id": "badge-123",
            "entity_ref": "ai://agent/test",
            "entity_type": "agent",
            "level": "core",
            # status omitted
        }
        badge = ConformanceBadge.from_dict(data)
        assert badge.status == BadgeStatus.REQUESTED
        assert badge.proof_refs == ()
        assert badge.authority_ref == ""


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:

    def test_request_with_empty_entity_ref_raises(self, store):
        with pytest.raises(InvalidBadgeInputError):
            store.request_badge(entity_ref="", entity_type=EntityType.AGENT, level=BadgeLevel.CORE)

    def test_request_with_duplicate_badge_id_raises(self, store):
        store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
            badge_id="dup",
        )
        with pytest.raises(InvalidBadgeInputError, match="already exists"):
            store.request_badge(
                entity_ref="ai://agent/b",
                entity_type=EntityType.AGENT,
                level=BadgeLevel.CORE,
                badge_id="dup",
            )

    def test_list_badges_filters(self, store, sample_policy):
        b1 = store.request_badge("ai://agent/a1", EntityType.AGENT, BadgeLevel.CORE)
        b2 = store.request_badge("ai://instrument/i1", EntityType.INSTRUMENT, BadgeLevel.FULL)
        store.grant_badge(b2.badge_id, sample_policy)

        agents = store.list_badges(entity_type=EntityType.AGENT)
        assert len(agents) == 1
        assert agents[0].badge_id == b1.badge_id

        active = store.list_badges(status=BadgeStatus.ACTIVE)
        assert len(active) == 1
        assert active[0].badge_id == b2.badge_id

        core = store.list_badges(level=BadgeLevel.CORE)
        assert len(core) == 1

    def test_get_nonexistent_returns_none(self, store):
        assert store.get_badge("nonexistent") is None

    def test_require_nonexistent_raises(self, store):
        with pytest.raises(BadgeNotFoundError):
            store.require_badge("nonexistent")

    def test_badge_count(self, store):
        assert store.badge_count() == 0
        store.request_badge("ai://agent/a", EntityType.AGENT, BadgeLevel.CORE)
        assert store.badge_count() == 1

    def test_thread_safety_simple(self, store, sample_policy):
        """Concurrent access does not corrupt state."""
        badge = store.request_badge("ai://agent/t", EntityType.AGENT, BadgeLevel.CORE)

        def grant():
            store.grant_badge(badge.badge_id, sample_policy)

        threads = [threading.Thread(target=grant) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # After all attempts, the badge should be active and only one grant succeeded
        updated = store.require_badge(badge.badge_id)
        assert updated.status == BadgeStatus.ACTIVE

    def test_expires_at_optional(self, store, sample_policy):
        badge = store.request_badge(
            entity_ref="ai://agent/a",
            entity_type=EntityType.AGENT,
            level=BadgeLevel.CORE,
        )
        assert badge.expires_at is None
        # Grant fine
        store.grant_badge(badge.badge_id, sample_policy)
        assert store.require_badge(badge.badge_id).status == BadgeStatus.ACTIVE
