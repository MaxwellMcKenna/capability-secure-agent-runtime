"""
Tests for the human preferences module.

Covers:
- Creating preferences with valid and invalid domains
- Retrieving preferences by ID
- State transitions (draft -> active -> reviewed -> superseded -> revoked)
- Invalid state transitions
- Adding and retrieving reviews
- Listing preferences with filters
- Policy evaluation against contexts
- Serialization round-trip
- Edge cases (empty name, unknown domain, etc.)
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.human_preferences import (
    HumanPreference,
    HumanPreferenceStore,
    PreferenceEvaluation,
    PreferencePriority,
    PreferenceReview,
    PreferenceState,
    PreferenceNotFoundError,
    UnknownPreferenceDomainError,
    UnknownPreferenceStateError,
    InvalidStateTransitionError,
    VALID_PREFERENCE_DOMAINS,
    VALID_PREFERENCE_STATES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def store(db_path: str) -> HumanPreferenceStore:
    """Create a HumanPreferenceStore with a temporary database."""
    s = HumanPreferenceStore(db_path)
    yield s
    s.close()


@pytest.fixture
def sample_preference(store: HumanPreferenceStore) -> HumanPreference:
    """Create a sample preference for testing."""
    return store.create(
        domain="command",
        name="deny_rm_rf",
        policy={"type": "deny_fields", "fields": ["rm", "rf"]},
        description="Deny dangerous rm -rf commands",
        priority=PreferencePriority.HIGH.value,
        created_by="test_user",
        metadata={"source": "test"},
    )


# ---------------------------------------------------------------------------
# Creation tests
# ---------------------------------------------------------------------------


class TestCreate:
    def test_create_basic(self, store: HumanPreferenceStore) -> None:
        pref = store.create(
            domain="command",
            name="test_pref",
            policy={"type": "allow"},
        )
        assert pref.preference_id
        assert pref.domain == "command"
        assert pref.name == "test_pref"
        assert pref.policy == {"type": "allow"}
        assert pref.state == PreferenceState.DRAFT.value
        assert pref.version == 1
        assert pref.created_at
        assert pref.updated_at

    def test_create_all_domains(self, store: HumanPreferenceStore) -> None:
        for domain in VALID_PREFERENCE_DOMAINS:
            pref = store.create(
                domain=domain,
                name=f"pref_{domain}",
                policy={"type": "allow"},
            )
            assert pref.domain == domain

    def test_create_with_explicit_id(self, store: HumanPreferenceStore) -> None:
        explicit_id = str(uuid.uuid4())
        pref = store.create(
            domain="general",
            name="explicit_id",
            policy={"type": "allow"},
            preference_id=explicit_id,
        )
        assert pref.preference_id == explicit_id

    def test_create_with_metadata(self, store: HumanPreferenceStore) -> None:
        pref = store.create(
            domain="market",
            name="with_meta",
            policy={"type": "deny"},
            metadata={"key": "value", "number": 42},
        )
        assert pref.metadata == {"key": "value", "number": 42}

    def test_create_empty_name_raises(self, store: HumanPreferenceStore) -> None:
        with pytest.raises(ValueError, match="must be non-empty"):
            store.create(domain="general", name="", policy={"type": "allow"})

    def test_create_invalid_domain_raises(self, store: HumanPreferenceStore) -> None:
        with pytest.raises(UnknownPreferenceDomainError):
            store.create(domain="invalid_domain", name="test", policy={"type": "allow"})


# ---------------------------------------------------------------------------
# Retrieval tests
# ---------------------------------------------------------------------------


class TestGet:
    def test_get_existing(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        retrieved = store.get(sample_preference.preference_id)
        assert retrieved is not None
        assert retrieved.preference_id == sample_preference.preference_id
        assert retrieved.name == sample_preference.name

    def test_get_nonexistent(self, store: HumanPreferenceStore) -> None:
        retrieved = store.get("nonexistent_id")
        assert retrieved is None

    def test_require_existing(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        retrieved = store.require(sample_preference.preference_id)
        assert retrieved.preference_id == sample_preference.preference_id

    def test_require_nonexistent_raises(self, store: HumanPreferenceStore) -> None:
        with pytest.raises(PreferenceNotFoundError):
            store.require("nonexistent_id")


# ---------------------------------------------------------------------------
# Update tests
# ---------------------------------------------------------------------------


class TestUpdate:
    def test_update_name(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        updated = store.update(sample_preference.preference_id, name="new_name")
        assert updated.name == "new_name"
        assert updated.version == sample_preference.version + 1

    def test_update_policy(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        new_policy = {"type": "deny", "reason": "updated"}
        updated = store.update(sample_preference.preference_id, policy=new_policy)
        assert updated.policy == new_policy
        assert updated.version == sample_preference.version + 1

    def test_update_priority(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        updated = store.update(sample_preference.preference_id, priority=PreferencePriority.CRITICAL.value)
        assert updated.priority == PreferencePriority.CRITICAL.value

    def test_update_metadata(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        updated = store.update(sample_preference.preference_id, metadata={"new": "meta"})
        assert updated.metadata == {"new": "meta"}

    def test_update_nonexistent_raises(self, store: HumanPreferenceStore) -> None:
        with pytest.raises(PreferenceNotFoundError):
            store.update("nonexistent", name="test")


# ---------------------------------------------------------------------------
# State transition tests
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_draft_to_active(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        activated = store.activate(sample_preference.preference_id)
        assert activated.state == PreferenceState.ACTIVE.value

    def test_active_to_reviewed(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        store.activate(sample_preference.preference_id)
        reviewed = store.mark_reviewed(sample_preference.preference_id)
        assert reviewed.state == PreferenceState.REVIEWED.value

    def test_active_to_superseded(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        store.activate(sample_preference.preference_id)
        # Create a superseding preference
        superseding = store.create(
            domain="command",
            name="superseding_pref",
            policy={"type": "allow"},
        )
        superseded = store.supersede(sample_preference.preference_id, superseding.preference_id)
        assert superseded.state == PreferenceState.SUPERSEDED.value
        assert superseded.superseded_by == superseding.preference_id

    def test_draft_to_revoked(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        revoked = store.revoke(sample_preference.preference_id)
        assert revoked.state == PreferenceState.REVOKED.value

    def test_invalid_transition_raises(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        # Cannot go from draft to reviewed directly
        with pytest.raises(InvalidStateTransitionError):
            store.mark_reviewed(sample_preference.preference_id)

    def test_revoked_is_terminal(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        store.revoke(sample_preference.preference_id)
        with pytest.raises(InvalidStateTransitionError):
            store.activate(sample_preference.preference_id)

    def test_superseded_to_revoked(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        store.activate(sample_preference.preference_id)
        superseding = store.create(domain="command", name="sup", policy={"type": "allow"})
        store.supersede(sample_preference.preference_id, superseding.preference_id)
        revoked = store.revoke(sample_preference.preference_id)
        assert revoked.state == PreferenceState.REVOKED.value


# ---------------------------------------------------------------------------
# Review tests
# ---------------------------------------------------------------------------


class TestReviews:
    def test_add_review(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        review = store.add_review(
            sample_preference.preference_id,
            reviewer_id="reviewer_1",
            decision="approved",
            reason="Looks good",
        )
        assert review.preference_id == sample_preference.preference_id
        assert review.reviewer_id == "reviewer_1"
        assert review.decision == "approved"
        assert review.reason == "Looks good"

    def test_get_reviews(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        store.add_review(sample_preference.preference_id, "reviewer_1", "approved")
        store.add_review(sample_preference.preference_id, "reviewer_2", "changes_requested", "Needs work")
        reviews = store.get_reviews(sample_preference.preference_id)
        assert len(reviews) == 2
        assert reviews[0].decision == "approved"
        assert reviews[1].decision == "changes_requested"

    def test_add_review_invalid_decision(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        with pytest.raises(ValueError, match="Decision must be one of"):
            store.add_review(sample_preference.preference_id, "reviewer_1", "invalid_decision")

    def test_add_review_nonexistent_preference(self, store: HumanPreferenceStore) -> None:
        with pytest.raises(PreferenceNotFoundError):
            store.add_review("nonexistent", "reviewer_1", "approved")


# ---------------------------------------------------------------------------
# Listing tests
# ---------------------------------------------------------------------------


class TestList:
    def test_list_all(self, store: HumanPreferenceStore) -> None:
        store.create(domain="command", name="a", policy={"type": "allow"})
        store.create(domain="market", name="b", policy={"type": "deny"})
        prefs = store.list()
        assert len(prefs) == 2

    def test_list_by_domain(self, store: HumanPreferenceStore) -> None:
        store.create(domain="command", name="a", policy={"type": "allow"})
        store.create(domain="market", name="b", policy={"type": "deny"})
        command_prefs = store.list(domain="command")
        assert len(command_prefs) == 1
        assert command_prefs[0].domain == "command"

    def test_list_by_state(self, store: HumanPreferenceStore) -> None:
        pref = store.create(domain="command", name="a", policy={"type": "allow"})
        store.activate(pref.preference_id)
        draft_prefs = store.list(state="draft")
        active_prefs = store.list(state="active")
        assert len(draft_prefs) == 0
        assert len(active_prefs) == 1

    def test_list_active(self, store: HumanPreferenceStore) -> None:
        p1 = store.create(domain="command", name="a", policy={"type": "allow"})
        p2 = store.create(domain="market", name="b", policy={"type": "deny"})
        store.activate(p1.preference_id)
        store.activate(p2.preference_id)
        store.mark_reviewed(p1.preference_id)
        active = store.list_active()
        assert len(active) == 2

    def test_list_active_by_domain(self, store: HumanPreferenceStore) -> None:
        p1 = store.create(domain="command", name="a", policy={"type": "allow"})
        p2 = store.create(domain="market", name="b", policy={"type": "deny"})
        store.activate(p1.preference_id)
        store.activate(p2.preference_id)
        active = store.list_active(domain="command")
        assert len(active) == 1
        assert active[0].domain == "command"


# ---------------------------------------------------------------------------
# Policy evaluation tests
# ---------------------------------------------------------------------------


class TestEvaluate:
    def test_evaluate_allow(self, store: HumanPreferenceStore) -> None:
        pref = store.create(domain="command", name="allow_all", policy={"type": "allow"})
        store.activate(pref.preference_id)
        results = store.evaluate("command", {"action": "test"})
        assert len(results) == 1
        assert results[0].allowed is True
        assert "allows all" in results[0].reason

    def test_evaluate_deny(self, store: HumanPreferenceStore) -> None:
        pref = store.create(domain="command", name="deny_all", policy={"type": "deny"})
        store.activate(pref.preference_id)
        results = store.evaluate("command", {"action": "test"})
        assert len(results) == 1
        assert results[0].allowed is False
        assert "denies all" in results[0].reason

    def test_evaluate_require_fields(self, store: HumanPreferenceStore) -> None:
        pref = store.create(
            domain="command",
            name="require_fields",
            policy={"type": "require_fields", "fields": ["action", "actor"]},
        )
        store.activate(pref.preference_id)

        # Missing fields
        results = store.evaluate("command", {"action": "test"})
        assert len(results) == 1
        assert results[0].allowed is False
        assert "Missing required fields" in results[0].reason

        # All fields present
        results = store.evaluate("command", {"action": "test", "actor": "user1"})
        assert len(results) == 1
        assert results[0].allowed is True

    def test_evaluate_deny_fields(self, store: HumanPreferenceStore) -> None:
        pref = store.create(
            domain="command",
            name="deny_fields",
            policy={"type": "deny_fields", "fields": ["rm", "rf"]},
        )
        store.activate(pref.preference_id)

        # Denied field present
        results = store.evaluate("command", {"action": "rm", "target": "/"})
        assert len(results) == 1
        assert results[0].allowed is False
        assert "Denied fields present" in results[0].reason

        # No denied fields
        results = store.evaluate("command", {"action": "ls"})
        assert len(results) == 1
        assert results[0].allowed is True

    def test_evaluate_max_value(self, store: HumanPreferenceStore) -> None:
        pref = store.create(
            domain="market",
            name="max_cost",
            policy={"type": "max_value", "field": "cost", "max": 100},
        )
        store.activate(pref.preference_id)

        # Under limit
        results = store.evaluate("market", {"cost": 50})
        assert len(results) == 1
        assert results[0].allowed is True

        # Over limit
        results = store.evaluate("market", {"cost": 150})
        assert len(results) == 1
        assert results[0].allowed is False
        assert "exceeds max" in results[0].reason

    def test_evaluate_match_value(self, store: HumanPreferenceStore) -> None:
        pref = store.create(
            domain="mesh",
            name="match_target",
            policy={"type": "match_value", "field": "target", "value": "agent_42"},
        )
        store.activate(pref.preference_id)

        # Match
        results = store.evaluate("mesh", {"target": "agent_42"})
        assert len(results) == 1
        assert results[0].allowed is True

        # No match
        results = store.evaluate("mesh", {"target": "agent_99"})
        assert len(results) == 1
        assert results[0].allowed is False
        assert "!=" in results[0].reason

    def test_evaluate_unknown_policy_type(self, store: HumanPreferenceStore) -> None:
        pref = store.create(
            domain="general",
            name="unknown_type",
            policy={"type": "nonexistent_rule"},
        )
        store.activate(pref.preference_id)
        results = store.evaluate("general", {"action": "test"})
        assert len(results) == 1
        assert results[0].allowed is True  # Unknown types allow by default
        assert "Unknown policy type" in results[0].reason

    def test_evaluate_no_active_preferences(self, store: HumanPreferenceStore) -> None:
        # Create but don't activate
        store.create(domain="command", name="draft_pref", policy={"type": "deny"})
        results = store.evaluate("command", {"action": "test"})
        assert len(results) == 0

    def test_evaluate_wrong_domain(self, store: HumanPreferenceStore) -> None:
        pref = store.create(domain="command", name="cmd_pref", policy={"type": "deny"})
        store.activate(pref.preference_id)
        # Evaluate for a different domain
        results = store.evaluate("market", {"action": "test"})
        assert len(results) == 0


# ---------------------------------------------------------------------------
# Delete tests
# ---------------------------------------------------------------------------


class TestDelete:
    def test_delete_existing(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        assert store.delete(sample_preference.preference_id) is True
        assert store.get(sample_preference.preference_id) is None

    def test_delete_nonexistent(self, store: HumanPreferenceStore) -> None:
        assert store.delete("nonexistent") is False


# ---------------------------------------------------------------------------
# Statistics tests
# ---------------------------------------------------------------------------


class TestStats:
    def test_stats_empty(self, store: HumanPreferenceStore) -> None:
        stats = store.stats()
        assert stats["total"] == 0
        assert stats["by_state"] == {}
        assert stats["by_domain"] == {}

    def test_stats_with_data(self, store: HumanPreferenceStore) -> None:
        p1 = store.create(domain="command", name="a", policy={"type": "allow"})
        p2 = store.create(domain="market", name="b", policy={"type": "deny"})
        store.activate(p1.preference_id)
        store.activate(p2.preference_id)

        stats = store.stats()
        assert stats["total"] == 2
        assert stats["by_state"].get("draft", 0) == 0
        assert stats["by_state"].get("active", 0) == 2
        assert stats["by_domain"].get("command", 0) == 1
        assert stats["by_domain"].get("market", 0) == 1


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_preference_to_dict(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        d = store.preference_to_dict(sample_preference)
        assert d["preference_id"] == sample_preference.preference_id
        assert d["domain"] == "command"
        assert d["name"] == "deny_rm_rf"
        assert d["policy"] == {"type": "deny_fields", "fields": ["rm", "rf"]}
        assert d["state"] == "draft"

    def test_preference_from_dict(self, store: HumanPreferenceStore) -> None:
        data = {
            "preference_id": "test_id_123",
            "domain": "market",
            "name": "test_pref",
            "policy": {"type": "allow"},
            "state": "active",
            "priority": 2,
            "version": 3,
            "created_by": "user",
            "metadata": {"key": "val"},
        }
        pref = store.preference_from_dict(data)
        assert pref.preference_id == "test_id_123"
        assert pref.domain == "market"
        assert pref.name == "test_pref"
        assert pref.policy == {"type": "allow"}
        assert pref.state == "active"
        assert pref.priority == 2
        assert pref.version == 3
        assert pref.metadata == {"key": "val"}

    def test_round_trip(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        d = store.preference_to_dict(sample_preference)
        restored = store.preference_from_dict(d)
        assert restored.preference_id == sample_preference.preference_id
        assert restored.domain == sample_preference.domain
        assert restored.name == sample_preference.name
        assert restored.policy == sample_preference.policy
        assert restored.state == sample_preference.state


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_in_memory_store(self) -> None:
        """Test that in-memory store works."""
        store = HumanPreferenceStore(":memory:")
        pref = store.create(domain="general", name="mem_test", policy={"type": "allow"})
        assert pref.preference_id
        store.close()

    def test_multiple_preferences_same_domain(self, store: HumanPreferenceStore) -> None:
        for i in range(5):
            store.create(domain="command", name=f"pref_{i}", policy={"type": "allow"})
        prefs = store.list(domain="command")
        assert len(prefs) == 5

    def test_version_increment(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        v1 = sample_preference.version
        store.update(sample_preference.preference_id, name="updated_name")
        v2 = store.get(sample_preference.preference_id).version
        assert v2 == v1 + 1

    def test_reviews_preserved_after_update(self, store: HumanPreferenceStore, sample_preference: HumanPreference) -> None:
        store.add_review(sample_preference.preference_id, "reviewer_1", "approved")
        store.update(sample_preference.preference_id, name="new_name")
        reviews = store.get_reviews(sample_preference.preference_id)
        assert len(reviews) == 1

    def test_list_with_limit_and_offset(self, store: HumanPreferenceStore) -> None:
        for i in range(10):
            store.create(domain="general", name=f"pref_{i}", policy={"type": "allow"})
        first_page = store.list(limit=3, offset=0)
        assert len(first_page) == 3
        second_page = store.list(limit=3, offset=3)
        assert len(second_page) == 3
        # Ensure different pages
        assert first_page[0].preference_id != second_page[0].preference_id

    def test_evaluate_with_reviewed_preferences(self, store: HumanPreferenceStore) -> None:
        pref = store.create(domain="command", name="reviewed_pref", policy={"type": "deny"})
        store.activate(pref.preference_id)
        store.mark_reviewed(pref.preference_id)
        results = store.evaluate("command", {"action": "test"})
        assert len(results) == 1  # Reviewed preferences are still active
        assert results[0].allowed is False
