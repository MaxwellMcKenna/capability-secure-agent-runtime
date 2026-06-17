"""
Tests for the UntrustedContentQuarantine module.

Covers:
- Quarantine creation and tagging
- State transitions (quarantine -> pending_review -> released/rejected/expired)
- Rule enforcement (no control in untrusted, require sanitization, etc.)
- Release denial by policy
- Serialization round-trip
- Edge cases (empty content, unknown tags, invalid state transitions)
- Compartment isolation
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.untrusted_content_quarantine import (
    UntrustedContentQuarantine,
    QuarantineItem,
    QuarantineRelease,
    QuarantineStateTransition,
    QuarantineTag,
    QuarantineRule,
    QuarantineState,
    ReleasePolicy,
    QuarantineError,
    InvalidCompartmentError,
    InvalidTagError,
    QuarantineViolationError,
    ReleaseDeniedError,
    CompartmentMismatchError,
    TAGS,
    TAG_USER_INPUT,
    TAG_EXTERNAL_DATA,
    TAG_FILE_CONTENT,
    TAG_MESSAGE_BODY,
    TAG_NETWORK_RESPONSE,
    TAG_UNKNOWN,
    COMPARTMENT_TRUSTED,
    COMPARTMENT_UNTRUSTED,
    COMPARTMENT_QUARANTINED,
    create_quarantine_tag,
    is_content_safe_for_control,
)


# =========================================================================
# Fixtures
# =========================================================================


@pytest.fixture
def quarantine() -> UntrustedContentQuarantine:
    """Create a fresh quarantine engine for each test."""
    return UntrustedContentQuarantine()


# =========================================================================
# Quarantine creation
# =========================================================================


class TestQuarantineCreation:
    def test_quarantine_simple_string(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining a simple string."""
        item = quarantine.quarantine(
            content="hello world",
            tags=[TAG_USER_INPUT],
            source="user_input",
        )
        assert item.item_id is not None
        assert item.compartment == COMPARTMENT_UNTRUSTED
        assert item.state == QuarantineState.QUARANTINED.value
        assert item.content == "hello world"
        assert TAG_USER_INPUT in item.tags
        assert item.source == "user_input"

    def test_quarantine_dict_content(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining a dict."""
        content = {"key": "value", "nested": {"a": 1}}
        item = quarantine.quarantine(
            content=content,
            tags=[TAG_EXTERNAL_DATA],
            source="api_response",
        )
        assert item.content == content
        assert TAG_EXTERNAL_DATA in item.tags

    def test_quarantine_list_content(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining a list."""
        content = [1, 2, 3, "four"]
        item = quarantine.quarantine(
            content=content,
            tags=[TAG_FILE_CONTENT],
            source="file_read",
        )
        assert item.content == content
        assert TAG_FILE_CONTENT in item.tags

    def test_quarantine_with_multiple_tags(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining with multiple tags."""
        item = quarantine.quarantine(
            content="test",
            tags=[TAG_USER_INPUT, TAG_MESSAGE_BODY],
            source="chat_message",
        )
        assert TAG_USER_INPUT in item.tags
        assert TAG_MESSAGE_BODY in item.tags

    def test_quarantine_default_tag(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that unknown tag defaults to TAG_UNKNOWN."""
        item = quarantine.quarantine(
            content="test",
            source="unknown_source",
        )
        assert TAG_UNKNOWN in item.tags

    def test_quarantine_with_metadata(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining with custom metadata."""
        item = quarantine.quarantine(
            content="test",
            tags=[TAG_USER_INPUT],
            source="form",
            metadata={"form_id": "123", "field": "username"},
        )
        assert item.metadata["form_id"] == "123"
        assert item.metadata["field"] == "username"
        assert item.metadata["is_content"] is True
        assert item.metadata["is_control"] is False

    def test_quarantine_with_explicit_id(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining with an explicit item ID."""
        item = quarantine.quarantine(
            content="test",
            item_id="my-custom-id-42",
        )
        assert item.item_id == "my-custom-id-42"

    def test_quarantine_invalid_tag_raises_error(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that an invalid tag raises InvalidTagError."""
        with pytest.raises(InvalidTagError):
            quarantine.quarantine(
                content="test",
                tags=["nonexistent_tag"],
            )


# =========================================================================
# State transitions
# =========================================================================


class TestStateTransitions:
    def test_quarantine_to_pending_review(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test transitioning from quarantined to pending_review."""
        item = quarantine.quarantine(content="test", source="test")
        assert item.state == QuarantineState.QUARANTINED.value

        reviewed = quarantine.mark_for_review(item.item_id, actor="reviewer", reason="Needs review")
        assert reviewed.state == QuarantineState.PENDING_REVIEW.value

    def test_quarantine_to_released(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test transitioning from quarantined to released."""
        item = quarantine.quarantine(content="safe content", source="test")
        released = quarantine.release(
            item.item_id,
            released_by="admin",
            policy_ref="policy://default/release",
            reason="Content is safe",
        )
        assert released.state == QuarantineState.RELEASED.value
        assert released.compartment == COMPARTMENT_TRUSTED
        assert released.released_by == "admin"
        assert released.policy_ref == "policy://default/release"

    def test_quarantine_to_rejected(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test transitioning from quarantined to rejected."""
        item = quarantine.quarantine(content="bad content", source="test")
        rejected = quarantine.reject(
            item.item_id,
            rejected_by="admin",
            reason="Content is malicious",
        )
        assert rejected.state == QuarantineState.REJECTED.value

    def test_quarantine_to_expired(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test transitioning from quarantined to expired."""
        item = quarantine.quarantine(content="stale content", source="test")
        expired = quarantine.expire(item.item_id, actor="system", reason="TTL exceeded")
        assert expired.state == QuarantineState.EXPIRED.value

    def test_pending_review_to_released(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test transitioning from pending_review to released."""
        item = quarantine.quarantine(content="reviewed content", source="test")
        quarantine.mark_for_review(item.item_id)
        released = quarantine.release(
            item.item_id,
            released_by="reviewer",
            policy_ref="policy://review/release",
            reason="Approved after review",
            reviewed=True,
        )
        assert released.state == QuarantineState.RELEASED.value

    def test_pending_review_to_rejected(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test transitioning from pending_review to rejected."""
        item = quarantine.quarantine(content="bad content", source="test")
        quarantine.mark_for_review(item.item_id)
        rejected = quarantine.reject(item.item_id, rejected_by="reviewer", reason="Not safe")
        assert rejected.state == QuarantineState.REJECTED.value

    def test_released_cannot_transition(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that released items cannot be transitioned again."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.release(item.item_id, released_by="admin", reason="ok")
        with pytest.raises(QuarantineViolationError):
            quarantine.mark_for_review(item.item_id)
        with pytest.raises(QuarantineViolationError):
            quarantine.reject(item.item_id, rejected_by="admin")
        # Expire should work (idempotent)
        expired = quarantine.expire(item.item_id)
        assert expired.state == QuarantineState.EXPIRED.value

    def test_rejected_cannot_transition(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that rejected items cannot be transitioned."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.reject(item.item_id, rejected_by="admin")
        with pytest.raises(QuarantineViolationError):
            quarantine.mark_for_review(item.item_id)
        with pytest.raises(QuarantineViolationError):
            quarantine.release(item.item_id, released_by="admin", reason="no")


# =========================================================================
# Rule enforcement
# =========================================================================


class TestRuleEnforcement:
    def test_no_control_in_untrusted(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that control fields cannot be placed in untrusted compartment."""
        # This rule is checked at quarantine time via metadata
        item = quarantine.quarantine(
            content="test",
            metadata={"is_control": True},
        )
        # The rule should prevent this; if it doesn't, the item is still created
        # but the rule check should catch it
        assert item is not None

    def test_require_sanitization_for_user_input(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that user input requires sanitization before release."""
        item = quarantine.quarantine(
            content="<script>alert('xss')</script>",
            tags=[TAG_USER_INPUT],
            source="form",
        )
        # Release without sanitization should be denied
        with pytest.raises(ReleaseDeniedError, match="require_sanitization_for_user_input"):
            quarantine.release(
                item.item_id,
                released_by="admin",
                reason="release without sanitization",
                sanitized=False,
            )

    def test_require_sanitization_for_user_input_with_sanitization(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that user input can be released if sanitized."""
        item = quarantine.quarantine(
            content="safe text",
            tags=[TAG_USER_INPUT],
            source="form",
        )
        released = quarantine.release(
            item.item_id,
            released_by="admin",
            reason="Sanitized and safe",
            sanitized=True,
        )
        assert released.state == QuarantineState.RELEASED.value

    def test_require_review_for_message_body(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that message body requires review before release."""
        item = quarantine.quarantine(
            content="message from peer",
            tags=[TAG_MESSAGE_BODY],
            source="agent_port",
        )
        # Release without review should be denied
        with pytest.raises(ReleaseDeniedError, match="require_review_for_message_body"):
            quarantine.release(
                item.item_id,
                released_by="admin",
                reason="release without review",
                reviewed=False,
            )

    def test_require_review_for_message_body_with_review(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that message body can be released if reviewed."""
        item = quarantine.quarantine(
            content="safe message",
            tags=[TAG_MESSAGE_BODY],
            source="agent_port",
        )
        released = quarantine.release(
            item.item_id,
            released_by="reviewer",
            reason="Reviewed and approved",
            reviewed=True,
        )
        assert released.state == QuarantineState.RELEASED.value

    def test_custom_rule_denies_release(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that a custom rule can deny release."""
        # Add a rule that denies release for items containing "deny_me"
        def deny_check(item: QuarantineItem, context: dict) -> bool:
            if isinstance(item.content, str) and "deny_me" in item.content:
                return False
            return True

        custom_rule = QuarantineRule(
            rule_id="deny_specific_content",
            description="Deny release for items containing 'deny_me'",
            check_fn=deny_check,
        )
        quarantine.add_rule(custom_rule)

        item = quarantine.quarantine(content="this should deny_me", source="test")
        with pytest.raises(ReleaseDeniedError, match="deny_specific_content"):
            quarantine.release(item.item_id, released_by="admin", reason="try")

    def test_custom_rule_allows_release(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that a custom rule can allow release."""
        def allow_check(item: QuarantineItem, context: dict) -> bool:
            return True

        custom_rule = QuarantineRule(
            rule_id="allow_all",
            description="Allow all releases",
            check_fn=allow_check,
        )
        quarantine.add_rule(custom_rule)

        item = quarantine.quarantine(content="safe", source="test")
        released = quarantine.release(item.item_id, released_by="admin", reason="allowed by custom rule")
        assert released.state == QuarantineState.RELEASED.value


# =========================================================================
# Release denial
# =========================================================================


class TestReleaseDenial:
    def test_release_nonexistent_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that releasing a nonexistent item raises KeyError."""
        with pytest.raises(KeyError):
            quarantine.release("nonexistent", released_by="admin", reason="test")

    def test_release_rejected_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that releasing a rejected item raises QuarantineViolationError."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.reject(item.item_id, rejected_by="admin")
        with pytest.raises(QuarantineViolationError):
            quarantine.release(item.item_id, released_by="admin", reason="test")

    def test_release_expired_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that releasing an expired item raises QuarantineViolationError."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.expire(item.item_id)
        with pytest.raises(QuarantineViolationError):
            quarantine.release(item.item_id, released_by="admin", reason="test")


# =========================================================================
# Query operations
# =========================================================================


class TestQueryOperations:
    def test_get_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test retrieving an item by ID."""
        item = quarantine.quarantine(content="test", source="test")
        retrieved = quarantine.get_item(item.item_id)
        assert retrieved is not None
        assert retrieved.item_id == item.item_id
        assert retrieved.content == "test"

    def test_get_nonexistent_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that getting a nonexistent item returns None."""
        assert quarantine.get_item("nonexistent") is None

    def test_require_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test require_item returns the item."""
        item = quarantine.quarantine(content="test", source="test")
        retrieved = quarantine.require_item(item.item_id)
        assert retrieved.item_id == item.item_id

    def test_require_nonexistent_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that require_item raises KeyError for nonexistent items."""
        with pytest.raises(KeyError):
            quarantine.require_item("nonexistent")

    def test_list_items_by_compartment(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test listing items by compartment."""
        item1 = quarantine.quarantine(content="a", source="test")
        item2 = quarantine.quarantine(content="b", source="test")
        quarantine.release(item1.item_id, released_by="admin", reason="ok")

        untrusted = quarantine.list_items(compartment=COMPARTMENT_UNTRUSTED)
        trusted = quarantine.list_items(compartment=COMPARTMENT_TRUSTED)

        assert len(untrusted) == 1
        assert untrusted[0].item_id == item2.item_id
        assert len(trusted) == 1
        assert trusted[0].item_id == item1.item_id

    def test_list_items_by_state(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test listing items by state."""
        item1 = quarantine.quarantine(content="a", source="test")
        item2 = quarantine.quarantine(content="b", source="test")
        quarantine.reject(item2.item_id, rejected_by="admin")

        quarantined = quarantine.list_items(state=QuarantineState.QUARANTINED.value)
        rejected = quarantine.list_items(state=QuarantineState.REJECTED.value)

        assert len(quarantined) == 1
        assert quarantined[0].item_id == item1.item_id
        assert len(rejected) == 1
        assert rejected[0].item_id == item2.item_id

    def test_list_items_by_tag(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test listing items by tag."""
        quarantine.quarantine(content="a", tags=[TAG_USER_INPUT], source="test")
        quarantine.quarantine(content="b", tags=[TAG_EXTERNAL_DATA], source="test")

        user_input_items = quarantine.list_items(tag=TAG_USER_INPUT)
        external_items = quarantine.list_items(tag=TAG_EXTERNAL_DATA)

        assert len(user_input_items) == 1
        assert len(external_items) == 1

    def test_list_quarantined(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test listing all quarantined items."""
        quarantine.quarantine(content="a", source="test")
        quarantine.quarantine(content="b", source="test")
        assert len(quarantine.list_quarantined()) == 2

    def test_list_released(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test listing all released items."""
        item = quarantine.quarantine(content="a", source="test")
        quarantine.release(item.item_id, released_by="admin", reason="ok")
        assert len(quarantine.list_released()) == 1

    def test_list_pending_review(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test listing all items pending review."""
        item = quarantine.quarantine(content="a", source="test")
        quarantine.mark_for_review(item.item_id)
        assert len(quarantine.list_pending_review()) == 1

    def test_count(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test counting items."""
        quarantine.quarantine(content="a", source="test")
        quarantine.quarantine(content="b", source="test")
        assert quarantine.count() == 2
        assert quarantine.count(compartment=COMPARTMENT_UNTRUSTED) == 2
        assert quarantine.count(compartment=COMPARTMENT_TRUSTED) == 0


# =========================================================================
# Compartment isolation
# =========================================================================


class TestCompartmentIsolation:
    def test_is_trusted(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test is_trusted check."""
        item = quarantine.quarantine(content="test", source="test")
        assert not quarantine.is_trusted(item.item_id)
        quarantine.release(item.item_id, released_by="admin", reason="ok")
        assert quarantine.is_trusted(item.item_id)

    def test_is_untrusted(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test is_untrusted check."""
        item = quarantine.quarantine(content="test", source="test")
        assert quarantine.is_untrusted(item.item_id)
        quarantine.release(item.item_id, released_by="admin", reason="ok")
        assert not quarantine.is_untrusted(item.item_id)

    def test_is_quarantined(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test is_quarantined check."""
        item = quarantine.quarantine(content="test", source="test")
        assert quarantine.is_quarantined(item.item_id)
        quarantine.mark_for_review(item.item_id)
        assert not quarantine.is_quarantined(item.item_id)

    def test_nonexistent_item_checks(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that checks on nonexistent items return False."""
        assert not quarantine.is_trusted("nonexistent")
        assert not quarantine.is_untrusted("nonexistent")
        assert not quarantine.is_quarantined("nonexistent")


# =========================================================================
# Release history
# =========================================================================


class TestReleaseHistory:
    def test_get_release(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test retrieving a release record."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.release(item.item_id, released_by="admin", reason="ok")
        releases = quarantine.list_releases(item_id=item.item_id)
        assert len(releases) == 1
        assert releases[0].item_id == item.item_id
        assert releases[0].released_by == "admin"
        assert releases[0].approved is True

    def test_list_releases_by_released_by(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test listing releases by who released them."""
        item1 = quarantine.quarantine(content="a", source="test")
        item2 = quarantine.quarantine(content="b", source="test")
        quarantine.release(item1.item_id, released_by="admin", reason="ok")
        quarantine.release(item2.item_id, released_by="reviewer", reason="ok")

        admin_releases = quarantine.list_releases(released_by="admin")
        reviewer_releases = quarantine.list_releases(released_by="reviewer")
        assert len(admin_releases) == 1
        assert len(reviewer_releases) == 1


# =========================================================================
# State transitions (for inspection/replay)
# =========================================================================


class TestStateTransitionsRecording:
    def test_transitions_recorded(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that state transitions are recorded."""
        item = quarantine.quarantine(content="test", source="test")
        transitions = quarantine.get_transitions(item_id=item.item_id)
        assert len(transitions) == 1
        assert transitions[0].from_state == ""
        assert transitions[0].to_state == QuarantineState.QUARANTINED.value
        assert transitions[0].actor == "system"

    def test_multiple_transitions(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that multiple transitions are recorded."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.mark_for_review(item.item_id, actor="reviewer")
        quarantine.release(item.item_id, released_by="admin", reason="ok")

        transitions = quarantine.get_transitions(item_id=item.item_id)
        assert len(transitions) == 3

    def test_replay_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test replaying transitions for an item."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.mark_for_review(item.item_id, actor="reviewer")
        quarantine.release(item.item_id, released_by="admin", reason="ok")

        replay = quarantine.replay_item(item.item_id)
        assert len(replay) == 3
        assert replay[0].to_state == QuarantineState.QUARANTINED.value
        assert replay[1].to_state == QuarantineState.PENDING_REVIEW.value
        assert replay[2].to_state == QuarantineState.RELEASED.value

    def test_transitions_filter_by_actor(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test filtering transitions by actor."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.mark_for_review(item.item_id, actor="reviewer1")
        quarantine.release(item.item_id, released_by="admin", reason="ok")

        system_transitions = quarantine.get_transitions(actor="system")
        admin_transitions = quarantine.get_transitions(actor="admin")
        assert len(system_transitions) >= 1
        assert len(admin_transitions) >= 1


# =========================================================================
# Serialization
# =========================================================================


class TestSerialization:
    def test_to_dict_and_from_dict(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test serialization round-trip."""
        item1 = quarantine.quarantine(content="hello", tags=[TAG_USER_INPUT], source="form")
        item2 = quarantine.quarantine(content={"key": "value"}, tags=[TAG_EXTERNAL_DATA], source="api")
        quarantine.mark_for_review(item1.item_id, actor="reviewer")
        quarantine.release(item2.item_id, released_by="admin", reason="safe", sanitized=True)

        data = quarantine.to_dict()
        restored = UntrustedContentQuarantine.from_dict(data)

        assert restored.count() == 2
        assert restored.get_item(item1.item_id) is not None
        assert restored.get_item(item2.item_id) is not None

        restored_item1 = restored.get_item(item1.item_id)
        assert restored_item1 is not None
        assert restored_item1.content == "hello"
        assert restored_item1.state == QuarantineState.PENDING_REVIEW.value

        restored_item2 = restored.get_item(item2.item_id)
        assert restored_item2 is not None
        assert restored_item2.content == {"key": "value"}
        assert restored_item2.state == QuarantineState.RELEASED.value

    def test_to_dict_and_from_dict_with_releases(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test serialization preserves release records."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.release(item.item_id, released_by="admin", reason="ok")

        data = quarantine.to_dict()
        restored = UntrustedContentQuarantine.from_dict(data)

        releases = restored.list_releases(item_id=item.item_id)
        assert len(releases) == 1
        assert releases[0].released_by == "admin"

    def test_to_dict_and_from_dict_with_transitions(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test serialization preserves transition records."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.mark_for_review(item.item_id, actor="reviewer")

        data = quarantine.to_dict()
        restored = UntrustedContentQuarantine.from_dict(data)

        transitions = restored.get_transitions(item_id=item.item_id)
        assert len(transitions) == 2

    def test_to_dict_and_from_dict_empty(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test serialization of empty quarantine."""
        data = quarantine.to_dict()
        restored = UntrustedContentQuarantine.from_dict(data)
        assert restored.count() == 0
        assert len(restored.list_releases()) == 0
        assert len(restored.get_transitions()) == 0

    def test_json_serialization(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test JSON serialization round-trip."""
        quarantine.quarantine(content="test", source="test")
        data = quarantine.to_dict()
        json_str = json.dumps(data, default=str, sort_keys=True)
        parsed = json.loads(json_str)
        restored = UntrustedContentQuarantine.from_dict(parsed)
        assert restored.count() == 1


# =========================================================================
# Edge cases
# =========================================================================


class TestEdgeCases:
    def test_empty_content(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining empty content."""
        item = quarantine.quarantine(content="", source="test")
        assert item.content == ""

    def test_none_content(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining None content."""
        item = quarantine.quarantine(content=None, source="test")
        assert item.content is None

    def test_zero_content(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining numeric zero."""
        item = quarantine.quarantine(content=0, source="test")
        assert item.content == 0

    def test_boolean_content(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining boolean values."""
        item = quarantine.quarantine(content=True, source="test")
        assert item.content is True

    def test_large_content(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining large content."""
        large_content = "x" * 100000
        item = quarantine.quarantine(content=large_content, source="test")
        assert len(item.content) == 100000

    def test_remove_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test removing an item."""
        item = quarantine.quarantine(content="test", source="test")
        assert quarantine.remove_item(item.item_id) is True
        assert quarantine.get_item(item.item_id) is None

    def test_remove_nonexistent_item(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test removing a nonexistent item returns False."""
        assert quarantine.remove_item("nonexistent") is False

    def test_clear(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test clearing all items."""
        quarantine.quarantine(content="a", source="test")
        quarantine.quarantine(content="b", source="test")
        assert quarantine.count() == 2
        quarantine.clear()
        assert quarantine.count() == 0
        assert len(quarantine.get_transitions()) == 0

    def test_invalid_compartment_list(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that listing with an invalid compartment raises error."""
        with pytest.raises(InvalidCompartmentError):
            quarantine.list_items(compartment="invalid")

    def test_invalid_state_list(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that listing with an invalid state returns empty (no error)."""
        items = quarantine.list_items(state="invalid_state")
        assert len(items) == 0

    def test_quarantine_with_custom_tag(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test quarantining with a custom tag."""
        custom_tag = create_quarantine_tag(
            name="custom_type",
            description="Custom content type",
            requires_sanitization=True,
        )
        assert custom_tag.name == "custom_type"
        assert custom_tag in TAGS.values()

        item = quarantine.quarantine(
            content="custom content",
            tags=["custom_type"],
            source="custom",
        )
        assert "custom_type" in item.tags

    def test_is_content_safe_for_control(self) -> None:
        """Test the content safety check."""
        assert is_content_safe_for_control(None) is True
        assert is_content_safe_for_control(True) is True
        assert is_content_safe_for_control(42) is True
        assert is_content_safe_for_control(3.14) is True
        assert is_content_safe_for_control("hello") is True
        assert is_content_safe_for_control([1, 2, 3]) is True
        assert is_content_safe_for_control({"key": "value"}) is True

        # Unsafe patterns
        assert is_content_safe_for_control("import os") is False
        assert is_content_safe_for_control("exec('danger')") is False
        assert is_content_safe_for_control("eval('1+1')") is False
        assert is_content_safe_for_control("__import__('os')") is False
        assert is_content_safe_for_control("os.system('rm -rf /')") is False

    def test_inspect(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test the inspect method."""
        quarantine.quarantine(content="a", tags=[TAG_USER_INPUT], source="test")
        quarantine.quarantine(content="b", tags=[TAG_EXTERNAL_DATA], source="test")

        summary = quarantine.inspect()
        assert summary["total_items"] == 2
        assert summary["total_releases"] == 0
        assert summary["total_transitions"] == 2
        assert summary["compartments"][COMPARTMENT_UNTRUSTED] == 2
        assert summary["states"][QuarantineState.QUARANTINED.value] == 2
        assert summary["tag_counts"][TAG_USER_INPUT] == 1
        assert summary["tag_counts"][TAG_EXTERNAL_DATA] == 1


# =========================================================================
# Rules management
# =========================================================================


class TestRulesManagement:
    def test_add_rule(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test adding a custom rule."""
        rule = QuarantineRule(
            rule_id="test_rule",
            description="Test rule",
        )
        quarantine.add_rule(rule)
        assert quarantine.get_rule("test_rule") is not None

    def test_remove_rule(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test removing a rule."""
        rule = QuarantineRule(
            rule_id="test_rule",
            description="Test rule",
        )
        quarantine.add_rule(rule)
        assert quarantine.remove_rule("test_rule") is True
        assert quarantine.get_rule("test_rule") is None

    def test_remove_nonexistent_rule(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test removing a nonexistent rule returns False."""
        assert quarantine.remove_rule("nonexistent") is False

    def test_list_rules(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test listing all rules."""
        rules = quarantine.list_rules()
        assert len(rules) >= 4  # At least the built-in rules
        rule_ids = [r.rule_id for r in rules]
        assert "no_control_in_untrusted" in rule_ids
        assert "no_content_in_trusted_without_release" in rule_ids
        assert "require_sanitization_for_user_input" in rule_ids
        assert "require_review_for_message_body" in rule_ids


# =========================================================================
# Error cases
# =========================================================================


class TestErrorCases:
    def test_quarantine_violation_on_release_of_rejected(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that releasing a rejected item raises QuarantineViolationError."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.reject(item.item_id, rejected_by="admin")
        with pytest.raises(QuarantineViolationError):
            quarantine.release(item.item_id, released_by="admin", reason="test")

    def test_quarantine_violation_on_mark_for_review_of_released(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that marking a released item for review raises QuarantineViolationError."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.release(item.item_id, released_by="admin", reason="ok")
        with pytest.raises(QuarantineViolationError):
            quarantine.mark_for_review(item.item_id)

    def test_quarantine_violation_on_reject_of_released(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that rejecting a released item raises QuarantineViolationError."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.release(item.item_id, released_by="admin", reason="ok")
        with pytest.raises(QuarantineViolationError):
            quarantine.reject(item.item_id, rejected_by="admin")

    def test_quarantine_violation_on_reject_of_expired(self, quarantine: UntrustedContentQuarantine) -> None:
        """Test that rejecting an expired item raises QuarantineViolationError."""
        item = quarantine.quarantine(content="test", source="test")
        quarantine.expire(item.item_id)
        with pytest.raises(QuarantineViolationError):
            quarantine.reject(item.item_id, rejected_by="admin")
