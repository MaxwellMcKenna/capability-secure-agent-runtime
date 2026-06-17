"""
Tests for the privacy policy engine (ai_native.privacy_policy).

Exercises secret detection, PII detection, external communication policy,
irreversible action policy, combined checks, state transitions, and edge
cases. All tests fail closed for risky authority, policy, or side-effect
cases.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.privacy_policy import (
    ExternalCommunicationCheckResult,
    ExternalCommunicationPolicy,
    IrreversibleActionCheckResult,
    IrreversibleActionPolicy,
    PiiCategory,
    PiiDetectionResult,
    PolicyStateTransition,
    PolicyViolationError,
    PrivacyPolicyConfig,
    PrivacyPolicyEngine,
    SecretClassification,
    SecretDetectionResult,
    UnknownClassificationError,
    UnknownCommunicationDirectionError,
    UnknownIrreversibleCategoryError,
    UnknownPiiCategoryError,
)


# ======================================================================
# Fixtures
# ======================================================================


@pytest.fixture
def engine() -> PrivacyPolicyEngine:
    """Create a PrivacyPolicyEngine with an in-memory database."""
    eng = PrivacyPolicyEngine(db_path=":memory:")
    yield eng
    eng.close()


@pytest.fixture
def engine_with_file_db() -> PrivacyPolicyEngine:
    """Create a PrivacyPolicyEngine with a temporary file database."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    eng = PrivacyPolicyEngine(db_path=tmp.name)
    yield eng
    eng.close()
    os.unlink(tmp.name)


# ======================================================================
# Secret classification tests
# ======================================================================


class TestSecretClassification:
    def test_valid_classifications(self) -> None:
        """All standard classifications should be accepted."""
        for cls_name in ("public", "internal", "confidential", "secret", "top_secret"):
            sc = SecretClassification(cls_name)
            assert sc.classification == cls_name

    def test_invalid_classification_raises(self) -> None:
        """Unknown classification should raise UnknownClassificationError."""
        with pytest.raises(UnknownClassificationError):
            SecretClassification("nonexistent")

    def test_classification_properties(self) -> None:
        """Classification properties should be set correctly."""
        sc = SecretClassification(
            "confidential",
            label="Confidential",
            description="Requires encryption",
            requires_encryption=True,
            requires_audit=True,
            requires_approval=False,
        )
        assert sc.classification == "confidential"
        assert sc.label == "Confidential"
        assert sc.requires_encryption is True
        assert sc.requires_audit is True
        assert sc.requires_approval is False


# ======================================================================
# PII category tests
# ======================================================================


class TestPiiCategory:
    def test_valid_categories(self) -> None:
        """All standard PII categories should be accepted."""
        for cat in ("name", "email", "phone", "address", "ssn", "credit_card",
                     "bank_account", "passport", "driver_license", "health_info",
                     "biometric", "ip_address", "user_agent", "location", "custom"):
            pc = PiiCategory(cat)
            assert pc.category == cat

    def test_invalid_category_raises(self) -> None:
        """Unknown PII category should raise UnknownPiiCategoryError."""
        with pytest.raises(UnknownPiiCategoryError):
            PiiCategory("nonexistent")

    def test_category_properties(self) -> None:
        """PII category properties should be set correctly."""
        pc = PiiCategory(
            "ssn",
            label="SSN",
            description="Social Security Number",
            requires_consent=True,
            requires_anonymization=True,
            retention_days=90,
        )
        assert pc.category == "ssn"
        assert pc.requires_consent is True
        assert pc.requires_anonymization is True
        assert pc.retention_days == 90


# ======================================================================
# External communication policy tests
# ======================================================================


class TestExternalCommunicationPolicy:
    def test_valid_directions(self) -> None:
        """Both directions should be accepted."""
        outbound = ExternalCommunicationPolicy(direction="outbound")
        assert outbound.direction == "outbound"
        inbound = ExternalCommunicationPolicy(direction="inbound")
        assert inbound.direction == "inbound"

    def test_invalid_direction_raises(self) -> None:
        """Unknown direction should raise UnknownCommunicationDirectionError."""
        with pytest.raises(UnknownCommunicationDirectionError):
            ExternalCommunicationPolicy(direction="sideways")

    def test_default_properties(self) -> None:
        """Default properties should be sensible."""
        policy = ExternalCommunicationPolicy(direction="outbound")
        assert policy.allowed_protocols == frozenset({"https"})
        assert policy.require_encryption is True
        assert policy.require_authentication is True
        assert policy.max_payload_size_bytes == 1_000_000
        assert policy.audit_all is True
        assert policy.require_human_approval is False


# ======================================================================
# Irreversible action policy tests
# ======================================================================


class TestIrreversibleActionPolicy:
    def test_valid_categories(self) -> None:
        """All standard irreversible action categories should be accepted."""
        for cat in ("delete", "destroy", "purge", "transfer", "grant", "revoke",
                     "escalate", "deploy", "publish", "terminate", "custom"):
            policy = IrreversibleActionPolicy(category=cat)
            assert policy.category == cat

    def test_invalid_category_raises(self) -> None:
        """Unknown category should raise UnknownIrreversibleCategoryError."""
        with pytest.raises(UnknownIrreversibleCategoryError):
            IrreversibleActionPolicy(category="nonexistent")

    def test_default_properties(self) -> None:
        """Default properties should be sensible."""
        policy = IrreversibleActionPolicy(category="delete")
        assert policy.allowed is False
        assert policy.require_human_approval is True
        assert policy.require_dual_approval is False
        assert policy.require_audit_trail is True
        assert policy.require_backup is False
        assert policy.cooldown_seconds == 0
        assert policy.max_daily_count == 0
        assert policy.notify_owner is True


# ======================================================================
# Secret detection tests
# ======================================================================


class TestSecretDetection:
    def test_no_secrets(self, engine: PrivacyPolicyEngine) -> None:
        """Plain text with no secrets should return no findings."""
        result = engine.detect_secrets("Hello, this is a normal message.")
        assert result.has_secrets is False
        assert result.matched_patterns == []

    def test_detect_api_key(self, engine: PrivacyPolicyEngine) -> None:
        """API key patterns should be detected."""
        text = "My API key is sk-abc123def456ghi789jkl012"
        result = engine.detect_secrets(text)
        assert result.has_secrets is True
        assert "sk_key" in result.matched_patterns

    def test_detect_private_key(self, engine: PrivacyPolicyEngine) -> None:
        """Private key blocks should be detected."""
        text = "-----BEGIN RSA PRIVATE KEY-----\nABCDEF\n-----END RSA PRIVATE KEY-----"
        result = engine.detect_secrets(text)
        assert result.has_secrets is True
        assert "private_key_block" in result.matched_patterns

    def test_detect_password(self, engine: PrivacyPolicyEngine) -> None:
        """Password patterns should be detected."""
        text = "password = super_secret_123"
        result = engine.detect_secrets(text)
        assert result.has_secrets is True
        assert "password" in result.matched_patterns

    def test_redact_secrets(self, engine: PrivacyPolicyEngine) -> None:
        """Redaction should replace secrets with placeholder."""
        text = "My key is sk-abc123def456ghi789jkl012 and password=secret"
        redacted = engine.redact_secrets(text)
        assert "[REDACTED]" in redacted
        assert "sk-abc123def456ghi789jkl012" not in redacted
        assert "secret" not in redacted

    def test_disabled_secret_detection(self) -> None:
        """When secret detection is disabled, no secrets should be found."""
        config = PrivacyPolicyConfig(enable_secret_detection=False)
        eng = PrivacyPolicyEngine(db_path=":memory:", config=config)
        result = eng.detect_secrets("sk-abc123def456ghi789jkl012")
        assert result.has_secrets is False
        eng.close()

    def test_redacted_snippets_never_contain_full_value(
        self, engine: PrivacyPolicyEngine
    ) -> None:
        """Redacted snippets should never contain the full secret value."""
        text = "My API key is sk-abc123def456ghi789jkl012"
        result = engine.detect_secrets(text)
        for snippet in result.redacted_snippets:
            assert "sk-abc123def456ghi789jkl012" not in snippet
            assert "..." in snippet or snippet == "****"


# ======================================================================
# PII detection tests
# ======================================================================


class TestPiiDetection:
    def test_no_pii(self, engine: PrivacyPolicyEngine) -> None:
        """Plain text with no PII should return no findings."""
        result = engine.detect_pii("Hello, this is a normal message.")
        assert result.has_pii is False
        assert result.matched_categories == []

    def test_detect_email(self, engine: PrivacyPolicyEngine) -> None:
        """Email addresses should be detected."""
        text = "Contact me at user@example.com"
        result = engine.detect_pii(text)
        assert result.has_pii is True
        assert "email" in result.matched_categories
        assert result.counts.get("email", 0) >= 1

    def test_detect_phone(self, engine: PrivacyPolicyEngine) -> None:
        """Phone numbers should be detected."""
        text = "Call me at 555-123-4567"
        result = engine.detect_pii(text)
        assert result.has_pii is True
        assert "phone" in result.matched_categories

    def test_detect_ssn(self, engine: PrivacyPolicyEngine) -> None:
        """SSN patterns should be detected."""
        text = "My SSN is 123-45-6789"
        result = engine.detect_pii(text)
        assert result.has_pii is True
        assert "ssn" in result.matched_categories

    def test_detect_credit_card(self, engine: PrivacyPolicyEngine) -> None:
        """Credit card patterns should be detected."""
        text = "Card number: 4111 1111 1111 1111"
        result = engine.detect_pii(text)
        assert result.has_pii is True
        assert "credit_card" in result.matched_categories

    def test_detect_ip_address(self, engine: PrivacyPolicyEngine) -> None:
        """IP addresses should be detected."""
        text = "Server IP: 192.168.1.1"
        result = engine.detect_pii(text)
        assert result.has_pii is True
        assert "ip_address" in result.matched_categories

    def test_redact_pii(self, engine: PrivacyPolicyEngine) -> None:
        """Redaction should replace PII with placeholder."""
        text = "Email: user@example.com, Phone: 555-123-4567"
        redacted = engine.redact_pii(text)
        assert "[REDACTED]" in redacted
        assert "user@example.com" not in redacted
        assert "555-123-4567" not in redacted

    def test_disabled_pii_detection(self) -> None:
        """When PII detection is disabled, no PII should be found."""
        config = PrivacyPolicyConfig(enable_pii_detection=False)
        eng = PrivacyPolicyEngine(db_path=":memory:", config=config)
        result = eng.detect_pii("Email: user@example.com")
        assert result.has_pii is False
        eng.close()

    def test_multiple_pii_categories(self, engine: PrivacyPolicyEngine) -> None:
        """Multiple PII categories should be detected in one scan."""
        text = "Name: John, Email: john@example.com, IP: 10.0.0.1"
        result = engine.detect_pii(text)
        assert result.has_pii is True
        assert len(result.matched_categories) >= 2


# ======================================================================
# External communication policy tests
# ======================================================================


class TestExternalCommunicationCheck:
    def test_allowed_https_outbound(self, engine: PrivacyPolicyEngine) -> None:
        """HTTPS outbound to an allowed domain should pass."""
        result = engine.check_external_communication(
            direction="outbound",
            url="https://api.example.com/data",
            has_encryption=True,
            has_authentication=True,
        )
        assert result.allowed is True
        assert result.reason == "All policy checks passed"

    def test_blocked_domain_outbound(self, engine: PrivacyPolicyEngine) -> None:
        """Outbound to a blocked domain should be denied."""
        result = engine.check_external_communication(
            direction="outbound",
            url="http://localhost:8080/admin",
            has_encryption=False,
            has_authentication=False,
        )
        assert result.allowed is False
        assert len(result.policy_violations) > 0

    def test_blocked_protocol_outbound(self, engine: PrivacyPolicyEngine) -> None:
        """Outbound with a blocked protocol should be denied."""
        result = engine.check_external_communication(
            direction="outbound",
            url="ftp://files.example.com/data",
            has_encryption=False,
            has_authentication=False,
        )
        assert result.allowed is False
        assert any("Protocol" in v for v in result.policy_violations)

    def test_missing_encryption(self, engine: PrivacyPolicyEngine) -> None:
        """Missing encryption should be denied."""
        result = engine.check_external_communication(
            direction="outbound",
            url="https://api.example.com/data",
            has_encryption=False,
            has_authentication=True,
        )
        assert result.allowed is False
        assert any("Encryption" in v for v in result.policy_violations)

    def test_missing_authentication(self, engine: PrivacyPolicyEngine) -> None:
        """Missing authentication should be denied."""
        result = engine.check_external_communication(
            direction="outbound",
            url="https://api.example.com/data",
            has_encryption=True,
            has_authentication=False,
        )
        assert result.allowed is False
        assert any("Authentication" in v for v in result.policy_violations)

    def test_payload_too_large(self, engine: PrivacyPolicyEngine) -> None:
        """Payload exceeding max size should be denied."""
        result = engine.check_external_communication(
            direction="outbound",
            url="https://api.example.com/data",
            payload_size_bytes=2_000_000,
            has_encryption=True,
            has_authentication=True,
        )
        assert result.allowed is False
        assert any("Payload" in v for v in result.policy_violations)

    def test_inbound_allowed(self, engine: PrivacyPolicyEngine) -> None:
        """Inbound HTTPS should pass."""
        result = engine.check_external_communication(
            direction="inbound",
            url="https://incoming.example.com/webhook",
            has_encryption=True,
            has_authentication=True,
        )
        assert result.allowed is True

    def test_disabled_external_communication_policy(self) -> None:
        """When external communication policy is disabled, all should pass."""
        config = PrivacyPolicyConfig(enable_external_communication_policy=False)
        eng = PrivacyPolicyEngine(db_path=":memory:", config=config)
        result = eng.check_external_communication(
            direction="outbound",
            url="http://localhost:8080/admin",
        )
        assert result.allowed is True
        eng.close()

    def test_unknown_direction(self, engine: PrivacyPolicyEngine) -> None:
        """Unknown direction should be denied."""
        result = engine.check_external_communication(
            direction="sideways",
            url="https://example.com",
        )
        assert result.allowed is False


# ======================================================================
# Irreversible action policy tests
# ======================================================================


class TestIrreversibleActionCheck:
    def test_allowed_action(self, engine: PrivacyPolicyEngine) -> None:
        """An allowed action should pass."""
        result = engine.check_irreversible_action(
            category="revoke",
            actor="agent-1",
            target="grant-123",
        )
        assert result.allowed is True
        assert result.reason == "All policy checks passed"

    def test_denied_action(self, engine: PrivacyPolicyEngine) -> None:
        """A denied action should fail."""
        result = engine.check_irreversible_action(
            category="delete",
            actor="agent-1",
            target="file-123",
        )
        assert result.allowed is False
        assert "not allowed" in result.reason

    def test_daily_count_exceeded(self, engine: PrivacyPolicyEngine) -> None:
        """Exceeding daily count should be denied."""
        result = engine.check_irreversible_action(
            category="transfer",
            actor="agent-1",
            target="capsule-123",
            daily_count=100,
        )
        assert result.allowed is False
        assert "Daily count" in result.reason

    def test_unknown_category(self, engine: PrivacyPolicyEngine) -> None:
        """Unknown category should be denied."""
        result = engine.check_irreversible_action(
            category="nonexistent",
            actor="agent-1",
            target="something",
        )
        assert result.allowed is False

    def test_disabled_irreversible_action_policy(self) -> None:
        """When irreversible action policy is disabled, all should pass."""
        config = PrivacyPolicyConfig(enable_irreversible_action_policy=False)
        eng = PrivacyPolicyEngine(db_path=":memory:", config=config)
        result = eng.check_irreversible_action(
            category="delete",
            actor="agent-1",
            target="file-123",
        )
        assert result.allowed is True
        eng.close()

    def test_requires_human_approval(self, engine: PrivacyPolicyEngine) -> None:
        """Actions that require human approval should indicate so."""
        result = engine.check_irreversible_action(
            category="transfer",
            actor="agent-1",
            target="capsule-123",
        )
        assert result.requires_human_approval is True

    def test_requires_dual_approval(self, engine: PrivacyPolicyEngine) -> None:
        """Destroy actions should require dual approval."""
        result = engine.check_irreversible_action(
            category="destroy",
            actor="agent-1",
            target="resource-123",
        )
        assert result.requires_dual_approval is True


# ======================================================================
# Combined check tests
# ======================================================================


class TestCombinedCheck:
    def test_all_clear(self, engine: PrivacyPolicyEngine) -> None:
        """All checks passing should return overall_allowed=True."""
        result = engine.check_all(
            text="Hello, this is a normal message.",
            actor="agent-1",
        )
        assert result["overall_allowed"] is True

    def test_secret_detected(self, engine: PrivacyPolicyEngine) -> None:
        """Secret detection failure should cause overall denial."""
        result = engine.check_all(
            text="My API key is sk-abc123def456ghi789jkl012",
            actor="agent-1",
        )
        assert result["overall_allowed"] is False
        assert "secrets" in result
        assert result["secrets"].has_secrets is True

    def test_pii_detected(self, engine: PrivacyPolicyEngine) -> None:
        """PII detection failure should cause overall denial."""
        result = engine.check_all(
            text="Email: user@example.com",
            actor="agent-1",
        )
        assert result["overall_allowed"] is False
        assert "pii" in result
        assert result["pii"].has_pii is True

    def test_external_communication_blocked(self, engine: PrivacyPolicyEngine) -> None:
        """External communication failure should cause overall denial."""
        result = engine.check_all(
            text="normal text",
            communication_direction="outbound",
            communication_url="http://localhost:8080/admin",
            actor="agent-1",
        )
        assert result["overall_allowed"] is False
        assert "external_communication" in result
        assert result["external_communication"].allowed is False

    def test_irreversible_action_blocked(self, engine: PrivacyPolicyEngine) -> None:
        """Irreversible action failure should cause overall denial."""
        result = engine.check_all(
            text="normal text",
            irreversible_action_category="delete",
            irreversible_action_target="file-123",
            actor="agent-1",
        )
        assert result["overall_allowed"] is False
        assert "irreversible_action" in result
        assert result["irreversible_action"].allowed is False

    def test_multiple_violations(self, engine: PrivacyPolicyEngine) -> None:
        """Multiple violations should all be reported."""
        result = engine.check_all(
            text="My API key is sk-abc123def456ghi789jkl012 and email is user@example.com",
            communication_direction="outbound",
            communication_url="http://localhost:8080/admin",
            irreversible_action_category="delete",
            irreversible_action_target="file-123",
            actor="agent-1",
        )
        assert result["overall_allowed"] is False
        assert "secrets" in result
        assert "pii" in result
        assert "external_communication" in result
        assert "irreversible_action" in result


# ======================================================================
# State transition tests
# ======================================================================


class TestStateTransitions:
    def test_transition_recorded(self, engine: PrivacyPolicyEngine) -> None:
        """Policy checks should record state transitions."""
        engine.check_external_communication(
            direction="outbound",
            url="https://api.example.com/data",
            has_encryption=True,
            has_authentication=True,
            actor="agent-1",
        )
        transitions = engine.get_transitions()
        assert len(transitions) >= 1
        t = transitions[0]
        assert t.policy_name == "external_communication.outbound"
        assert t.actor == "agent-1"
        assert t.allowed is True

    def test_transition_filter_by_policy(self, engine: PrivacyPolicyEngine) -> None:
        """Transitions should be filterable by policy name."""
        engine.check_external_communication(
            direction="outbound",
            url="https://api.example.com/data",
            actor="agent-1",
        )
        engine.check_irreversible_action(
            category="revoke",
            actor="agent-1",
            target="grant-123",
        )
        transitions = engine.get_transitions(policy_name="irreversible_action.revoke")
        assert len(transitions) >= 1
        for t in transitions:
            assert t.policy_name == "irreversible_action.revoke"

    def test_transition_filter_by_actor(self, engine: PrivacyPolicyEngine) -> None:
        """Transitions should be filterable by actor."""
        engine.check_external_communication(
            direction="outbound",
            url="https://api.example.com/data",
            actor="agent-42",
        )
        transitions = engine.get_transitions(actor="agent-42")
        assert len(transitions) >= 1
        for t in transitions:
            assert t.actor == "agent-42"

    def test_transition_before_after_state(self, engine: PrivacyPolicyEngine) -> None:
        """Transitions should record before and after state."""
        engine.check_irreversible_action(
            category="delete",
            actor="agent-1",
            target="file-123",
        )
        transitions = engine.get_transitions(policy_name="irreversible_action.delete")
        assert len(transitions) >= 1
        t = transitions[0]
        assert "category" in t.before_state
        assert "allowed" in t.after_state
        assert t.after_state["allowed"] is False

    def test_transition_persistence(self, engine_with_file_db: PrivacyPolicyEngine) -> None:
        """Transitions should persist across engine instances."""
        eng = engine_with_file_db
        eng.check_external_communication(
            direction="outbound",
            url="https://api.example.com/data",
            actor="agent-1",
        )
        eng.close()

        # Re-open the same database
        eng2 = PrivacyPolicyEngine(db_path=eng._db_path)
        transitions = eng2.get_transitions()
        assert len(transitions) >= 1
        eng2.close()


# ======================================================================
# Edge case tests
# ======================================================================


class TestEdgeCases:
    def test_empty_text(self, engine: PrivacyPolicyEngine) -> None:
        """Empty text should not trigger any detection."""
        result = engine.detect_secrets("")
        assert result.has_secrets is False
        result = engine.detect_pii("")
        assert result.has_pii is False

    def test_very_long_text(self, engine: PrivacyPolicyEngine) -> None:
        """Very long text should not cause errors."""
        text = "A" * 100_000
        result = engine.detect_secrets(text)
        assert result.has_secrets is False
        result = engine.detect_pii(text)
        assert result.has_pii is False

    def test_unicode_text(self, engine: PrivacyPolicyEngine) -> None:
        """Unicode text should not cause errors."""
        text = "こんにちは世界"
        result = engine.detect_secrets(text)
        assert result.has_secrets is False
        result = engine.detect_pii(text)
        assert result.has_pii is False

    def test_mixed_encoding(self, engine: PrivacyPolicyEngine) -> None:
        """Text with mixed encoding should not cause errors."""
        text = "Hello 世界 sk-abc123def456ghi789jkl012"
        result = engine.detect_secrets(text)
        assert result.has_secrets is True

    def test_no_transitions_on_disabled_policy(self) -> None:
        """Disabled policies should not record transitions."""
        config = PrivacyPolicyConfig(
            enable_secret_detection=False,
            enable_pii_detection=False,
            enable_external_communication_policy=False,
            enable_irreversible_action_policy=False,
        )
        eng = PrivacyPolicyEngine(db_path=":memory:", config=config)
        eng.check_all(
            text="sk-abc123def456ghi789jkl012",
            communication_direction="outbound",
            communication_url="http://localhost:8080",
            irreversible_action_category="delete",
            irreversible_action_target="file-123",
            actor="agent-1",
        )
        transitions = eng.get_transitions()
        assert len(transitions) == 0
        eng.close()

    def test_config_update(self, engine: PrivacyPolicyEngine) -> None:
        """Updating config should change behavior."""
        # Initially, secret detection is enabled
        result = engine.detect_secrets("sk-abc123def456ghi789jkl012")
        assert result.has_secrets is True

        # Disable secret detection
        new_config = PrivacyPolicyConfig(enable_secret_detection=False)
        engine.update_config(new_config)
        result = engine.detect_secrets("sk-abc123def456ghi789jkl012")
        assert result.has_secrets is False

    def test_custom_patterns(self) -> None:
        """Custom patterns should be usable."""
        import re
        custom_patterns = {
            "custom_secret": re.compile(r"\bCUSTOM_SECRET_\w+\b"),
        }
        eng = PrivacyPolicyEngine(
            db_path=":memory:",
            secret_patterns=custom_patterns,
        )
        result = eng.detect_secrets("My custom secret is CUSTOM_SECRET_abc123")
        assert result.has_secrets is True
        assert "custom_secret" in result.matched_patterns
        eng.close()

    def test_redact_with_custom_replacement(self, engine: PrivacyPolicyEngine) -> None:
        """Custom replacement string should be used."""
        text = "My key is sk-abc123def456ghi789jkl012"
        redacted = engine.redact_secrets(text, replacement="***")
        assert "***" in redacted
        assert "[REDACTED]" not in redacted

    def test_irreversible_action_cooldown(self, engine: PrivacyPolicyEngine) -> None:
        """Cooldown seconds should be reported."""
        result = engine.check_irreversible_action(
            category="delete",
            actor="agent-1",
            target="file-123",
        )
        assert result.cooldown_seconds > 0

    def test_irreversible_action_max_daily_count(self, engine: PrivacyPolicyEngine) -> None:
        """Max daily count should be reported."""
        result = engine.check_irreversible_action(
            category="transfer",
            actor="agent-1",
            target="capsule-123",
        )
        assert result.max_daily_count > 0

    def test_external_communication_requires_human_approval(self, engine: PrivacyPolicyEngine) -> None:
        """Require human approval flag should be reported."""
        result = engine.check_external_communication(
            direction="outbound",
            url="https://api.example.com/data",
            has_encryption=True,
            has_authentication=True,
        )
        assert result.requires_human_approval is False  # default config

    def test_irreversible_action_requires_backup(self, engine: PrivacyPolicyEngine) -> None:
        """Require backup flag should be reported for destructive actions."""
        result = engine.check_irreversible_action(
            category="delete",
            actor="agent-1",
            target="file-123",
        )
        assert result.requires_backup is True


# ======================================================================
# Fail-closed tests
# ======================================================================


class TestFailClosed:
    def test_secret_detection_fail_closed(self, engine: PrivacyPolicyEngine) -> None:
        """Secret detection should fail closed: if secrets are found, deny."""
        result = engine.detect_secrets("sk-abc123def456ghi789jkl012")
        assert result.has_secrets is True
        # The caller should deny based on this result

    def test_pii_detection_fail_closed(self, engine: PrivacyPolicyEngine) -> None:
        """PII detection should fail closed: if PII is found, deny."""
        result = engine.detect_pii("user@example.com")
        assert result.has_pii is True
        # The caller should deny based on this result

    def test_external_communication_fail_closed(self, engine: PrivacyPolicyEngine) -> None:
        """External communication should fail closed: deny on any violation."""
        result = engine.check_external_communication(
            direction="outbound",
            url="http://localhost:8080/admin",
            has_encryption=False,
            has_authentication=False,
        )
        assert result.allowed is False
        assert len(result.policy_violations) > 0

    def test_irreversible_action_fail_closed(self, engine: PrivacyPolicyEngine) -> None:
        """Irreversible action should fail closed: deny if not explicitly allowed."""
        result = engine.check_irreversible_action(
            category="delete",
            actor="agent-1",
            target="file-123",
        )
        assert result.allowed is False

    def test_unknown_category_fail_closed(self, engine: PrivacyPolicyEngine) -> None:
        """Unknown categories should fail closed (deny)."""
        result = engine.check_irreversible_action(
            category="nonexistent",
            actor="agent-1",
            target="something",
        )
        assert result.allowed is False

    def test_unknown_direction_fail_closed(self, engine: PrivacyPolicyEngine) -> None:
        """Unknown directions should fail closed (deny)."""
        result = engine.check_external_communication(
            direction="sideways",
            url="https://example.com",
        )
        assert result.allowed is False
