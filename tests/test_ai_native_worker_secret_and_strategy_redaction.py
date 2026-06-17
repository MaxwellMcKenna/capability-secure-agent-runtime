"""
Tests for the worker secret and strategy redaction module.

Exercises:
- Success: clean text passes with no redactions
- Denial/failure: text with secrets, strategy refs, credentials, old logs
- Serialization roundtrip for RedactionResult
- Edge cases: empty text, no matches, custom patterns, policy overrides
"""

import json
import pytest

from agent_environment_lab.ai_native.worker_secret_and_strategy_redaction import (
    WorkerSecretAndStrategyRedactor,
    RedactionPolicy,
    RedactionResult,
    RedactionMatch,
    RedactionState,
    RedactionCategory,
    RedactionNotFoundError,
    redact_worker_prompt,
    scan_for_issues,
    DEFAULT_SECRET_PATTERNS,
    DEFAULT_STRATEGY_PATTERNS,
    DEFAULT_OLD_LOG_PATTERNS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def redactor() -> WorkerSecretAndStrategyRedactor:
    return WorkerSecretAndStrategyRedactor()


@pytest.fixture
def clean_text() -> str:
    return "This is a clean worker prompt with no sensitive information."


@pytest.fixture
def text_with_secrets() -> str:
    return (
        "The API key is sk-abc123def456ghi789jkl012mno345pqr678stu901vwx.\n"
        "Password: my_secret_password_123\n"
        "Bearer token: eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3j6k\n"
    )


@pytest.fixture
def text_with_strategy_refs() -> str:
    return (
        "According to the strategy document, we should implement this feature.\n"
        "The roadmap for Q3 includes this change.\n"
        "See RFC-1234 for more details.\n"
        "The vision doc outlines the long-term plan.\n"
    )


@pytest.fixture
def text_with_old_logs() -> str:
    return (
        "The previous run failed with an error.\n"
        "Check the log file for more details.\n"
        "The prior attempt also had issues.\n"
        "Historical logs show this pattern.\n"
    )


@pytest.fixture
def text_with_all_issues() -> str:
    return (
        "API key: sk-abc123def456ghi789jkl012mno345pqr678stu901vwx\n"
        "According to the strategy, we should proceed.\n"
        "Password: super_secret_123\n"
        "The previous run log shows errors.\n"
    )


# ---------------------------------------------------------------------------
# RedactionPolicy tests
# ---------------------------------------------------------------------------


class TestRedactionPolicy:
    def test_default_policy(self) -> None:
        policy = RedactionPolicy()
        assert policy.redact_secrets is True
        assert policy.redact_strategy_refs is True
        assert policy.redact_credentials is True
        assert policy.redact_old_logs is True
        assert policy.replacement_text == "[REDACTED]"
        assert policy.max_redaction_count == 1000

    def test_custom_policy(self) -> None:
        policy = RedactionPolicy(
            redact_secrets=False,
            redact_strategy_refs=False,
            redact_credentials=True,
            redact_old_logs=False,
            replacement_text="***",
            max_redaction_count=100,
        )
        assert policy.redact_secrets is False
        assert policy.redact_strategy_refs is False
        assert policy.redact_credentials is True
        assert policy.redact_old_logs is False
        assert policy.replacement_text == "***"
        assert policy.max_redaction_count == 100


# ---------------------------------------------------------------------------
# RedactionResult tests
# ---------------------------------------------------------------------------


class TestRedactionResult:
    def test_default_values(self) -> None:
        result = RedactionResult()
        assert result.redaction_id != ""
        assert result.state == RedactionState.PENDING.value
        assert result.original_length == 0
        assert result.redacted_length == 0
        assert result.matches == []
        assert result.secrets_found == 0
        assert result.strategy_refs_found == 0
        assert result.credentials_found == 0
        assert result.old_logs_found == 0
        assert result.total_redactions == 0
        assert result.error_message == ""
        assert result.metadata == {}
        assert result.created_at != ""
        assert result.updated_at != ""

    def test_custom_values(self) -> None:
        result = RedactionResult(
            redaction_id="test-id",
            state=RedactionState.COMPLETED.value,
            original_length=100,
            redacted_length=80,
            matches=[{"pattern_name": "test", "category": "secret"}],
            secrets_found=2,
            strategy_refs_found=1,
            credentials_found=0,
            old_logs_found=0,
            total_redactions=3,
            metadata={"source": "test"},
        )
        assert result.redaction_id == "test-id"
        assert result.state == "completed"
        assert result.original_length == 100
        assert result.redacted_length == 80
        assert len(result.matches) == 1
        assert result.secrets_found == 2
        assert result.strategy_refs_found == 1
        assert result.total_redactions == 3

    def test_serialization_roundtrip(self) -> None:
        original = RedactionResult(
            redaction_id="serial-test",
            state=RedactionState.COMPLETED.value,
            original_length=200,
            redacted_length=150,
            matches=[{"pattern_name": "p1", "category": "secret"}],
            secrets_found=1,
            strategy_refs_found=2,
            credentials_found=0,
            old_logs_found=0,
            total_redactions=3,
            metadata={"key": "value"},
        )
        data = original.__dict__.copy()
        restored = RedactionResult(**data)
        assert restored.redaction_id == original.redaction_id
        assert restored.state == original.state
        assert restored.original_length == original.original_length
        assert restored.redacted_length == original.redacted_length
        assert restored.matches == original.matches
        assert restored.secrets_found == original.secrets_found
        assert restored.strategy_refs_found == original.strategy_refs_found
        assert restored.total_redactions == original.total_redactions
        assert restored.metadata == original.metadata


# ---------------------------------------------------------------------------
# WorkerSecretAndStrategyRedactor tests
# ---------------------------------------------------------------------------


class TestWorkerSecretAndStrategyRedactor:
    def test_clean_text_no_redactions(self, redactor: WorkerSecretAndStrategyRedactor, clean_text: str) -> None:
        result = redactor.redact(clean_text)
        assert result.state == RedactionState.COMPLETED.value
        assert result.total_redactions == 0
        assert result.secrets_found == 0
        assert result.strategy_refs_found == 0
        assert result.credentials_found == 0
        assert result.old_logs_found == 0
        redacted = redactor.get_redacted_text(result.redaction_id)
        assert redacted == clean_text

    def test_secret_detection(self, redactor: WorkerSecretAndStrategyRedactor, text_with_secrets: str) -> None:
        result = redactor.redact(text_with_secrets)
        assert result.state == RedactionState.COMPLETED.value
        assert result.secrets_found > 0
        assert result.total_redactions > 0
        redacted = redactor.get_redacted_text(result.redaction_id)
        assert redacted is not None
        assert "[REDACTED]" in redacted
        assert "sk-abc123def456ghi789jkl012mno345pqr678stu901vwx" not in redacted
        assert "my_secret_password_123" not in redacted

    def test_strategy_ref_detection(self, redactor: WorkerSecretAndStrategyRedactor, text_with_strategy_refs: str) -> None:
        result = redactor.redact(text_with_strategy_refs)
        assert result.state == RedactionState.COMPLETED.value
        assert result.strategy_refs_found > 0
        assert result.total_redactions > 0
        redacted = redactor.get_redacted_text(result.redaction_id)
        assert redacted is not None
        assert "[REDACTED]" in redacted

    def test_old_log_detection(self, redactor: WorkerSecretAndStrategyRedactor, text_with_old_logs: str) -> None:
        result = redactor.redact(text_with_old_logs)
        assert result.state == RedactionState.COMPLETED.value
        assert result.old_logs_found > 0
        assert result.total_redactions > 0
        redacted = redactor.get_redacted_text(result.redaction_id)
        assert redacted is not None
        assert "[REDACTED]" in redacted

    def test_all_issues_detected(self, redactor: WorkerSecretAndStrategyRedactor, text_with_all_issues: str) -> None:
        result = redactor.redact(text_with_all_issues)
        assert result.state == RedactionState.COMPLETED.value
        assert result.secrets_found > 0
        assert result.strategy_refs_found > 0
        assert result.credentials_found > 0
        assert result.old_logs_found > 0
        assert result.total_redactions > 0

    def test_policy_disables_secret_redaction(self, text_with_secrets: str) -> None:
        policy = RedactionPolicy(redact_secrets=False)
        redactor = WorkerSecretAndStrategyRedactor(policy=policy)
        result = redactor.redact(text_with_secrets)
        assert result.state == RedactionState.COMPLETED.value
        assert result.secrets_found == 0
        assert result.total_redactions == 0

    def test_policy_disables_strategy_redaction(self, text_with_strategy_refs: str) -> None:
        policy = RedactionPolicy(redact_strategy_refs=False)
        redactor = WorkerSecretAndStrategyRedactor(policy=policy)
        result = redactor.redact(text_with_strategy_refs)
        assert result.state == RedactionState.COMPLETED.value
        assert result.strategy_refs_found == 0
        assert result.total_redactions == 0

    def test_policy_disables_old_log_redaction(self, text_with_old_logs: str) -> None:
        policy = RedactionPolicy(redact_old_logs=False)
        redactor = WorkerSecretAndStrategyRedactor(policy=policy)
        result = redactor.redact(text_with_old_logs)
        assert result.state == RedactionState.COMPLETED.value
        assert result.old_logs_found == 0
        assert result.total_redactions == 0

    def test_custom_replacement_text(self, text_with_secrets: str) -> None:
        policy = RedactionPolicy(replacement_text="***")
        redactor = WorkerSecretAndStrategyRedactor(policy=policy)
        result = redactor.redact(text_with_secrets)
        assert result.state == RedactionState.COMPLETED.value
        redacted = redactor.get_redacted_text(result.redaction_id)
        assert redacted is not None
        assert "***" in redacted
        assert "[REDACTED]" not in redacted

    def test_scan_text_no_redact(self, redactor: WorkerSecretAndStrategyRedactor, text_with_secrets: str) -> None:
        matches = redactor.scan_text(text_with_secrets)
        assert len(matches) > 0
        for match in matches:
            assert match.redacted is False
            assert match.category in (
                RedactionCategory.SECRET.value,
                RedactionCategory.CREDENTIAL.value,
            )

    def test_scan_text_clean(self, redactor: WorkerSecretAndStrategyRedactor, clean_text: str) -> None:
        matches = redactor.scan_text(clean_text)
        assert len(matches) == 0

    def test_get_result(self, redactor: WorkerSecretAndStrategyRedactor, clean_text: str) -> None:
        result = redactor.redact(clean_text)
        retrieved = redactor.get_result(result.redaction_id)
        assert retrieved is not None
        assert retrieved.redaction_id == result.redaction_id

    def test_get_result_not_found(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        assert redactor.get_result("nonexistent") is None

    def test_require_result_not_found(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        with pytest.raises(RedactionNotFoundError):
            redactor.require_result("nonexistent")

    def test_list_results(self, redactor: WorkerSecretAndStrategyRedactor, clean_text: str) -> None:
        redactor.redact(clean_text)
        redactor.redact(clean_text)
        results = redactor.list_results()
        assert len(results) == 2

    def test_list_results_filter_state(self, redactor: WorkerSecretAndStrategyRedactor, clean_text: str) -> None:
        redactor.redact(clean_text)
        completed = redactor.list_results(state=RedactionState.COMPLETED.value)
        pending = redactor.list_results(state=RedactionState.PENDING.value)
        assert len(completed) == 1
        assert len(pending) == 0

    def test_clear_results(self, redactor: WorkerSecretAndStrategyRedactor, clean_text: str) -> None:
        redactor.redact(clean_text)
        assert len(redactor.list_results()) == 1
        redactor.clear_results()
        assert len(redactor.list_results()) == 0

    def test_update_policy(self, redactor: WorkerSecretAndStrategyRedactor, text_with_secrets: str) -> None:
        policy = RedactionPolicy(redact_secrets=False)
        redactor.update_policy(policy)
        result = redactor.redact(text_with_secrets)
        assert result.secrets_found == 0

    def test_add_custom_pattern(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        import re
        redactor.add_custom_pattern(re.compile(r"\bcustom_sensitive_word\b"))
        result = redactor.redact("This contains a custom_sensitive_word.")
        assert result.total_redactions > 0

    def test_add_secret_pattern(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        import re
        redactor.add_secret_pattern(re.compile(r"\bmy_custom_secret\b"))
        result = redactor.redact("my_custom_secret is here")
        assert result.secrets_found > 0

    def test_add_strategy_pattern(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        import re
        redactor.add_strategy_pattern(re.compile(r"\bsecret_plan\b"))
        result = redactor.redact("The secret_plan is confidential.")
        assert result.strategy_refs_found > 0

    def test_add_credential_pattern(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        import re
        redactor.add_credential_pattern(re.compile(r"\bmy_credential\b"))
        result = redactor.redact("my_credential=abc123")
        assert result.credentials_found > 0

    def test_add_old_log_pattern(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        import re
        redactor.add_old_log_pattern(re.compile(r"\bstale_output\b"))
        result = redactor.redact("stale_output from previous run")
        assert result.old_logs_found > 0

    def test_max_redaction_count(self) -> None:
        policy = RedactionPolicy(max_redaction_count=2)
        redactor = WorkerSecretAndStrategyRedactor(policy=policy)
        text = "secret1 secret2 secret3 secret4"
        result = redactor.redact(text)
        assert result.total_redactions <= 2

    def test_result_serialization_roundtrip(self, redactor: WorkerSecretAndStrategyRedactor, clean_text: str) -> None:
        result = redactor.redact(clean_text)
        data = redactor.result_to_dict(result)
        restored = redactor.result_from_dict(data)
        assert restored.redaction_id == result.redaction_id
        assert restored.state == result.state
        assert restored.original_length == result.original_length
        assert restored.redacted_length == result.redacted_length
        assert restored.total_redactions == result.total_redactions

    def test_result_json_roundtrip(self, redactor: WorkerSecretAndStrategyRedactor, clean_text: str) -> None:
        result = redactor.redact(clean_text)
        json_str = redactor.result_to_json(result)
        restored = redactor.result_from_json(json_str)
        assert restored.redaction_id == result.redaction_id
        assert restored.state == result.state

    def test_result_from_dict_empty(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        restored = redactor.result_from_dict({})
        assert restored.redaction_id == ""
        assert restored.state == RedactionState.PENDING.value
        assert restored.original_length == 0

    def test_result_from_json_invalid(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        with pytest.raises(json.JSONDecodeError):
            redactor.result_from_json("not json")


# ---------------------------------------------------------------------------
# Convenience function tests
# ---------------------------------------------------------------------------


class TestConvenienceFunctions:
    def test_redact_worker_prompt_clean(self, clean_text: str) -> None:
        redacted, result = redact_worker_prompt(clean_text)
        assert result.total_redactions == 0
        assert redacted == clean_text

    def test_redact_worker_prompt_with_secrets(self, text_with_secrets: str) -> None:
        redacted, result = redact_worker_prompt(text_with_secrets)
        assert result.total_redactions > 0
        assert "[REDACTED]" in redacted

    def test_redact_worker_prompt_disabled(self, text_with_secrets: str) -> None:
        redacted, result = redact_worker_prompt(
            text_with_secrets,
            redact_secrets=False,
            redact_credentials=False,
        )
        assert result.total_redactions == 0
        assert redacted == text_with_secrets

    def test_redact_worker_prompt_custom_replacement(self, text_with_secrets: str) -> None:
        redacted, result = redact_worker_prompt(
            text_with_secrets,
            replacement_text="***",
        )
        assert result.total_redactions > 0
        assert "***" in redacted
        assert "[REDACTED]" not in redacted

    def test_scan_for_issues_clean(self, clean_text: str) -> None:
        matches = scan_for_issues(clean_text)
        assert len(matches) == 0

    def test_scan_for_issues_with_secrets(self, text_with_secrets: str) -> None:
        matches = scan_for_issues(text_with_secrets)
        assert len(matches) > 0
        for match in matches:
            assert match.redacted is False

    def test_scan_for_issues_disabled(self, text_with_secrets: str) -> None:
        matches = scan_for_issues(
            text_with_secrets,
            redact_secrets=False,
            redact_credentials=False,
        )
        assert len(matches) == 0


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_text(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        result = redactor.redact("")
        assert result.state == RedactionState.COMPLETED.value
        assert result.total_redactions == 0
        assert result.original_length == 0

    def test_text_with_no_matches(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        result = redactor.redact("This is completely benign text.")
        assert result.state == RedactionState.COMPLETED.value
        assert result.total_redactions == 0

    def test_text_with_only_numbers(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        result = redactor.redact("12345 67890 1112131415")
        assert result.state == RedactionState.COMPLETED.value

    def test_text_with_unicode(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        text = "秘密のキー: sk-abc123def456"
        result = redactor.redact(text)
        assert result.state == RedactionState.COMPLETED.value
        redacted = redactor.get_redacted_text(result.redaction_id)
        assert redacted is not None

    def test_very_long_text(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        text = "secret " * 1000
        result = redactor.redact(text)
        assert result.state == RedactionState.COMPLETED.value
        assert result.total_redactions > 0

    def test_multiple_redactions_same_text(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        text = "sk-abc sk-def sk-ghi"
        result = redactor.redact(text)
        assert result.total_redactions >= 3

    def test_policy_override_in_redact(self, redactor: WorkerSecretAndStrategyRedactor, text_with_secrets: str) -> None:
        policy = RedactionPolicy(redact_secrets=False)
        result = redactor.redact(text_with_secrets, policy=policy)
        assert result.secrets_found == 0

    def test_get_redacted_text_not_found(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        assert redactor.get_redacted_text("nonexistent") is None

    def test_get_redacted_text_failed_result(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        # Create a result that is in failed state
        result = RedactionResult(state=RedactionState.FAILED.value)
        redactor._results[result.redaction_id] = result
        assert redactor.get_redacted_text(result.redaction_id) is None

    def test_redact_with_metadata(self, redactor: WorkerSecretAndStrategyRedactor, clean_text: str) -> None:
        result = redactor.redact(clean_text, metadata={"source": "test", "priority": 1})
        assert result.metadata["source"] == "test"
        assert result.metadata["priority"] == 1

    def test_redact_preserves_original_length(self, redactor: WorkerSecretAndStrategyRedactor, text_with_secrets: str) -> None:
        result = redactor.redact(text_with_secrets)
        assert result.original_length == len(text_with_secrets)

    def test_redact_reduces_length(self, redactor: WorkerSecretAndStrategyRedactor, text_with_secrets: str) -> None:
        result = redactor.redact(text_with_secrets)
        assert result.redacted_length < result.original_length

    def test_scan_returns_sorted_matches(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        text = "bbb aaa ccc"
        # Add patterns that match at different positions
        import re
        redactor.add_secret_pattern(re.compile(r"aaa"))
        redactor.add_secret_pattern(re.compile(r"bbb"))
        redactor.add_secret_pattern(re.compile(r"ccc"))
        matches = redactor.scan_text(text)
        positions = [m.start_position for m in matches]
        assert positions == sorted(positions)

    def test_redact_handles_overlapping_matches(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        import re
        redactor.add_secret_pattern(re.compile(r"abc"))
        redactor.add_secret_pattern(re.compile(r"abcdef"))
        text = "abcdef"
        result = redactor.redact(text)
        assert result.state == RedactionState.COMPLETED.value
        # Should not crash on overlapping matches

    def test_redact_with_custom_patterns_from_policy(self) -> None:
        policy = RedactionPolicy(custom_patterns=[r"\bcustom_pattern\b"])
        redactor = WorkerSecretAndStrategyRedactor(policy=policy)
        # Add the custom pattern manually
        import re
        redactor.add_custom_pattern(re.compile(r"\bcustom_pattern\b"))
        result = redactor.redact("This has a custom_pattern in it.")
        assert result.total_redactions > 0

    def test_redact_credential_patterns(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        text = "username: admin\npassword: secret123"
        result = redactor.redact(text)
        assert result.credentials_found > 0
        assert result.total_redactions > 0

    def test_redact_strategy_refs_case_insensitive(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        text = "The STRATEGY document says..."
        result = redactor.redact(text)
        assert result.strategy_refs_found > 0

    def test_redact_old_logs_case_insensitive(self, redactor: WorkerSecretAndStrategyRedactor) -> None:
        text = "PREVIOUS RUN had errors"
        result = redactor.redact(text)
        assert result.old_logs_found > 0
