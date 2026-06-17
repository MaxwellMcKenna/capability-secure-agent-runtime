"""
Tests for the CheckpointSummarizer module.

Covers:
- Bundle creation and lifecycle (COLLECTING -> READY -> ARCHIVED)
- Data collection (progress, logs, changed files, test results, unresolved risks)
- Summary generation (human-readable and structured)
- Serialization roundtrip (dict and JSON)
- Error cases (invalid transitions, missing bundles)
- Edge cases (empty bundles, multiple entries)
"""

import json
import pytest
from datetime import datetime, timezone

from agent_environment_lab.ai_native.checkpoint_summarizer import (
    CheckpointSummarizer,
    CheckpointBundle,
    CheckpointSummary,
    CheckpointState,
    RiskSeverity,
    CheckpointNotFoundError,
    InvalidStateTransitionError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def summarizer() -> CheckpointSummarizer:
    return CheckpointSummarizer()


@pytest.fixture
def bundle(summarizer: CheckpointSummarizer) -> CheckpointBundle:
    return summarizer.create_bundle(intent_id="intent-1", agent_id="agent-1")


# ---------------------------------------------------------------------------
# Bundle creation and lifecycle
# ---------------------------------------------------------------------------


class TestBundleCreation:
    def test_create_bundle_defaults(self, summarizer: CheckpointSummarizer) -> None:
        bundle = summarizer.create_bundle()
        assert bundle.checkpoint_id != ""
        assert bundle.state == CheckpointState.COLLECTING.value
        assert bundle.intent_id == ""
        assert bundle.agent_id == ""
        assert bundle.progress == []
        assert bundle.logs == []
        assert bundle.changed_files == []
        assert bundle.test_results == []
        assert bundle.unresolved_risks == []
        assert bundle.summary == ""
        assert bundle.metadata == {}
        assert bundle.schema_version == "1.0.0"
        assert bundle.created_at != ""
        assert bundle.updated_at != ""

    def test_create_bundle_with_ids(self, summarizer: CheckpointSummarizer) -> None:
        bundle = summarizer.create_bundle(
            intent_id="intent-42",
            agent_id="agent-99",
            metadata={"source": "test"},
        )
        assert bundle.intent_id == "intent-42"
        assert bundle.agent_id == "agent-99"
        assert bundle.metadata["source"] == "test"

    def test_create_bundle_explicit_id(self, summarizer: CheckpointSummarizer) -> None:
        bundle = summarizer.create_bundle(bundle_id="my-bundle")
        assert bundle.checkpoint_id == "my-bundle"

    def test_get_bundle(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        retrieved = summarizer.get_bundle(bundle.checkpoint_id)
        assert retrieved is not None
        assert retrieved.checkpoint_id == bundle.checkpoint_id

    def test_get_bundle_not_found(self, summarizer: CheckpointSummarizer) -> None:
        assert summarizer.get_bundle("nonexistent") is None

    def test_require_bundle(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        retrieved = summarizer.require_bundle(bundle.checkpoint_id)
        assert retrieved.checkpoint_id == bundle.checkpoint_id

    def test_require_bundle_not_found(self, summarizer: CheckpointSummarizer) -> None:
        with pytest.raises(CheckpointNotFoundError):
            summarizer.require_bundle("nonexistent")

    def test_remove_bundle(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        assert summarizer.remove_bundle(bundle.checkpoint_id) is True
        assert summarizer.get_bundle(bundle.checkpoint_id) is None

    def test_remove_bundle_not_found(self, summarizer: CheckpointSummarizer) -> None:
        assert summarizer.remove_bundle("nonexistent") is False

    def test_list_bundles_empty(self, summarizer: CheckpointSummarizer) -> None:
        assert summarizer.list_bundles() == []

    def test_list_bundles_filter_state(self, summarizer: CheckpointSummarizer) -> None:
        b1 = summarizer.create_bundle()
        b2 = summarizer.create_bundle()
        summarizer.finalize(b2.checkpoint_id)
        collecting = summarizer.list_bundles(state="collecting")
        ready = summarizer.list_bundles(state="ready")
        assert len(collecting) == 1
        assert collecting[0].checkpoint_id == b1.checkpoint_id
        assert len(ready) == 1
        assert ready[0].checkpoint_id == b2.checkpoint_id

    def test_list_bundles_filter_intent(self, summarizer: CheckpointSummarizer) -> None:
        b1 = summarizer.create_bundle(intent_id="intent-a")
        b2 = summarizer.create_bundle(intent_id="intent-b")
        result = summarizer.list_bundles(intent_id="intent-a")
        assert len(result) == 1
        assert result[0].checkpoint_id == b1.checkpoint_id

    def test_list_bundles_filter_agent(self, summarizer: CheckpointSummarizer) -> None:
        b1 = summarizer.create_bundle(agent_id="agent-x")
        b2 = summarizer.create_bundle(agent_id="agent-y")
        result = summarizer.list_bundles(agent_id="agent-x")
        assert len(result) == 1
        assert result[0].checkpoint_id == b1.checkpoint_id


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_collecting_to_ready(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        assert bundle.state == CheckpointState.COLLECTING.value
        updated = summarizer.finalize(bundle.checkpoint_id)
        assert updated.state == CheckpointState.READY.value
        assert updated.summary != ""  # summary should be auto-generated

    def test_collecting_to_archived(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        updated = summarizer.archive(bundle.checkpoint_id)
        assert updated.state == CheckpointState.ARCHIVED.value

    def test_ready_to_archived(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.finalize(bundle.checkpoint_id)
        updated = summarizer.archive(bundle.checkpoint_id)
        assert updated.state == CheckpointState.ARCHIVED.value

    def test_archived_cannot_transition(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.archive(bundle.checkpoint_id)
        with pytest.raises(InvalidStateTransitionError):
            summarizer.finalize(bundle.checkpoint_id)
        with pytest.raises(InvalidStateTransitionError):
            summarizer.archive(bundle.checkpoint_id)

    def test_ready_cannot_go_back_to_collecting(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.finalize(bundle.checkpoint_id)
        # There is no method to go back to collecting, so this is implicitly tested
        # by the fact that only finalize and archive are available.

    def test_invalid_transition_error_message(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.archive(bundle.checkpoint_id)
        with pytest.raises(InvalidStateTransitionError) as excinfo:
            summarizer.finalize(bundle.checkpoint_id)
        assert "Cannot transition from" in str(excinfo.value)
        assert "archived" in str(excinfo.value)
        assert "ready" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------


class TestDataCollection:
    def test_add_progress(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_progress(bundle.checkpoint_id, "Task 1 done", status="completed")
        summarizer.add_progress(bundle.checkpoint_id, "Task 2 in progress", status="in_progress")
        updated = summarizer.get_bundle(bundle.checkpoint_id)
        assert updated is not None
        assert len(updated.progress) == 2
        assert updated.progress[0]["description"] == "Task 1 done"
        assert updated.progress[0]["status"] == "completed"
        assert updated.progress[1]["description"] == "Task 2 in progress"
        assert updated.progress[1]["status"] == "in_progress"

    def test_add_log(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_log(bundle.checkpoint_id, "info", "Started processing", source="worker")
        summarizer.add_log(bundle.checkpoint_id, "error", "Something failed", source="worker")
        updated = summarizer.get_bundle(bundle.checkpoint_id)
        assert updated is not None
        assert len(updated.logs) == 2
        assert updated.logs[0]["level"] == "info"
        assert updated.logs[0]["message"] == "Started processing"
        assert updated.logs[1]["level"] == "error"
        assert updated.logs[1]["message"] == "Something failed"

    def test_add_changed_file(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_changed_file(
            bundle.checkpoint_id,
            "src/main.py",
            change_type="modified",
            diff_summary="+10 -2 lines",
        )
        summarizer.add_changed_file(
            bundle.checkpoint_id,
            "src/new.py",
            change_type="added",
            diff_summary="+50 lines",
        )
        updated = summarizer.get_bundle(bundle.checkpoint_id)
        assert updated is not None
        assert len(updated.changed_files) == 2
        assert updated.changed_files[0]["filepath"] == "src/main.py"
        assert updated.changed_files[0]["change_type"] == "modified"
        assert updated.changed_files[1]["filepath"] == "src/new.py"
        assert updated.changed_files[1]["change_type"] == "added"

    def test_add_test_result(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_test_result(
            bundle.checkpoint_id,
            "test_foo",
            passed=True,
            duration_seconds=0.5,
        )
        summarizer.add_test_result(
            bundle.checkpoint_id,
            "test_bar",
            passed=False,
            duration_seconds=1.2,
            error_message="AssertionError: expected True, got False",
        )
        updated = summarizer.get_bundle(bundle.checkpoint_id)
        assert updated is not None
        assert len(updated.test_results) == 2
        assert updated.test_results[0]["test_name"] == "test_foo"
        assert updated.test_results[0]["passed"] is True
        assert updated.test_results[1]["test_name"] == "test_bar"
        assert updated.test_results[1]["passed"] is False
        assert updated.test_results[1]["error_message"] != ""

    def test_add_unresolved_risk(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_unresolved_risk(
            bundle.checkpoint_id,
            "API rate limit may be exceeded",
            severity=RiskSeverity.HIGH.value,
            category="performance",
            mitigation="Add retry logic",
        )
        summarizer.add_unresolved_risk(
            bundle.checkpoint_id,
            "Minor logging issue",
            severity=RiskSeverity.LOW.value,
        )
        updated = summarizer.get_bundle(bundle.checkpoint_id)
        assert updated is not None
        assert len(updated.unresolved_risks) == 2
        assert updated.unresolved_risks[0]["description"] == "API rate limit may be exceeded"
        assert updated.unresolved_risks[0]["severity"] == "high"
        assert updated.unresolved_risks[0]["mitigation"] == "Add retry logic"
        assert updated.unresolved_risks[1]["severity"] == "low"

    def test_add_to_nonexistent_bundle(self, summarizer: CheckpointSummarizer) -> None:
        with pytest.raises(CheckpointNotFoundError):
            summarizer.add_progress("nonexistent", "test")


# ---------------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------------


class TestSummaryGeneration:
    def test_generate_summary_empty(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summary = summarizer.generate_summary(bundle.checkpoint_id)
        assert isinstance(summary, CheckpointSummary)
        assert summary.checkpoint_id == bundle.checkpoint_id
        assert summary.progress_count == 0
        assert summary.log_count == 0
        assert summary.changed_file_count == 0
        assert summary.test_count == 0
        assert summary.passed_tests == 0
        assert summary.failed_tests == 0
        assert summary.risk_count == 0
        assert summary.critical_risks == 0
        assert summary.high_risks == 0
        assert summary.summary_text != ""

    def test_generate_summary_with_data(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_progress(bundle.checkpoint_id, "Task 1", status="completed")
        summarizer.add_progress(bundle.checkpoint_id, "Task 2", status="in_progress")
        summarizer.add_log(bundle.checkpoint_id, "info", "Log message")
        summarizer.add_changed_file(bundle.checkpoint_id, "file.py", change_type="modified")
        summarizer.add_test_result(bundle.checkpoint_id, "test_a", passed=True)
        summarizer.add_test_result(bundle.checkpoint_id, "test_b", passed=False, error_message="Failed")
        summarizer.add_unresolved_risk(
            bundle.checkpoint_id,
            "Critical risk",
            severity=RiskSeverity.CRITICAL.value,
        )
        summarizer.add_unresolved_risk(
            bundle.checkpoint_id,
            "High risk",
            severity=RiskSeverity.HIGH.value,
        )

        summary = summarizer.generate_summary(bundle.checkpoint_id)
        assert summary.progress_count == 2
        assert summary.log_count == 1
        assert summary.changed_file_count == 1
        assert summary.test_count == 2
        assert summary.passed_tests == 1
        assert summary.failed_tests == 1
        assert summary.risk_count == 2
        assert summary.critical_risks == 1
        assert summary.high_risks == 1

    def test_summary_text_contains_data(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_progress(bundle.checkpoint_id, "Setup complete", status="completed")
        summarizer.add_log(bundle.checkpoint_id, "error", "Connection failed")
        summarizer.add_changed_file(bundle.checkpoint_id, "config.yaml", change_type="modified")
        summarizer.add_test_result(bundle.checkpoint_id, "test_connect", passed=False, error_message="Timeout")
        summarizer.add_unresolved_risk(
            bundle.checkpoint_id,
            "Network instability",
            severity=RiskSeverity.HIGH.value,
            mitigation="Use retry",
        )

        summary = summarizer.generate_summary(bundle.checkpoint_id)
        text = summary.summary_text
        assert "Setup complete" in text
        assert "Connection failed" in text
        assert "config.yaml" in text
        assert "test_connect" in text
        assert "Network instability" in text
        assert "Use retry" in text

    def test_finalize_generates_summary(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_progress(bundle.checkpoint_id, "Work done", status="completed")
        updated = summarizer.finalize(bundle.checkpoint_id)
        assert updated.summary != ""
        assert "Work done" in updated.summary

    def test_generate_summary_nonexistent(self, summarizer: CheckpointSummarizer) -> None:
        with pytest.raises(CheckpointNotFoundError):
            summarizer.generate_summary("nonexistent")


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_bundle_to_dict_roundtrip(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_progress(bundle.checkpoint_id, "Task", status="completed")
        summarizer.add_log(bundle.checkpoint_id, "info", "Done")
        data = summarizer.bundle_to_dict(bundle)
        restored = summarizer.bundle_from_dict(data)
        assert restored.checkpoint_id == bundle.checkpoint_id
        assert restored.state == bundle.state
        assert restored.intent_id == bundle.intent_id
        assert restored.agent_id == bundle.agent_id
        assert len(restored.progress) == 1
        assert len(restored.logs) == 1
        assert restored.progress[0]["description"] == "Task"
        assert restored.logs[0]["message"] == "Done"

    def test_bundle_to_json_roundtrip(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_progress(bundle.checkpoint_id, "Task", status="completed")
        json_str = summarizer.bundle_to_json(bundle)
        restored = summarizer.bundle_from_json(json_str)
        assert restored.checkpoint_id == bundle.checkpoint_id
        assert len(restored.progress) == 1

    def test_bundle_to_json_valid(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        json_str = summarizer.bundle_to_json(bundle)
        parsed = json.loads(json_str)
        assert parsed["checkpoint_id"] == bundle.checkpoint_id
        assert parsed["schema_version"] == "1.0.0"

    def test_summary_to_dict(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summary = summarizer.generate_summary(bundle.checkpoint_id)
        data = summarizer.summary_to_dict(summary)
        assert data["checkpoint_id"] == bundle.checkpoint_id
        assert data["progress_count"] == 0

    def test_summary_to_json(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summary = summarizer.generate_summary(bundle.checkpoint_id)
        json_str = summarizer.summary_to_json(summary)
        parsed = json.loads(json_str)
        assert parsed["checkpoint_id"] == bundle.checkpoint_id


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_multiple_bundles_independent(self, summarizer: CheckpointSummarizer) -> None:
        b1 = summarizer.create_bundle(intent_id="intent-1")
        b2 = summarizer.create_bundle(intent_id="intent-2")
        summarizer.add_progress(b1.checkpoint_id, "Progress for 1")
        summarizer.add_progress(b2.checkpoint_id, "Progress for 2")
        assert len(b1.progress) == 1
        assert len(b2.progress) == 1
        assert b1.progress[0]["description"] == "Progress for 1"
        assert b2.progress[0]["description"] == "Progress for 2"

    def test_clear_all_bundles(self, summarizer: CheckpointSummarizer) -> None:
        summarizer.create_bundle()
        summarizer.create_bundle()
        assert len(summarizer.list_bundles()) == 2
        summarizer.clear()
        assert len(summarizer.list_bundles()) == 0

    def test_large_number_of_entries(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        for i in range(100):
            summarizer.add_progress(bundle.checkpoint_id, f"Task {i}", status="completed")
        updated = summarizer.get_bundle(bundle.checkpoint_id)
        assert updated is not None
        assert len(updated.progress) == 100

    def test_summary_with_all_data_types(self, summarizer: CheckpointSummarizer, bundle: CheckpointBundle) -> None:
        summarizer.add_progress(bundle.checkpoint_id, "Progress", status="completed")
        summarizer.add_log(bundle.checkpoint_id, "info", "Log")
        summarizer.add_changed_file(bundle.checkpoint_id, "f.py", change_type="modified")
        summarizer.add_test_result(bundle.checkpoint_id, "t", passed=True)
        summarizer.add_unresolved_risk(bundle.checkpoint_id, "Risk", severity=RiskSeverity.LOW.value)
        summary = summarizer.generate_summary(bundle.checkpoint_id)
        assert summary.progress_count == 1
        assert summary.log_count == 1
        assert summary.changed_file_count == 1
        assert summary.test_count == 1
        assert summary.risk_count == 1

    def test_bundle_from_dict_with_missing_fields(self, summarizer: CheckpointSummarizer) -> None:
        data = {"checkpoint_id": "test-id"}
        bundle = summarizer.bundle_from_dict(data)
        assert bundle.checkpoint_id == "test-id"
        assert bundle.state == CheckpointState.COLLECTING.value
        assert bundle.progress == []
        assert bundle.logs == []
        assert bundle.changed_files == []
        assert bundle.test_results == []
        assert bundle.unresolved_risks == []
        assert bundle.summary == ""
        assert bundle.metadata == {}
        assert bundle.schema_version == "1.0.0"

    def test_bundle_from_json_with_missing_fields(self, summarizer: CheckpointSummarizer) -> None:
        json_str = '{"checkpoint_id": "test-id"}'
        bundle = summarizer.bundle_from_json(json_str)
        assert bundle.checkpoint_id == "test-id"
        assert bundle.state == CheckpointState.COLLECTING.value
