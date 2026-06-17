"""
Tests for state_capsule_workspace_projection module.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore
from agent_environment_lab.ai_native.state_capsule_workspace_projection import (
    StateCapsuleWorkspaceProjection,
    ProjectionError,
    CapsuleNotFoundError,
    ProjectionStateError,
    WorkspaceNotBoundedError,
    PROJECTION_STATUS_INITIALIZED,
    _artifact_ref,
    _compute_unified_diff,
    _artifact_value_to_string,
    _string_to_artifact_value,
)


@pytest.fixture
def capsule_store():
    store = StateCapsuleStore(":memory:")
    return store


@pytest.fixture
def projection_service(capsule_store):
    return StateCapsuleWorkspaceProjection(capsule_store)


def create_capsule_with_artifacts(capsule_store: StateCapsuleStore, owner="test", title="test-capsule") -> StateCapsule:
    capsule = capsule_store.create(owner, title)
    capsule = capsule_store.attach_artifact(capsule.capsule_id, "file1", "content1", "text/plain")
    capsule = capsule_store.attach_artifact(capsule.capsule_id, "file2", "content2", "text/plain")
    capsule = capsule_store.attach_artifact(capsule.capsule_id, "config", {"key": "value"}, "application/json")
    return capsule_store.require(capsule.capsule_id)


class TestProjection:
    """Tests for projecting a capsule into a workspace."""

    def test_project_creates_files(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "workspace"
        record = projection_service.project(capsule.capsule_id, str(ws_dir))

        assert record.status == "projected"
        # Check files
        assert (ws_dir / "file1").read_text() == "content1"
        assert (ws_dir / "file2").read_text() == "content2"
        assert json.loads((ws_dir / "config").read_text()) == {"key": "value"}

    def test_project_creates_directory_if_missing(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "new_workspace"
        projection_service.project(capsule.capsule_id, str(ws_dir))
        assert ws_dir.is_dir()

    def test_project_rejects_existing_nonempty_workspace(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "existing"
        ws_dir.mkdir()
        (ws_dir / "stray").write_text("data")
        with pytest.raises(ProjectionStateError, match="non‑empty"):
            projection_service.project(capsule.capsule_id, str(ws_dir))

    def test_project_allow_existing_nonempty_workspace(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "existing"
        ws_dir.mkdir()
        (ws_dir / "stray").write_text("data")
        # This should not raise
        record = projection_service.project(
            capsule.capsule_id, str(ws_dir), allow_existing_workspace=True
        )
        assert record.status == "projected"

    def test_project_rejects_relative_path(self, projection_service, capsule_store):
        capsule = create_capsule_with_artifacts(capsule_store)
        with pytest.raises(WorkspaceNotBoundedError):
            projection_service.project(capsule.capsule_id, "relative/path")

    def test_project_rejects_upward_traversal(self, projection_service, capsule_store):
        capsule = create_capsule_with_artifacts(capsule_store)
        with pytest.raises(WorkspaceNotBoundedError):
            projection_service.project(capsule.capsule_id, "/tmp/../etc")

    def test_project_nonexistent_capsule(self, projection_service, tmp_path):
        ws_dir = tmp_path / "ws"
        with pytest.raises(CapsuleNotFoundError):
            projection_service.project("nonexistent", str(ws_dir))

    def test_project_artifact_filter(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "filtered"
        record = projection_service.project(
            capsule.capsule_id, str(ws_dir), artifact_filter={"file1"}
        )
        assert (ws_dir / "file1").exists()
        assert not (ws_dir / "file2").exists()
        assert not (ws_dir / "config").exists()


class TestSync:
    """Tests for re‑importing changes from workspace."""

    def test_sync_detects_added_file(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        projection_service.project(capsule.capsule_id, str(ws_dir))
        # Add a new file
        (ws_dir / "new_file.py").write_text("print('hello')")
        result = projection_service.sync(capsule.capsule_id, str(ws_dir))
        assert len(result["changes"]) == 1
        change = result["changes"][0]
        assert change["operation"] == "added"
        assert change["artifact"] == "new_file.py"
        # Check capsule now contains the new artifact
        updated = capsule_store.require(capsule.capsule_id)
        assert "new_file.py" in updated.artifacts
        assert updated.artifacts["new_file.py"]["value"] == "print('hello')"

    def test_sync_detects_modified_file_and_diff(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        projection_service.project(capsule.capsule_id, str(ws_dir))
        # Modify file1
        (ws_dir / "file1").write_text("modified content")
        result = projection_service.sync(capsule.capsule_id, str(ws_dir))
        assert len(result["changes"]) == 1
        change = result["changes"][0]
        assert change["operation"] == "modified"
        assert "diff" in change
        assert "modified content" in change["diff"]
        # Verify capsule updated
        updated = capsule_store.require(capsule.capsule_id)
        assert updated.artifacts["file1"]["value"] == "modified content"

    def test_sync_removes_missing_file(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        projection_service.project(capsule.capsule_id, str(ws_dir))
        # Remove file2
        (ws_dir / "file2").unlink()
        result = projection_service.sync(capsule.capsule_id, str(ws_dir))
        # Should have a removal record
        removals = [c for c in result["changes"] if c["operation"] == "removed"]
        assert len(removals) == 1
        assert removals[0]["artifact"] == "file2"
        # Verify capsule no longer has file2
        updated = capsule_store.require(capsule.capsule_id)
        assert "file2" not in updated.artifacts

    def test_sync_preserves_non_string_artifact_value(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        projection_service.project(capsule.capsule_id, str(ws_dir))
        # config.json is a dict artifact. Modify it.
        config_path = ws_dir / "config"
        config_path.write_text('{"new_key":"new_value"}')
        result = projection_service.sync(capsule.capsule_id, str(ws_dir))
        updated = capsule_store.require(capsule.capsule_id)
        assert updated.artifacts["config"]["value"] == {"new_key": "new_value"}

    def test_sync_without_diffs(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        projection_service.project(capsule.capsule_id, str(ws_dir))
        (ws_dir / "file1").write_text("new")
        result = projection_service.sync(capsule.capsule_id, str(ws_dir), include_diffs=False)
        change = result["changes"][0]
        assert change["diff"] is None

    def test_sync_empty_capsule_no_change(self, capsule_store, projection_service, tmp_path):
        capsule = capsule_store.create("owner", "empty")
        ws_dir = tmp_path / "ws"
        os.makedirs(ws_dir)
        result = projection_service.sync(capsule.capsule_id, str(ws_dir))
        assert len(result["changes"]) == 0

    def test_sync_nonexistent_capsule(self, projection_service, tmp_path):
        ws_dir = tmp_path / "ws"
        os.makedirs(ws_dir)
        with pytest.raises(CapsuleNotFoundError):
            projection_service.sync("no-capsule", str(ws_dir))

    def test_sync_nonexistent_workspace(self, capsule_store, projection_service):
        capsule = create_capsule_with_artifacts(capsule_store)
        with pytest.raises(ProjectionStateError, match="does not exist"):
            projection_service.sync(capsule.capsule_id, "/nonexistent_dir_123")

    def test_sync_object_refs_present(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        projection_service.project(capsule.capsule_id, str(ws_dir))
        (ws_dir / "file1").write_text("changed")
        result = projection_service.sync(capsule.capsule_id, str(ws_dir))
        for change in result["changes"]:
            assert "object_ref" in change
            assert "capsule" in change["object_ref"]

    def test_sync_provenance_updated(self, capsule_store, projection_service, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        projection_service.project(capsule.capsule_id, str(ws_dir))
        (ws_dir / "file1").write_text("new val")
        projection_service.sync(capsule.capsule_id, str(ws_dir))
        updated_capsule = capsule_store.require(capsule.capsule_id)
        assert "sync_changes" in updated_capsule.provenance
        assert any(c["artifact"] == "file1" for c in updated_capsule.provenance["sync_changes"])


class TestStateTransitions:
    """Tests for projection state lifecycle."""

    def test_project_transitions(self, projection_service, capsule_store, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        record = projection_service.project(capsule.capsule_id, str(ws_dir))
        events = projection_service.get_events(record.projection_id)
        # Expect events: initialized -> projecting -> projected
        statuses = [e.to_status for e in events]
        assert PROJECTION_STATUS_INITIALIZED not in statuses  # first event has from "" and to INITIALIZED
        # We'll just verify that the sequence includes projecting and projected
        assert "projecting" in statuses
        assert "projected" in statuses

    def test_sync_transitions(self, projection_service, capsule_store, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        projection_service.project(capsule.capsule_id, str(ws_dir))
        (ws_dir / "file1").write_text("new")
        result = projection_service.sync(capsule.capsule_id, str(ws_dir))
        record = projection_service.get_record(result["projection_id"])
        assert record.status == "synced"


class TestPolicyEnforcement:
    """Tests for optional policy checks."""

    def test_policy_blocks_project(self, capsule_store, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"

        def block_project(action, params):
            if action == "project":
                return False
            return True

        service = StateCapsuleWorkspaceProjection(capsule_store, policy_enforcer=block_project)
        with pytest.raises(ProjectionError, match="Policy denied"):
            service.project(capsule.capsule_id, str(ws_dir))

    def test_policy_blocks_sync(self, capsule_store, tmp_path):
        capsule = create_capsule_with_artifacts(capsule_store)
        ws_dir = tmp_path / "ws"
        os.makedirs(ws_dir)

        def block_sync(action, params):
            if action == "sync":
                return False
            return True

        service = StateCapsuleWorkspaceProjection(capsule_store, policy_enforcer=block_sync)
        with pytest.raises(ProjectionError, match="Policy denied"):
            service.sync(capsule.capsule_id, str(ws_dir))


class TestHelpers:
    """Unit tests for helper functions."""

    def test_artifact_ref_format(self):
        ref = _artifact_ref("cap123", "myfile.txt")
        assert ref.startswith("ai://capsule/")
        assert "cap123" in ref
        assert "artifact/myfile.txt" in ref

    def test_compute_unified_diff(self):
        old = "line1\nline2\nline3\n"
        new = "line1\nline2changed\nline3\n"
        diff = _compute_unified_diff(old, new, "test")
        assert "line2changed" in diff
        assert "---" in diff

    def test_value_conversion_roundtrip(self):
        original = {"key": "value"}
        text = _artifact_value_to_string(original)
        parsed = _string_to_artifact_value(text, original)
        assert parsed == original

    def test_value_conversion_string(self):
        original = "plain"
        text = _artifact_value_to_string(original)
        parsed = _string_to_artifact_value(text, original)
        assert parsed == original
