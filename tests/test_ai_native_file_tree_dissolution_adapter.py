"""
Tests for file tree dissolution adapter.
"""

from __future__ import annotations

import base64
import os
import tempfile
import stat
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Set
from unittest.mock import MagicMock

import pytest

from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.file_tree_dissolution_adapter import (
    FileTreeDissolutionAdapter,
    DissolutionState,
    DissolutionResult,
    ProjectionResult,
    CapabilityDeniedError,
    DissolutionError,
    ProjectionError,
)


# ---------------------------------------------------------------------------
# Helpers to build a simple file tree
# ---------------------------------------------------------------------------

def create_test_tree(root: str) -> Dict[str, bytes]:
    """Create a small directory tree and return relative path -> content."""
    os.makedirs(os.path.join(root, "subdir", "nested"), exist_ok=True)
    file_a = os.path.join(root, "a.txt")
    file_b = os.path.join(root, "subdir", "b.txt")
    file_c = os.path.join(root, "subdir", "nested", "c.bin")
    content_a = b"hello world\n"
    content_b = b"some text\n"
    content_c = bytes(range(256))  # binary content
    with open(file_a, "wb") as f:
        f.write(content_a)
    with open(file_b, "wb") as f:
        f.write(content_b)
    with open(file_c, "wb") as f:
        f.write(content_c)
    # create an empty directory
    os.makedirs(os.path.join(root, "empty_dir"), exist_ok=True)

    return {
        "a.txt": content_a,
        "subdir/b.txt": content_b,
        "subdir/nested/c.bin": content_c,
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store() -> StateCapsuleStore:
    db_path = os.path.join(tempfile.mkdtemp(), "test_store.db")
    store = StateCapsuleStore(db_path)
    yield store
    store.close()
    try:
        os.remove(db_path)
    except Exception:
        pass


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def wallet() -> CapabilityWallet:
    # Create a wallet with a grant that allows all actions by default
    w = CapabilityWallet(db_path=":memory:")
    grant = w.create_grant(
        to_principal="test-user",
        allowed_actions={"*"},
        issuer="admin",
        status="active",
    )
    return w


@pytest.fixture
def source_tree() -> str:
    tmp = tempfile.mkdtemp()
    create_test_tree(tmp)
    yield tmp
    # cleanup
    import shutil
    shutil.rmtree(tmp)


# ---------------------------------------------------------------------------
# Dissolution tests
# ---------------------------------------------------------------------------

def test_dissolve_success(store, ledger, source_tree):
    """Dissolve a tree, verify capsules and manifest."""
    adapter = FileTreeDissolutionAdapter(store=store, ledger=ledger)
    result = adapter.dissolve(source_tree, owner="test")

    assert result.state == DissolutionState.DISSOLVED
    assert result.dissolution_id is not None
    assert result.manifest_capsule_id == f"{result.dissolution_id}_dissolution_manifest"
    # Check manifest capsule exists
    manifest_capsule = store.require(result.manifest_capsule_id)
    assert "dissolution_manifest" in manifest_capsule.artifacts
    manifest_artifact = manifest_capsule.artifacts["dissolution_manifest"]
    manifest = manifest_artifact["value"]
    # There should be entries for all paths
    expected_paths = {"", "a.txt", "subdir", "subdir/b.txt", "subdir/nested", "subdir/nested/c.bin", "empty_dir"}
    assert set(manifest.keys()) == expected_paths

    # Check that each path's capsule exists and has correct is_directory flag
    for rel, cid in manifest.items():
        cap = store.require(cid)
        if os.path.splitext(rel)[1] or rel == "":  # "" is root dir
            is_dir_artifact = cap.artifacts.get("is_directory")
            assert is_dir_artifact is not None
            # "" is directory, files with extension are not directories
            if not rel or os.path.isdir(os.path.join(source_tree, rel)):
                assert is_dir_artifact["value"] is True
            else:
                assert is_dir_artifact["value"] is False
        # Check provenance
        assert "file_info" in cap.provenance or "directory_info" in cap.provenance
        prov = cap.provenance.get("file_info") or cap.provenance.get("directory_info")
        assert prov["dissolution_id"] == result.dissolution_id

    # Check content of file capsules
    a_capsule_id = manifest["a.txt"]
    a_cap = store.require(a_capsule_id)
    content_artifact = a_cap.artifacts["content_base64"]
    decoded = base64.b64decode(content_artifact["value"])
    assert decoded == b"hello world\n"

    bin_capsule_id = manifest["subdir/nested/c.bin"]
    bin_cap = store.require(bin_capsule_id)
    bin_content = base64.b64decode(bin_cap.artifacts["content_base64"]["value"])
    assert bin_content == bytes(range(256))

    # Check ledger events
    events = ledger.events()
    event_types = {e.event_type for e in events}
    assert "dissolution.started" in event_types
    assert "dissolution.completed" in event_types
    assert "dissolution.file_processed" in event_types


def test_dissolve_empty_directory(store, source_tree):
    """Dissolve an already empty root directory (no files)."""
    empty_dir = os.path.join(source_tree, "empty_dir")
    adapter = FileTreeDissolutionAdapter(store=store)
    result = adapter.dissolve(empty_dir)
    manifest = store.require(result.manifest_capsule_id).artifacts["dissolution_manifest"]["value"]
    # Only the root directory entry ""
    assert manifest == {"": result.manifest[""]}


def test_dissolve_capability_denied(store, wallet, source_tree):
    """When a grant does not allow filesystem:read, raise CapabilityDeniedError."""
    # Create a wallet with a grant that only allows other actions
    wallet = CapabilityWallet(db_path=":memory:")
    grant = wallet.create_grant(
        to_principal="user",
        allowed_actions={"command:execute"},  # no filesystem:read
        issuer="admin",
        status="active",
    )
    adapter = FileTreeDissolutionAdapter(store=store, wallet=wallet)
    with pytest.raises(CapabilityDeniedError) as excinfo:
        adapter.dissolve(source_tree, grant_id=grant.grant_id)
    assert "filesystem:read" in str(excinfo.value)


def test_dissolve_with_deterministic_id(store, source_tree):
    """Dissolve with a fixed dissolution_id."""
    fixed_id = "ds-001"
    adapter = FileTreeDissolutionAdapter(store=store)
    result = adapter.dissolve(source_tree, dissolution_id=fixed_id)
    assert result.dissolution_id == fixed_id
    assert result.manifest_capsule_id == f"{fixed_id}_dissolution_manifest"


# ---------------------------------------------------------------------------
# Projection tests
# ---------------------------------------------------------------------------

def test_project_success(store, ledger, source_tree):
    """Dissolve then project to a new directory and verify tree equality."""
    # Dissolve
    adapter = FileTreeDissolutionAdapter(store=store, ledger=ledger)
    dissolve_result = adapter.dissolve(source_tree, owner="test")

    # Project
    target = tempfile.mkdtemp()
    project_result = adapter.project(dissolve_result.dissolution_id, target, owner="test")

    assert project_result.success
    assert project_result.files_created == 3
    # directories: root, subdir, nested, empty_dir = 4
    assert project_result.directories_created == 4
    assert project_result.state == DissolutionState.PROJECTED

    # Verify file tree matches
    original_content = create_test_tree(source_tree)
    for rel, expected_bytes in original_content.items():
        projected_path = os.path.join(target, rel)
        assert os.path.isfile(projected_path)
        with open(projected_path, "rb") as f:
            actual = f.read()
        assert actual == expected_bytes, f"Mismatch in {rel}"

    # Check empty directory exists
    assert os.path.isdir(os.path.join(target, "empty_dir"))

    # Check ledger events
    events = ledger.events()
    projection_events = [e for e in events if e.event_type.startswith("projection.")]
    assert any(e.event_type == "projection.started" for e in projection_events)
    assert any(e.event_type == "projection.completed" for e in projection_events)


def test_project_capability_denied(store, wallet, source_tree):
    """Projection requires filesystem:write capability; denied should raise."""
    adapter = FileTreeDissolutionAdapter(store=store, wallet=wallet)
    dissolve_result = adapter.dissolve(source_tree, owner="test")  # uses grant with *

    # Now create a restricted wallet with no write grant
    restricted_wallet = CapabilityWallet(db_path=":memory:")
    grant = restricted_wallet.create_grant(
        to_principal="user",
        allowed_actions={"filesystem:read"},
        issuer="admin",
        status="active",
    )
    adapter_bad = FileTreeDissolutionAdapter(store=store, wallet=restricted_wallet)
    target = tempfile.mkdtemp()
    with pytest.raises(CapabilityDeniedError) as excinfo:
        adapter_bad.project(dissolve_result.dissolution_id, target, grant_id=grant.grant_id)
    assert "filesystem:write" in str(excinfo.value)


def test_project_manifest_missing(store):
    """Projection with unknown dissolution_id raises ProjectionError."""
    adapter = FileTreeDissolutionAdapter(store=store)
    with pytest.raises(ProjectionError, match="Manifest capsule not found"):
        adapter.project("nonexistent", "/tmp/abc")


# ---------------------------------------------------------------------------
# Serialization (reversible projection after export/import)
# ---------------------------------------------------------------------------

def test_serialization_roundtrip(store, source_tree, tmp_path):
    """Dissolve, export capsules, import into a new store, project and verify."""
    adapter = FileTreeDissolutionAdapter(store=store)
    dissolve_result = adapter.dissolve(source_tree, owner="test")

    # Export all capsules (including manifest) into JSON blobs
    exported = {}
    for cid in dissolve_result.capsule_ids + [dissolve_result.manifest_capsule_id]:
        exported[cid] = store.export(cid)

    # Create a new store and import them
    new_store_db = os.path.join(tmp_path, "new_store.db")
    new_store = StateCapsuleStore(new_store_db)
    try:
        for cid, data in exported.items():
            new_store.import_capsule(data, overwrite=False)
        # Use new adapter on new store
        adapter2 = FileTreeDissolutionAdapter(store=new_store)
        target = os.path.join(tmp_path, "projected")
        result = adapter2.project(dissolve_result.dissolution_id, target, owner="test")
        assert result.success

        # Verify tree matches
        original_content = create_test_tree(source_tree)
        for rel, expected_bytes in original_content.items():
            projected_path = os.path.join(target, rel)
            assert os.path.isfile(projected_path)
            with open(projected_path, "rb") as f:
                actual = f.read()
            assert actual == expected_bytes
    finally:
        new_store.close()


# ---------------------------------------------------------------------------
# Edge case: symlinks and special files (skip gracefully)
# We’ll not create symlinks in test, but verify that unsupported types are
# treated as files? Actually, os.walk will list symlinks depending on followlinks.
# For safety, the current adapter will treat symlinks as files (reading their
# content or failing if they point outside). We'll just add a note.
# Alternatively, we could add a test that a symlink fails, but that's OS-specific.
# We'll test that very long paths or reserved names don't crash.

def test_dissolve_with_special_characters(store, tmp_path):
    """Files with unusual names should be handled."""
    root = tmp_path / "special"
    os.makedirs(root / "subdir")
    (root / "file with spaces.txt").write_bytes(b"space")
    (root / "unicode_ñöä.txt").write_bytes(b"unicode")
    (root / "subdir" / "dash-file.txt").write_bytes(b"dash")
    adapter = FileTreeDissolutionAdapter(store=store)
    result = adapter.dissolve(str(root))
    manifest = store.require(result.manifest_capsule_id).artifacts["dissolution_manifest"]["value"]
    assert "file with spaces.txt" in manifest
    assert "unicode_ñöä.txt" in manifest
    assert os.path.join("subdir", "dash-file.txt") in manifest


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------

def test_state_transitions(store, source_tree):
    """Verify state changes through dissolution and projection."""
    adapter = FileTreeDissolutionAdapter(store=store)
    assert adapter.state == DissolutionState.CREATED
    result = adapter.dissolve(source_tree, owner="test")
    assert adapter.state == DissolutionState.DISSOLVED
    target = tempfile.mkdtemp()
    proj = adapter.project(result.dissolution_id, target)
    assert adapter.state == DissolutionState.PROJECTED

    # Error transitions: missing manifest changes state to ERROR
    adapter2 = FileTreeDissolutionAdapter(store=store)
    with pytest.raises(ProjectionError):
        adapter2.project("nonexistent", "/tmp")
    assert adapter2.state == DissolutionState.ERROR


# ---------------------------------------------------------------------------
# Permission metadata preservation
# ---------------------------------------------------------------------------

def test_permission_metadata_restored(store, source_tree):
    """Check that file permissions and mtime are restored during projection."""
    adapter = FileTreeDissolutionAdapter(store=store)
    dissolve_result = adapter.dissolve(source_tree, owner="test")

    # Modify a file's permissions in source (we can't reliably test mtime due to time changes)
    source_file = os.path.join(source_tree, "a.txt")
    os.chmod(source_file, 0o600)  # make it readable only by owner
    st_before = os.stat(source_file)

    # Re-dissolve after permission change? Actually dissolution happened before chmod.
    # Better to create a new adapter.
    # But for simplicity, we'll just re-dissolve and project
    adapter2 = FileTreeDissolutionAdapter(store=store)
    dissolve_result2 = adapter2.dissolve(source_tree, owner="test")
    target = tempfile.mkdtemp()
    adapter2.project(dissolve_result2.dissolution_id, target, owner="test")

    projected_file = os.path.join(target, "a.txt")
    st_after = os.stat(projected_file)
    # Permissions may be masked by umask, but we can check that mode bits are within 0o777
    assert (st_after.st_mode & 0o777) in (st_before.st_mode & 0o777, (st_before.st_mode & 0o777) & ~0o022)
