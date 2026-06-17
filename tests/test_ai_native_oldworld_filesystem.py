"""
Tests for the OldworldFilesystem adapter.
"""

import os
import tempfile
import shutil
import pytest

from src.agent_environment_lab.ai_native.oldworld_filesystem import (
    OldworldFilesystem,
    FileObject,
    FileScanResult,
)


@pytest.fixture
def temp_root():
    """Create a temporary directory with test files."""
    root = tempfile.mkdtemp()
    # Create some files and directories
    os.makedirs(os.path.join(root, "subdir"))
    os.makedirs(os.path.join(root, "empty_dir"))
    with open(os.path.join(root, "hello.txt"), "w") as f:
        f.write("Hello, World!")
    with open(os.path.join(root, "subdir", "nested.txt"), "w") as f:
        f.write("Nested content")
    with open(os.path.join(root, "subdir", "another.txt"), "w") as f:
        f.write("Another file")
    yield root
    shutil.rmtree(root)


class TestOldworldFilesystem:
    def test_init_valid_root(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        assert fs._root == os.path.abspath(temp_root)

    def test_init_invalid_root(self):
        with pytest.raises(NotADirectoryError):
            OldworldFilesystem("/nonexistent_path_xyz")

    def test_scan_all(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        result = fs.scan()
        assert result.total >= 3  # at least 3 files
        paths = [f.path for f in result.files]
        assert "hello.txt" in paths
        assert "subdir/nested.txt" in paths
        assert "subdir/another.txt" in paths

    def test_scan_with_pattern(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        result = fs.scan(pattern="*.txt")
        assert result.total >= 1
        paths = [f.path for f in result.files]
        assert "hello.txt" in paths

    def test_scan_with_max_files(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        result = fs.scan(max_files=2)
        assert result.total <= 2
        assert result.truncated is True or result.total == 2

    def test_read_text(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        content = fs.read_text("hello.txt")
        assert content == "Hello, World!"

    def test_read_text_nested(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        content = fs.read_text("subdir/nested.txt")
        assert content == "Nested content"

    def test_read_text_not_found(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        with pytest.raises(FileNotFoundError):
            fs.read_text("nonexistent.txt")

    def test_read_text_path_traversal_denied(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        with pytest.raises(PermissionError):
            fs.read_text("../outside.txt")

    def test_read_text_absolute_path_traversal_denied(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        with pytest.raises(PermissionError):
            fs.read_text("/etc/passwd")

    def test_read_text_max_bytes_exceeded(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        with pytest.raises(ValueError, match="exceeds max_bytes"):
            fs.read_text("hello.txt", max_bytes=5)

    def test_read_text_max_bytes_ok(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        content = fs.read_text("hello.txt", max_bytes=100)
        assert content == "Hello, World!"

    def test_stat_file(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        fo = fs.stat("hello.txt")
        assert fo.name == "hello.txt"
        assert fo.is_dir is False
        assert fo.size == len("Hello, World!")

    def test_stat_directory(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        fo = fs.stat("subdir")
        assert fo.name == "subdir"
        assert fo.is_dir is True

    def test_stat_not_found(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        with pytest.raises(FileNotFoundError):
            fs.stat("nonexistent")

    def test_hash_file_sha256(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        h = fs.hash_file("hello.txt", algorithm="sha256")
        assert isinstance(h, str)
        assert len(h) == 64  # sha256 hex digest length

    def test_hash_file_md5(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        h = fs.hash_file("hello.txt", algorithm="md5")
        assert isinstance(h, str)
        assert len(h) == 32

    def test_hash_file_invalid_algorithm(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        with pytest.raises(ValueError, match="Unsupported hash algorithm"):
            fs.hash_file("hello.txt", algorithm="invalid")

    def test_hash_file_not_found(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        with pytest.raises(FileNotFoundError):
            fs.hash_file("nonexistent.txt")

    def test_to_artifact_dict(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        artifact = fs.to_artifact_dict("hello.txt")
        assert "value" in artifact
        assert artifact["value"] == "Hello, World!"
        assert artifact["media_type"] == "text/plain"

    def test_scan_to_artifact_dicts(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        artifacts = fs.scan_to_artifact_dicts()
        assert len(artifacts) >= 3
        for a in artifacts:
            assert "path" in a
            assert "name" in a
            assert "is_dir" in a
            assert "size" in a
            assert "mtime" in a
            assert "mode" in a

    def test_path_traversal_dot_dot(self, temp_root):
        fs = OldworldFilesystem(temp_root)
        with pytest.raises(PermissionError):
            fs.read_text("subdir/../../etc/passwd")

    def test_path_traversal_symlink_outside(self, temp_root):
        # Create a symlink inside root that points outside
        outside_target = tempfile.mktemp()
        try:
            with open(outside_target, "w") as f:
                f.write("outside")
            link_path = os.path.join(temp_root, "evil_link")
            os.symlink(outside_target, link_path)
            fs = OldworldFilesystem(temp_root)
            # The symlink resolves to outside, so traversal should be denied
            with pytest.raises(PermissionError):
                fs.read_text("evil_link")
        finally:
            os.unlink(outside_target)
            if os.path.islink(link_path):
                os.unlink(link_path)
