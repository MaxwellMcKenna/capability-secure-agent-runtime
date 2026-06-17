"""
Oldworld filesystem adapter: read-only filesystem affordance adapter.

Provides a root-scoped, read-only interface to the local filesystem,
emitting StateCapsule-compatible artifact dicts. Cannot read outside root.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat as stat_module
from dataclasses import dataclass, field, asdict
from typing import Any, Iterator


@dataclass
class FileObject:
    """Represents a file or directory entry."""

    path: str
    name: str
    is_dir: bool
    size: int
    mtime: float
    mode: int


@dataclass
class FileScanResult:
    """Result of a scan operation."""

    files: list[FileObject] = field(default_factory=list)
    total: int = 0
    truncated: bool = False


class OldworldFilesystem:
    """Read-only filesystem adapter scoped to a root directory.

    All paths are resolved relative to the root. Path traversal outside
    the root is denied.
    """

    def __init__(self, root: str) -> None:
        self._root = os.path.abspath(root)
        if not os.path.isdir(self._root):
            raise NotADirectoryError(f"Root is not a directory: {self._root}")

    def _resolve(self, relative_path: str) -> str:
        """Resolve a relative path against root, denying traversal."""
        # Normalize and join
        joined = os.path.normpath(os.path.join(self._root, relative_path))
        # Ensure the resolved path is within root
        if not joined.startswith(self._root + os.sep) and joined != self._root:
            # Allow exact root
            if joined != self._root:
                raise PermissionError(
                    f"Path traversal denied: {relative_path} resolves outside root"
                )
        return joined

    def _relative(self, absolute_path: str) -> str:
        """Return the relative path from root."""
        return os.path.relpath(absolute_path, self._root)

    def _file_object(self, absolute_path: str) -> FileObject:
        """Create a FileObject from an absolute path."""
        st = os.stat(absolute_path)
        return FileObject(
            path=self._relative(absolute_path),
            name=os.path.basename(absolute_path),
            is_dir=stat_module.S_ISDIR(st.st_mode),
            size=st.st_size,
            mtime=st.st_mtime,
            mode=st.st_mode,
        )

    def scan(
        self,
        pattern: str = "**/*",
        max_files: int | None = None,
    ) -> FileScanResult:
        """Scan files under root matching the given glob pattern.

        Supports ** (recursive) and * (single-level) patterns.
        """
        result: list[FileObject] = []
        truncated = False

        def matches(rel_path: str) -> bool:
            if pattern in ("**", "**/*"):
                return rel_path != "."
            return fnmatch.fnmatch(rel_path, pattern) or fnmatch.fnmatch(rel_path, "**/" + pattern)

        # Walk the root directory
        for dirpath, dirnames, filenames in os.walk(self._root):
            # Compute relative directory
            rel_dir = self._relative(dirpath)

            # Check directories for pattern match
            for dname in dirnames:
                full_path = os.path.join(dirpath, dname)
                rel_path = os.path.join(rel_dir, dname) if rel_dir != "." else dname
                if matches(rel_path):
                    if max_files is not None and len(result) >= max_files:
                        truncated = True
                        break
                    result.append(self._file_object(full_path))
            if truncated:
                break

            # Check files
            for fname in filenames:
                full_path = os.path.join(dirpath, fname)
                rel_path = os.path.join(rel_dir, fname) if rel_dir != "." else fname
                if matches(rel_path):
                    if max_files is not None and len(result) >= max_files:
                        truncated = True
                        break
                    result.append(self._file_object(full_path))
            if truncated:
                break

        return FileScanResult(files=result, total=len(result), truncated=truncated)

    def read_text(
        self,
        relative_path: str,
        max_bytes: int | None = None,
    ) -> str:
        """Read a text file at the given relative path.

        Raises FileNotFoundError if the file does not exist.
        Raises PermissionError if path traversal is attempted.
        Raises ValueError if max_bytes is exceeded.
        """
        abs_path = self._resolve(relative_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"File not found: {relative_path}")

        if max_bytes is not None:
            # Check file size before reading
            st = os.stat(abs_path)
            if st.st_size > max_bytes:
                raise ValueError(
                    f"File size {st.st_size} exceeds max_bytes {max_bytes}"
                )

        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        if max_bytes is not None and len(content.encode("utf-8")) > max_bytes:
            raise ValueError(
                f"File content exceeds max_bytes {max_bytes} after reading"
            )

        return content

    def stat(self, relative_path: str) -> FileObject:
        """Return stat information for the given relative path."""
        abs_path = self._resolve(relative_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Path not found: {relative_path}")
        return self._file_object(abs_path)

    def hash_file(
        self,
        relative_path: str,
        algorithm: str = "sha256",
    ) -> str:
        """Compute the hash of a file at the given relative path.

        Supported algorithms: md5, sha1, sha256, sha512.
        """
        abs_path = self._resolve(relative_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"File not found: {relative_path}")

        try:
            h = hashlib.new(algorithm)
        except ValueError:
            raise ValueError(f"Unsupported hash algorithm: {algorithm}")

        with open(abs_path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)

        return h.hexdigest()

    def to_artifact_dict(self, relative_path: str) -> dict[str, Any]:
        """Read a file and return a StateCapsule-compatible artifact dict.

        The dict has keys: value (base64-encoded content), media_type.
        For simplicity, we return the raw text content as value and
        'text/plain' as media_type.
        """
        content = self.read_text(relative_path)
        return {
            "value": content,
            "media_type": "text/plain",
        }

    def scan_to_artifact_dicts(
        self,
        pattern: str = "**/*",
        max_files: int | None = None,
    ) -> list[dict[str, Any]]:
        """Scan files and return a list of artifact dicts.

        Each dict has keys: path, name, is_dir, size, mtime, mode.
        """
        scan_result = self.scan(pattern=pattern, max_files=max_files)
        return [asdict(fo) for fo in scan_result.files]
