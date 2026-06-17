"""
Deterministic object diff and patch helpers for AI-native objects.

Provides PatchOp dataclass and functions to compute diffs between two dicts,
apply patches, and convert between PatchOp and dict representations.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Union

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PatchError(Exception):
    """Base exception for patch-related errors."""

    pass


class InvalidPathError(PatchError):
    """Raised when a path is invalid or cannot be resolved."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        super().__init__(f"Invalid path {path!r}: {message}")


class UnsupportedOperationError(PatchError):
    """Raised when an unsupported patch operation is encountered."""

    def __init__(self, op: str) -> None:
        self.op = op
        super().__init__(f"Unsupported patch operation: {op!r}")


# ---------------------------------------------------------------------------
# PatchOp dataclass
# ---------------------------------------------------------------------------


@dataclass
class PatchOp:
    """A single patch operation.

    Attributes:
        op: The operation type: 'add', 'replace', or 'remove'.
        path: A slash-separated object path like '/metadata/status'.
        value: The value for 'add' or 'replace' operations (None for 'remove').
    """

    op: str
    path: str
    value: Any = None


# ---------------------------------------------------------------------------
# Path utilities
# ---------------------------------------------------------------------------


def _parse_path(path: str) -> List[str]:
    """Parse a slash-separated path into a list of segments.

    Args:
        path: A slash-separated path like '/metadata/status'.

    Returns:
        A list of path segments.

    Raises:
        InvalidPathError: If the path is malformed.
    """
    if not path.startswith("/"):
        raise InvalidPathError(path, "Path must start with '/'")
    if path == "/":
        return []
    # Split and filter empty segments
    segments = [s for s in path.split("/") if s]
    return segments


def _resolve_path(obj: Any, path: str) -> Any:
    """Resolve a path against an object and return the value.

    Args:
        obj: The object to resolve against.
        path: A slash-separated path.

    Returns:
        The value at the given path.

    Raises:
        InvalidPathError: If the path cannot be resolved.
    """
    segments = _parse_path(path)
    current = obj
    for segment in segments:
        if isinstance(current, dict):
            if segment not in current:
                raise InvalidPathError(
                    path, f"Key {segment!r} not found in dict"
                )
            current = current[segment]
        elif isinstance(current, list):
            try:
                index = int(segment)
            except ValueError:
                raise InvalidPathError(
                    path, f"Cannot index list with non-integer key {segment!r}"
                )
            if index < 0 or index >= len(current):
                raise InvalidPathError(
                    path, f"Index {index} out of range for list of length {len(current)}"
                )
            current = current[index]
        else:
            raise InvalidPathError(
                path,
                f"Cannot traverse into {type(current).__name__} at segment {segment!r}",
            )
    return current


def _set_at_path(obj: Any, path: str, value: Any) -> None:
    """Set a value at the given path in a mutable object.

    Mutates the object in place. For internal use during patch application.

    Args:
        obj: The object to modify.
        path: A slash-separated path.
        value: The value to set.

    Raises:
        InvalidPathError: If the path cannot be resolved.
    """
    segments = _parse_path(path)
    if not segments:
        raise InvalidPathError(path, "Cannot set root path")
    current = obj
    for i, segment in enumerate(segments[:-1]):
        if isinstance(current, dict):
            if segment not in current:
                raise InvalidPathError(
                    path, f"Key {segment!r} not found in dict"
                )
            current = current[segment]
        elif isinstance(current, list):
            try:
                index = int(segment)
            except ValueError:
                raise InvalidPathError(
                    path, f"Cannot index list with non-integer key {segment!r}"
                )
            if index < 0 or index >= len(current):
                raise InvalidPathError(
                    path, f"Index {index} out of range for list of length {len(current)}"
                )
            current = current[index]
        else:
            raise InvalidPathError(
                path,
                f"Cannot traverse into {type(current).__name__} at segment {segment!r}",
            )
    last_segment = segments[-1]
    if isinstance(current, dict):
        current[last_segment] = value
    elif isinstance(current, list):
        try:
            index = int(last_segment)
        except ValueError:
            raise InvalidPathError(
                path, f"Cannot index list with non-integer key {last_segment!r}"
            )
        if index < 0 or index >= len(current):
            raise InvalidPathError(
                path, f"Index {index} out of range for list of length {len(current)}"
            )
        current[index] = value
    else:
        raise InvalidPathError(
            path,
            f"Cannot set value in {type(current).__name__} at segment {last_segment!r}",
        )


def _delete_at_path(obj: Any, path: str) -> None:
    """Delete a value at the given path in a mutable object.

    Mutates the object in place. For internal use during patch application.

    Args:
        obj: The object to modify.
        path: A slash-separated path.

    Raises:
        InvalidPathError: If the path cannot be resolved.
    """
    segments = _parse_path(path)
    if not segments:
        raise InvalidPathError(path, "Cannot delete root path")
    current = obj
    for i, segment in enumerate(segments[:-1]):
        if isinstance(current, dict):
            if segment not in current:
                raise InvalidPathError(
                    path, f"Key {segment!r} not found in dict"
                )
            current = current[segment]
        elif isinstance(current, list):
            try:
                index = int(segment)
            except ValueError:
                raise InvalidPathError(
                    path, f"Cannot index list with non-integer key {segment!r}"
                )
            if index < 0 or index >= len(current):
                raise InvalidPathError(
                    path, f"Index {index} out of range for list of length {len(current)}"
                )
            current = current[index]
        else:
            raise InvalidPathError(
                path,
                f"Cannot traverse into {type(current).__name__} at segment {segment!r}",
            )
    last_segment = segments[-1]
    if isinstance(current, dict):
        if last_segment not in current:
            raise InvalidPathError(
                path, f"Key {last_segment!r} not found in dict"
            )
        del current[last_segment]
    elif isinstance(current, list):
        try:
            index = int(last_segment)
        except ValueError:
            raise InvalidPathError(
                path, f"Cannot index list with non-integer key {last_segment!r}"
            )
        if index < 0 or index >= len(current):
            raise InvalidPathError(
                path, f"Index {index} out of range for list of length {len(current)}"
            )
        del current[index]
    else:
        raise InvalidPathError(
            path,
            f"Cannot delete from {type(current).__name__} at segment {last_segment!r}",
        )


# ---------------------------------------------------------------------------
# Diff computation
# ---------------------------------------------------------------------------


def _diff_dicts(
    before: Dict[str, Any],
    after: Dict[str, Any],
    prefix: str = "",
) -> List[PatchOp]:
    """Compute the diff between two dicts recursively.

    Args:
        before: The original dict.
        after: The target dict.
        prefix: The current path prefix (used internally for recursion).

    Returns:
        A list of PatchOp instances representing the diff.
    """
    ops: List[PatchOp] = []
    # Collect all keys in sorted order for determinism
    all_keys = sorted(set(before.keys()) | set(after.keys()))

    for key in all_keys:
        path = f"{prefix}/{key}" if prefix else f"/{key}"

        if key not in before:
            # Key added
            ops.append(PatchOp(op="add", path=path, value=after[key]))
        elif key not in after:
            # Key removed
            ops.append(PatchOp(op="remove", path=path))
        else:
            before_val = before[key]
            after_val = after[key]
            if before_val == after_val:
                continue
            if isinstance(before_val, dict) and isinstance(after_val, dict):
                # Recurse into nested dicts
                ops.extend(_diff_dicts(before_val, after_val, path))
            elif isinstance(before_val, list) and isinstance(after_val, list):
                # Recurse into lists
                ops.extend(_diff_lists(before_val, after_val, path))
            else:
                # Value changed
                ops.append(PatchOp(op="replace", path=path, value=after_val))

    return ops


def _diff_lists(
    before: List[Any],
    after: List[Any],
    prefix: str = "",
) -> List[PatchOp]:
    """Compute the diff between two lists recursively.

    Lists are compared element by element. Elements that are dicts are
    compared recursively. This is a simple element-wise diff.

    Args:
        before: The original list.
        after: The target list.
        prefix: The current path prefix (used internally for recursion).

    Returns:
        A list of PatchOp instances representing the diff.
    """
    ops: List[PatchOp] = []
    max_len = max(len(before), len(after))

    for i in range(max_len):
        path = f"{prefix}/{i}"

        if i >= len(before):
            # Element added at this index
            ops.append(PatchOp(op="add", path=path, value=after[i]))
        elif i >= len(after):
            # Element removed at this index
            ops.append(PatchOp(op="remove", path=path))
        else:
            before_val = before[i]
            after_val = after[i]
            if before_val == after_val:
                continue
            if isinstance(before_val, dict) and isinstance(after_val, dict):
                ops.extend(_diff_dicts(before_val, after_val, path))
            elif isinstance(before_val, list) and isinstance(after_val, list):
                ops.extend(_diff_lists(before_val, after_val, path))
            else:
                ops.append(PatchOp(op="replace", path=path, value=after_val))

    return ops


def diff_objects(before: dict, after: dict) -> list[PatchOp]:
    """Compute a deterministic diff between two dicts.

    The diff is computed recursively for nested dicts and lists.
    Keys are processed in sorted order for determinism.

    Args:
        before: The original dict.
        after: The target dict.

    Returns:
        A list of PatchOp instances representing the changes needed to
        transform 'before' into 'after'.
    """
    return _diff_dicts(before, after)


# ---------------------------------------------------------------------------
# Patch application
# ---------------------------------------------------------------------------


def apply_patch_ops(obj: dict, ops: Iterable[PatchOp]) -> dict:
    """Apply a sequence of patch operations to a dict, returning a new dict.

    The original dict is not mutated.

    Args:
        obj: The source dict to patch.
        ops: An iterable of PatchOp instances to apply.

    Returns:
        A new dict with the patch operations applied.

    Raises:
        InvalidPathError: If a path cannot be resolved.
        UnsupportedOperationError: If an unsupported operation is encountered.
    """
    import copy

    result = copy.deepcopy(obj)

    for op in ops:
        if op.op == "add":
            # For add, we need to ensure the parent path exists
            segments = _parse_path(op.path)
            if not segments:
                raise InvalidPathError(op.path, "Cannot add at root path")
            parent_path = "/" + "/".join(segments[:-1]) if len(segments) > 1 else "/"
            if parent_path == "/":
                # Adding at top level
                key = segments[0]
                result[key] = op.value
            else:
                # Ensure parent exists
                try:
                    parent = _resolve_path(result, parent_path)
                except InvalidPathError:
                    raise InvalidPathError(
                        op.path,
                        f"Parent path {parent_path!r} does not exist",
                    )
                if isinstance(parent, dict):
                    key = segments[-1]
                    parent[key] = op.value
                elif isinstance(parent, list):
                    try:
                        index = int(segments[-1])
                    except ValueError:
                        raise InvalidPathError(
                            op.path,
                            f"Cannot add to list with non-integer key {segments[-1]!r}",
                        )
                    if index < 0 or index > len(parent):
                        raise InvalidPathError(
                            op.path,
                            f"Index {index} out of range for list of length {len(parent)}",
                        )
                    parent.insert(index, op.value)
                else:
                    raise InvalidPathError(
                        op.path,
                        f"Cannot add to {type(parent).__name__}",
                    )
        elif op.op == "replace":
            _set_at_path(result, op.path, op.value)
        elif op.op == "remove":
            _delete_at_path(result, op.path)
        else:
            raise UnsupportedOperationError(op.op)

    return result


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def patch_to_dict(ops: Iterable[PatchOp]) -> list[dict]:
    """Convert a sequence of PatchOp instances to a list of dicts.

    Each dict has keys: op, path, and optionally value.

    Args:
        ops: An iterable of PatchOp instances.

    Returns:
        A list of dict representations of the patch operations.
    """
    return [asdict(op) for op in ops]


def patch_from_dict(data: Iterable[dict]) -> list[PatchOp]:
    """Convert a list of dicts to a list of PatchOp instances.

    Each dict should have keys: op, path, and optionally value.

    Args:
        data: An iterable of dicts representing patch operations.

    Returns:
        A list of PatchOp instances.

    Raises:
        PatchError: If a dict is missing required fields.
    """
    ops: list[PatchOp] = []
    for item in data:
        if not isinstance(item, dict):
            raise PatchError(f"Expected dict, got {type(item).__name__}")
        op = item.get("op")
        path = item.get("path")
        if op is None:
            raise PatchError("Missing 'op' field in patch operation")
        if path is None:
            raise PatchError("Missing 'path' field in patch operation")
        value = item.get("value")
        ops.append(PatchOp(op=op, path=path, value=value))
    return ops
