"""
Tests for object_patch module.
"""

from __future__ import annotations

import copy
import pytest

from agent_environment_lab.ai_native.object_patch import (
    PatchOp,
    PatchError,
    InvalidPathError,
    UnsupportedOperationError,
    diff_objects,
    apply_patch_ops,
    patch_to_dict,
    patch_from_dict,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_before() -> dict:
    return {
        "name": "test",
        "value": 42,
        "status": "active",
    }


@pytest.fixture
def simple_after() -> dict:
    return {
        "name": "test",
        "value": 100,
        "status": "inactive",
    }


@pytest.fixture
def nested_before() -> dict:
    return {
        "metadata": {
            "version": 1,
            "tags": ["a", "b"],
        },
        "data": {
            "count": 10,
        },
    }


@pytest.fixture
def nested_after() -> dict:
    return {
        "metadata": {
            "version": 2,
            "tags": ["a", "c"],
            "author": "test",
        },
        "data": {
            "count": 10,
        },
    }


# ---------------------------------------------------------------------------
# Test PatchOp dataclass
# ---------------------------------------------------------------------------


class TestPatchOp:
    def test_create_add_op(self) -> None:
        op = PatchOp(op="add", path="/foo/bar", value=42)
        assert op.op == "add"
        assert op.path == "/foo/bar"
        assert op.value == 42

    def test_create_replace_op(self) -> None:
        op = PatchOp(op="replace", path="/foo", value="new")
        assert op.op == "replace"
        assert op.path == "/foo"
        assert op.value == "new"

    def test_create_remove_op(self) -> None:
        op = PatchOp(op="remove", path="/foo/bar")
        assert op.op == "remove"
        assert op.path == "/foo/bar"
        assert op.value is None


# ---------------------------------------------------------------------------
# Test diff_objects
# ---------------------------------------------------------------------------


class TestDiffObjects:
    def test_identical_objects(self) -> None:
        obj = {"a": 1, "b": 2}
        ops = diff_objects(obj, obj)
        assert ops == []

    def test_add_field(self) -> None:
        before = {"a": 1}
        after = {"a": 1, "b": 2}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "add"
        assert ops[0].path == "/b"
        assert ops[0].value == 2

    def test_remove_field(self) -> None:
        before = {"a": 1, "b": 2}
        after = {"a": 1}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "remove"
        assert ops[0].path == "/b"

    def test_replace_field(self) -> None:
        before = {"a": 1}
        after = {"a": 2}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "replace"
        assert ops[0].path == "/a"
        assert ops[0].value == 2

    def test_nested_dict_add(self) -> None:
        before = {"meta": {"x": 1}}
        after = {"meta": {"x": 1, "y": 2}}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "add"
        assert ops[0].path == "/meta/y"
        assert ops[0].value == 2

    def test_nested_dict_replace(self) -> None:
        before = {"meta": {"x": 1}}
        after = {"meta": {"x": 2}}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "replace"
        assert ops[0].path == "/meta/x"
        assert ops[0].value == 2

    def test_nested_dict_remove(self) -> None:
        before = {"meta": {"x": 1, "y": 2}}
        after = {"meta": {"x": 1}}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "remove"
        assert ops[0].path == "/meta/y"

    def test_list_add(self) -> None:
        before = {"items": [1, 2]}
        after = {"items": [1, 2, 3]}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "add"
        assert ops[0].path == "/items/2"
        assert ops[0].value == 3

    def test_list_remove(self) -> None:
        before = {"items": [1, 2, 3]}
        after = {"items": [1, 2]}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "remove"
        assert ops[0].path == "/items/2"

    def test_list_replace(self) -> None:
        before = {"items": [1, 2, 3]}
        after = {"items": [1, 99, 3]}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "replace"
        assert ops[0].path == "/items/1"
        assert ops[0].value == 99

    def test_list_nested_dict(self) -> None:
        before = {"items": [{"id": 1, "val": "a"}, {"id": 2, "val": "b"}]}
        after = {"items": [{"id": 1, "val": "a"}, {"id": 2, "val": "c"}]}
        ops = diff_objects(before, after)
        assert len(ops) == 1
        assert ops[0].op == "replace"
        assert ops[0].path == "/items/1/val"
        assert ops[0].value == "c"

    def test_deterministic_ordering(self) -> None:
        """Diff should produce ops in sorted key order."""
        before = {"z": 1, "a": 2, "m": 3}
        after = {"z": 10, "a": 20, "m": 30}
        ops = diff_objects(before, after)
        # Should be in order: /a, /m, /z
        assert len(ops) == 3
        assert ops[0].path == "/a"
        assert ops[1].path == "/m"
        assert ops[2].path == "/z"

    def test_empty_objects(self) -> None:
        assert diff_objects({}, {}) == []

    def test_add_to_empty(self) -> None:
        ops = diff_objects({}, {"a": 1})
        assert len(ops) == 1
        assert ops[0].op == "add"
        assert ops[0].path == "/a"
        assert ops[0].value == 1

    def test_remove_all(self) -> None:
        ops = diff_objects({"a": 1, "b": 2}, {})
        assert len(ops) == 2
        assert ops[0].op == "remove"
        assert ops[0].path == "/a"
        assert ops[1].op == "remove"
        assert ops[1].path == "/b"

    def test_complex_nested(self, nested_before: dict, nested_after: dict) -> None:
        ops = diff_objects(nested_before, nested_after)
        # Expected changes:
        # - /metadata/version: 1 -> 2 (replace)
        # - /metadata/tags/1: "b" -> "c" (replace)
        # - /metadata/author: add "test" (add)
        assert len(ops) == 3
        ops_by_path = {op.path: op for op in ops}
        assert ops_by_path["/metadata/version"].op == "replace"
        assert ops_by_path["/metadata/version"].value == 2
        assert ops_by_path["/metadata/tags/1"].op == "replace"
        assert ops_by_path["/metadata/tags/1"].value == "c"
        assert ops_by_path["/metadata/author"].op == "add"
        assert ops_by_path["/metadata/author"].value == "test"


# ---------------------------------------------------------------------------
# Test apply_patch_ops
# ---------------------------------------------------------------------------


class TestApplyPatchOps:
    def test_apply_add(self) -> None:
        obj = {"a": 1}
        ops = [PatchOp(op="add", path="/b", value=2)]
        result = apply_patch_ops(obj, ops)
        assert result == {"a": 1, "b": 2}

    def test_apply_replace(self) -> None:
        obj = {"a": 1}
        ops = [PatchOp(op="replace", path="/a", value=2)]
        result = apply_patch_ops(obj, ops)
        assert result == {"a": 2}

    def test_apply_remove(self) -> None:
        obj = {"a": 1, "b": 2}
        ops = [PatchOp(op="remove", path="/b")]
        result = apply_patch_ops(obj, ops)
        assert result == {"a": 1}

    def test_apply_nested_add(self) -> None:
        obj = {"meta": {"x": 1}}
        ops = [PatchOp(op="add", path="/meta/y", value=2)]
        result = apply_patch_ops(obj, ops)
        assert result == {"meta": {"x": 1, "y": 2}}

    def test_apply_nested_replace(self) -> None:
        obj = {"meta": {"x": 1}}
        ops = [PatchOp(op="replace", path="/meta/x", value=99)]
        result = apply_patch_ops(obj, ops)
        assert result == {"meta": {"x": 99}}

    def test_apply_nested_remove(self) -> None:
        obj = {"meta": {"x": 1, "y": 2}}
        ops = [PatchOp(op="remove", path="/meta/y")]
        result = apply_patch_ops(obj, ops)
        assert result == {"meta": {"x": 1}}

    def test_apply_list_add(self) -> None:
        obj = {"items": [1, 2]}
        ops = [PatchOp(op="add", path="/items/2", value=3)]
        result = apply_patch_ops(obj, ops)
        assert result == {"items": [1, 2, 3]}

    def test_apply_list_replace(self) -> None:
        obj = {"items": [1, 2, 3]}
        ops = [PatchOp(op="replace", path="/items/1", value=99)]
        result = apply_patch_ops(obj, ops)
        assert result == {"items": [1, 99, 3]}

    def test_apply_list_remove(self) -> None:
        obj = {"items": [1, 2, 3]}
        ops = [PatchOp(op="remove", path="/items/1")]
        result = apply_patch_ops(obj, ops)
        assert result == {"items": [1, 3]}

    def test_apply_multiple_ops(self) -> None:
        obj = {"a": 1, "b": 2}
        ops = [
            PatchOp(op="replace", path="/a", value=10),
            PatchOp(op="add", path="/c", value=3),
            PatchOp(op="remove", path="/b"),
        ]
        result = apply_patch_ops(obj, ops)
        assert result == {"a": 10, "c": 3}

    def test_immutability(self) -> None:
        """Original object should not be mutated."""
        obj = {"a": 1, "b": 2}
        original = copy.deepcopy(obj)
        ops = [PatchOp(op="replace", path="/a", value=99)]
        result = apply_patch_ops(obj, ops)
        assert obj == original
        assert result != original

    def test_round_trip(self) -> None:
        """Applying diff should produce the target object."""
        before = {"a": 1, "b": {"x": 10, "y": 20}, "c": [1, 2, 3]}
        after = {"a": 2, "b": {"x": 10, "z": 30}, "c": [1, 99, 3], "d": "new"}
        ops = diff_objects(before, after)
        result = apply_patch_ops(before, ops)
        assert result == after

    def test_invalid_path(self) -> None:
        obj = {"a": 1}
        with pytest.raises(InvalidPathError):
            apply_patch_ops(obj, [PatchOp(op="replace", path="/b", value=2)])

    def test_unsupported_operation(self) -> None:
        obj = {"a": 1}
        with pytest.raises(UnsupportedOperationError):
            apply_patch_ops(obj, [PatchOp(op="move", path="/a", value=2)])

    def test_empty_ops(self) -> None:
        obj = {"a": 1}
        result = apply_patch_ops(obj, [])
        assert result == obj

    def test_add_to_list_at_beginning(self) -> None:
        obj = {"items": [1, 2]}
        ops = [PatchOp(op="add", path="/items/0", value=0)]
        result = apply_patch_ops(obj, ops)
        assert result == {"items": [0, 1, 2]}

    def test_add_to_list_at_end(self) -> None:
        obj = {"items": [1, 2]}
        ops = [PatchOp(op="add", path="/items/2", value=3)]
        result = apply_patch_ops(obj, ops)
        assert result == {"items": [1, 2, 3]}


# ---------------------------------------------------------------------------
# Test patch_to_dict and patch_from_dict
# ---------------------------------------------------------------------------


class TestPatchConversion:
    def test_patch_to_dict(self) -> None:
        ops = [
            PatchOp(op="add", path="/a", value=1),
            PatchOp(op="replace", path="/b", value=2),
            PatchOp(op="remove", path="/c"),
        ]
        result = patch_to_dict(ops)
        assert len(result) == 3
        assert result[0] == {"op": "add", "path": "/a", "value": 1}
        assert result[1] == {"op": "replace", "path": "/b", "value": 2}
        assert result[2] == {"op": "remove", "path": "/c", "value": None}

    def test_patch_from_dict(self) -> None:
        data = [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "replace", "path": "/b", "value": 2},
            {"op": "remove", "path": "/c"},
        ]
        ops = patch_from_dict(data)
        assert len(ops) == 3
        assert ops[0].op == "add"
        assert ops[0].path == "/a"
        assert ops[0].value == 1
        assert ops[1].op == "replace"
        assert ops[1].path == "/b"
        assert ops[1].value == 2
        assert ops[2].op == "remove"
        assert ops[2].path == "/c"
        assert ops[2].value is None

    def test_round_trip(self) -> None:
        ops = [
            PatchOp(op="add", path="/x", value=10),
            PatchOp(op="replace", path="/y", value=20),
            PatchOp(op="remove", path="/z"),
        ]
        dicts = patch_to_dict(ops)
        restored = patch_from_dict(dicts)
        assert len(restored) == len(ops)
        for original, restored_op in zip(ops, restored):
            assert original.op == restored_op.op
            assert original.path == restored_op.path
            assert original.value == restored_op.value

    def test_patch_from_dict_missing_op(self) -> None:
        with pytest.raises(PatchError, match="Missing 'op'"):
            patch_from_dict([{"path": "/a"}])

    def test_patch_from_dict_missing_path(self) -> None:
        with pytest.raises(PatchError, match="Missing 'path'"):
            patch_from_dict([{"op": "add"}])

    def test_patch_from_dict_invalid_type(self) -> None:
        with pytest.raises(PatchError, match="Expected dict"):
            patch_from_dict(["not a dict"])

    def test_patch_from_dict_empty(self) -> None:
        assert patch_from_dict([]) == []


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_full_round_trip(self) -> None:
        """Complete round-trip: diff -> apply -> diff should be empty."""
        before = {
            "name": "test",
            "version": 1,
            "metadata": {
                "tags": ["a", "b"],
                "author": "alice",
            },
            "data": [1, 2, 3],
        }
        after = {
            "name": "test",
            "version": 2,
            "metadata": {
                "tags": ["a", "c", "d"],
                "author": "bob",
            },
            "data": [1, 99, 3],
            "extra": True,
        }

        # Compute diff
        ops = diff_objects(before, after)

        # Apply patch
        patched = apply_patch_ops(before, ops)

        # Should equal after
        assert patched == after

        # Diff between patched and after should be empty
        assert diff_objects(patched, after) == []

    def test_deterministic_diff(self) -> None:
        """Diff should be deterministic regardless of key order in input."""
        obj1 = {"z": 1, "a": 2, "m": 3}
        obj2 = {"z": 10, "a": 20, "m": 30}

        ops1 = diff_objects(obj1, obj2)
        ops2 = diff_objects(obj1, obj2)

        # Should produce identical results
        assert len(ops1) == len(ops2)
        for op1, op2 in zip(ops1, ops2):
            assert op1.op == op2.op
            assert op1.path == op2.path
            assert op1.value == op2.value

    def test_immutability_deep(self) -> None:
        """Deeply nested objects should not be mutated."""
        before = {
            "level1": {
                "level2": {
                    "value": 42,
                    "items": [1, 2, 3],
                }
            }
        }
        after = {
            "level1": {
                "level2": {
                    "value": 99,
                    "items": [1, 2, 3, 4],
                }
            }
        }

        original = copy.deepcopy(before)
        ops = diff_objects(before, after)
        result = apply_patch_ops(before, ops)

        assert before == original
        assert result == after

    def test_empty_diff_apply(self) -> None:
        """Applying empty diff should return identical copy."""
        obj = {"a": 1, "b": {"c": 2}}
        result = apply_patch_ops(obj, [])
        assert result == obj
        assert result is not obj  # Should be a different object

    def test_add_nested_dict(self) -> None:
        """Add a nested dict structure."""
        before = {"config": {}}
        after = {"config": {"host": "localhost", "port": 8080}}
        ops = diff_objects(before, after)
        result = apply_patch_ops(before, ops)
        assert result == after

    def test_remove_nested_dict(self) -> None:
        """Remove a nested dict structure."""
        before = {"config": {"host": "localhost", "port": 8080}}
        after = {"config": {}}
        ops = diff_objects(before, after)
        result = apply_patch_ops(before, ops)
        assert result == after

    def test_list_of_dicts(self) -> None:
        """Diff and patch lists containing dicts."""
        before = {
            "users": [
                {"id": 1, "name": "Alice"},
                {"id": 2, "name": "Bob"},
            ]
        }
        after = {
            "users": [
                {"id": 1, "name": "Alice"},
                {"id": 2, "name": "Robert"},
                {"id": 3, "name": "Charlie"},
            ]
        }
        ops = diff_objects(before, after)
        result = apply_patch_ops(before, ops)
        assert result == after


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_invalid_path_no_slash(self) -> None:
        with pytest.raises(InvalidPathError, match="must start with '/'"):
            apply_patch_ops({"a": 1}, [PatchOp(op="replace", path="a", value=2)])

    def test_invalid_path_nonexistent_key(self) -> None:
        with pytest.raises(InvalidPathError, match="not found"):
            apply_patch_ops({"a": 1}, [PatchOp(op="replace", path="/b", value=2)])

    def test_invalid_path_nonexistent_nested_key(self) -> None:
        with pytest.raises(InvalidPathError, match="not found"):
            apply_patch_ops(
                {"a": 1},
                [PatchOp(op="replace", path="/b/c", value=2)],
            )

    def test_invalid_path_list_index_out_of_range(self) -> None:
        with pytest.raises(InvalidPathError, match="out of range"):
            apply_patch_ops(
                {"items": [1, 2]},
                [PatchOp(op="replace", path="/items/5", value=99)],
            )

    def test_invalid_path_list_non_integer_index(self) -> None:
        with pytest.raises(InvalidPathError, match="non-integer"):
            apply_patch_ops(
                {"items": [1, 2]},
                [PatchOp(op="replace", path="/items/foo", value=99)],
            )

    def test_unsupported_operation(self) -> None:
        with pytest.raises(UnsupportedOperationError, match="unsupported"):
            apply_patch_ops(
                {"a": 1},
                [PatchOp(op="copy", path="/a", value=2)],
            )

    def test_remove_root_path(self) -> None:
        with pytest.raises(InvalidPathError, match="Cannot delete root"):
            apply_patch_ops(
                {"a": 1},
                [PatchOp(op="remove", path="/")],
            )

    def test_add_root_path(self) -> None:
        with pytest.raises(InvalidPathError, match="Cannot add at root"):
            apply_patch_ops(
                {"a": 1},
                [PatchOp(op="add", path="/", value=2)],
            )

    def test_set_root_path(self) -> None:
        with pytest.raises(InvalidPathError, match="Cannot set root"):
            apply_patch_ops(
                {"a": 1},
                [PatchOp(op="replace", path="/", value=2)],
            )
