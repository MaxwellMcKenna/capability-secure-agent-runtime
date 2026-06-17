"""
Tests for the NamespaceCatalog module.
"""

import os
import tempfile
import unittest

from agent_environment_lab.ai_native.namespace import (
    CANONICAL_ROOTS,
    NamespaceCatalog,
    NamespaceEntry,
)


class TestNamespaceCatalog(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test_namespace.db")
        self.catalog = NamespaceCatalog(self._db_path)

    def tearDown(self):
        self.catalog.close()
        if os.path.exists(self._db_path):
            os.remove(self._db_path)
        os.rmdir(self._tmpdir)

    def test_canonical_roots(self):
        roots = NamespaceCatalog.canonical_roots()
        expected = sorted([
            "/intent", "/state", "/cap", "/agents", "/affordances",
            "/instruments", "/contracts", "/branches", "/verifiers",
            "/events", "/oldworld",
        ])
        self.assertEqual(roots, expected)

    def test_register_and_get(self):
        entry = self.catalog.register(
            path="/intent/test-intent-1",
            object_type="intent",
            object_id="test-intent-1",
            title="Test Intent",
            target="intent://test-intent-1",
            metadata={"priority": "high"},
        )
        self.assertEqual(entry.path, "/intent/test-intent-1")
        self.assertEqual(entry.object_type, "intent")
        self.assertEqual(entry.object_id, "test-intent-1")
        self.assertEqual(entry.title, "Test Intent")
        self.assertEqual(entry.target, "intent://test-intent-1")
        self.assertEqual(entry.metadata, {"priority": "high"})
        self.assertIsNotNone(entry.created_at)
        self.assertIsNotNone(entry.updated_at)

        fetched = self.catalog.get("/intent/test-intent-1")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.path, entry.path)
        self.assertEqual(fetched.object_type, "intent")

    def test_require_existing(self):
        self.catalog.register(
            path="/state/test-state-1",
            object_type="state",
            object_id="test-state-1",
        )
        entry = self.catalog.require("/state/test-state-1")
        self.assertEqual(entry.path, "/state/test-state-1")

    def test_require_missing_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.catalog.require("/nonexistent/path")

    def test_register_invalid_root_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.catalog.register(
                path="/invalid/root",
                object_type="test",
                object_id="test-1",
            )

    def test_register_invalid_path_no_leading_slash(self):
        with self.assertRaises(ValueError):
            self.catalog.register(
                path="intent/test",
                object_type="test",
                object_id="test-1",
            )

    def test_list_no_filters(self):
        self.catalog.register(
            path="/intent/i1", object_type="intent", object_id="i1",
        )
        self.catalog.register(
            path="/state/s1", object_type="state", object_id="s1",
        )
        entries = self.catalog.list()
        self.assertEqual(len(entries), 2)

    def test_list_with_prefix(self):
        self.catalog.register(
            path="/intent/i1", object_type="intent", object_id="i1",
        )
        self.catalog.register(
            path="/intent/i2", object_type="intent", object_id="i2",
        )
        self.catalog.register(
            path="/state/s1", object_type="state", object_id="s1",
        )
        entries = self.catalog.list(prefix="/intent")
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].path, "/intent/i1")
        self.assertEqual(entries[1].path, "/intent/i2")

    def test_list_with_object_type(self):
        self.catalog.register(
            path="/intent/i1", object_type="intent", object_id="i1",
        )
        self.catalog.register(
            path="/state/s1", object_type="state", object_id="s1",
        )
        entries = self.catalog.list(object_type="state")
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].path, "/state/s1")

    def test_list_with_prefix_and_object_type(self):
        self.catalog.register(
            path="/intent/i1", object_type="intent", object_id="i1",
        )
        self.catalog.register(
            path="/intent/i2", object_type="intent", object_id="i2",
        )
        self.catalog.register(
            path="/state/s1", object_type="state", object_id="s1",
        )
        entries = self.catalog.list(prefix="/intent", object_type="intent")
        self.assertEqual(len(entries), 2)

    def test_unregister(self):
        self.catalog.register(
            path="/intent/i1", object_type="intent", object_id="i1",
        )
        self.assertIsNotNone(self.catalog.get("/intent/i1"))
        self.catalog.unregister("/intent/i1")
        self.assertIsNone(self.catalog.get("/intent/i1"))

    def test_path_for(self):
        path = NamespaceCatalog.path_for("/intent", "test-intent-1")
        self.assertEqual(path, "/intent/test-intent-1")

    def test_path_for_invalid_root(self):
        with self.assertRaises(ValueError):
            NamespaceCatalog.path_for("/invalid", "test")

    def test_upsert_updates_metadata_and_title(self):
        entry1 = self.catalog.register(
            path="/intent/i1",
            object_type="intent",
            object_id="i1",
            title="Original Title",
            metadata={"version": 1},
        )
        entry2 = self.catalog.register(
            path="/intent/i1",
            object_type="intent",
            object_id="i1",
            title="Updated Title",
            metadata={"version": 2},
        )
        self.assertEqual(entry2.path, "/intent/i1")
        self.assertEqual(entry2.title, "Updated Title")
        self.assertEqual(entry2.metadata, {"version": 2})
        # created_at should remain the same, updated_at should change
        self.assertEqual(entry2.created_at, entry1.created_at)
        self.assertNotEqual(entry2.updated_at, entry1.updated_at)

    def test_persistence(self):
        self.catalog.register(
            path="/intent/i1", object_type="intent", object_id="i1",
        )
        self.catalog.close()

        catalog2 = NamespaceCatalog(self._db_path)
        entry = catalog2.get("/intent/i1")
        self.assertIsNotNone(entry)
        self.assertEqual(entry.path, "/intent/i1")
        catalog2.close()

    def test_register_all_canonical_roots(self):
        for root in sorted(CANONICAL_ROOTS):
            path = f"{root}/test-obj"
            entry = self.catalog.register(
                path=path,
                object_type="test",
                object_id="test-obj",
            )
            self.assertEqual(entry.path, path)

    def test_list_sorted_by_path(self):
        self.catalog.register(
            path="/intent/z", object_type="intent", object_id="z",
        )
        self.catalog.register(
            path="/intent/a", object_type="intent", object_id="a",
        )
        self.catalog.register(
            path="/intent/m", object_type="intent", object_id="m",
        )
        entries = self.catalog.list(prefix="/intent")
        self.assertEqual(len(entries), 3)
        self.assertEqual(entries[0].path, "/intent/a")
        self.assertEqual(entries[1].path, "/intent/m")
        self.assertEqual(entries[2].path, "/intent/z")


if __name__ == "__main__":
    unittest.main()
