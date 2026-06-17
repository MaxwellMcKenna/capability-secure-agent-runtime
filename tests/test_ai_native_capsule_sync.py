"""
Tests for capsule sync journal (CapsuleSyncJournal).
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from src.agent_environment_lab.ai_native.capsule_sync import (
    CapsuleConflict,
    CapsuleSyncJournal,
    CapsuleSyncRecord,
)


class TestCapsuleSyncJournal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self._db_path = self._tmp.name
        self._tmp.close()
        self.journal = CapsuleSyncJournal(self._db_path)

    def tearDown(self) -> None:
        self.journal.close()
        if os.path.exists(self._db_path):
            os.unlink(self._db_path)

    def _make_capsule(self, capsule_id: str, updated_at: str,
                      extra: dict | None = None) -> dict:
        data = {
            "capsule_id": capsule_id,
            "owner": "test_owner",
            "title": "test capsule",
            "artifacts": {},
            "entities": {},
            "beliefs": {},
            "provenance": {},
            "metadata": {},
            "intent_id": None,
            "created_at": "2025-01-01T00:00:00.000000Z",
            "updated_at": updated_at,
            "events": [],
        }
        if extra:
            data.update(extra)
        return data

    def test_export_import_ack_persistence(self) -> None:
        capsule_id = "capsule-001"
        data = self._make_capsule(capsule_id, "2025-01-01T00:00:00.000000Z")

        # Record export
        export_rec = self.journal.record_export(capsule_id, data)
        self.assertIsInstance(export_rec, CapsuleSyncRecord)
        self.assertEqual(export_rec.capsule_id, capsule_id)
        self.assertEqual(export_rec.operation, "export")
        self.assertFalse(export_rec.acknowledged)

        # Record import
        import_rec = self.journal.record_import(capsule_id, data)
        self.assertIsInstance(import_rec, CapsuleSyncRecord)
        self.assertEqual(import_rec.capsule_id, capsule_id)
        self.assertEqual(import_rec.operation, "import")
        self.assertFalse(import_rec.acknowledged)

        # List by capsule
        records = self.journal.list_by_capsule(capsule_id)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].operation, "export")
        self.assertEqual(records[1].operation, "import")

        # Acknowledge import
        ack = self.journal.acknowledge(import_rec.record_id)
        self.assertTrue(ack)

        # Verify acknowledged
        records_after = self.journal.list_by_capsule(capsule_id)
        self.assertTrue(records_after[1].acknowledged)

        # Acknowledge non-existent
        ack_false = self.journal.acknowledge(99999)
        self.assertFalse(ack_false)

    def test_conflict_detection(self) -> None:
        capsule_id = "capsule-conflict-001"
        data_v1 = self._make_capsule(capsule_id, "2025-01-01T00:00:00.000000Z")
        data_v2 = self._make_capsule(capsule_id, "2025-06-01T00:00:00.000000Z",
                                     extra={"title": "updated title"})

        # First import (no conflict)
        self.journal.record_import(capsule_id, data_v1)
        conflicts = self.journal.conflicts()
        self.assertEqual(len(conflicts), 0)

        # Second import with different updated_at and hash -> conflict
        self.journal.record_import(capsule_id, data_v2)
        conflicts = self.journal.conflicts()
        self.assertEqual(len(conflicts), 1)
        c = conflicts[0]
        self.assertIsInstance(c, CapsuleConflict)
        self.assertEqual(c.capsule_id, capsule_id)
        self.assertEqual(c.local_updated_at, "2025-01-01T00:00:00.000000Z")
        self.assertEqual(c.incoming_updated_at, "2025-06-01T00:00:00.000000Z")
        self.assertNotEqual(c.local_hash, c.incoming_hash)

        # Filter by capsule_id
        filtered = self.journal.conflicts(capsule_id=capsule_id)
        self.assertEqual(len(filtered), 1)

        # Filter non-existent
        no_conflicts = self.journal.conflicts(capsule_id="nonexistent")
        self.assertEqual(len(no_conflicts), 0)

    def test_no_conflict_on_identical_hash(self) -> None:
        capsule_id = "capsule-no-conflict-001"
        data = self._make_capsule(capsule_id, "2025-01-01T00:00:00.000000Z")

        # Two imports with identical data -> no conflict
        self.journal.record_import(capsule_id, data)
        self.journal.record_import(capsule_id, data)
        conflicts = self.journal.conflicts()
        self.assertEqual(len(conflicts), 0)

    def test_hash_consistency(self) -> None:
        data1 = {"a": 1, "b": 2}
        data2 = {"b": 2, "a": 1}
        h1 = CapsuleSyncJournal.hash_capsule(data1)
        h2 = CapsuleSyncJournal.hash_capsule(data2)
        self.assertEqual(h1, h2)

    def test_list_by_capsule_empty(self) -> None:
        records = self.journal.list_by_capsule("nonexistent")
        self.assertEqual(records, [])

    def test_export_with_metadata(self) -> None:
        capsule_id = "capsule-meta-001"
        data = self._make_capsule(capsule_id, "2025-01-01T00:00:00.000000Z")
        meta = {"source": "test", "version": 1}
        rec = self.journal.record_export(capsule_id, data, metadata=meta)
        self.assertEqual(rec.metadata, meta)

    def test_import_with_metadata(self) -> None:
        capsule_id = "capsule-meta-002"
        data = self._make_capsule(capsule_id, "2025-01-01T00:00:00.000000Z")
        meta = {"source": "remote", "version": 2}
        rec = self.journal.record_import(capsule_id, data, metadata=meta)
        self.assertEqual(rec.metadata, meta)


if __name__ == "__main__":
    unittest.main()
