"""
Tests for the instrument registry module.
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native.instrument import (
    InstrumentManifest,
    InstrumentRegistry,
)


class TestInstrumentRegistry(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmpdir, "test_instruments.db")
        self.registry = InstrumentRegistry(self.db_path)

    def tearDown(self):
        self.registry.close()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_register_and_get(self):
        manifest = InstrumentManifest(
            instrument_id="test-instr-1",
            name="Test Instrument",
            version="1.0.0",
            description="A test instrument",
            verifier="echo 'ok'",
        )
        self.registry.register(manifest)
        retrieved = self.registry.get("test-instr-1")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.instrument_id, "test-instr-1")
        self.assertEqual(retrieved.name, "Test Instrument")
        self.assertEqual(retrieved.verifier, "echo 'ok'")

    def test_register_without_verifier_raises(self):
        manifest = InstrumentManifest(
            instrument_id="test-instr-2",
            name="No Verifier",
            version="1.0.0",
            description="Missing verifier",
            verifier="",
        )
        with self.assertRaises(ValueError):
            self.registry.register(manifest)

    def test_register_duplicate_raises(self):
        manifest = InstrumentManifest(
            instrument_id="dup-instr",
            name="Duplicate",
            version="1.0.0",
            description="Duplicate test",
            verifier="echo 'ok'",
        )
        self.registry.register(manifest)
        with self.assertRaises(ValueError):
            self.registry.register(manifest)

    def test_list(self):
        m1 = InstrumentManifest(
            instrument_id="a", name="A", version="1", description="", verifier="v1"
        )
        m2 = InstrumentManifest(
            instrument_id="b", name="B", version="1", description="", verifier="v2"
        )
        self.registry.register(m1)
        self.registry.register(m2)
        all_instruments = self.registry.list()
        self.assertEqual(len(all_instruments), 2)
        ids = [i.instrument_id for i in all_instruments]
        self.assertIn("a", ids)
        self.assertIn("b", ids)

    def test_require_existing(self):
        manifest = InstrumentManifest(
            instrument_id="req-test",
            name="Require Test",
            version="1.0.0",
            description="",
            verifier="echo 'ok'",
        )
        self.registry.register(manifest)
        retrieved = self.registry.require("req-test")
        self.assertEqual(retrieved.instrument_id, "req-test")

    def test_require_missing_raises(self):
        with self.assertRaises(KeyError):
            self.registry.require("nonexistent")

    def test_record_run_and_runs(self):
        manifest = InstrumentManifest(
            instrument_id="run-test",
            name="Run Test",
            version="1.0.0",
            description="",
            verifier="echo 'ok'",
        )
        self.registry.register(manifest)
        run = self.registry.record_run(
            instrument_id="run-test",
            input_data='{"x": 1}',
            output_data='{"y": 2}',
            passed=True,
            cost=0.5,
        )
        self.assertEqual(run.instrument_id, "run-test")
        self.assertTrue(run.passed)
        self.assertEqual(run.cost, 0.5)

        runs = self.registry.runs("run-test")
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].run_id, run.run_id)

    def test_runs_persist_across_restart(self):
        manifest = InstrumentManifest(
            instrument_id="persist-test",
            name="Persist Test",
            version="1.0.0",
            description="",
            verifier="echo 'ok'",
        )
        self.registry.register(manifest)
        self.registry.record_run(
            instrument_id="persist-test",
            input_data="in",
            output_data="out",
            passed=True,
        )
        self.registry.close()

        # Re-open
        registry2 = InstrumentRegistry(self.db_path)
        runs = registry2.runs("persist-test")
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].input_data, "in")
        registry2.close()

    def test_record_run_nonexistent_instrument_raises(self):
        with self.assertRaises(KeyError):
            self.registry.record_run(
                instrument_id="no-such",
                input_data="",
                output_data="",
                passed=True,
            )


if __name__ == "__main__":
    unittest.main()
