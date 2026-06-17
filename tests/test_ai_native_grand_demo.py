#!/usr/bin/env python3
"""
Tests for the grand AI-native computer demo.
"""

import sys
import os
import unittest
import json

# Ensure the parent directory is on the path so we can import the demo module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_ai_native_grand_demo import run_demo, main


class TestGrandDemo(unittest.TestCase):
    """Test suite for the grand AI-native demo."""

    def test_run_demo_succeeds(self):
        """run_demo() should complete without raising."""
        try:
            summary = run_demo()
            self.assertIsInstance(summary, dict)
        except Exception as e:
            self.fail(f"run_demo raised an exception: {e}")

    def test_run_demo_returns_dict(self):
        """run_demo() should return a dict with expected keys."""
        summary = run_demo()
        self.assertIn("primitives_exercised", summary)
        self.assertIn("results", summary)
        self.assertIn("passes", summary)
        self.assertIn("skips", summary)

    def test_primitives_exercised_count(self):
        """primitives_exercised should be >= 8."""
        summary = run_demo()
        count = summary["primitives_exercised"]
        self.assertGreaterEqual(
            count, 8,
            f"Expected at least 8 primitives exercised, got {count}"
        )

    def test_no_real_network_or_money(self):
        """Ensure no real network calls or money transactions are made.
        This is a structural test: we verify that the demo only uses
        in-process or local primitives by checking that no external
        network or financial modules are imported."""
        # We check that the demo does not import requests, urllib, or similar
        # This is a simple heuristic; the demo is designed to be offline.
        import run_ai_native_grand_demo as demo_mod
        # Check that the module does not contain references to real network libs
        source = open(demo_mod.__file__).read()
        forbidden = ["import requests", "from requests", "import urllib.request",
                     "import socket", "import http.client", "import paypal",
                     "import stripe", "import bitcoin"]
        for token in forbidden:
            self.assertNotIn(token, source,
                             f"Demo should not use real network/money: {token}")

    def test_main_returns_int(self):
        """main() should return an int (0 for success)."""
        result = main()
        self.assertIsInstance(result, int)

    def test_main_success(self):
        """main() should return 0 when demo passes."""
        result = main()
        self.assertEqual(result, 0)

    def test_results_contain_pass_lines(self):
        """The results list should contain at least one PASS line."""
        summary = run_demo()
        passes = [r for r in summary["results"] if r.startswith("PASS")]
        self.assertGreater(len(passes), 0, "Expected at least one PASS result")

    def test_skip_does_not_crash(self):
        """SKIP lines should not cause crashes; they are expected for optional modules."""
        summary = run_demo()
        # This test just ensures no exception; skips are fine.

    def test_json_summary_format(self):
        """The summary should be JSON-serializable and contain expected structure."""
        summary = run_demo()
        json_str = json.dumps(summary)
        parsed = json.loads(json_str)
        self.assertEqual(parsed["primitives_exercised"], summary["primitives_exercised"])

    def test_demo_idempotent(self):
        """Running the demo twice should produce the same primitives_exercised count."""
        summary1 = run_demo()
        summary2 = run_demo()
        self.assertEqual(summary1["primitives_exercised"], summary2["primitives_exercised"])


if __name__ == "__main__":
    unittest.main()
