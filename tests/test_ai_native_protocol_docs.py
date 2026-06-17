"""
Tests for the AI-native protocol objects documentation.

Asserts that the docs file exists and mentions all required terms.
"""

from __future__ import annotations

import os
import unittest

DOCS_PATH = "docs/AI_NATIVE_PROTOCOL_OBJECTS.md"

REQUIRED_TERMS = [
    "Intent",
    "StateCapsule",
    "Capability",
    "Agent",
    "Instrument",
    "Contract",
    "Proof",
    "Event",
    "Memory",
    "Constraint",
    "Resource",
    "Route",
    "Commit",
    "ObjectRef",
    "ProtocolEnvelope",
    "AINativeBundle",
    "MigrationRunner",
    "correlation_id",
    "PatchOp",
]


class TestAINativeProtocolDocs(unittest.TestCase):
    """Test that the protocol docs file exists and covers required terms."""

    def setUp(self) -> None:
        self.docs_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            DOCS_PATH,
        )

    def test_docs_file_exists(self) -> None:
        """Assert that the docs file exists."""
        self.assertTrue(
            os.path.isfile(self.docs_path),
            f"Docs file not found: {self.docs_path}",
        )

    def test_docs_mentions_required_terms(self) -> None:
        """Assert that the docs file mentions all required terms."""
        with open(self.docs_path, "r") as f:
            content = f.read()

        missing = []
        for term in REQUIRED_TERMS:
            if term not in content:
                missing.append(term)

        if missing:
            self.fail(
                f"Docs file missing required terms: {', '.join(missing)}"
            )


if __name__ == "__main__":
    unittest.main()
