"""Unittest coverage for dispute evidence parsing."""

from __future__ import annotations

import tempfile
import unittest
import uuid
from pathlib import Path

from agent_environment_lab.ai_native.dispute import DisputeResolver


class DisputeEvidenceParsingUnittest(unittest.TestCase):
    def test_evidence_round_trips_as_json(self) -> None:
        resolver = DisputeResolver(":memory:")
        case = resolver.open_case(
            ref="contract:json",
            claimant="alice",
            respondent="bob",
            claim="missing delivery",
            evidence=[{"kind": "receipt", "passed": True}],
        )

        resolver.add_evidence(case.case_id, "operator_note")
        restored = resolver.get_case(case.case_id)

        self.assertIsNotNone(restored)
        self.assertEqual(
            restored.evidence,
            [{"kind": "receipt", "passed": True}, "operator_note"],
        )

    def test_malformed_evidence_does_not_execute_python(self) -> None:
        resolver = DisputeResolver(":memory:")
        marker = Path(tempfile.gettempdir()) / f"agent_lab_dispute_eval_{uuid.uuid4().hex}"
        payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('owned')"
        resolver._conn.execute(
            """
            INSERT INTO dispute_cases
            (case_id, ref, claimant, respondent, claim, evidence, created_at, resolved)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("evil", "contract:evil", "alice", "bob", "malformed", payload, "now", 0),
        )
        resolver._conn.commit()

        with self.assertRaises((SyntaxError, ValueError)):
            resolver.get_case("evil")

        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
