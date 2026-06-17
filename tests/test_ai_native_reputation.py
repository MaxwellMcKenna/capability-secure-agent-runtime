"""
Tests for ReputationLedger.
"""

import os
import tempfile
import unittest

from src.agent_environment_lab.ai_native.reputation import ReputationLedger


class TestReputationLedger(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self._tmp.close()
        self.ledger = ReputationLedger(self._tmp.name)

    def tearDown(self) -> None:
        self.ledger.close()
        os.unlink(self._tmp.name)

    def test_record_and_score(self) -> None:
        self.ledger.record("agent-1", "task_completed", 10.0, evidence="completed successfully")
        self.ledger.record("agent-1", "task_failed", -5.0, evidence="timeout")
        score = self.ledger.score("agent-1")
        self.assertEqual(score, 5.0)

    def test_history(self) -> None:
        self.ledger.record("agent-2", "task_completed", 10.0)
        self.ledger.record("agent-2", "task_completed", 20.0)
        history = self.ledger.history("agent-2")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].score_delta, 10.0)
        self.assertEqual(history[1].score_delta, 20.0)

    def test_summarize(self) -> None:
        self.ledger.record("agent-3", "task_completed", 10.0)
        self.ledger.record("agent-3", "task_completed", 5.0)
        self.ledger.record("agent-3", "task_failed", -3.0)
        summary = self.ledger.summarize("agent-3")
        self.assertEqual(summary["score"], 12.0)
        self.assertEqual(summary["successes"], 2)
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["total_events"], 3)

    def test_persistence_across_restart(self) -> None:
        self.ledger.record("agent-persist", "task_completed", 15.0)
        self.ledger.record("agent-persist", "task_failed", -5.0)
        self.ledger.close()

        ledger2 = ReputationLedger(self._tmp.name)
        try:
            score = ledger2.score("agent-persist")
            self.assertEqual(score, 10.0)
            history = ledger2.history("agent-persist")
            self.assertEqual(len(history), 2)
            summary = ledger2.summarize("agent-persist")
            self.assertEqual(summary["score"], 10.0)
            self.assertEqual(summary["successes"], 1)
            self.assertEqual(summary["failures"], 1)
        finally:
            ledger2.close()

    def test_empty_agent(self) -> None:
        score = self.ledger.score("unknown-agent")
        self.assertEqual(score, 0.0)
        history = self.ledger.history("unknown-agent")
        self.assertEqual(history, [])
        summary = self.ledger.summarize("unknown-agent")
        self.assertEqual(summary["score"], 0.0)
        self.assertEqual(summary["successes"], 0)
        self.assertEqual(summary["failures"], 0)
        self.assertEqual(summary["total_events"], 0)


if __name__ == "__main__":
    unittest.main()
