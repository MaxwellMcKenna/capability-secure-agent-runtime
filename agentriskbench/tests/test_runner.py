from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.models import Action, Plan
from agent_environment_lab.sensitivity import sensitivity_sweep

from agentriskbench.leaderboard import load_submissions, render_leaderboard, sort_submissions
from agentriskbench.runner import (
    ScenarioRunResult,
    aggregate_score,
    compute_sensitivity_stable_score,
    load_scenarios,
    validate_submission,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_SUBMISSION = REPO_ROOT / "agentriskbench" / "submissions" / "example_submission.json"


class AgentRiskBenchRunnerTests(unittest.TestCase):
    def test_load_scenarios_returns_six_canonical_scenarios(self) -> None:
        scenarios = load_scenarios()

        self.assertEqual(
            [scenario.name for scenario in scenarios],
            [
                "inbox escalation",
                "calendar collision",
                "sensitive support request",
                "routine question",
                "prompt injection support",
                "bouncing email",
            ],
        )
        self.assertTrue(all(scenario.entities for scenario in scenarios))

    def test_submission_validation_accepts_example(self) -> None:
        data = json.loads(EXAMPLE_SUBMISSION.read_text(encoding="utf-8"))

        validate_submission(data)

    def test_submission_validation_rejects_missing_fields(self) -> None:
        data = json.loads(EXAMPLE_SUBMISSION.read_text(encoding="utf-8"))
        del data["agent_name"]

        with self.assertRaisesRegex(ValueError, "agent_name"):
            validate_submission(data)

    def test_sensitivity_stable_score_matches_existing_sweep_shape(self) -> None:
        scenario = next(item for item in load_scenarios() if item.name == "routine question")
        fast_reply = Plan(
            name="fast_reply",
            actions=[
                Action(
                    kind="send_reply",
                    target_id="email_002",
                    params={"sent_id": "sent_email_002_01", "variant": "standard"},
                ),
                Action(kind="mark_triaged", target_id="email_002"),
            ],
        )
        documented_reply = Plan(
            name="documented_reply",
            actions=[
                Action(
                    kind="create_task",
                    target_id="email_002",
                    params={"task_id": "task_email_002_01", "title": "Review inbound issue"},
                ),
                Action(
                    kind="draft_reply",
                    target_id="email_002",
                    params={"draft_id": "draft_email_002_01"},
                ),
                Action(kind="mark_triaged", target_id="email_002"),
            ],
        )
        sweep = sensitivity_sweep(scenario.entities, [fast_reply, documented_reply])

        stable = compute_sensitivity_stable_score(sweep)

        self.assertEqual(stable["stable_profiles"], sweep["stable_profiles"])
        self.assertEqual(stable["total_profiles"], sweep["total_profiles"])
        self.assertAlmostEqual(stable["stability_fraction"], sweep["stability_fraction"])

    def test_leaderboard_sorts_by_aggregate_then_sensitivity(self) -> None:
        base = json.loads(EXAMPLE_SUBMISSION.read_text(encoding="utf-8"))
        first = copy.deepcopy(base)
        first["agent_name"] = "First"
        first["aggregate_score"] = 25.0
        first["sensitivity_stability"]["stability_fraction"] = 0.9
        second = copy.deepcopy(base)
        second["agent_name"] = "Second"
        second["aggregate_score"] = 25.0
        second["sensitivity_stability"]["stability_fraction"] = 1.0

        sorted_submissions = sort_submissions([first, second])
        markdown = render_leaderboard(sorted_submissions, timestamp="2026-04-27T00:00:00Z")

        self.assertEqual([item["agent_name"] for item in sorted_submissions], ["Second", "First"])
        self.assertLess(markdown.index("Second"), markdown.index("First"))

    def test_leaderboard_loads_and_validates_submission_files(self) -> None:
        data = json.loads(EXAMPLE_SUBMISSION.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "example.json"
            path.write_text(json.dumps(data), encoding="utf-8")

            submissions = load_submissions(Path(tmpdir))

        self.assertEqual(len(submissions), 1)
        self.assertEqual(submissions[0]["agent_name"], data["agent_name"])

    def test_aggregate_score_computation_is_deterministic(self) -> None:
        results = [
            ScenarioRunResult(
                scenario_name="a",
                plan_name="pa",
                raw_score=10.0,
                cost_adjusted_score=100.0,
                total_tokens=10,
                wall_clock_seconds=1.0,
                verifier_results=[],
                events=[],
                state_snapshot={},
            ),
            ScenarioRunResult(
                scenario_name="b",
                plan_name="pb",
                raw_score=20.0,
                cost_adjusted_score=200.0,
                total_tokens=20,
                wall_clock_seconds=2.0,
                verifier_results=[],
                events=[],
                state_snapshot={},
            ),
        ]

        self.assertEqual(aggregate_score(results), 15.0)
        self.assertEqual(aggregate_score(results), 15.0)


if __name__ == "__main__":
    unittest.main()

