"""
Tests for M2 acceptance matrix.
"""

import json
import unittest

from agent_environment_lab.ai_native.m2_acceptance_matrix import (
    AcceptanceStatus,
    Criterion,
    MatrixEvent,
    M2AcceptanceMatrix,
    MissingRequiredInputError,
    DuplicateCriterionError,
    InvalidCategoryError,
    InvalidStatusError,
    CriterionNotFoundError,
)


class TestCriterion(unittest.TestCase):
    def test_create_valid(self):
        c = Criterion(
            criterion_id="c1",
            category="kernel",
            name="test",
            description="desc",
        )
        self.assertEqual(c.status, AcceptanceStatus.UNKNOWN)
        self.assertTrue(c.created_at)

    def test_invalid_category_raises(self):
        with self.assertRaises(InvalidCategoryError):
            Criterion(criterion_id="c1", category="invalid", name="x", description="x")

    def test_auto_id_and_timestamps(self):
        c = Criterion(
            category="memory",
            name="mem criterion",
            description="desc",
        )
        self.assertTrue(c.criterion_id)
        self.assertTrue(c.created_at)
        self.assertTrue(c.updated_at)


class TestM2AcceptanceMatrixCore(unittest.TestCase):
    def setUp(self):
        self.matrix = M2AcceptanceMatrix()

    def test_add_and_get_criterion(self):
        c = Criterion(
            criterion_id="id1",
            category="authority",
            name="auth check",
            description="must pass authority",
            required_inputs=["capability"],
        )
        self.matrix.add_criterion(c)
        retrieved = self.matrix.get_criterion("id1")
        self.assertEqual(retrieved.name, "auth check")
        self.assertEqual(retrieved.required_inputs, ["capability"])

    def test_duplicate_add_raises(self):
        c = Criterion(criterion_id="dup", category="proof", name="p", description="d")
        self.matrix.add_criterion(c)
        with self.assertRaises(DuplicateCriterionError):
            self.matrix.add_criterion(c)

    def test_get_nonexistent_raises(self):
        with self.assertRaises(CriterionNotFoundError):
            self.matrix.get_criterion("nope")

    def test_list_criteria_by_category(self):
        c1 = Criterion(criterion_id="a", category="kernel", name="k", description="k")
        c2 = Criterion(criterion_id="b", category="memory", name="m", description="m")
        self.matrix.add_criterion(c1)
        self.matrix.add_criterion(c2)
        kernel = self.matrix.list_criteria(category="kernel")
        self.assertEqual(len(kernel), 1)
        self.assertEqual(kernel[0].criterion_id, "a")

    def test_list_criteria_by_status(self):
        c = Criterion(criterion_id="s1", category="intent", name="i", description="i")
        self.matrix.add_criterion(c)
        self.matrix.evaluate("s1", "pass", context={})
        passing = self.matrix.list_criteria(status="pass")
        self.assertEqual(len(passing), 1)

    def test_remove_criterion(self):
        c = Criterion(criterion_id="rm", category="economics", name="e", description="d")
        self.matrix.add_criterion(c)
        self.matrix.remove_criterion("rm")
        with self.assertRaises(CriterionNotFoundError):
            self.matrix.get_criterion("rm")

    def test_remove_nonexistent_no_error(self):
        self.matrix.remove_criterion("ghost")  # should not raise


class TestEvaluationAndRequiredInputs(unittest.TestCase):
    def setUp(self):
        self.matrix = M2AcceptanceMatrix.with_defaults()

    def test_evaluate_success(self):
        cid = "m2-authority-001"
        self.matrix.evaluate(
            cid,
            new_status="pass",
            reason="all good",
            evidence={"score": 1.0},
            context={"capability": True, "policy": True, "authority": True},
        )
        crit = self.matrix.get_criterion(cid)
        self.assertEqual(crit.status, AcceptanceStatus.PASS)
        self.assertIn("score", crit.evidence)

    def test_missing_required_input_raises(self):
        cid = "m2-authority-001"
        with self.assertRaises(MissingRequiredInputError) as ctx:
            self.matrix.evaluate(
                cid,
                new_status="fail",
                context={"capability": True},  # missing policy and authority
            )
        self.assertIn("policy", str(ctx.exception))

    def test_invalid_status_raises(self):
        cid = "m2-authority-001"
        with self.assertRaises(InvalidStatusError):
            self.matrix.evaluate(cid, new_status="almost", context={
                "capability": True, "policy": True, "authority": True,
            })

    def test_event_log_populated(self):
        cid = "m2-authority-001"
        self.matrix.evaluate(cid, "partial", context={
            "capability": True, "policy": True, "authority": True,
        })
        events = self.matrix.events_for_criterion(cid)
        self.assertEqual(len(events), 2)  # add + evaluate
        self.assertEqual(events[-1].new_status, AcceptanceStatus.PARTIAL)

    def test_cannot_evaluate_missing_criterion(self):
        with self.assertRaises(CriterionNotFoundError):
            self.matrix.evaluate("no-such", "pass", context={"a": True})


class TestReplay(unittest.TestCase):
    def test_replay_produces_expected_state(self):
        m = M2AcceptanceMatrix()
        c = Criterion(criterion_id="r1", category="mesh", name="r", description="r",
                      required_inputs=[])
        m.add_criterion(c)
        m.evaluate("r1", "pass", context={})
        m.evaluate("r1", "fail", context={})

        replay = m.replay_state(until_event_index=1)  # up to first evaluate
        self.assertEqual(replay.get_criterion("r1").status, AcceptanceStatus.PASS)

        replay2 = m.replay_state(until_event_index=2)
        self.assertEqual(replay2.get_criterion("r1").status, AcceptanceStatus.FAIL)


class TestSerialization(unittest.TestCase):
    def setUp(self):
        self.m = M2AcceptanceMatrix.with_defaults()
        self.m.evaluate("m2-authority-001", "partial", context={
            "capability": True, "policy": True, "authority": True,
        })

    def test_to_dict_and_back(self):
        data = self.m.to_dict()
        restored = M2AcceptanceMatrix.from_dict(data)
        self.assertEqual(
            restored.get_criterion("m2-authority-001").status,
            AcceptanceStatus.PARTIAL,
        )
        # events should match length
        self.assertEqual(len(restored.events), len(self.m.events))

    def test_to_json_and_back(self):
        json_str = self.m.to_json()
        restored = M2AcceptanceMatrix.from_json(json_str)
        self.assertEqual(
            restored.get_criterion("m2-authority-001").status,
            AcceptanceStatus.PARTIAL,
        )

    def test_serialized_unknown_status_restores_correctly(self):
        m = M2AcceptanceMatrix()
        c = Criterion(criterion_id="u1", category="memory", name="u", description="u")
        m.add_criterion(c)
        data = m.to_dict()
        self.assertEqual(data["criteria"]["u1"]["status"], "unknown")
        restored = M2AcceptanceMatrix.from_dict(data)
        self.assertEqual(restored.get_criterion("u1").status, AcceptanceStatus.UNKNOWN)


class TestDefaultMatrix(unittest.TestCase):
    def test_default_contains_all_categories(self):
        m = M2AcceptanceMatrix.with_defaults()
        cats = {c.category for c in m.all_criteria()}
        from agent_environment_lab.ai_native.m2_acceptance_matrix import CATEGORIES
        for cat in CATEGORIES:
            with self.subTest(category=cat):
                self.assertIn(cat, cats, f"Missing category: {cat}")

    def test_default_criteria_count(self):
        m = M2AcceptanceMatrix.with_defaults()
        self.assertGreater(len(m.all_criteria()), 15)
        # all initially unknown
        for c in m.all_criteria():
            self.assertEqual(c.status, AcceptanceStatus.UNKNOWN)


class TestEdgeCases(unittest.TestCase):
    def test_empty_context_allowed(self):
        c = Criterion(criterion_id="ec", category="command", name="c",
                      description="d", required_inputs=[])
        m = M2AcceptanceMatrix()
        m.add_criterion(c)
        m.evaluate("ec", "pass")
        self.assertEqual(m.get_criterion("ec").status, AcceptanceStatus.PASS)

    def test_evaluate_with_none_context_treated_as_empty(self):
        c = Criterion(criterion_id="ec2", category="command", name="c",
                      description="d", required_inputs=[])
        m = M2AcceptanceMatrix()
        m.add_criterion(c)
        m.evaluate("ec2", "pass", context=None)
        self.assertEqual(m.get_criterion("ec2").status, AcceptanceStatus.PASS)


if __name__ == "__main__":
    unittest.main()
