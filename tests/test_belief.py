from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from pathlib import Path

from agent_environment_lab.belief import (
    Belief,
    BeliefStore,
    Hypothesis,
    Surprise,
    belief_content_id,
    doubt,
    merge,
    surprise,
    update,
    verify,
)
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.mcpfs import DirNode, Mcpfs, McpfsAuthorizer, McpfsPermissionDenied
from agent_environment_lab.mcpfs_belief import beliefs_dir
from agent_environment_lab.v0_runtime import V0Runtime


class BeliefLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)

    def test_belief_creation_produces_deterministic_content_addressed_id(self) -> None:
        created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        left = Belief("the user prefers Python", "Python", 0.7, evidence_sources=("src:a",), created_at=created_at)
        right = Belief("the user prefers Python", "Python", 0.7, evidence_sources=("src:a",), created_at=created_at)
        expected = belief_content_id("the user prefers Python", "Python", ("src:a",), created_at)
        self.assertEqual(left.belief_id, right.belief_id)
        self.assertEqual(left.belief_id, expected)

    def test_belief_store_persists_and_retrieves(self) -> None:
        db_path = self.tmp_path / "beliefs.sqlite"
        belief = Belief("the user prefers Python", "Python", 0.8, evidence_sources=("src:a",))
        store = BeliefStore(db_path)
        store.register(belief)
        store.close()
        reopened = BeliefStore(db_path)
        self.addCleanup(reopened.close)
        loaded = reopened.get(belief.belief_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.point_estimate, "Python")

    def test_update_returns_new_belief_with_updated_confidence_and_time(self) -> None:
        belief = Belief("the user prefers Python", "Python", 0.4, evidence_sources=("src:a",))
        updated = update(belief, "Python", "src:b")
        self.assertIsNot(updated, belief)
        self.assertGreater(updated.confidence, belief.confidence)
        self.assertGreater(updated.updated_at, belief.updated_at)

    def test_update_weight_half_moves_confidence_less_than_weight_one(self) -> None:
        belief = Belief("the user prefers Python", "Python", 0.4)
        half = update(belief, "Python", "src:b", weight=0.5)
        full = update(belief, "Python", "src:b", weight=1.0)
        self.assertLess(half.confidence - belief.confidence, full.confidence - belief.confidence)

    def test_update_preserves_evidence_sources_and_adds_new_source(self) -> None:
        belief = Belief("the user prefers Python", "Python", 0.4, evidence_sources=("src:a",))
        updated = update(belief, "Python", "src:b")
        self.assertEqual(updated.evidence_sources, ("src:a", "src:b"))
        self.assertIsNotNone(updated.last_observation_id)

    def test_surprise_is_zero_when_observed_matches_point_estimate(self) -> None:
        belief = Belief("the user prefers Python", "Python", 0.2)
        self.assertEqual(surprise(belief, "Python"), 0.0)

    def test_surprise_is_near_one_when_observed_is_unrelated(self) -> None:
        belief = Belief("the user prefers Python", "Python", 1.0)
        self.assertGreaterEqual(surprise(belief, "zzzzzz"), 0.95)

    def test_doubt_reduces_confidence_by_exact_decay(self) -> None:
        belief = Belief("the user prefers Python", "Python", 0.8)
        self.assertEqual(doubt(belief, 0.05).confidence, 0.75)

    def test_doubt_never_goes_below_zero(self) -> None:
        belief = Belief("the user prefers Python", "Python", 0.03)
        self.assertEqual(doubt(belief, 0.5).confidence, 0.0)

    def test_merge_weighted_average_computes_weighted_mean_confidence(self) -> None:
        left = Belief("runtime mode", "safe", 0.2, evidence_sources=("a",))
        right = Belief("runtime mode", "safe", 0.8, evidence_sources=("b",))
        merged = merge([left, right], "weighted_average")
        self.assertAlmostEqual(merged.confidence, 0.5)

    def test_merge_max_confidence_returns_most_confident_input(self) -> None:
        left = Belief("runtime mode", "safe", 0.2)
        right = Belief("runtime mode", "fast", 0.8)
        self.assertIs(merge([left, right], "max_confidence"), right)

    def test_verify_consistent_evidence_raises_confidence(self) -> None:
        belief = Belief("the user prefers Python", "Python", 0.5)
        verified = verify(belief, {"observed": "Python", "source": "src:b"})
        self.assertGreater(verified.confidence, belief.confidence)

    def test_verify_inconsistent_evidence_lowers_confidence(self) -> None:
        belief = Belief("the user prefers Python", "Python", 0.8)
        verified = verify(belief, {"observed": "Java", "source": "src:b"})
        self.assertLess(verified.confidence, belief.confidence)

    def test_hypothesis_can_be_promoted_to_belief_via_verify(self) -> None:
        hypothesis = Hypothesis("the user prefers Python", "Python", 0.4)
        promoted = verify(hypothesis, {"observed": "Python"})
        self.assertIs(type(promoted), Belief)
        self.assertGreater(promoted.confidence, hypothesis.confidence)

    def test_belief_store_dependents_of_returns_reverse_deps(self) -> None:
        store = BeliefStore(self.tmp_path / "beliefs.sqlite")
        self.addCleanup(store.close)
        parent = Belief("parent", "yes", 0.9)
        child = Belief("child", "yes", 0.8, dependencies=(parent.belief_id,))
        store.register(parent)
        store.register(child)
        self.assertEqual([belief.belief_id for belief in store.dependents_of(parent.belief_id)], [child.belief_id])

    def test_belief_store_by_confidence_filters_correctly(self) -> None:
        store = BeliefStore(self.tmp_path / "beliefs.sqlite")
        self.addCleanup(store.close)
        low = Belief("low confidence", "x", 0.2)
        high = Belief("high confidence", "x", 0.9)
        store.register(low)
        store.register(high)
        self.assertEqual([belief.belief_id for belief in store.by_confidence(0.5)], [high.belief_id])

    def test_belief_store_search_finds_by_proposition_substring(self) -> None:
        store = BeliefStore(self.tmp_path / "beliefs.sqlite")
        self.addCleanup(store.close)
        belief = Belief("the user prefers Python", "Python", 0.9)
        store.register(belief)
        self.assertEqual(store.search("prefers")[0].belief_id, belief.belief_id)

    def test_mcpfs_beliefs_lists_registered_beliefs(self) -> None:
        fs, _gate, store = self._belief_fs()
        belief = Belief("the user prefers Python", "Python", 0.9)
        store.register(belief)
        self.assertIn(belief.belief_id, fs.ls("/beliefs"))
        self.assertIn(belief.belief_id, json.loads(str(fs.cat("/beliefs"))))

    def test_mcpfs_update_with_capability_succeeds(self) -> None:
        fs, gate, store = self._belief_fs()
        belief = Belief("the user prefers Python", "Python", 0.4)
        store.register(belief)
        token = self._belief_token(gate)
        fs.write(f"/beliefs/{belief.belief_id}/update", json.dumps({"observation": "Python", "source": "test"}), token)
        updated = store.get(belief.belief_id)
        self.assertIsNotNone(updated)
        self.assertGreater(updated.confidence, belief.confidence)

    def test_mcpfs_update_without_capability_is_denied(self) -> None:
        fs, _gate, store = self._belief_fs()
        belief = Belief("the user prefers Python", "Python", 0.4)
        store.register(belief)
        with self.assertRaises(McpfsPermissionDenied):
            fs.write(f"/beliefs/{belief.belief_id}/update", json.dumps({"observation": "Python"}))

    def test_mcpfs_history_returns_prior_versions(self) -> None:
        fs, gate, store = self._belief_fs()
        belief = Belief("the user prefers Python", "Python", 0.4)
        store.register(belief)
        fs.write(
            f"/beliefs/{belief.belief_id}/update",
            json.dumps({"observation": "Python", "source": "test"}),
            self._belief_token(gate),
        )
        history = json.loads(str(fs.cat(f"/beliefs/{belief.belief_id}/history")))
        self.assertEqual(len(history), 2)

    def test_v0runtime_believe_helper_round_trips_through_store(self) -> None:
        runtime = V0Runtime.boot({"__base_dir__": str(self.tmp_path)})
        self.addCleanup(runtime.shutdown)
        belief = runtime.believe("the user prefers Python", "Python", 0.7, ("src:a",))
        loaded = runtime.belief_store.get(belief.belief_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.point_estimate, "Python")

    def test_v0runtime_surprise_check_returns_valid_surprise(self) -> None:
        runtime = V0Runtime.boot({"__base_dir__": str(self.tmp_path)})
        self.addCleanup(runtime.shutdown)
        belief = runtime.believe("the user prefers Python", "Python", 1.0, ("src:a",))
        event = runtime.surprise_check(belief.belief_id, "Rust")
        self.assertIsInstance(event, Surprise)
        self.assertEqual(event.proposition, belief.proposition)
        self.assertGreater(event.magnitude, 0.0)

    def test_surprise_dataclass_is_content_addressed_and_immutable(self) -> None:
        occurred_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        left = Surprise("runtime mode", "safe", "fast", 1.0, occurred_at, ("b1",))
        right = Surprise("runtime mode", "safe", "fast", 1.0, occurred_at, ("b1",))
        self.assertEqual(left.surprise_id, right.surprise_id)
        with self.assertRaises(FrozenInstanceError):
            left.magnitude = 0.0  # type: ignore[misc]

    def _belief_fs(self) -> tuple[Mcpfs, CapabilityGate, BeliefStore]:
        store = BeliefStore(self.tmp_path / "beliefs.sqlite")
        self.addCleanup(store.close)
        gate = CapabilityGate(signing_key=b"belief-test-key-32-bytes-long!!")
        authorizer = McpfsAuthorizer(gate=gate)
        root = DirNode("", authorizer=authorizer)
        root.add(beliefs_dir(store, authorizer))
        return Mcpfs(root, authorizer=authorizer), gate, store

    @staticmethod
    def _belief_token(gate: CapabilityGate) -> str:
        return gate.issue(
            subject="agent:test",
            adapter="mcpfs",
            allowed_actions=("belief:update",),
            granted_capabilities=("belief:update",),
        ).token_id


if __name__ == "__main__":
    unittest.main()
