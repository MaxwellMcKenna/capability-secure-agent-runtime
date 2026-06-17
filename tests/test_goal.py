from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from agent_environment_lab.belief import Belief, BeliefStore, Surprise
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.goal import (
    Goal,
    GoalStore,
    abandon,
    achieve,
    block,
    decompose,
    evaluate,
    goal_content_id,
    priority_weighted_path,
    replan,
    try_unblock,
)
from agent_environment_lab.mcpfs import DirNode, Mcpfs, McpfsAuthorizer, McpfsPermissionDenied
from agent_environment_lab.mcpfs_goals import goals_dir
from agent_environment_lab.v0_runtime import V0Runtime


class GoalLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)

    def test_goal_creation_produces_deterministic_content_addressed_id(self) -> None:
        spec = {"kind": "max", "metric": "emails_triaged", "target_value": 50}
        left = Goal("triage 50 inbound emails by EOD", spec)
        right = Goal("triage 50 inbound emails by EOD", spec)
        self.assertEqual(left.goal_id, right.goal_id)
        self.assertEqual(left.goal_id, goal_content_id(left.description, spec, None))

    def test_goal_store_persists_and_retrieves(self) -> None:
        db_path = self.tmp_path / "goals.sqlite"
        goal = self._goal("Run successful product launch")
        store = GoalStore(db_path)
        store.register(goal)
        store.close()
        reopened = GoalStore(db_path)
        self.addCleanup(reopened.close)
        loaded = reopened.get(goal.goal_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.description, goal.description)

    def test_decompose_creates_children_with_correct_parent_id(self) -> None:
        store = self._store()
        parent = self._goal("Run successful product launch")
        store.register(parent)
        children = decompose(parent, [self._sub("Prepare launch email", 0.8)])
        self.assertEqual(children[0].parent_id, parent.goal_id)

    def test_decompose_registers_children_in_store(self) -> None:
        store = self._store()
        parent = self._goal("Run successful product launch")
        store.register(parent)
        children = decompose(parent, [self._sub("Prepare launch email", 0.8)])
        self.assertIsNotNone(store.get(children[0].goal_id))
        self.assertEqual(store.children_of(parent.goal_id)[0].goal_id, children[0].goal_id)

    def test_evaluate_returns_correct_utility_for_max_spec(self) -> None:
        goal = Goal("triage emails", {"kind": "max", "metric": "done", "target_value": 50})
        self.assertEqual(evaluate(goal, {"done": 25}), 0.5)

    def test_evaluate_returns_correct_utility_for_min_spec(self) -> None:
        goal = Goal("reduce errors", {"kind": "min", "metric": "errors", "target_value": 10})
        self.assertEqual(evaluate(goal, {"errors": 2}), 0.8)

    def test_evaluate_returns_correct_utility_for_target_spec(self) -> None:
        goal = Goal("hit launch score", {"kind": "target", "metric": "score", "target_value": 80, "scale": 20})
        self.assertEqual(evaluate(goal, {"score": 70}), 0.5)

    def test_achieve_sets_status_and_achieved_at(self) -> None:
        store = self._store()
        goal = self._goal("Publish release notes")
        store.register(goal)
        achieved = achieve(goal, {"source": "test", "done": True})
        self.assertEqual(achieved.status, "achieved")
        self.assertIsNotNone(achieved.achieved_at)
        self.assertEqual(achieved.metadata["achievement_evidence"]["source"], "test")
        self.assertEqual(store.get(goal.goal_id).status, "achieved")  # type: ignore[union-attr]

    def test_abandon_sets_status_and_reason(self) -> None:
        store = self._store()
        goal = self._goal("Publish release notes")
        store.register(goal)
        abandoned = abandon(goal, "strategy changed")
        self.assertEqual(abandoned.status, "abandoned")
        self.assertEqual(abandoned.metadata["abandon_reason"], "strategy changed")

    def test_block_sets_blocking_belief_ids(self) -> None:
        store = self._store()
        goal = self._goal("Send customer update")
        store.register(goal)
        blocked = block(goal, ["belief_low_confidence"])
        self.assertEqual(blocked.status, "blocked")
        self.assertEqual(blocked.blocking_belief_ids, ("belief_low_confidence",))

    def test_replan_abandons_children_and_creates_new_ones(self) -> None:
        store = self._store()
        parent = self._goal("Run successful product launch")
        store.register(parent)
        old_children = decompose(parent, [self._sub("Old launch plan", 0.4)])
        loaded_parent = store.get(parent.goal_id)
        self.assertIsNotNone(loaded_parent)
        replanned_parent, new_children = replan(loaded_parent, [self._sub("New launch plan", 0.9)])  # type: ignore[arg-type]
        self.assertEqual(store.get(old_children[0].goal_id).status, "abandoned")  # type: ignore[union-attr]
        self.assertEqual(store.get(new_children[0].goal_id).status, "active")  # type: ignore[union-attr]
        self.assertEqual(replanned_parent.children_ids, (new_children[0].goal_id,))

    def test_priority_weighted_path_orders_correctly(self) -> None:
        root = self._goal("Root", priority=0.6)
        child = self._goal("Child", priority=1.0, parent_id=root.goal_id)
        low = self._goal("Low", priority=0.4)
        self.assertEqual(
            [goal.goal_id for goal in priority_weighted_path([child, low, root])],
            [root.goal_id, child.goal_id, low.goal_id],
        )

    def test_list_active_filters_out_achieved_and_abandoned(self) -> None:
        store = self._store()
        active = self._goal("Active")
        achieved = replace(self._goal("Achieved"), status="achieved")
        abandoned = replace(self._goal("Abandoned"), status="abandoned")
        store.register(active)
        store.register(achieved)
        store.register(abandoned)
        self.assertEqual([goal.goal_id for goal in store.list_active()], [active.goal_id])

    def test_list_by_priority_threshold_works(self) -> None:
        store = self._store()
        low = self._goal("Low", priority=0.3)
        high = self._goal("High", priority=0.9)
        store.register(low)
        store.register(high)
        self.assertEqual([goal.goal_id for goal in store.list_by_priority(0.5)], [high.goal_id])

    def test_children_of_returns_correct_subset(self) -> None:
        store = self._store()
        parent = self._goal("Parent")
        other = self._goal("Other")
        store.register(parent)
        store.register(other)
        child = self._goal("Child", parent_id=parent.goal_id)
        store.register(child)
        self.assertEqual([goal.goal_id for goal in store.children_of(parent.goal_id)], [child.goal_id])
        self.assertEqual(store.children_of(other.goal_id), [])

    def test_ancestors_of_traverses_parent_chain(self) -> None:
        store = self._store()
        root = self._goal("Root")
        child = self._goal("Child", parent_id=root.goal_id)
        grandchild = self._goal("Grandchild", parent_id=child.goal_id)
        store.register(root)
        store.register(child)
        store.register(grandchild)
        self.assertEqual(
            [goal.goal_id for goal in store.ancestors_of(grandchild.goal_id)],
            [child.goal_id, root.goal_id],
        )

    def test_blocked_by_belief_reverse_lookup_works(self) -> None:
        store = self._store()
        blocked = block(self._goal("Blocked"), ["belief_a"])
        unblocked = self._goal("Unblocked")
        store.register(blocked)
        store.register(unblocked)
        self.assertEqual([goal.goal_id for goal in store.blocked_by_belief("belief_a")], [blocked.goal_id])

    def test_try_unblock_unblocks_when_belief_confidence_rises(self) -> None:
        goal_store = self._store()
        belief_store = BeliefStore(self.tmp_path / "beliefs.sqlite")
        self.addCleanup(belief_store.close)
        belief = Belief("launch date is stable", True, 0.3)
        belief_store.register(belief)
        goal = self._goal("Send launch announcement")
        goal_store.register(goal)
        blocked = block(goal, [belief.belief_id])
        belief_store.register(replace(belief, confidence=0.8))
        unblocked = try_unblock(blocked, belief_store)
        self.assertEqual(unblocked.status, "active")
        self.assertEqual(unblocked.blocking_belief_ids, ())

    def test_surprising_belief_flags_dependent_goals_for_replan(self) -> None:
        store = self._store()
        belief_id = "belief_launch_risk"
        goal = self._goal("Coordinate launch", metadata={"dependent_belief_ids": [belief_id]})
        store.register(goal)
        event = Surprise("launch risk", "low", "high", 0.9, dependent_beliefs=(belief_id,))
        flagged = store.mark_needs_replan_for_surprise(event)
        self.assertEqual(len(flagged), 1)
        loaded = store.get(goal.goal_id)
        self.assertTrue(loaded.metadata["needs_replan"])  # type: ignore[union-attr]

    def test_mcpfs_goals_lists_active_goals(self) -> None:
        fs, _gate, store = self._goal_fs()
        goal = self._goal("Run successful product launch")
        store.register(goal)
        self.assertIn(goal.goal_id, json.loads(str(fs.cat("/goals"))))

    def test_mcpfs_post_decompose_requires_capability(self) -> None:
        fs, gate, store = self._goal_fs()
        goal = self._goal("Run successful product launch")
        store.register(goal)
        fs.write(
            f"/goals/{goal.goal_id}/decompose",
            json.dumps({"sub_descriptions": [self._sub("Prepare launch email", 0.8)]}),
            self._goal_token(gate),
        )
        self.assertEqual(len(store.children_of(goal.goal_id)), 1)

    def test_mcpfs_post_without_capability_is_denied(self) -> None:
        fs, _gate, store = self._goal_fs()
        goal = self._goal("Run successful product launch")
        store.register(goal)
        with self.assertRaises(McpfsPermissionDenied):
            fs.write(
                f"/goals/{goal.goal_id}/decompose",
                json.dumps({"sub_descriptions": [self._sub("Prepare launch email", 0.8)]}),
            )

    def test_v0runtime_intend_helper_round_trips(self) -> None:
        runtime = V0Runtime.boot({"__base_dir__": str(self.tmp_path)})
        self.addCleanup(runtime.shutdown)
        goal = runtime.intend("Run successful product launch", self._spec(100), priority=0.8)
        loaded = runtime.goal_store.get(goal.goal_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.description, goal.description)

    def test_v0runtime_evaluation_returns_float(self) -> None:
        runtime = V0Runtime.boot({"__base_dir__": str(self.tmp_path)})
        self.addCleanup(runtime.shutdown)
        goal = runtime.intend("Run successful product launch", self._spec(100), priority=0.8)
        score = runtime.evaluation(goal.goal_id, {"progress": 25})
        self.assertIsInstance(score, float)
        self.assertEqual(score, 0.25)

    def _store(self) -> GoalStore:
        store = GoalStore(self.tmp_path / "goals.sqlite")
        self.addCleanup(store.close)
        return store

    def _goal_fs(self) -> tuple[Mcpfs, CapabilityGate, GoalStore]:
        store = self._store()
        gate = CapabilityGate(signing_key=b"goal-test-key-32-bytes-long!!!!")
        authorizer = McpfsAuthorizer(gate=gate)
        root = DirNode("", authorizer=authorizer)
        root.add(goals_dir(store, authorizer))
        return Mcpfs(root, authorizer=authorizer), gate, store

    def _goal(
        self,
        description: str,
        *,
        priority: float = 0.5,
        parent_id: str | None = None,
        metadata: dict | None = None,
    ) -> Goal:
        return Goal(
            description=description,
            utility_spec=self._spec(100),
            parent_id=parent_id,
            priority=priority,
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            metadata=metadata or {},
        )

    @staticmethod
    def _spec(target: int) -> dict:
        return {"kind": "max", "metric": "progress", "target_value": target}

    def _sub(self, description: str, priority: float) -> dict:
        return {"description": description, "utility_spec": self._spec(1), "priority": priority}

    @staticmethod
    def _goal_token(gate: CapabilityGate) -> str:
        return gate.issue(
            subject="agent:test",
            adapter="mcpfs",
            allowed_actions=("goal:decompose", "goal:achieve", "goal:abandon"),
            granted_capabilities=("goal:decompose", "goal:achieve", "goal:abandon"),
        ).token_id


if __name__ == "__main__":
    unittest.main()
