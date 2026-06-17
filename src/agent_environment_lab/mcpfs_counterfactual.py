"""mcpfs projection for first-class counterfactual branches."""
from __future__ import annotations

import json
from typing import Any, Callable

from agent_environment_lab.causal import CausalGraph
from agent_environment_lab.counterfactual import (
    CounterfactualEngine,
    Intervention,
    imagine,
    merge,
    regret,
    top_alternatives,
)
from agent_environment_lab.goal import GoalStore
from agent_environment_lab.mcpfs import (
    DirNode,
    McpfsAuthRequirement,
    McpfsAuthorizer,
    McpfsNode,
    McpfsNotFound,
    VirtualFileNode,
    WritableFileNode,
    _json,
)


COUNTERFACTUAL_IMAGINE_ACTION = "counterfactual:imagine"
COUNTERFACTUAL_EXPLORE_ACTION = "counterfactual:explore"
COUNTERFACTUAL_MERGE_ACTION = "counterfactual:merge"


class CounterfactualRootNode(DirNode):
    """Root of the `/counterfactual` namespace."""

    def __init__(
        self,
        engine: CounterfactualEngine,
        causal_graph: CausalGraph,
        goal_store: GoalStore,
        authorizer: McpfsAuthorizer,
        current_state_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        super().__init__("counterfactual", authorizer=authorizer)
        self._engine = engine
        self._causal_graph = causal_graph
        self._goal_store = goal_store
        self._authorizer = authorizer
        self._current_state_provider = current_state_provider
        self.add(CounterfactualImagineNode("imagine", engine, causal_graph, authorizer))
        self.add(CounterfactualFromDirNode("from", engine, authorizer))
        self.add(CounterfactualRegretDirNode("regret", engine, goal_store, authorizer, current_state_provider))
        self.add(CounterfactualTopForGoalDirNode("top-for-goal", engine, authorizer))

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([branch.branch_id for branch in self._engine.list_active()])

    def child(self, name: str) -> McpfsNode:
        try:
            return super().child(name)
        except McpfsNotFound:
            branch = self._engine.get(name)
            if branch is None:
                raise
            return CounterfactualBranchDirNode(
                name,
                self._engine,
                self._goal_store,
                self._authorizer,
                self._current_state_provider,
            )

    def list_children(self) -> list[str]:
        branch_ids = {branch.branch_id for branch in self._engine.all_branches()}
        return sorted(set(super().list_children()) | branch_ids)


class CounterfactualBranchDirNode(DirNode):
    """A branch can be read directly while exposing action children."""

    def __init__(
        self,
        branch_id: str,
        engine: CounterfactualEngine,
        goal_store: GoalStore,
        authorizer: McpfsAuthorizer,
        current_state_provider: Callable[[], dict[str, Any]] | None,
    ) -> None:
        super().__init__(branch_id, authorizer=authorizer)
        self.kind = "file"
        self._branch_id = branch_id
        self._engine = engine
        self.add(CounterfactualExploreNode("explore", branch_id, engine, authorizer))
        self.add(CounterfactualMergeNode("merge", branch_id, engine, authorizer, current_state_provider))
        self.add(CounterfactualRegretNode("regret", branch_id, engine, goal_store, authorizer, current_state_provider))

    def read(self, capability_token: str | None = None) -> bytes | str:
        branch = self._engine.get(self._branch_id)
        if branch is None:
            raise McpfsNotFound(self._branch_id)
        return _json(branch.to_dict())


class CounterfactualImagineNode(WritableFileNode):
    def __init__(
        self,
        name: str,
        engine: CounterfactualEngine,
        causal_graph: CausalGraph,
        authorizer: McpfsAuthorizer,
    ) -> None:
        self._engine = engine
        self._causal_graph = causal_graph
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(COUNTERFACTUAL_IMAGINE_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        raw = _payload(content)
        actual_state = dict(raw.get("actual_state", raw.get("current_state", self._engine.current_actual_state or {})))
        interventions = _interventions(raw.get("interventions", ()))
        max_depth = int(raw.get("max_depth", 4))
        branch = imagine(actual_state, interventions, self._causal_graph, max_depth=max_depth)
        self._engine.current_actual_state = dict(actual_state)
        self._engine.register_branch(branch)
        self.last_result = {"ok": True, "branch": branch.to_dict()}


class CounterfactualExploreNode(WritableFileNode):
    def __init__(self, name: str, branch_id: str, engine: CounterfactualEngine, authorizer: McpfsAuthorizer) -> None:
        self._branch_id = branch_id
        self._engine = engine
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(COUNTERFACTUAL_EXPLORE_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        branch = self._engine.mark_explored(self._branch_id)
        self.last_result = {"ok": True, "branch": branch.to_dict()}


class CounterfactualMergeNode(WritableFileNode):
    def __init__(
        self,
        name: str,
        branch_id: str,
        engine: CounterfactualEngine,
        authorizer: McpfsAuthorizer,
        current_state_provider: Callable[[], dict[str, Any]] | None,
    ) -> None:
        self._branch_id = branch_id
        self._engine = engine
        self._current_state_provider = current_state_provider
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(COUNTERFACTUAL_MERGE_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        raw = _payload(content)
        branch = self._engine.get(self._branch_id)
        if branch is None:
            raise McpfsNotFound(self._branch_id)
        actual_state = raw.get("actual_state")
        if not isinstance(actual_state, dict):
            actual_state = _current_state(self._engine, self._current_state_provider)
        promoted = merge(branch, dict(actual_state))
        self._engine.current_actual_state = dict(promoted)
        self.last_result = {"ok": True, "actual_state": promoted}


class CounterfactualFromDirNode(DirNode):
    def __init__(self, name: str, engine: CounterfactualEngine, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._engine = engine
        self._authorizer = authorizer

    def child(self, name: str) -> McpfsNode:
        return CounterfactualFromNode(name, self._engine, self._authorizer)

    def list_children(self) -> list[str]:
        return []


class CounterfactualFromNode(VirtualFileNode):
    def __init__(self, state_hash: str, engine: CounterfactualEngine, authorizer: McpfsAuthorizer) -> None:
        self._state_hash = state_hash
        self._engine = engine
        super().__init__(state_hash, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([branch.to_dict() for branch in self._engine.branches_from(self._state_hash)])


class CounterfactualRegretDirNode(DirNode):
    def __init__(
        self,
        name: str,
        engine: CounterfactualEngine,
        goal_store: GoalStore,
        authorizer: McpfsAuthorizer,
        current_state_provider: Callable[[], dict[str, Any]] | None,
    ) -> None:
        super().__init__(name, authorizer=authorizer)
        self._engine = engine
        self._goal_store = goal_store
        self._authorizer = authorizer
        self._current_state_provider = current_state_provider

    def child(self, name: str) -> McpfsNode:
        return CounterfactualRegretNode(name, name, self._engine, self._goal_store, self._authorizer, self._current_state_provider)

    def list_children(self) -> list[str]:
        return []


class CounterfactualRegretNode(VirtualFileNode):
    def __init__(
        self,
        name: str,
        branch_id: str,
        engine: CounterfactualEngine,
        goal_store: GoalStore,
        authorizer: McpfsAuthorizer,
        current_state_provider: Callable[[], dict[str, Any]] | None,
    ) -> None:
        self._branch_id = branch_id
        self._engine = engine
        self._goal_store = goal_store
        self._current_state_provider = current_state_provider
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        branch = self._engine.get(self._branch_id)
        if branch is None:
            raise McpfsNotFound(self._branch_id)
        return _json(
            {
                "branch_id": self._branch_id,
                "regret": regret(_current_state(self._engine, self._current_state_provider), branch, self._goal_store),
            }
        )


class CounterfactualTopForGoalDirNode(DirNode):
    def __init__(self, name: str, engine: CounterfactualEngine, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._engine = engine
        self._authorizer = authorizer

    def child(self, name: str) -> McpfsNode:
        return CounterfactualTopForGoalNode(name, self._engine, self._authorizer)

    def list_children(self) -> list[str]:
        return []


class CounterfactualTopForGoalNode(VirtualFileNode):
    def __init__(self, goal_id: str, engine: CounterfactualEngine, authorizer: McpfsAuthorizer) -> None:
        self._goal_id = goal_id
        self._engine = engine
        super().__init__(goal_id, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([branch.to_dict() for branch in top_alternatives(self._engine, self._goal_id)])


def counterfactual_dir(
    engine: CounterfactualEngine,
    causal_graph: CausalGraph,
    goal_store: GoalStore,
    authorizer: McpfsAuthorizer,
    current_state_provider: Callable[[], dict[str, Any]] | None = None,
) -> CounterfactualRootNode:
    """Return the `/counterfactual` mcpfs subtree."""

    return CounterfactualRootNode(engine, causal_graph, goal_store, authorizer, current_state_provider)


def _payload(content: bytes | str) -> dict[str, Any]:
    text = content.decode("utf-8") if isinstance(content, bytes) else content
    if not text.strip():
        return {}
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("counterfactual payload must be a JSON object")
    return raw


def _interventions(raw: Any) -> list[Intervention]:
    if not isinstance(raw, list):
        raise ValueError("counterfactual imagine requires interventions list")
    interventions: list[Intervention] = []
    for item in raw:
        if isinstance(item, Intervention):
            interventions.append(item)
            continue
        if not isinstance(item, dict):
            raise ValueError("each intervention must be a JSON object")
        interventions.append(
            Intervention(
                intervention_id=str(item.get("intervention_id") or ""),
                target_node_id=str(item.get("target_node_id") or ""),
                target_belief_id=None if item.get("target_belief_id") is None else str(item["target_belief_id"]),
                new_value=item.get("new_value"),
                intervention_kind=str(item.get("intervention_kind") or "set"),
                rationale=str(item.get("rationale") or ""),
            )
        )
    return interventions


def _current_state(
    engine: CounterfactualEngine,
    provider: Callable[[], dict[str, Any]] | None,
) -> dict[str, Any]:
    if provider is not None:
        state = provider()
        if isinstance(state, dict):
            return dict(state)
    return dict(engine.current_actual_state)


__all__ = [
    "COUNTERFACTUAL_EXPLORE_ACTION",
    "COUNTERFACTUAL_IMAGINE_ACTION",
    "COUNTERFACTUAL_MERGE_ACTION",
    "CounterfactualRootNode",
    "counterfactual_dir",
]
