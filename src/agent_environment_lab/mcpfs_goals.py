"""mcpfs projection for first-class goals."""
from __future__ import annotations

import json
from typing import Any

from agent_environment_lab.goal import GoalStore, abandon, achieve, decompose, priority_weighted_path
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


GOAL_DECOMPOSE_ACTION = "goal:decompose"
GOAL_ACHIEVE_ACTION = "goal:achieve"
GOAL_ABANDON_ACTION = "goal:abandon"


class GoalRootNode(DirNode):
    """Root of the `/goals` namespace."""

    def __init__(self, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__("goals", authorizer=authorizer)
        self._store = store
        self._authorizer = authorizer
        self.add(ByPriorityDirNode("by-priority", store, authorizer))
        self.add(BlockedByDirNode("blocked-by", store, authorizer))
        self.add(GoalPathNode("path", store, authorizer))

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([goal.goal_id for goal in self._store.list_active()])

    def child(self, name: str) -> McpfsNode:
        try:
            return super().child(name)
        except McpfsNotFound:
            goal = self._store.get(name)
            if goal is None:
                raise
            return GoalDirNode(name, self._store, self._authorizer)

    def list_children(self) -> list[str]:
        goal_ids = {goal.goal_id for goal in self._store.all_current()}
        return sorted(set(super().list_children()) | goal_ids)


class GoalDirNode(DirNode):
    """A goal can be read directly while exposing action children."""

    def __init__(self, goal_id: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__(goal_id, authorizer=authorizer)
        self.kind = "file"
        self._goal_id = goal_id
        self._store = store
        self.add(GoalChildrenNode("children", goal_id, store, authorizer))
        self.add(GoalAncestorsNode("ancestors", goal_id, store, authorizer))
        self.add(GoalDecomposeNode("decompose", goal_id, store, authorizer))
        self.add(GoalAchieveNode("achieve", goal_id, store, authorizer))
        self.add(GoalAbandonNode("abandon", goal_id, store, authorizer))

    def read(self, capability_token: str | None = None) -> bytes | str:
        goal = self._store.get(self._goal_id)
        if goal is None:
            raise McpfsNotFound(self._goal_id)
        return _json(goal.to_dict())


class GoalChildrenNode(VirtualFileNode):
    def __init__(self, name: str, goal_id: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        self._goal_id = goal_id
        self._store = store
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([goal.to_dict() for goal in self._store.children_of(self._goal_id)])


class GoalAncestorsNode(VirtualFileNode):
    def __init__(self, name: str, goal_id: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        self._goal_id = goal_id
        self._store = store
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([goal.to_dict() for goal in self._store.ancestors_of(self._goal_id)])


class GoalDecomposeNode(WritableFileNode):
    def __init__(self, name: str, goal_id: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        self._goal_id = goal_id
        self._store = store
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(GOAL_DECOMPOSE_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        raw = _payload(content)
        sub_descriptions = _sub_descriptions(raw)
        goal = self._store.get(self._goal_id)
        if goal is None:
            raise McpfsNotFound(self._goal_id)
        children = decompose(goal, sub_descriptions)
        self.last_result = {"ok": True, "children": [child.to_dict() for child in children]}


class GoalAchieveNode(WritableFileNode):
    def __init__(self, name: str, goal_id: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        self._goal_id = goal_id
        self._store = store
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(GOAL_ACHIEVE_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        raw = _payload(content)
        evidence = dict(raw.get("evidence", raw)) if isinstance(raw, dict) else {"value": raw}
        goal = self._store.get(self._goal_id)
        if goal is None:
            raise McpfsNotFound(self._goal_id)
        updated = achieve(goal, evidence)
        self.last_result = {"ok": True, "goal": updated.to_dict()}


class GoalAbandonNode(WritableFileNode):
    def __init__(self, name: str, goal_id: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        self._goal_id = goal_id
        self._store = store
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(GOAL_ABANDON_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        raw = _payload(content)
        if isinstance(raw, dict):
            reason = str(raw.get("reason") or raw.get("abandon_reason") or "abandoned via mcpfs")
        else:
            reason = str(raw or "abandoned via mcpfs")
        goal = self._store.get(self._goal_id)
        if goal is None:
            raise McpfsNotFound(self._goal_id)
        updated = abandon(goal, reason)
        self.last_result = {"ok": True, "goal": updated.to_dict()}


class ByPriorityDirNode(DirNode):
    def __init__(self, name: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._store = store
        self._authorizer = authorizer

    def child(self, name: str) -> McpfsNode:
        try:
            min_priority = float(name)
        except ValueError as exc:
            raise McpfsNotFound(name) from exc
        return ByPriorityNode(name, min_priority, self._store, self._authorizer)

    def list_children(self) -> list[str]:
        return []


class ByPriorityNode(VirtualFileNode):
    def __init__(self, name: str, min_priority: float, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        self._min_priority = min_priority
        self._store = store
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([goal.to_dict() for goal in self._store.list_by_priority(self._min_priority)])


class BlockedByDirNode(DirNode):
    def __init__(self, name: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._store = store
        self._authorizer = authorizer

    def child(self, name: str) -> McpfsNode:
        return BlockedByNode(name, name, self._store, self._authorizer)

    def list_children(self) -> list[str]:
        return []


class BlockedByNode(VirtualFileNode):
    def __init__(self, name: str, belief_id: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        self._belief_id = belief_id
        self._store = store
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([goal.to_dict() for goal in self._store.blocked_by_belief(self._belief_id)])


class GoalPathNode(VirtualFileNode):
    def __init__(self, name: str, store: GoalStore, authorizer: McpfsAuthorizer) -> None:
        self._store = store
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([goal.to_dict() for goal in priority_weighted_path(self._store.list_active())])


def goals_dir(store: GoalStore, authorizer: McpfsAuthorizer) -> GoalRootNode:
    """Return the `/goals` mcpfs subtree."""

    return GoalRootNode(store, authorizer)


def _payload(content: bytes | str) -> Any:
    text = content.decode("utf-8") if isinstance(content, bytes) else content
    if not text.strip():
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _sub_descriptions(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        candidates = raw
    elif isinstance(raw, dict):
        candidates = raw.get("sub_descriptions", raw.get("children", raw.get("goals", [])))
    else:
        candidates = []
    if not isinstance(candidates, list):
        raise ValueError("decompose requires a list of sub-descriptions")
    out: list[dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, dict):
            raise ValueError("each sub-description must be a JSON object")
        out.append(item)
    return out


__all__ = [
    "GOAL_ABANDON_ACTION",
    "GOAL_ACHIEVE_ACTION",
    "GOAL_DECOMPOSE_ACTION",
    "GoalRootNode",
    "goals_dir",
]
