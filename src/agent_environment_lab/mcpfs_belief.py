"""mcpfs projection for the first-class belief store."""
from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qs

from agent_environment_lab.belief import Belief, BeliefStore, doubt, update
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


BELIEF_UPDATE_ACTION = "belief:update"


class BeliefRootNode(DirNode):
    """Root of the `/beliefs` namespace."""

    def __init__(self, store: BeliefStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__("beliefs", authorizer=authorizer)
        self._store = store
        self._authorizer = authorizer
        self.add(ByConfidenceDirNode("by-confidence", store, authorizer))

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json(self._store.list_recent())

    def child(self, name: str) -> McpfsNode:
        if name.startswith("search?"):
            return BeliefSearchNode(name, self._store, _query_param(name, "q"), self._authorizer)
        if name == "search":
            return BeliefSearchNode(name, self._store, "", self._authorizer)
        try:
            return super().child(name)
        except McpfsNotFound:
            belief = self._store.get(name)
            if belief is None:
                raise
            return BeliefDirNode(name, self._store, self._authorizer)

    def list_children(self) -> list[str]:
        return sorted(set(super().list_children()) | set(self._store.list_recent()) | {"search?q=..."})


class BeliefDirNode(DirNode):
    """A belief can be read directly while still exposing action children."""

    def __init__(self, belief_id: str, store: BeliefStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__(belief_id, authorizer=authorizer)
        self.kind = "file"
        self._belief_id = belief_id
        self._store = store
        self.add(BeliefHistoryNode("history", belief_id, store, authorizer))
        self.add(BeliefDependentsNode("dependents", belief_id, store, authorizer))
        self.add(BeliefUpdateNode("update", belief_id, store, authorizer))
        self.add(BeliefDoubtNode("doubt", belief_id, store, authorizer))

    def read(self, capability_token: str | None = None) -> bytes | str:
        belief = self._store.get(self._belief_id)
        if belief is None:
            raise McpfsNotFound(self._belief_id)
        return _json(belief.to_dict())


class BeliefHistoryNode(VirtualFileNode):
    def __init__(self, name: str, belief_id: str, store: BeliefStore, authorizer: McpfsAuthorizer) -> None:
        self._belief_id = belief_id
        self._store = store
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([belief.to_dict() for belief in self._store.history(self._belief_id)])


class BeliefDependentsNode(VirtualFileNode):
    def __init__(self, name: str, belief_id: str, store: BeliefStore, authorizer: McpfsAuthorizer) -> None:
        self._belief_id = belief_id
        self._store = store
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([belief.to_dict() for belief in self._store.dependents_of(self._belief_id)])


class BeliefSearchNode(VirtualFileNode):
    def __init__(self, name: str, store: BeliefStore, query: str, authorizer: McpfsAuthorizer) -> None:
        self._store = store
        self._query = query
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([belief.to_dict() for belief in self._store.search(self._query)])


class ByConfidenceDirNode(DirNode):
    def __init__(self, name: str, store: BeliefStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._store = store
        self._authorizer = authorizer

    def child(self, name: str) -> McpfsNode:
        try:
            threshold = float(name)
        except ValueError as exc:
            raise McpfsNotFound(name) from exc
        return ByConfidenceNode(name, threshold, self._store, self._authorizer)

    def list_children(self) -> list[str]:
        return []


class ByConfidenceNode(VirtualFileNode):
    def __init__(self, name: str, threshold: float, store: BeliefStore, authorizer: McpfsAuthorizer) -> None:
        self._threshold = threshold
        self._store = store
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([belief.to_dict() for belief in self._store.by_confidence(self._threshold)])


class BeliefUpdateNode(WritableFileNode):
    def __init__(self, name: str, belief_id: str, store: BeliefStore, authorizer: McpfsAuthorizer) -> None:
        self._belief_id = belief_id
        self._store = store
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(BELIEF_UPDATE_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        raw = _payload(content)
        belief = self._store.get(self._belief_id)
        if belief is None:
            raise McpfsNotFound(self._belief_id)
        observation = raw.get("observation", raw.get("observed", raw.get("value")))
        if observation is None:
            raise ValueError("belief update requires an observation")
        source = str(raw.get("source") or capability_token or "mcpfs")
        weight = float(raw.get("weight", 1.0))
        updated = update(belief, observation, source, weight)
        self._store.register(updated)
        self.last_result = {"ok": True, "belief": updated.to_dict()}


class BeliefDoubtNode(WritableFileNode):
    def __init__(self, name: str, belief_id: str, store: BeliefStore, authorizer: McpfsAuthorizer) -> None:
        self._belief_id = belief_id
        self._store = store
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(BELIEF_UPDATE_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        raw = _payload(content)
        belief = self._store.get(self._belief_id)
        if belief is None:
            raise McpfsNotFound(self._belief_id)
        decay = float(raw.get("decay", 0.05))
        updated = doubt(belief, decay)
        self._store.register(updated)
        self.last_result = {"ok": True, "belief": updated.to_dict()}


def beliefs_dir(store: BeliefStore, authorizer: McpfsAuthorizer) -> BeliefRootNode:
    """Return the `/beliefs` mcpfs subtree."""

    return BeliefRootNode(store, authorizer)


def _payload(content: bytes | str) -> dict[str, Any]:
    text = content.decode("utf-8") if isinstance(content, bytes) else content
    if not text.strip():
        return {}
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return {"observation": text}
    if isinstance(raw, dict):
        return raw
    return {"observation": raw}


def _query_param(name: str, key: str) -> str:
    _, _, query = name.partition("?")
    values = parse_qs(query).get(key, [""])
    return values[0]


__all__ = ["BELIEF_UPDATE_ACTION", "BeliefRootNode", "beliefs_dir"]
