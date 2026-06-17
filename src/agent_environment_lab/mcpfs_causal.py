"""mcpfs projection for first-class causal graphs."""
from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qs

from agent_environment_lab.causal import (
    CausalGraph,
    assert_cause,
    attribution,
    find_confounders,
    intervene,
)
from agent_environment_lab.mcpfs import (
    DirNode,
    McpfsAuthRequirement,
    McpfsAuthorizer,
    McpfsNode,
    McpfsNotFound,
    VirtualFileNode,
    _json,
)


CAUSAL_ASSERT_ACTION = "causal:assert"
CAUSAL_INTERVENE_ACTION = "causal:intervene"


class CausalRootNode(DirNode):
    """Root of the `/causal` namespace."""

    def __init__(self, graph: CausalGraph, authorizer: McpfsAuthorizer) -> None:
        super().__init__("causal", authorizer=authorizer)
        self._graph = graph
        self._authorizer = authorizer
        self.add(CausalNodesNode("nodes", graph, authorizer))
        self.add(CausalEdgesNode("edges", graph, authorizer))
        self.add(CausalTraversalDirNode("causes", graph, authorizer, upstream=True))
        self.add(CausalTraversalDirNode("effects", graph, authorizer, upstream=False))
        self.add(CausalInterveneDirNode("intervene", graph, authorizer))
        self.add(CausalAttributeDirNode("attribute", graph, authorizer))

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json(
            {
                "nodes": self._graph.node_ids(),
                "edges": self._graph.edge_ids(),
            }
        )

    def child(self, name: str) -> McpfsNode:
        if name.startswith("paths?"):
            return CausalPathsNode(name, self._graph, _query(name), self._authorizer)
        if name.startswith("confounders?"):
            return CausalConfoundersNode(name, self._graph, _query(name), self._authorizer)
        return super().child(name)

    def list_children(self) -> list[str]:
        return sorted(set(super().list_children()) | {"paths?from=...&to=...", "confounders?from=...&to=..."})


class CausalNodesNode(DirNode):
    def __init__(self, name: str, graph: CausalGraph, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._graph = graph
        self._authorizer = authorizer

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json(self._graph.node_ids())

    def child(self, name: str) -> McpfsNode:
        node = self._graph.node(name)
        if node is None:
            raise McpfsNotFound(name)
        return CausalNodeFile(name, self._graph, self._authorizer)

    def list_children(self) -> list[str]:
        return self._graph.node_ids()


class CausalNodeFile(VirtualFileNode):
    def __init__(self, name: str, graph: CausalGraph, authorizer: McpfsAuthorizer) -> None:
        self._node_id = name
        self._graph = graph
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        node = self._graph.node(self._node_id)
        if node is None:
            raise McpfsNotFound(self._node_id)
        return _json(node.to_dict())


class CausalEdgesNode(DirNode):
    def __init__(self, name: str, graph: CausalGraph, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._graph = graph
        self._authorizer = authorizer
        self._write_requirement = McpfsAuthRequirement(CAUSAL_ASSERT_ACTION)
        self.last_result: dict[str, Any] | None = None

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json(self._graph.edge_ids())

    def write(self, content: bytes | str, capability_token: str | None = None) -> None:
        self._authorize_write(capability_token, {"size": _content_size(content)})
        raw = _payload(content)
        edge = assert_cause(
            self._graph,
            str(raw["source_id"]),
            str(raw["target_id"]),
            str(raw["mechanism"]),
            float(raw["strength"]),
            str(raw.get("evidence_type") or "asserted"),
            float(raw["confidence"]),
        )
        self.last_result = {"ok": True, "edge": edge.to_dict()}
        self.touch()

    def child(self, name: str) -> McpfsNode:
        edge = self._graph.edge(name)
        if edge is None:
            raise McpfsNotFound(name)
        return CausalEdgeFile(name, self._graph, self._authorizer)

    def list_children(self) -> list[str]:
        return self._graph.edge_ids()


class CausalEdgeFile(VirtualFileNode):
    def __init__(self, name: str, graph: CausalGraph, authorizer: McpfsAuthorizer) -> None:
        self._edge_id = name
        self._graph = graph
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        edge = self._graph.edge(self._edge_id)
        if edge is None:
            raise McpfsNotFound(self._edge_id)
        return _json(edge.to_dict())


class CausalTraversalDirNode(DirNode):
    def __init__(
        self,
        name: str,
        graph: CausalGraph,
        authorizer: McpfsAuthorizer,
        *,
        upstream: bool,
    ) -> None:
        super().__init__(name, authorizer=authorizer)
        self._graph = graph
        self._authorizer = authorizer
        self._upstream = upstream

    def child(self, name: str) -> McpfsNode:
        return CausalTraversalNode(name, self._graph, self._authorizer, upstream=self._upstream)

    def list_children(self) -> list[str]:
        return []


class CausalTraversalNode(VirtualFileNode):
    def __init__(
        self,
        name: str,
        graph: CausalGraph,
        authorizer: McpfsAuthorizer,
        *,
        upstream: bool,
    ) -> None:
        self._node_id = name
        self._graph = graph
        self._upstream = upstream
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        rows = (
            self._graph.causes_of(self._node_id)
            if self._upstream
            else self._graph.effects_of(self._node_id)
        )
        return _json(_traversal_rows(rows))


class CausalPathsNode(VirtualFileNode):
    def __init__(self, name: str, graph: CausalGraph, query: dict[str, list[str]], authorizer: McpfsAuthorizer) -> None:
        self._graph = graph
        self._source_id = _required_query(query, "from")
        self._target_id = _required_query(query, "to")
        self._max_depth = int(query.get("max_depth", ["5"])[0])
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([[edge.to_dict() for edge in path] for path in self._graph.paths(self._source_id, self._target_id, self._max_depth)])


class CausalConfoundersNode(VirtualFileNode):
    def __init__(self, name: str, graph: CausalGraph, query: dict[str, list[str]], authorizer: McpfsAuthorizer) -> None:
        self._graph = graph
        self._source_id = _required_query(query, "from")
        self._target_id = _required_query(query, "to")
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([node.to_dict() for node in find_confounders(self._graph, self._source_id, self._target_id)])


class CausalInterveneDirNode(DirNode):
    def __init__(self, name: str, graph: CausalGraph, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._graph = graph
        self._authorizer = authorizer

    def child(self, name: str) -> McpfsNode:
        return CausalInterveneNode(name, self._graph, self._authorizer)

    def list_children(self) -> list[str]:
        return []


class CausalInterveneNode(VirtualFileNode):
    def __init__(self, name: str, graph: CausalGraph, authorizer: McpfsAuthorizer) -> None:
        self._node_id = name
        self._graph = graph
        self.last_result: dict[str, Any] | None = None
        super().__init__(name, lambda: "", authorizer=authorizer)
        self._write_requirement = McpfsAuthRequirement(CAUSAL_INTERVENE_ACTION)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json({"last_result": self.last_result})

    def write(self, content: bytes | str, capability_token: str | None = None) -> None:
        self._authorize_write(capability_token, {"size": _content_size(content)})
        raw = _payload(content)
        set_value = raw.get("set_value", raw.get("value", raw))
        predictions = intervene(self._graph, self._node_id, set_value)
        self.last_result = {"ok": True, "predictions": predictions}
        self.touch()


class CausalAttributeDirNode(DirNode):
    def __init__(self, name: str, graph: CausalGraph, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._graph = graph
        self._authorizer = authorizer

    def child(self, name: str) -> McpfsNode:
        node_id, _, query_text = name.partition("?")
        return CausalAttributeNode(node_id, self._graph, _query_from_text(query_text), self._authorizer)

    def list_children(self) -> list[str]:
        return []


class CausalAttributeNode(VirtualFileNode):
    def __init__(self, node_id: str, graph: CausalGraph, query: dict[str, list[str]], authorizer: McpfsAuthorizer) -> None:
        self._node_id = node_id
        self._graph = graph
        self._query = query
        super().__init__(node_id, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        state: dict[str, Any] = {}
        if "state" in self._query:
            try:
                raw = json.loads(self._query["state"][0])
                state = raw if isinstance(raw, dict) else {"value": raw}
            except json.JSONDecodeError:
                state = {"value": self._query["state"][0]}
        elif "value" in self._query:
            state = {"value": _coerce_scalar(self._query["value"][0])}
        return _json(attribution(self._graph, self._node_id, state))


def causal_dir(graph: CausalGraph, authorizer: McpfsAuthorizer) -> CausalRootNode:
    """Return the `/causal` mcpfs subtree."""

    return CausalRootNode(graph, authorizer)


def _traversal_rows(rows: list[tuple[Any, list[Any]]]) -> list[dict[str, Any]]:
    return [
        {
            "node": node.to_dict(),
            "path": [edge.to_dict() for edge in path],
        }
        for node, path in rows
    ]


def _payload(content: bytes | str) -> dict[str, Any]:
    text = content.decode("utf-8") if isinstance(content, bytes) else content
    if not text.strip():
        return {}
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return {"value": text}
    if isinstance(raw, dict):
        return raw
    return {"value": raw}


def _query(name: str) -> dict[str, list[str]]:
    _, _, query_text = name.partition("?")
    return _query_from_text(query_text)


def _query_from_text(query_text: str) -> dict[str, list[str]]:
    return parse_qs(query_text)


def _required_query(query: dict[str, list[str]], key: str) -> str:
    values = query.get(key)
    if not values or values[0] == "":
        raise ValueError(f"missing query parameter: {key}")
    return values[0]


def _coerce_scalar(value: str) -> Any:
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _content_size(content: bytes | str) -> int:
    return len(content if isinstance(content, bytes) else content.encode("utf-8"))


__all__ = [
    "CAUSAL_ASSERT_ACTION",
    "CAUSAL_INTERVENE_ACTION",
    "CausalRootNode",
    "causal_dir",
]
