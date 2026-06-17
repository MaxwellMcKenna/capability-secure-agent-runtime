"""mcpfs projection for federated runtime discovery and delegation."""
from __future__ import annotations

import json
from typing import Any, Callable

from agent_environment_lab.federation import (
    CROSS_NODE_DELEGATE_ACTION,
    DELEGATE_ACTION_DEFINITION,
    FederationError,
    FederationNode,
)
from agent_environment_lab.mcpfs import (
    DirNode,
    DynamicDirNode,
    Mcpfs,
    McpfsAuthRequirement,
    McpfsAuthorizer,
    McpfsPermissionDenied,
    VirtualFileNode,
    WritableFileNode,
    _json,
)


class ReadableDynamicDirNode(DynamicDirNode):
    """Dynamic directory that also has a JSON representation for reads."""

    def __init__(
        self,
        name: str,
        reader: Callable[[], bytes | str],
        provider: Callable[[], dict[str, Any]],
        *,
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        super().__init__(name, provider, authorizer=authorizer)
        self._reader = reader

    def read(self, capability_token: str | None = None) -> bytes | str:
        return self._reader()


class FederationAdapter:
    """Expose federated peers, delegation, and revocation feeds under /federation."""

    def __init__(
        self,
        federation: FederationNode,
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        self._federation = federation
        self._authorizer = authorizer or McpfsAuthorizer()
        self._last_results: dict[str, Any] = {}

    def mount(self) -> DynamicDirNode:
        return ReadableDynamicDirNode("federation", self._peer_ids_json, self._children, authorizer=self._authorizer)

    def _children(self) -> dict[str, Any]:
        children: dict[str, Any] = {
            peer.node_id: self._peer_dir(peer.node_id)
            for peer in self._federation.get_peers()
        }
        children["revocation-feed"] = VirtualFileNode(
            "revocation-feed",
            lambda: _json(self._federation.revocation_events()),
            authorizer=self._authorizer,
        )
        return children

    def _peer_dir(self, node_id: str) -> DynamicDirNode:
        return ReadableDynamicDirNode(
            node_id,
            lambda node_id=node_id: _json(self._peer_payload(node_id)),
            lambda node_id=node_id: self._peer_children(node_id),
            authorizer=self._authorizer,
        )

    def _peer_children(self, node_id: str) -> dict[str, Any]:
        return {
            "delegate": DelegateFileNode(
                "delegate",
                self._federation,
                node_id,
                self._last_results,
                authorizer=self._authorizer,
            )
        }

    def _peer_ids_json(self) -> str:
        return _json([peer.node_id for peer in self._federation.get_peers()])

    def _peer_payload(self, node_id: str) -> dict[str, Any]:
        for peer in self._federation.get_peers():
            if peer.node_id == node_id:
                return peer.to_dict()
        raise FederationError(f"unknown peer: {node_id}")


class DelegateFileNode(WritableFileNode):
    """Writable federation endpoint for POST-like cross-node delegation."""

    def __init__(
        self,
        name: str,
        federation: FederationNode,
        target_node_id: str,
        last_results: dict[str, Any],
        *,
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        self._federation = federation
        self._target_node_id = target_node_id
        self._last_results = last_results
        super().__init__(
            name,
            reader=self._read_last,
            parent=None,
            owner="federation",
            write_requirement=McpfsAuthRequirement(
                action_kind=CROSS_NODE_DELEGATE_ACTION,
                adapter_name="federation",
                action_def=DELEGATE_ACTION_DEFINITION,
            ),
            authorizer=authorizer,
        )

    def write(self, content: bytes | str, capability_token: str | None = None) -> None:
        payload = _json_payload(content)
        skill_id = str(payload.get("skill_id") or "")
        args = payload.get("args") or {}
        if not skill_id:
            raise ValueError("delegation payload requires skill_id")
        if not isinstance(args, dict):
            raise ValueError("delegation args must be a JSON object")
        self._authorize_write(
            capability_token,
            {
                "size": _content_size(content),
                "target_node": self._target_node_id,
                "skill_id": skill_id,
            },
        )
        if capability_token is None:
            raise McpfsPermissionDenied("no capability presented")
        token = self._federation.runtime.gate.get(capability_token)
        if token is None:
            raise McpfsPermissionDenied("unknown capability")
        try:
            self._last_results[self._target_node_id] = self._federation.delegate(self._target_node_id, skill_id, args, token)
        except FederationError as exc:
            raise McpfsPermissionDenied(str(exc)) from exc
        self.touch()

    def _read_last(self) -> str:
        return _json({"last_result": self._last_results.get(self._target_node_id)})


def federation_dir(
    federation: FederationNode,
    authorizer: McpfsAuthorizer | None = None,
) -> DynamicDirNode:
    return FederationAdapter(federation, authorizer).mount()


def mount_federation(
    target: Mcpfs | DirNode,
    federation: FederationNode,
    authorizer: McpfsAuthorizer | None = None,
) -> Mcpfs | DirNode:
    root = target.root if isinstance(target, Mcpfs) else target
    try:
        root.remove("federation")
    except Exception:
        pass
    root.add(federation_dir(federation, authorizer))
    return target


def _json_payload(content: bytes | str) -> dict[str, Any]:
    text = content.decode("utf-8") if isinstance(content, bytes) else content
    payload = json.loads(text.strip() or "{}")
    if not isinstance(payload, dict):
        raise ValueError("delegation payload must be a JSON object")
    return payload


def _content_size(content: bytes | str) -> int:
    return len(content if isinstance(content, bytes) else content.encode("utf-8"))


__all__ = ["FederationAdapter", "DelegateFileNode", "federation_dir", "mount_federation"]
