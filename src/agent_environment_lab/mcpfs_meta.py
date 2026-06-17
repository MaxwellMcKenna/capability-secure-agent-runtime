"""mcpfs projection for the meta-cognitive self-model layer."""
from __future__ import annotations

import json
from typing import Any, Callable

from agent_environment_lab.mcpfs import (
    DirNode,
    McpfsAuthRequirement,
    McpfsAuthorizer,
    McpfsNode,
    McpfsNotFound,
    McpfsPermissionDenied,
    VirtualFileNode,
    WritableFileNode,
    _json,
)
from agent_environment_lab.meta_cognitive import (
    KnowledgeGap,
    MetaCognitiveStore,
    MetaState,
    Reflection,
    snapshot as meta_snapshot,
)


META_SNAPSHOT_ACTION = "meta:snapshot"
META_REFLECT_ACTION = "meta:reflect"
META_RESOLVE_ACTION = "meta:resolve"


class MetaRootNode(DirNode):
    """Root of the `/meta` namespace."""

    def __init__(
        self,
        name: str,
        store: MetaCognitiveStore,
        authorizer: McpfsAuthorizer,
        snapshot_cb: Callable[[], MetaState] | None = None,
        reflect_cb: Callable[[], list[Reflection]] | None = None,
        gaps_resolve_cb: Callable[[str, str], KnowledgeGap | None] | None = None,
    ) -> None:
        super().__init__(name, authorizer=authorizer)
        self._store = store
        self._authorizer = authorizer
        self._snapshot_cb = snapshot_cb
        self._reflect_cb = reflect_cb
        self._gaps_resolve_cb = gaps_resolve_cb
        self.add(MetaLatestNode("", store, authorizer))  # will be accessed via /
        self.add(MetaHistoryNode("history", store, authorizer))
        self.add(MetaGapsRootNode("gaps", store, authorizer, self._gaps_resolve_cb))
        self.add(MetaReflectionsRootNode("reflections", store, authorizer))
        self.add(MetaSnapshotActionNode("snapshot", store, authorizer, self._snapshot_cb))
        self.add(MetaReflectActionNode("reflect", store, authorizer, self._reflect_cb))

    def read(self, capability_token: str | None = None) -> bytes | str:
        """GET /meta/ returns latest state."""
        latest = self._store.latest_state()
        if latest is None:
            raise McpfsNotFound("no meta state recorded")
        return _json(latest.to_dict())

    def child(self, name: str) -> McpfsNode:
        # Route dynamic meta_state_id paths
        if name == "":
            return self  # handle root
        try:
            return super().child(name)
        except McpfsNotFound:
            # Might be a meta_state_id
            state = self._store.latest_state()  # ideally we could lookup but store doesn't have get_by_id
            # We'll implement a simple fetch: maybe check if name matches a known meta_state_id pattern
            # But easiest is to delegate to a per-state node that fetches from store.
            # We'll add a method to store to get a state by id? Not currently in MetaCognitiveStore.
            # To keep it simple, we can iterate history and match.
            # We'll add a helper: _state_by_id
            meta_state = self._state_by_id(name)
            if meta_state is None:
                raise
            return MetaStateDetailNode(name, meta_state, self._store, self._authorizer)

    def list_children(self) -> list[str]:
        return sorted(set(super().list_children()))

    def _state_by_id(self, meta_state_id: str) -> MetaState | None:
        # Naive scan of recent history; store should have a direct lookup but not yet.
        for state in self._store.state_history(limit=200):
            if state.meta_state_id == meta_state_id:
                return state
        return None


class MetaLatestNode(VirtualFileNode):
    """The root node itself returns the latest state, so this is not used directly."""

    def __init__(self, name: str, store: MetaCognitiveStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, lambda: "", authorizer=authorizer)
        self._store = store

    # Not needed as parent handles


class MetaHistoryNode(VirtualFileNode):
    def __init__(self, name: str, store: MetaCognitiveStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, lambda: "", authorizer=authorizer)
        self._store = store

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json([state.to_dict() for state in self._store.state_history()])


class MetaStateDetailNode(VirtualFileNode):
    def __init__(self, name: str, state: MetaState, store: MetaCognitiveStore, authorizer: McpfsAuthorizer) -> None:
        self._state = state
        self._store = store
        super().__init__(name, lambda: "", authorizer=authorizer)

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json(self._state.to_dict())


class MetaGapsRootNode(DirNode):
    def __init__(
        self,
        name: str,
        store: MetaCognitiveStore,
        authorizer: McpfsAuthorizer,
        resolve_cb: Callable[[str, str], KnowledgeGap | None] | None = None,
    ) -> None:
        super().__init__(name, authorizer=authorizer)
        self._store = store
        self._resolve_cb = resolve_cb

    def read(self, capability_token: str | None = None) -> bytes | str:
        gaps = self._store.active_gaps()
        return _json([gap.to_dict() for gap in gaps])

    def child(self, name: str) -> McpfsNode:
        # Could be a gap_id
        gap = self._gap_by_id(name)
        if gap is None:
            try:
                return super().child(name)
            except McpfsNotFound:
                raise
        return MetaGapDetailNode(name, gap, self._store, self._authorizer, self._resolve_cb)

    def _gap_by_id(self, gap_id: str) -> KnowledgeGap | None:
        # again naive scan
        for gap in self._store.active_gaps():
            if gap.gap_id == gap_id:
                return gap
        return None


class MetaGapDetailNode(DirNode):
    def __init__(
        self,
        name: str,
        gap: KnowledgeGap,
        store: MetaCognitiveStore,
        authorizer: McpfsAuthorizer,
        resolve_cb: Callable[[str, str], KnowledgeGap | None] | None = None,
    ) -> None:
        super().__init__(name, authorizer=authorizer)
        self._gap = gap
        self._store = store
        self._resolve_cb = resolve_cb
        self.add(MetaGapResolveNode("resolve", self._gap.gap_id, store, authorizer, self._resolve_cb))

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json(self._gap.to_dict())


class MetaGapResolveNode(WritableFileNode):
    def __init__(
        self,
        name: str,
        gap_id: str,
        store: MetaCognitiveStore,
        authorizer: McpfsAuthorizer,
        resolve_cb: Callable[[str, str], KnowledgeGap | None] | None = None,
    ) -> None:
        self._gap_id = gap_id
        self._store = store
        self._resolve_cb = resolve_cb
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(META_RESOLVE_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        if self._resolve_cb is None:
            raise McpfsPermissionDenied("no resolve callback available")
        raw = _payload(content)
        belief_id = raw.get("belief_id")
        if not belief_id:
            raise ValueError("resolve requires belief_id")
        resolved = self._resolve_cb(self._gap_id, str(belief_id))
        if resolved is None:
            raise McpfsNotFound(self._gap_id)
        self.last_result = {"ok": True, "gap": resolved.to_dict()}


class MetaReflectionsRootNode(DirNode):
    def __init__(self, name: str, store: MetaCognitiveStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, authorizer=authorizer)
        self._store = store

    def child(self, name: str) -> McpfsNode:
        # name is kind
        return MetaReflectionsByKindNode(name, self._store, self._authorizer)


class MetaReflectionsByKindNode(VirtualFileNode):
    def __init__(self, name: str, store: MetaCognitiveStore, authorizer: McpfsAuthorizer) -> None:
        super().__init__(name, lambda: "", authorizer=authorizer)
        self._kind = name
        self._store = store

    def read(self, capability_token: str | None = None) -> bytes | str:
        reflections = self._store.reflections_by_kind(self._kind)
        return _json([reflection.to_dict() for reflection in reflections])


class MetaSnapshotActionNode(WritableFileNode):
    def __init__(
        self,
        name: str,
        store: MetaCognitiveStore,
        authorizer: McpfsAuthorizer,
        snapshot_cb: Callable[[], MetaState] | None = None,
    ) -> None:
        self._store = store
        self._snapshot_cb = snapshot_cb
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(META_SNAPSHOT_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        if self._snapshot_cb is None:
            raise McpfsPermissionDenied("no snapshot callback available")
        state = self._snapshot_cb()
        self._store.register_state(state)
        self.last_result = {"ok": True, "meta_state": state.to_dict()}


class MetaReflectActionNode(WritableFileNode):
    def __init__(
        self,
        name: str,
        store: MetaCognitiveStore,
        authorizer: McpfsAuthorizer,
        reflect_cb: Callable[[], list[Reflection]] | None = None,
    ) -> None:
        self._store = store
        self._reflect_cb = reflect_cb
        self.last_result: dict[str, Any] | None = None
        super().__init__(
            name,
            reader=self._read,
            writer=self._write,
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement(META_REFLECT_ACTION),
        )

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        if self._reflect_cb is None:
            raise McpfsPermissionDenied("no reflect callback available")
        reflections = self._reflect_cb()
        for reflection in reflections:
            self._store.register_reflection(reflection)
        self.last_result = {"ok": True, "reflections": [r.to_dict() for r in reflections]}


def meta_dir(
    meta_store: MetaCognitiveStore,
    authorizer: McpfsAuthorizer,
    snapshot_cb: Callable[[], MetaState] | None = None,
    reflect_cb: Callable[[], list[Reflection]] | None = None,
    gaps_resolve_cb: Callable[[str, str], KnowledgeGap | None] | None = None,
) -> DirNode:
    """Return the `/meta` mcpfs subtree."""

    return MetaRootNode("meta", meta_store, authorizer, snapshot_cb, reflect_cb, gaps_resolve_cb)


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


__all__ = ["META_REFLECT_ACTION", "META_RESOLVE_ACTION", "META_SNAPSHOT_ACTION", "meta_dir"]
