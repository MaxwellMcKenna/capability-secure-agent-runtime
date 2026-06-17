"""mcpfs projection for the bitemporal memory store."""
from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qs, unquote

from agent_environment_lab.bitemporal import (
    BitemporalStore,
    MemoryFact,
    jsonl,
    memory_fact_json,
    memory_fact_from_json,
)
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.mcpfs import (
    DirNode,
    DynamicDirNode,
    McpfsNode,
    McpfsNotDirectory,
    VirtualFileNode,
    WritableFileNode,
    _json,
)
from agent_environment_lab.memory_vector import VectorIndex, toy_embed


class MemoryRootNode(DirNode):
    """Root of the real `/memory` namespace.

    Search query files include a literal query string, for example
    `/memory/search?q=alice`. The base mcpfs resolver treats that as one path
    segment, so this root intercepts dynamic `search?...` children.
    """

    def __init__(
        self,
        store: BitemporalStore,
        vectors: VectorIndex,
        gate: CapabilityGate,
    ) -> None:
        super().__init__("memory")
        self._store = store
        self._vectors = vectors
        self._gate = gate
        self.add(DynamicDirNode("facts", self._facts))
        self.add(DynamicDirNode("by-subject", self._subjects))
        self.add(_as_of_dir(store, gate))
        self.add(SearchWriteNode("search", store, vectors, gate))
        self.add(InsertNode("insert", store, vectors, gate))

    def child(self, name: str) -> McpfsNode:
        if name.startswith("search?"):
            return SearchQueryNode(name, self._store, self._vectors, self._gate, _query_param(name, "q"))
        return super().child(name)

    def list_children(self) -> list[str]:
        return sorted(set(super().list_children()) | {"search?q=..."})

    def _facts(self) -> dict[str, McpfsNode]:
        return {
            fact_id: FactDirNode(fact_id, self._store, self._gate)
            for fact_id in self._store.list_fact_ids()
        }

    def _subjects(self) -> dict[str, McpfsNode]:
        return {
            subject: DynamicDirNode(subject, lambda subject=subject: self._predicates(subject))
            for subject in self._store.list_subjects()
        }

    def _predicates(self, subject: str) -> dict[str, McpfsNode]:
        return {
            predicate: DynamicDirNode(
                predicate,
                lambda subject=subject, predicate=predicate: self._subject_predicate(subject, predicate),
            )
            for predicate in self._store.predicates_for_subject(subject)
        }

    def _subject_predicate(self, subject: str, predicate: str) -> dict[str, McpfsNode]:
        return {
            fact_id: SubjectPredicateFactNode(fact_id, subject, predicate, self._store, self._gate)
            for fact_id in self._store.lineage_ids_for_subject_predicate(subject, predicate)
        }


class FactDirNode(DirNode):
    def __init__(self, fact_id: str, store: BitemporalStore, gate: CapabilityGate) -> None:
        super().__init__(fact_id)
        self.kind = "file"
        self.add(FactCurrentNode("current", fact_id, store, gate))
        self.add(FactHistoryNode("history", fact_id, store, gate))

    def read(self, capability_token: str | None = None) -> bytes | str:
        return self.child("current").read(capability_token)


class FactCurrentNode(VirtualFileNode):
    def __init__(self, name: str, fact_id: str, store: BitemporalStore, gate: CapabilityGate) -> None:
        self._fact_id = fact_id
        self._store = store
        self._gate = gate
        super().__init__(name, lambda: "")

    def read(self, capability_token: str | None = None) -> bytes | str:
        return memory_fact_json(self._store.get_current(self._fact_id, self._gate, capability_token or ""))


class FactHistoryNode(VirtualFileNode):
    def __init__(self, name: str, fact_id: str, store: BitemporalStore, gate: CapabilityGate) -> None:
        self._fact_id = fact_id
        self._store = store
        self._gate = gate
        super().__init__(name, lambda: "")

    def read(self, capability_token: str | None = None) -> bytes | str:
        return jsonl(self._store.history(self._fact_id, self._gate, capability_token or ""))


class SubjectPredicateFactNode(VirtualFileNode):
    def __init__(
        self,
        fact_id: str,
        subject: str,
        predicate: str,
        store: BitemporalStore,
        gate: CapabilityGate,
    ) -> None:
        self._fact_id = fact_id
        self._subject = subject
        self._predicate = predicate
        self._store = store
        self._gate = gate
        super().__init__(fact_id, lambda: "")

    def read(self, capability_token: str | None = None) -> bytes | str:
        facts = [
            fact
            for fact in self._store.latest_for_subject_predicate(
                self._subject,
                self._predicate,
                self._gate,
                capability_token or "",
            )
            if fact.fact_id == self._fact_id
        ]
        return jsonl(facts)


class SnapshotFactNode(VirtualFileNode):
    def __init__(
        self,
        name: str,
        store: BitemporalStore,
        gate: CapabilityGate,
        *,
        valid_at: str | None = None,
        tx_at: str | None = None,
    ) -> None:
        self._store = store
        self._gate = gate
        self._valid_at = valid_at
        self._tx_at = tx_at
        super().__init__(name, lambda: "")

    def read(self, capability_token: str | None = None) -> bytes | str:
        facts = self._store.query(
            valid_at=self._valid_at,
            tx_at=self._tx_at,
            gate=self._gate,
            capability_id=capability_token or "",
        )
        return jsonl(fact for fact in facts if fact.fact_id == self.name)


class InsertNode(WritableFileNode):
    def __init__(self, name: str, store: BitemporalStore, vectors: VectorIndex, gate: CapabilityGate) -> None:
        self._store = store
        self._vectors = vectors
        self._gate = gate
        self.last_result: dict[str, Any] | None = None
        super().__init__(name, reader=self._read, writer=self._write)

    def _read(self) -> str:
        return _json({"last_result": self.last_result})

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        text = content.decode("utf-8") if isinstance(content, bytes) else content
        raw = json.loads(text)
        embedding = raw.pop("embedding", None) if isinstance(raw, dict) else None
        fact = memory_fact_from_json(json.dumps(raw))
        stored = self._store.insert(fact, self._gate, capability_token or "")
        if embedding is not None:
            self._vectors.add(stored.fact_id, [float(value) for value in embedding])
        self.last_result = {"ok": True, "fact": stored.to_dict()}


class SearchWriteNode(WritableFileNode):
    def __init__(self, name: str, store: BitemporalStore, vectors: VectorIndex, gate: CapabilityGate) -> None:
        self._store = store
        self._vectors = vectors
        self._gate = gate
        self.last_result: list[dict[str, Any]] = []
        super().__init__(name, reader=self._read, writer=self._write)

    def _read(self) -> str:
        return _json(self.last_result)

    def _write(self, content: bytes | str, capability_token: str | None) -> None:
        text = content.decode("utf-8") if isinstance(content, bytes) else content
        raw = json.loads(text) if text.strip().startswith("{") else {"q": text.strip()}
        query = str(raw.get("q", ""))
        k = int(raw.get("k", 10))
        self.last_result = _search_results(self._store, self._vectors, self._gate, capability_token, query, k)


class SearchQueryNode(VirtualFileNode):
    def __init__(
        self,
        name: str,
        store: BitemporalStore,
        vectors: VectorIndex,
        gate: CapabilityGate,
        query: str,
    ) -> None:
        self._store = store
        self._vectors = vectors
        self._gate = gate
        self._query = query
        super().__init__(name, lambda: "")

    def read(self, capability_token: str | None = None) -> bytes | str:
        return _json(_search_results(self._store, self._vectors, self._gate, capability_token, self._query, 10))


def memory_dir(store: BitemporalStore, vectors: VectorIndex, gate: CapabilityGate) -> MemoryRootNode:
    """Return the bitemporal-backed `/memory` mcpfs subtree."""

    return MemoryRootNode(store, vectors, gate)


def _as_of_dir(store: BitemporalStore, gate: CapabilityGate) -> DirNode:
    root = DirNode("as-of")
    valid = DynamicDirNode("valid", lambda: {}, parent=root)
    tx = DynamicDirNode("tx", lambda: {}, parent=root)

    def valid_child(name: str) -> DynamicDirNode:
        ts = unquote(name)
        return DynamicDirNode(name, lambda ts=ts: _snapshot_children(store, gate, valid_at=ts))

    def tx_child(name: str) -> DynamicDirNode:
        ts = unquote(name)
        return DynamicDirNode(name, lambda ts=ts: _snapshot_children(store, gate, tx_at=ts))

    valid.child = valid_child  # type: ignore[method-assign]
    valid.list_children = lambda: ["{ts}"]  # type: ignore[method-assign]
    tx.child = tx_child  # type: ignore[method-assign]
    tx.list_children = lambda: ["{ts}"]  # type: ignore[method-assign]
    root.add(valid)
    root.add(tx)
    return root


def _snapshot_children(
    store: BitemporalStore,
    gate: CapabilityGate,
    *,
    valid_at: str | None = None,
    tx_at: str | None = None,
) -> dict[str, McpfsNode]:
    # Listing a snapshot cannot receive a capability token through mcpfs.ls, so
    # child names are derived from lineage ids. Reading a child performs the
    # actual capability-bounded bitemporal query.
    return {
        fact_id: SnapshotFactNode(fact_id, store, gate, valid_at=valid_at, tx_at=tx_at)
        for fact_id in store.list_fact_ids()
    }


def _search_results(
    store: BitemporalStore,
    vectors: VectorIndex,
    gate: CapabilityGate,
    capability_token: str | None,
    query: str,
    k: int,
) -> list[dict[str, Any]]:
    rows = []
    for fact_id, similarity in vectors.search(
        toy_embed(query),
        k=k,
        gate=gate,
        capability_id=capability_token or "",
    ):
        fact: MemoryFact | None
        try:
            fact = store.get_current(fact_id, gate, capability_token or "")
        except Exception:
            fact = None
        rows.append(
            {
                "fact_id": fact_id,
                "similarity": similarity,
                "fact": fact.to_dict() if fact is not None else None,
            }
        )
    return rows


def _query_param(name: str, key: str) -> str:
    _, _, query = name.partition("?")
    parsed = parse_qs(query)
    values = parsed.get(key, [""])
    return values[0]


__all__ = ["MemoryRootNode", "memory_dir"]
