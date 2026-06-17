from __future__ import annotations

import inspect
import json
import tempfile
import time
import unittest
from pathlib import Path

from agent_environment_lab.bitemporal import (
    BitemporalStore,
    MemoryFact,
    MemoryFactNotFound,
    MemoryPermissionDenied,
    memory_fact_from_json,
    memory_fact_json,
)
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.mcpfs import DirNode, Mcpfs, McpfsPermissionDenied
from agent_environment_lab.mcpfs_memory import memory_dir
from agent_environment_lab.memory_vector import VectorIndex, toy_embed


def _gate() -> CapabilityGate:
    return CapabilityGate(signing_key=b"memory-test-key-32-bytes-long!!!")


def _cap(gate: CapabilityGate, *actions: str) -> str:
    return gate.issue(
        subject="agent:test",
        adapter="memory",
        allowed_actions=actions,
        granted_capabilities=actions,
    ).token_id


def _fact(
    fact_id: str = "fact_alice_work",
    subject: str = "alice",
    predicate: str = "works_at",
    object_value: object = "Acme",
    valid_from: str = "2024-01-01T00:00:00Z",
    valid_to: str | None = None,
) -> MemoryFact:
    return MemoryFact(
        fact_id=fact_id,
        subject=subject,
        predicate=predicate,
        object_value=object_value,
        valid_from=valid_from,
        valid_to=valid_to,
        tx_from="1970-01-01T00:00:00Z",
        tx_to=None,
        source="system",
        confidence=0.8,
        tags=["test"],
    )


def _store(tmp_path: Path) -> BitemporalStore:
    return BitemporalStore(tmp_path / "memory.sqlite")


def _memory_fs(store: BitemporalStore, vectors: VectorIndex, gate: CapabilityGate) -> Mcpfs:
    root = DirNode("")
    root.add(memory_dir(store, vectors, gate))
    return Mcpfs(root)


def _sleep_tick() -> None:
    time.sleep(0.003)


def test_insert_query_round_trip(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    read = _cap(gate, "memory:read")
    inserted = store.insert(_fact(object_value={"company": "Acme"}), gate, write)
    rows = store.query("alice", "works_at", "2024-06-01T00:00:00Z", gate=gate, capability_id=read)
    assert rows == [inserted]
    assert rows[0].object_value == {"company": "Acme"}
    assert rows[0].source == write


def test_valid_as_of_returns_acme_then_beta(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    read = _cap(gate, "memory:read")
    store.insert(_fact("f1", object_value="Acme", valid_to="2026-01-01T00:00:00Z"), gate, write)
    store.insert(_fact("f2", object_value="Beta", valid_from="2026-01-01T00:00:00Z"), gate, write)
    assert store.query("alice", "works_at", "2025-06-01T00:00:00Z", gate=gate, capability_id=read)[0].object_value == "Acme"
    assert store.query("alice", "works_at", "2026-04-01T00:00:00Z", gate=gate, capability_id=read)[0].object_value == "Beta"


def test_valid_interval_is_half_open(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    read = _cap(gate, "memory:read")
    store.insert(_fact(valid_to="2025-01-01T00:00:00Z"), gate, write)
    assert store.query("alice", "works_at", "2024-12-31T23:59:59Z", gate=gate, capability_id=read)
    assert store.query("alice", "works_at", "2025-01-01T00:00:00Z", gate=gate, capability_id=read) == []


def test_transaction_as_of_before_insert_is_empty(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    read = _cap(gate, "memory:read")
    store.insert(_fact(), gate, write)
    assert store.query("alice", "works_at", "2024-06-01T00:00:00Z", "1970-01-01T00:00:00Z", gate, read) == []


def test_transaction_as_of_before_update_sees_old_value(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    read = _cap(gate, "memory:read")
    update = _cap(gate, "memory:update")
    old = store.insert(_fact(valid_to=None), gate, write)
    tx_before = old.tx_from
    _sleep_tick()
    store.update(old.fact_id, "Beta", "2025-01-01T00:00:00Z", gate, update)
    rows = store.query("alice", "works_at", "2024-06-01T00:00:00Z", tx_before, gate, read)
    assert [row.object_value for row in rows] == ["Acme"]


def test_bitemporal_valid_and_tx_as_of_after_update(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    read = _cap(gate, "memory:read")
    update = _cap(gate, "memory:update")
    old = store.insert(_fact(valid_to=None), gate, write)
    _sleep_tick()
    new = store.update(old.fact_id, "Beta", "2025-01-01T00:00:00Z", gate, update)
    assert store.query("alice", "works_at", "2024-06-01T00:00:00Z", new.tx_from, gate, read) == []
    assert store.query("alice", "works_at", "2025-06-01T00:00:00Z", new.tx_from, gate, read)[0].object_value == "Beta"


def test_update_closes_prior_valid_and_tx_ranges(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    update = _cap(gate, "memory:update")
    read = _cap(gate, "memory:read")
    old = store.insert(_fact(), gate, write)
    _sleep_tick()
    new = store.update(old.fact_id, "Beta", "2025-01-01T00:00:00Z", gate, update)
    history = store.history(old.fact_id, gate, read)
    assert history[0].valid_to == "2025-01-01T00:00:00Z"
    assert history[0].tx_to == new.tx_from
    assert history[1].valid_from == "2025-01-01T00:00:00Z"


def test_update_missing_fact_raises(tmp_path: Path) -> None:
    gate = _gate()
    try:
        _store(tmp_path).update("missing", "x", "2025-01-01T00:00:00Z", gate, _cap(gate, "memory:update"))
    except MemoryFactNotFound:
        return
    raise AssertionError("expected MemoryFactNotFound")


def test_update_rejects_backdated_valid_from_before_current_start(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    update = _cap(gate, "memory:update")
    store.insert(_fact(valid_from="2025-01-01T00:00:00Z"), gate, write)
    try:
        store.update("fact_alice_work", "Beta", "2024-01-01T00:00:00Z", gate, update)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_delete_closes_ranges_without_removing_row(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    delete = _cap(gate, "memory:delete")
    read = _cap(gate, "memory:read")
    inserted = store.insert(_fact(), gate, write)
    _sleep_tick()
    closed = store.delete(inserted.fact_id, gate, delete)
    assert closed.valid_to is not None
    assert closed.tx_to is not None
    assert store.history(inserted.fact_id, gate, read)[0].fact_id == inserted.fact_id


def test_delete_removes_fact_from_current_query(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    inserted = store.insert(_fact(), gate, _cap(gate, "memory:write"))
    _sleep_tick()
    store.delete(inserted.fact_id, gate, _cap(gate, "memory:delete"))
    assert store.query("alice", "works_at", gate=gate, capability_id=_cap(gate, "memory:read")) == []


def test_history_returns_all_versions(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    fact = store.insert(_fact(), gate, _cap(gate, "memory:write"))
    _sleep_tick()
    store.update(fact.fact_id, "Beta", "2025-01-01T00:00:00Z", gate, _cap(gate, "memory:update"))
    assert len(store.history(fact.fact_id, gate, _cap(gate, "memory:read"))) == 2


def test_all_known_at_returns_tx_snapshot(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    first = store.insert(_fact("f1", object_value="one"), gate, _cap(gate, "memory:write"))
    _sleep_tick()
    store.insert(_fact("f2", object_value="two"), gate, _cap(gate, "memory:write"))
    rows = store.all_known_at(first.tx_from, gate, _cap(gate, "memory:read"))
    assert [row.fact_id for row in rows] == ["f1"]


def test_write_capability_required(tmp_path: Path) -> None:
    gate = _gate()
    try:
        _store(tmp_path).insert(_fact(), gate, _cap(gate, "memory:read"))
    except MemoryPermissionDenied as exc:
        assert "memory:write" in str(exc)
        return
    raise AssertionError("expected denial")


def test_read_capability_required(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    store.insert(_fact(), gate, _cap(gate, "memory:write"))
    try:
        store.query(gate=gate, capability_id=_cap(gate, "memory:write"))
    except MemoryPermissionDenied:
        return
    raise AssertionError("expected denial")


def test_update_capability_required(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    fact = store.insert(_fact(), gate, _cap(gate, "memory:write"))
    try:
        store.update(fact.fact_id, "Beta", "2025-01-01T00:00:00Z", gate, _cap(gate, "memory:write"))
    except MemoryPermissionDenied:
        return
    raise AssertionError("expected denial")


def test_delete_capability_required(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    fact = store.insert(_fact(), gate, _cap(gate, "memory:write"))
    try:
        store.delete(fact.fact_id, gate, _cap(gate, "memory:read"))
    except MemoryPermissionDenied:
        return
    raise AssertionError("expected denial")


def test_revoked_capability_denied(tmp_path: Path) -> None:
    gate = _gate()
    cap = _cap(gate, "memory:write")
    gate.revoke(cap, "test")
    try:
        _store(tmp_path).insert(_fact(), gate, cap)
    except MemoryPermissionDenied as exc:
        assert "revoked" in str(exc)
        return
    raise AssertionError("expected denial")


def test_vector_index_add_search_persist(tmp_path: Path) -> None:
    path = tmp_path / "vectors.json"
    index = VectorIndex(path)
    index.add("f1", [1.0, 0.0])
    index.add("f2", [0.0, 1.0])
    assert index.search([1.0, 0.0], k=1) == [("f1", 1.0)]
    assert VectorIndex(path).get("f2") == [0.0, 1.0]


def test_vector_search_capability_required(tmp_path: Path) -> None:
    gate = _gate()
    index = VectorIndex(tmp_path / "vectors.json")
    index.add("f1", toy_embed("alice works at acme"))
    try:
        index.search(toy_embed("alice"), gate=gate, capability_id=_cap(gate, "memory:read"))
    except MemoryPermissionDenied:
        return
    raise AssertionError("expected denial")


def test_toy_embed_is_deterministic() -> None:
    assert toy_embed("Alice Works") == toy_embed("Alice Works")
    assert len(toy_embed("Alice Works", dimensions=8)) == 8


def test_canonical_json_matches_expected_bytes() -> None:
    fact = _fact(object_value={"b": 2, "a": [1, True]})
    expected = (
        '{"confidence":0.8,"fact_id":"fact_alice_work","object_value":{"a":[1,true],"b":2},'
        '"predicate":"works_at","source":"system","subject":"alice","tags":["test"],'
        '"tx_from":"1970-01-01T00:00:00Z","tx_to":null,"valid_from":"2024-01-01T00:00:00Z","valid_to":null}'
    )
    assert memory_fact_json(fact) == expected
    assert memory_fact_from_json(expected) == fact


def test_mcpfs_memory_fact_and_history_paths(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    vectors = VectorIndex(tmp_path / "vectors.json")
    write = _cap(gate, "memory:write")
    read = _cap(gate, "memory:read")
    fact = store.insert(_fact(), gate, write)
    fs = _memory_fs(store, vectors, gate)
    assert json.loads(str(fs.cat(f"/memory/facts/{fact.fact_id}", read)))["object_value"] == "Acme"
    assert len(str(fs.cat(f"/memory/facts/{fact.fact_id}/history", read)).splitlines()) == 1


def test_mcpfs_memory_insert_path_writes_fact(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    fs = _memory_fs(store, VectorIndex(tmp_path / "vectors.json"), gate)
    payload = json.dumps(_fact("inserted").to_dict())
    fs.write("/memory/insert", payload, _cap(gate, "memory:write"))
    assert "inserted" in store.list_fact_ids()


def test_mcpfs_memory_search_query_path_requires_capability(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    vectors = VectorIndex(tmp_path / "vectors.json")
    fact = store.insert(_fact("searchable"), gate, _cap(gate, "memory:write"))
    vectors.add(fact.fact_id, toy_embed("alice works acme"))
    fs = _memory_fs(store, vectors, gate)
    try:
        fs.cat("/memory/search?q=alice", _cap(gate, "memory:read"))
    except MemoryPermissionDenied:
        return
    except McpfsPermissionDenied:
        return
    raise AssertionError("expected denial")


def test_mcpfs_memory_as_of_valid_snapshot(tmp_path: Path) -> None:
    gate = _gate()
    store = _store(tmp_path)
    write = _cap(gate, "memory:write")
    read = _cap(gate, "memory:read")
    store.insert(_fact("f1", object_value="Acme", valid_to="2026-01-01T00:00:00Z"), gate, write)
    fs = _memory_fs(store, VectorIndex(tmp_path / "vectors.json"), gate)
    payload = str(fs.cat("/memory/as-of/valid/2025-06-01T00:00:00Z/f1", read))
    assert "Acme" in payload


def _as_unittest_case(fn):
    def run() -> None:
        signature = inspect.signature(fn)
        if "tmp_path" in signature.parameters:
            with tempfile.TemporaryDirectory() as temp_dir:
                fn(Path(temp_dir))
        else:
            fn()

    run.__name__ = fn.__name__
    return unittest.FunctionTestCase(run)


def load_tests(
    loader: unittest.TestLoader,
    tests: unittest.TestSuite,
    pattern: str | None,
) -> unittest.TestSuite:
    suite = unittest.TestSuite()
    for name, obj in sorted(globals().items()):
        if name.startswith("test_") and callable(obj):
            suite.addTest(_as_unittest_case(obj))
    return suite
