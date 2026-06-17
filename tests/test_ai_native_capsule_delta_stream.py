"""
Tests for capsule delta stream module.
Covers: diff computation, delta entry serialization, edge cases.
"""

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.capsule_delta_stream import (
    ADD,
    MODIFY,
    REMOVE,
    CapsuleDeltaStream,
    DeltaEntry,
    compute_diff,
    hash_capsule_state,
    hash_value,
    stream_deltas,
)
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_store(tmpdir: Path) -> StateCapsuleStore:
    db_path = tmpdir / "capsules.db"
    return StateCapsuleStore(str(db_path))


def _make_sync_journal(tmpdir: Path) -> CapsuleSyncJournal:
    db_path = tmpdir / "sync.db"
    return CapsuleSyncJournal(str(db_path))


def _sample_export() -> dict[str, Any]:
    return {
        "capsule_id": "capsule-1",
        "owner": "agent1",
        "title": "test",
        "artifacts": {"key1": {"value": 42, "media_type": "application/json"}},
        "entities": {},
        "beliefs": {},
        "provenance": {},
        "metadata": {"ver": "1"},
        "intent_id": "intent-1",
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2024-01-01T00:00:00Z",
        "events": [],
    }


# ---------------------------------------------------------------------------
# hash_value
# ---------------------------------------------------------------------------


def test_hash_deterministic():
    h1 = hash_value({"a": 1, "b": 2})
    h2 = hash_value({"b": 2, "a": 1})
    assert h1 == h2


def test_hash_different_values():
    h1 = hash_value({"a": 1})
    h2 = hash_value({"a": 2})
    assert h1 != h2


def test_hash_capsule_state():
    data = _sample_export()
    h = hash_capsule_state(data)
    assert isinstance(h, str)
    assert len(h) == 64


# ---------------------------------------------------------------------------
# DeltaEntry serialization
# ---------------------------------------------------------------------------


def test_delta_entry_roundtrip():
    entry = DeltaEntry(
        field_path=("artifacts", "key1"),
        delta_type=MODIFY,
        old_hash="abc123",
        new_hash="def456",
        causality_ref="evt-1",
        authority_ref="ai://intent/intent-1",
        conflict_flag=True,
        timestamp="2024-01-01T00:00:00Z",
        metadata={"source": "test"},
    )
    d = entry.to_dict()
    restored = DeltaEntry.from_dict(d)
    assert restored.field_path == ("artifacts", "key1")
    assert restored.delta_type == MODIFY
    assert restored.old_hash == "abc123"
    assert restored.new_hash == "def456"
    assert restored.causality_ref == "evt-1"
    assert restored.authority_ref == "ai://intent/intent-1"
    assert restored.conflict_flag is True
    assert restored.timestamp == "2024-01-01T00:00:00Z"
    assert restored.metadata == {"source": "test"}


def test_delta_entry_json_roundtrip():
    entry = DeltaEntry(field_path=("a",), delta_type=ADD, new_hash="123")
    js = entry.to_json()
    restored = DeltaEntry.from_json(js)
    assert restored.field_path == ("a",)
    assert restored.delta_type == ADD
    assert restored.new_hash == "123"
    assert restored.old_hash is None


def test_invalid_delta_type():
    with pytest.raises(Exception):
        DeltaEntry(field_path=("x",), delta_type="invalid")


# ---------------------------------------------------------------------------
# compute_diff
# ---------------------------------------------------------------------------


def test_no_diff():
    old = _sample_export()
    new = _sample_export()
    diffs = compute_diff(old, new)
    assert diffs == []


def test_add_top_level_key():
    old = _sample_export()
    new = dict(old)
    new["extra"] = "hello"
    diffs = compute_diff(old, new)
    assert len(diffs) == 1
    d = diffs[0]
    assert d.field_path == ("extra",)
    assert d.delta_type == ADD
    assert d.old_hash is None
    assert d.new_hash == hash_value("hello")


def test_remove_key():
    old = _sample_export()
    new = dict(old)
    del new["title"]
    diffs = compute_diff(old, new)
    assert len(diffs) == 1
    d = diffs[0]
    assert d.field_path == ("title",)
    assert d.delta_type == REMOVE
    assert d.old_hash == hash_value(old["title"])
    assert d.new_hash is None


def test_modify_value():
    old = _sample_export()
    new = dict(old)
    new["title"] = "new title"
    diffs = compute_diff(old, new)
    assert len(diffs) == 1
    d = diffs[0]
    assert d.field_path == ("title",)
    assert d.delta_type == MODIFY
    assert d.old_hash == hash_value("test")
    assert d.new_hash == hash_value("new title")


def test_recursive_diff():
    old = _sample_export()
    new = _sample_export()
    new["artifacts"]["key1"]["value"] = 100
    diffs = compute_diff(old, new)
    assert len(diffs) == 1
    d = diffs[0]
    assert d.field_path == ("artifacts", "key1", "value")
    assert d.delta_type == MODIFY


def test_recursive_add_remove():
    old = _sample_export()
    new = _sample_export()
    del new["artifacts"]["key1"]
    new["artifacts"]["key2"] = {"value": 7, "media_type": "text"}
    diffs = compute_diff(old, new)
    # One remove (key1), one add (key2)
    assert len(diffs) == 2
    types = {d.delta_type for d in diffs}
    assert REMOVE in types
    assert ADD in types


def test_empty_old_state():
    old: dict[str, Any] = {}
    new = _sample_export()
    diffs = compute_diff(old, new)
    # Every key is added
    assert all(d.delta_type == ADD for d in diffs)
    assert len(diffs) == len(new)


def test_empty_new_state():
    old = _sample_export()
    new: dict[str, Any] = {}
    diffs = compute_diff(old, new)
    assert all(d.delta_type == REMOVE for d in diffs)
    assert len(diffs) == len(old)


# ---------------------------------------------------------------------------
# stream_deltas
# ---------------------------------------------------------------------------


def test_stream_deltas():
    old = _sample_export()
    new = dict(old)
    new["title"] = "streamed"
    entries = list(stream_deltas(old, new, causality_ref="c1", authority_ref="a1"))
    assert len(entries) == 1
    assert entries[0].delta_type == MODIFY
    assert entries[0].causality_ref == "c1"
    assert entries[0].authority_ref == "a1"


# ---------------------------------------------------------------------------
# CapsuleDeltaStream with store
# ---------------------------------------------------------------------------


def test_delta_between_ids(tmp_path: Path):
    store = _make_store(tmp_path)
    try:
        capsule1 = store.create(owner="a", title="first")
        capsule2 = store.create(owner="a", title="second")
        stream = CapsuleDeltaStream(capsule_store=store)
        deltas = stream.delta_between_ids(capsule2.capsule_id, capsule1.capsule_id,
                                          causality_ref="test", authority_ref="test")
        # At least title changed
        titles = [d for d in deltas if d.field_path == ("title",)]
        assert len(titles) == 1
        assert titles[0].delta_type == MODIFY
    finally:
        store.close()


def test_delta_between_ids_identical(tmp_path: Path):
    store = _make_store(tmp_path)
    try:
        capsule = store.create(owner="a", title="same")
        stream = CapsuleDeltaStream(capsule_store=store)
        deltas = stream.delta_between_ids(capsule.capsule_id, capsule.capsule_id)
        assert deltas == []
    finally:
        store.close()


def test_delta_between_ids_no_previous(tmp_path: Path):
    store = _make_store(tmp_path)
    try:
        capsule = store.create(owner="a", title="initial")
        stream = CapsuleDeltaStream(capsule_store=store)
        deltas = stream.delta_between_ids(capsule.capsule_id, previous_capsule_id=None)
        # All top-level keys of the export are ADDs
        assert all(d.delta_type == ADD for d in deltas)
        # There should be at least the known keys
        assert len(deltas) >= 5  # approximate
    finally:
        store.close()


def test_delta_between_dicts_basic(tmp_path: Path):
    journal = _make_sync_journal(tmp_path)
    try:
        stream = CapsuleDeltaStream(sync_journal=journal)
        old = _sample_export()
        new = dict(old)
        new["title"] = "changed"
        deltas = stream.delta_between_dicts(old, new, causality_ref="c1", authority_ref="a1")
        assert len(deltas) == 1
        assert deltas[0].causality_ref == "c1"
        assert deltas[0].authority_ref == "a1"
    finally:
        journal.close()


def test_delta_with_conflict_flag_no_journal(tmp_path: Path):
    # Without a journal, no conflict flag should be set (default False).
    store = _make_store(tmp_path)
    try:
        stream = CapsuleDeltaStream(capsule_store=store)
        old = _sample_export()
        new = dict(old)
        new["title"] = "changed"
        deltas = stream.delta_between_dicts(old, new)
        assert all(d.conflict_flag is False for d in deltas)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_none_value_in_export():
    old = _sample_export()
    new = _sample_export()
    new["artifacts"]["key1"]["value"] = None
    diffs = compute_diff(old, new)
    assert len(diffs) == 1
    d = diffs[0]
    assert d.delta_type == MODIFY
    # hash of None is deterministic
    assert d.new_hash == hash_value(None)
    assert d.old_hash == hash_value(42)


def test_nested_empty_dicts_produce_no_diff():
    old = {"a": {"b": {}}}
    new = {"a": {"b": {}}}
    diffs = compute_diff(old, new)
    assert diffs == []


def test_nested_dict_key_change():
    old = {"a": {"b": 1, "c": 2}}
    new = {"a": {"b": 1, "c": 3}}
    diffs = compute_diff(old, new)
    assert len(diffs) == 1
    assert diffs[0].field_path == ("a", "c")


def test_multiple_changes():
    old = _sample_export()
    new = _sample_export()
    new["title"] = "new title"
    new["metadata"]["ver"] = "2"
    new["artifacts"]["newkey"] = {"value": 1, "media_type": "json"}
    diffs = compute_diff(old, new)
    assert len(diffs) == 3
    types = {d.delta_type for d in diffs}
    assert MODIFY in types
    assert ADD in types


def test_compute_diff_preserves_field_path_tuple():
    old = {"x": {"y": 1}}
    new = {"x": {"y": 2}}
    diffs = compute_diff(old, new)
    assert len(diffs) == 1
    assert isinstance(diffs[0].field_path, tuple)
    assert diffs[0].field_path == ("x", "y")


def test_roundtrip_delta_list_json():
    old = _sample_export()
    new = dict(old)
    new["title"] = "json test"
    deltas = compute_diff(old, new)
    serialized = json.dumps([d.to_dict() for d in deltas])
    restored = [DeltaEntry.from_dict(d) for d in json.loads(serialized)]
    assert len(restored) == len(deltas)
    assert restored[0].field_path == deltas[0].field_path
    assert restored[0].delta_type == deltas[0].delta_type
