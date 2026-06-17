"""
StateCapsule: transferable live work state.

Replaces the "file/folder" mental model at the userland layer.
A StateCapsule is a self-contained unit of context that can be exported,
imported, and shared between agents or sessions.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class CapsuleEvent:
    kind: str
    ts: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class StateCapsule:
    capsule_id: str
    owner: str
    title: str
    artifacts: dict[str, Any] = field(default_factory=dict)
    entities: dict[str, Any] = field(default_factory=dict)
    beliefs: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    intent_id: str | None = None
    created_at: str = ""
    updated_at: str = ""


class StateCapsuleStore:
    """SQLite-backed store for StateCapsule objects."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS state_capsules (
                capsule_id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                title TEXT NOT NULL,
                artifacts TEXT NOT NULL DEFAULT '{}',
                entities TEXT NOT NULL DEFAULT '{}',
                beliefs TEXT NOT NULL DEFAULT '{}',
                provenance TEXT NOT NULL DEFAULT '{}',
                metadata TEXT NOT NULL DEFAULT '{}',
                intent_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS capsule_events (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                capsule_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                ts TEXT NOT NULL,
                data TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (capsule_id) REFERENCES state_capsules(capsule_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_capsule_events_capsule_id
            ON capsule_events(capsule_id)
        """)
        self._conn.commit()

    def _row_to_capsule(self, row: sqlite3.Row) -> StateCapsule:
        return StateCapsule(
            capsule_id=row["capsule_id"],
            owner=row["owner"],
            title=row["title"],
            artifacts=json.loads(row["artifacts"]),
            entities=json.loads(row["entities"]),
            beliefs=json.loads(row["beliefs"]),
            provenance=json.loads(row["provenance"]),
            metadata=json.loads(row["metadata"]),
            intent_id=row["intent_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create(
        self,
        owner: str,
        title: str,
        metadata: dict | None = None,
        capsule_id: str | None = None,
        intent_id: str | None = None,
    ) -> StateCapsule:
        if capsule_id is None:
            capsule_id = _generate_id()
        else:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT 1 FROM state_capsules WHERE capsule_id = ?", (capsule_id,)
            )
            if cur.fetchone() is not None:
                raise ValueError(
                    f"StateCapsule with id '{capsule_id}' already exists"
                )

        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO state_capsules
               (capsule_id, owner, title, artifacts, entities, beliefs, provenance, metadata, intent_id, created_at, updated_at)
               VALUES (?, ?, ?, '{}', '{}', '{}', '{}', ?, ?, ?, ?)""",
            (capsule_id, owner, title, meta_json, intent_id, now, now),
        )
        self._conn.commit()

        capsule = StateCapsule(
            capsule_id=capsule_id,
            owner=owner,
            title=title,
            metadata=metadata or {},
            intent_id=intent_id,
            created_at=now,
            updated_at=now,
        )
        self.append_event(capsule_id, "capsule.created", {"title": title, "owner": owner})
        return capsule

    def get(self, capsule_id: str) -> StateCapsule | None:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM state_capsules WHERE capsule_id = ?", (capsule_id,)
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_capsule(row)

    def require(self, capsule_id: str) -> StateCapsule:
        capsule = self.get(capsule_id)
        if capsule is None:
            raise KeyError(f"StateCapsule with id '{capsule_id}' not found")
        return capsule

    def list(
        self, owner: str | None = None, intent_id: str | None = None
    ) -> list[StateCapsule]:
        query = "SELECT * FROM state_capsules WHERE 1=1"
        params: list[Any] = []
        if owner is not None:
            query += " AND owner = ?"
            params.append(owner)
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        query += " ORDER BY created_at"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_capsule(row) for row in cur.fetchall()]

    def _update_field(
        self, capsule_id: str, field_name: str, new_value: dict[str, Any], event_kind: str, event_data: dict[str, Any]
    ) -> StateCapsule:
        capsule = self.require(capsule_id)
        now = _now_iso()
        json_value = json.dumps(new_value, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            f"UPDATE state_capsules SET {field_name} = ?, updated_at = ? WHERE capsule_id = ?",
            (json_value, now, capsule_id),
        )
        self._conn.commit()
        self.append_event(capsule_id, event_kind, event_data)
        setattr(capsule, field_name, new_value)
        capsule.updated_at = now
        return capsule

    def attach_artifact(
        self,
        capsule_id: str,
        name: str,
        value: dict | list | str | int | float | bool | None,
        media_type: str = "application/json",
    ) -> StateCapsule:
        capsule = self.require(capsule_id)
        new_artifacts = dict(capsule.artifacts)
        new_artifacts[name] = {"value": value, "media_type": media_type}
        return self._update_field(
            capsule_id,
            "artifacts",
            new_artifacts,
            "capsule.artifact_attached",
            {"name": name, "media_type": media_type},
        )

    def attach_entity(
        self, capsule_id: str, entity_id: str, entity: dict
    ) -> StateCapsule:
        capsule = self.require(capsule_id)
        new_entities = dict(capsule.entities)
        new_entities[entity_id] = entity
        return self._update_field(
            capsule_id,
            "entities",
            new_entities,
            "capsule.entity_attached",
            {"entity_id": entity_id},
        )

    def attach_belief(
        self, capsule_id: str, belief_id: str, belief: dict
    ) -> StateCapsule:
        capsule = self.require(capsule_id)
        new_beliefs = dict(capsule.beliefs)
        new_beliefs[belief_id] = belief
        return self._update_field(
            capsule_id,
            "beliefs",
            new_beliefs,
            "capsule.belief_attached",
            {"belief_id": belief_id},
        )

    def add_provenance(
        self,
        capsule_id: str,
        key: str,
        value: dict | list | str | int | float | bool | None,
    ) -> StateCapsule:
        capsule = self.require(capsule_id)
        new_provenance = dict(capsule.provenance)
        new_provenance[key] = value
        return self._update_field(
            capsule_id,
            "provenance",
            new_provenance,
            "capsule.provenance_added",
            {"key": key},
        )

    def export(self, capsule_id: str) -> dict[str, Any]:
        capsule = self.require(capsule_id)
        evts = self.events(capsule_id)
        return {
            "capsule_id": capsule.capsule_id,
            "owner": capsule.owner,
            "title": capsule.title,
            "artifacts": capsule.artifacts,
            "entities": capsule.entities,
            "beliefs": capsule.beliefs,
            "provenance": capsule.provenance,
            "metadata": capsule.metadata,
            "intent_id": capsule.intent_id,
            "created_at": capsule.created_at,
            "updated_at": capsule.updated_at,
            "events": [asdict(e) for e in evts],
        }

    def import_capsule(
        self, raw: dict[str, Any], overwrite: bool = False
    ) -> StateCapsule:
        capsule_id = raw["capsule_id"]
        existing = self.get(capsule_id)
        if existing is not None:
            if not overwrite:
                raise ValueError(
                    f"StateCapsule with id '{capsule_id}' already exists and overwrite=False"
                )
            # Delete existing capsule and events for overwrite
            cur = self._conn.cursor()
            cur.execute("DELETE FROM capsule_events WHERE capsule_id = ?", (capsule_id,))
            cur.execute("DELETE FROM state_capsules WHERE capsule_id = ?", (capsule_id,))
            self._conn.commit()

        now = _now_iso()
        created_at = raw.get("created_at", now)
        updated_at = raw.get("updated_at", now)

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO state_capsules
               (capsule_id, owner, title, artifacts, entities, beliefs, provenance, metadata, intent_id, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                capsule_id,
                raw["owner"],
                raw["title"],
                json.dumps(raw.get("artifacts", {}), sort_keys=True),
                json.dumps(raw.get("entities", {}), sort_keys=True),
                json.dumps(raw.get("beliefs", {}), sort_keys=True),
                json.dumps(raw.get("provenance", {}), sort_keys=True),
                json.dumps(raw.get("metadata", {}), sort_keys=True),
                raw.get("intent_id"),
                created_at,
                updated_at,
            ),
        )
        self._conn.commit()

        # Import events
        for evt_raw in raw.get("events", []):
            cur.execute(
                "INSERT INTO capsule_events (capsule_id, kind, ts, data) VALUES (?, ?, ?, ?)",
                (
                    capsule_id,
                    evt_raw["kind"],
                    evt_raw["ts"],
                    json.dumps(evt_raw.get("data", {}), sort_keys=True),
                ),
            )
        self._conn.commit()

        capsule = self.require(capsule_id)
        return capsule

    def append_event(
        self, capsule_id: str, kind: str, data: dict | None = None
    ) -> CapsuleEvent:
        now = _now_iso()
        data_json = json.dumps(data or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO capsule_events (capsule_id, kind, ts, data) VALUES (?, ?, ?, ?)",
            (capsule_id, kind, now, data_json),
        )
        self._conn.commit()
        return CapsuleEvent(kind=kind, ts=now, data=data or {})

    def events(self, capsule_id: str) -> list[CapsuleEvent]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT kind, ts, data FROM capsule_events WHERE capsule_id = ? ORDER BY row_id",
            (capsule_id,),
        )
        result: list[CapsuleEvent] = []
        for row in cur.fetchall():
            result.append(
                CapsuleEvent(
                    kind=row["kind"],
                    ts=row["ts"],
                    data=json.loads(row["data"]),
                )
            )
        return result

    def close(self) -> None:
        self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
