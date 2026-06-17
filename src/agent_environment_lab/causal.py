"""First-class causal graphs for the AI-native substrate."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from agent_environment_lab.belief import Belief, Surprise
from agent_environment_lab.goal import GoalStore, evaluate


NODE_KINDS = {"belief", "goal", "event", "external"}
EVIDENCE_TYPES = {"observed", "inferred", "hypothesized", "asserted"}


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc)


def _ensure_datetime(value: datetime | str | None) -> datetime:
    if value is None:
        return utc_now()
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _iso(value: datetime) -> str:
    return _ensure_datetime(value).astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return _iso(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _jsonable(value.to_dict())
    if hasattr(value, "__dataclass_fields__"):
        return {name: _jsonable(getattr(value, name)) for name in value.__dataclass_fields__}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    try:
        json.dumps(value)
    except TypeError:
        return {"__type__": type(value).__name__, "__repr__": repr(value)}
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _content_id(prefix: str, payload: Any) -> str:
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:32]}"


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _clamp_signed(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


def causal_node_content_id(kind: str, referent_id: str, description: str, created_at: datetime) -> str:
    """Return the deterministic content-addressed id for a causal node."""

    return _content_id(
        "cnode",
        {
            "kind": kind,
            "referent_id": referent_id,
            "description": description,
            "created_at": _iso(created_at),
        },
    )


def causal_edge_content_id(source_id: str, target_id: str, mechanism: str) -> str:
    """Return the deterministic content-addressed id for a causal edge."""

    return _content_id(
        "cedge",
        {
            "source_id": source_id,
            "target_id": target_id,
            "mechanism": mechanism,
        },
    )


@dataclass(frozen=True)
class CausalNode:
    """An immutable node representing a belief, goal, event, or external cause."""

    node_id: str = ""
    kind: str = ""
    referent_id: str = ""
    description: str = ""
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        kind = str(self.kind)
        if kind not in NODE_KINDS:
            raise ValueError(f"kind must be one of: {', '.join(sorted(NODE_KINDS))}")
        referent_id = str(self.referent_id)
        if not referent_id:
            raise ValueError("referent_id is required")
        description = str(self.description)
        if not description:
            raise ValueError("description is required")
        created_at = _ensure_datetime(self.created_at)
        node_id = self.node_id or causal_node_content_id(kind, referent_id, description, created_at)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "referent_id", referent_id)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "node_id", str(node_id))

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "referent_id": self.referent_id,
            "description": self.description,
            "created_at": _iso(self.created_at),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class CausalEdge:
    """An immutable directed causal relationship."""

    edge_id: str = ""
    source_id: str = ""
    target_id: str = ""
    strength: float = 0.0
    mechanism: str = ""
    evidence_type: str = "asserted"
    confidence: float = 0.0
    source_observation_ids: tuple[str, ...] = ()
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        source_id = str(self.source_id)
        target_id = str(self.target_id)
        if not source_id:
            raise ValueError("source_id is required")
        if not target_id:
            raise ValueError("target_id is required")
        mechanism = str(self.mechanism)
        if not mechanism:
            raise ValueError("mechanism is required")
        evidence_type = str(self.evidence_type)
        if evidence_type not in EVIDENCE_TYPES:
            raise ValueError(f"evidence_type must be one of: {', '.join(sorted(EVIDENCE_TYPES))}")
        strength = _clamp_signed(float(self.strength))
        confidence = _clamp(float(self.confidence))
        observations = tuple(str(item) for item in self.source_observation_ids)
        created_at = _ensure_datetime(self.created_at)
        updated_at = created_at if self.updated_at is None else _ensure_datetime(self.updated_at)
        edge_id = self.edge_id or causal_edge_content_id(source_id, target_id, mechanism)
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "target_id", target_id)
        object.__setattr__(self, "strength", strength)
        object.__setattr__(self, "mechanism", mechanism)
        object.__setattr__(self, "evidence_type", evidence_type)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "source_observation_ids", observations)
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "updated_at", updated_at)
        object.__setattr__(self, "edge_id", str(edge_id))

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "strength": self.strength,
            "mechanism": self.mechanism,
            "evidence_type": self.evidence_type,
            "confidence": self.confidence,
            "source_observation_ids": list(self.source_observation_ids),
            "created_at": _iso(self.created_at),
            "updated_at": _iso(self.updated_at),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def causal_node_from_dict(raw: dict[str, Any]) -> CausalNode:
    return CausalNode(
        node_id=str(raw.get("node_id") or ""),
        kind=str(raw["kind"]),
        referent_id=str(raw["referent_id"]),
        description=str(raw["description"]),
        created_at=_ensure_datetime(raw.get("created_at")),
    )


def causal_edge_from_dict(raw: dict[str, Any]) -> CausalEdge:
    return CausalEdge(
        edge_id=str(raw.get("edge_id") or ""),
        source_id=str(raw["source_id"]),
        target_id=str(raw["target_id"]),
        strength=float(raw["strength"]),
        mechanism=str(raw["mechanism"]),
        evidence_type=str(raw.get("evidence_type") or "asserted"),
        confidence=float(raw["confidence"]),
        source_observation_ids=tuple(str(item) for item in raw.get("source_observation_ids", ())),
        created_at=_ensure_datetime(raw.get("created_at")),
        updated_at=_ensure_datetime(raw.get("updated_at")),
    )


class CausalGraph:
    """SQLite-backed directed graph of explicit causal structure."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        belief_store: Any | None = None,
        goal_store: GoalStore | None = None,
    ) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else Path(":memory:")
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.belief_store = belief_store
        self.goal_store = goal_store
        self.counterfactual_engine: Any | None = None
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def register_node(self, node: CausalNode) -> str:
        """Register or update a causal node and return its id."""

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO causal_nodes (
                    node_id, kind, referent_id, description, created_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    kind = excluded.kind,
                    referent_id = excluded.referent_id,
                    description = excluded.description,
                    created_at = excluded.created_at
                """,
                (node.node_id, node.kind, node.referent_id, node.description, _iso(node.created_at)),
            )
        return node.node_id

    def register_edge(self, edge: CausalEdge) -> str:
        """Register or update a causal edge and return its id."""

        if self.node(edge.source_id) is None:
            raise ValueError(f"unknown source node: {edge.source_id}")
        if self.node(edge.target_id) is None:
            raise ValueError(f"unknown target node: {edge.target_id}")
        with self._conn:
            self._upsert_edge(edge)
        if edge.confidence > 0.7:
            self._register_relationship_belief(edge)
        return edge.edge_id

    def node(self, node_id: str) -> CausalNode | None:
        row = self._conn.execute(
            "SELECT * FROM causal_nodes WHERE node_id = ?",
            (str(node_id),),
        ).fetchone()
        return None if row is None else self._row_to_node(row)

    def edge(self, edge_id: str) -> CausalEdge | None:
        row = self._conn.execute(
            "SELECT * FROM causal_edges WHERE edge_id = ?",
            (str(edge_id),),
        ).fetchone()
        return None if row is None else self._row_to_edge(row)

    def in_edges(self, node_id: str) -> list[CausalEdge]:
        rows = self._conn.execute(
            """
            SELECT * FROM causal_edges
             WHERE target_id = ?
             ORDER BY confidence DESC, abs(strength) DESC, updated_at DESC, edge_id
            """,
            (str(node_id),),
        ).fetchall()
        return [self._row_to_edge(row) for row in rows]

    def out_edges(self, node_id: str) -> list[CausalEdge]:
        rows = self._conn.execute(
            """
            SELECT * FROM causal_edges
             WHERE source_id = ?
             ORDER BY confidence DESC, abs(strength) DESC, updated_at DESC, edge_id
            """,
            (str(node_id),),
        ).fetchall()
        return [self._row_to_edge(row) for row in rows]

    def causes_of(self, node_id: str, max_depth: int = 3) -> list[tuple[CausalNode, list[CausalEdge]]]:
        """Return upstream nodes with source-to-target edge paths."""

        out: list[tuple[CausalNode, list[CausalEdge]]] = []
        seen: set[str] = {str(node_id)}
        queue: deque[tuple[str, list[CausalEdge], int]] = deque([(str(node_id), [], 0)])
        while queue:
            current_id, path_to_current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in self.in_edges(current_id):
                source = self.node(edge.source_id)
                if source is None:
                    continue
                path = [edge, *path_to_current]
                if source.node_id not in seen:
                    seen.add(source.node_id)
                    out.append((source, path))
                    queue.append((source.node_id, path, depth + 1))
        return out

    def effects_of(self, node_id: str, max_depth: int = 3) -> list[tuple[CausalNode, list[CausalEdge]]]:
        """Return downstream nodes with source-to-target edge paths."""

        out: list[tuple[CausalNode, list[CausalEdge]]] = []
        seen: set[str] = {str(node_id)}
        queue: deque[tuple[str, list[CausalEdge], int]] = deque([(str(node_id), [], 0)])
        while queue:
            current_id, path_to_current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in self.out_edges(current_id):
                target = self.node(edge.target_id)
                if target is None:
                    continue
                path = [*path_to_current, edge]
                if target.node_id not in seen:
                    seen.add(target.node_id)
                    out.append((target, path))
                    queue.append((target.node_id, path, depth + 1))
        return out

    def paths(self, source_id: str, target_id: str, max_depth: int = 5) -> list[list[CausalEdge]]:
        """Return all directed edge paths from source to target up to max_depth."""

        source_id = str(source_id)
        target_id = str(target_id)
        found: list[list[CausalEdge]] = []

        def visit(current_id: str, path: list[CausalEdge], seen: set[str]) -> None:
            if len(path) >= max_depth:
                return
            for edge in self.out_edges(current_id):
                if edge.target_id in seen:
                    continue
                next_path = [*path, edge]
                if edge.target_id == target_id:
                    found.append(next_path)
                    continue
                visit(edge.target_id, next_path, seen | {edge.target_id})

        visit(source_id, [], {source_id})
        return found

    def node_ids(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT node_id FROM causal_nodes ORDER BY created_at ASC, node_id ASC"
        ).fetchall()
        return [str(row["node_id"]) for row in rows]

    def edge_ids(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT edge_id FROM causal_edges ORDER BY created_at ASC, edge_id ASC"
        ).fetchall()
        return [str(row["edge_id"]) for row in rows]

    def nodes(self) -> list[CausalNode]:
        return [node for node_id in self.node_ids() if (node := self.node(node_id)) is not None]

    def edges(self) -> list[CausalEdge]:
        return [edge for edge_id in self.edge_ids() if (edge := self.edge(edge_id)) is not None]

    def count_nodes(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS count FROM causal_nodes").fetchone()
        return int(row["count"])

    def count_edges(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS count FROM causal_edges").fetchone()
        return int(row["count"])

    def delete_edge(self, edge_id: str) -> bool:
        with self._conn:
            cursor = self._conn.execute("DELETE FROM causal_edges WHERE edge_id = ?", (str(edge_id),))
        return int(cursor.rowcount) > 0

    def apply_surprise(self, node_id: str, surprise_event: Surprise | float) -> list[CausalEdge]:
        """Lower confidence on incoming causes for a surprised node."""

        magnitude = _clamp(float(getattr(surprise_event, "magnitude", surprise_event)))
        updated: list[CausalEdge] = []
        for edge in self.in_edges(node_id):
            revised = replace(edge, confidence=edge.confidence * (1.0 - magnitude), updated_at=utc_now())
            self.register_edge(revised)
            updated.append(revised)
        return updated

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS causal_nodes (
                    node_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    referent_id TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL
                ) STRICT
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS causal_edges (
                    edge_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    strength REAL NOT NULL CHECK(strength >= -1.0 AND strength <= 1.0),
                    mechanism TEXT NOT NULL,
                    evidence_type TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
                    source_observation_ids_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                ) STRICT
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_causal_edges_source ON causal_edges(source_id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_causal_edges_target ON causal_edges(target_id)")

    def _upsert_edge(self, edge: CausalEdge) -> None:
        self._conn.execute(
            """
            INSERT INTO causal_edges (
                edge_id, source_id, target_id, strength, mechanism, evidence_type,
                confidence, source_observation_ids_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(edge_id) DO UPDATE SET
                source_id = excluded.source_id,
                target_id = excluded.target_id,
                strength = excluded.strength,
                mechanism = excluded.mechanism,
                evidence_type = excluded.evidence_type,
                confidence = excluded.confidence,
                source_observation_ids_json = excluded.source_observation_ids_json,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at
            """,
            (
                edge.edge_id,
                edge.source_id,
                edge.target_id,
                edge.strength,
                edge.mechanism,
                edge.evidence_type,
                edge.confidence,
                _canonical_json(list(edge.source_observation_ids)),
                _iso(edge.created_at),
                _iso(edge.updated_at),
            ),
        )

    def _row_to_node(self, row: sqlite3.Row) -> CausalNode:
        return CausalNode(
            node_id=str(row["node_id"]),
            kind=str(row["kind"]),
            referent_id=str(row["referent_id"]),
            description=str(row["description"]),
            created_at=_ensure_datetime(str(row["created_at"])),
        )

    def _row_to_edge(self, row: sqlite3.Row) -> CausalEdge:
        return CausalEdge(
            edge_id=str(row["edge_id"]),
            source_id=str(row["source_id"]),
            target_id=str(row["target_id"]),
            strength=float(row["strength"]),
            mechanism=str(row["mechanism"]),
            evidence_type=str(row["evidence_type"]),
            confidence=float(row["confidence"]),
            source_observation_ids=tuple(str(item) for item in json.loads(str(row["source_observation_ids_json"]))),
            created_at=_ensure_datetime(str(row["created_at"])),
            updated_at=_ensure_datetime(str(row["updated_at"])),
        )

    def _register_relationship_belief(self, edge: CausalEdge) -> None:
        if self.belief_store is None:
            return
        source = self.node(edge.source_id)
        target = self.node(edge.target_id)
        source_text = edge.source_id if source is None else source.description
        target_text = edge.target_id if target is None else target.description
        belief = Belief(
            proposition=f"{source_text} causally affects {target_text}",
            point_estimate={
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "mechanism": edge.mechanism,
                "strength": edge.strength,
                "evidence_type": edge.evidence_type,
            },
            confidence=edge.confidence,
            evidence_sources=edge.source_observation_ids or (edge.edge_id,),
            dependencies=tuple(
                item
                for item in (
                    source.referent_id if source and source.kind == "belief" else None,
                    target.referent_id if target and target.kind == "belief" else None,
                )
                if item is not None
            ),
        )
        self.belief_store.register(belief)


def assert_cause(
    graph: CausalGraph,
    source_id: str,
    target_id: str,
    mechanism: str,
    strength: float,
    evidence_type: str,
    confidence: float,
) -> CausalEdge:
    """Assert or update a direct causal edge."""

    candidate = CausalEdge(
        source_id=str(source_id),
        target_id=str(target_id),
        mechanism=str(mechanism),
        strength=float(strength),
        evidence_type=str(evidence_type),
        confidence=float(confidence),
    )
    existing = graph.edge(candidate.edge_id)
    if existing is None:
        graph.register_edge(candidate)
        return candidate

    old_weight = existing.confidence
    new_weight = candidate.confidence
    total_weight = old_weight + new_weight
    if total_weight > 0.0:
        revised_strength = (
            existing.strength * old_weight + candidate.strength * new_weight
        ) / total_weight
    else:
        revised_strength = (existing.strength + candidate.strength) / 2.0
    revised_confidence = _clamp(1.0 - (1.0 - existing.confidence) * (1.0 - candidate.confidence))
    revised = replace(
        existing,
        strength=revised_strength,
        confidence=revised_confidence,
        evidence_type=_stronger_evidence_type(existing.evidence_type, candidate.evidence_type),
        source_observation_ids=_unique([*existing.source_observation_ids, *candidate.source_observation_ids]),
        updated_at=utc_now(),
    )
    graph.register_edge(revised)
    return revised


def propagate(
    graph: CausalGraph,
    node_id: str,
    observed_state: dict[str, Any],
    max_depth: int = 3,
) -> dict[str, dict[str, Any]]:
    """Predict downstream node states from an observed source state."""

    start_value = _state_value(observed_state, str(node_id))
    start_confidence = _state_confidence(observed_state, str(node_id), 1.0)
    predictions: dict[str, dict[str, Any]] = {}
    contributions: dict[str, list[dict[str, Any]]] = {}
    queue: deque[tuple[str, Any, float, int, set[str]]] = deque(
        [(str(node_id), start_value, start_confidence, 0, {str(node_id)})]
    )

    while queue:
        current_id, current_value, current_confidence, depth, seen = queue.popleft()
        if depth >= max_depth:
            continue
        for edge in graph.out_edges(current_id):
            if edge.target_id in seen:
                continue
            value = _multiply_state(current_value, edge.strength)
            confidence = _clamp(current_confidence * edge.confidence * abs(edge.strength))
            contribution = {
                "source_id": current_id,
                "edge_id": edge.edge_id,
                "value": _jsonable(value),
                "confidence": confidence,
                "strength": edge.strength,
                "depth": depth + 1,
            }
            bucket = contributions.setdefault(edge.target_id, [])
            bucket.append(contribution)
            prediction = _combined_prediction(graph, edge.target_id, bucket)
            predictions[edge.target_id] = prediction
            queue.append((edge.target_id, prediction["value"], prediction["confidence"], depth + 1, seen | {edge.target_id}))

    return predictions


def intervene(graph: CausalGraph, node_id: str, set_value: Any) -> dict[str, dict[str, Any]]:
    """Run a counterfactual propagation from an intervention value."""

    predictions = propagate(graph, node_id, {"value": set_value, "confidence": 1.0})
    engine = getattr(graph, "counterfactual_engine", None)
    if engine is not None:
        from agent_environment_lab.counterfactual import Intervention, imagine

        branch = imagine(
            {"value": set_value},
            [
                Intervention(
                    target_node_id=str(node_id),
                    new_value=set_value,
                    intervention_kind="set",
                    rationale="recorded from causal.intervene",
                )
            ],
            graph,
        )
        engine.register_branch(branch)
    return predictions


def attribution(graph: CausalGraph, target_id: str, observed_state: dict[str, Any]) -> list[tuple[str, float]]:
    """Attribute responsibility for a target observation to upstream causes."""

    scores: dict[str, float] = {}
    for node, path in graph.causes_of(target_id, max_depth=5):
        if not path:
            continue
        path_strength = 1.0
        upstream_confidence = _state_confidence(observed_state, node.node_id, 1.0)
        for edge in path:
            path_strength *= edge.strength
            upstream_confidence *= edge.confidence
        scores[node.node_id] = scores.get(node.node_id, 0.0) + abs(path_strength) * _clamp(upstream_confidence)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def find_confounders(graph: CausalGraph, source_id: str, target_id: str) -> list[CausalNode]:
    """Return nodes with direct edges to both supplied nodes."""

    source_parents = {edge.source_id for edge in graph.in_edges(source_id)}
    target_parents = {edge.source_id for edge in graph.in_edges(target_id)}
    nodes = [graph.node(node_id) for node_id in sorted(source_parents & target_parents)]
    return [node for node in nodes if node is not None]


def prune_low_confidence(graph: CausalGraph, min_confidence: float = 0.3) -> int:
    """Remove edges whose confidence is below the threshold."""

    removed = 0
    for edge in graph.edges():
        if edge.confidence < float(min_confidence) and graph.delete_edge(edge.edge_id):
            removed += 1
    return removed


def apply_surprise(graph: CausalGraph, node_id: str, surprise_event: Surprise | float) -> list[CausalEdge]:
    """Lower incoming edge confidence for a surprised causal node."""

    return graph.apply_surprise(node_id, surprise_event)


def _combined_prediction(graph: CausalGraph, node_id: str, contributions: list[dict[str, Any]]) -> dict[str, Any]:
    values = [item["value"] for item in contributions]
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
        value: Any = sum(float(value) for value in values)
    elif values:
        value = values[-1]
    else:
        value = 0.0
    confidence = _clamp(sum(float(item["confidence"]) for item in contributions))
    prediction = {
        "node_id": node_id,
        "value": value,
        "confidence": confidence,
        "contributors": list(contributions),
    }
    prediction.update(_goal_hint(graph, node_id, value))
    return prediction


def _goal_hint(graph: CausalGraph, node_id: str, value: Any) -> dict[str, Any]:
    node = graph.node(node_id)
    if node is None or node.kind != "goal" or graph.goal_store is None:
        return {}
    goal = graph.goal_store.get(node.referent_id)
    if goal is None:
        return {}
    metric = str(goal.utility_spec.get("metric") or "value")
    state = value if isinstance(value, dict) else {metric: value, "value": value}
    score = float(evaluate(goal, state))
    hint: dict[str, Any] = {"goal_score": score}
    if score >= 1.0:
        hint["goal_status_hint"] = "achievable"
    return hint


def _state_value(state: dict[str, Any], node_id: str) -> Any:
    if node_id in state:
        raw = state[node_id]
        if isinstance(raw, dict) and "value" in raw:
            return raw["value"]
        return raw
    for key in ("value", "state", "observed", "observation"):
        if key in state:
            return state[key]
    numeric = [value for value in state.values() if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if len(numeric) == 1:
        return numeric[0]
    return 1.0


def _state_confidence(state: dict[str, Any], node_id: str, default: float = 1.0) -> float:
    if node_id in state and isinstance(state[node_id], dict):
        raw = state[node_id]
        if "confidence" in raw:
            return _clamp(float(raw["confidence"]))
    if "confidence" in state:
        return _clamp(float(state["confidence"]))
    return _clamp(default)


def _multiply_state(value: Any, strength: float) -> Any:
    if isinstance(value, bool):
        return (1.0 if value else 0.0) * strength
    if isinstance(value, (int, float)):
        return float(value) * strength
    if isinstance(value, dict):
        return {key: _multiply_state(item, strength) for key, item in value.items()}
    return strength if value else 0.0


def _stronger_evidence_type(left: str, right: str) -> str:
    rank = {"hypothesized": 0, "asserted": 1, "inferred": 2, "observed": 3}
    return left if rank[left] >= rank[right] else right


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return tuple(out)


__all__ = [
    "CausalEdge",
    "CausalGraph",
    "CausalNode",
    "EVIDENCE_TYPES",
    "NODE_KINDS",
    "apply_surprise",
    "assert_cause",
    "attribution",
    "causal_edge_content_id",
    "causal_edge_from_dict",
    "causal_node_content_id",
    "causal_node_from_dict",
    "find_confounders",
    "intervene",
    "propagate",
    "prune_low_confidence",
]
