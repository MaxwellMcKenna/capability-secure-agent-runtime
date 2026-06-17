"""First-class meta-cognitive self-model for the AI-native substrate.

Layer L6: the substrate models its own state — active beliefs, goals,
counterfactual branches, knowledge gaps, and reflections — and uses that
self-model to detect stuckness, drift, inconsistencies, and missing knowledge.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from agent_environment_lab.belief import BeliefStore, Hypothesis
from agent_environment_lab.causal import CausalGraph
from agent_environment_lab.counterfactual import CounterfactualEngine
from agent_environment_lab.goal import GoalStore, evaluate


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


# ---------------------------------------------------------------------------
# Immutable dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetaState:
    """A periodic snapshot of the substrate's internal self-model."""

    meta_state_id: str = ""
    snapshot_at: datetime = field(default_factory=utc_now)
    active_belief_ids: tuple[str, ...] = ()
    active_goal_ids: tuple[str, ...] = ()
    active_branch_ids: tuple[str, ...] = ()
    high_confidence_belief_count: int = 0
    low_confidence_belief_count: int = 0
    blocked_goal_count: int = 0
    achieved_goal_count: int = 0
    recent_surprises: tuple[str, ...] = ()
    knowledge_gaps: tuple[str, ...] = ()
    reflection_notes: tuple[str, ...] = ()
    capability_stress: float = 0.0
    causal_graph_size: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        snapshot_at = _ensure_datetime(self.snapshot_at)
        meta_state_id = self.meta_state_id or _content_id(
            "mstate",
            {
                "snapshot_at": _iso(snapshot_at),
                "active_belief_ids": list(self.active_belief_ids),
                "active_goal_ids": list(self.active_goal_ids),
                "active_branch_ids": list(self.active_branch_ids),
                "high_confidence_belief_count": self.high_confidence_belief_count,
                "low_confidence_belief_count": self.low_confidence_belief_count,
                "blocked_goal_count": self.blocked_goal_count,
                "achieved_goal_count": self.achieved_goal_count,
                "recent_surprises": list(self.recent_surprises),
                "knowledge_gaps": list(self.knowledge_gaps),
                "reflection_notes": list(self.reflection_notes),
                "capability_stress": self.capability_stress,
                "causal_graph_size": list(self.causal_graph_size),
            },
        )
        object.__setattr__(self, "meta_state_id", str(meta_state_id))
        object.__setattr__(self, "snapshot_at", snapshot_at)
        object.__setattr__(self, "active_belief_ids", tuple(self.active_belief_ids))
        object.__setattr__(self, "active_goal_ids", tuple(self.active_goal_ids))
        object.__setattr__(self, "active_branch_ids", tuple(self.active_branch_ids))
        object.__setattr__(self, "causal_graph_size", (int(self.causal_graph_size[0]), int(self.causal_graph_size[1])))
        object.__setattr__(self, "capability_stress", _clamp(float(self.capability_stress)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta_state_id": self.meta_state_id,
            "snapshot_at": _iso(self.snapshot_at),
            "active_belief_ids": list(self.active_belief_ids),
            "active_goal_ids": list(self.active_goal_ids),
            "active_branch_ids": list(self.active_branch_ids),
            "high_confidence_belief_count": self.high_confidence_belief_count,
            "low_confidence_belief_count": self.low_confidence_belief_count,
            "blocked_goal_count": self.blocked_goal_count,
            "achieved_goal_count": self.achieved_goal_count,
            "recent_surprises": list(self.recent_surprises),
            "knowledge_gaps": list(self.knowledge_gaps),
            "reflection_notes": list(self.reflection_notes),
            "capability_stress": self.capability_stress,
            "causal_graph_size": list(self.causal_graph_size),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class KnowledgeGap:
    """A proposition the substrate is uncertain about and considers important."""

    gap_id: str = ""
    proposition: str = ""
    importance: float = 0.0
    evidence_so_far: tuple[str, ...] = ()
    related_goal_ids: tuple[str, ...] = ()
    related_belief_ids: tuple[str, ...] = ()
    created_at: datetime = field(default_factory=utc_now)
    resolved_at: datetime | None = None
    resolved_belief_id: str | None = None

    def __post_init__(self) -> None:
        if not self.proposition:
            raise ValueError("proposition is required")
        now = _ensure_datetime(self.created_at)
        importance = _clamp(float(self.importance))
        gap_id = self.gap_id or _content_id(
            "gap",
            {
                "proposition": self.proposition,
                "importance": importance,
                "evidence_so_far": list(self.evidence_so_far),
                "related_goal_ids": list(self.related_goal_ids),
                "related_belief_ids": list(self.related_belief_ids),
            },
        )
        object.__setattr__(self, "gap_id", str(gap_id))
        object.__setattr__(self, "importance", importance)
        object.__setattr__(self, "evidence_so_far", tuple(self.evidence_so_far))
        object.__setattr__(self, "related_goal_ids", tuple(self.related_goal_ids))
        object.__setattr__(self, "related_belief_ids", tuple(self.related_belief_ids))
        object.__setattr__(self, "created_at", now)
        object.__setattr__(self, "resolved_at", None if self.resolved_at is None else _ensure_datetime(self.resolved_at))
        object.__setattr__(self, "resolved_belief_id", None if self.resolved_belief_id is None else str(self.resolved_belief_id))

    def to_dict(self) -> dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "proposition": self.proposition,
            "importance": self.importance,
            "evidence_so_far": list(self.evidence_so_far),
            "related_goal_ids": list(self.related_goal_ids),
            "related_belief_ids": list(self.related_belief_ids),
            "created_at": _iso(self.created_at),
            "resolved_at": None if self.resolved_at is None else _iso(self.resolved_at),
            "resolved_belief_id": self.resolved_belief_id,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Reflection:
    """An observation the substrate makes about its own state."""

    reflection_id: str = ""
    kind: str = ""
    description: str = ""
    related_belief_ids: tuple[str, ...] = ()
    related_goal_ids: tuple[str, ...] = ()
    generated_at: datetime = field(default_factory=utc_now)
    suggested_actions: tuple[str, ...] = ()

    VALID_KINDS = {"stuck", "progressing", "drifting", "needs_replan", "novel_pattern", "consistency_issue"}

    def __post_init__(self) -> None:
        if self.kind not in self.VALID_KINDS:
            raise ValueError(f"reflection kind must be one of: {', '.join(sorted(self.VALID_KINDS))}")
        generated_at = _ensure_datetime(self.generated_at)
        reflection_id = self.reflection_id or _content_id(
            "refl",
            {
                "kind": self.kind,
                "description": self.description,
                "related_belief_ids": list(self.related_belief_ids),
                "related_goal_ids": list(self.related_goal_ids),
                "suggested_actions": list(self.suggested_actions),
            },
        )
        object.__setattr__(self, "reflection_id", str(reflection_id))
        object.__setattr__(self, "kind", str(self.kind))
        object.__setattr__(self, "generated_at", generated_at)
        object.__setattr__(self, "related_belief_ids", tuple(self.related_belief_ids))
        object.__setattr__(self, "related_goal_ids", tuple(self.related_goal_ids))
        object.__setattr__(self, "suggested_actions", tuple(self.suggested_actions))

    def to_dict(self) -> dict[str, Any]:
        return {
            "reflection_id": self.reflection_id,
            "kind": self.kind,
            "description": self.description,
            "related_belief_ids": list(self.related_belief_ids),
            "related_goal_ids": list(self.related_goal_ids),
            "generated_at": _iso(self.generated_at),
            "suggested_actions": list(self.suggested_actions),
        }


# ---------------------------------------------------------------------------
# SQLite-backed store for meta objects
# ---------------------------------------------------------------------------

class MetaCognitiveStore:
    """Persistent store for meta-states, knowledge gaps, and reflections."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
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

    # --- MetaState ---

    def register_state(self, meta_state: MetaState) -> str:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO meta_states (
                    meta_state_id, snapshot_at, active_belief_ids_json,
                    active_goal_ids_json, active_branch_ids_json,
                    high_confidence_belief_count, low_confidence_belief_count,
                    blocked_goal_count, achieved_goal_count,
                    recent_surprises_json, knowledge_gaps_json,
                    reflection_notes_json, capability_stress,
                    causal_nodes, causal_edges
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta_state.meta_state_id,
                    _iso(meta_state.snapshot_at),
                    _canonical_json(list(meta_state.active_belief_ids)),
                    _canonical_json(list(meta_state.active_goal_ids)),
                    _canonical_json(list(meta_state.active_branch_ids)),
                    meta_state.high_confidence_belief_count,
                    meta_state.low_confidence_belief_count,
                    meta_state.blocked_goal_count,
                    meta_state.achieved_goal_count,
                    _canonical_json(list(meta_state.recent_surprises)),
                    _canonical_json(list(meta_state.knowledge_gaps)),
                    _canonical_json(list(meta_state.reflection_notes)),
                    meta_state.capability_stress,
                    meta_state.causal_graph_size[0],
                    meta_state.causal_graph_size[1],
                ),
            )
        return meta_state.meta_state_id

    def latest_state(self) -> MetaState | None:
        row = self._conn.execute(
            "SELECT * FROM meta_states ORDER BY snapshot_at DESC, meta_state_id DESC LIMIT 1"
        ).fetchone()
        return None if row is None else self._row_to_state(row)

    def state_history(self, limit: int = 20) -> list[MetaState]:
        rows = self._conn.execute(
            "SELECT * FROM meta_states ORDER BY snapshot_at DESC, meta_state_id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [self._row_to_state(row) for row in rows]

    # --- KnowledgeGap ---

    def register_gap(self, gap: KnowledgeGap) -> str:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO knowledge_gaps (
                    gap_id, proposition, importance, evidence_so_far_json,
                    related_goal_ids_json, related_belief_ids_json,
                    created_at, resolved_at, resolved_belief_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    gap.gap_id,
                    gap.proposition,
                    gap.importance,
                    _canonical_json(list(gap.evidence_so_far)),
                    _canonical_json(list(gap.related_goal_ids)),
                    _canonical_json(list(gap.related_belief_ids)),
                    _iso(gap.created_at),
                    None if gap.resolved_at is None else _iso(gap.resolved_at),
                    gap.resolved_belief_id,
                ),
            )
        return gap.gap_id

    def active_gaps(self, min_importance: float = 0.0) -> list[KnowledgeGap]:
        rows = self._conn.execute(
            """
            SELECT * FROM knowledge_gaps
             WHERE resolved_at IS NULL AND importance >= ?
             ORDER BY importance DESC, created_at ASC, gap_id ASC
            """,
            (float(min_importance),),
        ).fetchall()
        return [self._row_to_gap(row) for row in rows]

    def resolve_gap(self, gap_id: str, belief_id: str) -> KnowledgeGap | None:
        row = self._conn.execute(
            "SELECT * FROM knowledge_gaps WHERE gap_id = ? AND resolved_at IS NULL",
            (gap_id,),
        ).fetchone()
        if row is None:
            return None
        gap = self._row_to_gap(row)
        resolved = replace(gap, resolved_at=utc_now(), resolved_belief_id=str(belief_id))
        with self._conn:
            self._conn.execute(
                """
                UPDATE knowledge_gaps
                 SET resolved_at = ?, resolved_belief_id = ?
                 WHERE gap_id = ?
                """,
                (_iso(resolved.resolved_at), resolved.resolved_belief_id, gap.gap_id),  # type: ignore[union-attr]
            )
        return resolved

    # --- Reflection ---

    def register_reflection(self, reflection: Reflection) -> str:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO reflections (
                    reflection_id, kind, description,
                    related_belief_ids_json, related_goal_ids_json,
                    generated_at, suggested_actions_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reflection.reflection_id,
                    reflection.kind,
                    reflection.description,
                    _canonical_json(list(reflection.related_belief_ids)),
                    _canonical_json(list(reflection.related_goal_ids)),
                    _iso(reflection.generated_at),
                    _canonical_json(list(reflection.suggested_actions)),
                ),
            )
        return reflection.reflection_id

    def reflections_by_kind(self, kind: str) -> list[Reflection]:
        rows = self._conn.execute(
            """
            SELECT * FROM reflections
             WHERE kind = ?
             ORDER BY generated_at DESC, reflection_id DESC
            """,
            (kind,),
        ).fetchall()
        return [self._row_to_reflection(row) for row in rows]

    # --- schema ---

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta_states (
                    meta_state_id TEXT PRIMARY KEY,
                    snapshot_at TEXT NOT NULL,
                    active_belief_ids_json TEXT NOT NULL,
                    active_goal_ids_json TEXT NOT NULL,
                    active_branch_ids_json TEXT NOT NULL,
                    high_confidence_belief_count INTEGER NOT NULL,
                    low_confidence_belief_count INTEGER NOT NULL,
                    blocked_goal_count INTEGER NOT NULL,
                    achieved_goal_count INTEGER NOT NULL,
                    recent_surprises_json TEXT NOT NULL,
                    knowledge_gaps_json TEXT NOT NULL,
                    reflection_notes_json TEXT NOT NULL,
                    capability_stress REAL NOT NULL,
                    causal_nodes INTEGER NOT NULL,
                    causal_edges INTEGER NOT NULL
                ) STRICT
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS knowledge_gaps (
                    gap_id TEXT PRIMARY KEY,
                    proposition TEXT NOT NULL,
                    importance REAL NOT NULL,
                    evidence_so_far_json TEXT NOT NULL,
                    related_goal_ids_json TEXT NOT NULL,
                    related_belief_ids_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    resolved_belief_id TEXT
                ) STRICT
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reflections (
                    reflection_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    description TEXT NOT NULL,
                    related_belief_ids_json TEXT NOT NULL,
                    related_goal_ids_json TEXT NOT NULL,
                    generated_at TEXT NOT NULL,
                    suggested_actions_json TEXT NOT NULL
                ) STRICT
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_meta_state_time ON meta_states(snapshot_at)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_gaps_active ON knowledge_gaps(resolved_at)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_reflections_kind ON reflections(kind)")

    # --- row conversion ---

    def _row_to_state(self, row: sqlite3.Row) -> MetaState:
        return MetaState(
            meta_state_id=str(row["meta_state_id"]),
            snapshot_at=_ensure_datetime(str(row["snapshot_at"])),
            active_belief_ids=tuple(json.loads(str(row["active_belief_ids_json"]))),
            active_goal_ids=tuple(json.loads(str(row["active_goal_ids_json"]))),
            active_branch_ids=tuple(json.loads(str(row["active_branch_ids_json"]))),
            high_confidence_belief_count=int(row["high_confidence_belief_count"]),
            low_confidence_belief_count=int(row["low_confidence_belief_count"]),
            blocked_goal_count=int(row["blocked_goal_count"]),
            achieved_goal_count=int(row["achieved_goal_count"]),
            recent_surprises=tuple(json.loads(str(row["recent_surprises_json"]))),
            knowledge_gaps=tuple(json.loads(str(row["knowledge_gaps_json"]))),
            reflection_notes=tuple(json.loads(str(row["reflection_notes_json"]))),
            capability_stress=float(row["capability_stress"]),
            causal_graph_size=(int(row["causal_nodes"]), int(row["causal_edges"])),
        )

    def _row_to_gap(self, row: sqlite3.Row) -> KnowledgeGap:
        return KnowledgeGap(
            gap_id=str(row["gap_id"]),
            proposition=str(row["proposition"]),
            importance=float(row["importance"]),
            evidence_so_far=tuple(json.loads(str(row["evidence_so_far_json"]))),
            related_goal_ids=tuple(json.loads(str(row["related_goal_ids_json"]))),
            related_belief_ids=tuple(json.loads(str(row["related_belief_ids_json"]))),
            created_at=_ensure_datetime(str(row["created_at"])),
            resolved_at=None if row["resolved_at"] is None else _ensure_datetime(str(row["resolved_at"])),
            resolved_belief_id=None if row["resolved_belief_id"] is None else str(row["resolved_belief_id"]),
        )

    def _row_to_reflection(self, row: sqlite3.Row) -> Reflection:
        return Reflection(
            reflection_id=str(row["reflection_id"]),
            kind=str(row["kind"]),
            description=str(row["description"]),
            related_belief_ids=tuple(json.loads(str(row["related_belief_ids_json"]))),
            related_goal_ids=tuple(json.loads(str(row["related_goal_ids_json"]))),
            generated_at=_ensure_datetime(str(row["generated_at"])),
            suggested_actions=tuple(json.loads(str(row["suggested_actions_json"]))),
        )


# ---------------------------------------------------------------------------
# Native meta-cognitive operations (pure logic, no side effects)
# ---------------------------------------------------------------------------


def snapshot(
    belief_store: BeliefStore,
    goal_store: GoalStore,
    causal_graph: CausalGraph,
    counterfactual_engine: CounterfactualEngine,
    capability_metrics: dict,
    recent_surprise_ids: list[str],
    meta_store: MetaCognitiveStore | None = None,
) -> MetaState:
    """Build a MetaState from the current substrate stores and register it."""

    now = utc_now()
    beliefs = belief_store.all_current()
    active_belief_ids = tuple(belief.belief_id for belief in beliefs)
    high = sum(1 for belief in beliefs if belief.confidence >= 0.7)
    low = sum(1 for belief in beliefs if belief.confidence < 0.3)

    goals = goal_store.all_current()
    active_goal_ids = tuple(goal.goal_id for goal in goals if goal.status == "active")
    blocked = sum(1 for goal in goals if goal.status == "blocked")
    achieved = sum(1 for goal in goals if goal.status == "achieved")

    # Active counterfactual branches
    branches = counterfactual_engine.list_active() if counterfactual_engine else []
    active_branch_ids = tuple(branch.branch_id for branch in branches)

    # Knowledge gaps (active, from store if provided)
    gap_props: tuple[str, ...] = ()
    if meta_store is not None:
        gaps = meta_store.active_gaps()
        gap_props = tuple(gap.proposition for gap in gaps)

    # Capability stress: use denial_rate from metrics, default 0.0
    stress = float(capability_metrics.get("denial_rate", 0.0))

    # Causal graph size
    nodes_count = causal_graph.count_nodes()
    edges_count = causal_graph.count_edges()

    state = MetaState(
        snapshot_at=now,
        active_belief_ids=active_belief_ids,
        active_goal_ids=active_goal_ids,
        active_branch_ids=active_branch_ids,
        high_confidence_belief_count=high,
        low_confidence_belief_count=low,
        blocked_goal_count=blocked,
        achieved_goal_count=achieved,
        recent_surprises=tuple(recent_surprise_ids),
        knowledge_gaps=gap_props,
        capability_stress=_clamp(stress),
        causal_graph_size=(nodes_count, edges_count),
    )
    if meta_store is not None:
        meta_store.register_state(state)
    return state


def detect_stuck(
    meta_state: MetaState,
    belief_store: BeliefStore,
    goal_store: GoalStore,
    threshold_seconds: float = 300.0,
) -> Reflection | None:
    """Emit a stuck reflection if goals have been blocked for too long without new beliefs."""

    if meta_state.blocked_goal_count == 0:
        return None

    threshold = timedelta(seconds=threshold_seconds)
    now = utc_now()

    # Check if any blocked goal has been blocked for longer than threshold.
    # Older meta-state snapshots also count as evidence that the blockage has
    # persisted, which lets the self-model reason from its own history even if
    # the goal object was recently rewritten.
    snapshot_age = now - meta_state.snapshot_at
    stuck_goal_ids: list[str] = []
    for goal in goal_store.all_current():
        if goal.status != "blocked":
            continue
        goal_age = now - goal.updated_at if goal.updated_at else snapshot_age
        if goal_age > threshold or snapshot_age > threshold:
            stuck_goal_ids.append(goal.goal_id)

    if not stuck_goal_ids:
        return None

    # Check if there are new beliefs in the window
    recent_beliefs = False
    for belief in belief_store.all_current():
        if belief.updated_at and (now - belief.updated_at) < threshold:
            recent_beliefs = True
            break

    if recent_beliefs:
        # There is activity -> maybe not stuck
        return None

    description = (
        f"Goals {stuck_goal_ids} remain blocked for >{threshold_seconds}s "
        "and no new beliefs have appeared."
    )
    return Reflection(
        kind="stuck",
        description=description,
        related_goal_ids=tuple(stuck_goal_ids),
        suggested_actions=("generate_counterfactuals",),
    )


def detect_drift(
    meta_state_history: list[MetaState],
    drift_threshold: float = 0.3,
) -> Reflection | None:
    """Detect if goal-priority composition has shifted significantly without new top-level goals."""

    if len(meta_state_history) < 2:
        return None

    earliest = meta_state_history[-1]  # oldest in list
    latest = meta_state_history[0]

    initial_ids = set(earliest.active_goal_ids)
    later_ids = set(latest.active_goal_ids)

    added_ids = later_ids - initial_ids
    removed_ids = initial_ids - later_ids
    added = len(added_ids)
    removed = len(removed_ids)
    total = max(len(initial_ids), len(later_ids), 1)
    change_ratio = (added + removed) / total

    if change_ratio < drift_threshold:
        return None

    return Reflection(
        kind="drifting",
        description=f"Goal composition shifted by {change_ratio:.2f} (added {added}, removed {removed}) in recent snapshots.",
        related_goal_ids=tuple(sorted(added_ids | removed_ids)),
        suggested_actions=("review_goal_priorities",),
    )


def detect_inconsistency(belief_store: BeliefStore) -> list[Reflection]:
    """Find pairs of high-confidence beliefs that contradict each other directly."""

    beliefs = belief_store.all_current()
    high_conf = [belief for belief in beliefs if belief.confidence >= 0.7]
    reflections: list[Reflection] = []

    for i in range(len(high_conf)):
        for j in range(i + 1, len(high_conf)):
            a = high_conf[i]
            b = high_conf[j]
            # Direct contradiction: same proposition (case-insensitive normalized) but different point_estimate
            if (a.proposition.strip().lower() == b.proposition.strip().lower()
                    and a.point_estimate != b.point_estimate):
                description = (
                    f"Contradiction between beliefs '{a.belief_id}' and '{b.belief_id}' "
                    f"on proposition '{a.proposition}'."
                )
                reflections.append(Reflection(
                    kind="consistency_issue",
                    description=description,
                    related_belief_ids=(a.belief_id, b.belief_id),
                    suggested_actions=("lower_confidence",),
                ))

    return reflections


def identify_knowledge_gaps(
    belief_store: BeliefStore,
    goal_store: GoalStore,
    causal_graph: CausalGraph,
    low_confidence_threshold: float = 0.3,
) -> list[KnowledgeGap]:
    """For each active goal, identify beliefs needed by causal predecessors that are missing or low-confidence,
    and always create a baseline gap for each goal."""

    gaps: list[KnowledgeGap] = []
    active_goals = goal_store.list_active()

    for goal in active_goals:
        # Find causal node for this goal
        goal_node = None
        for node in causal_graph.nodes():
            if node.kind == "goal" and node.referent_id == goal.goal_id:
                goal_node = node
                break

        # Fallback gap: I don't know how to achieve this goal (created for every active goal)
        fallback = KnowledgeGap(
            proposition=f"I do not know how to achieve goal: {goal.description}",
            importance=goal.priority * 0.9,
            evidence_so_far=(),
            related_goal_ids=(goal.goal_id,),
        )
        gaps.append(fallback)

        if goal_node is None:
            continue

        # Get upstream causes
        for source, path in causal_graph.causes_of(goal_node.node_id, max_depth=5):
            if source.kind not in ("belief", "event"):
                continue
            belief = belief_store.get(source.referent_id)
            if belief is None or belief.confidence < low_confidence_threshold:
                proposition = f"I do not know whether {source.description} (ID: {source.referent_id})"
                importance = goal.priority * 0.9  # proportional to goal priority
                gaps.append(KnowledgeGap(
                    proposition=proposition,
                    importance=importance,
                    evidence_so_far=(),
                    related_goal_ids=(goal.goal_id,),
                    related_belief_ids=(source.referent_id,) if belief is not None else (),
                ))

    return gaps


def prioritize_gaps(gaps: list[KnowledgeGap], goal_store: GoalStore) -> list[KnowledgeGap]:
    """Rank gaps by sum of related goal priorities."""

    def _score(gap: KnowledgeGap) -> float:
        total = 0.0
        for goal_id in gap.related_goal_ids:
            goal = goal_store.get(goal_id)
            if goal is not None:
                total += goal.priority
        return total

    return sorted(gaps, key=_score, reverse=True)


def reflect(
    belief_store: BeliefStore,
    goal_store: GoalStore,
    causal_graph: CausalGraph,
    meta_state: MetaState | None = None,
    history: list[MetaState] | None = None,
) -> list[Reflection]:
    """Run all detection operations and return all reflections."""

    results: list[Reflection] = []

    # detect_stuck (requires meta_state and belief/goal stores)
    if meta_state is not None:
        stuck_reflection = detect_stuck(meta_state, belief_store, goal_store)
        if stuck_reflection:
            results.append(stuck_reflection)

    # detect_drift (requires history)
    if history is not None and len(history) >= 2:
        drift_reflection = detect_drift(history)
        if drift_reflection:
            results.append(drift_reflection)

    # detect_inconsistency
    results.extend(detect_inconsistency(belief_store))

    # identify_knowledge_gaps -> generate reflections? We'll create gaps and then
    # also produce a reflection summarizing them.
    gaps = identify_knowledge_gaps(belief_store, goal_store, causal_graph)
    if gaps:
        results.append(Reflection(
            kind="needs_replan",
            description=f"Identified {len(gaps)} knowledge gaps for active goals.",
            related_goal_ids=tuple(sorted({gap_id for gap in gaps for gap_id in gap.related_goal_ids})),
            suggested_actions=("investigate_gaps",),
        ))

    return results


__all__ = [
    "MetaState",
    "KnowledgeGap",
    "Reflection",
    "MetaCognitiveStore",
    "detect_drift",
    "detect_inconsistency",
    "detect_stuck",
    "identify_knowledge_gaps",
    "prioritize_gaps",
    "reflect",
    "snapshot",
]
