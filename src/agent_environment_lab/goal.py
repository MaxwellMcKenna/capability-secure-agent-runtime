"""First-class optimization targets for the AI-native substrate."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable


GOAL_STATUSES = {"active", "achieved", "abandoned", "blocked"}
UTILITY_KINDS = {"max", "min", "target"}

_DEFAULT_STORE: "GoalStore | None" = None
_STORE_BY_GOAL_ID: dict[str, "GoalStore"] = {}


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


def _optional_datetime(value: datetime | str | None) -> datetime | None:
    return None if value is None else _ensure_datetime(value)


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


def goal_content_id(description: str, utility_spec: dict[str, Any], parent_id: str | None = None) -> str:
    """Return the deterministic content-addressed id for a goal."""

    return _content_id(
        "goal",
        {
            "description": description,
            "utility_spec": utility_spec,
            "parent_id": parent_id,
        },
    )


@dataclass(frozen=True)
class Goal:
    """An immutable first-class optimization target."""

    description: str
    utility_spec: dict[str, Any]
    parent_id: str | None = None
    children_ids: tuple[str, ...] = ()
    deadline: datetime | None = None
    priority: float = 0.5
    required_capabilities: tuple[str, ...] = ()
    status: str = "active"
    achieved_at: datetime | None = None
    blocking_belief_ids: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime | None = None
    goal_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.description:
            raise ValueError("description is required")
        utility_spec = dict(self.utility_spec)
        kind = str(utility_spec.get("kind", ""))
        if kind not in UTILITY_KINDS:
            raise ValueError("utility_spec.kind must be one of: max, min, target")
        if not utility_spec.get("metric"):
            raise ValueError("utility_spec.metric is required")
        priority = float(self.priority)
        if priority < 0.0 or priority > 1.0:
            raise ValueError("priority must be between 0.0 and 1.0")
        status = str(self.status)
        if status not in GOAL_STATUSES:
            raise ValueError(f"unknown goal status: {status}")
        parent_id = None if self.parent_id is None else str(self.parent_id)
        children_ids = tuple(str(item) for item in self.children_ids)
        required_capabilities = tuple(str(item) for item in self.required_capabilities)
        blocking_belief_ids = tuple(str(item) for item in self.blocking_belief_ids)
        dependencies = tuple(str(item) for item in self.dependencies)
        created_at = _ensure_datetime(self.created_at)
        updated_at = created_at if self.updated_at is None else _ensure_datetime(self.updated_at)
        achieved_at = _optional_datetime(self.achieved_at)
        deadline = _optional_datetime(self.deadline)
        goal_id = self.goal_id or goal_content_id(self.description, utility_spec, parent_id)

        object.__setattr__(self, "utility_spec", utility_spec)
        object.__setattr__(self, "parent_id", parent_id)
        object.__setattr__(self, "children_ids", children_ids)
        object.__setattr__(self, "deadline", deadline)
        object.__setattr__(self, "priority", priority)
        object.__setattr__(self, "required_capabilities", required_capabilities)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "achieved_at", achieved_at)
        object.__setattr__(self, "blocking_belief_ids", blocking_belief_ids)
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "updated_at", updated_at)
        object.__setattr__(self, "goal_id", goal_id)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "description": self.description,
            "utility_spec": _jsonable(self.utility_spec),
            "parent_id": self.parent_id,
            "children_ids": list(self.children_ids),
            "deadline": None if self.deadline is None else _iso(self.deadline),
            "priority": self.priority,
            "required_capabilities": list(self.required_capabilities),
            "status": self.status,
            "achieved_at": None if self.achieved_at is None else _iso(self.achieved_at),
            "blocking_belief_ids": list(self.blocking_belief_ids),
            "dependencies": list(self.dependencies),
            "created_at": _iso(self.created_at),
            "updated_at": _iso(self.updated_at),
            "metadata": _jsonable(self.metadata),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def goal_from_dict(raw: dict[str, Any]) -> Goal:
    return Goal(
        description=str(raw["description"]),
        utility_spec=dict(raw["utility_spec"]),
        parent_id=None if raw.get("parent_id") is None else str(raw["parent_id"]),
        children_ids=tuple(str(item) for item in raw.get("children_ids", ())),
        deadline=_optional_datetime(raw.get("deadline")),
        priority=float(raw.get("priority", 0.5)),
        required_capabilities=tuple(str(item) for item in raw.get("required_capabilities", ())),
        status=str(raw.get("status", "active")),
        achieved_at=_optional_datetime(raw.get("achieved_at")),
        blocking_belief_ids=tuple(str(item) for item in raw.get("blocking_belief_ids", ())),
        dependencies=tuple(str(item) for item in raw.get("dependencies", ())),
        created_at=_ensure_datetime(raw.get("created_at")),
        updated_at=_ensure_datetime(raw.get("updated_at")),
        goal_id=str(raw.get("goal_id") or ""),
        metadata=dict(raw.get("metadata") or {}),
    )


def goal_from_json(text: str) -> Goal:
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("goal JSON must be an object")
    return goal_from_dict(raw)


class GoalStore:
    """SQLite-backed store for current goals."""

    def __init__(self, db_path: str | Path) -> None:
        global _DEFAULT_STORE
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._init_schema()
        _DEFAULT_STORE = self

    def close(self) -> None:
        global _DEFAULT_STORE
        try:
            self._conn.close()
        finally:
            for goal_id, store in list(_STORE_BY_GOAL_ID.items()):
                if store is self:
                    del _STORE_BY_GOAL_ID[goal_id]
            if _DEFAULT_STORE is self:
                _DEFAULT_STORE = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def register(self, goal: Goal) -> str:
        """Register a goal and return its goal id."""

        self._validate_goal(goal)
        with self._conn:
            self._upsert(goal)
            _STORE_BY_GOAL_ID[goal.goal_id] = self
            if goal.parent_id:
                self._link_child_to_parent(goal.parent_id, goal.goal_id)
        return goal.goal_id

    def get(self, goal_id: str) -> Goal | None:
        row = self._conn.execute("SELECT * FROM goals WHERE goal_id = ?", (str(goal_id),)).fetchone()
        return None if row is None else self._row_to_goal(row)

    def all_current(self) -> list[Goal]:
        rows = self._conn.execute(
            "SELECT * FROM goals ORDER BY updated_at DESC, priority DESC, goal_id"
        ).fetchall()
        return [self._row_to_goal(row) for row in rows]

    def list_active(self) -> list[Goal]:
        rows = self._conn.execute(
            """
            SELECT * FROM goals
             WHERE status = 'active'
             ORDER BY priority DESC, updated_at DESC, goal_id
            """
        ).fetchall()
        return [self._row_to_goal(row) for row in rows]

    def list_by_priority(self, min_priority: float = 0.0) -> list[Goal]:
        rows = self._conn.execute(
            """
            SELECT * FROM goals
             WHERE status = 'active' AND priority >= ?
             ORDER BY priority DESC, updated_at DESC, goal_id
            """,
            (float(min_priority),),
        ).fetchall()
        return [self._row_to_goal(row) for row in rows]

    def children_of(self, goal_id: str) -> list[Goal]:
        parent = self.get(goal_id)
        if parent is not None and parent.children_ids:
            children = [self.get(child_id) for child_id in parent.children_ids]
            return [child for child in children if child is not None]
        rows = self._conn.execute(
            """
            SELECT * FROM goals
             WHERE parent_id = ?
             ORDER BY created_at ASC, goal_id ASC
            """,
            (str(goal_id),),
        ).fetchall()
        return [self._row_to_goal(row) for row in rows]

    def ancestors_of(self, goal_id: str) -> list[Goal]:
        goal = self.get(goal_id)
        if goal is None:
            return []
        out: list[Goal] = []
        seen: set[str] = {goal.goal_id}
        parent_id = goal.parent_id
        while parent_id and parent_id not in seen:
            parent = self.get(parent_id)
            if parent is None:
                break
            out.append(parent)
            seen.add(parent.goal_id)
            parent_id = parent.parent_id
        return out

    def blocked_by_belief(self, belief_id: str) -> list[Goal]:
        target = str(belief_id)
        return [goal for goal in self.all_current() if target in goal.blocking_belief_ids]

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS count FROM goals").fetchone()
        return int(row["count"])

    def mark_needs_replan_for_surprise(self, surprise: Any) -> list[Goal]:
        return flag_dependent_goals_for_replan(self, surprise)

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS goals (
                    goal_id TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    utility_spec_json TEXT NOT NULL,
                    parent_id TEXT,
                    children_ids_json TEXT NOT NULL,
                    deadline TEXT,
                    priority REAL NOT NULL CHECK(priority >= 0.0 AND priority <= 1.0),
                    required_capabilities_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    achieved_at TEXT,
                    blocking_belief_ids_json TEXT NOT NULL,
                    dependencies_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                ) STRICT
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_goals_status ON goals(status)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_goals_parent ON goals(parent_id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_goals_priority ON goals(priority)")

    def _upsert(self, goal: Goal) -> None:
        self._conn.execute(
            """
            INSERT INTO goals (
                goal_id, description, utility_spec_json, parent_id, children_ids_json,
                deadline, priority, required_capabilities_json, status, achieved_at,
                blocking_belief_ids_json, dependencies_json, created_at, updated_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(goal_id) DO UPDATE SET
                description = excluded.description,
                utility_spec_json = excluded.utility_spec_json,
                parent_id = excluded.parent_id,
                children_ids_json = excluded.children_ids_json,
                deadline = excluded.deadline,
                priority = excluded.priority,
                required_capabilities_json = excluded.required_capabilities_json,
                status = excluded.status,
                achieved_at = excluded.achieved_at,
                blocking_belief_ids_json = excluded.blocking_belief_ids_json,
                dependencies_json = excluded.dependencies_json,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at,
                metadata_json = excluded.metadata_json
            """,
            (
                goal.goal_id,
                goal.description,
                _canonical_json(goal.utility_spec),
                goal.parent_id,
                _canonical_json(list(goal.children_ids)),
                None if goal.deadline is None else _iso(goal.deadline),
                goal.priority,
                _canonical_json(list(goal.required_capabilities)),
                goal.status,
                None if goal.achieved_at is None else _iso(goal.achieved_at),
                _canonical_json(list(goal.blocking_belief_ids)),
                _canonical_json(list(goal.dependencies)),
                _iso(goal.created_at),
                _iso(goal.updated_at),
                _canonical_json(goal.metadata),
            ),
        )

    def _link_child_to_parent(self, parent_id: str, child_id: str) -> None:
        parent = self.get(parent_id)
        if parent is None or child_id in parent.children_ids:
            return
        updated = replace(
            parent,
            children_ids=(*parent.children_ids, child_id),
            updated_at=_next_time_after(parent.updated_at),
        )
        self._upsert(updated)
        _STORE_BY_GOAL_ID[updated.goal_id] = self

    def _row_to_goal(self, row: sqlite3.Row) -> Goal:
        return Goal(
            description=str(row["description"]),
            utility_spec=json.loads(str(row["utility_spec_json"])),
            parent_id=None if row["parent_id"] is None else str(row["parent_id"]),
            children_ids=tuple(str(item) for item in json.loads(str(row["children_ids_json"]))),
            deadline=None if row["deadline"] is None else _ensure_datetime(str(row["deadline"])),
            priority=float(row["priority"]),
            required_capabilities=tuple(str(item) for item in json.loads(str(row["required_capabilities_json"]))),
            status=str(row["status"]),
            achieved_at=None if row["achieved_at"] is None else _ensure_datetime(str(row["achieved_at"])),
            blocking_belief_ids=tuple(str(item) for item in json.loads(str(row["blocking_belief_ids_json"]))),
            dependencies=tuple(str(item) for item in json.loads(str(row["dependencies_json"]))),
            created_at=_ensure_datetime(str(row["created_at"])),
            updated_at=_ensure_datetime(str(row["updated_at"])),
            goal_id=str(row["goal_id"]),
            metadata=json.loads(str(row["metadata_json"])),
        )

    @staticmethod
    def _validate_goal(goal: Goal) -> None:
        if not goal.goal_id:
            raise ValueError("goal_id is required")
        if goal.status not in GOAL_STATUSES:
            raise ValueError(f"unknown goal status: {goal.status}")
        if goal.priority < 0.0 or goal.priority > 1.0:
            raise ValueError("priority must be between 0.0 and 1.0")


def decompose(goal: Goal, sub_descriptions: list[dict[str, Any]]) -> list[Goal]:
    """Create child goals for a parent goal and register them when possible."""

    children: list[Goal] = []
    for raw in sub_descriptions:
        child = Goal(
            description=str(raw["description"]),
            utility_spec=dict(raw["utility_spec"]),
            parent_id=goal.goal_id,
            priority=float(raw.get("priority", goal.priority)),
            required_capabilities=tuple(str(item) for item in raw.get("required_capabilities", ())),
            deadline=_optional_datetime(raw.get("deadline")),
            dependencies=tuple(str(item) for item in raw.get("dependencies", ())),
            metadata=dict(raw.get("metadata") or {}),
        )
        children.append(child)

    store = _store_for(goal)
    if store is not None:
        child_ids = tuple(_unique([*goal.children_ids, *(child.goal_id for child in children)]))
        parent = replace(goal, children_ids=child_ids, updated_at=_next_time_after(goal.updated_at))
        store.register(parent)
        for child in children:
            store.register(child)
    return children


def evaluate(goal: Goal, current_state: dict[str, Any]) -> float:
    """Return a 0.0-1.0 utility score for a goal against the current state."""

    spec = goal.utility_spec
    kind = str(spec["kind"])
    metric = str(spec["metric"])
    current = _to_float(current_state.get(metric, 0.0), 0.0)
    target = spec.get("target_value")
    if target is None:
        target = current_state.get(f"{metric}_target", current_state.get("target", 1.0))

    if kind == "max":
        denominator = _to_float(target, 1.0)
        if denominator <= 0.0:
            return 1.0 if current > 0.0 else 0.0
        return _clamp(current / denominator)

    if kind == "min":
        limit = _to_float(target, 1.0)
        if limit <= 0.0:
            return 1.0 if current <= 0.0 else 0.0
        return _clamp((limit - current) / limit)

    if kind == "target":
        target_value = _to_float(target, 0.0)
        scale = _to_float(spec.get("scale"), max(abs(target_value), 1.0))
        if scale <= 0.0:
            scale = 1.0
        return _clamp(1.0 - abs(current - target_value) / scale)

    raise ValueError(f"unknown utility kind: {kind}")


def achieve(goal: Goal, evidence: dict[str, Any]) -> Goal:
    """Return and persist an achieved goal version."""

    now = _next_time_after(goal.updated_at)
    jsonable_evidence = _jsonable(evidence)
    metadata = {
        **goal.metadata,
        "achievement_evidence": jsonable_evidence,
        "evidence": jsonable_evidence,
    }
    updated = replace(goal, status="achieved", achieved_at=now, updated_at=now, metadata=metadata)
    _register_if_possible(updated)
    return updated


def abandon(goal: Goal, reason: str) -> Goal:
    """Return and persist an abandoned goal version."""

    now = _next_time_after(goal.updated_at)
    metadata = {
        **goal.metadata,
        "abandon_reason": str(reason),
        "reason": str(reason),
        "abandoned_at": _iso(now),
    }
    updated = replace(goal, status="abandoned", updated_at=now, metadata=metadata)
    _register_if_possible(updated)
    return updated


def block(goal: Goal, blocking_belief_ids: list[str]) -> Goal:
    """Return and persist a goal blocked by one or more beliefs."""

    ids = tuple(_unique(str(item) for item in blocking_belief_ids))
    now = _next_time_after(goal.updated_at)
    status = "blocked" if ids else "active"
    metadata = {**goal.metadata, "blocked_at": _iso(now)} if ids else dict(goal.metadata)
    updated = replace(goal, status=status, blocking_belief_ids=ids, updated_at=now, metadata=metadata)
    _register_if_possible(updated)
    return updated


def block_on_low_confidence(
    goal: Goal,
    belief_store: Any,
    belief_ids: Iterable[str],
    threshold: float = 0.7,
) -> Goal:
    """Block a goal on the supplied beliefs whose confidence is below threshold."""

    low_confidence_ids: list[str] = []
    for belief_id in belief_ids:
        belief = belief_store.get(str(belief_id))
        if belief is not None and float(belief.confidence) < threshold:
            low_confidence_ids.append(str(belief_id))
    return block(goal, low_confidence_ids) if low_confidence_ids else goal


def try_unblock(goal: Goal, belief_store: Any, threshold: float = 0.7) -> Goal:
    """Unblock a goal when all blocking beliefs have confidence above threshold."""

    if goal.status != "blocked" or not goal.blocking_belief_ids:
        return goal
    remaining: list[str] = []
    resolved: list[str] = []
    for belief_id in goal.blocking_belief_ids:
        belief = belief_store.get(belief_id)
        if belief is not None and float(belief.confidence) > threshold:
            resolved.append(belief_id)
        else:
            remaining.append(belief_id)
    if not resolved:
        return goal
    now = _next_time_after(goal.updated_at)
    metadata = {
        **goal.metadata,
        "unblocked_belief_ids": sorted(set(goal.metadata.get("unblocked_belief_ids", [])) | set(resolved)),
        "unblocked_at": _iso(now),
    }
    updated = replace(
        goal,
        status="blocked" if remaining else "active",
        blocking_belief_ids=tuple(remaining),
        updated_at=now,
        metadata=metadata,
    )
    _register_if_possible(updated)
    return updated


def replan(goal: Goal, new_decomposition: list[dict[str, Any]]) -> tuple[Goal, list[Goal]]:
    """Abandon current children, create replacement children, and persist the plan."""

    store = _store_for(goal)
    current_children = store.children_of(goal.goal_id) if store is not None else []
    for child in current_children:
        abandon(child, "replanned")

    children = [
        Goal(
            description=str(raw["description"]),
            utility_spec=dict(raw["utility_spec"]),
            parent_id=goal.goal_id,
            priority=float(raw.get("priority", goal.priority)),
            required_capabilities=tuple(str(item) for item in raw.get("required_capabilities", ())),
            deadline=_optional_datetime(raw.get("deadline")),
            dependencies=tuple(str(item) for item in raw.get("dependencies", ())),
            metadata=dict(raw.get("metadata") or {}),
        )
        for raw in new_decomposition
    ]
    now = _next_time_after(goal.updated_at)
    parent_metadata = {**goal.metadata, "needs_replan": False, "replanned_at": _iso(now)}
    parent = replace(
        goal,
        children_ids=tuple(child.goal_id for child in children),
        status="active" if goal.status == "blocked" and not goal.blocking_belief_ids else goal.status,
        updated_at=now,
        metadata=parent_metadata,
    )
    if store is not None:
        store.register(parent)
        for child in children:
            store.register(child)
    return parent, children


def priority_weighted_path(goals: list[Goal]) -> list[Goal]:
    """Return goals sorted by priority weighted by inverse tree depth."""

    by_id = {goal.goal_id: goal for goal in goals}
    depth_cache: dict[str, int] = {}

    def depth(goal: Goal) -> int:
        if goal.goal_id in depth_cache:
            return depth_cache[goal.goal_id]
        if not goal.parent_id or goal.parent_id not in by_id:
            depth_cache[goal.goal_id] = 1
            return 1
        value = depth(by_id[goal.parent_id]) + 1
        depth_cache[goal.goal_id] = value
        return value

    return sorted(
        goals,
        key=lambda goal: (
            goal.priority * (1.0 / depth(goal)),
            goal.priority,
            -depth(goal),
            goal.updated_at,
            goal.goal_id,
        ),
        reverse=True,
    )


def flag_dependent_goals_for_replan(first: Any, second: Any) -> list[Goal]:
    """Flag active goals that depend on beliefs named by a Surprise."""

    if isinstance(first, GoalStore):
        store = first
        surprise_event = second
    else:
        surprise_event = first
        store = second
    if not isinstance(store, GoalStore):
        raise TypeError("flag_dependent_goals_for_replan requires a GoalStore")

    belief_ids = _surprise_belief_ids(surprise_event)
    flagged: list[Goal] = []
    for goal in store.all_current():
        if goal.status != "active":
            continue
        if belief_ids and not _goal_depends_on_any_belief(goal, belief_ids):
            continue
        now = _next_time_after(goal.updated_at)
        metadata = {
            **goal.metadata,
            "needs_replan": True,
            "surprise_id": getattr(surprise_event, "surprise_id", None),
            "surprising_belief_ids": sorted(belief_ids),
            "replan_flagged_at": _iso(now),
        }
        updated = replace(goal, updated_at=now, metadata=metadata)
        store.register(updated)
        flagged.append(updated)
    return flagged


mark_dependent_goals_for_replan = flag_dependent_goals_for_replan


def _goal_depends_on_any_belief(goal: Goal, belief_ids: set[str]) -> bool:
    candidates = set(goal.blocking_belief_ids)
    for key in ("belief_ids", "dependent_belief_ids", "depends_on_belief_ids"):
        raw = goal.metadata.get(key, ())
        if isinstance(raw, str):
            candidates.add(raw)
        elif isinstance(raw, Iterable):
            candidates.update(str(item) for item in raw)
    return bool(candidates & belief_ids)


def _surprise_belief_ids(surprise_event: Any) -> set[str]:
    out: set[str] = set()
    raw = getattr(surprise_event, "dependent_beliefs", ())
    if isinstance(raw, str):
        out.add(raw)
    else:
        out.update(str(item) for item in raw)
    for attr in ("belief_id", "source_belief_id"):
        value = getattr(surprise_event, attr, None)
        if value:
            out.add(str(value))
    return out


def _store_for(goal: Goal) -> GoalStore | None:
    return _STORE_BY_GOAL_ID.get(goal.goal_id) or _DEFAULT_STORE


def _register_if_possible(goal: Goal) -> None:
    store = _store_for(goal)
    if store is not None:
        store.register(goal)


def _unique(values: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value)
        if text not in seen:
            out.append(text)
            seen.add(text)
    return out


def _next_time_after(value: datetime) -> datetime:
    now = utc_now()
    base = _ensure_datetime(value)
    return now if now > base else base + timedelta(microseconds=1)


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


__all__ = [
    "Goal",
    "GoalStore",
    "abandon",
    "achieve",
    "block",
    "block_on_low_confidence",
    "decompose",
    "evaluate",
    "flag_dependent_goals_for_replan",
    "goal_content_id",
    "goal_from_dict",
    "goal_from_json",
    "mark_dependent_goals_for_replan",
    "priority_weighted_path",
    "replan",
    "try_unblock",
]
