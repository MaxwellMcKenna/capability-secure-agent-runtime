"""First-class counterfactual branches for the AI-native substrate."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from agent_environment_lab.causal import CausalGraph, propagate
from agent_environment_lab.goal import Goal, GoalStore, evaluate


INTERVENTION_KINDS = {"set", "block", "amplify", "negate"}
BRANCH_STATUSES = {"active", "explored", "rejected", "merged"}
_BRANCH_ENGINES: dict[str, "CounterfactualEngine"] = {}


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


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def state_content_hash(state: dict[str, Any]) -> str:
    """Return the deterministic content hash for an actual-state snapshot."""

    return _content_id("state", state)


def intervention_content_id(
    target_node_id: str,
    target_belief_id: str | None,
    new_value: Any,
    intervention_kind: str,
    rationale: str,
) -> str:
    """Return the deterministic content-addressed id for an intervention."""

    return _content_id(
        "ivn",
        {
            "target_node_id": target_node_id,
            "target_belief_id": target_belief_id,
            "new_value": new_value,
            "intervention_kind": intervention_kind,
            "rationale": rationale,
        },
    )


def counterfactual_branch_content_id(
    parent_state_hash: str,
    interventions: Iterable["Intervention"],
    created_at: datetime,
) -> str:
    """Return the deterministic content-addressed id for a counterfactual branch."""

    return _content_id(
        "cf",
        {
            "parent_state_hash": parent_state_hash,
            "interventions": [item.to_dict() for item in interventions],
            "created_at": _iso(created_at),
        },
    )


@dataclass(frozen=True)
class Intervention:
    """An immutable difference from actual state."""

    intervention_id: str = ""
    target_node_id: str = ""
    target_belief_id: str | None = None
    new_value: Any = None
    intervention_kind: str = "set"
    rationale: str = ""

    def __post_init__(self) -> None:
        target_node_id = str(self.target_node_id)
        target_belief_id = None if self.target_belief_id is None else str(self.target_belief_id)
        kind = str(self.intervention_kind)
        if kind not in INTERVENTION_KINDS:
            raise ValueError(f"intervention_kind must be one of: {', '.join(sorted(INTERVENTION_KINDS))}")
        if not target_node_id and not target_belief_id:
            raise ValueError("target_node_id or target_belief_id is required")
        rationale = str(self.rationale)
        intervention_id = self.intervention_id or intervention_content_id(
            target_node_id,
            target_belief_id,
            self.new_value,
            kind,
            rationale,
        )
        object.__setattr__(self, "intervention_id", str(intervention_id))
        object.__setattr__(self, "target_node_id", target_node_id)
        object.__setattr__(self, "target_belief_id", target_belief_id)
        object.__setattr__(self, "intervention_kind", kind)
        object.__setattr__(self, "rationale", rationale)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intervention_id": self.intervention_id,
            "target_node_id": self.target_node_id,
            "target_belief_id": self.target_belief_id,
            "new_value": _jsonable(self.new_value),
            "intervention_kind": self.intervention_kind,
            "rationale": self.rationale,
        }


def intervention_from_dict(raw: dict[str, Any]) -> Intervention:
    return Intervention(
        intervention_id=str(raw.get("intervention_id") or ""),
        target_node_id=str(raw.get("target_node_id") or ""),
        target_belief_id=None if raw.get("target_belief_id") is None else str(raw["target_belief_id"]),
        new_value=raw.get("new_value"),
        intervention_kind=str(raw.get("intervention_kind") or "set"),
        rationale=str(raw.get("rationale") or ""),
    )


@dataclass(frozen=True)
class CounterfactualBranch:
    """A continuously tracked alternate state anchored to an actual snapshot."""

    branch_id: str = ""
    parent_state_hash: str = ""
    interventions: tuple[Intervention, ...] = ()
    description: str = ""
    utility_estimate: float | None = None
    probability_weight: float = 0.5
    status: str = "active"
    dependent_belief_ids: tuple[str, ...] = ()
    dependent_goal_ids: tuple[str, ...] = ()
    causal_predictions: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)
    explored_at: datetime | None = None

    def __post_init__(self) -> None:
        if not self.parent_state_hash:
            raise ValueError("parent_state_hash is required")
        interventions = tuple(
            item if isinstance(item, Intervention) else intervention_from_dict(dict(item))  # type: ignore[arg-type]
            for item in self.interventions
        )
        status = str(self.status)
        if status not in BRANCH_STATUSES:
            raise ValueError(f"status must be one of: {', '.join(sorted(BRANCH_STATUSES))}")
        created_at = _ensure_datetime(self.created_at)
        explored_at = _optional_datetime(self.explored_at)
        branch_id = self.branch_id or counterfactual_branch_content_id(self.parent_state_hash, interventions, created_at)
        object.__setattr__(self, "branch_id", str(branch_id))
        object.__setattr__(self, "interventions", interventions)
        object.__setattr__(self, "description", self.description or _describe_interventions(interventions))
        object.__setattr__(self, "utility_estimate", None if self.utility_estimate is None else float(self.utility_estimate))
        object.__setattr__(self, "probability_weight", _clamp(float(self.probability_weight)))
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "dependent_belief_ids", _unique(self.dependent_belief_ids))
        object.__setattr__(self, "dependent_goal_ids", _unique(self.dependent_goal_ids))
        object.__setattr__(self, "causal_predictions", dict(self.causal_predictions))
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "explored_at", explored_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "parent_state_hash": self.parent_state_hash,
            "interventions": [item.to_dict() for item in self.interventions],
            "description": self.description,
            "utility_estimate": self.utility_estimate,
            "probability_weight": self.probability_weight,
            "status": self.status,
            "dependent_belief_ids": list(self.dependent_belief_ids),
            "dependent_goal_ids": list(self.dependent_goal_ids),
            "causal_predictions": _jsonable(self.causal_predictions),
            "created_at": _iso(self.created_at),
            "explored_at": None if self.explored_at is None else _iso(self.explored_at),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def counterfactual_branch_from_dict(raw: dict[str, Any]) -> CounterfactualBranch:
    return CounterfactualBranch(
        branch_id=str(raw.get("branch_id") or ""),
        parent_state_hash=str(raw["parent_state_hash"]),
        interventions=tuple(intervention_from_dict(dict(item)) for item in raw.get("interventions", ())),
        description=str(raw.get("description") or ""),
        utility_estimate=None if raw.get("utility_estimate") is None else float(raw["utility_estimate"]),
        probability_weight=float(raw.get("probability_weight", 0.5)),
        status=str(raw.get("status") or "active"),
        dependent_belief_ids=tuple(str(item) for item in raw.get("dependent_belief_ids", ())),
        dependent_goal_ids=tuple(str(item) for item in raw.get("dependent_goal_ids", ())),
        causal_predictions=dict(raw.get("causal_predictions") or {}),
        created_at=_ensure_datetime(raw.get("created_at")),
        explored_at=_optional_datetime(raw.get("explored_at")),
    )


def counterfactual_branch_from_json(text: str) -> CounterfactualBranch:
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("counterfactual branch JSON must be an object")
    return counterfactual_branch_from_dict(raw)


class CounterfactualEngine:
    """SQLite-backed store for sibling counterfactual branches."""

    def __init__(self, db_path: str | Path = ":memory:", *, goal_store: GoalStore | None = None) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else Path(":memory:")
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.goal_store = goal_store
        self.current_actual_state: dict[str, Any] = {}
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

    def register_branch(self, branch: CounterfactualBranch) -> str:
        """Register or update a branch and return its branch id."""

        with self._conn:
            self._upsert(branch)
        _BRANCH_ENGINES[branch.branch_id] = self
        return branch.branch_id

    def get(self, branch_id: str) -> CounterfactualBranch | None:
        row = self._conn.execute(
            "SELECT * FROM counterfactual_branches WHERE branch_id = ?",
            (str(branch_id),),
        ).fetchone()
        return None if row is None else self._row_to_branch(row)

    def list_active(self) -> list[CounterfactualBranch]:
        rows = self._conn.execute(
            """
            SELECT * FROM counterfactual_branches
             WHERE status = 'active'
             ORDER BY probability_weight DESC, COALESCE(utility_estimate, -1.0) DESC, created_at DESC, branch_id
            """
        ).fetchall()
        return [self._row_to_branch(row) for row in rows]

    def branches_from(self, parent_state_hash: str) -> list[CounterfactualBranch]:
        rows = self._conn.execute(
            """
            SELECT * FROM counterfactual_branches
             WHERE parent_state_hash = ?
             ORDER BY created_at DESC, branch_id
            """,
            (str(parent_state_hash),),
        ).fetchall()
        return [self._row_to_branch(row) for row in rows]

    def all_branches(self) -> list[CounterfactualBranch]:
        rows = self._conn.execute(
            "SELECT * FROM counterfactual_branches ORDER BY created_at DESC, branch_id"
        ).fetchall()
        return [self._row_to_branch(row) for row in rows]

    def mark_explored(self, branch_id: str) -> CounterfactualBranch:
        branch = self.get(branch_id)
        if branch is None:
            raise KeyError(f"unknown branch_id: {branch_id}")
        updated = replace(branch, status="explored", explored_at=utc_now())
        self.register_branch(updated)
        return updated

    def mark_status(self, branch_id: str, status: str) -> CounterfactualBranch:
        if status not in BRANCH_STATUSES:
            raise ValueError(f"status must be one of: {', '.join(sorted(BRANCH_STATUSES))}")
        branch = self.get(branch_id)
        if branch is None:
            raise KeyError(f"unknown branch_id: {branch_id}")
        updated = replace(branch, status=status, explored_at=branch.explored_at or (utc_now() if status == "explored" else None))
        self.register_branch(updated)
        return updated

    def update_probability(self, branch_id: str, probability_weight: float) -> CounterfactualBranch:
        branch = self.get(branch_id)
        if branch is None:
            raise KeyError(f"unknown branch_id: {branch_id}")
        updated = replace(branch, probability_weight=_clamp(probability_weight))
        self.register_branch(updated)
        return updated

    def apply_surprise(self, surprise_event: Any, bump: float | None = None) -> list[CounterfactualBranch]:
        """Increase probability for active branches whose prediction matched a Surprise."""

        updated: list[CounterfactualBranch] = []
        magnitude = _clamp(float(getattr(surprise_event, "magnitude", 0.5)))
        amount = _clamp(bump if bump is not None else max(0.05, magnitude * 0.25))
        for branch in self.list_active():
            if not _surprise_matches_branch(surprise_event, branch):
                continue
            revised = replace(branch, probability_weight=_clamp(branch.probability_weight + amount))
            self.register_branch(revised)
            updated.append(revised)
        return updated

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS counterfactual_branches (
                    branch_id TEXT PRIMARY KEY,
                    parent_state_hash TEXT NOT NULL,
                    interventions_json TEXT NOT NULL,
                    description TEXT NOT NULL,
                    utility_estimate REAL,
                    probability_weight REAL NOT NULL CHECK(probability_weight >= 0.0 AND probability_weight <= 1.0),
                    status TEXT NOT NULL,
                    dependent_belief_ids_json TEXT NOT NULL,
                    dependent_goal_ids_json TEXT NOT NULL,
                    causal_predictions_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    explored_at TEXT
                ) STRICT
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_counterfactual_status ON counterfactual_branches(status)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_counterfactual_parent ON counterfactual_branches(parent_state_hash)")

    def _upsert(self, branch: CounterfactualBranch) -> None:
        self._conn.execute(
            """
            INSERT INTO counterfactual_branches (
                branch_id, parent_state_hash, interventions_json, description,
                utility_estimate, probability_weight, status, dependent_belief_ids_json,
                dependent_goal_ids_json, causal_predictions_json, created_at, explored_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(branch_id) DO UPDATE SET
                parent_state_hash = excluded.parent_state_hash,
                interventions_json = excluded.interventions_json,
                description = excluded.description,
                utility_estimate = excluded.utility_estimate,
                probability_weight = excluded.probability_weight,
                status = excluded.status,
                dependent_belief_ids_json = excluded.dependent_belief_ids_json,
                dependent_goal_ids_json = excluded.dependent_goal_ids_json,
                causal_predictions_json = excluded.causal_predictions_json,
                created_at = excluded.created_at,
                explored_at = excluded.explored_at
            """,
            (
                branch.branch_id,
                branch.parent_state_hash,
                _canonical_json([item.to_dict() for item in branch.interventions]),
                branch.description,
                branch.utility_estimate,
                branch.probability_weight,
                branch.status,
                _canonical_json(list(branch.dependent_belief_ids)),
                _canonical_json(list(branch.dependent_goal_ids)),
                _canonical_json(branch.causal_predictions),
                _iso(branch.created_at),
                None if branch.explored_at is None else _iso(branch.explored_at),
            ),
        )

    def _row_to_branch(self, row: sqlite3.Row) -> CounterfactualBranch:
        return CounterfactualBranch(
            branch_id=str(row["branch_id"]),
            parent_state_hash=str(row["parent_state_hash"]),
            interventions=tuple(intervention_from_dict(dict(item)) for item in json.loads(str(row["interventions_json"]))),
            description=str(row["description"]),
            utility_estimate=None if row["utility_estimate"] is None else float(row["utility_estimate"]),
            probability_weight=float(row["probability_weight"]),
            status=str(row["status"]),
            dependent_belief_ids=tuple(str(item) for item in json.loads(str(row["dependent_belief_ids_json"]))),
            dependent_goal_ids=tuple(str(item) for item in json.loads(str(row["dependent_goal_ids_json"]))),
            causal_predictions=json.loads(str(row["causal_predictions_json"])),
            created_at=_ensure_datetime(str(row["created_at"])),
            explored_at=None if row["explored_at"] is None else _ensure_datetime(str(row["explored_at"])),
        )


def imagine(
    actual_state: dict[str, Any],
    interventions: list[Intervention],
    causal_graph: CausalGraph,
    max_depth: int = 4,
) -> CounterfactualBranch:
    """Create a branch by applying interventions and propagating effects."""

    parent_state_hash = state_content_hash(actual_state)
    normalized = tuple(interventions)
    predictions: dict[str, Any] = {}
    dependent_beliefs: list[str] = []
    dependent_goals: list[str] = []

    for intervention in normalized:
        if intervention.target_belief_id:
            dependent_beliefs.append(intervention.target_belief_id)
        target_node = causal_graph.node(intervention.target_node_id) if intervention.target_node_id else None
        if target_node is not None:
            if target_node.kind == "belief":
                dependent_beliefs.append(target_node.referent_id)
            if target_node.kind == "goal":
                dependent_goals.append(target_node.referent_id)
        if not intervention.target_node_id or intervention.target_node_id.startswith("external:"):
            continue
        value = _intervention_value(actual_state, intervention)
        target_prediction = {
            "node_id": intervention.target_node_id,
            "value": _jsonable(value),
            "confidence": 1.0,
            "contributors": [
                {
                    "intervention_id": intervention.intervention_id,
                    "intervention_kind": intervention.intervention_kind,
                    "depth": 0,
                }
            ],
        }
        if target_node is not None:
            target_prediction["node_kind"] = target_node.kind
            target_prediction["referent_id"] = target_node.referent_id
        predictions[intervention.target_node_id] = _merge_prediction(
            predictions.get(intervention.target_node_id),
            target_prediction,
        )
        propagated = propagate(
            causal_graph,
            intervention.target_node_id,
            {"value": value, "confidence": 1.0},
            max_depth=max_depth,
        )
        for node_id, prediction in propagated.items():
            predictions[node_id] = _merge_prediction(predictions.get(node_id), prediction)
            node = causal_graph.node(node_id)
            if node is None:
                continue
            if node.kind == "belief":
                dependent_beliefs.append(node.referent_id)
            if node.kind == "goal":
                dependent_goals.append(node.referent_id)

    branch_utilities, actual_utilities = _annotate_goal_utilities(causal_graph, predictions, actual_state)
    dependent_goals.extend(branch_utilities)
    utility_estimate = max(branch_utilities.values()) if branch_utilities else None
    branch = CounterfactualBranch(
        parent_state_hash=parent_state_hash,
        interventions=normalized,
        description=_describe_interventions(normalized),
        utility_estimate=utility_estimate,
        probability_weight=0.5,
        status="active",
        dependent_belief_ids=_unique(dependent_beliefs),
        dependent_goal_ids=_unique(dependent_goals),
        causal_predictions=predictions,
    )
    _flag_promising_goals(causal_graph, branch, branch_utilities, actual_utilities)
    return branch


def compare(
    branch_a: CounterfactualBranch,
    branch_b: CounterfactualBranch,
    evaluator: Callable[[dict[str, Any]], float],
) -> dict[str, Any]:
    """Compare two counterfactual branches under a caller-supplied evaluator."""

    state_a = _branch_state(branch_a)
    state_b = _branch_state(branch_b)
    utility_a = float(evaluator(state_a))
    utility_b = float(evaluator(state_b))
    ids_a = {item.intervention_id: item for item in branch_a.interventions}
    ids_b = {item.intervention_id: item for item in branch_b.interventions}
    common_ids = sorted(set(ids_a) & set(ids_b))
    novel_ids = sorted(set(ids_b) - set(ids_a))
    return {
        "utility_a": utility_a,
        "utility_b": utility_b,
        "delta_utility": utility_b - utility_a,
        "divergence_in_predictions": _prediction_divergence(branch_a, branch_b),
        "common_interventions": [ids_b[item].to_dict() for item in common_ids],
        "novel_interventions_in_b": [ids_b[item].to_dict() for item in novel_ids],
    }


def regret(actual_outcome: dict[str, Any], alternative_branch: CounterfactualBranch, goal_store: GoalStore) -> float:
    """Return a 0.0-1.0 regret score for utility lost versus an alternative."""

    if _actual_matches_branch(actual_outcome, alternative_branch):
        return 0.0
    branch_utilities = _branch_goal_utilities(alternative_branch)
    if branch_utilities:
        losses: list[float] = []
        for goal_id, alternative_utility in branch_utilities.items():
            goal = goal_store.get(goal_id)
            if goal is None:
                continue
            actual_utility = evaluate(goal, actual_outcome)
            losses.append(max(0.0, alternative_utility - actual_utility))
        return _clamp(sum(losses) / len(losses)) if losses else 0.0
    if alternative_branch.utility_estimate is None:
        return 0.0
    actual_utility = _actual_utility(actual_outcome)
    return _clamp(alternative_branch.utility_estimate - actual_utility)


def merge(branch: CounterfactualBranch, actual_state: dict[str, Any]) -> dict[str, Any]:
    """Promote a branch's predicted state into actual state and mark it merged."""

    promoted = dict(actual_state)
    for node_id, prediction in branch.causal_predictions.items():
        if isinstance(prediction, dict) and "value" in prediction:
            promoted[node_id] = prediction["value"]
    promoted["_counterfactual_merged_branch_id"] = branch.branch_id
    promoted["_counterfactual_status"] = "merged"
    engine = _BRANCH_ENGINES.get(branch.branch_id)
    if engine is not None:
        engine.mark_status(branch.branch_id, "merged")
    return promoted


def prune_low_probability(engine: CounterfactualEngine, min_weight: float = 0.1) -> int:
    """Mark active branches below the probability threshold as rejected."""

    removed = 0
    for branch in engine.list_active():
        if branch.probability_weight < float(min_weight):
            engine.mark_status(branch.branch_id, "rejected")
            removed += 1
    return removed


def top_alternatives(engine: CounterfactualEngine, goal_id: str, top_k: int = 3) -> list[CounterfactualBranch]:
    """Return active branches with the highest predicted utility for a goal."""

    ranked = [
        (branch, _goal_utility(branch, goal_id))
        for branch in engine.list_active()
    ]
    ranked = [(branch, score) for branch, score in ranked if score is not None]
    ranked.sort(key=lambda item: (item[1], item[0].probability_weight, item[0].created_at, item[0].branch_id), reverse=True)
    return [branch for branch, _score in ranked[: int(top_k)]]


def imagine_for_goal(
    goal_id: str,
    current_state: dict[str, Any],
    causal_graph: CausalGraph,
    num_branches: int = 5,
) -> list[CounterfactualBranch]:
    """Generate plausible branches whose interventions would advance a goal."""

    goal_store = causal_graph.goal_store
    if goal_store is None:
        return []
    goal = goal_store.get(goal_id)
    if goal is None:
        return []
    goal_node = _goal_node(causal_graph, goal_id)
    if goal_node is None:
        return []

    branches: list[CounterfactualBranch] = []
    seen_targets: set[str] = set()
    for source, path in causal_graph.causes_of(goal_node.node_id, max_depth=4):
        if len(branches) >= int(num_branches):
            break
        if source.node_id in seen_targets:
            continue
        desired = _intervention_for_goal_value(goal, path)
        intervention = Intervention(
            target_node_id=source.node_id,
            new_value=desired,
            intervention_kind="set",
            rationale=f"advance goal {goal_id}",
        )
        branches.append(imagine(current_state, [intervention], causal_graph, max_depth=4))
        seen_targets.add(source.node_id)

    if len(branches) < int(num_branches):
        direct_value = _desired_goal_metric_value(goal)
        direct = Intervention(
            target_node_id=goal_node.node_id,
            new_value=direct_value,
            intervention_kind="set",
            rationale=f"directly satisfy goal {goal_id}",
        )
        branches.append(imagine(current_state, [direct], causal_graph, max_depth=1))

    branches.sort(key=lambda branch: (_goal_utility(branch, goal_id) or -1.0, branch.utility_estimate or -1.0), reverse=True)
    return branches[: int(num_branches)]


def _annotate_goal_utilities(
    graph: CausalGraph,
    predictions: dict[str, Any],
    actual_state: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    branch_utilities: dict[str, float] = {}
    actual_utilities: dict[str, float] = {}
    if graph.goal_store is None:
        return branch_utilities, actual_utilities
    for node_id, prediction in list(predictions.items()):
        node = graph.node(node_id)
        if node is None or node.kind != "goal":
            continue
        goal = graph.goal_store.get(node.referent_id)
        if goal is None:
            continue
        value = prediction.get("value") if isinstance(prediction, dict) else prediction
        score = float(evaluate(goal, _goal_state(goal, value, actual_state)))
        actual_score = float(evaluate(goal, actual_state))
        branch_utilities[goal.goal_id] = score
        actual_utilities[goal.goal_id] = actual_score
        if isinstance(prediction, dict):
            updated = dict(prediction)
            updated["goal_id"] = goal.goal_id
            updated["goal_score"] = score
            predictions[node_id] = updated
    return branch_utilities, actual_utilities


def _flag_promising_goals(
    graph: CausalGraph,
    branch: CounterfactualBranch,
    branch_utilities: dict[str, float],
    actual_utilities: dict[str, float],
) -> None:
    if graph.goal_store is None:
        return
    for goal_id, branch_utility in branch_utilities.items():
        actual = actual_utilities.get(goal_id, 0.0)
        if branch_utility <= actual * 1.5:
            continue
        goal = graph.goal_store.get(goal_id)
        if goal is None:
            continue
        existing = goal.metadata.get("promising_branch_ids", ())
        if isinstance(existing, str):
            ids = [existing]
        elif isinstance(existing, Iterable):
            ids = [str(item) for item in existing]
        else:
            ids = []
        ids = list(_unique([*ids, branch.branch_id]))
        metadata = {
            **goal.metadata,
            "promising_branch_ids": ids,
            "promising_branch_updated_at": _iso(utc_now()),
        }
        graph.goal_store.register(replace(goal, metadata=metadata, updated_at=utc_now()))


def _surprise_matches_branch(surprise_event: Any, branch: CounterfactualBranch) -> bool:
    observed = getattr(surprise_event, "observed", None)
    proposition = str(getattr(surprise_event, "proposition", ""))
    for node_id, prediction in branch.causal_predictions.items():
        if not isinstance(prediction, dict):
            continue
        value = prediction.get("value")
        if value == observed:
            return True
        if proposition and proposition in {node_id, str(prediction.get("node_id")), str(prediction.get("referent_id"))}:
            return value == observed or prediction.get("observed") == observed
    return False


def _goal_node(graph: CausalGraph, goal_id: str) -> Any | None:
    for node in graph.nodes():
        if node.kind == "goal" and node.referent_id == goal_id:
            return node
    return None


def _intervention_for_goal_value(goal: Goal, path: list[Any]) -> float:
    desired = _desired_goal_metric_value(goal)
    strength = 1.0
    for edge in path:
        strength *= float(edge.strength)
    if strength == 0.0:
        return desired
    return desired / strength


def _desired_goal_metric_value(goal: Goal) -> float:
    spec = goal.utility_spec
    kind = str(spec.get("kind"))
    if kind == "min":
        return 0.0
    if spec.get("target_value") is not None:
        return _to_float(spec.get("target_value"), 1.0)
    return 1.0


def _goal_state(goal: Goal, value: Any, actual_state: dict[str, Any]) -> dict[str, Any]:
    metric = str(goal.utility_spec.get("metric") or "value")
    state = dict(actual_state)
    if isinstance(value, dict):
        state.update(value)
        if metric not in state and "value" in value:
            state[metric] = value["value"]
    else:
        state[metric] = value
        state["value"] = value
    return state


def _intervention_value(actual_state: dict[str, Any], intervention: Intervention) -> Any:
    if intervention.intervention_kind == "set":
        return intervention.new_value
    if intervention.intervention_kind == "block":
        return 0.0
    base = _state_value(actual_state, intervention.target_node_id)
    if intervention.intervention_kind == "amplify":
        factor = _to_float(intervention.new_value, 2.0)
        if isinstance(base, (int, float)) and not isinstance(base, bool):
            return float(base) * factor
        return intervention.new_value
    if intervention.intervention_kind == "negate":
        target = intervention.new_value if intervention.new_value is not None else base
        if isinstance(target, bool):
            return not target
        if isinstance(target, (int, float)):
            return -float(target)
        return False if target else True
    return intervention.new_value


def _state_value(state: dict[str, Any], node_id: str) -> Any:
    if node_id in state:
        raw = state[node_id]
        if isinstance(raw, dict) and "value" in raw:
            return raw["value"]
        return raw
    for key in ("value", "state", "observed", "observation"):
        if key in state:
            return state[key]
    return 1.0


def _merge_prediction(existing: Any | None, incoming: Any) -> Any:
    if existing is None or not isinstance(existing, dict) or not isinstance(incoming, dict):
        return incoming
    left = existing.get("value")
    right = incoming.get("value")
    merged = dict(existing)
    if isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, (int, float)) and not isinstance(right, bool):
        merged["value"] = float(left) + float(right)
    else:
        merged["value"] = right
    merged["confidence"] = _clamp(float(existing.get("confidence", 0.0)) + float(incoming.get("confidence", 0.0)))
    merged["contributors"] = [
        *list(existing.get("contributors", ())),
        *list(incoming.get("contributors", ())),
    ]
    for key, value in incoming.items():
        if key not in {"value", "confidence", "contributors"}:
            merged[key] = value
    return merged


def _branch_state(branch: CounterfactualBranch) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for node_id, prediction in branch.causal_predictions.items():
        if isinstance(prediction, dict) and "value" in prediction:
            state[node_id] = prediction["value"]
            if prediction.get("goal_id"):
                state[str(prediction["goal_id"])] = prediction.get("goal_score", prediction["value"])
        else:
            state[node_id] = prediction
    return state


def _prediction_divergence(
    branch_a: CounterfactualBranch,
    branch_b: CounterfactualBranch,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for node_id in sorted(set(branch_a.causal_predictions) | set(branch_b.causal_predictions)):
        left = branch_a.causal_predictions.get(node_id)
        right = branch_b.causal_predictions.get(node_id)
        if _prediction_value(left) == _prediction_value(right):
            continue
        out[node_id] = {"a": _prediction_value(left), "b": _prediction_value(right)}
    return out


def _prediction_value(prediction: Any) -> Any:
    if isinstance(prediction, dict) and "value" in prediction:
        return prediction["value"]
    return prediction


def _branch_goal_utilities(branch: CounterfactualBranch) -> dict[str, float]:
    out: dict[str, float] = {}
    for prediction in branch.causal_predictions.values():
        if not isinstance(prediction, dict):
            continue
        goal_id = prediction.get("goal_id")
        if goal_id is not None and prediction.get("goal_score") is not None:
            out[str(goal_id)] = float(prediction["goal_score"])
    return out


def _goal_utility(branch: CounterfactualBranch, goal_id: str) -> float | None:
    utilities = _branch_goal_utilities(branch)
    if str(goal_id) in utilities:
        return utilities[str(goal_id)]
    if str(goal_id) in branch.dependent_goal_ids and branch.utility_estimate is not None:
        return float(branch.utility_estimate)
    return None


def _actual_matches_branch(actual_outcome: dict[str, Any], branch: CounterfactualBranch) -> bool:
    if not branch.causal_predictions:
        return False
    matched = 0
    for node_id, prediction in branch.causal_predictions.items():
        expected = _prediction_value(prediction)
        if actual_outcome.get(node_id) == expected:
            matched += 1
            continue
        if isinstance(prediction, dict) and prediction.get("goal_id") and actual_outcome.get(str(prediction["goal_id"])) == prediction.get("goal_score"):
            matched += 1
    return matched > 0 and matched == len(branch.causal_predictions)


def _actual_utility(actual_outcome: dict[str, Any]) -> float:
    for key in ("utility", "utility_estimate", "score", "value"):
        if key in actual_outcome:
            return _clamp(_to_float(actual_outcome[key], 0.0))
    return 0.0


def _describe_interventions(interventions: Iterable[Intervention]) -> str:
    parts = []
    for intervention in interventions:
        target = intervention.target_node_id or str(intervention.target_belief_id)
        parts.append(f"{intervention.intervention_kind} {target} -> {intervention.new_value!r}")
    return "; ".join(parts) if parts else "No intervention"


def _unique(values: Iterable[Any]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return tuple(out)


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


__all__ = [
    "BRANCH_STATUSES",
    "INTERVENTION_KINDS",
    "CounterfactualBranch",
    "CounterfactualEngine",
    "Intervention",
    "compare",
    "counterfactual_branch_content_id",
    "counterfactual_branch_from_dict",
    "counterfactual_branch_from_json",
    "imagine",
    "imagine_for_goal",
    "intervention_content_id",
    "intervention_from_dict",
    "merge",
    "prune_low_probability",
    "regret",
    "state_content_hash",
    "top_alternatives",
]
