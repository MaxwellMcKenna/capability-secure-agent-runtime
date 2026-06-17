"""First-class uncertain values for the AI-native substrate.

The belief layer treats values as confidence-bearing propositions with
evidence, provenance, and dependency links. The implementation is intentionally
small and dependency-free, matching the lab's other native runtime primitives.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    value = _ensure_datetime(value)
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _ensure_datetime(value: datetime | str | None) -> datetime:
    if value is None:
        return utc_now()
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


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


def belief_content_id(
    proposition: str,
    point_estimate: Any,
    evidence_sources: Iterable[str],
    created_at: datetime,
) -> str:
    """Return the deterministic content-addressed id for a belief at birth."""

    return _content_id(
        "belief",
        {
            "proposition": proposition,
            "point_estimate": point_estimate,
            "evidence_sources": list(evidence_sources),
            "created_at": _iso(created_at),
        },
    )


@dataclass(frozen=True)
class Belief:
    """An immutable confidence-bearing proposition."""

    proposition: str
    point_estimate: Any
    confidence: float
    distribution: dict[str, float] | None = None
    evidence_sources: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    belief_id: str = ""
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime | None = None
    last_observation_id: str | None = None

    def __post_init__(self) -> None:
        if not self.proposition:
            raise ValueError("proposition is required")
        confidence = float(self.confidence)
        if confidence < 0.0 or confidence > 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        created_at = _ensure_datetime(self.created_at)
        updated_at = created_at if self.updated_at is None else _ensure_datetime(self.updated_at)
        sources = tuple(str(source) for source in self.evidence_sources)
        dependencies = tuple(str(dependency) for dependency in self.dependencies)
        distribution = None
        if self.distribution is not None:
            distribution = {str(key): float(value) for key, value in self.distribution.items()}
            for key, value in distribution.items():
                if value < 0.0 or value > 1.0:
                    raise ValueError(f"distribution probability for {key!r} must be between 0.0 and 1.0")
        belief_id = self.belief_id or belief_content_id(self.proposition, self.point_estimate, sources, created_at)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "updated_at", updated_at)
        object.__setattr__(self, "evidence_sources", sources)
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "distribution", distribution)
        object.__setattr__(self, "belief_id", belief_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposition": self.proposition,
            "point_estimate": _jsonable(self.point_estimate),
            "confidence": self.confidence,
            "distribution": dict(self.distribution) if self.distribution is not None else None,
            "evidence_sources": list(self.evidence_sources),
            "dependencies": list(self.dependencies),
            "belief_id": self.belief_id,
            "created_at": _iso(self.created_at),
            "updated_at": _iso(self.updated_at),
            "last_observation_id": self.last_observation_id,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Hypothesis(Belief):
    """An unverified belief candidate."""

    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["verified"] = self.verified
        return data


@dataclass(frozen=True)
class Surprise:
    """A recorded mismatch between expected and observed values."""

    proposition: str
    expected: Any
    observed: Any
    magnitude: float
    occurred_at: datetime = field(default_factory=utc_now)
    dependent_beliefs: tuple[str, ...] = ()
    surprise_id: str = ""

    def __post_init__(self) -> None:
        magnitude = _clamp(float(self.magnitude))
        occurred_at = _ensure_datetime(self.occurred_at)
        dependents = tuple(str(item) for item in self.dependent_beliefs)
        surprise_id = self.surprise_id or _content_id(
            "surprise",
            {
                "proposition": self.proposition,
                "expected": self.expected,
                "observed": self.observed,
                "magnitude": magnitude,
                "occurred_at": _iso(occurred_at),
                "dependent_beliefs": list(dependents),
            },
        )
        object.__setattr__(self, "magnitude", magnitude)
        object.__setattr__(self, "occurred_at", occurred_at)
        object.__setattr__(self, "dependent_beliefs", dependents)
        object.__setattr__(self, "surprise_id", surprise_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "surprise_id": self.surprise_id,
            "proposition": self.proposition,
            "expected": _jsonable(self.expected),
            "observed": _jsonable(self.observed),
            "magnitude": self.magnitude,
            "occurred_at": _iso(self.occurred_at),
            "dependent_beliefs": list(self.dependent_beliefs),
        }


def belief_from_dict(raw: dict[str, Any]) -> Belief:
    cls = Hypothesis if "verified" in raw and raw.get("verified") is False else Belief
    return cls(
        proposition=str(raw["proposition"]),
        point_estimate=raw.get("point_estimate"),
        confidence=float(raw["confidence"]),
        distribution=None if raw.get("distribution") is None else dict(raw["distribution"]),
        evidence_sources=tuple(str(item) for item in raw.get("evidence_sources", ())),
        dependencies=tuple(str(item) for item in raw.get("dependencies", ())),
        belief_id=str(raw.get("belief_id") or ""),
        created_at=_ensure_datetime(raw.get("created_at")),
        updated_at=_ensure_datetime(raw.get("updated_at")),
        last_observation_id=None if raw.get("last_observation_id") is None else str(raw["last_observation_id"]),
    )


def belief_from_json(text: str) -> Belief:
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("belief JSON must be an object")
    return belief_from_dict(raw)


class BeliefStore:
    """SQLite-backed store for current beliefs and their immutable versions."""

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

    def register(self, belief: Belief) -> str:
        """Register a belief version and return its belief id."""

        self._validate_belief(belief)
        tx_from = _iso(utc_now())
        with self._conn:
            current = self._current_row(belief.belief_id)
            if current is not None:
                self._conn.execute(
                    "UPDATE belief_versions SET tx_to = ? WHERE version_id = ?",
                    (tx_from, int(current["version_id"])),
                )
            self._insert_row(belief, tx_from, None)
        return belief.belief_id

    def get(self, belief_id: str) -> Belief | None:
        row = self._current_row(str(belief_id))
        return None if row is None else self._row_to_belief(row)

    def search(self, proposition_query: str) -> list[Belief]:
        query = f"%{str(proposition_query).lower()}%"
        rows = self._conn.execute(
            """
            SELECT * FROM belief_versions
             WHERE tx_to IS NULL AND lower(proposition) LIKE ?
             ORDER BY updated_at DESC, version_id DESC
            """,
            (query,),
        ).fetchall()
        return [self._row_to_belief(row) for row in rows]

    def by_confidence(self, min_confidence: float) -> list[Belief]:
        rows = self._conn.execute(
            """
            SELECT * FROM belief_versions
             WHERE tx_to IS NULL AND confidence >= ?
             ORDER BY confidence DESC, updated_at DESC, version_id DESC
            """,
            (float(min_confidence),),
        ).fetchall()
        return [self._row_to_belief(row) for row in rows]

    def dependents_of(self, belief_id: str) -> list[Belief]:
        target = str(belief_id)
        return [belief for belief in self.all_current() if target in belief.dependencies]

    def history(self, belief_id: str) -> list[Belief]:
        rows = self._conn.execute(
            """
            SELECT * FROM belief_versions
             WHERE belief_id = ?
             ORDER BY tx_from, version_id
            """,
            (str(belief_id),),
        ).fetchall()
        return [self._row_to_belief(row) for row in rows]

    def list_recent(self, limit: int = 50) -> list[str]:
        rows = self._conn.execute(
            """
            SELECT belief_id FROM belief_versions
             WHERE tx_to IS NULL
             ORDER BY updated_at DESC, version_id DESC
             LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [str(row["belief_id"]) for row in rows]

    def all_current(self) -> list[Belief]:
        rows = self._conn.execute(
            """
            SELECT * FROM belief_versions
             WHERE tx_to IS NULL
             ORDER BY updated_at DESC, version_id DESC
            """
        ).fetchall()
        return [self._row_to_belief(row) for row in rows]

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS count FROM belief_versions WHERE tx_to IS NULL").fetchone()
        return int(row["count"])

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS belief_versions (
                    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    belief_id TEXT NOT NULL,
                    proposition TEXT NOT NULL,
                    point_estimate_json TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
                    distribution_json TEXT,
                    evidence_sources_json TEXT NOT NULL,
                    dependencies_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_observation_id TEXT,
                    tx_from TEXT NOT NULL,
                    tx_to TEXT
                ) STRICT
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_belief_versions_current ON belief_versions(belief_id, tx_to)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_belief_versions_proposition ON belief_versions(proposition)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_belief_versions_confidence ON belief_versions(confidence)"
            )

    def _insert_row(self, belief: Belief, tx_from: str, tx_to: str | None) -> None:
        self._conn.execute(
            """
            INSERT INTO belief_versions (
                belief_id, proposition, point_estimate_json, confidence,
                distribution_json, evidence_sources_json, dependencies_json,
                created_at, updated_at, last_observation_id, tx_from, tx_to
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                belief.belief_id,
                belief.proposition,
                _canonical_json(belief.point_estimate),
                belief.confidence,
                None if belief.distribution is None else _canonical_json(belief.distribution),
                _canonical_json(list(belief.evidence_sources)),
                _canonical_json(list(belief.dependencies)),
                _iso(belief.created_at),
                _iso(belief.updated_at),
                belief.last_observation_id,
                tx_from,
                tx_to,
            ),
        )

    def _current_row(self, belief_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            """
            SELECT * FROM belief_versions
             WHERE belief_id = ? AND tx_to IS NULL
             ORDER BY updated_at DESC, version_id DESC
             LIMIT 1
            """,
            (belief_id,),
        ).fetchone()

    def _row_to_belief(self, row: sqlite3.Row) -> Belief:
        distribution = row["distribution_json"]
        return Belief(
            proposition=str(row["proposition"]),
            point_estimate=json.loads(str(row["point_estimate_json"])),
            confidence=float(row["confidence"]),
            distribution=None if distribution is None else json.loads(str(distribution)),
            evidence_sources=tuple(str(item) for item in json.loads(str(row["evidence_sources_json"]))),
            dependencies=tuple(str(item) for item in json.loads(str(row["dependencies_json"]))),
            belief_id=str(row["belief_id"]),
            created_at=_ensure_datetime(str(row["created_at"])),
            updated_at=_ensure_datetime(str(row["updated_at"])),
            last_observation_id=None if row["last_observation_id"] is None else str(row["last_observation_id"]),
        )

    @staticmethod
    def _validate_belief(belief: Belief) -> None:
        if not belief.belief_id:
            raise ValueError("belief_id is required")
        if not belief.proposition:
            raise ValueError("proposition is required")
        if belief.confidence < 0.0 or belief.confidence > 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")


def update(belief: Belief, observation: Any, source: str, weight: float = 1.0) -> Belief:
    """Return a new belief version after a conservative Bayesian-style update."""

    alpha = _clamp(float(weight)) * 0.35
    support = _observation_support(belief, observation)
    confidence = _clamp(belief.confidence + (support - belief.confidence) * alpha)
    distribution, point_estimate = _updated_distribution(belief, observation, alpha)
    updated_at = _next_time_after(belief.updated_at)
    sources = _append_unique(belief.evidence_sources, str(source))
    observation_id = _content_id(
        "observation",
        {
            "belief_id": belief.belief_id,
            "observation": observation,
            "source": source,
            "updated_at": _iso(updated_at),
        },
    )
    return replace(
        belief,
        point_estimate=point_estimate,
        confidence=confidence,
        distribution=distribution,
        evidence_sources=sources,
        updated_at=updated_at,
        last_observation_id=observation_id,
    )


def surprise(predicted: Belief, observed: Any) -> float:
    """Return how surprising an observation is given a belief, from 0.0 to 1.0."""

    if observed == predicted.point_estimate:
        return 0.0
    if predicted.distribution:
        key = str(observed)
        probability = predicted.distribution.get(key, predicted.distribution.get(_canonical_json(observed), 0.0))
        return _clamp(1.0 - probability * predicted.confidence)
    similarity = _similarity(observed, predicted.point_estimate)
    return _clamp(1.0 - similarity * predicted.confidence)


def doubt(belief: Belief, decay: float = 0.05) -> Belief:
    """Return a new belief with confidence decayed by the requested amount."""

    updated_at = _next_time_after(belief.updated_at)
    return replace(belief, confidence=max(0.0, belief.confidence - float(decay)), updated_at=updated_at)


def merge(beliefs: list[Belief], strategy: str = "weighted_average") -> Belief:
    """Combine multiple beliefs about the same proposition into one belief."""

    if not beliefs:
        raise ValueError("merge requires at least one belief")
    proposition = beliefs[0].proposition
    if any(belief.proposition != proposition for belief in beliefs):
        raise ValueError("all beliefs must have the same proposition")
    if strategy == "max_confidence":
        return max(beliefs, key=lambda item: (item.confidence, item.updated_at))
    if strategy == "weighted_average":
        weights = [max(1, len(belief.evidence_sources)) for belief in beliefs]
        total = float(sum(weights))
        confidence = sum(belief.confidence * weight for belief, weight in zip(beliefs, weights)) / total
        distribution = _merge_distributions(beliefs, weights)
        point_estimate = _best_point_estimate(beliefs, distribution)
    elif strategy == "dependency_chain":
        confidence = min(belief.confidence for belief in beliefs)
        distribution = _merge_distributions(beliefs, [1 for _ in beliefs])
        point_estimate = max(beliefs, key=lambda item: item.updated_at).point_estimate
    else:
        raise ValueError(f"unknown merge strategy: {strategy}")
    created_at = min(belief.created_at for belief in beliefs)
    dependencies = _unique([belief.belief_id for belief in beliefs] + [dep for belief in beliefs for dep in belief.dependencies])
    return Belief(
        proposition=proposition,
        point_estimate=point_estimate,
        confidence=_clamp(confidence),
        distribution=distribution,
        evidence_sources=_unique([source for belief in beliefs for source in belief.evidence_sources]),
        dependencies=dependencies,
        created_at=created_at,
        updated_at=utc_now(),
    )


def verify(belief: Belief, evidence: dict) -> Belief:
    """Return a verified belief strengthened or weakened by the evidence."""

    consistent = _evidence_consistent(belief, evidence)
    if consistent:
        confidence = _clamp(belief.confidence + (1.0 - belief.confidence) * 0.25)
    else:
        confidence = _clamp(belief.confidence * 0.75)
    updated_at = _next_time_after(belief.updated_at)
    source = str(evidence.get("source") or _content_id("evidence", evidence))
    observation = _evidence_observation(evidence)
    observation_id = _content_id(
        "observation",
        {
            "belief_id": belief.belief_id,
            "evidence": evidence,
            "updated_at": _iso(updated_at),
        },
    )
    return Belief(
        proposition=belief.proposition,
        point_estimate=belief.point_estimate,
        confidence=confidence,
        distribution=belief.distribution,
        evidence_sources=_append_unique(belief.evidence_sources, source),
        dependencies=belief.dependencies,
        belief_id=belief.belief_id,
        created_at=belief.created_at,
        updated_at=updated_at,
        last_observation_id=observation_id if observation is not None else belief.last_observation_id,
    )


def make_surprise(predicted: Belief, observed: Any, dependent_beliefs: Iterable[str] = ()) -> Surprise:
    return Surprise(
        proposition=predicted.proposition,
        expected=predicted.point_estimate,
        observed=observed,
        magnitude=surprise(predicted, observed),
        dependent_beliefs=tuple(dependent_beliefs),
    )


def _updated_distribution(
    belief: Belief,
    observation: Any,
    alpha: float,
) -> tuple[dict[str, float] | None, Any]:
    if belief.distribution is None:
        return None, belief.point_estimate
    key = str(observation)
    distribution = {str(k): float(v) * (1.0 - alpha) for k, v in belief.distribution.items()}
    distribution[key] = distribution.get(key, 0.0) + alpha
    total = sum(distribution.values())
    if total > 0.0:
        distribution = {key: value / total for key, value in distribution.items()}
    point_estimate = max(distribution.items(), key=lambda item: item[1])[0]
    return distribution, point_estimate


def _observation_support(belief: Belief, observation: Any) -> float:
    if belief.distribution:
        key = str(observation)
        return _clamp(belief.distribution.get(key, belief.distribution.get(_canonical_json(observation), 0.0)))
    return _similarity(observation, belief.point_estimate)


def _similarity(left: Any, right: Any) -> float:
    if left == right:
        return 1.0
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        scale = max(abs(float(left)), abs(float(right)), 1.0)
        return _clamp(1.0 - abs(float(left) - float(right)) / scale)
    if isinstance(left, (list, tuple, set)) and isinstance(right, (list, tuple, set)):
        left_set = {_canonical_json(item) for item in left}
        right_set = {_canonical_json(item) for item in right}
        if not left_set and not right_set:
            return 1.0
        if not left_set or not right_set:
            return 0.0
        return len(left_set & right_set) / len(left_set | right_set)
    if isinstance(left, str) and isinstance(right, str):
        left_text = left.lower()
        right_text = right.lower()
        if not left_text or not right_text:
            return 0.0
        return _clamp(SequenceMatcher(None, left_text, right_text).ratio())
    left_text = _canonical_json(left).lower()
    right_text = _canonical_json(right).lower()
    if not left_text or not right_text:
        return 0.0
    return _clamp(SequenceMatcher(None, left_text, right_text).ratio())


def _evidence_consistent(belief: Belief, evidence: dict[str, Any]) -> bool:
    if "consistent" in evidence:
        return bool(evidence["consistent"])
    observation = _evidence_observation(evidence)
    if observation is None:
        return True
    return _similarity(observation, belief.point_estimate) >= 0.8


def _evidence_observation(evidence: dict[str, Any]) -> Any:
    for key in ("observed", "point_estimate", "value", "estimate"):
        if key in evidence:
            return evidence[key]
    return None


def _merge_distributions(beliefs: list[Belief], weights: list[int]) -> dict[str, float] | None:
    if not any(belief.distribution for belief in beliefs):
        return None
    out: dict[str, float] = {}
    total = float(sum(weights))
    for belief, weight in zip(beliefs, weights):
        if belief.distribution:
            for key, value in belief.distribution.items():
                out[str(key)] = out.get(str(key), 0.0) + value * weight / total
        else:
            key = str(belief.point_estimate)
            out[key] = out.get(key, 0.0) + belief.confidence * weight / total
    total_probability = sum(out.values())
    if total_probability > 0.0:
        out = {key: value / total_probability for key, value in out.items()}
    return out


def _best_point_estimate(beliefs: list[Belief], distribution: dict[str, float] | None) -> Any:
    if distribution:
        return max(distribution.items(), key=lambda item: item[1])[0]
    return max(beliefs, key=lambda item: item.confidence).point_estimate


def _next_time_after(value: datetime | None) -> datetime:
    now = utc_now()
    if value is not None:
        previous = _ensure_datetime(value)
        if now <= previous:
            now = previous + timedelta(microseconds=1)
    return now


def _append_unique(values: Iterable[str], value: str) -> tuple[str, ...]:
    return _unique([*values, value])


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = str(value)
        if item not in seen:
            out.append(item)
            seen.add(item)
    return tuple(out)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


__all__ = [
    "Belief",
    "BeliefStore",
    "Hypothesis",
    "Surprise",
    "belief_content_id",
    "belief_from_dict",
    "belief_from_json",
    "doubt",
    "make_surprise",
    "merge",
    "surprise",
    "update",
    "utc_now",
    "verify",
]
