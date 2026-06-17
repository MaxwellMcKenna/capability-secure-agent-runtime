"""Dependency-free vector sidecar for bitemporal memory.

The lab keeps embeddings caller-supplied and stores vectors in JSON next to
the SQLite database. Production should replace this module with pgvector over
the same ``fact_id`` identifiers.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

from agent_environment_lab.bitemporal import MEMORY_ADAPTER, MemoryPermissionDenied
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.models import Action


class VectorIndex:
    """Small persistent cosine-similarity index."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._vectors: dict[str, list[float]] = {}
        self._load()

    def add(self, fact_id: str, embedding: list[float]) -> None:
        if not fact_id:
            raise ValueError("fact_id is required")
        vector = _clean_vector(embedding)
        if not vector:
            raise ValueError("embedding must contain at least one finite number")
        self._vectors[fact_id] = vector
        self._save()

    def remove(self, fact_id: str) -> None:
        if fact_id in self._vectors:
            del self._vectors[fact_id]
            self._save()

    def search(
        self,
        query: list[float],
        k: int = 10,
        *,
        gate: CapabilityGate | None = None,
        capability_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """Return the top-k fact ids by cosine similarity."""

        if gate is not None:
            _authorize_vector_search(gate, capability_id)
        if k < 0:
            raise ValueError("k must be non-negative")
        q = _clean_vector(query)
        if not q or k == 0:
            return []
        scored = [
            (fact_id, _cosine(q, vector))
            for fact_id, vector in self._vectors.items()
            if len(vector) == len(q)
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def get(self, fact_id: str) -> list[float] | None:
        found = self._vectors.get(fact_id)
        return None if found is None else list(found)

    def ids(self) -> list[str]:
        return sorted(self._vectors)

    def to_dict(self) -> dict[str, list[float]]:
        return {fact_id: list(vector) for fact_id, vector in sorted(self._vectors.items())}

    def _load(self) -> None:
        if not self.path.exists():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("vector index JSON must be an object")
        vectors: dict[str, list[float]] = {}
        for fact_id, vector in raw.items():
            if not isinstance(vector, list):
                raise ValueError(f"vector for {fact_id} must be a list")
            vectors[str(fact_id)] = _clean_vector(vector)
        self._vectors = vectors

    def _save(self) -> None:
        self.path.write_text(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )


def toy_embed(text: str, dimensions: int = 16) -> list[float]:
    """Deterministic hash embedder used only for tests and demos."""

    if dimensions <= 0:
        raise ValueError("dimensions must be positive")
    buckets = [0.0 for _ in range(dimensions)]
    words = [part for part in text.lower().split() if part]
    for word in words or [text.lower()]:
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        for i, byte in enumerate(digest[:dimensions]):
            buckets[i] += (byte / 255.0) - 0.5
    norm = math.sqrt(sum(value * value for value in buckets))
    if norm == 0.0:
        return buckets
    return [value / norm for value in buckets]


def _clean_vector(values: Iterable[float]) -> list[float]:
    out: list[float] = []
    for value in values:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("embedding values must be finite")
        out.append(numeric)
    return out


def _cosine(left: list[float], right: list[float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _authorize_vector_search(gate: CapabilityGate, capability_id: str | None) -> None:
    decision = gate.authorize_action(
        Action(
            kind="memory:vector_search",
            target_id="memory/vector",
            params={},
            capability_id=capability_id,
        ),
        MEMORY_ADAPTER,
        None,
        capability_id,
    )
    if not decision.allowed:
        raise MemoryPermissionDenied(decision.reason)


__all__ = ["VectorIndex", "toy_embed"]
