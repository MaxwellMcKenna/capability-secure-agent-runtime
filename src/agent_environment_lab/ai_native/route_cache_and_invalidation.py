"""
Route Cache and Invalidation for Mesh Router.

Provides a deterministic, thread-safe in-memory cache for route decisions.
Entries are keyed by capability, cost, latency, reputation, privacy, and policy,
and support time-to-live (TTL) and tag-based invalidation triggers.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from agent_environment_lab.ai_native.mesh_router import MeshRouter, RouteRequest, RouteDecision


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteCacheKey:
    """Immutable key capturing all dimensions that influence a route decision."""

    required_capability: str
    max_price: float
    min_reputation: float
    max_latency: float | None = None
    privacy_level: str | None = None
    policy_refs: tuple[str, ...] = ()
    extra_params: tuple[tuple[str, str], ...] = ()

    @staticmethod
    def from_request(
        request: RouteRequest,
        *,
        max_latency: float | None = None,
        privacy_level: str | None = None,
        policy_refs: Iterable[str] = (),
        extra_params: Dict[str, str] | None = None,
    ) -> RouteCacheKey:
        """
        Factory that builds a key from a RouteRequest and additional dimensions.

        `extra_params` should be a dictionary of arbitrary string->string pairs;
        they are sorted into a deterministic tuple of tuples.
        """
        extra = tuple(sorted((extra_params or {}).items()))
        return RouteCacheKey(
            required_capability=request.required_capability,
            max_price=request.max_price,
            min_reputation=request.min_reputation,
            max_latency=max_latency,
            privacy_level=privacy_level,
            policy_refs=tuple(policy_refs),
            extra_params=extra,
        )


@dataclass(frozen=True)
class CachedEntry:
    """A cache entry holding a route decision and its metadata."""

    decision: RouteDecision
    cached_at: float  # monotonic timestamp (seconds)
    ttl_seconds: float
    tags: tuple[str, ...] = ()

    def is_expired(self, now: float | None = None) -> bool:
        """Return True if the entry has lived past its TTL."""
        if now is None:
            now = time.monotonic()
        return (now - self.cached_at) >= self.ttl_seconds

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the entry to a plain dictionary."""
        return {
            "decision": asdict(self.decision),
            "cached_at": self.cached_at,
            "ttl_seconds": self.ttl_seconds,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CachedEntry:
        """Reconstruct a CachedEntry from a dictionary (best-effort)."""
        decision_data = data["decision"]
        candidate_data = decision_data.get("candidate")
        candidate = None
        if candidate_data:
            from agent_environment_lab.ai_native.mesh_router import RouteCandidate

            candidate = RouteCandidate(**candidate_data)
        decision = RouteDecision(
            accepted=decision_data["accepted"],
            candidate=candidate,
            reason=decision_data["reason"],
            request_id=decision_data["request_id"],
        )
        return cls(
            decision=decision,
            cached_at=float(data["cached_at"]),
            ttl_seconds=float(data["ttl_seconds"]),
            tags=tuple(data.get("tags", [])),
        )


# ---------------------------------------------------------------------------
# In-memory cache
# ---------------------------------------------------------------------------


class RouteCache:
    """
    Thread-safe in-memory cache for route decisions.

    Supports TTL-based expiry and explicit invalidation via tags that the
    caller can associate with an entry (e.g. "peer:<agent_id>", "policy:updated").
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[RouteCacheKey, CachedEntry] = {}

    def store(
        self,
        key: RouteCacheKey,
        decision: RouteDecision,
        ttl_seconds: float = 300.0,
        tags: tuple[str, ...] = (),
    ) -> None:
        """Insert (or overwrite) a cached decision."""
        entry = CachedEntry(
            decision=decision,
            cached_at=time.monotonic(),
            ttl_seconds=ttl_seconds,
            tags=tags,
        )
        with self._lock:
            self._entries[key] = entry

    def get(self, key: RouteCacheKey) -> RouteDecision | None:
        """Return the cached decision, or None if missing/expired."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry.is_expired():
                del self._entries[key]
                return None
            return entry.decision

    def invalidate_by_tags(self, *tags: str) -> int:
        """
        Remove all entries that have *any* of the provided tags.

        Returns the number of removed entries.
        """
        remove_keys: List[RouteCacheKey] = []
        tag_set = frozenset(tags)
        with self._lock:
            for key, entry in self._entries.items():
                if any(t in tag_set for t in entry.tags):
                    remove_keys.append(key)
            for key in remove_keys:
                del self._entries[key]
        return len(remove_keys)

    def invalidate_all(self) -> None:
        """Clear the entire cache."""
        with self._lock:
            self._entries.clear()

    def stats(self) -> Dict[str, int]:
        """Return simple statistics (number of entries)."""
        with self._lock:
            return {"entries": len(self._entries)}


# ---------------------------------------------------------------------------
# Convenience wrapper over MeshRouter
# ---------------------------------------------------------------------------


class CachingMeshRouter:
    """
    Wraps a MeshRouter with a RouteCache to avoid recomputing decisions.

    Extra dimensional parameters (latency, privacy, policy, etc.) can be
    passed via keyword arguments and become part of the cache key.
    Invalidation tags can be supplied to later eject those entries when
    underlying sources change.
    """

    def __init__(
        self,
        router: MeshRouter,
        cache: RouteCache | None = None,
        default_ttl: float = 300.0,
    ) -> None:
        self._router = router
        self._cache = cache or RouteCache()
        self._default_ttl = default_ttl

    def route(
        self,
        request: RouteRequest,
        *,
        max_latency: float | None = None,
        privacy_level: str | None = None,
        policy_refs: tuple[str, ...] = (),
        extra_params: Dict[str, str] | None = None,
        invalidation_tags: tuple[str, ...] = (),
    ) -> RouteDecision:
        """
        Return a route decision, consulting the cache first.

        All extra arguments contribute to the cache key.
        `invalidation_tags` are attached to the cached entry so that
        `cache.invalidate_by_tags(tag)` can eject it later.
        """
        key = RouteCacheKey.from_request(
            request,
            max_latency=max_latency,
            privacy_level=privacy_level,
            policy_refs=policy_refs,
            extra_params=extra_params,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        decision = self._router.route(request)
        self._cache.store(key, decision, ttl_seconds=self._default_ttl, tags=invalidation_tags)
        return decision
