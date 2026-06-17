"""Tests for route cache and invalidation module."""

from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from agent_environment_lab.ai_native.mesh_router import (
    MeshRouter,
    RouteCandidate,
    RouteDecision,
    RouteRequest,
)
from agent_environment_lab.ai_native.route_cache_and_invalidation import (
    CachedEntry,
    CachingMeshRouter,
    RouteCache,
    RouteCacheKey,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_candidate(agent_id: str = "agent-1", **kwargs) -> RouteCandidate:
    defaults = {
        "agent_id": agent_id,
        "display_name": f"Display {agent_id}",
        "endpoint": f"local://{agent_id}",
        "capability": "test.cap",
        "reputation_score": 0.8,
        "listing_price": 1.0,
        "reachable": True,
        "rank_score": 7.0,
        "explanation": "test",
    }
    defaults.update(kwargs)
    return RouteCandidate(**defaults)


def _make_decision(accepted: bool = True, request_id: str = "req-1", **kwargs) -> RouteDecision:
    candidate = _make_candidate() if accepted else None
    return RouteDecision(
        accepted=accepted,
        candidate=candidate,
        reason="ok" if accepted else "denied",
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# RouteCache tests
# ---------------------------------------------------------------------------


class RouteCacheTest(unittest.TestCase):
    def setUp(self):
        self.cache = RouteCache()
        self.key1 = RouteCacheKey("cap-a", 100.0, 0.5)
        self.key2 = RouteCacheKey("cap-a", 100.0, 0.5, max_latency=1.0)

    def test_store_and_retrieve(self):
        decision = _make_decision()
        self.cache.store(self.key1, decision)
        self.assertIs(self.cache.get(self.key1), decision)

    def test_miss_unknown_key(self):
        self.assertIsNone(self.cache.get(self.key1))

    def test_miss_different_key(self):
        self.cache.store(self.key1, _make_decision(request_id="A"))
        self.assertIsNone(self.cache.get(self.key2))

    def test_expiry(self):
        now = 100.0
        with mock.patch("time.monotonic", return_value=now):
            self.cache.store(self.key1, _make_decision(), ttl_seconds=10.0)
        # Not yet expired
        with mock.patch("time.monotonic", return_value=now + 9.9):
            self.assertIsNotNone(self.cache.get(self.key1))
        # Exactly at TTL boundary -> expired
        with mock.patch("time.monotonic", return_value=now + 10.0):
            self.assertIsNone(self.cache.get(self.key1))
        # After expiry
        with mock.patch("time.monotonic", return_value=now + 20.0):
            self.assertIsNone(self.cache.get(self.key1))

    def test_invalidate_by_tags(self):
        self.cache.store(self.key1, _make_decision(request_id="req-a"), tags=("peer:1", "policy:x"))
        self.cache.store(self.key2, _make_decision(request_id="req-b"), tags=("peer:2",))
        self.assertEqual(self.cache.stats()["entries"], 2)

        removed = self.cache.invalidate_by_tags("peer:1")
        self.assertEqual(removed, 1)
        self.assertIsNone(self.cache.get(self.key1))
        self.assertIsNotNone(self.cache.get(self.key2))

    def test_invalidate_all(self):
        self.cache.store(self.key1, _make_decision())
        self.cache.store(self.key2, _make_decision())
        self.cache.invalidate_all()
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_serialization_roundtrip(self):
        decision = _make_decision(request_id="req-42")
        entry = CachedEntry(
            decision=decision,
            cached_at=12345.67,
            ttl_seconds=300.0,
            tags=("tag-a", "tag-b"),
        )
        data = entry.to_dict()
        recreated = CachedEntry.from_dict(data)
        self.assertEqual(recreated.decision.accepted, decision.accepted)
        self.assertEqual(recreated.decision.reason, decision.reason)
        self.assertEqual(recreated.cached_at, entry.cached_at)
        self.assertEqual(recreated.ttl_seconds, entry.ttl_seconds)
        self.assertEqual(recreated.tags, entry.tags)
        # Non-accepted decision (denial) roundtrip
        denial = _make_decision(accepted=False, request_id="req-denied")
        entry2 = CachedEntry(decision=denial, cached_at=0.0, ttl_seconds=60.0)
        recreated2 = CachedEntry.from_dict(entry2.to_dict())
        self.assertFalse(recreated2.decision.accepted)
        self.assertIsNone(recreated2.decision.candidate)


# ---------------------------------------------------------------------------
# CachingMeshRouter tests
# ---------------------------------------------------------------------------


class FakeRouter:
    """Simple test double that returns a decision based on a fixed mapping."""

    def __init__(self):
        self.calls: list[RouteRequest] = []
        self._results: dict[tuple, RouteDecision] = {}

    def set_result(self, key: RouteCacheKey, decision: RouteDecision):
        self._results[key] = decision

    def route(self, request: RouteRequest) -> RouteDecision:
        self.calls.append(request)
        # We'll just return a default decision; the actual mapping isn't used heavily.
        return _make_decision(request_id=request.request_id)


class CachingMeshRouterTest(unittest.TestCase):
    def setUp(self):
        self._fake = FakeRouter()
        self._router = CachingMeshRouter(
            self._fake,
            cache=RouteCache(),
            default_ttl=5.0,
        )
        # Pre-populate a result for key matching a request
        self.req = RouteRequest(required_capability="cap-1", max_price=10.0, min_reputation=0.2)
        self.key = RouteCacheKey.from_request(self.req)
        self.default_decision = _make_decision(request_id=self.req.request_id)
        self._fake.set_result(self.key, self.default_decision)

    def test_cache_hit(self):
        # first call goes through
        result1 = self._router.route(self.req)
        self.assertEqual(len(self._fake.calls), 1)
        # second call returns cached
        result2 = self._router.route(self.req)
        self.assertEqual(len(self._fake.calls), 1)
        self.assertEqual(result1.accepted, result2.accepted)

    def test_cache_miss_different_params(self):
        self._router.route(self.req)  # cache
        changed_req = RouteRequest(required_capability="cap-1", max_price=9.0, min_reputation=0.2)
        self._router.route(changed_req)
        self.assertEqual(len(self._fake.calls), 2)  # new call because key differs

    def test_cache_miss_extra_dimensions(self):
        self._router.route(self.req)  # cached without extra
        self._router.route(self.req, max_latency=0.5)  # extra dimension
        self.assertEqual(len(self._fake.calls), 2)

    def test_invalidation_tags_remove_entry(self):
        self._router.route(self.req, invalidation_tags=("peer:1",))
        self.assertEqual(self._router._cache.stats()["entries"], 1)
        self._router._cache.invalidate_by_tags("peer:1")
        self.assertEqual(self._router._cache.stats()["entries"], 0)
        # Next call should re-route
        self._router.route(self.req)
        self.assertEqual(len(self._fake.calls), 2)

    def test_denial_is_cached(self):
        denial = _make_decision(accepted=False, request_id="denied-req")
        # override the router's behavior for this specific test
        def deny_route(request: RouteRequest) -> RouteDecision:
            self._fake.calls.append(request)
            return denial

        self._fake.route = deny_route  # replace method
        result1 = self._router.route(self.req)
        self.assertFalse(result1.accepted)
        self.assertEqual(len(self._fake.calls), 1)
        result2 = self._router.route(self.req)
        self.assertEqual(len(self._fake.calls), 1)  # cached
        self.assertFalse(result2.accepted)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class EdgeCaseTest(unittest.TestCase):
    def test_inf_max_price_does_not_break_key(self):
        key = RouteCacheKey("cap", float("inf"), 0.0)
        key2 = RouteCacheKey("cap", float("inf"), 0.0)
        self.assertEqual(key, key2)

    def test_none_values_in_key(self):
        key1 = RouteCacheKey("cap", 10.0, 0.0, max_latency=None, privacy_level=None)
        key2 = RouteCacheKey("cap", 10.0, 0.0)
        self.assertEqual(key1, key2)

    def test_different_extra_params_order_yields_same_key(self):
        from_dict = RouteCacheKey.from_request(
            RouteRequest("cap", max_price=1.0, min_reputation=0.0),
            extra_params={"b": "1", "a": "2"},
        )
        from_dict_reversed = RouteCacheKey.from_request(
            RouteRequest("cap", max_price=1.0, min_reputation=0.0),
            extra_params={"a": "2", "b": "1"},
        )
        self.assertEqual(from_dict, from_dict_reversed)

    def test_thread_safety(self):
        cache = RouteCache()
        key = RouteCacheKey("x", 1.0, 0.0)
        cache.store(key, _make_decision(request_id="t"), tags=("t1",))

        errors = []

        def worker():
            try:
                for _ in range(100):
                    cache.get(key)
                    cache.invalidate_by_tags("t1")
                    cache.store(key, _make_decision(request_id="t"), tags=("t1",))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertFalse(errors, f"Thread-safety errors: {errors}")


if __name__ == "__main__":
    unittest.main()
