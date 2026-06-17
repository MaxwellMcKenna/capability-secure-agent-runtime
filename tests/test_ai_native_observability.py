"""
Tests for the observability module.

Covers metrics, structured logs, traces, health checks, and event export.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from agent_environment_lab.ai_native.observability import (
    DEFAULT_LOG_BUFFER_SIZE,
    DEFAULT_METRICS_WINDOW_SECONDS,
    DEFAULT_TRACE_BUFFER_SIZE,
    ExportConfig,
    EventExporter,
    HealthCheckResult,
    HealthChecker,
    LogBuffer,
    LogEntry,
    MetricPoint,
    MetricSnapshot,
    MetricsRegistry,
    ObservabilityFacade,
    Span,
    Trace,
    TraceBuffer,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_temp_dir() -> str:
    return tempfile.mkdtemp()


# ---------------------------------------------------------------------------
# MetricsRegistry Tests
# ---------------------------------------------------------------------------


class TestMetricsRegistry:
    def test_record_and_snapshot(self) -> None:
        registry = MetricsRegistry(window_seconds=60.0)
        registry.record("test.metric", 1.0, tags={"env": "test"})
        registry.record("test.metric", 2.0, tags={"env": "test"})
        registry.record("test.metric", 3.0, tags={"env": "test"})
        snap = registry.snapshot("test.metric")
        assert snap is not None
        assert snap.name == "test.metric"
        assert snap.count == 3
        assert snap.sum == 6.0
        assert snap.min == 1.0
        assert snap.max == 3.0
        assert snap.avg == 2.0
        assert snap.last == 3.0
        assert snap.tags == {"env": "test"}

    def test_snapshot_nonexistent(self) -> None:
        registry = MetricsRegistry()
        snap = registry.snapshot("nonexistent")
        assert snap is None

    def test_gauge(self) -> None:
        registry = MetricsRegistry()
        registry.set_gauge("cpu.temp", 75.5, tags={"unit": "celsius"})
        val = registry.get_gauge("cpu.temp")
        assert val == 75.5
        registry.set_gauge("cpu.temp", 80.0)
        val = registry.get_gauge("cpu.temp")
        assert val == 80.0

    def test_gauge_nonexistent(self) -> None:
        registry = MetricsRegistry()
        val = registry.get_gauge("nonexistent")
        assert val is None

    def test_list_metric_names(self) -> None:
        registry = MetricsRegistry()
        registry.record("alpha", 1.0)
        registry.record("beta", 2.0)
        registry.set_gauge("gamma", 3.0)
        names = registry.list_metric_names()
        assert "alpha" in names
        assert "beta" in names
        assert "gamma" in names

    def test_clear(self) -> None:
        registry = MetricsRegistry()
        registry.record("test", 1.0)
        registry.set_gauge("gauge", 2.0)
        registry.clear()
        assert registry.list_metric_names() == []

    def test_prune_old_points(self) -> None:
        registry = MetricsRegistry(window_seconds=0.01)
        registry.record("test", 1.0)
        time.sleep(0.02)
        snap = registry.snapshot("test")
        assert snap is None

    def test_export_json(self) -> None:
        registry = MetricsRegistry()
        registry.record("test", 42.0, tags={"env": "test"})
        registry.set_gauge("gauge", 100.0)
        exported = registry.export_json()
        data = json.loads(exported)
        assert "metrics" in data
        assert "exported_at" in data
        assert len(data["metrics"]) >= 1

    def test_concurrent_access(self) -> None:
        import threading
        registry = MetricsRegistry()
        errors: List[Exception] = []

        def worker() -> None:
            try:
                for i in range(100):
                    registry.record("concurrent", float(i))
                    registry.set_gauge("gauge", float(i))
                    registry.snapshot("concurrent")
                    registry.list_metric_names()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(errors) == 0


# ---------------------------------------------------------------------------
# LogBuffer Tests
# ---------------------------------------------------------------------------


class TestLogBuffer:
    def test_log_and_replay(self) -> None:
        buf = LogBuffer(max_size=100)
        buf.log(LogEntry(level="info", message="hello", module="test"))
        buf.log(LogEntry(level="error", message="world", module="test"))
        entries = buf.replay()
        assert len(entries) == 2
        assert entries[0].message == "hello"
        assert entries[1].message == "world"

    def test_replay_filter_level(self) -> None:
        buf = LogBuffer(max_size=100)
        buf.log(LogEntry(level="info", message="a"))
        buf.log(LogEntry(level="error", message="b"))
        buf.log(LogEntry(level="info", message="c"))
        entries = buf.replay(level="info")
        assert len(entries) == 2
        assert all(e.level == "info" for e in entries)

    def test_replay_filter_module(self) -> None:
        buf = LogBuffer(max_size=100)
        buf.log(LogEntry(level="info", message="a", module="mod1"))
        buf.log(LogEntry(level="info", message="b", module="mod2"))
        entries = buf.replay(module="mod1")
        assert len(entries) == 1
        assert entries[0].module == "mod1"

    def test_buffer_full_drops_oldest(self) -> None:
        buf = LogBuffer(max_size=3)
        buf.log(LogEntry(level="info", message="1"))
        buf.log(LogEntry(level="info", message="2"))
        buf.log(LogEntry(level="info", message="3"))
        buf.log(LogEntry(level="info", message="4"))
        entries = buf.replay()
        assert len(entries) == 3
        assert entries[0].message == "2"
        assert entries[-1].message == "4"

    def test_clear(self) -> None:
        buf = LogBuffer(max_size=100)
        buf.log(LogEntry(level="info", message="test"))
        buf.clear()
        assert buf.replay() == []

    def test_export_json(self) -> None:
        buf = LogBuffer(max_size=100)
        buf.log(LogEntry(level="info", message="test"))
        exported = buf.export_json()
        data = json.loads(exported)
        assert "logs" in data
        assert len(data["logs"]) == 1
        assert data["logs"][0]["message"] == "test"

    def test_file_persistence(self) -> None:
        tmpdir = _make_temp_dir()
        file_path = os.path.join(tmpdir, "logs.jsonl")
        buf = LogBuffer(max_size=100, file_path=file_path)
        buf.log(LogEntry(level="info", message="persist test"))
        assert os.path.exists(file_path)
        with open(file_path, "r") as f:
            line = f.readline().strip()
            data = json.loads(line)
            assert data["message"] == "persist test"

    def test_concurrent_access(self) -> None:
        import threading
        buf = LogBuffer(max_size=1000)
        errors: List[Exception] = []

        def worker() -> None:
            try:
                for i in range(100):
                    buf.log(LogEntry(level="info", message=str(i)))
                    buf.replay()
                    buf.replay(level="info")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(errors) == 0


# ---------------------------------------------------------------------------
# TraceBuffer Tests
# ---------------------------------------------------------------------------


class TestTraceBuffer:
    def test_start_and_end_trace(self) -> None:
        buf = TraceBuffer(max_size=100)
        tid = buf.start_trace()
        assert tid is not None
        trace = buf.get_trace(tid)
        assert trace is not None
        assert trace.trace_id == tid
        assert len(trace.spans) == 1
        # End trace
        assert buf.end_trace(tid) is True
        trace = buf.get_trace(tid)
        assert trace is not None
        assert trace.completed_at is not None

    def test_start_and_end_span(self) -> None:
        buf = TraceBuffer(max_size=100)
        tid = buf.start_trace()
        span_id = buf.start_span(tid, "child_op", tags={"key": "val"})
        assert span_id is not None
        assert buf.end_span(tid, span_id, status="ok") is True
        trace = buf.get_trace(tid)
        assert trace is not None
        span = trace.spans[span_id]
        assert span.end_time is not None
        assert span.status == "ok"
        assert span.tags == {"key": "val"}

    def test_span_invalid_trace(self) -> None:
        buf = TraceBuffer(max_size=100)
        span_id = buf.start_span("nonexistent", "op")
        assert span_id is None

    def test_end_span_invalid(self) -> None:
        buf = TraceBuffer(max_size=100)
        assert buf.end_span("nonexistent", "span") is False
        tid = buf.start_trace()
        assert buf.end_span(tid, "nonexistent") is False

    def test_end_trace_invalid(self) -> None:
        buf = TraceBuffer(max_size=100)
        assert buf.end_trace("nonexistent") is False

    def test_list_trace_ids(self) -> None:
        buf = TraceBuffer(max_size=100)
        tid1 = buf.start_trace()
        tid2 = buf.start_trace()
        ids = buf.list_trace_ids()
        assert tid1 in ids
        assert tid2 in ids

    def test_clear(self) -> None:
        buf = TraceBuffer(max_size=100)
        buf.start_trace()
        buf.clear()
        assert buf.list_trace_ids() == []

    def test_buffer_full_drops_oldest(self) -> None:
        buf = TraceBuffer(max_size=2)
        tid1 = buf.start_trace()
        time.sleep(0.001)
        tid2 = buf.start_trace()
        time.sleep(0.001)
        tid3 = buf.start_trace()
        ids = buf.list_trace_ids()
        assert tid1 not in ids
        assert tid2 in ids
        assert tid3 in ids

    def test_export_json(self) -> None:
        buf = TraceBuffer(max_size=100)
        tid = buf.start_trace()
        buf.start_span(tid, "op")
        buf.end_trace(tid)
        exported = buf.export_json()
        data = json.loads(exported)
        assert "traces" in data
        assert tid in data["traces"]

    def test_concurrent_access(self) -> None:
        import threading
        buf = TraceBuffer(max_size=1000)
        errors: List[Exception] = []

        def worker() -> None:
            try:
                for i in range(50):
                    tid = buf.start_trace()
                    sid = buf.start_span(tid, "op")
                    if sid:
                        buf.end_span(tid, sid)
                    buf.end_trace(tid)
                    buf.list_trace_ids()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(errors) == 0


# ---------------------------------------------------------------------------
# HealthChecker Tests
# ---------------------------------------------------------------------------


class TestHealthChecker:
    def test_register_and_run(self) -> None:
        checker = HealthChecker()

        def check_ok() -> HealthCheckResult:
            return HealthCheckResult(name="test_ok", healthy=True, message="all good")

        def check_fail() -> HealthCheckResult:
            return HealthCheckResult(name="test_fail", healthy=False, message="broken")

        checker.register("ok", check_ok)
        checker.register("fail", check_fail)
        results = checker.run_all()
        assert len(results) == 2
        result_map = {r.name: r for r in results}
        assert result_map["ok"].healthy is True
        assert result_map["fail"].healthy is False

    def test_is_healthy(self) -> None:
        checker = HealthChecker()

        def check_ok() -> HealthCheckResult:
            return HealthCheckResult(name="ok", healthy=True)

        checker.register("ok", check_ok)
        assert checker.is_healthy() is True

        def check_fail() -> HealthCheckResult:
            return HealthCheckResult(name="fail", healthy=False)

        checker.register("fail", check_fail)
        assert checker.is_healthy() is False

    def test_unregister(self) -> None:
        checker = HealthChecker()

        def check_ok() -> HealthCheckResult:
            return HealthCheckResult(name="ok", healthy=True)

        checker.register("ok", check_ok)
        checker.unregister("ok")
        assert checker.run_all() == []

    def test_exception_handling(self) -> None:
        checker = HealthChecker()

        def broken() -> HealthCheckResult:
            raise RuntimeError("boom")

        checker.register("broken", broken)
        results = checker.run_all()
        assert len(results) == 1
        assert results[0].healthy is False
        assert "Exception" in results[0].message

    def test_export_json(self) -> None:
        checker = HealthChecker()

        def check_ok() -> HealthCheckResult:
            return HealthCheckResult(name="ok", healthy=True)

        checker.register("ok", check_ok)
        exported = checker.export_json()
        data = json.loads(exported)
        assert "health_checks" in data
        assert len(data["health_checks"]) == 1
        assert data["health_checks"][0]["healthy"] is True

    def test_concurrent_access(self) -> None:
        import threading
        checker = HealthChecker()
        errors: List[Exception] = []

        def check_ok() -> HealthCheckResult:
            return HealthCheckResult(name="ok", healthy=True)

        def worker() -> None:
            try:
                for i in range(50):
                    checker.register(f"check_{i}", check_ok)
                    checker.run_all()
                    checker.is_healthy()
                    checker.unregister(f"check_{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(errors) == 0


# ---------------------------------------------------------------------------
# EventExporter Tests
# ---------------------------------------------------------------------------


class TestEventExporter:
    def test_export_json(self) -> None:
        tmpdir = _make_temp_dir()
        exporter = EventExporter(export_dir=tmpdir)
        events = [{"id": "1", "value": 42}, {"id": "2", "value": 99}]
        path = exporter.export_events(events, "test_export.json", config=ExportConfig(format="json"))
        assert os.path.exists(path)
        with open(path, "r") as f:
            data = json.load(f)
        assert len(data) == 2
        assert data[0]["id"] == "1"

    def test_export_jsonl(self) -> None:
        tmpdir = _make_temp_dir()
        exporter = EventExporter(export_dir=tmpdir)
        events = [{"id": "1"}, {"id": "2"}]
        path = exporter.export_events(events, "test_export.jsonl", config=ExportConfig(format="jsonl"))
        assert os.path.exists(path)
        with open(path, "r") as f:
            lines = f.readlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["id"] == "1"

    def test_export_max_events(self) -> None:
        tmpdir = _make_temp_dir()
        exporter = EventExporter(export_dir=tmpdir)
        events = [{"id": str(i)} for i in range(100)]
        config = ExportConfig(format="json", max_events=10)
        path = exporter.export_events(events, "truncated.json", config=config)
        with open(path, "r") as f:
            data = json.load(f)
        assert len(data) == 10

    def test_list_exports(self) -> None:
        tmpdir = _make_temp_dir()
        exporter = EventExporter(export_dir=tmpdir)
        exporter.export_events([], "a.json")
        exporter.export_events([], "b.json")
        exports = exporter.list_exports()
        assert len(exports) == 2
        assert any("a.json" in e for e in exports)
        assert any("b.json" in e for e in exports)

    def test_export_dataclass_events(self) -> None:
        from dataclasses import dataclass

        @dataclass
        class DummyEvent:
            event_id: str
            value: int

        tmpdir = _make_temp_dir()
        exporter = EventExporter(export_dir=tmpdir)
        events = [DummyEvent(event_id="1", value=42)]
        path = exporter.export_events(events, "dataclass.json")
        with open(path, "r") as f:
            data = json.load(f)
        assert len(data) == 1
        assert data[0]["event_id"] == "1"
        assert data[0]["value"] == 42


# ---------------------------------------------------------------------------
# ObservabilityFacade Tests
# ---------------------------------------------------------------------------


class TestObservabilityFacade:
    def test_metrics(self) -> None:
        obs = ObservabilityFacade()
        obs.record_metric("test.metric", 1.0, tags={"env": "test"})
        obs.set_gauge("test.gauge", 100.0)
        snap = obs.metrics.snapshot("test.metric")
        assert snap is not None
        assert snap.count == 1
        assert obs.metrics.get_gauge("test.gauge") == 100.0

    def test_logs(self) -> None:
        obs = ObservabilityFacade()
        obs.log("info", "hello", module="test", intent_id="intent-1", actor_id="actor-1")
        entries = obs.logs.replay()
        assert len(entries) == 1
        assert entries[0].level == "info"
        assert entries[0].message == "hello"
        assert entries[0].intent_id == "intent-1"
        assert entries[0].actor_id == "actor-1"

    def test_traces(self) -> None:
        obs = ObservabilityFacade()
        tid = obs.start_trace()
        sid = obs.start_span(tid, "op", tags={"key": "val"})
        assert sid is not None
        assert obs.end_span(tid, sid) is True
        assert obs.end_trace(tid) is True
        trace = obs.traces.get_trace(tid)
        assert trace is not None
        assert trace.completed_at is not None

    def test_health_checks(self) -> None:
        obs = ObservabilityFacade()

        def check_ok() -> HealthCheckResult:
            return HealthCheckResult(name="ok", healthy=True)

        obs.register_health_check("ok", check_ok)
        assert obs.is_healthy() is True

        def check_fail() -> HealthCheckResult:
            return HealthCheckResult(name="fail", healthy=False)

        obs.register_health_check("fail", check_fail)
        assert obs.is_healthy() is False

    def test_export_events(self) -> None:
        obs = ObservabilityFacade()
        events = [{"id": "1"}]
        path = obs.export_events(events, "test.json")
        assert os.path.exists(path)

    def test_export_all_json(self) -> None:
        obs = ObservabilityFacade()
        obs.record_metric("test", 1.0)
        obs.log("info", "test")
        tid = obs.start_trace()
        obs.end_trace(tid)
        exported = obs.export_all_json()
        assert "metrics" in exported
        assert "logs" in exported
        assert "traces" in exported
        assert "health" in exported
        # Verify each is valid JSON
        for key in ("metrics", "logs", "traces", "health"):
            data = json.loads(exported[key])
            assert key in data or "health_checks" in data

    def test_clear_all(self) -> None:
        obs = ObservabilityFacade()
        obs.record_metric("test", 1.0)
        obs.log("info", "test")
        tid = obs.start_trace()
        obs.end_trace(tid)
        obs.clear_all()
        assert obs.metrics.list_metric_names() == []
        assert obs.logs.replay() == []
        assert obs.traces.list_trace_ids() == []

    def test_concurrent_access(self) -> None:
        import threading
        obs = ObservabilityFacade()
        errors: List[Exception] = []

        def worker() -> None:
            try:
                for i in range(50):
                    obs.record_metric("test", float(i))
                    obs.set_gauge("gauge", float(i))
                    obs.log("info", str(i))
                    tid = obs.start_trace()
                    sid = obs.start_span(tid, "op")
                    if sid:
                        obs.end_span(tid, sid)
                    obs.end_trace(tid)
                    obs.is_healthy()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(errors) == 0


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_metrics_empty_snapshot(self) -> None:
        registry = MetricsRegistry()
        assert registry.snapshot("nonexistent") is None

    def test_log_buffer_empty_replay(self) -> None:
        buf = LogBuffer()
        assert buf.replay() == []

    def test_trace_buffer_empty_list(self) -> None:
        buf = TraceBuffer()
        assert buf.list_trace_ids() == []

    def test_health_checker_no_checks(self) -> None:
        checker = HealthChecker()
        assert checker.run_all() == []
        assert checker.is_healthy() is True

    def test_event_exporter_empty_events(self) -> None:
        tmpdir = _make_temp_dir()
        exporter = EventExporter(export_dir=tmpdir)
        path = exporter.export_events([], "empty.json")
        with open(path, "r") as f:
            data = json.load(f)
        assert data == []

    def test_observability_facade_defaults(self) -> None:
        obs = ObservabilityFacade()
        assert obs.metrics._window_seconds == DEFAULT_METRICS_WINDOW_SECONDS
        assert obs.logs._max_size == DEFAULT_LOG_BUFFER_SIZE
        assert obs.traces._max_size == DEFAULT_TRACE_BUFFER_SIZE

    def test_metric_with_empty_tags(self) -> None:
        registry = MetricsRegistry()
        registry.record("test", 1.0, tags={})
        snap = registry.snapshot("test")
        assert snap is not None
        assert snap.tags == {}

    def test_log_entry_with_full_metadata(self) -> None:
        entry = LogEntry(
            level="warn",
            message="test",
            module="mod",
            intent_id="int-1",
            actor_id="act-1",
            correlation_id="corr-1",
            metadata={"key": "val"},
        )
        assert entry.level == "warn"
        assert entry.correlation_id == "corr-1"
        assert entry.metadata == {"key": "val"}

    def test_trace_with_multiple_spans(self) -> None:
        buf = TraceBuffer()
        tid = buf.start_trace()
        s1 = buf.start_span(tid, "op1")
        s2 = buf.start_span(tid, "op2", parent_span_id=s1)
        s3 = buf.start_span(tid, "op3", parent_span_id=s1)
        assert s1 is not None
        assert s2 is not None
        assert s3 is not None
        buf.end_span(tid, s2)
        buf.end_span(tid, s3)
        buf.end_span(tid, s1)
        buf.end_trace(tid)
        trace = buf.get_trace(tid)
        assert trace is not None
        assert len(trace.spans) == 4  # root + 3 children

    def test_health_check_result_defaults(self) -> None:
        result = HealthCheckResult(name="test", healthy=True)
        assert result.message == ""
        assert result.timestamp is not None

    def test_export_config_defaults(self) -> None:
        config = ExportConfig()
        assert config.format == "json"
        assert config.include_metadata is True
        assert config.max_events == 10000
