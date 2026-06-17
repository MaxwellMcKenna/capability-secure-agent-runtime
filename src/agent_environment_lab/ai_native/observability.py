"""
Observability module for the AI-native substrate.

Provides metrics, structured logs, traces, health checks, and event export
for production deployment and operations.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_METRICS_WINDOW_SECONDS = 60.0
DEFAULT_LOG_BUFFER_SIZE = 1000
DEFAULT_TRACE_BUFFER_SIZE = 500

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ObservabilityError(Exception):
    """Base exception for observability errors."""
    pass


class MetricError(ObservabilityError):
    """Raised on metric-related errors."""
    pass


class LogError(ObservabilityError):
    """Raised on log-related errors."""
    pass


class TraceError(ObservabilityError):
    """Raised on trace-related errors."""
    pass


class HealthCheckError(ObservabilityError):
    """Raised when a health check fails."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _now_epoch() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass
class MetricPoint:
    """A single metric data point."""
    name: str
    value: float
    tags: Dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=_now_epoch)


@dataclass
class MetricSnapshot:
    """A snapshot of metric values over a window."""
    name: str
    count: int
    sum: float
    min: float
    max: float
    avg: float
    last: float
    tags: Dict[str, str] = field(default_factory=dict)
    window_start: float = 0.0
    window_end: float = 0.0


class MetricsRegistry:
    """Thread-safe in-memory metrics registry with sliding windows.

    Supports counters, gauges, and histograms (via recorded points).
    """

    def __init__(self, window_seconds: float = DEFAULT_METRICS_WINDOW_SECONDS) -> None:
        self._window_seconds = window_seconds
        self._lock = threading.Lock()
        # points: list of MetricPoint
        self._points: List[MetricPoint] = []
        # gauges: name -> (value, tags)
        self._gauges: Dict[str, Tuple[float, Dict[str, str]]] = {}

    def record(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a metric point (counter/histogram)."""
        point = MetricPoint(name=name, value=value, tags=tags or {})
        with self._lock:
            self._points.append(point)
            self._prune()

    def set_gauge(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Set a gauge value (last value wins)."""
        with self._lock:
            self._gauges[name] = (value, tags or {})

    def get_gauge(self, name: str) -> Optional[float]:
        """Get the current gauge value, or None if not set."""
        with self._lock:
            entry = self._gauges.get(name)
            if entry is None:
                return None
            return entry[0]

    def snapshot(self, name: str) -> Optional[MetricSnapshot]:
        """Return a snapshot of metric points within the window."""
        now = _now_epoch()
        window_start = now - self._window_seconds
        with self._lock:
            points = [p for p in self._points if p.name == name and p.timestamp >= window_start]
            if not points:
                return None
            values = [p.value for p in points]
            tags = points[-1].tags if points else {}
            return MetricSnapshot(
                name=name,
                count=len(values),
                sum=sum(values),
                min=min(values),
                max=max(values),
                avg=sum(values) / len(values),
                last=values[-1],
                tags=tags,
                window_start=window_start,
                window_end=now,
            )

    def list_metric_names(self) -> List[str]:
        """Return all metric names with recorded points or gauges."""
        with self._lock:
            names: set[str] = set()
            for p in self._points:
                names.add(p.name)
            names.update(self._gauges.keys())
            return sorted(names)

    def clear(self) -> None:
        """Clear all metrics."""
        with self._lock:
            self._points.clear()
            self._gauges.clear()

    def _prune(self) -> None:
        """Remove points outside the window."""
        cutoff = _now_epoch() - self._window_seconds
        self._points = [p for p in self._points if p.timestamp >= cutoff]

    def export_json(self) -> str:
        """Export all metrics as a JSON string."""
        names = self.list_metric_names()
        snapshots: List[Dict[str, Any]] = []
        for name in names:
            snap = self.snapshot(name)
            if snap is not None:
                snapshots.append(asdict(snap))
            gauge_val = self.get_gauge(name)
            if gauge_val is not None:
                snapshots.append({
                    "name": name,
                    "gauge": gauge_val,
                    "tags": dict(self._gauges.get(name, ({},))[1]),
                })
        return json.dumps({"metrics": snapshots, "exported_at": _now_iso()}, sort_keys=True)


# ---------------------------------------------------------------------------
# Structured Logs
# ---------------------------------------------------------------------------


@dataclass
class LogEntry:
    """A single structured log entry."""
    level: str
    message: str
    module: str = ""
    intent_id: str = ""
    actor_id: str = ""
    correlation_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=_now_iso)
    log_id: str = field(default_factory=_generate_id)


class LogBuffer:
    """Thread-safe in-memory log buffer with optional file persistence."""

    def __init__(self, max_size: int = DEFAULT_LOG_BUFFER_SIZE, file_path: Optional[str] = None) -> None:
        self._max_size = max_size
        self._lock = threading.Lock()
        self._entries: List[LogEntry] = []
        self._file_path: Optional[str] = file_path
        if file_path is not None:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)

    def log(self, entry: LogEntry) -> None:
        """Append a log entry. If buffer is full, oldest entry is dropped."""
        with self._lock:
            if len(self._entries) >= self._max_size:
                self._entries.pop(0)
            self._entries.append(entry)
        if self._file_path is not None:
            self._append_to_file(entry)

    def _append_to_file(self, entry: LogEntry) -> None:
        try:
            line = json.dumps(asdict(entry), sort_keys=True) + "\n"
            with open(self._file_path, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError:
            pass  # fail silently for file I/O errors

    def replay(self, level: Optional[str] = None, module: Optional[str] = None) -> List[LogEntry]:
        """Return log entries, optionally filtered by level and/or module."""
        with self._lock:
            entries = list(self._entries)
        if level is not None:
            entries = [e for e in entries if e.level == level]
        if module is not None:
            entries = [e for e in entries if e.module == module]
        return entries

    def clear(self) -> None:
        """Clear all in-memory log entries."""
        with self._lock:
            self._entries.clear()

    def export_json(self) -> str:
        """Export all log entries as a JSON array string."""
        with self._lock:
            entries = [asdict(e) for e in self._entries]
        return json.dumps({"logs": entries, "exported_at": _now_iso()}, sort_keys=True)


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------


@dataclass
class Span:
    """A single span in a trace."""
    span_id: str
    trace_id: str
    parent_span_id: Optional[str]
    operation_name: str
    start_time: float
    end_time: Optional[float] = None
    status: str = "ok"
    tags: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    """A complete trace consisting of one or more spans."""
    trace_id: str
    root_span_id: str
    spans: Dict[str, Span] = field(default_factory=dict)
    started_at: float = field(default_factory=_now_epoch)
    completed_at: Optional[float] = None


class TraceBuffer:
    """Thread-safe in-memory trace buffer."""

    def __init__(self, max_size: int = DEFAULT_TRACE_BUFFER_SIZE) -> None:
        self._max_size = max_size
        self._lock = threading.Lock()
        self._traces: Dict[str, Trace] = {}

    def start_trace(self, trace_id: Optional[str] = None) -> str:
        """Start a new trace and return its trace_id."""
        tid = trace_id or _generate_id()
        span_id = _generate_id()
        span = Span(
            span_id=span_id,
            trace_id=tid,
            parent_span_id=None,
            operation_name="root",
            start_time=_now_epoch(),
        )
        trace = Trace(trace_id=tid, root_span_id=span_id, spans={span_id: span})
        with self._lock:
            if len(self._traces) >= self._max_size:
                # Remove oldest trace
                oldest_key = min(self._traces.keys(), key=lambda k: self._traces[k].started_at)
                del self._traces[oldest_key]
            self._traces[tid] = trace
        return tid

    def start_span(
        self,
        trace_id: str,
        operation_name: str,
        parent_span_id: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Optional[str]:
        """Start a new span in an existing trace. Returns span_id or None if trace not found."""
        span_id = _generate_id()
        span = Span(
            span_id=span_id,
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            operation_name=operation_name,
            start_time=_now_epoch(),
            tags=tags or {},
        )
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return None
            trace.spans[span_id] = span
        return span_id

    def end_span(self, trace_id: str, span_id: str, status: str = "ok") -> bool:
        """End a span. Returns True if successful, False if trace or span not found."""
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return False
            span = trace.spans.get(span_id)
            if span is None:
                return False
            span.end_time = _now_epoch()
            span.status = status
        return True

    def end_trace(self, trace_id: str) -> bool:
        """End a trace (complete all open spans). Returns True if trace found."""
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return False
            now = _now_epoch()
            for span in trace.spans.values():
                if span.end_time is None:
                    span.end_time = now
            trace.completed_at = now
        return True

    def get_trace(self, trace_id: str) -> Optional[Trace]:
        """Retrieve a trace by trace_id."""
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return None
            return trace

    def list_trace_ids(self) -> List[str]:
        """Return all trace IDs."""
        with self._lock:
            return list(self._traces.keys())

    def clear(self) -> None:
        """Clear all traces."""
        with self._lock:
            self._traces.clear()

    def export_json(self) -> str:
        """Export all traces as a JSON string."""
        with self._lock:
            traces_dict: Dict[str, Any] = {}
            for tid, trace in self._traces.items():
                spans_list = []
                for span in trace.spans.values():
                    spans_list.append(asdict(span))
                traces_dict[tid] = {
                    "trace_id": trace.trace_id,
                    "root_span_id": trace.root_span_id,
                    "spans": spans_list,
                    "started_at": trace.started_at,
                    "completed_at": trace.completed_at,
                }
        return json.dumps({"traces": traces_dict, "exported_at": _now_iso()}, sort_keys=True)


# ---------------------------------------------------------------------------
# Health Checks
# ---------------------------------------------------------------------------


@dataclass
class HealthCheckResult:
    """Result of a single health check."""
    name: str
    healthy: bool
    message: str = ""
    timestamp: str = field(default_factory=_now_iso)


HealthCheckFunc = Callable[[], HealthCheckResult]


class HealthChecker:
    """Registry and runner for health checks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._checks: Dict[str, HealthCheckFunc] = {}

    def register(self, name: str, check_func: HealthCheckFunc) -> None:
        """Register a health check function."""
        with self._lock:
            self._checks[name] = check_func

    def unregister(self, name: str) -> None:
        """Unregister a health check."""
        with self._lock:
            self._checks.pop(name, None)

    def run_all(self) -> List[HealthCheckResult]:
        """Run all registered health checks and return results."""
        with self._lock:
            names = list(self._checks.keys())
        results: List[HealthCheckResult] = []
        for name in names:
            func = self._checks.get(name)
            if func is None:
                continue
            try:
                result = func()
            except Exception as e:
                result = HealthCheckResult(
                    name=name,
                    healthy=False,
                    message=f"Exception: {e}",
                )
            results.append(result)
        return results

    def is_healthy(self) -> bool:
        """Return True if all registered health checks pass."""
        results = self.run_all()
        return all(r.healthy for r in results)

    def export_json(self) -> str:
        """Export health check results as a JSON string."""
        results = self.run_all()
        data = [asdict(r) for r in results]
        return json.dumps({"health_checks": data, "exported_at": _now_iso()}, sort_keys=True)


# ---------------------------------------------------------------------------
# Event Export
# ---------------------------------------------------------------------------


@dataclass
class ExportConfig:
    """Configuration for event export."""
    format: str = "json"  # "json" or "jsonl"
    include_metadata: bool = True
    max_events: int = 10000


class EventExporter:
    """Export events from a causal ledger or log buffer to files."""

    def __init__(self, export_dir: str) -> None:
        self._export_dir = Path(export_dir)
        self._export_dir.mkdir(parents=True, exist_ok=True)

    def export_events(
        self,
        events: List[Any],
        filename: str,
        config: Optional[ExportConfig] = None,
    ) -> str:
        """Export events to a file. Returns the file path."""
        if config is None:
            config = ExportConfig()
        truncated = events[:config.max_events]
        file_path = self._export_dir / filename
        if config.format == "jsonl":
            with open(file_path, "w", encoding="utf-8") as f:
                for event in truncated:
                    if hasattr(event, "__dataclass_fields__"):
                        f.write(json.dumps(asdict(event), sort_keys=True) + "\n")
                    elif isinstance(event, dict):
                        f.write(json.dumps(event, sort_keys=True) + "\n")
                    else:
                        f.write(json.dumps(event, sort_keys=True) + "\n")
        else:
            data: List[Any] = []
            for event in truncated:
                if hasattr(event, "__dataclass_fields__"):
                    data.append(asdict(event))
                elif isinstance(event, dict):
                    data.append(event)
                else:
                    data.append(event)
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, sort_keys=True, indent=2)
        return str(file_path)

    def list_exports(self) -> List[str]:
        """List all export files in the export directory."""
        return sorted(str(p) for p in self._export_dir.iterdir() if p.is_file())


# ---------------------------------------------------------------------------
# Composite Observability Facade
# ---------------------------------------------------------------------------


class ObservabilityFacade:
    """Composite facade for all observability capabilities.

    Provides a single entry point for metrics, logs, traces, health checks,
    and event export.
    """

    def __init__(
        self,
        metrics_window_seconds: float = DEFAULT_METRICS_WINDOW_SECONDS,
        log_buffer_size: int = DEFAULT_LOG_BUFFER_SIZE,
        log_file_path: Optional[str] = None,
        trace_buffer_size: int = DEFAULT_TRACE_BUFFER_SIZE,
        export_dir: str = "exports",
    ) -> None:
        self.metrics = MetricsRegistry(window_seconds=metrics_window_seconds)
        self.logs = LogBuffer(max_size=log_buffer_size, file_path=log_file_path)
        self.traces = TraceBuffer(max_size=trace_buffer_size)
        self.health = HealthChecker()
        self.exporter = EventExporter(export_dir=export_dir)

    def record_metric(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a metric point."""
        self.metrics.record(name, value, tags)

    def set_gauge(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Set a gauge value."""
        self.metrics.set_gauge(name, value, tags)

    def log(
        self,
        level: str,
        message: str,
        module: str = "",
        intent_id: str = "",
        actor_id: str = "",
        correlation_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit a structured log entry."""
        entry = LogEntry(
            level=level,
            message=message,
            module=module,
            intent_id=intent_id,
            actor_id=actor_id,
            correlation_id=correlation_id,
            metadata=metadata or {},
        )
        self.logs.log(entry)

    def start_trace(self, trace_id: Optional[str] = None) -> str:
        """Start a new trace."""
        return self.traces.start_trace(trace_id)

    def start_span(
        self,
        trace_id: str,
        operation_name: str,
        parent_span_id: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Optional[str]:
        """Start a new span."""
        return self.traces.start_span(trace_id, operation_name, parent_span_id, tags)

    def end_span(self, trace_id: str, span_id: str, status: str = "ok") -> bool:
        """End a span."""
        return self.traces.end_span(trace_id, span_id, status)

    def end_trace(self, trace_id: str) -> bool:
        """End a trace."""
        return self.traces.end_trace(trace_id)

    def register_health_check(self, name: str, check_func: HealthCheckFunc) -> None:
        """Register a health check."""
        self.health.register(name, check_func)

    def run_health_checks(self) -> List[HealthCheckResult]:
        """Run all health checks."""
        return self.health.run_all()

    def is_healthy(self) -> bool:
        """Return True if all health checks pass."""
        return self.health.is_healthy()

    def export_events(
        self,
        events: List[Any],
        filename: str,
        config: Optional[ExportConfig] = None,
    ) -> str:
        """Export events to a file."""
        return self.exporter.export_events(events, filename, config)

    def export_all_json(self) -> Dict[str, str]:
        """Export all observability data as JSON strings."""
        return {
            "metrics": self.metrics.export_json(),
            "logs": self.logs.export_json(),
            "traces": self.traces.export_json(),
            "health": self.health.export_json(),
        }

    def clear_all(self) -> None:
        """Clear all in-memory observability data."""
        self.metrics.clear()
        self.logs.clear()
        self.traces.clear()
