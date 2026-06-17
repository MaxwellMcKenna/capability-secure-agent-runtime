"""
CheckpointSummarizer: produce machine-readable and human-readable checkpoint bundles
from progress, logs, changed files, tests, and unresolved risks.

Provides:
- CheckpointBundle: dataclass holding all checkpoint data.
- CheckpointSummary: human-readable summary string.
- CheckpointSummarizer: orchestrates collection and formatting of checkpoint data.
- State transitions: COLLECTING -> READY -> ARCHIVED.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_CHECKPOINT_STATES = frozenset({"collecting", "ready", "archived"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CheckpointSummarizerError(Exception):
    """Base exception for checkpoint summarizer errors."""
    pass


class InvalidStateTransitionError(CheckpointSummarizerError):
    """Raised when an invalid state transition is attempted."""
    pass


class CheckpointNotFoundError(CheckpointSummarizerError):
    """Raised when a checkpoint is not found."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CheckpointState(Enum):
    """Possible states of a checkpoint bundle."""
    COLLECTING = "collecting"
    READY = "ready"
    ARCHIVED = "archived"


class RiskSeverity(Enum):
    """Severity levels for unresolved risks."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[CheckpointState, set[CheckpointState]] = {
    CheckpointState.COLLECTING: {CheckpointState.READY, CheckpointState.ARCHIVED},
    CheckpointState.READY: {CheckpointState.ARCHIVED},
    CheckpointState.ARCHIVED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ProgressEntry:
    """A single progress entry."""
    description: str
    status: str  # "completed", "in_progress", "blocked", "pending"
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class LogEntry:
    """A single log entry."""
    level: str  # "info", "warn", "error", "debug"
    message: str
    source: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class ChangedFile:
    """A changed file entry."""
    filepath: str
    change_type: str  # "added", "modified", "deleted", "renamed"
    diff_summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TestResult:
    """A test result entry."""
    test_name: str
    passed: bool
    duration_seconds: float = 0.0
    error_message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class UnresolvedRisk:
    """An unresolved risk entry."""
    description: str
    severity: str = RiskSeverity.MEDIUM.value
    category: str = "general"
    mitigation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckpointBundle:
    """A complete checkpoint bundle with all data."""
    checkpoint_id: str = ""
    state: str = CheckpointState.COLLECTING.value
    intent_id: str = ""
    agent_id: str = ""
    progress: list[dict[str, Any]] = field(default_factory=list)
    logs: list[dict[str, Any]] = field(default_factory=list)
    changed_files: list[dict[str, Any]] = field(default_factory=list)
    test_results: list[dict[str, Any]] = field(default_factory=list)
    unresolved_risks: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.checkpoint_id:
            self.checkpoint_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class CheckpointSummary:
    """A human-readable summary of a checkpoint."""
    checkpoint_id: str
    intent_id: str
    agent_id: str
    state: str
    progress_count: int
    log_count: int
    changed_file_count: int
    test_count: int
    passed_tests: int
    failed_tests: int
    risk_count: int
    critical_risks: int
    high_risks: int
    summary_text: str
    created_at: str
    updated_at: str


# ---------------------------------------------------------------------------
# CheckpointSummarizer
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class CheckpointSummarizer:
    """
    Produces machine-readable and human-readable checkpoint bundles from
    progress, logs, changed files, tests, and unresolved risks.

    Supports state transitions: COLLECTING -> READY -> ARCHIVED.
    All data is held in-memory; persistence is left to the caller.
    """

    def __init__(self) -> None:
        self._bundles: dict[str, CheckpointBundle] = {}

    # ------------------------------------------------------------------
    # Bundle lifecycle
    # ------------------------------------------------------------------

    def create_bundle(
        self,
        intent_id: str = "",
        agent_id: str = "",
        metadata: Optional[dict[str, Any]] = None,
        bundle_id: Optional[str] = None,
    ) -> CheckpointBundle:
        """Create a new checkpoint bundle in COLLECTING state.

        Args:
            intent_id: Optional intent ID this checkpoint is associated with.
            agent_id: Optional agent ID this checkpoint is associated with.
            metadata: Optional metadata dict.
            bundle_id: Optional explicit bundle ID (auto-generated if not provided).

        Returns:
            The created CheckpointBundle.
        """
        bid = bundle_id or _generate_id()
        bundle = CheckpointBundle(
            checkpoint_id=bid,
            state=CheckpointState.COLLECTING.value,
            intent_id=intent_id,
            agent_id=agent_id,
            metadata=metadata or {},
        )
        self._bundles[bid] = bundle
        return bundle

    def get_bundle(self, bundle_id: str) -> Optional[CheckpointBundle]:
        """Retrieve a checkpoint bundle by ID."""
        return self._bundles.get(bundle_id)

    def require_bundle(self, bundle_id: str) -> CheckpointBundle:
        """Retrieve a checkpoint bundle or raise CheckpointNotFoundError."""
        bundle = self.get_bundle(bundle_id)
        if bundle is None:
            raise CheckpointNotFoundError(f"Checkpoint bundle '{bundle_id}' not found")
        return bundle

    def list_bundles(
        self,
        state: Optional[str] = None,
        intent_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> list[CheckpointBundle]:
        """List checkpoint bundles with optional filters."""
        result = list(self._bundles.values())
        if state is not None:
            result = [b for b in result if b.state == state]
        if intent_id is not None:
            result = [b for b in result if b.intent_id == intent_id]
        if agent_id is not None:
            result = [b for b in result if b.agent_id == agent_id]
        return result

    def remove_bundle(self, bundle_id: str) -> bool:
        """Remove a checkpoint bundle by ID. Returns True if removed."""
        if bundle_id in self._bundles:
            del self._bundles[bundle_id]
            return True
        return False

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, bundle_id: str, new_state: CheckpointState) -> CheckpointBundle:
        """Apply a state transition to a checkpoint bundle."""
        bundle = self.require_bundle(bundle_id)
        current = CheckpointState(bundle.state)

        if new_state not in _VALID_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition from '{current.value}' to '{new_state.value}'"
            )

        bundle.state = new_state.value
        bundle.updated_at = _now_iso()
        return bundle

    def finalize(self, bundle_id: str) -> CheckpointBundle:
        """Transition a bundle from COLLECTING to READY.

        Automatically generates the summary text.
        """
        bundle = self._transition(bundle_id, CheckpointState.READY)
        bundle.summary = self._generate_summary_text(bundle)
        bundle.updated_at = _now_iso()
        return bundle

    def archive(self, bundle_id: str) -> CheckpointBundle:
        """Transition a bundle from COLLECTING or READY to ARCHIVED."""
        return self._transition(bundle_id, CheckpointState.ARCHIVED)

    # ------------------------------------------------------------------
    # Data collection
    # ------------------------------------------------------------------

    def add_progress(
        self,
        bundle_id: str,
        description: str,
        status: str = "completed",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CheckpointBundle:
        """Add a progress entry to a checkpoint bundle."""
        bundle = self.require_bundle(bundle_id)
        entry = ProgressEntry(
            description=description,
            status=status,
            metadata=metadata or {},
        )
        bundle.progress.append(asdict(entry))
        bundle.updated_at = _now_iso()
        return bundle

    def add_log(
        self,
        bundle_id: str,
        level: str,
        message: str,
        source: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CheckpointBundle:
        """Add a log entry to a checkpoint bundle."""
        bundle = self.require_bundle(bundle_id)
        entry = LogEntry(
            level=level,
            message=message,
            source=source,
            metadata=metadata or {},
        )
        bundle.logs.append(asdict(entry))
        bundle.updated_at = _now_iso()
        return bundle

    def add_changed_file(
        self,
        bundle_id: str,
        filepath: str,
        change_type: str = "modified",
        diff_summary: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CheckpointBundle:
        """Add a changed file entry to a checkpoint bundle."""
        bundle = self.require_bundle(bundle_id)
        entry = ChangedFile(
            filepath=filepath,
            change_type=change_type,
            diff_summary=diff_summary,
            metadata=metadata or {},
        )
        bundle.changed_files.append(asdict(entry))
        bundle.updated_at = _now_iso()
        return bundle

    def add_test_result(
        self,
        bundle_id: str,
        test_name: str,
        passed: bool,
        duration_seconds: float = 0.0,
        error_message: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CheckpointBundle:
        """Add a test result entry to a checkpoint bundle."""
        bundle = self.require_bundle(bundle_id)
        entry = TestResult(
            test_name=test_name,
            passed=passed,
            duration_seconds=duration_seconds,
            error_message=error_message,
            metadata=metadata or {},
        )
        bundle.test_results.append(asdict(entry))
        bundle.updated_at = _now_iso()
        return bundle

    def add_unresolved_risk(
        self,
        bundle_id: str,
        description: str,
        severity: str = RiskSeverity.MEDIUM.value,
        category: str = "general",
        mitigation: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CheckpointBundle:
        """Add an unresolved risk entry to a checkpoint bundle."""
        bundle = self.require_bundle(bundle_id)
        entry = UnresolvedRisk(
            description=description,
            severity=severity,
            category=category,
            mitigation=mitigation,
            metadata=metadata or {},
        )
        bundle.unresolved_risks.append(asdict(entry))
        bundle.updated_at = _now_iso()
        return bundle

    # ------------------------------------------------------------------
    # Summary generation
    # ------------------------------------------------------------------

    def _generate_summary_text(self, bundle: CheckpointBundle) -> str:
        """Generate a human-readable summary from the bundle data."""
        lines: list[str] = []
        lines.append(f"Checkpoint: {bundle.checkpoint_id}")
        if bundle.intent_id:
            lines.append(f"Intent: {bundle.intent_id}")
        if bundle.agent_id:
            lines.append(f"Agent: {bundle.agent_id}")
        lines.append(f"State: {bundle.state}")
        lines.append(f"Created: {bundle.created_at}")
        lines.append(f"Updated: {bundle.updated_at}")
        lines.append("")

        # Progress
        if bundle.progress:
            lines.append(f"Progress ({len(bundle.progress)} entries):")
            for entry in bundle.progress:
                status_mark = "✓" if entry["status"] == "completed" else "○"
                lines.append(f"  {status_mark} [{entry['status']}] {entry['description']}")
            lines.append("")

        # Logs
        if bundle.logs:
            error_count = sum(1 for l in bundle.logs if l["level"] == "error")
            warn_count = sum(1 for l in bundle.logs if l["level"] == "warn")
            lines.append(f"Logs ({len(bundle.logs)} entries, {error_count} errors, {warn_count} warnings):")
            # Show last 5 logs
            for entry in bundle.logs[-5:]:
                lines.append(f"  [{entry['level'].upper()}] {entry['message']}")
            if len(bundle.logs) > 5:
                lines.append(f"  ... and {len(bundle.logs) - 5} more")
            lines.append("")

        # Changed files
        if bundle.changed_files:
            lines.append(f"Changed files ({len(bundle.changed_files)}):")
            for entry in bundle.changed_files:
                lines.append(f"  {entry['change_type']}: {entry['filepath']}")
            lines.append("")

        # Test results
        if bundle.test_results:
            passed = sum(1 for t in bundle.test_results if t["passed"])
            failed = sum(1 for t in bundle.test_results if not t["passed"])
            lines.append(f"Tests ({len(bundle.test_results)} total, {passed} passed, {failed} failed):")
            for entry in bundle.test_results:
                status = "PASS" if entry["passed"] else "FAIL"
                lines.append(f"  [{status}] {entry['test_name']}")
                if not entry["passed"] and entry["error_message"]:
                    lines.append(f"    Error: {entry['error_message']}")
            lines.append("")

        # Unresolved risks
        if bundle.unresolved_risks:
            critical = sum(1 for r in bundle.unresolved_risks if r["severity"] == "critical")
            high = sum(1 for r in bundle.unresolved_risks if r["severity"] == "high")
            lines.append(f"Unresolved risks ({len(bundle.unresolved_risks)} total, {critical} critical, {high} high):")
            for entry in bundle.unresolved_risks:
                lines.append(f"  [{entry['severity'].upper()}] {entry['description']}")
                if entry["mitigation"]:
                    lines.append(f"    Mitigation: {entry['mitigation']}")
            lines.append("")

        if not any([bundle.progress, bundle.logs, bundle.changed_files,
                    bundle.test_results, bundle.unresolved_risks]):
            lines.append("No data collected yet.")

        return "\n".join(lines)

    def generate_summary(self, bundle_id: str) -> CheckpointSummary:
        """Generate a structured summary from a checkpoint bundle.

        Args:
            bundle_id: The checkpoint bundle ID.

        Returns:
            A CheckpointSummary with structured data.

        Raises:
            CheckpointNotFoundError: If the bundle is not found.
        """
        bundle = self.require_bundle(bundle_id)

        passed_tests = sum(1 for t in bundle.test_results if t["passed"])
        failed_tests = sum(1 for t in bundle.test_results if not t["passed"])
        critical_risks = sum(1 for r in bundle.unresolved_risks if r["severity"] == "critical")
        high_risks = sum(1 for r in bundle.unresolved_risks if r["severity"] == "high")

        # Generate summary text if not already set
        summary_text = bundle.summary or self._generate_summary_text(bundle)

        return CheckpointSummary(
            checkpoint_id=bundle.checkpoint_id,
            intent_id=bundle.intent_id,
            agent_id=bundle.agent_id,
            state=bundle.state,
            progress_count=len(bundle.progress),
            log_count=len(bundle.logs),
            changed_file_count=len(bundle.changed_files),
            test_count=len(bundle.test_results),
            passed_tests=passed_tests,
            failed_tests=failed_tests,
            risk_count=len(bundle.unresolved_risks),
            critical_risks=critical_risks,
            high_risks=high_risks,
            summary_text=summary_text,
            created_at=bundle.created_at,
            updated_at=bundle.updated_at,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def bundle_to_dict(self, bundle: CheckpointBundle) -> dict[str, Any]:
        """Serialize a CheckpointBundle to a JSON-compatible dict."""
        return asdict(bundle)

    def bundle_from_dict(self, data: dict[str, Any]) -> CheckpointBundle:
        """Deserialize a dict to a CheckpointBundle."""
        return CheckpointBundle(
            checkpoint_id=data.get("checkpoint_id", ""),
            state=data.get("state", CheckpointState.COLLECTING.value),
            intent_id=data.get("intent_id", ""),
            agent_id=data.get("agent_id", ""),
            progress=data.get("progress", []),
            logs=data.get("logs", []),
            changed_files=data.get("changed_files", []),
            test_results=data.get("test_results", []),
            unresolved_risks=data.get("unresolved_risks", []),
            summary=data.get("summary", ""),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def bundle_to_json(self, bundle: CheckpointBundle) -> str:
        """Serialize a CheckpointBundle to a JSON string."""
        return json.dumps(self.bundle_to_dict(bundle), sort_keys=True, default=str, indent=2)

    def bundle_from_json(self, json_str: str) -> CheckpointBundle:
        """Deserialize a JSON string to a CheckpointBundle."""
        data = json.loads(json_str)
        return self.bundle_from_dict(data)

    def summary_to_dict(self, summary: CheckpointSummary) -> dict[str, Any]:
        """Serialize a CheckpointSummary to a JSON-compatible dict."""
        return asdict(summary)

    def summary_to_json(self, summary: CheckpointSummary) -> str:
        """Serialize a CheckpointSummary to a JSON string."""
        return json.dumps(self.summary_to_dict(summary), sort_keys=True, default=str, indent=2)

    # ------------------------------------------------------------------
    # Clear
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Remove all checkpoint bundles."""
        self._bundles.clear()
