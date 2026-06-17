"""
ArchitectureGuardrailEvaluator: detect drift toward app wrappers, browser automation,
ambient authority, unverified side effects, hidden state, or non-portable protocols.

Provides:
- GuardrailKind: enum of guardrail categories.
- GuardrailVerdict: dataclass for a single guardrail evaluation result.
- ArchitectureGuardrailEvaluator: evaluates code, text, or manifests against
  architecture guardrails. Supports serialization for replay/verification.
"""

from __future__ import annotations

import ast
import json
import re
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# Patterns that indicate app-wrapper drift (wrapping external apps as subprocesses)
APP_WRAPPER_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bsubprocess\.(call|run|Popen|check_call|check_output)\b"),
    re.compile(r"\bos\.system\b"),
    re.compile(r"\bwebbrowser\.open\b"),
    re.compile(r"\bselenium\b"),
    re.compile(r"\bplaywright\b"),
    re.compile(r"\bpyautogui\b"),
]

# Patterns that indicate browser automation
BROWSER_AUTOMATION_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bselenium\b"),
    re.compile(r"\bplaywright\b"),
    re.compile(r"\bpyppeteer\b"),
    re.compile(r"\bpuppeteer\b"),
    re.compile(r"\bchromedriver\b"),
    re.compile(r"\bgeckodriver\b"),
    re.compile(r"\bwebdriver\b"),
]

# Patterns that indicate ambient authority (reading env vars, global config, etc.)
AMBIENT_AUTHORITY_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bos\.environ\b"),
    re.compile(r"\bgetenv\b"),
    re.compile(r"\bconfigparser\b"),
    re.compile(r"\bargparse\b"),
    re.compile(r"\bsys\.argv\b"),
    re.compile(r"\bclick\.(command|option|argument|group)\b"),
    re.compile(r"\btyper\b"),
]

# Patterns that indicate unverified side effects (writing files, network calls, etc.)
UNVERIFIED_SIDE_EFFECT_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bopen\(.*['\"]w['\"]"),
    re.compile(r"\bopen\(.*['\"]a['\"]"),
    re.compile(r"\brequests\.(get|post|put|delete|patch)\b"),
    re.compile(r"\bhttpx\.(get|post|put|delete|patch)\b"),
    re.compile(r"\burllib\.request\b"),
    re.compile(r"\bsocket\.\w+\b"),
    re.compile(r"\bshutil\.(copy|move|rmtree|copytree)\b"),
    re.compile(r"\bpathlib\.Path.*\.write"),
    re.compile(r"\bpathlib\.Path.*\.mkdir"),
    re.compile(r"\bpathlib\.Path.*\.unlink"),
    re.compile(r"\bpathlib\.Path.*\.rmdir"),
]

# Patterns that indicate hidden state (global variables, class-level mutable defaults, etc.)
HIDDEN_STATE_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bglobal\s+\w+"),
    re.compile(r"\bnonlocal\s+\w+"),
    re.compile(r"\b__class__\b"),
    re.compile(r"\b__dict__\b"),
    re.compile(r"\b__slots__\b"),
    re.compile(r"\b__getattr__\b"),
    re.compile(r"\b__setattr__\b"),
    re.compile(r"\b__delattr__\b"),
]

# Patterns that indicate non-portable protocols (platform-specific, OS-specific, etc.)
NON_PORTABLE_PROTOCOL_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bwinreg\b"),
    re.compile(r"\bctypes\.windll\b"),
    re.compile(r"\bctypes\.cdll\b"),
    re.compile(r"\bplatform\.system\b"),
    re.compile(r"\bplatform\.platform\b"),
    re.compile(r"\bsys\.platform\b"),
    re.compile(r"\bos\.name\b"),
    re.compile(r"\bmsvcrt\b"),
    re.compile(r"\bfcntl\b"),
    re.compile(r"\btermios\b"),
    re.compile(r"\bsignal\b"),
    re.compile(r"\bsubprocess\b"),
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ArchitectureGuardrailError(Exception):
    """Base exception for architecture guardrail evaluator errors."""
    pass


class InvalidGuardrailKindError(ArchitectureGuardrailError):
    """Raised when an invalid guardrail kind is used."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(f"Invalid guardrail kind: {kind!r}")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class GuardrailKind(Enum):
    """Categories of architecture guardrails."""
    APP_WRAPPER = "app_wrapper"
    BROWSER_AUTOMATION = "browser_automation"
    AMBIENT_AUTHORITY = "ambient_authority"
    UNVERIFIED_SIDE_EFFECT = "unverified_side_effect"
    HIDDEN_STATE = "hidden_state"
    NON_PORTABLE_PROTOCOL = "non_portable_protocol"


class Verdict(Enum):
    """Possible verdicts for a guardrail evaluation."""
    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class GuardrailVerdict:
    """A single guardrail evaluation result."""
    guardrail_kind: str
    verdict: str
    message: str = ""
    matched_patterns: list[str] = field(default_factory=list)
    line_numbers: list[int] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardrailVerdict:
        return cls(**data)


@dataclass
class GuardrailReport:
    """Complete report from a guardrail evaluation."""
    report_id: str
    timestamp: str
    source: str
    schema_version: str = SCHEMA_VERSION
    total_checks: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    errors: int = 0
    verdicts: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuardrailReport:
        return cls(**data)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> GuardrailReport:
        data = json.loads(json_str)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _get_patterns_for_kind(kind: GuardrailKind) -> list[re.Pattern]:
    """Return the list of regex patterns for a given guardrail kind."""
    mapping = {
        GuardrailKind.APP_WRAPPER: APP_WRAPPER_PATTERNS,
        GuardrailKind.BROWSER_AUTOMATION: BROWSER_AUTOMATION_PATTERNS,
        GuardrailKind.AMBIENT_AUTHORITY: AMBIENT_AUTHORITY_PATTERNS,
        GuardrailKind.UNVERIFIED_SIDE_EFFECT: UNVERIFIED_SIDE_EFFECT_PATTERNS,
        GuardrailKind.HIDDEN_STATE: HIDDEN_STATE_PATTERNS,
        GuardrailKind.NON_PORTABLE_PROTOCOL: NON_PORTABLE_PROTOCOL_PATTERNS,
    }
    return mapping.get(kind, [])


def _scan_text_for_patterns(
    text: str,
    patterns: list[re.Pattern],
) -> tuple[list[str], list[int]]:
    """Scan text for patterns, returning matched pattern strings and line numbers."""
    matched_patterns: list[str] = []
    line_numbers: list[int] = []
    lines = text.split("\n")
    for pattern in patterns:
        for i, line in enumerate(lines, start=1):
            if pattern.search(line):
                matched_patterns.append(pattern.pattern)
                line_numbers.append(i)
    return matched_patterns, line_numbers


def _evaluate_kind(
    text: str,
    kind: GuardrailKind,
) -> GuardrailVerdict:
    """Evaluate a single guardrail kind against text."""
    patterns = _get_patterns_for_kind(kind)
    matched_patterns, line_numbers = _scan_text_for_patterns(text, patterns)

    if matched_patterns:
        return GuardrailVerdict(
            guardrail_kind=kind.value,
            verdict=Verdict.FAIL.value,
            message=f"Detected {kind.value} patterns: {', '.join(matched_patterns[:5])}",
            matched_patterns=matched_patterns,
            line_numbers=line_numbers,
            evidence={"pattern_count": len(matched_patterns), "line_count": len(line_numbers)},
        )
    else:
        return GuardrailVerdict(
            guardrail_kind=kind.value,
            verdict=Verdict.PASS.value,
            message=f"No {kind.value} patterns detected",
            evidence={"pattern_count": 0},
        )


# ---------------------------------------------------------------------------
# ArchitectureGuardrailEvaluator
# ---------------------------------------------------------------------------


class ArchitectureGuardrailEvaluator:
    """
    Evaluates code, text, or manifests against architecture guardrails.

    Detects drift toward:
    - App wrappers (subprocess, os.system, webbrowser)
    - Browser automation (selenium, playwright, puppeteer)
    - Ambient authority (os.environ, argparse, sys.argv)
    - Unverified side effects (file writes, network calls)
    - Hidden state (global, nonlocal, __dict__)
    - Non-portable protocols (winreg, ctypes, platform-specific)

    Supports serialization for replay/verification.
    """

    def __init__(self, enabled_kinds: Optional[list[str]] = None) -> None:
        """
        Args:
            enabled_kinds: Optional list of guardrail kind strings to enable.
                           If None, all kinds are enabled.
        """
        if enabled_kinds is not None:
            for kind_str in enabled_kinds:
                if kind_str not in {k.value for k in GuardrailKind}:
                    raise InvalidGuardrailKindError(kind_str)
            self._enabled_kinds = {GuardrailKind(k) for k in enabled_kinds}
        else:
            self._enabled_kinds = set(GuardrailKind)

    def evaluate_text(self, text: str, source: str = "<text>") -> GuardrailReport:
        """
        Evaluate text against all enabled guardrails.

        Args:
            text: The text to evaluate (e.g., source code, manifest).
            source: A human-readable source identifier.

        Returns:
            A GuardrailReport with verdicts for each enabled guardrail kind.
        """
        report_id = _generate_id()
        timestamp = _now_iso()
        verdicts: list[dict[str, Any]] = []
        passed = 0
        failed = 0
        skipped = 0
        errors = 0

        for kind in GuardrailKind:
            if kind not in self._enabled_kinds:
                skipped += 1
                verdicts.append(GuardrailVerdict(
                    guardrail_kind=kind.value,
                    verdict=Verdict.SKIP.value,
                    message=f"Guardrail kind '{kind.value}' is disabled",
                ).to_dict())
                continue

            try:
                result = _evaluate_kind(text, kind)
                if result.verdict == Verdict.PASS.value:
                    passed += 1
                else:
                    failed += 1
                verdicts.append(result.to_dict())
            except Exception as e:
                errors += 1
                verdicts.append(GuardrailVerdict(
                    guardrail_kind=kind.value,
                    verdict=Verdict.ERROR.value,
                    message=str(e),
                    evidence={"error": str(e)},
                ).to_dict())

        total = len(verdicts)
        summary = (
            f"Guardrail evaluation {report_id}: {passed}/{total} passed, "
            f"{failed} failed, {skipped} skipped, {errors} errors "
            f"(source: {source})"
        )

        return GuardrailReport(
            report_id=report_id,
            timestamp=timestamp,
            source=source,
            total_checks=total,
            passed=passed,
            failed=failed,
            skipped=skipped,
            errors=errors,
            verdicts=verdicts,
            summary=summary,
        )

    def evaluate_code(self, code: str, source: str = "<code>") -> GuardrailReport:
        """
        Evaluate Python source code against all enabled guardrails.

        Attempts to parse the code as Python AST first. If parsing fails,
        falls back to text-based scanning.

        Args:
            code: Python source code to evaluate.
            source: A human-readable source identifier.

        Returns:
            A GuardrailReport with verdicts.
        """
        # Try AST parsing for structural checks
        try:
            tree = ast.parse(code)
            # Additional AST-based checks could be added here
        except SyntaxError:
            pass  # Fall back to text scanning

        return self.evaluate_text(code, source=source)

    def evaluate_manifest(self, manifest: dict[str, Any], source: str = "<manifest>") -> GuardrailReport:
        """
        Evaluate a manifest dict against all enabled guardrails.

        The manifest is serialized to JSON and scanned as text.

        Args:
            manifest: A dict representing a manifest (e.g., instrument manifest).
            source: A human-readable source identifier.

        Returns:
            A GuardrailReport with verdicts.
        """
        text = json.dumps(manifest, sort_keys=True, indent=2, default=str)
        return self.evaluate_text(text, source=source)

    def evaluate_file(self, filepath: str) -> GuardrailReport:
        """
        Evaluate a file against all enabled guardrails.

        Args:
            filepath: Path to the file to evaluate.

        Returns:
            A GuardrailReport with verdicts.
        """
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except (FileNotFoundError, PermissionError, IsADirectoryError) as e:
            report_id = _generate_id()
            timestamp = _now_iso()
            return GuardrailReport(
                report_id=report_id,
                timestamp=timestamp,
                source=filepath,
                total_checks=0,
                passed=0,
                failed=0,
                skipped=0,
                errors=1,
                verdicts=[],
                summary=f"Error reading file {filepath}: {e}",
            )

        return self.evaluate_code(content, source=filepath)

    def evaluate_files(self, filepaths: list[str]) -> GuardrailReport:
        """
        Evaluate multiple files against all enabled guardrails.

        Aggregates results from all files. A file-level failure is recorded
        if any file fails any guardrail.

        Args:
            filepaths: List of file paths to evaluate.

        Returns:
            A GuardrailReport with aggregated verdicts.
        """
        report_id = _generate_id()
        timestamp = _now_iso()
        all_verdicts: list[dict[str, Any]] = []
        total_passed = 0
        total_failed = 0
        total_skipped = 0
        total_errors = 0

        for filepath in filepaths:
            file_report = self.evaluate_file(filepath)
            all_verdicts.extend(file_report.verdicts)
            total_passed += file_report.passed
            total_failed += file_report.failed
            total_skipped += file_report.skipped
            total_errors += file_report.errors

        total = len(all_verdicts)
        summary = (
            f"Guardrail evaluation {report_id}: {total_passed}/{total} passed, "
            f"{total_failed} failed, {total_skipped} skipped, {total_errors} errors "
            f"(files: {len(filepaths)})"
        )

        return GuardrailReport(
            report_id=report_id,
            timestamp=timestamp,
            source=",".join(filepaths),
            total_checks=total,
            passed=total_passed,
            failed=total_failed,
            skipped=total_skipped,
            errors=total_errors,
            verdicts=all_verdicts,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def report_to_dict(self, report: GuardrailReport) -> dict[str, Any]:
        """Serialize a GuardrailReport to a JSON-serializable dict."""
        return report.to_dict()

    def report_from_dict(self, data: dict[str, Any]) -> GuardrailReport:
        """Deserialize a dict to a GuardrailReport."""
        return GuardrailReport.from_dict(data)

    def verdict_to_dict(self, verdict: GuardrailVerdict) -> dict[str, Any]:
        """Serialize a GuardrailVerdict to a JSON-serializable dict."""
        return verdict.to_dict()

    def verdict_from_dict(self, data: dict[str, Any]) -> GuardrailVerdict:
        """Deserialize a dict to a GuardrailVerdict."""
        return GuardrailVerdict.from_dict(data)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_enabled_kinds(self) -> list[str]:
        """Return the list of enabled guardrail kind strings."""
        return sorted(k.value for k in self._enabled_kinds)

    def is_kind_enabled(self, kind: str) -> bool:
        """Check if a guardrail kind is enabled."""
        try:
            gk = GuardrailKind(kind)
            return gk in self._enabled_kinds
        except ValueError:
            raise InvalidGuardrailKindError(kind)


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def evaluate_text(
    text: str,
    source: str = "<text>",
    enabled_kinds: Optional[list[str]] = None,
) -> GuardrailReport:
    """
    Convenience function to evaluate text against architecture guardrails.

    Args:
        text: The text to evaluate.
        source: A human-readable source identifier.
        enabled_kinds: Optional list of guardrail kind strings to enable.

    Returns:
        A GuardrailReport with verdicts.
    """
    evaluator = ArchitectureGuardrailEvaluator(enabled_kinds=enabled_kinds)
    return evaluator.evaluate_text(text, source=source)


def evaluate_code(
    code: str,
    source: str = "<code>",
    enabled_kinds: Optional[list[str]] = None,
) -> GuardrailReport:
    """
    Convenience function to evaluate Python source code against architecture guardrails.

    Args:
        code: Python source code to evaluate.
        source: A human-readable source identifier.
        enabled_kinds: Optional list of guardrail kind strings to enable.

    Returns:
        A GuardrailReport with verdicts.
    """
    evaluator = ArchitectureGuardrailEvaluator(enabled_kinds=enabled_kinds)
    return evaluator.evaluate_code(code, source=source)


def evaluate_file(
    filepath: str,
    enabled_kinds: Optional[list[str]] = None,
) -> GuardrailReport:
    """
    Convenience function to evaluate a file against architecture guardrails.

    Args:
        filepath: Path to the file to evaluate.
        enabled_kinds: Optional list of guardrail kind strings to enable.

    Returns:
        A GuardrailReport with verdicts.
    """
    evaluator = ArchitectureGuardrailEvaluator(enabled_kinds=enabled_kinds)
    return evaluator.evaluate_file(filepath)
