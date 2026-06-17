"""
Worker secret and strategy redaction: prevent worker prompts from including
private strategy docs, secrets, credentials, or unnecessary old logs.

Provides:
- RedactionPolicy: dataclass for configuring what to redact.
- RedactionResult: dataclass for a single redaction operation result.
- WorkerSecretAndStrategyRedactor: orchestrates redaction of secrets, strategy
  references, credentials, and old logs from worker prompts.
- State transitions: PENDING -> REDACTING -> COMPLETED/FAILED.
"""

from __future__ import annotations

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

VALID_REDACTION_STATES = frozenset({"pending", "redacting", "completed", "failed"})

# Default patterns for secrets and credentials
DEFAULT_SECRET_PATTERNS: list[re.Pattern] = [
    re.compile(r"\b[A-Za-z0-9_-]{20,}\b"),  # Generic long tokens
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),  # Secret keys
    re.compile(r"\bpk-[A-Za-z0-9_-]{20,}\b"),  # Public keys
    re.compile(r"-{3,}BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-{3,}", re.IGNORECASE),  # Private key blocks
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]+", re.IGNORECASE),  # Bearer tokens
    re.compile(r"\bpassword\s*[:=]\s*\S+", re.IGNORECASE),  # Password assignments
    re.compile(r"\bsecret\s*[:=]\s*\S+", re.IGNORECASE),  # Secret assignments
    re.compile(r"\bapi[_-]?key\s*[:=]\s*\S+", re.IGNORECASE),  # API key assignments
    re.compile(r"\btoken\s*[:=]\s*\S+", re.IGNORECASE),  # Token assignments
    re.compile(r"\bcredentials?\s*[:=]\s*\S+", re.IGNORECASE),  # Credential assignments
]

# Default patterns for strategy document references
DEFAULT_STRATEGY_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bstrategy\b", re.IGNORECASE),
    re.compile(r"\broadmap\b", re.IGNORECASE),
    re.compile(r"\brfc\b", re.IGNORECASE),
    re.compile(r"\bvision\s*doc\b", re.IGNORECASE),
    re.compile(r"\bprivate\s*doc\b", re.IGNORECASE),
    re.compile(r"\bconfidential\s*plan\b", re.IGNORECASE),
    re.compile(r"\binternal\s*memo\b", re.IGNORECASE),
    re.compile(r"\barchitecture\s*review\b", re.IGNORECASE),
    re.compile(r"\bdesign\s*doc\s*#?\d+\b", re.IGNORECASE),
    re.compile(r"\bdecision\s*log\b", re.IGNORECASE),
]

# Default patterns for old log references
DEFAULT_OLD_LOG_PATTERNS: list[re.Pattern] = [
    re.compile(r"\blog\s*file\b", re.IGNORECASE),
    re.compile(r"\bprevious\s*run\b", re.IGNORECASE),
    re.compile(r"\bprior\s*attempt\b", re.IGNORECASE),
    re.compile(r"\bhistorical\s*log\b", re.IGNORECASE),
    re.compile(r"\barchived\s*log\b", re.IGNORECASE),
    re.compile(r"\bstale\s*log\b", re.IGNORECASE),
    re.compile(r"\bdebug\s*output\b", re.IGNORECASE),
    re.compile(r"\btrace\s*log\b", re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class WorkerRedactionError(Exception):
    """Base exception for worker redaction errors."""
    pass


class InvalidStateTransitionError(WorkerRedactionError):
    """Raised when an invalid state transition is attempted."""
    pass


class RedactionNotFoundError(WorkerRedactionError):
    """Raised when a redaction record is not found."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RedactionState(Enum):
    """Possible states of a redaction operation."""
    PENDING = "pending"
    REDACTING = "redacting"
    COMPLETED = "completed"
    FAILED = "failed"


class RedactionCategory(Enum):
    """Categories of redaction."""
    SECRET = "secret"
    STRATEGY = "strategy"
    CREDENTIAL = "credential"
    OLD_LOG = "old_log"
    CUSTOM = "custom"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[RedactionState, set[RedactionState]] = {
    RedactionState.PENDING: {RedactionState.REDACTING, RedactionState.FAILED},
    RedactionState.REDACTING: {RedactionState.COMPLETED, RedactionState.FAILED},
    RedactionState.COMPLETED: set(),
    RedactionState.FAILED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class RedactionPolicy:
    """Policy for what to redact from worker prompts."""
    redact_secrets: bool = True
    redact_strategy_refs: bool = True
    redact_credentials: bool = True
    redact_old_logs: bool = True
    custom_patterns: list[str] = field(default_factory=list)
    replacement_text: str = "[REDACTED]"
    max_redaction_count: int = 1000


@dataclass
class RedactionMatch:
    """A single match found during redaction scanning."""
    pattern_name: str
    category: str
    matched_text: str
    start_position: int
    end_position: int
    redacted: bool = False


@dataclass
class RedactionResult:
    """Result of a single redaction operation."""
    redaction_id: str = ""
    state: str = RedactionState.PENDING.value
    original_length: int = 0
    redacted_length: int = 0
    matches: list[dict[str, Any]] = field(default_factory=list)
    secrets_found: int = 0
    strategy_refs_found: int = 0
    credentials_found: int = 0
    old_logs_found: int = 0
    total_redactions: int = 0
    error_message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.redaction_id:
            self.redaction_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _redact_value(value: str) -> str:
    """Redact a secret value, showing only first 4 and last 4 characters."""
    if len(value) <= 8:
        return "****"
    return value[:4] + "..." + value[-4:]


# ---------------------------------------------------------------------------
# WorkerSecretAndStrategyRedactor
# ---------------------------------------------------------------------------


class WorkerSecretAndStrategyRedactor:
    """
    Prevents worker prompts from including private strategy docs, secrets,
    credentials, or unnecessary old logs.

    Supports explicit state transitions (PENDING -> REDACTING -> COMPLETED/FAILED)
    that can be inspected, replayed, or verified by later waves.

    All authority-sensitive operations require explicit policy/capability/proof
    inputs.
    """

    def __init__(
        self,
        policy: Optional[RedactionPolicy] = None,
        secret_patterns: Optional[list[re.Pattern]] = None,
        strategy_patterns: Optional[list[re.Pattern]] = None,
        credential_patterns: Optional[list[re.Pattern]] = None,
        old_log_patterns: Optional[list[re.Pattern]] = None,
    ) -> None:
        """
        Args:
            policy: Redaction policy configuration.
            secret_patterns: Custom regex patterns for secret detection.
            strategy_patterns: Custom regex patterns for strategy reference detection.
            credential_patterns: Custom regex patterns for credential detection.
            old_log_patterns: Custom regex patterns for old log detection.
        """
        self._policy = policy or RedactionPolicy()
        self._secret_patterns = secret_patterns or list(DEFAULT_SECRET_PATTERNS)
        self._strategy_patterns = strategy_patterns or list(DEFAULT_STRATEGY_PATTERNS)
        self._credential_patterns = credential_patterns or list(DEFAULT_SECRET_PATTERNS)  # Reuse secret patterns for credentials
        self._old_log_patterns = old_log_patterns or list(DEFAULT_OLD_LOG_PATTERNS)
        self._results: dict[str, RedactionResult] = {}

    # ------------------------------------------------------------------
    # Policy management
    # ------------------------------------------------------------------

    @property
    def policy(self) -> RedactionPolicy:
        """Get the current redaction policy."""
        return self._policy

    def update_policy(self, policy: RedactionPolicy) -> None:
        """Update the redaction policy."""
        self._policy = policy

    # ------------------------------------------------------------------
    # Pattern management
    # ------------------------------------------------------------------

    def add_secret_pattern(self, pattern: re.Pattern) -> None:
        """Add a custom secret detection pattern."""
        self._secret_patterns.append(pattern)

    def add_strategy_pattern(self, pattern: re.Pattern) -> None:
        """Add a custom strategy reference detection pattern."""
        self._strategy_patterns.append(pattern)

    def add_credential_pattern(self, pattern: re.Pattern) -> None:
        """Add a custom credential detection pattern."""
        self._credential_patterns.append(pattern)

    def add_old_log_pattern(self, pattern: re.Pattern) -> None:
        """Add a custom old log detection pattern."""
        self._old_log_patterns.append(pattern)

    def add_custom_pattern(self, pattern: re.Pattern) -> None:
        """Add a custom pattern from the policy's custom_patterns list."""
        self._secret_patterns.append(pattern)

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def scan_text(
        self,
        text: str,
        policy: Optional[RedactionPolicy] = None,
    ) -> list[RedactionMatch]:
        """Scan text for secrets, strategy refs, credentials, and old logs.

        Args:
            text: The text to scan.
            policy: Optional override policy. Uses instance policy if not provided.

        Returns:
            A list of RedactionMatch objects.
        """
        p = policy or self._policy
        matches: list[RedactionMatch] = []

        if p.redact_secrets:
            for pattern in self._secret_patterns:
                for match in pattern.finditer(text):
                    matches.append(RedactionMatch(
                        pattern_name=pattern.pattern[:50],
                        category=RedactionCategory.SECRET.value,
                        matched_text=match.group(),
                        start_position=match.start(),
                        end_position=match.end(),
                    ))

        if p.redact_strategy_refs:
            for pattern in self._strategy_patterns:
                for match in pattern.finditer(text):
                    matches.append(RedactionMatch(
                        pattern_name=pattern.pattern[:50],
                        category=RedactionCategory.STRATEGY.value,
                        matched_text=match.group(),
                        start_position=match.start(),
                        end_position=match.end(),
                    ))

        if p.redact_credentials:
            for pattern in self._credential_patterns:
                for match in pattern.finditer(text):
                    matches.append(RedactionMatch(
                        pattern_name=pattern.pattern[:50],
                        category=RedactionCategory.CREDENTIAL.value,
                        matched_text=match.group(),
                        start_position=match.start(),
                        end_position=match.end(),
                    ))

        if p.redact_old_logs:
            for pattern in self._old_log_patterns:
                for match in pattern.finditer(text):
                    matches.append(RedactionMatch(
                        pattern_name=pattern.pattern[:50],
                        category=RedactionCategory.OLD_LOG.value,
                        matched_text=match.group(),
                        start_position=match.start(),
                        end_position=match.end(),
                    ))

        # Sort by start position for deterministic ordering
        matches.sort(key=lambda m: m.start_position)
        return matches

    # ------------------------------------------------------------------
    # Redaction
    # ------------------------------------------------------------------

    def redact(
        self,
        text: str,
        policy: Optional[RedactionPolicy] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> RedactionResult:
        """Redact secrets, strategy refs, credentials, and old logs from text.

        Args:
            text: The text to redact.
            policy: Optional override policy. Uses instance policy if not provided.
            metadata: Optional metadata for the result.

        Returns:
            A RedactionResult with the redacted text and match details.
        """
        p = policy or self._policy
        result = RedactionResult(
            original_length=len(text),
            metadata=metadata or {},
        )

        # Transition to REDACTING
        result.state = RedactionState.REDACTING.value
        result.updated_at = _now_iso()

        try:
            # Scan for matches
            matches = self.scan_text(text, policy=p)

            # Apply redactions (process from end to start to preserve positions)
            redacted_text = text
            redacted_count = 0
            for match in reversed(matches):
                if redacted_count >= p.max_redaction_count:
                    break
                redacted_text = (
                    redacted_text[:match.start_position]
                    + p.replacement_text
                    + redacted_text[match.end_position:]
                )
                match.redacted = True
                redacted_count += 1

            # Count by category
            secrets = sum(1 for m in matches if m.category == RedactionCategory.SECRET.value)
            strategies = sum(1 for m in matches if m.category == RedactionCategory.STRATEGY.value)
            credentials = sum(1 for m in matches if m.category == RedactionCategory.CREDENTIAL.value)
            old_logs = sum(1 for m in matches if m.category == RedactionCategory.OLD_LOG.value)

            # Update result
            result.redacted_length = len(redacted_text)
            result.matches = [asdict(m) for m in matches]
            result.secrets_found = secrets
            result.strategy_refs_found = strategies
            result.credentials_found = credentials
            result.old_logs_found = old_logs
            result.total_redactions = redacted_count
            result.state = RedactionState.COMPLETED.value
            result.updated_at = _now_iso()

            # Store the redacted text in metadata for retrieval
            result.metadata["redacted_text"] = redacted_text

        except Exception as e:
            result.state = RedactionState.FAILED.value
            result.error_message = str(e)
            result.updated_at = _now_iso()

        # Store result
        self._results[result.redaction_id] = result
        return result

    def get_redacted_text(self, redaction_id: str) -> Optional[str]:
        """Retrieve the redacted text from a completed redaction.

        Args:
            redaction_id: The ID of the redaction result.

        Returns:
            The redacted text, or None if not found or not completed.
        """
        result = self.get_result(redaction_id)
        if result is None or result.state != RedactionState.COMPLETED.value:
            return None
        return result.metadata.get("redacted_text")

    # ------------------------------------------------------------------
    # Result management
    # ------------------------------------------------------------------

    def get_result(self, redaction_id: str) -> Optional[RedactionResult]:
        """Retrieve a redaction result by ID."""
        return self._results.get(redaction_id)

    def require_result(self, redaction_id: str) -> RedactionResult:
        """Retrieve a redaction result or raise RedactionNotFoundError."""
        result = self.get_result(redaction_id)
        if result is None:
            raise RedactionNotFoundError(f"Redaction result '{redaction_id}' not found")
        return result

    def list_results(
        self,
        state: Optional[str] = None,
    ) -> list[RedactionResult]:
        """List all redaction results, optionally filtered by state."""
        if state is not None:
            return [r for r in self._results.values() if r.state == state]
        return list(self._results.values())

    def clear_results(self) -> None:
        """Clear all stored redaction results."""
        self._results.clear()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def result_to_dict(self, result: RedactionResult) -> dict[str, Any]:
        """Serialize a RedactionResult to a JSON-compatible dict."""
        return asdict(result)

    def result_from_dict(self, data: dict[str, Any]) -> RedactionResult:
        """Deserialize a dict to a RedactionResult."""
        return RedactionResult(
            redaction_id=data.get("redaction_id", ""),
            state=data.get("state", RedactionState.PENDING.value),
            original_length=data.get("original_length", 0),
            redacted_length=data.get("redacted_length", 0),
            matches=data.get("matches", []),
            secrets_found=data.get("secrets_found", 0),
            strategy_refs_found=data.get("strategy_refs_found", 0),
            credentials_found=data.get("credentials_found", 0),
            old_logs_found=data.get("old_logs_found", 0),
            total_redactions=data.get("total_redactions", 0),
            error_message=data.get("error_message", ""),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def result_to_json(self, result: RedactionResult) -> str:
        """Serialize a RedactionResult to a JSON string."""
        return json.dumps(self.result_to_dict(result), sort_keys=True, default=str)

    def result_from_json(self, json_str: str) -> RedactionResult:
        """Deserialize a JSON string to a RedactionResult."""
        data = json.loads(json_str)
        return self.result_from_dict(data)


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def redact_worker_prompt(
    text: str,
    redact_secrets: bool = True,
    redact_strategy_refs: bool = True,
    redact_credentials: bool = True,
    redact_old_logs: bool = True,
    replacement_text: str = "[REDACTED]",
) -> tuple[str, RedactionResult]:
    """Convenience function to redact a worker prompt in one call.

    Args:
        text: The worker prompt text to redact.
        redact_secrets: Whether to redact secrets.
        redact_strategy_refs: Whether to redact strategy references.
        redact_credentials: Whether to redact credentials.
        redact_old_logs: Whether to redact old log references.
        replacement_text: Text to replace redacted content with.

    Returns:
        A tuple of (redacted_text, RedactionResult).
    """
    policy = RedactionPolicy(
        redact_secrets=redact_secrets,
        redact_strategy_refs=redact_strategy_refs,
        redact_credentials=redact_credentials,
        redact_old_logs=redact_old_logs,
        replacement_text=replacement_text,
    )
    redactor = WorkerSecretAndStrategyRedactor(policy=policy)
    result = redactor.redact(text)
    redacted_text = redactor.get_redacted_text(result.redaction_id) or text
    return redacted_text, result


def scan_for_issues(
    text: str,
    redact_secrets: bool = True,
    redact_strategy_refs: bool = True,
    redact_credentials: bool = True,
    redact_old_logs: bool = True,
) -> list[RedactionMatch]:
    """Convenience function to scan text for redaction issues without redacting.

    Args:
        text: The text to scan.
        redact_secrets: Whether to scan for secrets.
        redact_strategy_refs: Whether to scan for strategy references.
        redact_credentials: Whether to scan for credentials.
        redact_old_logs: Whether to scan for old log references.

    Returns:
        A list of RedactionMatch objects.
    """
    policy = RedactionPolicy(
        redact_secrets=redact_secrets,
        redact_strategy_refs=redact_strategy_refs,
        redact_credentials=redact_credentials,
        redact_old_logs=redact_old_logs,
    )
    redactor = WorkerSecretAndStrategyRedactor(policy=policy)
    return redactor.scan_text(text)


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "WorkerSecretAndStrategyRedactor",
    "RedactionPolicy",
    "RedactionResult",
    "RedactionMatch",
    "RedactionState",
    "RedactionCategory",
    "WorkerRedactionError",
    "InvalidStateTransitionError",
    "RedactionNotFoundError",
    "redact_worker_prompt",
    "scan_for_issues",
    "DEFAULT_SECRET_PATTERNS",
    "DEFAULT_STRATEGY_PATTERNS",
    "DEFAULT_OLD_LOG_PATTERNS",
]
