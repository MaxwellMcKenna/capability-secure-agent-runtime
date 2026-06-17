"""
Privacy policy engine: secret classification, PII detection, external
communication policy, and irreversible action policy for AI-native agents.

Provides policy classes that model state transitions explicitly so that
later waves can inspect, replay, or verify them. All authority-sensitive
operations require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.schemas import validate_object


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SECRET_CLASSIFICATIONS = frozenset({
    "public",
    "internal",
    "confidential",
    "secret",
    "top_secret",
})

PII_CATEGORIES = frozenset({
    "name",
    "email",
    "phone",
    "address",
    "ssn",
    "credit_card",
    "bank_account",
    "passport",
    "driver_license",
    "health_info",
    "biometric",
    "ip_address",
    "user_agent",
    "location",
    "custom",
})

EXTERNAL_COMMUNICATION_DIRECTIONS = frozenset({
    "outbound",
    "inbound",
})

IRREVERSIBLE_ACTION_CATEGORIES = frozenset({
    "delete",
    "destroy",
    "purge",
    "transfer",
    "grant",
    "revoke",
    "escalate",
    "deploy",
    "publish",
    "terminate",
    "custom",
})

# Default PII patterns (name -> regex)
DEFAULT_PII_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b\+?1?\d{10,15}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}

# Default secret patterns (name -> regex)
DEFAULT_SECRET_PATTERNS: dict[str, re.Pattern] = {
    "api_key": re.compile(r"\b[A-Za-z0-9_-]{20,}\b"),
    "sk_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "pk_key": re.compile(r"\bpk-[A-Za-z0-9_-]{20,}\b"),
    "private_key_block": re.compile(r"-{3,}BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-{3,}", re.IGNORECASE),
    "bearer_token": re.compile(r"\bBearer\s+[A-Za-z0-9._-]+", re.IGNORECASE),
    "password": re.compile(r"\bpassword\s*[:=]\s*\S+", re.IGNORECASE),
    "secret": re.compile(r"\bsecret\s*[:=]\s*\S+", re.IGNORECASE),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PrivacyPolicyError(Exception):
    """Base exception for privacy policy errors."""
    pass


class UnknownClassificationError(PrivacyPolicyError):
    """Raised when an unknown secret classification is used."""

    def __init__(self, classification: str) -> None:
        self.classification = classification
        super().__init__(f"Unknown secret classification: {classification!r}")


class UnknownPiiCategoryError(PrivacyPolicyError):
    """Raised when an unknown PII category is used."""

    def __init__(self, category: str) -> None:
        self.category = category
        super().__init__(f"Unknown PII category: {category!r}")


class UnknownCommunicationDirectionError(PrivacyPolicyError):
    """Raised when an unknown communication direction is used."""

    def __init__(self, direction: str) -> None:
        self.direction = direction
        super().__init__(f"Unknown communication direction: {direction!r}")


class UnknownIrreversibleCategoryError(PrivacyPolicyError):
    """Raised when an unknown irreversible action category is used."""

    def __init__(self, category: str) -> None:
        self.category = category
        super().__init__(f"Unknown irreversible action category: {category!r}")


class PolicyViolationError(PrivacyPolicyError):
    """Raised when a policy check fails."""

    def __init__(self, policy_name: str, reason: str) -> None:
        self.policy_name = policy_name
        self.reason = reason
        super().__init__(f"Policy '{policy_name}' violation: {reason}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SecretClassification:
    """Classification of a secret or data sensitivity level."""
    classification: str
    label: str = ""
    description: str = ""
    requires_encryption: bool = False
    requires_audit: bool = False
    requires_approval: bool = False

    def __post_init__(self) -> None:
        if self.classification not in SECRET_CLASSIFICATIONS:
            raise UnknownClassificationError(self.classification)


@dataclass(frozen=True)
class PiiCategory:
    """A category of personally identifiable information."""
    category: str
    label: str = ""
    description: str = ""
    requires_consent: bool = False
    requires_anonymization: bool = False
    retention_days: Optional[int] = None

    def __post_init__(self) -> None:
        if self.category not in PII_CATEGORIES:
            raise UnknownPiiCategoryError(self.category)


@dataclass(frozen=True)
class ExternalCommunicationPolicy:
    """Policy for external (outbound/inbound) communication."""
    direction: str
    allowed_domains: frozenset[str] = field(default_factory=frozenset)
    blocked_domains: frozenset[str] = field(default_factory=frozenset)
    allowed_protocols: frozenset[str] = field(default_factory=lambda: frozenset({"https"}))
    require_encryption: bool = True
    require_authentication: bool = True
    max_payload_size_bytes: int = 1_000_000
    audit_all: bool = True
    require_human_approval: bool = False

    def __post_init__(self) -> None:
        if self.direction not in EXTERNAL_COMMUNICATION_DIRECTIONS:
            raise UnknownCommunicationDirectionError(self.direction)


@dataclass(frozen=True)
class IrreversibleActionPolicy:
    """Policy for irreversible actions."""
    category: str
    allowed: bool = False
    require_human_approval: bool = True
    require_dual_approval: bool = False
    require_audit_trail: bool = True
    require_backup: bool = False
    cooldown_seconds: int = 0
    max_daily_count: int = 0
    notify_owner: bool = True

    def __post_init__(self) -> None:
        if self.category not in IRREVERSIBLE_ACTION_CATEGORIES:
            raise UnknownIrreversibleCategoryError(self.category)


@dataclass(frozen=True)
class PrivacyPolicyConfig:
    """Complete privacy policy configuration."""
    secret_classifications: dict[str, SecretClassification] = field(default_factory=dict)
    pii_categories: dict[str, PiiCategory] = field(default_factory=dict)
    external_communication: dict[str, ExternalCommunicationPolicy] = field(default_factory=dict)
    irreversible_actions: dict[str, IrreversibleActionPolicy] = field(default_factory=dict)
    enable_pii_detection: bool = True
    enable_secret_detection: bool = True
    enable_external_communication_policy: bool = True
    enable_irreversible_action_policy: bool = True


# ---------------------------------------------------------------------------
# Detection results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SecretDetectionResult:
    """Result of scanning text for secrets."""
    has_secrets: bool
    matched_patterns: list[str] = field(default_factory=list)
    redacted_snippets: list[str] = field(default_factory=list)
    classifications: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PiiDetectionResult:
    """Result of scanning text for PII."""
    has_pii: bool
    matched_categories: list[str] = field(default_factory=list)
    redacted_snippets: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ExternalCommunicationCheckResult:
    """Result of checking an external communication against policy."""
    allowed: bool
    reason: str
    policy_violations: list[str] = field(default_factory=list)
    requires_human_approval: bool = False


@dataclass(frozen=True)
class IrreversibleActionCheckResult:
    """Result of checking an irreversible action against policy."""
    allowed: bool
    reason: str
    requires_human_approval: bool = False
    requires_dual_approval: bool = False
    requires_backup: bool = False
    cooldown_seconds: int = 0
    max_daily_count: int = 0


# ---------------------------------------------------------------------------
# Policy state (for inspection/replay/verification)
# ---------------------------------------------------------------------------


@dataclass
class PolicyStateTransition:
    """A recorded state transition for a policy decision."""
    transition_id: str
    policy_name: str
    action: str
    actor: str
    target: str
    before_state: dict[str, Any]
    after_state: dict[str, Any]
    allowed: bool
    reason: str
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PrivacyPolicyEngine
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


class PrivacyPolicyEngine:
    """
    Privacy policy engine for secret classification, PII detection, external
    communication policy, and irreversible action policy.

    All state transitions are recorded for later inspection, replay, or
    verification.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config: Optional[PrivacyPolicyConfig] = None,
        secret_patterns: Optional[dict[str, re.Pattern]] = None,
        pii_patterns: Optional[dict[str, re.Pattern]] = None,
    ) -> None:
        self._db_path = str(db_path)
        self._config = config or self._default_config()
        self._secret_patterns = secret_patterns or dict(DEFAULT_SECRET_PATTERNS)
        self._pii_patterns = pii_patterns or dict(DEFAULT_PII_PATTERNS)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _default_config(self) -> PrivacyPolicyConfig:
        """Create a sensible default privacy policy configuration."""
        return PrivacyPolicyConfig(
            secret_classifications={
                "public": SecretClassification("public", "Public", "No restrictions"),
                "internal": SecretClassification("internal", "Internal", "Internal use only"),
                "confidential": SecretClassification(
                    "confidential", "Confidential",
                    "Requires encryption and audit",
                    requires_encryption=True,
                    requires_audit=True,
                ),
                "secret": SecretClassification(
                    "secret", "Secret",
                    "Requires encryption, audit, and approval",
                    requires_encryption=True,
                    requires_audit=True,
                    requires_approval=True,
                ),
                "top_secret": SecretClassification(
                    "top_secret", "Top Secret",
                    "Maximum security: encryption, audit, and dual approval",
                    requires_encryption=True,
                    requires_audit=True,
                    requires_approval=True,
                ),
            },
            pii_categories={
                "name": PiiCategory("name", "Full Name", "Personal name", requires_consent=True),
                "email": PiiCategory("email", "Email Address", "Email address", requires_consent=True),
                "phone": PiiCategory("phone", "Phone Number", "Phone number", requires_consent=True),
                "address": PiiCategory("address", "Physical Address", "Physical address", requires_consent=True),
                "ssn": PiiCategory("ssn", "Social Security Number", "SSN", requires_consent=True, requires_anonymization=True),
                "credit_card": PiiCategory("credit_card", "Credit Card Number", "Credit card", requires_consent=True, requires_anonymization=True),
                "bank_account": PiiCategory("bank_account", "Bank Account", "Bank account number", requires_consent=True, requires_anonymization=True),
                "passport": PiiCategory("passport", "Passport Number", "Passport", requires_consent=True, requires_anonymization=True),
                "driver_license": PiiCategory("driver_license", "Driver's License", "Driver's license", requires_consent=True, requires_anonymization=True),
                "health_info": PiiCategory("health_info", "Health Information", "Protected health information", requires_consent=True, requires_anonymization=True),
                "biometric": PiiCategory("biometric", "Biometric Data", "Biometric data", requires_consent=True, requires_anonymization=True),
                "ip_address": PiiCategory("ip_address", "IP Address", "IP address", requires_consent=False),
                "user_agent": PiiCategory("user_agent", "User Agent", "Browser user agent", requires_consent=False),
                "location": PiiCategory("location", "Location Data", "Geolocation data", requires_consent=True),
            },
            external_communication={
                "outbound": ExternalCommunicationPolicy(
                    direction="outbound",
                    allowed_domains=frozenset(),
                    blocked_domains=frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"}),
                    allowed_protocols=frozenset({"https"}),
                    require_encryption=True,
                    require_authentication=True,
                    max_payload_size_bytes=1_000_000,
                    audit_all=True,
                    require_human_approval=False,
                ),
                "inbound": ExternalCommunicationPolicy(
                    direction="inbound",
                    allowed_domains=frozenset(),
                    blocked_domains=frozenset(),
                    allowed_protocols=frozenset({"https"}),
                    require_encryption=True,
                    require_authentication=True,
                    max_payload_size_bytes=10_000_000,
                    audit_all=True,
                    require_human_approval=False,
                ),
            },
            irreversible_actions={
                "delete": IrreversibleActionPolicy(
                    category="delete",
                    allowed=False,
                    require_human_approval=True,
                    require_dual_approval=False,
                    require_audit_trail=True,
                    require_backup=True,
                    cooldown_seconds=60,
                    max_daily_count=10,
                    notify_owner=True,
                ),
                "destroy": IrreversibleActionPolicy(
                    category="destroy",
                    allowed=False,
                    require_human_approval=True,
                    require_dual_approval=True,
                    require_audit_trail=True,
                    require_backup=True,
                    cooldown_seconds=300,
                    max_daily_count=3,
                    notify_owner=True,
                ),
                "purge": IrreversibleActionPolicy(
                    category="purge",
                    allowed=False,
                    require_human_approval=True,
                    require_dual_approval=True,
                    require_audit_trail=True,
                    require_backup=True,
                    cooldown_seconds=600,
                    max_daily_count=1,
                    notify_owner=True,
                ),
                "transfer": IrreversibleActionPolicy(
                    category="transfer",
                    allowed=True,
                    require_human_approval=True,
                    require_dual_approval=False,
                    require_audit_trail=True,
                    require_backup=False,
                    cooldown_seconds=30,
                    max_daily_count=50,
                    notify_owner=True,
                ),
                "grant": IrreversibleActionPolicy(
                    category="grant",
                    allowed=True,
                    require_human_approval=True,
                    require_dual_approval=False,
                    require_audit_trail=True,
                    require_backup=False,
                    cooldown_seconds=10,
                    max_daily_count=100,
                    notify_owner=False,
                ),
                "revoke": IrreversibleActionPolicy(
                    category="revoke",
                    allowed=True,
                    require_human_approval=False,
                    require_dual_approval=False,
                    require_audit_trail=True,
                    require_backup=False,
                    cooldown_seconds=0,
                    max_daily_count=0,
                    notify_owner=True,
                ),
                "escalate": IrreversibleActionPolicy(
                    category="escalate",
                    allowed=True,
                    require_human_approval=True,
                    require_dual_approval=False,
                    require_audit_trail=True,
                    require_backup=False,
                    cooldown_seconds=60,
                    max_daily_count=20,
                    notify_owner=True,
                ),
                "deploy": IrreversibleActionPolicy(
                    category="deploy",
                    allowed=False,
                    require_human_approval=True,
                    require_dual_approval=True,
                    require_audit_trail=True,
                    require_backup=True,
                    cooldown_seconds=120,
                    max_daily_count=5,
                    notify_owner=True,
                ),
                "publish": IrreversibleActionPolicy(
                    category="publish",
                    allowed=False,
                    require_human_approval=True,
                    require_dual_approval=True,
                    require_audit_trail=True,
                    require_backup=True,
                    cooldown_seconds=120,
                    max_daily_count=5,
                    notify_owner=True,
                ),
                "terminate": IrreversibleActionPolicy(
                    category="terminate",
                    allowed=False,
                    require_human_approval=True,
                    require_dual_approval=True,
                    require_audit_trail=True,
                    require_backup=True,
                    cooldown_seconds=300,
                    max_daily_count=3,
                    notify_owner=True,
                ),
            },
        )

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS policy_state_transitions (
                transition_id TEXT PRIMARY KEY,
                policy_name TEXT NOT NULL,
                action TEXT NOT NULL,
                actor TEXT NOT NULL,
                target TEXT NOT NULL,
                before_state TEXT NOT NULL,
                after_state TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_transitions_policy_name
            ON policy_state_transitions(policy_name)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_transitions_timestamp
            ON policy_state_transitions(timestamp)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_transitions_actor
            ON policy_state_transitions(actor)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Secret detection
    # ------------------------------------------------------------------

    def detect_secrets(self, text: str) -> SecretDetectionResult:
        """
        Scan text for secret-like patterns.

        Returns a SecretDetectionResult with matched patterns and redacted
        snippets (never the actual secret values).
        """
        if not self._config.enable_secret_detection:
            return SecretDetectionResult(has_secrets=False)

        matched_patterns: list[str] = []
        redacted_snippets: list[str] = []
        classifications: list[str] = []

        for pattern_name, pattern in self._secret_patterns.items():
            for match in pattern.finditer(text):
                matched_text = match.group()
                matched_patterns.append(pattern_name)
                redacted_snippets.append(_redact_value(matched_text))
                # Map pattern to classification
                if pattern_name in ("private_key_block",):
                    classifications.append("secret")
                elif pattern_name in ("sk_key", "pk_key"):
                    classifications.append("confidential")
                else:
                    classifications.append("internal")

        return SecretDetectionResult(
            has_secrets=len(matched_patterns) > 0,
            matched_patterns=matched_patterns,
            redacted_snippets=redacted_snippets,
            classifications=classifications,
        )

    def redact_secrets(self, text: str, replacement: str = "[REDACTED]") -> str:
        """
        Redact all detected secrets from text, replacing them with a
        placeholder string.
        """
        result = text
        for pattern in self._secret_patterns.values():
            result = pattern.sub(replacement, result)
        return result

    # ------------------------------------------------------------------
    # PII detection
    # ------------------------------------------------------------------

    def detect_pii(self, text: str) -> PiiDetectionResult:
        """
        Scan text for PII patterns.

        Returns a PiiDetectionResult with matched categories, redacted
        snippets, and counts per category.
        """
        if not self._config.enable_pii_detection:
            return PiiDetectionResult(has_pii=False)

        matched_categories: list[str] = []
        redacted_snippets: list[str] = []
        counts: dict[str, int] = {}

        for category_name, pattern in self._pii_patterns.items():
            matches = pattern.findall(text)
            if matches:
                matched_categories.append(category_name)
                counts[category_name] = len(matches)
                for match in matches:
                    redacted_snippets.append(_redact_value(match))

        return PiiDetectionResult(
            has_pii=len(matched_categories) > 0,
            matched_categories=matched_categories,
            redacted_snippets=redacted_snippets,
            counts=counts,
        )

    def redact_pii(self, text: str, replacement: str = "[REDACTED]") -> str:
        """
        Redact all detected PII from text, replacing them with a
        placeholder string.
        """
        result = text
        for pattern in self._pii_patterns.values():
            result = pattern.sub(replacement, result)
        return result

    # ------------------------------------------------------------------
    # External communication policy
    # ------------------------------------------------------------------

    def check_external_communication(
        self,
        direction: str,
        url: str,
        payload_size_bytes: int = 0,
        has_encryption: bool = True,
        has_authentication: bool = True,
        actor: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ExternalCommunicationCheckResult:
        """
        Check an external communication against policy.

        Args:
            direction: 'outbound' or 'inbound'.
            url: The target URL.
            payload_size_bytes: Size of the payload in bytes.
            has_encryption: Whether the communication uses encryption.
            has_authentication: Whether the communication uses authentication.
            actor: The actor performing the communication.
            metadata: Additional metadata for the check.

        Returns:
            ExternalCommunicationCheckResult with the decision.
        """
        if not self._config.enable_external_communication_policy:
            return ExternalCommunicationCheckResult(
                allowed=True,
                reason="External communication policy is disabled",
            )

        if direction not in self._config.external_communication:
            return ExternalCommunicationCheckResult(
                allowed=False,
                reason=f"No policy configured for direction '{direction}'",
                policy_violations=[f"Unknown direction: {direction}"],
            )

        policy = self._config.external_communication[direction]
        violations: list[str] = []

        # Check protocol
        from urllib.parse import urlparse
        parsed = urlparse(url)
        protocol = parsed.scheme
        if protocol not in policy.allowed_protocols:
            violations.append(
                f"Protocol '{protocol}' not in allowed protocols: {sorted(policy.allowed_protocols)}"
            )

        # Check domain
        host = parsed.hostname or ""
        if policy.blocked_domains and host in policy.blocked_domains:
            violations.append(f"Domain '{host}' is blocked by policy")

        if policy.allowed_domains and host not in policy.allowed_domains:
            violations.append(f"Domain '{host}' is not in allowed domains: {sorted(policy.allowed_domains)}")

        # Check encryption
        if policy.require_encryption and not has_encryption:
            violations.append("Encryption is required but not provided")

        # Check authentication
        if policy.require_authentication and not has_authentication:
            violations.append("Authentication is required but not provided")

        # Check payload size
        if payload_size_bytes > policy.max_payload_size_bytes:
            violations.append(
                f"Payload size {payload_size_bytes} exceeds max {policy.max_payload_size_bytes}"
            )

        allowed = len(violations) == 0
        reason = "; ".join(violations) if violations else "All policy checks passed"

        # Record state transition
        self._record_transition(
            policy_name=f"external_communication.{direction}",
            action="check",
            actor=actor,
            target=url,
            before_state={"direction": direction, "url": url},
            after_state={"allowed": allowed, "violations": violations},
            allowed=allowed,
            reason=reason,
            metadata=metadata or {},
        )

        return ExternalCommunicationCheckResult(
            allowed=allowed,
            reason=reason,
            policy_violations=violations,
            requires_human_approval=policy.require_human_approval,
        )

    # ------------------------------------------------------------------
    # Irreversible action policy
    # ------------------------------------------------------------------

    def check_irreversible_action(
        self,
        category: str,
        actor: str = "",
        target: str = "",
        daily_count: int = 0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> IrreversibleActionCheckResult:
        """
        Check an irreversible action against policy.

        Args:
            category: The category of irreversible action.
            actor: The actor performing the action.
            target: The target of the action.
            daily_count: How many times this action has been performed today.
            metadata: Additional metadata for the check.

        Returns:
            IrreversibleActionCheckResult with the decision.
        """
        if not self._config.enable_irreversible_action_policy:
            return IrreversibleActionCheckResult(
                allowed=True,
                reason="Irreversible action policy is disabled",
            )

        if category not in self._config.irreversible_actions:
            return IrreversibleActionCheckResult(
                allowed=False,
                reason=f"No policy configured for irreversible action category '{category}'",
            )

        policy = self._config.irreversible_actions[category]

        # Check if action is allowed at all
        if not policy.allowed:
            return IrreversibleActionCheckResult(
                allowed=False,
                reason=f"Irreversible action '{category}' is not allowed by policy",
                requires_human_approval=policy.require_human_approval,
                requires_dual_approval=policy.require_dual_approval,
                requires_backup=policy.require_backup,
                cooldown_seconds=policy.cooldown_seconds,
                max_daily_count=policy.max_daily_count,
            )

        # Check daily count limit
        if policy.max_daily_count > 0 and daily_count >= policy.max_daily_count:
            return IrreversibleActionCheckResult(
                allowed=False,
                reason=f"Daily count {daily_count} exceeds max {policy.max_daily_count} for '{category}'",
                requires_human_approval=policy.require_human_approval,
                requires_dual_approval=policy.require_dual_approval,
                requires_backup=policy.require_backup,
                cooldown_seconds=policy.cooldown_seconds,
                max_daily_count=policy.max_daily_count,
            )

        # Record state transition
        self._record_transition(
            policy_name=f"irreversible_action.{category}",
            action="check",
            actor=actor,
            target=target,
            before_state={"category": category, "daily_count": daily_count},
            after_state={
                "allowed": True,
                "requires_human_approval": policy.require_human_approval,
                "requires_dual_approval": policy.require_dual_approval,
                "requires_backup": policy.require_backup,
                "cooldown_seconds": policy.cooldown_seconds,
            },
            allowed=True,
            reason="All policy checks passed",
            metadata=metadata or {},
        )

        return IrreversibleActionCheckResult(
            allowed=True,
            reason="All policy checks passed",
            requires_human_approval=policy.require_human_approval,
            requires_dual_approval=policy.require_dual_approval,
            requires_backup=policy.require_backup,
            cooldown_seconds=policy.cooldown_seconds,
            max_daily_count=policy.max_daily_count,
        )

    # ------------------------------------------------------------------
    # Combined check
    # ------------------------------------------------------------------

    def check_all(
        self,
        text: str = "",
        communication_direction: Optional[str] = None,
        communication_url: str = "",
        irreversible_action_category: Optional[str] = None,
        irreversible_action_target: str = "",
        actor: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Run all enabled policy checks against the given inputs.

        Returns a dict with keys:
        - secrets: SecretDetectionResult or None
        - pii: PiiDetectionResult or None
        - external_communication: ExternalCommunicationCheckResult or None
        - irreversible_action: IrreversibleActionCheckResult or None
        - overall_allowed: bool
        - overall_reason: str
        """
        results: dict[str, Any] = {}
        violations: list[str] = []

        # Secret detection
        if text and self._config.enable_secret_detection:
            secret_result = self.detect_secrets(text)
            results["secrets"] = secret_result
            if secret_result.has_secrets:
                violations.append(
                    f"Secrets detected: {', '.join(secret_result.matched_patterns)}"
                )

        # PII detection
        if text and self._config.enable_pii_detection:
            pii_result = self.detect_pii(text)
            results["pii"] = pii_result
            if pii_result.has_pii:
                violations.append(
                    f"PII detected: {', '.join(pii_result.matched_categories)}"
                )

        # External communication
        if communication_direction and communication_url and self._config.enable_external_communication_policy:
            comm_result = self.check_external_communication(
                direction=communication_direction,
                url=communication_url,
                actor=actor,
                metadata=metadata,
            )
            results["external_communication"] = comm_result
            if not comm_result.allowed:
                violations.append(f"External communication blocked: {comm_result.reason}")

        # Irreversible action
        if irreversible_action_category and self._config.enable_irreversible_action_policy:
            irr_result = self.check_irreversible_action(
                category=irreversible_action_category,
                actor=actor,
                target=irreversible_action_target,
                metadata=metadata,
            )
            results["irreversible_action"] = irr_result
            if not irr_result.allowed:
                violations.append(f"Irreversible action blocked: {irr_result.reason}")

        overall_allowed = len(violations) == 0
        results["overall_allowed"] = overall_allowed
        results["overall_reason"] = "; ".join(violations) if violations else "All policy checks passed"

        return results

    # ------------------------------------------------------------------
    # State transition recording
    # ------------------------------------------------------------------

    def _record_transition(
        self,
        policy_name: str,
        action: str,
        actor: str,
        target: str,
        before_state: dict[str, Any],
        after_state: dict[str, Any],
        allowed: bool,
        reason: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Record a policy state transition for later inspection/replay."""
        transition_id = _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO policy_state_transitions
               (transition_id, policy_name, action, actor, target,
                before_state, after_state, allowed, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                transition_id,
                policy_name,
                action,
                actor,
                target,
                json.dumps(before_state, default=str, sort_keys=True),
                json.dumps(after_state, default=str, sort_keys=True),
                1 if allowed else 0,
                reason,
                now,
                json.dumps(metadata or {}, default=str, sort_keys=True),
            ),
        )
        self._conn.commit()
        return transition_id

    # ------------------------------------------------------------------
    # History / replay
    # ------------------------------------------------------------------

    def get_transitions(
        self,
        policy_name: Optional[str] = None,
        actor: Optional[str] = None,
        limit: int = 100,
    ) -> list[PolicyStateTransition]:
        """Retrieve recorded policy state transitions."""
        cur = self._conn.cursor()
        query = "SELECT * FROM policy_state_transitions"
        conditions: list[str] = []
        params: list[Any] = []
        if policy_name is not None:
            conditions.append("policy_name = ?")
            params.append(policy_name)
        if actor is not None:
            conditions.append("actor = ?")
            params.append(actor)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [self._row_to_transition(row) for row in cur.fetchall()]

    def _row_to_transition(self, row: sqlite3.Row) -> PolicyStateTransition:
        return PolicyStateTransition(
            transition_id=row["transition_id"],
            policy_name=row["policy_name"],
            action=row["action"],
            actor=row["actor"],
            target=row["target"],
            before_state=json.loads(row["before_state"]),
            after_state=json.loads(row["after_state"]),
            allowed=bool(row["allowed"]),
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @property
    def config(self) -> PrivacyPolicyConfig:
        return self._config

    def update_config(self, config: PrivacyPolicyConfig) -> None:
        """Update the privacy policy configuration."""
        self._config = config

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
