"""
Memory write policy: bounded slice of the AI-native substrate for memory and self-improvement.

Requires scope, confidence, source, retention, and deletion semantics for all memory writes.
Enables later waves to inspect, replay, or verify state transitions.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MemoryWritePolicyError(Exception):
    """Base exception for memory write policy errors."""
    pass


class InvalidScopeError(MemoryWritePolicyError):
    """Raised when an invalid scope is provided."""
    pass


class InvalidConfidenceError(MemoryWritePolicyError):
    """Raised when confidence is out of range."""
    pass


class InvalidSourceError(MemoryWritePolicyError):
    """Raised when source is invalid or missing."""
    pass


class InvalidRetentionError(MemoryWritePolicyError):
    """Raised when retention is invalid."""
    pass


class InvalidDeletionError(MemoryWritePolicyError):
    """Raised when deletion semantics are invalid."""
    pass


class PolicyDeniedError(MemoryWritePolicyError):
    """Raised when a memory write is denied by policy."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class MemoryScope(str, Enum):
    """Valid scopes for memory writes."""
    EPHEMERAL = "ephemeral"          # Lost on restart
    SESSION = "session"              # Lives for the current session
    PERSISTENT = "persistent"        # Survives restarts
    GLOBAL = "global"                # Shared across all agents/peers


class ConfidenceLevel(str, Enum):
    """Confidence levels for memory writes."""
    LOW = "low"                      # < 0.4
    MEDIUM = "medium"                # 0.4 to 0.7
    HIGH = "high"                    # 0.7 to 0.9
    VERIFIED = "verified"            # >= 0.9


class RetentionPolicy(str, Enum):
    """Retention policies for memory writes."""
    VOLATILE = "volatile"            # May be evicted at any time
    NORMAL = "normal"                # Evicted under memory pressure
    IMPORTANT = "important"          # Evicted only under severe pressure
    CRITICAL = "critical"            # Never evicted automatically


class DeletionStrategy(str, Enum):
    """Deletion strategies for memory writes."""
    SOFT_DELETE = "soft_delete"      # Mark as deleted, keep for audit
    HARD_DELETE = "hard_delete"      # Remove immediately
    ARCHIVE = "archive"              # Move to cold storage
    TTL_EXPIRY = "ttl_expiry"        # Delete after TTL


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryWriteRequest:
    """A request to write to memory with policy constraints."""
    memory_id: str
    scope: MemoryScope
    confidence: float  # 0.0 to 1.0
    source: str
    retention: RetentionPolicy
    deletion: DeletionStrategy
    content: Dict[str, Any]
    actor_id: str
    authority_ref: str
    intent_id: str = ""
    ttl_seconds: Optional[int] = None  # Only for TTL_EXPIRY
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryWriteDecision:
    """Result of evaluating a memory write request against policy."""
    allowed: bool
    reason: str
    request: MemoryWriteRequest
    policy_checks: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Policy check functions
# ---------------------------------------------------------------------------


def _check_scope(request: MemoryWriteRequest) -> Dict[str, Any]:
    """Validate that the scope is valid and allowed."""
    if request.scope not in MemoryScope:
        return {
            "check": "scope",
            "passed": False,
            "reason": f"Invalid scope: {request.scope}",
        }
    return {
        "check": "scope",
        "passed": True,
        "reason": f"Scope '{request.scope.value}' is valid",
    }


def _check_confidence(request: MemoryWriteRequest) -> Dict[str, Any]:
    """Validate that confidence is in [0.0, 1.0]."""
    if not (0.0 <= request.confidence <= 1.0):
        return {
            "check": "confidence",
            "passed": False,
            "reason": f"Confidence {request.confidence} is out of range [0.0, 1.0]",
        }
    return {
        "check": "confidence",
        "passed": True,
        "reason": f"Confidence {request.confidence} is valid",
    }


def _check_source(request: MemoryWriteRequest) -> Dict[str, Any]:
    """Validate that source is non-empty and has a valid format."""
    if not request.source:
        return {
            "check": "source",
            "passed": False,
            "reason": "Source is empty",
        }
    if len(request.source) > 256:
        return {
            "check": "source",
            "passed": False,
            "reason": f"Source length {len(request.source)} exceeds maximum 256",
        }
    return {
        "check": "source",
        "passed": True,
        "reason": f"Source '{request.source}' is valid",
    }


def _check_retention(request: MemoryWriteRequest) -> Dict[str, Any]:
    """Validate retention policy."""
    if request.retention not in RetentionPolicy:
        return {
            "check": "retention",
            "passed": False,
            "reason": f"Invalid retention policy: {request.retention}",
        }
    return {
        "check": "retention",
        "passed": True,
        "reason": f"Retention policy '{request.retention.value}' is valid",
    }


def _check_deletion(request: MemoryWriteRequest) -> Dict[str, Any]:
    """Validate deletion strategy and TTL consistency."""
    if request.deletion not in DeletionStrategy:
        return {
            "check": "deletion",
            "passed": False,
            "reason": f"Invalid deletion strategy: {request.deletion}",
        }
    if request.deletion == DeletionStrategy.TTL_EXPIRY:
        if request.ttl_seconds is None or request.ttl_seconds <= 0:
            return {
                "check": "deletion",
                "passed": False,
                "reason": "TTL_EXPIRY requires positive ttl_seconds",
            }
    else:
        if request.ttl_seconds is not None:
            return {
                "check": "deletion",
                "passed": False,
                "reason": f"ttl_seconds should not be set for deletion strategy '{request.deletion.value}'",
            }
    return {
        "check": "deletion",
        "passed": True,
        "reason": f"Deletion strategy '{request.deletion.value}' is valid",
    }


def _check_actor(request: MemoryWriteRequest) -> Dict[str, Any]:
    """Validate that actor_id is non-empty."""
    if not request.actor_id:
        return {
            "check": "actor",
            "passed": False,
            "reason": "actor_id is empty",
        }
    return {
        "check": "actor",
        "passed": True,
        "reason": f"Actor '{request.actor_id}' is valid",
    }


def _check_authority(request: MemoryWriteRequest) -> Dict[str, Any]:
    """Validate that authority_ref is non-empty."""
    if not request.authority_ref:
        return {
            "check": "authority",
            "passed": False,
            "reason": "authority_ref is empty",
        }
    return {
        "check": "authority",
        "passed": True,
        "reason": f"Authority '{request.authority_ref}' is valid",
    }


def _check_content(request: MemoryWriteRequest) -> Dict[str, Any]:
    """Validate that content is a non-empty dict."""
    if not isinstance(request.content, dict):
        return {
            "check": "content",
            "passed": False,
            "reason": "Content must be a dict",
        }
    if not request.content:
        return {
            "check": "content",
            "passed": False,
            "reason": "Content is empty",
        }
    return {
        "check": "content",
        "passed": True,
        "reason": "Content is valid",
    }


# ---------------------------------------------------------------------------
# Policy check registry
# ---------------------------------------------------------------------------

_POLICY_CHECKS: List[Dict[str, Any]] = [
    {"name": "scope", "check": _check_scope},
    {"name": "confidence", "check": _check_confidence},
    {"name": "source", "check": _check_source},
    {"name": "retention", "check": _check_retention},
    {"name": "deletion", "check": _check_deletion},
    {"name": "actor", "check": _check_actor},
    {"name": "authority", "check": _check_authority},
    {"name": "content", "check": _check_content},
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_memory_write(request: MemoryWriteRequest) -> MemoryWriteDecision:
    """Evaluate a memory write request against all policy checks.

    Args:
        request: The memory write request to evaluate.

    Returns:
        A MemoryWriteDecision indicating whether the write is allowed.

    Raises:
        InvalidScopeError: If scope is invalid.
        InvalidConfidenceError: If confidence is out of range.
        InvalidSourceError: If source is invalid.
        InvalidRetentionError: If retention is invalid.
        InvalidDeletionError: If deletion is invalid.
    """
    # Validate enum values before running checks
    if request.scope not in MemoryScope:
        raise InvalidScopeError(f"Invalid scope: {request.scope}")
    if not (0.0 <= request.confidence <= 1.0):
        raise InvalidConfidenceError(f"Confidence {request.confidence} out of range [0.0, 1.0]")
    if not request.source:
        raise InvalidSourceError("Source is required")
    if request.retention not in RetentionPolicy:
        raise InvalidRetentionError(f"Invalid retention: {request.retention}")
    if request.deletion not in DeletionStrategy:
        raise InvalidDeletionError(f"Invalid deletion: {request.deletion}")

    results: List[Dict[str, Any]] = []
    all_passed = True

    for check_def in _POLICY_CHECKS:
        try:
            result = check_def["check"](request)
        except Exception as e:
            result = {
                "check": check_def["name"],
                "passed": False,
                "reason": f"Check error: {e}",
            }
        results.append(result)
        if not result["passed"]:
            all_passed = False

    if all_passed:
        reason = "All policy checks passed"
    else:
        failed = [r for r in results if not r["passed"]]
        reason = "; ".join(f"{r['check']}: {r['reason']}" for r in failed)

    return MemoryWriteDecision(
        allowed=all_passed,
        reason=reason,
        request=request,
        policy_checks=results,
    )


def require_memory_write(request: MemoryWriteRequest) -> MemoryWriteRequest:
    """Evaluate a memory write request and raise PolicyDeniedError if denied.

    Args:
        request: The memory write request to evaluate.

    Returns:
        The request if allowed.

    Raises:
        PolicyDeniedError: If the write is denied by policy.
    """
    decision = evaluate_memory_write(request)
    if not decision.allowed:
        raise PolicyDeniedError(decision.reason)
    return request


def create_memory_write_request(
    scope: str,
    confidence: float,
    source: str,
    retention: str,
    deletion: str,
    content: Dict[str, Any],
    actor_id: str,
    authority_ref: str,
    intent_id: str = "",
    ttl_seconds: Optional[int] = None,
    memory_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> MemoryWriteRequest:
    """Create a MemoryWriteRequest with validated parameters.

    Args:
        scope: One of MemoryScope values.
        confidence: Float in [0.0, 1.0].
        source: Non-empty string identifying the source.
        retention: One of RetentionPolicy values.
        deletion: One of DeletionStrategy values.
        content: Non-empty dict of content.
        actor_id: Non-empty string identifying the actor.
        authority_ref: Non-empty string identifying the authority.
        intent_id: Optional intent ID.
        ttl_seconds: Required if deletion is TTL_EXPIRY.
        memory_id: Optional explicit memory ID (auto-generated if not provided).
        metadata: Optional metadata dict.

    Returns:
        A validated MemoryWriteRequest.

    Raises:
        InvalidScopeError: If scope is invalid.
        InvalidConfidenceError: If confidence is out of range.
        InvalidSourceError: If source is invalid.
        InvalidRetentionError: If retention is invalid.
        InvalidDeletionError: If deletion is invalid.
    """
    # Validate and convert enums
    try:
        scope_enum = MemoryScope(scope)
    except ValueError:
        raise InvalidScopeError(f"Invalid scope: {scope!r}. Must be one of {[s.value for s in MemoryScope]}")

    if not (0.0 <= confidence <= 1.0):
        raise InvalidConfidenceError(f"Confidence {confidence} out of range [0.0, 1.0]")

    if not source:
        raise InvalidSourceError("Source is required")

    try:
        retention_enum = RetentionPolicy(retention)
    except ValueError:
        raise InvalidRetentionError(f"Invalid retention: {retention!r}. Must be one of {[r.value for r in RetentionPolicy]}")

    try:
        deletion_enum = DeletionStrategy(deletion)
    except ValueError:
        raise InvalidDeletionError(f"Invalid deletion: {deletion!r}. Must be one of {[d.value for d in DeletionStrategy]}")

    if deletion_enum == DeletionStrategy.TTL_EXPIRY and (ttl_seconds is None or ttl_seconds <= 0):
        raise InvalidDeletionError("TTL_EXPIRY requires positive ttl_seconds")

    if deletion_enum != DeletionStrategy.TTL_EXPIRY and ttl_seconds is not None:
        raise InvalidDeletionError(f"ttl_seconds should not be set for deletion strategy '{deletion_enum.value}'")

    if not actor_id:
        raise InvalidSourceError("actor_id is required")

    if not authority_ref:
        raise InvalidSourceError("authority_ref is required")

    if not isinstance(content, dict) or not content:
        raise InvalidSourceError("content must be a non-empty dict")

    mid = memory_id or str(uuid.uuid4())

    return MemoryWriteRequest(
        memory_id=mid,
        scope=scope_enum,
        confidence=confidence,
        source=source,
        retention=retention_enum,
        deletion=deletion_enum,
        content=content,
        actor_id=actor_id,
        authority_ref=authority_ref,
        intent_id=intent_id,
        ttl_seconds=ttl_seconds,
        metadata=metadata or {},
    )


def confidence_to_level(confidence: float) -> ConfidenceLevel:
    """Map a numeric confidence to a ConfidenceLevel enum.

    Args:
        confidence: Float in [0.0, 1.0].

    Returns:
        The corresponding ConfidenceLevel.

    Raises:
        InvalidConfidenceError: If confidence is out of range.
    """
    if not (0.0 <= confidence <= 1.0):
        raise InvalidConfidenceError(f"Confidence {confidence} out of range [0.0, 1.0]")
    if confidence >= 0.9:
        return ConfidenceLevel.VERIFIED
    elif confidence >= 0.7:
        return ConfidenceLevel.HIGH
    elif confidence >= 0.4:
        return ConfidenceLevel.MEDIUM
    else:
        return ConfidenceLevel.LOW


def validate_memory_write_request(request: MemoryWriteRequest) -> None:
    """Validate a MemoryWriteRequest without evaluating policy.

    Raises the appropriate exception if any field is invalid.
    This is a lighter check than evaluate_memory_write which also runs
    all policy checks.

    Raises:
        InvalidScopeError: If scope is invalid.
        InvalidConfidenceError: If confidence is out of range.
        InvalidSourceError: If source is invalid.
        InvalidRetentionError: If retention is invalid.
        InvalidDeletionError: If deletion is invalid.
    """
    if request.scope not in MemoryScope:
        raise InvalidScopeError(f"Invalid scope: {request.scope}")
    if not (0.0 <= request.confidence <= 1.0):
        raise InvalidConfidenceError(f"Confidence {request.confidence} out of range [0.0, 1.0]")
    if not request.source:
        raise InvalidSourceError("Source is required")
    if request.retention not in RetentionPolicy:
        raise InvalidRetentionError(f"Invalid retention: {request.retention}")
    if request.deletion not in DeletionStrategy:
        raise InvalidDeletionError(f"Invalid deletion: {request.deletion}")
    if request.deletion == DeletionStrategy.TTL_EXPIRY and (request.ttl_seconds is None or request.ttl_seconds <= 0):
        raise InvalidDeletionError("TTL_EXPIRY requires positive ttl_seconds")
    if request.deletion != DeletionStrategy.TTL_EXPIRY and request.ttl_seconds is not None:
        raise InvalidDeletionError(f"ttl_seconds should not be set for deletion strategy '{request.deletion.value}'")
    if not request.actor_id:
        raise InvalidSourceError("actor_id is required")
    if not request.authority_ref:
        raise InvalidSourceError("authority_ref is required")
    if not isinstance(request.content, dict) or not request.content:
        raise InvalidSourceError("content must be a non-empty dict")


# ---------------------------------------------------------------------------
# State transition helpers for later waves
# ---------------------------------------------------------------------------


def memory_write_request_to_dict(request: MemoryWriteRequest) -> Dict[str, Any]:
    """Serialize a MemoryWriteRequest to a JSON-compatible dict."""
    return {
        "memory_id": request.memory_id,
        "scope": request.scope.value,
        "confidence": request.confidence,
        "source": request.source,
        "retention": request.retention.value,
        "deletion": request.deletion.value,
        "content": request.content,
        "actor_id": request.actor_id,
        "authority_ref": request.authority_ref,
        "intent_id": request.intent_id,
        "ttl_seconds": request.ttl_seconds,
        "metadata": request.metadata,
    }


def memory_write_decision_to_dict(decision: MemoryWriteDecision) -> Dict[str, Any]:
    """Serialize a MemoryWriteDecision to a JSON-compatible dict."""
    return {
        "allowed": decision.allowed,
        "reason": decision.reason,
        "request": memory_write_request_to_dict(decision.request),
        "policy_checks": decision.policy_checks,
    }


__all__ = [
    "MemoryScope",
    "ConfidenceLevel",
    "RetentionPolicy",
    "DeletionStrategy",
    "MemoryWriteRequest",
    "MemoryWriteDecision",
    "MemoryWritePolicyError",
    "InvalidScopeError",
    "InvalidConfidenceError",
    "InvalidSourceError",
    "InvalidRetentionError",
    "InvalidDeletionError",
    "PolicyDeniedError",
    "evaluate_memory_write",
    "require_memory_write",
    "create_memory_write_request",
    "confidence_to_level",
    "validate_memory_write_request",
    "memory_write_request_to_dict",
    "memory_write_decision_to_dict",
]
