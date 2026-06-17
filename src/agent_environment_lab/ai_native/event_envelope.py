"""
Normalized event envelope for the causal ledger.

Provides a standardized dataclass and helpers for creating normalized
causal event envelopes with correlation tracking.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def generate_correlation_id() -> str:
    """Generate a new unique correlation ID."""
    return str(uuid.uuid4())


@dataclass
class NormalizedEventEnvelope:
    """A normalized causal event envelope with correlation tracking."""
    event_id: str
    event_type: str
    actor_id: str
    intent_id: str
    object_ref: str
    authority_ref: str
    evidence: dict[str, Any] = field(default_factory=dict)
    before_state: dict[str, Any] = field(default_factory=dict)
    after_state: dict[str, Any] = field(default_factory=dict)
    verifier: str = ""
    passed: bool | None = None
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    correlation_id: str = ""


def normalize_event(
    event_type: str,
    actor_id: str,
    intent_id: str,
    object_ref: str,
    authority_ref: str,
    evidence: dict[str, Any] | None = None,
    before_state: dict[str, Any] | None = None,
    after_state: dict[str, Any] | None = None,
    verifier: str = "",
    passed: bool | None = None,
    metadata: dict[str, Any] | None = None,
    event_id: str | None = None,
    correlation_id: str | None = None,
) -> NormalizedEventEnvelope:
    """Create a normalized event envelope.

    If no correlation_id is provided, one is generated automatically.
    The correlation_id is also stored in metadata under "correlation_id".
    """
    if event_id is None:
        event_id = str(uuid.uuid4())
    if correlation_id is None:
        correlation_id = generate_correlation_id()
    now = _now_iso()
    meta = dict(metadata or {})
    meta["correlation_id"] = correlation_id

    return NormalizedEventEnvelope(
        event_id=event_id,
        event_type=event_type,
        actor_id=actor_id,
        intent_id=intent_id,
        object_ref=object_ref,
        authority_ref=authority_ref,
        evidence=evidence or {},
        before_state=before_state or {},
        after_state=after_state or {},
        verifier=verifier,
        passed=passed,
        created_at=now,
        metadata=meta,
        correlation_id=correlation_id,
    )
