from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Entity:
    entity_id: str
    entity_type: str
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Action:
    kind: str
    target_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    capability_id: str | None = None  # token presented for authorization at commit time


@dataclass
class Plan:
    name: str
    actions: list[Action]


@dataclass
class VerifierResult:
    name: str
    applicable: bool
    passed: bool
    score_delta: float
    message: str


@dataclass
class SimulationResult:
    plan_name: str
    total_score: float
    verifier_results: list[VerifierResult]
    events: list[str]
    state_snapshot: dict[str, dict[str, Any]]
