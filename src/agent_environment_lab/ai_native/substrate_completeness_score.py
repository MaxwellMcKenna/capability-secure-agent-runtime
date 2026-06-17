"""
Substrate Completeness Score: quantitative evaluation of AI-native substrate readiness.

Scores coverage, integration depth, safety, portability, interoperability,
human command, economic behaviour, and moat. Every score is fail‑closed
(default 0.0 when data is missing) and all state transitions are recorded
in the causal ledger when an authority grant is present.

Authority, memory, and side‑effect operations require an explicit grant.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SubstrateCompletenessScoreError(Exception):
    """Base exception for substrate completeness score computation."""


class AuthorityDeniedError(SubstrateCompletenessScoreError):
    """Raised when the required authority grant is missing or invalid."""


# ---------------------------------------------------------------------------
# Action stub (lightweight)
# ---------------------------------------------------------------------------

@dataclass
class Action:
    kind: str
    target_id: str


# ---------------------------------------------------------------------------
# Score dataclass
# ---------------------------------------------------------------------------

@dataclass
class SubstrateCompletenessScore:
    """Quantitative completeness evaluation of the AI-native substrate."""

    score_id: str = ""
    coverage: float = 0.0
    integration_depth: float = 0.0
    safety: float = 0.0
    portability: float = 0.0
    interoperability: float = 0.0
    human_command: float = 0.0
    economic_behavior: float = 0.0
    moat: float = 0.0
    overall_score: float = 0.0
    evidence: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.score_id:
            self.score_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    @classmethod
    def zero(cls) -> SubstrateCompletenessScore:
        """Return a zeroed score (all dimensions 0.0)."""
        return cls(
            coverage=0.0,
            integration_depth=0.0,
            safety=0.0,
            portability=0.0,
            interoperability=0.0,
            human_command=0.0,
            economic_behavior=0.0,
            moat=0.0,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SubstrateCompletenessScore:
        return cls(
            score_id=data.get("score_id", ""),
            coverage=float(data.get("coverage", 0.0)),
            integration_depth=float(data.get("integration_depth", 0.0)),
            safety=float(data.get("safety", 0.0)),
            portability=float(data.get("portability", 0.0)),
            interoperability=float(data.get("interoperability", 0.0)),
            human_command=float(data.get("human_command", 0.0)),
            economic_behavior=float(data.get("economic_behavior", 0.0)),
            moat=float(data.get("moat", 0.0)),
            overall_score=float(data.get("overall_score", 0.0)),
            evidence=data.get("evidence", {}),
            created_at=data.get("created_at", ""),
        )


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _score_coverage(
    components: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Fraction of known primitives that are present (non‑None)."""
    primitive_names = [
        "capability_wallet",
        "causal_ledger",
        "intent_store",
        "state_capsule_store",
        "capsule_transfer_service",
        "verifier_mesh",
        "peer_registry",
        "mesh_router",
        "agent_market",
        "escrow_ledger",
        "market_clearing_engine",
        "command_sandbox",
        "oldworld_filesystem",
        "oldworld_git",
        "constraint_field",
        "commit_protocol",
    ]
    total = len(primitive_names)
    present = sum(1 for name in primitive_names if components.get(name) is not None)
    score = present / total if total > 0 else 0.0
    evidence = {"total_primitives": total, "present_primitives": present}
    return score, evidence


def _score_integration_depth(
    components: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Measure pairs of primitives that are both present (integration potential)."""
    integration_pairs = [
        ("capability_wallet", "causal_ledger"),
        ("intent_store", "capsule_transfer_service"),
        ("capability_wallet", "intent_store"),
        ("peer_registry", "mesh_router"),
        ("agent_market", "escrow_ledger"),
        ("escrow_ledger", "market_clearing_engine"),
        ("verifier_mesh", "commit_protocol"),
    ]
    total = len(integration_pairs)
    integrated = 0
    for a, b in integration_pairs:
        if components.get(a) is not None and components.get(b) is not None:
            integrated += 1
    score = integrated / total if total > 0 else 0.0
    evidence = {"total_pairs": total, "integrated_pairs": integrated}
    return score, evidence


def _score_safety(
    wallet: Any,
    grant_id: str,
) -> Tuple[float, Dict[str, Any]]:
    """Safety dimension based on authority audit findings."""
    from agent_environment_lab.ai_native.authority_audit import audit_wallet
    report = audit_wallet(wallet)
    critical = report.critical_count
    high = report.high_count
    # Fail‑closed: any critical finding -> 0; high -> 0.3
    if critical > 0:
        score = 0.0
    elif high > 0:
        score = 0.3
    else:
        score = 1.0
    evidence = {
        "critical_findings": critical,
        "high_findings": high,
        "total_findings": report.total_findings,
    }
    return score, evidence


def _score_portability(
    components: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Portability: capsule transfer, old‑world adapters."""
    score = 0.0
    evidence: Dict[str, Any] = {}
    cts = components.get("capsule_transfer_service")
    if cts is not None:
        score += 0.5
        evidence["capsule_transfer_service"] = True
    else:
        evidence["capsule_transfer_service"] = False
    fs = components.get("oldworld_filesystem")
    if fs is not None:
        score += 0.3
        evidence["oldworld_filesystem"] = True
    else:
        evidence["oldworld_filesystem"] = False
    git = components.get("oldworld_git")
    if git is not None:
        score += 0.2
        evidence["oldworld_git"] = True
    else:
        evidence["oldworld_git"] = False
    return min(score, 1.0), evidence


def _score_interoperability(
    components: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Interoperability based on peer registry and mesh router."""
    peer_reg = components.get("peer_registry")
    mesh = components.get("mesh_router")
    evidence: Dict[str, Any] = {}
    if peer_reg is None or mesh is None:
        return 0.0, {"peer_registry_present": peer_reg is not None, "mesh_router_present": mesh is not None}
    # Count peers
    try:
        cards = peer_reg.list_cards()
        peer_count = len(cards)
    except Exception:
        peer_count = 0
    evidence["peer_count"] = peer_count
    if peer_count > 0:
        # Try a dummy route
        try:
            from agent_environment_lab.ai_native.mesh_router import RouteRequest
            req = RouteRequest(required_capability="any", max_price=99999.0, min_reputation=0.0)
            decision = mesh.route(req)
            accepted = decision.accepted
        except Exception:
            accepted = False
        evidence["route_accepted"] = accepted
        score = 1.0
    else:
        evidence["route_accepted"] = False
        score = 0.5  # components present but no peers
    return score, evidence


def _score_human_command(
    command_sandbox: Any,
) -> Tuple[float, Dict[str, Any]]:
    """Human command safety: command sandbox presence and blocked commands."""
    if command_sandbox is None:
        return 0.0, {"command_sandbox_present": False}
    try:
        blocked = getattr(command_sandbox, "_policy", None)
        if blocked is not None:
            blocked_commands = getattr(blocked, "blocked_commands", [])
            blocked_count = len(blocked_commands) if blocked_commands else 0
        else:
            blocked_count = 0
    except Exception:
        blocked_count = 0
    score = 1.0 if blocked_count > 0 else 0.5  # present but with no blocked commands is partial
    evidence = {"blocked_command_count": blocked_count}
    return score, evidence


def _score_economic_behavior(
    components: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Economic behavior: presence of market, escrow, and clearing engine."""
    market = components.get("agent_market")
    escrow = components.get("escrow_ledger")
    clearing = components.get("market_clearing_engine")
    present = sum(1 for x in (market, escrow, clearing) if x is not None)
    if present == 3:
        score = 1.0
    elif present >= 2:
        score = 0.6
    else:
        score = 0.0
    evidence = {
        "agent_market_present": market is not None,
        "escrow_ledger_present": escrow is not None,
        "market_clearing_engine_present": clearing is not None,
    }
    return score, evidence


def _score_moat(
    components: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Moat dimension: security scorecard or moat metrics."""
    moat_metrics = components.get("moat_metrics")
    security_scorecard = components.get("security_scorecard")
    evidence: Dict[str, Any] = {}
    if moat_metrics is not None:
        try:
            eco_readiness = getattr(moat_metrics, "ecosystem_readiness", 0.0)
        except Exception:
            eco_readiness = 0.0
        evidence["moat_metrics_readiness"] = eco_readiness
    else:
        eco_readiness = 0.0
    if security_scorecard is not None:
        try:
            overall = getattr(security_scorecard, "overall_score", 0.0)
        except Exception:
            overall = 0.0
        evidence["security_scorecard_overall"] = overall
    else:
        overall = 0.0
    score = (eco_readiness + overall) / 2.0
    return min(score, 1.0), evidence


# ---------------------------------------------------------------------------
# Main compute function
# ---------------------------------------------------------------------------

def compute_substrate_completeness_score(
    *,
    wallet: Any = None,
    ledger: Any = None,
    grant_id: Optional[str] = None,
    intent_store: Any = None,
    state_capsule_store: Any = None,
    capsule_transfer_service: Any = None,
    verifier_mesh: Any = None,
    peer_registry: Any = None,
    mesh_router: Any = None,
    agent_market: Any = None,
    escrow_ledger: Any = None,
    market_clearing_engine: Any = None,
    command_sandbox: Any = None,
    oldworld_filesystem: Any = None,
    oldworld_git: Any = None,
    constraint_field: Any = None,
    commit_protocol: Any = None,
    moat_metrics: Any = None,
    security_scorecard: Any = None,
) -> SubstrateCompletenessScore:
    """
    Compute the substrate completeness score.

    All dimensions default to 0.0 (fail‑closed) when the required components
    are missing.  If ``grant_id`` and ``wallet`` are provided the function
    records a causal event in ``ledger`` (requires authority grant).

    Args:
        wallet: Capability wallet for authority checks and safety scoring.
        ledger: Causal ledger to record the scoring event.
        grant_id: Authority grant authorising ``scoring:compute``.
        … (all other components)

    Returns:
        A populated SubstrateCompletenessScore.

    Raises:
        AuthorityDeniedError: If ``grant_id`` is provided but not authorised.
        ValueError: If ``grant_id`` is provided but ``wallet`` is None.
    """
    if grant_id is not None:
        if wallet is None:
            raise ValueError("wallet is required when grant_id is provided")

        # Authorise the scoring action
        decision = wallet.authorize_action(
            grant_id=grant_id,
            action=Action(kind="scoring:compute", target_id="substrate_completeness_score"),
            adapter_name="substrate_completeness_score",
        )
        if not decision.allowed:
            raise AuthorityDeniedError(decision.reason)

    components: Dict[str, Any] = {
        "capability_wallet": wallet,
        "causal_ledger": ledger,
        "intent_store": intent_store,
        "state_capsule_store": state_capsule_store,
        "capsule_transfer_service": capsule_transfer_service,
        "verifier_mesh": verifier_mesh,
        "peer_registry": peer_registry,
        "mesh_router": mesh_router,
        "agent_market": agent_market,
        "escrow_ledger": escrow_ledger,
        "market_clearing_engine": market_clearing_engine,
        "command_sandbox": command_sandbox,
        "oldworld_filesystem": oldworld_filesystem,
        "oldworld_git": oldworld_git,
        "constraint_field": constraint_field,
        "commit_protocol": commit_protocol,
        "moat_metrics": moat_metrics,
        "security_scorecard": security_scorecard,
    }

    # Compute each dimension
    cov, cov_ev = _score_coverage(components)
    intg, intg_ev = _score_integration_depth(components)

    if wallet is not None and grant_id is not None:
        saf, saf_ev = _score_safety(wallet, grant_id)
    else:
        saf, saf_ev = 0.0, {"reason": "wallet or grant_id missing"}

    port, port_ev = _score_portability(components)
    interop, interop_ev = _score_interoperability(components)
    human_cmd, human_cmd_ev = _score_human_command(command_sandbox)
    econ, econ_ev = _score_economic_behavior(components)
    moat_val, moat_ev = _score_moat(components)

    dimensions = [cov, intg, saf, port, interop, human_cmd, econ, moat_val]
    overall = sum(dimensions) / max(len(dimensions), 1)

    score = SubstrateCompletenessScore(
        coverage=cov,
        integration_depth=intg,
        safety=saf,
        portability=port,
        interoperability=interop,
        human_command=human_cmd,
        economic_behavior=econ,
        moat=moat_val,
        overall_score=overall,
        evidence={
            "coverage": cov_ev,
            "integration_depth": intg_ev,
            "safety": saf_ev,
            "portability": port_ev,
            "interoperability": interop_ev,
            "human_command": human_cmd_ev,
            "economic_behavior": econ_ev,
            "moat": moat_ev,
        },
    )

    # Record in causal ledger if authorised
    if grant_id is not None and ledger is not None:
        try:
            ledger.append(
                event_type="substrate_completeness_score.computed",
                actor_id="substrate_completeness_scorer",
                intent_id="",
                object_ref=f"ai://substrate_completeness_score/{score.score_id}",
                authority_ref=grant_id,
                evidence=score.to_dict(),
                before_state={},
                after_state={"score": score.to_dict()},
                verifier="substrate_completeness_score",
                passed=True,
                metadata={"grant_id": grant_id},
            )
        except Exception:
            pass  # event recording is best‑effort

    return score


__all__ = [
    "SubstrateCompletenessScore",
    "compute_substrate_completeness_score",
    "AuthorityDeniedError",
    "SubstrateCompletenessScoreError",
]
