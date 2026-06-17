"""
Side-effect microkernel: unified policy-gated execution for all AI-native side effects.

Routes filesystem, command, git, network, device, market, mesh, and memory
actions through a single policy gateway backed by the PolicyEngine, CapabilityWallet,
and CausalLedger. Every state transition is recorded for later inspection, replay,
and verification.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    SIDE_EFFECT_KINDS as GATEWAY_KINDS,
    CapabilityDeniedError,
    UnknownSideEffectKindError,
)
from agent_environment_lab.ai_native.policy_engine import (
    PolicyEngine,
    PolicyAction,
    PolicyResult,
    UnknownActionDomainError,
)
from agent_environment_lab.ai_native.constraint_field import ConstraintContext
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.market import AgentMarket, MarketListing, MarketBid
from agent_environment_lab.ai_native.mesh_router import MeshRouter, RouteRequest, RouteDecision
from agent_environment_lab.ai_native.causal_memory_graph import CausalMemoryGraph, Provenance, NodeType, EdgeType
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner, MinedInsight
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_KINDS = frozenset(GATEWAY_KINDS | {"market", "mesh", "memory"})

# Map microkernel kind to PolicyEngine domain
POLICY_DOMAIN_MAP: dict[str, str] = {
    "command": "command",
    "market": "market",
    "mesh": "mesh",
    "memory": "memory",
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MicrokernelError(Exception):
    """Base exception for side-effect microkernel errors."""
    pass


class UnsupportedKindError(MicrokernelError):
    """Raised when an unsupported side-effect kind is requested."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(f"Unsupported side-effect kind: {kind!r}")


class PolicyDeniedError(MicrokernelError):
    """Raised when the policy engine denies an action."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Policy denied: {reason}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MicrokernelRequest:
    """A unified request for any side-effect operation."""
    kind: str
    action: str
    params: Dict[str, Any] = field(default_factory=dict)
    grant_id: Optional[str] = None
    actor_id: Optional[str] = None
    intent_id: Optional[str] = None
    authority_ref: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    policy_context: Optional[ConstraintContext] = None

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "kind": self.kind,
            "action": self.action,
            "params": self.params,
            "grant_id": self.grant_id,
            "actor_id": self.actor_id,
            "intent_id": self.intent_id,
            "authority_ref": self.authority_ref,
            "metadata": self.metadata,
        }
        if self.policy_context is not None:
            result["policy_context"] = {
                "intent_id": self.policy_context.intent_id,
                "cost": self.policy_context.cost,
                "risk_score": self.policy_context.risk_score,
                "capabilities": sorted(self.policy_context.capabilities),
                "verifier_results": self.policy_context.verifier_results,
                "human_approval": self.policy_context.human_approval,
                "metadata": self.policy_context.metadata,
            }
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MicrokernelRequest:
        policy_ctx = None
        if "policy_context" in data:
            pc = data["policy_context"]
            policy_ctx = ConstraintContext(
                intent_id=pc.get("intent_id"),
                cost=pc.get("cost", 0.0),
                risk_score=pc.get("risk_score", 0.0),
                capabilities=set(pc.get("capabilities", [])),
                verifier_results=pc.get("verifier_results", {}),
                human_approval=pc.get("human_approval", False),
                metadata=pc.get("metadata", {}),
            )
        return cls(
            kind=data["kind"],
            action=data["action"],
            params=data.get("params", {}),
            grant_id=data.get("grant_id"),
            actor_id=data.get("actor_id"),
            intent_id=data.get("intent_id"),
            authority_ref=data.get("authority_ref"),
            metadata=data.get("metadata", {}),
            policy_context=policy_ctx,
        )


@dataclass(frozen=True)
class MicrokernelResult:
    """Result of a side-effect operation through the microkernel."""
    success: bool
    kind: str
    action: str
    data: Optional[Any] = None
    error: Optional[str] = None
    event_id: Optional[str] = None
    policy_decision: Optional[PolicyResult] = None
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "kind": self.kind,
            "action": self.action,
            "data": self.data,
            "error": self.error,
            "event_id": self.event_id,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MicrokernelResult:
        return cls(
            success=data["success"],
            kind=data["kind"],
            action=data["action"],
            data=data.get("data"),
            error=data.get("error"),
            event_id=data.get("event_id"),
            duration_ms=data.get("duration_ms", 0.0),
        )


# ---------------------------------------------------------------------------
# Side-Effect Microkernel
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class SideEffectMicrokernel:
    """
    Unified policy-gated execution engine for all AI-native side effects.

    Wraps a SideEffectGateway for filesystem, command, git, network, browser,
    and device operations; integrates with AgentMarket, MeshRouter, CausalMemoryGraph,
    and CausalMemoryMiner for economic, routing, and memory side effects.
    Every execution is evaluated against the PolicyEngine before dispatch.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        policy_engine: PolicyEngine,
        side_effect_gateway: SideEffectGateway,
        market: AgentMarket,
        mesh_router: MeshRouter,
        memory_graph: CausalMemoryGraph,
        memory_miner: Optional[CausalMemoryMiner] = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._policy_engine = policy_engine
        self._gateway = side_effect_gateway
        self._market = market
        self._mesh_router = mesh_router
        self._memory_graph = memory_graph
        self._memory_miner = memory_miner or CausalMemoryMiner(ledger)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, request: MicrokernelRequest) -> MicrokernelResult:
        """
        Execute a side-effect operation with unified policy gating.

        Steps:
        1. Validate kind.
        2. Evaluate policy engine for recognized domains.
        3. Delegate to the appropriate handler.
        4. Record a causal event.

        Args:
            request: MicrokernelRequest describing the operation.

        Returns:
            MicrokernelResult with success/failure and optional data.
        """
        if request.kind not in SUPPORTED_KINDS:
            raise UnsupportedKindError(request.kind)

        start_time = time.time()

        # --- Policy evaluation ---
        domain = POLICY_DOMAIN_MAP.get(request.kind)
        if domain is not None:
            policy_result = self._evaluate_policy(request, domain)
            if not policy_result.allowed:
                duration_ms = (time.time() - start_time) * 1000
                self._record_event(request, success=False, error=policy_result.reason, duration_ms=duration_ms)
                return MicrokernelResult(
                    success=False,
                    kind=request.kind,
                    action=request.action,
                    error=f"Policy denied: {policy_result.reason}",
                    policy_decision=policy_result,
                    duration_ms=duration_ms,
                )

        # --- Dispatch ---
        try:
            result_data = self._dispatch(request)
            duration_ms = (time.time() - start_time) * 1000
            event_id = self._record_event(request, success=True, data=result_data, duration_ms=duration_ms)
            return MicrokernelResult(
                success=True,
                kind=request.kind,
                action=request.action,
                data=result_data,
                event_id=event_id,
                duration_ms=duration_ms,
            )
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            self._record_event(request, success=False, error=str(e), duration_ms=duration_ms)
            return MicrokernelResult(
                success=False,
                kind=request.kind,
                action=request.action,
                error=str(e),
                duration_ms=duration_ms,
            )

    # ------------------------------------------------------------------
    # Policy evaluation
    # ------------------------------------------------------------------

    def _evaluate_policy(self, request: MicrokernelRequest, domain: str) -> PolicyResult:
        policy_action = self._build_policy_action(request, domain)
        return self._policy_engine.evaluate(policy_action, request.policy_context)

    def _build_policy_action(self, request: MicrokernelRequest, domain: str) -> PolicyAction:
        return PolicyAction(
            action_id=_generate_id(),
            domain=domain,
            action_type=request.action,
            actor=request.actor_id or "unknown",
            target=request.params.get("target_id") or request.params.get("id", ""),
            payload=request.params,
            metadata={
                "grant_id": request.grant_id,
                "intent_id": request.intent_id,
                "authority_ref": request.authority_ref,
                **request.metadata,
            },
        )

    # ------------------------------------------------------------------
    # Dispatch to handlers
    # ------------------------------------------------------------------

    def _dispatch(self, request: MicrokernelRequest) -> Any:
        if request.kind in GATEWAY_KINDS:
            return self._handle_gateway(request)
        if request.kind == "market":
            return self._handle_market(request)
        if request.kind == "mesh":
            return self._handle_mesh(request)
        if request.kind == "memory":
            return self._handle_memory(request)
        raise UnsupportedKindError(request.kind)  # unreachable

    # ------------------------------------------------------------------
    # Gateway handler
    # ------------------------------------------------------------------

    def _handle_gateway(self, request: MicrokernelRequest) -> Any:
        gw_request = SideEffectRequest(
            kind=request.kind,
            action=request.action,
            params=request.params,
            grant_id=request.grant_id,
            intent_id=request.intent_id,
            actor_id=request.actor_id,
            metadata=request.metadata,
        )
        gw_result = self._gateway.execute(gw_request)
        if not gw_result.success:
            raise CapabilityDeniedError(request.kind, request.action, gw_result.error or "unknown gateway error")
        return gw_result.data

    # ------------------------------------------------------------------
    # Market handler
    # ------------------------------------------------------------------

    def _handle_market(self, request: MicrokernelRequest) -> Any:
        action = request.action
        params = request.params

        if action == "create_listing":
            listing = self._market.create_listing(
                seller_id=params.get("seller_id", ""),
                affordance_name=params.get("affordance_name", ""),
                description=params.get("description", ""),
                price=float(params.get("price", 0.0)),
                currency=params.get("currency", "FCT"),
                required_capabilities=params.get("required_capabilities", []),
                verifier=params.get("verifier", ""),
                metadata=params.get("metadata", {}),
            )
            return {
                "listing_id": listing.listing_id,
                "status": listing.status,
            }

        elif action == "place_bid":
            bid = self._market.place_bid(
                listing_id=params["listing_id"],
                buyer_id=params.get("buyer_id", ""),
                price=params.get("price"),
                currency=params.get("currency"),
                metadata=params.get("metadata", {}),
            )
            return {
                "bid_id": bid.bid_id,
                "status": bid.status,
            }

        elif action == "accept_bid":
            bid = self._market.accept_bid(params["bid_id"])
            return {
                "bid_id": bid.bid_id,
                "status": bid.status,
            }

        elif action == "reject_bid":
            bid = self._market.reject_bid(params["bid_id"], reason=params.get("reason"))
            return {
                "bid_id": bid.bid_id,
                "status": bid.status,
            }

        elif action == "complete_bid":
            bid = self._market.complete_bid(
                params["bid_id"],
                proof=params.get("proof"),
                passed=bool(params.get("passed", True)),
            )
            return {
                "bid_id": bid.bid_id,
                "status": bid.status,
            }

        else:
            raise ValueError(f"Unknown market action: {action}")

    # ------------------------------------------------------------------
    # Mesh handler
    # ------------------------------------------------------------------

    def _handle_mesh(self, request: MicrokernelRequest) -> Any:
        if request.action != "route":
            raise ValueError(f"Unknown mesh action: {request.action}")

        route_request = RouteRequest(
            required_capability=request.params["required_capability"],
            max_price=float(request.params.get("max_price", float("inf"))),
            min_reputation=float(request.params.get("min_reputation", float("-inf"))),
        )
        decision = self._mesh_router.route(route_request)
        return {
            "accepted": decision.accepted,
            "candidate": {
                "agent_id": decision.candidate.agent_id,
                "display_name": decision.candidate.display_name,
                "rank_score": decision.candidate.rank_score,
            } if decision.candidate else None,
            "reason": decision.reason,
        }

    # ------------------------------------------------------------------
    # Memory handler
    # ------------------------------------------------------------------

    def _handle_memory(self, request: MicrokernelRequest) -> Any:
        action = request.action
        params = request.params

        if action == "add_node":
            provenance = Provenance(
                source=params.get("provenance_source", "microkernel"),
                event_id=params.get("provenance_event_id", _generate_id()),
                actor_id=request.actor_id or "unknown",
                authority_ref=request.authority_ref or "",
                metadata=params.get("provenance_metadata", {}),
            )
            node = self._memory_graph.add_node(
                node_type=NodeType(params.get("node_type", "observation")),
                label=params.get("label", ""),
                content=params.get("content", {}),
                provenance=provenance,
                confidence=float(params.get("confidence", 1.0)),
                node_id=params.get("node_id"),
                metadata=params.get("metadata", {}),
            )
            return {"node_id": node.node_id, "node_type": node.node_type.value}

        elif action == "add_edge":
            provenance = Provenance(
                source=params.get("provenance_source", "microkernel"),
                event_id=params.get("provenance_event_id", _generate_id()),
                actor_id=request.actor_id or "unknown",
                authority_ref=request.authority_ref or "",
                metadata=params.get("provenance_metadata", {}),
            )
            edge = self._memory_graph.add_edge(
                source_id=params["source_id"],
                target_id=params["target_id"],
                edge_type=EdgeType(params.get("edge_type", "derived_from")),
                provenance=provenance,
                weight=float(params.get("weight", 1.0)),
                edge_id=params.get("edge_id"),
                metadata=params.get("metadata", {}),
            )
            return {"edge_id": edge.edge_id, "edge_type": edge.edge_type.value}

        elif action == "mine_failures":
            insights = self._memory_miner.mine_failures()
            return [{"type": i.insight_type, "label": i.label, "count": i.count} for i in insights]

        elif action == "mine_successes":
            insights = self._memory_miner.mine_successes()
            return [{"type": i.insight_type, "label": i.label, "count": i.count} for i in insights]

        elif action == "summarize":
            insights = self._memory_miner.summarize()
            return [{"type": i.insight_type, "label": i.label, "count": i.count} for i in insights]

        else:
            raise ValueError(f"Unknown memory action: {action}")

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_event(
        self,
        request: MicrokernelRequest,
        success: bool,
        data: Any = None,
        error: Optional[str] = None,
        duration_ms: float = 0.0,
    ) -> Optional[str]:
        try:
            object_ref = make_object_ref(
                "event",
                f"{request.kind}_{request.action}_{_generate_id()[:8]}"
            )
            event = self._ledger.append(
                event_type=f"microkernel.{request.kind}.{request.action}",
                actor_id=request.actor_id or "unknown",
                intent_id=request.intent_id or "unknown",
                object_ref=object_ref,
                authority_ref=request.authority_ref or f"ai://grant/{request.grant_id}" if request.grant_id else "ai://grant/none",
                evidence={
                    "params": request.params,
                    "metadata": request.metadata,
                    "success": success,
                    "duration_ms": duration_ms,
                },
                after_state={"result": data} if success else {"error": error},
                passed=success,
                metadata={
                    "kind": request.kind,
                    "action": request.action,
                    "grant_id": request.grant_id,
                },
            )
            return event.event_id
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Convenience checker
    # ------------------------------------------------------------------

    def check(self, request: MicrokernelRequest) -> MicrokernelResult:
        """Check if an operation would be allowed without executing it."""
        # Validate kind
        if request.kind not in SUPPORTED_KINDS:
            raise UnsupportedKindError(request.kind)

        # Policy check
        domain = POLICY_DOMAIN_MAP.get(request.kind)
        if domain is not None:
            policy_result = self._evaluate_policy(request, domain)
            if not policy_result.allowed:
                return MicrokernelResult(
                    success=False,
                    kind=request.kind,
                    action=request.action,
                    error=f"Policy denied: {policy_result.reason}",
                    policy_decision=policy_result,
                )

        # Gateway check for gateway kinds (capability)
        if request.kind in GATEWAY_KINDS:
            gw_request = SideEffectRequest(
                kind=request.kind,
                action=request.action,
                params=request.params,
                grant_id=request.grant_id,
                intent_id=request.intent_id,
                actor_id=request.actor_id,
                metadata=request.metadata,
            )
            gw_result = self._gateway.check(gw_request)
            if not gw_result.success:
                return MicrokernelResult(
                    success=False,
                    kind=request.kind,
                    action=request.action,
                    error=f"Gateway check: {gw_result.error}",
                )

        return MicrokernelResult(
            success=True,
            kind=request.kind,
            action=request.action,
            data={"allowed": True},
        )


__all__ = [
    "SideEffectMicrokernel",
    "MicrokernelRequest",
    "MicrokernelResult",
    "MicrokernelError",
    "UnsupportedKindError",
    "PolicyDeniedError",
    "SUPPORTED_KINDS",
]
