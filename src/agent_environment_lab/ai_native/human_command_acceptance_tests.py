"""
Human command acceptance tests: track a human goal through governed work, proof, review,
commit, memory, and audit state.

Provides `HumanCommandAcceptanceTest` that orchestrates a complete acceptance
pipeline for a human goal.  The module models state transitions explicitly enough
that later waves can inspect, replay, or verify them.

Where authority, money, side effects, memory, or cross-peer communication appear,
explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.intent_cell import IntentCellStore, IntentCell
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.constraint_field import ConstraintField, ConstraintContext, ConstraintDecision
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol, CommitProposal, CommitDecision, CommitRecord
from agent_environment_lab.ai_native.authority_audit import audit_wallet, AuthorityAuditReport
from agent_environment_lab.ai_native.security_audit import SecurityAuditReport, run_security_audit
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner, MinedInsight
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    MemoryNode,
    Provenance,
    NodeType,
)
from agent_environment_lab.ai_native.command_model import CommandModel, Mission
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market_risk import RiskEngine
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.proof_model import Proof, create_proof, ProofState, ScopeKind, Evidence, Witness, VerifierResult
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.schemas import canonicalize_object, validate_object

import os
import shutil
import tempfile

# ---------------------------------------------------------------------------
# Trace recording
# ---------------------------------------------------------------------------

@dataclass
class AcceptanceTraceStep:
    step: str
    status: str  # "started", "completed", "failed", "skipped"
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

@dataclass
class AcceptanceTrace:
    trace_id: str
    steps: List[AcceptanceTraceStep] = field(default_factory=list)

    def add_step(self, step: str, status: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.steps.append(AcceptanceTraceStep(
            step=step,
            status=status,
            details=details or {},
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        ))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "steps": [
                {
                    "step": s.step,
                    "status": s.status,
                    "details": s.details,
                    "timestamp": s.timestamp,
                }
                for s in self.steps
            ],
        }


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())

def create_in_memory_command_model() -> CommandModel:
    """
    Create a fully wired CommandModel backed by in-memory stores suitable
    for acceptance testing.
    """
    wallet = CapabilityWallet(":memory:")
    ledger = CausalLedger(":memory:")
    intent_store = IntentCellStore(":memory:")
    scheduler = IntentScheduler(":memory:")
    resource_allocator = ResourceAllocator(":memory:")
    market = AgentMarket(":memory:")
    clearing_engine = MarketClearingEngine(market, reputation=None)
    reputation_ledger = ReputationLedger(":memory:")
    risk_engine = RiskEngine()
    policy_engine = PolicyEngine()
    verifier_mesh = VerifierMesh(":memory:")
    # ShadowWorld needs a temp dir; we'll manage its lifecycle separately
    shadow_world = ShadowWorld()
    constraint_field = ConstraintField()
    commit_protocol = CommitProtocol(":memory:", shadow_world=shadow_world,
                                    verifier_mesh=verifier_mesh,
                                    constraint_field=constraint_field)
    side_effect_gateway = SideEffectGateway(
        wallet=wallet,
        ledger=ledger,
        command_sandbox=CommandSandbox(),
    )
    command_sandbox = side_effect_gateway.command_sandbox
    memory_graph = CausalMemoryGraph()
    memory_miner = CausalMemoryMiner(ledger)

    return CommandModel(
        wallet=wallet,
        ledger=ledger,
        intent_store=intent_store,
        scheduler=scheduler,
        resource_allocator=resource_allocator,
        market=market,
        market_clearing=clearing_engine,
        reputation_ledger=reputation_ledger,
        risk_engine=risk_engine,
        policy_engine=policy_engine,
        verifier_mesh=verifier_mesh,
        commit_protocol=commit_protocol,
        side_effect_gateway=side_effect_gateway,
        command_sandbox=command_sandbox,
        memory_graph=memory_graph,
        memory_miner=memory_miner,
        constraint_field=constraint_field,
    )


# ---------------------------------------------------------------------------
# Acceptance flow orchestrator
# ---------------------------------------------------------------------------

@dataclass
class AcceptanceResult:
    success: bool
    trace: AcceptanceTrace
    summary: Dict[str, Any]
    mission: Optional[Mission] = None
    proof: Optional[Proof] = None
    commit_proposal: Optional[CommitProposal] = None
    security_report: Optional[SecurityAuditReport] = None
    mined_insights: List[MinedInsight] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "trace": self.trace.to_dict(),
            "summary": self.summary,
            "mission": self.mission.mission_id if self.mission else None,
            "proof": self.proof.proof_id if self.proof else None,
            "commit_proposal": self.commit_proposal.proposal_id if self.commit_proposal else None,
        }

class HumanCommandAcceptanceTest:
    """
    Orchestrator that takes a human goal through governed work, proof,
    review, commit, memory, and audit state.

    All operations that involve authority, money, side effects, memory,
    or cross-peer communication require explicit policy/capability/proof inputs.
    """

    def __init__(self, command_model: CommandModel) -> None:
        self.cm = command_model
        self._shutdown_events: List[Tuple[str, Any]] = []

    def run(
        self,
        goal: str,
        owner: str = "human-1",
        *,
        grant_actions: Optional[List[str]] = None,
        grant_ttl_seconds: int = 3600,
        required_verifier_id: str = "echo-pass-verifier",
        fail_scenario: Optional[str] = None,
    ) -> AcceptanceResult:
        """
        Execute the full acceptance pipeline.

        Args:
            goal: Human goal text (the "commanded work").
            owner: Principal identifier.
            grant_actions: Actions to include in the capability grant issued
                for this test (default: ["*"]).
            grant_ttl_seconds: TTL for the grant.
            required_verifier_id: A verifier spec ID to require for proof.
            fail_scenario: If set, inject failure at a specific step.
                Supported values: "authority_denied", "proof_fails".

        Returns:
            AcceptanceResult with success flag, trace, and artifacts.
        """
        trace = AcceptanceTrace(trace_id=_generate_id())
        trace.add_step("acceptance_start", "started", {"goal": goal})

        # ------------------------------------------------------------------
        # 1. Create intent (mission)
        # ------------------------------------------------------------------
        try:
            mission = self.cm.create_mission(
                name=goal[:80],
                description=goal,
                owner=owner,
            )
            trace.add_step("mission_created", "completed",
                           {"mission_id": mission.mission_id})
        except Exception as exc:
            trace.add_step("mission_created", "failed", {"error": str(exc)})
            return AcceptanceResult(False, trace, {"error": str(exc)})

        # ------------------------------------------------------------------
        # 2. Issue authority grant
        # ------------------------------------------------------------------
        actions = grant_actions or ["*"]
        try:
            grant = self.cm.issue_grant(
                intent_id=mission.mission_id,
                subject=owner,
                allowed_actions=actions,
                ttl_seconds=grant_ttl_seconds,
            )
            trace.add_step("grant_issued", "completed",
                           {"grant_id": grant.grant_id, "actions": actions})
        except Exception as exc:
            trace.add_step("grant_issued", "failed", {"error": str(exc)})
            return AcceptanceResult(False, trace, {"error": str(exc)})

        grant_id = grant.grant_id

        # ------------------------------------------------------------------
        # 3. Authority check (intentional)
        # ------------------------------------------------------------------
        auth_result = self.cm.check_authority(
            grant_id=grant_id,
            action_kind="mission:transition",
            target=mission.mission_id,
            actor=owner,
        )
        trace.add_step("authority_check", "completed",
                       {"allowed": auth_result.allowed, "reason": auth_result.reason})

        if not auth_result.allowed:
            trace.add_step("authority_final", "failed",
                           {"reason": auth_result.reason})
            return AcceptanceResult(False, trace, {"error": "authority denied"})

        # Fail scenario: authority denied
        if fail_scenario == "authority_denied":
            # Revoke grant and try transition
            self.cm.revoke_grant(grant_id)
            # Ensure authority check fails now
            auth2 = self.cm.check_authority(grant_id=grant_id,
                                            action_kind="mission:transition",
                                            target=mission.mission_id, actor=owner)
            trace.add_step("authority_denied_scenario", "completed",
                           {"allowed": auth2.allowed})
            return AcceptanceResult(False, trace, {"error": "authority denied (scenario)"})

        # Transition mission to ACTIVE
        try:
            self.cm.transition_mission(
                mission_id=mission.mission_id,
                new_status=MissionStatus(mission.status) if hasattr(mission, "status") else MissionStatus.ACTIVE,
                grant_id=grant_id,
            )
            trace.add_step("mission_active", "completed",
                           {"mission_id": mission.mission_id, "status": "active"})
        except Exception as exc:
            trace.add_step("mission_active", "failed", {"error": str(exc)})
            return AcceptanceResult(False, trace, {"error": str(exc)})

        # ------------------------------------------------------------------
        # 4. Set resource budget and allocate
        # ------------------------------------------------------------------
        try:
            budget = self.cm.set_resource_budget(
                intent_id=mission.mission_id,
                resource_type="compute",
                limit=100.0,
                unit="tokens",
            )
            trace.add_step("budget_set", "completed",
                           {"limit": 100.0, "unit": "tokens"})
            allocation = self.cm.allocate_resource(
                intent_id=mission.mission_id,
                resource_type="compute",
                amount=1.0,
                unit="tokens",
                grant_id=grant_id,
            )
            trace.add_step("resource_allocated", "completed",
                           {"allocation_id": allocation.allocation_id})
        except Exception as exc:
            trace.add_step("resource_allocated", "failed", {"error": str(exc)})
            return AcceptanceResult(False, trace, {"error": str(exc)})

        # ------------------------------------------------------------------
        # 5. Create and verify a proof
        # ------------------------------------------------------------------
        proof = self.cm.create_proof(claim="Work completed successfully")
        trace.add_step("proof_created", "completed",
                       {"proof_id": proof.proof_id})

        if fail_scenario == "proof_fails":
            # Simulate failure by adding a failing verifier result manually
            proof.mark_failed()
            trace.add_step("proof_verify", "failed",
                           {"proof_id": proof.proof_id, "state": proof.state})
            return AcceptanceResult(False, trace, {"error": "proof verification failed (scenario)"})

        # Register a simple verifier spec that always passes
        echo_spec = VerifierSpec(
            verifier_id=required_verifier_id,
            name="echo pass",
            verifier_type="static_check",
            check_data="true",
        )
        self.cm._verifier_mesh.register(echo_spec)

        try:
            verified = self.cm.verify_proof(proof, verifier_id=required_verifier_id,
                                           grant_id=grant_id)
            trace.add_step("proof_verified", "completed",
                           {"proof_id": verified.proof_id, "passed": verified.state == ProofState.PASSED.value})
        except Exception as exc:
            trace.add_step("proof_verified", "failed", {"error": str(exc)})
            return AcceptanceResult(False, trace, {"error": str(exc)})

        proof = verified

        # ------------------------------------------------------------------
        # 6. Propose and approve commit (review step)
        # ------------------------------------------------------------------
        branch_root = tempfile.mkdtemp(prefix="accept_branch_")
        # Create a dummy file in the branch to simulate work product
        with open(os.path.join(branch_root, "output.txt"), "w") as f:
            f.write("Human work completed.")

        try:
            proposal = self.cm.propose_commit(
                intent_id=mission.mission_id,
                branch_id=branch_root,
                destination=tempfile.mkdtemp(prefix="accept_dest_"),
                summary="Commit human work",
                required_verifiers=[required_verifier_id],
                grant_id=grant_id,
            )
            trace.add_step("commit_proposed", "completed",
                           {"proposal_id": proposal.proposal_id})

            decision = self.cm.evaluate_commit(proposal.proposal_id)
            trace.add_step("commit_evaluated", "completed",
                           {"allowed": decision.allowed, "reason": decision.reason})

            if not decision.allowed:
                trace.add_step("commit_approve", "failed",
                               {"reason": decision.reason})
                return AcceptanceResult(False, trace, {"error": "commit rejected"})

            commit_record = self.cm.execute_commit(proposal.proposal_id, grant_id=grant_id)
            trace.add_step("commit_executed", "completed",
                           {"commit_id": commit_record.record_id})
        except Exception as exc:
            trace.add_step("commit_executed", "failed", {"error": str(exc)})
            return AcceptanceResult(False, trace, {"error": str(exc)})

        # ------------------------------------------------------------------
        # 7. Memory: mine insights and add to graph
        # ------------------------------------------------------------------
        insights = self.cm.mine_memory_insights(grant_id=grant_id)
        trace.add_step("memory_mined", "completed",
                       {"insight_count": len(insights)})

        if insights:
            first = insights[0]
            node = self.cm.add_memory_node(
                node_type=NodeType.OBSERVATION,
                label=f"human acceptance: {goal[:30]}",
                content={"detail": first.label},
                source="causal_ledger",
                event_id=first.details.get("event_id", "unknown"),
                actor_id=owner,
                authority_ref=make_object_ref("intent", mission.mission_id),
                grant_id=grant_id,
            )
            trace.add_step("memory_graph_node_added", "completed",
                           {"node_id": node.node_id})
        # Re-mine to detect new pattern? Not necessary.

        # ------------------------------------------------------------------
        # 8. Authority audit and security report
        # ------------------------------------------------------------------
        audit_report = self.cm.run_security_audit(grant_id=grant_id)
        trace.add_step("security_audit", "completed",
                       {"total_findings": audit_report.total_findings})

        # ------------------------------------------------------------------
        # 9. Completion
        # ------------------------------------------------------------------
        self.cm.transition_mission(
            mission_id=mission.mission_id,
            new_status=MissionStatus.COMPLETED,
            grant_id=grant_id,
        )
        trace.add_step("mission_completed", "completed",
                       {"mission_id": mission.mission_id})

        # Build summary
        summary = {
            "mission_id": mission.mission_id,
            "goal": goal,
            "owner": owner,
            "grant_id": grant_id,
            "proof_id": proof.proof_id,
            "proof_state": proof.state,
            "commit_proposal_id": proposal.proposal_id,
        }

        return AcceptanceResult(
            success=True,
            trace=trace,
            summary=summary,
            mission=mission,
            proof=proof,
            commit_proposal=proposal,
            security_report=audit_report,
            mined_insights=insights,
        )

    # Convenience wrapper for reuse
    def acceptance_test_pass(self, goal: str) -> AcceptanceResult:
        return self.run(goal, fail_scenario=None)

    def acceptance_test_fail_authority(self, goal: str) -> AcceptanceResult:
        return self.run(goal, fail_scenario="authority_denied")

    def acceptance_test_fail_proof(self, goal: str) -> AcceptanceResult:
        return self.run(goal, fail_scenario="proof_fails")


# ---------------------------------------------------------------------------
# Budget edge case helper
# ---------------------------------------------------------------------------

def run_with_exhausted_budget(command_model: CommandModel, goal: str, owner: str = "human-1") -> AcceptanceResult:
    """
    Run acceptance test but with zero budget set, demonstrating resource exhaustion.
    """
    cm = command_model
    trace = AcceptanceTrace(trace_id=_generate_id())
    trace.add_step("exhaustion_start", "started", {"goal": goal})

    mission = cm.create_mission(name=goal[:80], description=goal, owner=owner)
    trace.add_step("mission_created", "completed", {"mission_id": mission.mission_id})

    grant = cm.issue_grant(intent_id=mission.mission_id, subject=owner,
                           allowed_actions=["*"], ttl_seconds=3600)
    trace.add_step("grant_issued", "completed", {"grant_id": grant.grant_id})

    # Set zero budget
    cm.set_resource_budget(intent_id=mission.mission_id, resource_type="compute",
                           limit=0.0, unit="tokens")

    # Try to allocate - should raise ResourceExhaustedError
    try:
        cm.allocate_resource(intent_id=mission.mission_id, resource_type="compute",
                             amount=1.0, unit="tokens", grant_id=grant.grant_id)
        trace.add_step("resource_allocated", "completed", {"unexpected": "should have failed"})
        return AcceptanceResult(False, trace, {"error": "expected resource exhaustion"})
    except Exception as exc:
        trace.add_step("resource_allocated", "failed", {"error": str(exc)})
        # This is the expected path
        return AcceptanceResult(False, trace, {"error": "resource exhaustion", "detail": str(exc)})


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def serialize_acceptance_result(result: AcceptanceResult) -> str:
    return json.dumps(result.to_dict(), indent=2, default=str, sort_keys=True)

def deserialize_acceptance_result(json_str: str) -> AcceptanceResult:
    data = json.loads(json_str)
    # Reconstruct partial objects for testing comparison only
    return AcceptanceResult(
        success=data["success"],
        trace=AcceptanceTrace(trace_id=data["trace"]["trace_id"], steps=[]),  # steps not fully deserialized here
        summary=data["summary"],
        mission=None,
        proof=None,
        commit_proposal=None,
        security_report=None,
        mined_insights=[],
    )
