"""
M2 End-to-End Substrate Scenario: human goal → intent graph, agent delegation,
work pack, proof, settlement, memory learning, and audit export.

Narrow deterministic orchestration that composes existing AI-native primitives.
All authority, money, side-effect, memory, and cross-peer operations require
explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from typing import Any, Optional

from agent_environment_lab.ai_native.intent_cell import IntentCell, IntentCellStore
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.contract import ContractStore, Contract
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec, VerifierRun
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner, MinedInsight
from agent_environment_lab.ai_native.authority_audit import audit_wallet
from agent_environment_lab.ai_native.proof_model import Proof, create_proof, Evidence, VerifierResult
from agent_environment_lab.ai_native.proof_review_queue import ProofReviewQueue
from agent_environment_lab.ai_native.event_envelope import normalize_event


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class M2ScenarioError(Exception):
    """Base exception for M2 scenario errors."""


class AccessDeniedError(M2ScenarioError):
    """Raised when an authority check fails."""


class ScenarioFailedError(M2ScenarioError):
    """Raised when the scenario does not complete successfully."""


# ---------------------------------------------------------------------------
# Lightweight Action stub (avoids heavy dependency)
# ---------------------------------------------------------------------------

@dataclass
class Action:
    kind: str
    target_id: str
    payload: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class M2ScenarioConfig:
    """Configuration for a single M2 end-to-end substrate scenario.

    ``grant_id`` must reference a valid capability grant that authorises
    ``scenario:run`` on target ``m2_end_to_end``.
    """
    human_goal: str
    grant_id: str
    verifier_spec: VerifierSpec
    work_plan: list[str]
    deadline_seconds: int = 3600
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class M2ScenarioResult:
    """Result of running the M2 scenario – full state for inspection/replay."""
    scenario_id: str
    human_goal: str
    success: bool
    intent_ids: list[str]
    contract_id: Optional[str]
    proof_id: Optional[str]
    escrow_hold_id: Optional[int]
    mined_insights: list[dict[str, Any]]
    audit_findings: list[dict[str, Any]]
    events_count: int
    error: Optional[str]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> M2ScenarioResult:
        return cls(
            scenario_id=data.get("scenario_id", ""),
            human_goal=data.get("human_goal", ""),
            success=bool(data.get("success", False)),
            intent_ids=data.get("intent_ids", []),
            contract_id=data.get("contract_id"),
            proof_id=data.get("proof_id"),
            escrow_hold_id=data.get("escrow_hold_id"),
            mined_insights=data.get("mined_insights", []),
            audit_findings=data.get("audit_findings", []),
            events_count=int(data.get("events_count", 0)),
            error=data.get("error"),
            created_at=data.get("created_at", ""),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _deadline_iso(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class M2EndToEndSubstrateScenario:
    """Run a human goal through the full substrate pipeline."""

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        intent_store: IntentCellStore,
        contract_store: ContractStore,
        agent_port: AgentPort,
        escrow_ledger: EscrowLedger,
        verifier_mesh: VerifierMesh,
        proof_review_queue: ProofReviewQueue,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._intent_store = intent_store
        self._contract_store = contract_store
        self._agent_port = agent_port
        self._escrow_ledger = escrow_ledger
        self._verifier_mesh = verifier_mesh
        self._proof_review_queue = proof_review_queue

    def run(self, config: M2ScenarioConfig) -> M2ScenarioResult:
        scenario_id = _generate_id()
        intent_ids: list[str] = []
        contract_id: Optional[str] = None
        proof_id: Optional[str] = None
        escrow_hold_id: Optional[int] = None
        mined_insights: list[dict[str, Any]] = []
        audit_findings: list[dict[str, Any]] = []
        error: Optional[str] = None

        try:
            # ---------- 1. authority gate ----------
            decision = self._wallet.authorize_action(
                grant_id=config.grant_id,
                action=Action(kind="scenario:run", target_id="m2_end_to_end"),
                adapter_name="m2_scenario",
            )
            if not decision.allowed:
                raise AccessDeniedError(decision.reason)

            # ---------- 2. intent graph ----------
            main = self._intent_store.create(
                owner="human",
                goal=config.human_goal,
                intent_id=f"m2-main-{_generate_id()}",
            )
            self._intent_store.transition(main.intent_id, "active", "scenario start")
            intent_ids.append(main.intent_id)

            for task in config.work_plan:
                sub = self._intent_store.create(
                    owner=main.intent_id,
                    goal=task,
                    intent_id=f"m2-sub-{_generate_id()}",
                )
                intent_ids.append(sub.intent_id)

            # ---------- 3. agent delegation ----------
            agent_a = "agent-alpha"
            agent_b = "agent-beta"
            secret = b"m2-scenario-secret-0123456789ab"
            self._agent_port.register_agent(agent_a, secret)
            self._agent_port.register_agent(agent_b, secret)
            self._ensure_demo_escrow_accounts(agent_a, agent_b, buyer_balance=10000)

            # ---------- 4. work pack (contract) ----------
            task = config.work_plan[0] if config.work_plan else "default task"
            contract = self._contract_store.create_draft(
                requester_id=agent_a,
                provider_id=agent_b,
                task=task,
                price=10.0,
                authority_grant_id=config.grant_id,
                verifier=config.verifier_spec.verifier_id,
                deadline=_deadline_iso(config.deadline_seconds),
            )
            contract = self._contract_store.offer(contract.contract_id)
            contract = self._contract_store.accept(contract.contract_id)
            contract = self._contract_store.start(contract.contract_id)
            contract_id = contract.contract_id

            # escrow hold (fake credits, 10.00 -> 1000 micro-units)
            hold = self._escrow_ledger.hold(
                buyer=agent_a,
                seller=agent_b,
                amount=1000,
                ref=f"contract:{contract_id}",
            )
            escrow_hold_id = hold.hold_id

            # ---------- 5. proof ----------
            proof = create_proof(claim=f"Proof for: {task}", scope_kind="commit")
            ev = Evidence(
                description="stdout",
                data={"stdout": "task completed successfully"},
            )
            proof.add_evidence(ev)
            proof.start_verification()

            verifier_run = self._verifier_mesh.run(config.verifier_spec.verifier_id)
            if verifier_run.passed:
                proof.mark_passed()
                proof.add_verifier_result(
                    VerifierResult(
                        verifier_id=config.verifier_spec.verifier_id,
                        passed=True,
                        confidence=0.95,
                        details={"run_id": verifier_run.run_id},
                    )
                )
                self._proof_review_queue.enqueue(proof, priority=1)
                self._ledger.append(
                    event_type="proof.verified",
                    actor_id=agent_b,
                    intent_id=main.intent_id,
                    object_ref=f"ai://proof/{proof.proof_id}",
                    authority_ref=config.grant_id,
                    evidence={"proof_id": proof.proof_id, "confidence": proof.confidence},
                    before_state={"state": "verifying"},
                    after_state={"state": "passed"},
                    verifier=config.verifier_spec.verifier_id,
                    passed=True,
                )
                proof_id = proof.proof_id
                self._contract_store.submit_proof(
                    contract_id,
                    {
                        "proof_id": proof.proof_id,
                        "claim": proof.claim,
                        "verifier_id": config.verifier_spec.verifier_id,
                        "verifier_run_id": verifier_run.run_id,
                    },
                    passed=True,
                )
                self._contract_store.mark_verified(contract_id)
            else:
                proof.mark_failed()
                self._ledger.append(
                    event_type="proof.failed",
                    actor_id=agent_b,
                    intent_id=main.intent_id,
                    object_ref=f"ai://proof/{proof.proof_id}",
                    authority_ref=config.grant_id,
                    evidence={"proof_id": proof.proof_id, "confidence": 0.0},
                    before_state={"state": "verifying"},
                    after_state={"state": "failed"},
                    verifier=config.verifier_spec.verifier_id,
                    passed=False,
                )
                raise ScenarioFailedError("Verifier did not pass")

            # ---------- 6. settlement ----------
            self._escrow_ledger.release(escrow_hold_id)
            self._contract_store.settle(contract_id)

            # ---------- 7. complete intents ----------
            for iid in intent_ids:
                self._intent_store.transition(iid, "completed", reason="scenario done")

            # ---------- 8. memory learning ----------
            miner = CausalMemoryMiner(self._ledger)
            mined = miner.summarize()
            mined_insights = [asdict(m) for m in mined]

            # ---------- 9. audit export ----------
            authority_report = audit_wallet(self._wallet)
            audit_findings = [asdict(f) for f in authority_report.findings]

            return M2ScenarioResult(
                scenario_id=scenario_id,
                human_goal=config.human_goal,
                success=True,
                intent_ids=intent_ids,
                contract_id=contract_id,
                proof_id=proof_id,
                escrow_hold_id=escrow_hold_id,
                mined_insights=mined_insights,
                audit_findings=audit_findings,
                events_count=len(self._ledger.replay()),
                error=None,
                created_at=_now_iso(),
            )

        except (AccessDeniedError, ScenarioFailedError, Exception) as exc:
            error = str(exc)

        return M2ScenarioResult(
            scenario_id=scenario_id,
            human_goal=config.human_goal,
            success=False,
            intent_ids=intent_ids,
            contract_id=contract_id,
            proof_id=proof_id,
            escrow_hold_id=escrow_hold_id,
            mined_insights=mined_insights,
            audit_findings=audit_findings,
            events_count=len(self._ledger.replay()),
            error=error,
            created_at=_now_iso(),
        )

    def _ensure_demo_escrow_accounts(
        self,
        buyer: str,
        seller: str,
        *,
        buyer_balance: int,
    ) -> None:
        """Create demo escrow accounts when the scenario owns a fresh ledger."""
        try:
            self._escrow_ledger.balance(buyer)
        except ValueError:
            self._escrow_ledger.create_account(buyer, buyer_balance)

        try:
            self._escrow_ledger.balance(seller)
        except ValueError:
            self._escrow_ledger.create_account(seller, 0)
