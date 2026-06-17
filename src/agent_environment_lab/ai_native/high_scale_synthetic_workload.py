"""
High-scale synthetic workload generator for AI-native substrate.

Generates many intents, agents, capsules, contracts, peers, events, proofs,
and simulates resource allocation, scheduling, routing, and state transitions.
"""

from __future__ import annotations

import uuid
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Existing AI-native modules
from agent_environment_lab.ai_native.intent_cell import IntentCellStore, IntentCell
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore, StateCapsule
from agent_environment_lab.ai_native.contract import ContractStore, Contract
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    ResourceBudget,
    ResourceAllocation,
)
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler, SchedulerEntry, RetryStrategy
from agent_environment_lab.ai_native.agent_execution_actor import AgentExecutionActor, AgentExecutionRecord
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    create_proof,
    VerifierResult,
)
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, AgentCard, create_card
from agent_environment_lab.ai_native.reputation import ReputationLedger, ReputationRecord
from agent_environment_lab.ai_native.market import AgentMarket, MarketListing
from agent_environment_lab.ai_native.escrow import EscrowLedger, EscrowHold
from agent_environment_lab.ai_native.dispute import DisputeResolver, DisputeCase
from agent_environment_lab.ai_native.attention_scheduler import (
    AttentionScheduler,
    AttentionItem,
    AttentionDecision,
)
from agent_environment_lab.ai_native.mesh_router import (
    MeshRouter,
    RouteRequest,
    RouteCandidate,
    RouteDecision,
)
from agent_environment_lab.ai_native.cost_model import CostModel
from agent_environment_lab.ai_native.capsule_transfer import (
    CapsuleTransferService,
    CapsuleTransferRequest,
)
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestationStore,
    create_attestation,
    compute_state_hash,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.constraint_field import (
    ConstraintField,
    ConstraintRule,
    ConstraintContext,
    ConstraintDecision,
)
from agent_environment_lab.ai_native.commit_protocol import (
    CommitProtocol,
    CommitProposal,
    CommitDecision,
    CommitRecord,
)
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Workload statistics
# ---------------------------------------------------------------------------


@dataclass
class WorkloadStats:
    total_intents: int = 0
    total_agents: int = 0
    total_capsules: int = 0
    total_contracts: int = 0
    total_peers: int = 0
    total_events: int = 0
    total_allocations: int = 0
    total_transfers: int = 0
    total_routes: int = 0
    budget_errors: int = 0
    execution_failures: int = 0
    contract_failures: int = 0
    disputes_opened: int = 0


# ---------------------------------------------------------------------------
# HighScaleWorkload
# ---------------------------------------------------------------------------


class HighScaleWorkload:
    """Generates and runs a high-scale synthetic workload across the AI-native substrate."""

    def __init__(
        self,
        db_path: str = ":memory:",
        seed: int = 42,
    ) -> None:
        self._seed = seed
        self._rng = random.Random(seed)
        self._db_path = db_path

        # Init all stores/infrastructure
        self.intent_store = IntentCellStore(db_path)
        self.capsule_store = StateCapsuleStore(db_path)
        self.contract_store = ContractStore(db_path)
        self.ledger = CausalLedger(db_path)
        self.resource_allocator = ResourceAllocator(db_path)
        self.scheduler = IntentScheduler(db_path)
        self.execution_actor = AgentExecutionActor(
            db_path,
            policy_evaluator=self._always_allow_policy,
            capability_authorizer=self._always_allow_capability,
        )
        self.peer_registry = PeerRegistry(db_path)
        self.reputation_ledger = ReputationLedger(db_path)
        self.agent_market = AgentMarket(db_path)
        self.escrow = EscrowLedger(db_path)
        self.dispute_resolver = DisputeResolver(db_path)
        self.attention_scheduler = AttentionScheduler(db_path)
        self.mesh_router = MeshRouter(
            self.peer_registry,
            self.reputation_ledger,
            self.agent_market,
            db_path,
        )
        self.transport = InProcessAgentTransport()
        self.agent_port = AgentPort(transport=self.transport)
        self.capsule_transfer = CapsuleTransferService(self.capsule_store, self.agent_port)
        self.verifier_mesh = VerifierMesh(db_path)
        self.attestation_store = VerifierAttestationStore(db_path)
        self.constraint_field = ConstraintField(db_path)
        self.commit_protocol = CommitProtocol(db_path)
        self.shadow_world = ShadowWorld()
        self.instrument_registry = InstrumentRegistry(db_path)
        self.market_clearing = MarketClearingEngine(db_path)

        self.agent_port.register_agent("system", b"sys-secret")

        # Storage for generated entities
        self.intents: List[IntentCell] = []
        self.agents: List[AgentExecutionRecord] = []
        self.capsules: List[StateCapsule] = []
        self.contracts: List[Contract] = []
        self.peers: List[AgentCard] = []
        self.proofs: List[Proof] = []
        self.allocations: List[ResourceAllocation] = []

        self.stats = WorkloadStats()

    def _always_allow_policy(self, policy_ref: str, context: dict) -> bool:
        return True

    def _always_allow_capability(self, capability_ref: str, action: str, context: dict) -> bool:
        return True

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _random_goal(self) -> str:
        goals = [
            "analyze data", "train model", "generate report",
            "optimize pipeline", "sync repositories", "audit security",
            "manage inventory", "process payments", "schedule tasks",
            "monitor health", "deploy service", "scale cluster",
            "translate text", "summarize document", "classify intent",
            "predict outcome", "recommend items", "detect anomalies",
        ]
        return self._rng.choice(goals)

    def generate_intents(self, count: int, owner_prefix: str = "agent") -> None:
        for i in range(count):
            owner = f"{owner_prefix}-{self._rng.randint(0, max(1, count // 10) - 1)}"
            goal = self._random_goal()
            budget = self._rng.uniform(10.0, 1000.0)
            intent = self.intent_store.create(owner=owner, goal=goal, budget=budget)
            self.resource_allocator.set_budget(intent.intent_id, "money_credits", budget)
            priority = self._rng.randint(0, 100)
            self.scheduler.register(intent.intent_id, priority=priority)
            self.intents.append(intent)
            self.ledger.append(
                event_type="workload.intent_created",
                actor_id="system",
                intent_id=intent.intent_id,
                object_ref=f"ai://intent/{intent.intent_id}",
                authority_ref="system",
                evidence={"goal": goal, "owner": owner},
            )
        self.stats.total_intents += count

    def generate_agents(self, count: int) -> None:
        for i in range(count):
            agent_id = f"exec-agent-{i}"
            record = self.execution_actor.create_execution(
                agent_id=agent_id,
                intent_id=self.intents[i % len(self.intents)].intent_id,
                capability_refs=["any"],
            )
            self.agents.append(record)
            self.ledger.append(
                event_type="workload.agent_created",
                actor_id="system",
                intent_id=record.intent_id,
                object_ref=f"ai://agent/{record.agent_id}",
                authority_ref="system",
                evidence={"execution_id": record.execution_id},
            )
        self.stats.total_agents += count

    def generate_capsules(self, count: int) -> None:
        for i in range(count):
            owner = f"agent-{self._rng.randint(0, max(1, len(self.intents) - 1))}"
            title = f"Synthetic Capsule {i}"
            capsule = self.capsule_store.create(owner=owner, title=title)
            # Add some random artifact
            self.capsule_store.attach_artifact(capsule.capsule_id, "data", {"value": self._rng.random()})
            self.capsules.append(capsule)
            self.ledger.append(
                event_type="workload.capsule_created",
                actor_id="system",
                intent_id="",
                object_ref=f"ai://capsule/{capsule.capsule_id}",
                authority_ref="system",
                evidence={"title": title},
            )
        self.stats.total_capsules += count

    def generate_contracts(self, count: int) -> None:
        for i in range(count):
            requester = self._rng.choice(self.intents).intent_id if self.intents else "default-requester"
            provider = self._rng.choice(self.intents).intent_id if self.intents else "default-provider"
            task = f"Task {i}: {self._random_goal()}"
            price = self._rng.uniform(1.0, 100.0)
            contract = self.contract_store.create_draft(
                requester_id=requester,
                provider_id=provider,
                task=task,
                price=price,
            )
            self.contracts.append(contract)
            self.ledger.append(
                event_type="workload.contract_created",
                actor_id="system",
                intent_id=requester,
                object_ref=f"ai://contract/{contract.contract_id}",
                authority_ref="system",
                evidence={"task": task, "price": price},
            )
        self.stats.total_contracts += count

    def generate_peers(self, count: int) -> None:
        for i in range(count):
            card = create_card(
                agent_id=f"peer-{i}",
                display_name=f"Peer {i}",
                endpoint=f"local://peer-{i}",
                capabilities=[f"cap-{self._rng.randint(1,5)}", f"cap-{self._rng.randint(6,10)}"],
            )
            self.peer_registry.publish_card(card)
            self.reputation_ledger.record(card.agent_id, self._rng.uniform(0.0, 1.0))
            self.peers.append(card)
            self.ledger.append(
                event_type="workload.peer_discovered",
                actor_id="system",
                intent_id="",
                object_ref=f"ai://agent/{card.agent_id}",
                authority_ref="system",
                evidence={"endpoint": card.endpoint},
            )
        self.stats.total_peers += count

    # ------------------------------------------------------------------
    # Workload execution
    # ------------------------------------------------------------------

    def execute_workload(self, steps: int = 100) -> None:
        """Run a synthetic workload of specified steps, randomly performing operations."""
        for _ in range(steps):
            action = self._rng.choice([
                self._allocate_resource,
                self._transition_scheduler,
                self._run_agent,
                self._transfer_capsule,
                self._advance_contract,
                self._submit_proof,
                self._route_request,
                self._create_attention_item,
                self._open_dispute,
            ])
            try:
                action()
            except Exception as e:
                self.ledger.append(
                    event_type="workload.error",
                    actor_id="system",
                    intent_id="",
                    object_ref="",
                    authority_ref="system",
                    evidence={"error": str(e)},
                )

    def _allocate_resource(self) -> None:
        if not self.intents:
            return
        intent = self._rng.choice(self.intents)
        res_type = self._rng.choice(["money_credits", "model_calls", "cpu_time", "storage"])
        amount = self._rng.uniform(0.5, 50.0)
        try:
            alloc = self.resource_allocator.allocate(
                intent.intent_id, res_type, amount, metadata={"workload": True}
            )
            self.allocations.append(alloc)
            self.stats.total_allocations += 1
        except Exception:
            self.stats.budget_errors += 1

    def _transition_scheduler(self) -> None:
        if not self.intents:
            return
        intent = self._rng.choice(self.intents)
        entry = self.scheduler.get(intent.intent_id)
        if not entry:
            return
        if entry.status == "pending":
            self.scheduler.start(intent.intent_id, "workload step")
        elif entry.status == "running":
            if self._rng.random() < 0.3:
                self.scheduler.complete(intent.intent_id, "completed by workload")
            else:
                self.scheduler.pause(intent.intent_id, "paused")
        elif entry.status == "paused":
            self.scheduler.resume(intent.intent_id, "resumed")
        elif entry.status in ("failed", "retrying"):
            self.scheduler.retry(intent.intent_id, "retry from workload")

    def _run_agent(self) -> None:
        if not self.agents:
            return
        agent = self._rng.choice(self.agents)
        if agent.state == "pending":
            self.execution_actor.start(agent.execution_id, context={"workload": True})
        elif agent.state == "running":
            self.execution_actor.complete(agent.execution_id, "workload complete")
        elif agent.state == "failed":
            self.execution_actor.fail(agent.execution_id, "workload fail")
        else:
            # Already terminal, do nothing
            pass

    def _transfer_capsule(self) -> None:
        if len(self.capsules) < 2:
            return
        capsule_id = self._rng.choice(self.capsules).capsule_id
        sender = "agent-0"
        recipient = "agent-1"
        result = self.capsule_transfer.send_capsule(capsule_id, sender, recipient)
        self.stats.total_transfers += 1
        self.ledger.append(
            event_type="workload.capsule_transferred",
            actor_id=sender,
            intent_id="",
            object_ref=f"ai://capsule/{capsule_id}",
            authority_ref="system",
            evidence={"success": result.success, "message": result.message},
        )

    def _advance_contract(self) -> None:
        if not self.contracts:
            return
        contract = self._rng.choice(self.contracts)
        transitions = {
            "draft": [self.contract_store.offer],
            "offered": [self.contract_store.accept],
            "accepted": [self.contract_store.start],
            "running": [self.contract_store.submit_proof, self.contract_store.fail, self.contract_store.dispute],
            "proof_submitted": [self.contract_store.mark_verified],
            "verified": [self.contract_store.settle],
        }
        current_state = contract.state
        if current_state in transitions:
            action = self._rng.choice(transitions[current_state])
            try:
                if action == self.contract_store.submit_proof:
                    proof = {"data": "synthetic proof", "timestamp": time.time()}
                    action(contract.contract_id, proof, passed=True)
                elif action in (self.contract_store.fail, self.contract_store.dispute):
                    action(contract.contract_id)
                else:
                    action(contract.contract_id)
            except Exception:
                self.stats.contract_failures += 1

    def _submit_proof(self) -> None:
        if not self.agents:
            return
        agent = self._rng.choice(self.agents)
        proof = create_proof(
            claim=f"Agent {agent.agent_id} completed intent",
            scope_kind="verification",
        )
        proof.start_verification()
        verifier_result = VerifierResult(
            verifier_id=_generate_id(),
            passed=True,
            confidence=0.9,
            details={"workload": True},
        )
        proof.add_verifier_result(verifier_result)
        proof.mark_passed()
        self.proofs.append(proof)
        self.ledger.append(
            event_type="workload.proof_submitted",
            actor_id="system",
            intent_id=agent.intent_id,
            object_ref=f"ai://agent/{agent.agent_id}",
            authority_ref="system",
            evidence={"proof_id": proof.proof_id, "passed": True},
        )

    def _route_request(self) -> None:
        if not self.peers:
            return
        req = RouteRequest(required_capability="cap-1")
        decision = self.mesh_router.route(req)
        self.stats.total_routes += 1
        self.ledger.append(
            event_type="workload.route_decision",
            actor_id="system",
            intent_id="",
            object_ref="",
            authority_ref="system",
            evidence={"accepted": decision.accepted, "reason": decision.reason},
        )

    def _create_attention_item(self) -> None:
        item = AttentionItem(
            item_id=_generate_id(),
            title="workload attention",
            description="Synthetic attend",
            queue="human",
            priority=self._rng.randint(0, 100),
        )
        decision = self.attention_scheduler.submit(item)
        self.ledger.append(
            event_type="workload.attention_item",
            actor_id="system",
            intent_id="",
            object_ref="",
            authority_ref="system",
            evidence={"item_id": item.item_id, "scheduled": decision.scheduled},
        )

    def _open_dispute(self) -> None:
        if not self.contracts:
            return
        contract = self._rng.choice(self.contracts)
        if contract.state in ("disputed", "settled"):
            return
        case = self.dispute_resolver.open_case(
            ref=contract.contract_id,
            claimant=contract.requester_id,
            respondent=contract.provider_id,
            claim=f"Dispute over contract {contract.contract_id}",
        )
        self.stats.disputes_opened += 1
        self.ledger.append(
            event_type="workload.dispute_opened",
            actor_id="system",
            intent_id="",
            object_ref=f"ai://contract/{contract.contract_id}",
            authority_ref="system",
            evidence={"case_id": case.case_id},
        )

    # ------------------------------------------------------------------
    # Statistics and reporting
    # ------------------------------------------------------------------

    def collect_stats(self) -> WorkloadStats:
        self.stats.total_events = len(self.ledger.replay())
        return self.stats

    def export_stats_dict(self) -> Dict[str, Any]:
        self.collect_stats()
        return {
            "total_intents": self.stats.total_intents,
            "total_agents": self.stats.total_agents,
            "total_capsules": self.stats.total_capsules,
            "total_contracts": self.stats.total_contracts,
            "total_peers": self.stats.total_peers,
            "total_events": self.stats.total_events,
            "total_allocations": self.stats.total_allocations,
            "total_transfers": self.stats.total_transfers,
            "total_routes": self.stats.total_routes,
            "budget_errors": self.stats.budget_errors,
            "execution_failures": self.stats.execution_failures,
            "contract_failures": self.stats.contract_failures,
            "disputes_opened": self.stats.disputes_opened,
        }

    def close(self) -> None:
        """Close all underlying resources."""
        self.intent_store.close()
        self.capsule_store.close()
        self.contract_store.close()
        self.ledger.close()
        self.resource_allocator.close()
        self.scheduler.close()
        self.execution_actor.close()
        self.peer_registry.close()
        self.reputation_ledger.close()
        self.agent_market.close()
        self.escrow.close()
        self.dispute_resolver.close()
        self.attention_scheduler.close()
        self.mesh_router.close()
        self.verifier_mesh.close()
        self.attestation_store.close()
        self.commit_protocol.close()
        self.instrument_registry.close()
        self.market_clearing.close()
        # Optional resources that may or may not have close() methods
        for obj in [self.constraint_field]:
            try:
                obj.close()
            except AttributeError:
                pass
