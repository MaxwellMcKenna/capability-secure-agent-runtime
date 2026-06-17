"""
Tests for end-to-end mission suite module.

Verifies success, authority denial, failure due to missing verifier,
failing work command, and serialization roundtrips.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.causal_memory_graph import CausalMemoryGraph
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner
from agent_environment_lab.ai_native.command_model import CommandModel
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol
from agent_environment_lab.ai_native.constraint_field import ConstraintField
from agent_environment_lab.ai_native.end_to_end_mission_suite import (
    MissionSuite,
    MissionPhase,
    MissionRun,
)
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.market_risk import RiskEngine
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.proof_review_queue import ProofReviewQueue
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec


# ---------------------------------------------------------------------------
# Helpers / Fixtures
# ---------------------------------------------------------------------------

def _create_command_model(
    wallet: CapabilityWallet,
    ledger: CausalLedger,
    intent_store: IntentCellStore,
    scheduler: IntentScheduler,
    resource_allocator: ResourceAllocator,
    market: AgentMarket,
    market_clearing: MarketClearingEngine,
    reputation_ledger: ReputationLedger,
    risk_engine: RiskEngine,
    policy_engine: PolicyEngine,
    verifier_mesh: VerifierMesh,
    commit_protocol: CommitProtocol,
    side_effect_gateway: SideEffectGateway,
    command_sandbox: CommandSandbox,
    memory_graph: CausalMemoryGraph,
    memory_miner: CausalMemoryMiner,
    constraint_field: ConstraintField,
) -> CommandModel:
    return CommandModel(
        wallet=wallet,
        ledger=ledger,
        intent_store=intent_store,
        scheduler=scheduler,
        resource_allocator=resource_allocator,
        market=market,
        market_clearing=market_clearing,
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


@pytest.fixture
def wallet():
    return CapabilityWallet(db_path=":memory:")


@pytest.fixture
def ledger():
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def intent_store():
    return IntentCellStore(db_path=":memory:")


@pytest.fixture
def scheduler():
    return IntentScheduler(db_path=":memory:")


@pytest.fixture
def resource_allocator():
    return ResourceAllocator(db_path=":memory:")


@pytest.fixture
def market():
    return AgentMarket(db_path=":memory:")


@pytest.fixture
def reputation_ledger():
    return ReputationLedger(db_path=":memory:")


@pytest.fixture
def market_clearing(market, reputation_ledger):
    return MarketClearingEngine(
        agent_market=market, reputation_ledger=reputation_ledger, db_path=":memory:"
    )


@pytest.fixture
def risk_engine():
    return RiskEngine(db_path=":memory:")


@pytest.fixture
def policy_engine():
    return PolicyEngine(db_path=":memory:")


@pytest.fixture
def verifier_mesh():
    vm = VerifierMesh(db_path=":memory:")
    # Register a default static verifier that always passes
    vm.register(
        VerifierSpec(
            verifier_id="default-verifier",
            name="DefaultPassVerifier",
            verifier_type="static_check",
            check_data="true",
        )
    )
    return vm


@pytest.fixture
def commit_protocol(verifier_mesh):
    return CommitProtocol(db_path=":memory:", verifier_mesh=verifier_mesh)


@pytest.fixture
def side_effect_gateway(wallet, ledger):
    return SideEffectGateway(wallet=wallet, ledger=ledger)


@pytest.fixture
def command_sandbox():
    return CommandSandbox()


@pytest.fixture
def memory_graph():
    return CausalMemoryGraph()


@pytest.fixture
def memory_miner(ledger):
    return CausalMemoryMiner(ledger)


@pytest.fixture
def constraint_field():
    return ConstraintField(db_path=":memory:")


@pytest.fixture
def full_command_model(
    wallet,
    ledger,
    intent_store,
    scheduler,
    resource_allocator,
    market,
    market_clearing,
    reputation_ledger,
    risk_engine,
    policy_engine,
    verifier_mesh,
    commit_protocol,
    side_effect_gateway,
    command_sandbox,
    memory_graph,
    memory_miner,
    constraint_field,
):
    return _create_command_model(
        wallet=wallet,
        ledger=ledger,
        intent_store=intent_store,
        scheduler=scheduler,
        resource_allocator=resource_allocator,
        market=market,
        market_clearing=market_clearing,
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


@pytest.fixture
def proof_review_queue():
    return ProofReviewQueue(db_path=":memory:")


@pytest.fixture
def valid_grant(wallet):
    return wallet.issue_for_intent(
        intent_id="mission-intent",
        subject="human",
        allowed_actions=[
            "intent:add_intent",    # for add_intent_to_mission
            "intent:start",
            "command:execute",      # for work
            "proof:verify",
            "commit:propose",
            "commit:evaluate",      # not directly checked, but not needed
            "commit:execute",
        ],
        ttl_seconds=3600,
    )


@pytest.fixture
def suite(full_command_model, proof_review_queue):
    return MissionSuite(
        command_model=full_command_model,
        proof_review_queue=proof_review_queue,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMissionSuccess:
    def test_successful_mission_run(self, suite, valid_grant):
        run = suite.run(
            goal="greet the world",
            grant_id=valid_grant.grant_id,
            work_command=["echo", "hello world"],
            verifier_id="default-verifier",
        )
        assert run.phase == MissionPhase.COMPLETED.value, f"Failed with error: {run.error}"
        assert len(run.intents) == 1
        assert run.work_result is not None
        assert "hello world" in run.work_result
        assert run.proof_id is not None
        assert run.commit_record_id is not None
        assert run.review_item_id is not None


class TestAuthorityDenial:
    def test_denied_no_grant(self, suite):
        run = suite.run(goal="any", grant_id="nonexistent")
        assert run.phase == MissionPhase.FAILED.value
        assert "no grant_id provided" in run.error.lower()

    def test_denied_insufficient_actions(self, suite, wallet):
        # Grant without 'intent:add_intent'
        limited = wallet.issue_for_intent(
            intent_id="mission-intent",
            subject="human",
            allowed_actions=["read"],
            ttl_seconds=60,
        )
        run = suite.run(goal="any", grant_id=limited.grant_id)
        assert run.phase == MissionPhase.FAILED.value
        assert "authority denied" in run.error.lower()


class TestMissingVerifier:
    def test_missing_verifier_fails(self, suite, valid_grant):
        run = suite.run(
            goal="some goal",
            grant_id=valid_grant.grant_id,
            verifier_id="nonexistent-verifier",
        )
        assert run.phase == MissionPhase.FAILED.value
        assert "not found" in run.error.lower()


class TestWorkFailure:
    def test_failing_command_yields_failure(self, suite, valid_grant):
        run = suite.run(
            goal="fail",
            grant_id=valid_grant.grant_id,
            work_command=["false"],  # returns non-zero
        )
        assert run.phase == MissionPhase.FAILED.value
        assert "returned" in run.error.lower()


class TestSerialization:
    def test_mission_run_serialization_roundtrip(self):
        run = MissionRun(
            mission_id="m1",
            goal="test",
            phase=MissionPhase.COMPLETED.value,
            intents=["i1"],
            work_result="ok",
            proof_id="p1",
            commit_record_id="c1",
            review_item_id="r1",
            error=None,
        )
        data = run.to_dict()
        restored = MissionRun.from_dict(data)
        assert restored.mission_id == "m1"
        assert restored.goal == "test"
        assert restored.phase == MissionPhase.COMPLETED.value
        assert restored.intents == ["i1"]
        assert restored.work_result == "ok"
        assert restored.proof_id == "p1"
        assert restored.commit_record_id == "c1"
        assert restored.review_item_id == "r1"
        assert restored.error is None

    def test_failed_run_serialization(self):
        run = MissionRun(
            mission_id="m2",
            goal="fail",
            phase=MissionPhase.FAILED.value,
            error="Authorisation denied",
        )
        data = run.to_dict()
        restored = MissionRun.from_dict(data)
        assert restored.phase == MissionPhase.FAILED.value
        assert restored.error == "Authorisation denied"


class TestCommitWithoutBranch:
    def test_commit_with_auto_created_branch(self, suite, valid_grant):
        # exercise the auto-created branch and commit destination
        run = suite.run(
            goal="commit test",
            grant_id=valid_grant.grant_id,
            work_command=["echo", "success"],
            verifier_id="default-verifier",
        )
        assert run.phase == MissionPhase.COMPLETED.value
