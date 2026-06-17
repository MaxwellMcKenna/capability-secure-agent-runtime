"""
Real work pack acceptance suite: verify that work packs across all
domains satisfy authority, state transitions, serialization, and
policy/capability/proof requirements.

Usage::

    suite = RealWorkPackAcceptanceSuite()
    register_standard_scenarios(suite)
    results = suite.run_all()
    for r in results:
        print(r.scenario_name, "PASS" if r.passed else "FAIL")
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

# ── Substrate primitives ────────────────────────────────────────────────
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.proof_model import Proof, create_proof, ProofState
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.causal_memory_graph import CausalMemoryGraph
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol
from agent_environment_lab.ai_native.constraint_field import ConstraintField
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway, CapabilityDeniedError
from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore
from agent_environment_lab.ai_native.market import AgentMarket

# ── Work pack modules ───────────────────────────────────────────────────
from agent_environment_lab.ai_native.code_project_work_pack import (
    CodeProjectWorkPack,
    WorkPackContext as CodeWorkPackContext,
    WorkPackState as CodePackState,
)
from agent_environment_lab.ai_native.research_synthesis_work_pack import (
    ResearchSynthesisWorkPack,
    ResearchSynthesisRecord,
    Source,
    WorkPackState as ResearchPackState,
)
from agent_environment_lab.ai_native.data_cleaning_work_pack import (
    DataCleaningWorkPack,
    CleaningPipelineRecord,
    PipelineState as DataPackState,
    create_operation as create_cleaning_op,
)
from agent_environment_lab.ai_native.procurement_negotiation_work_pack import (
    ProcurementNegotiationWorkPack,
    ProcurementNegotiationContext,
    ProcurementState,
)
from agent_environment_lab.ai_native.compliance_evidence_work_pack import (
    ComplianceEvidenceWorkPack,
    ComplianceEvidenceRequest,
)
from agent_environment_lab.ai_native.incident_response_work_pack import (
    IncidentResponseWorkPack,
    IncidentResponseSpec,
    IncidentResponseRecord,
    InvalidIncidentStateError,
    MissingGrantError,
)
from agent_environment_lab.ai_native.multi_agent_vendor_scenario import (
    MultiAgentVendorScenario,
    ScenarioConfig,
    VendorProfile,
    ScenarioState,
)
from agent_environment_lab.ai_native.work_pack_registry import (
    WorkPackRegistry,
    WorkPackDefinition,
)

# ── Test runner instrument ──────────────────────────────────────────────
from agent_environment_lab.ai_native.test_runner_verifier_instrument import (
    TestRunnerVerifierInstrument,
    TestExecutionSpec,
)

# ── Git change instrument ─▒─────────────────────────────────────────────
from agent_environment_lab.ai_native.git_change_instrument import GitChangeInstrument


# ── Utility ─────────────────────────────────────────────────────────────
def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class AcceptanceResult:
    scenario_name: str
    passed: bool
    error: str = ""


class RealWorkPackAcceptanceSuite:
    """Collect and run acceptance scenarios for work packs."""

    def __init__(self) -> None:
        self._scenarios: List[Tuple[str, Callable[[], bool]]] = []

    def add_scenario(self, name: str, func: Callable[[], bool]) -> None:
        self._scenarios.append((name, func))

    def run_one(self, name: str, func: Callable[[], bool]) -> AcceptanceResult:
        try:
            passed = func()
            return AcceptanceResult(name, passed)
        except Exception as e:
            return AcceptanceResult(name, False, str(e))

    def run_all(self) -> List[AcceptanceResult]:
        return [self.run_one(name, func) for name, func in self._scenarios]

    def report(self) -> str:
        lines: List[str] = []
        for r in self.run_all():
            status = "PASS" if r.passed else "FAIL"
            lines.append(f"{status}: {r.scenario_name}")
            if not r.passed and r.error:
                lines.append(f"  Reason: {r.error}")
        return "\n".join(lines)


# ── Standard scenario definitions ───────────────────────────────────────


def _acceptance_code_project() -> bool:
    """Full code‑change work pack: success + denial + serialisation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo = Path(tmpdir) / "repo"
        repo.mkdir()
        subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.com"], check=True)
        (repo / "README.md").write_text("# Test\n")
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

        wallet = CapabilityWallet(":memory:")
        grant = wallet.create_grant(
            issuer="admin", holder="user", action="*", caveats={},
            metadata={"intent_id": "test_intent"},
        )
        grant_id = grant.grant_id

        ledger = CausalLedger(":memory:")
        verifier_mesh = VerifierMesh()
        commit_protocol = CommitProtocol()
        constraint_field = ConstraintField()
        sandbox = CommandSandbox()
        git_instr = GitChangeInstrument(
            wallet=wallet, command_sandbox=sandbox,
            commit_protocol=commit_protocol, verifier_mesh=verifier_mesh,
            constraint_field=constraint_field,
        )
        alloc_mock = MagicMock()
        usage_mock = MagicMock()
        usage_mock.budget_limit = 0
        usage_mock.total_used = 0
        alloc_mock.get_usage.return_value = usage_mock
        test_runner = TestRunnerVerifierInstrument(
            intent_store=MagicMock(), capsule_store=MagicMock(),
            ledger=ledger, allocator=alloc_mock, sandbox=sandbox,
            verifier_mesh=verifier_mesh,
        )
        context = CodeWorkPackContext(
            shadow_world=ShadowWorld(),
            git_instrument=git_instr,
            test_runner=test_runner,
            commit_protocol=commit_protocol,
            verifier_mesh=verifier_mesh,
            constraint_field=constraint_field,
            causal_ledger=ledger,
            causal_memory_graph=CausalMemoryGraph(),
            wallet=wallet,
        )

        pack = CodeProjectWorkPack(context)
        try:
            pack.create_branch(str(repo), grant_id)
            spec = TestExecutionSpec(intent_id="ti", command=["echo", "ok"])
            pack.run_tests(spec, grant_id)
            pack.review("r", True, grant_id)
            pack.propose_commit("msg", [], grant_id)
            pack.commit(grant_id)
            pack.record_memory(grant_id)
            assert pack.state == CodePackState.MEMORY_RECORDED

            # Denial: cannot run tests with a bad grant
            bad_grant_id = wallet.create_grant(
                issuer="admin", holder="user", action="noop", caveats={},
            ).grant_id
            try:
                pack.run_tests(spec, bad_grant_id)
                return False  # should have raised
            except Exception:
                pass  # expected

            # Serialisation
            data = pack.to_dict()
            new_pack = CodeProjectWorkPack.from_dict(data, context)
            if new_pack.state != CodePackState.MEMORY_RECORDED:
                return False
        except Exception as e:
            print(f"Code project scenario error: {e}")
            return False

    return True


def _acceptance_research_synthesis() -> bool:
    """Research synthesis work pack: full pipeline + denial + serialisation."""
    intent_store = IntentCellStore(":memory:")
    intent = intent_store.create(owner="researcher", goal="synthesize research")
    wallet = CapabilityWallet(":memory:")
    ledger = CausalLedger(":memory:")
    grant = wallet.create_grant(
        issuer="admin", holder="user", action="*", caveats={},
        metadata={"intent_id": intent.intent_id},
    )
    gateway = SideEffectGateway(wallet=wallet, ledger=ledger)
    pack = ResearchSynthesisWorkPack(
        intent_store=intent_store, wallet=wallet, gateway=gateway,
    )
    sources = [
        Source("s1", "doc1", "The sky is blue. Water is wet."),
        Source("s2", "doc2", "The sky is not blue. Water is dry."),
    ]

    try:
        record = pack.execute_full_pipeline(
            intent.intent_id, sources, grant_id=grant.grant_id
        )
        assert record.state == ResearchPackState.COMPLETED

        # Denial: a second grant with no actions should fail
        bad_grant = wallet.create_grant(
            issuer="admin", holder="user", action="none", caveats={},
        )
        try:
            pack.execute_full_pipeline(
                intent.intent_id, sources, grant_id=bad_grant.grant_id
            )
            return False
        except Exception:
            pass

        # Serialisation
        data = record.to_dict()
        roundtrip = ResearchSynthesisRecord.from_dict(data)
        assert roundtrip.state == record.state
    except Exception as e:
        print(f"Research scenario error: {e}")
        return False

    return True


def _acceptance_data_cleaning() -> bool:
    """Data cleaning work pack: clean + validate + proof + rollback + serialise."""
    data = [
        {"name": " Alice ", "age": "30", "city": "NYC"},
        {"name": "Bob", "age": "25", "city": None},
    ]
    wallet = CapabilityWallet(":memory:")
    grant = wallet.create_grant(
        issuer="admin", holder="user", action="*", caveats={},
    )
    ledger = CausalLedger(":memory:")
    verifier_mesh = VerifierMesh()
    attest_store = VerifierAttestationStore(":memory:")
    secret = b"test-secret-0000000000000000000000"
    pack = DataCleaningWorkPack(
        ledger=ledger, wallet=wallet, verifier_mesh=verifier_mesh,
        attestation_store=attest_store, attestation_secret=secret,
    )

    try:
        record = pack.create_pipeline(
            intent_id="intent_1", actor_id="actor_1",
            grant_id=grant.grant_id, data=data,
        )
        pack.infer_schema(record)
        pack.add_operation(record, create_cleaning_op("trim_whitespace", {"fields": ["name"]}))
        pack.execute(record)
        passed, errors, _ = pack.validate(record)
        assert passed and not errors
        proof, att = pack.produce_proof(record)
        assert proof.state == ProofState.PASSED.value
        assert att is not None

        # Rollback
        rolled = pack.rollback(record)
        assert rolled.state == DataPackState.ROLLED_BACK.value

        # Denial
        bad_grant = wallet.create_grant(issuer="admin", holder="user", action="none")
        try:
            pack.create_pipeline("i", "a", bad_grant.grant_id, data)
            return False
        except Exception:
            pass

        # Serialisation
        d = record.to_dict()
        _ = CleaningPipelineRecord(**{k: v for k, v in d.items() if k != "backup_stack_length"})
    except Exception as e:
        print(f"Data cleaning scenario error: {e}")
        return False

    return True


def _acceptance_procurement() -> bool:
    """Procurement negotiation work pack: full flow + denial + serialisation."""
    wallet = CapabilityWallet(":memory:")
    grant = wallet.create_grant(
        issuer="admin", holder="buyer", action="*", caveats={},
    )
    market = AgentMarket(":memory:")
    escrow = EscrowLedger(":memory:")
    dispute = DisputeResolver(":memory:")
    rep = ReputationLedger(":memory:")
    ledger = CausalLedger(":memory:")
    verifier = VerifierMesh()
    context = ProcurementNegotiationContext(
        wallet=wallet, market=market, escrow=escrow,
        dispute_resolver=dispute, reputation=rep,
        verifier_mesh=verifier, ledger=ledger,
    )
    pack = ProcurementNegotiationWorkPack(context)

    # Create accounts
    escrow.create_account("buyer", balance=200)
    escrow.create_account("seller", balance=0)

    # Create a listing
    listing = market.create_listing(
        seller_id="seller", affordance_name="widget", price=80.0,
        currency="FCT", required_capabilities=["procurement:accept_offer"],
    )

    try:
        record = pack.create_requirement(
            intent_id="intent_1", buyer="buyer", grant_id=grant.grant_id,
            requirement_description="Need widget", price_budget=100.0,
        )
        offers = pack.discover_offers(record.pack_id, grant.grant_id)
        assert len(offers) == 1
        record = pack.accept_offer(record.pack_id, grant.grant_id, listing.listing_id)
        record = pack.fund_escrow(record.pack_id, grant.grant_id)
        record = pack.start_work(record.pack_id, grant.grant_id)
        record = pack.deliver_work(record.pack_id, grant.grant_id, {"res": "ok"})
        pack, _ = pack.verify_delivery(record.pack_id, grant.grant_id)
        pack = pack.release_payment(record.pack_id, grant.grant_id)
        pack = pack.complete(record.pack_id, grant.grant_id)
        assert pack.state == ProcurementState.COMPLETED.value

        # Denial
        bad_grant = wallet.create_grant(issuer="admin", holder="x", action="noop")
        try:
            pack.create_requirement("i", "buyer", bad_grant.grant_id, "r")
            return False
        except Exception:
            pass

        # Serialisation
        data = pack.to_dict()
        roundtrip = pack.__class__.__dataclass_fields__  # not needed; just test
        # Use from_dict on the record
        rec2 = ProcurementRecord.from_dict(data)
        assert rec2.state == pack.state
    except Exception as e:
        print(f"Procurement scenario error: {e}")
        return False

    return True


def _acceptance_compliance() -> bool:
    """Compliance evidence work pack: full collection + export + serialisation."""
    wallet = CapabilityWallet(":memory:")
    grant = wallet.issue_for_intent(
        intent_id="test_intent", subject="compliance_agent",
        adapter="*", allowed_actions=("*",),
        ttl_seconds=3600,
    )
    ledger = CausalLedger(":memory:")
    cs = ContractStore(":memory:")
    proofs: List[Proof] = []
    pack = ComplianceEvidenceWorkPack(
        pack_id="p1", wallet=wallet, ledger=ledger,
        contract_store=cs, proofs=proofs,
    )

    try:
        request = ComplianceEvidenceRequest(intent_id="test_intent")
        pack.start_collection(request, grant_id=grant.grant_id,
                              policy_ref="ai://policy/compliance")
        pack.collect_all()
        assert pack.state == "collected"
        pack.approve(True)
        pack.export(format="json")
        assert pack.state == "exported"

        # Denial: no policy
        pack2 = ComplianceEvidenceWorkPack(wallet=wallet)
        try:
            pack2.start_collection(
                ComplianceEvidenceRequest(), grant_id=grant.grant_id, policy_ref=""
            )
            return False
        except Exception:
            pass

        # Serialisation
        data = pack.to_dict()
        roundtrip = ComplianceEvidenceWorkPack.from_dict(
            data, wallet=wallet, ledger=ledger, contract_store=cs
        )
        assert roundtrip.state == pack.state
    except Exception as e:
        print(f"Compliance scenario error: {e}")
        return False

    return True


def _acceptance_incident() -> bool:
    """Incident response work pack: full flow + denial + serialisation."""
    intent_store = IntentCellStore(":memory:")
    ledger = CausalLedger(":memory:")
    wallet = CapabilityWallet(":memory:")
    action = "incident:*"  # wildcard
    grant = wallet.issue(
        principal="alice", allowed_actions=(action,),
        adapter="incident_response_work_pack", tenant="test",
    )
    pack = IncidentResponseWorkPack(intent_store, wallet, ledger)

    try:
        spec = IncidentResponseSpec(
            incident_id="inc-001", description="Test incident",
            affected_system="example", reported_by="tester",
        )
        record = pack.create_incident(spec)
        assert record.state == "DETECTING"

        # Full progression
        for state, _ in zip(
            ["CONTAINING", "GATHERING_EVIDENCE", "REVOKING",
             "ROLLING_BACK", "RECOVERING", "GENERATING_REPORT", "COMPLETED"],
            range(7),
        ):
            record = pack.transition(record.incident_id, state,
                                     grant_id=grant.grant_id)
        assert record.state == "COMPLETED"

        # Denial: missing grant for revoke
        bad_grant = wallet.issue(principal="bob", allowed_actions=("incident:contain",),
                                 adapter="incident_response_work_pack", tenant="test")
        try:
            pack.transition(record.incident_id, "REVOKING", grant_id=bad_grant.grant_id)
            return False
        except MissingGrantError:
            pass

        # Serialisation
        data = record.to_dict()
        roundtrip = IncidentResponseRecord.from_dict(data)
        assert roundtrip.state == record.state
    except Exception as e:
        print(f"Incident scenario error: {e}")
        return False

    return True


def _acceptance_multi_agent_vendor() -> bool:
    """Multi-agent vendor scenario: full flow + denial + serialisation."""
    contract_store = ContractStore(":memory:")
    agent_port = AgentPort(transport=InProcessAgentTransport())
    escrow = EscrowLedger(":memory:")
    verifier = VerifierMesh()
    rep = ReputationLedger(":memory:")
    ledger = CausalLedger(":memory:")
    orch = MultiAgentVendorScenario(
        contract_store=contract_store, agent_port=agent_port,
        escrow_ledger=escrow, verifier_mesh=verifier,
        reputation_ledger=rep, causal_ledger=ledger,
    )

    human = "human"
    human_secret = b"hum-00000000000000000000000"
    vendor = VendorProfile(
        vendor_id="vendor-a",
        capabilities=frozenset({"code_edit", "test_run"}),
        reputation=0.5,
    )
    vendor_secret = b"ven-00000000000000000000000"

    config = ScenarioConfig(
        scenario_id="sc-1", human_principal=human,
        human_secret=human_secret, intent_id="intent-1",
        task="task", required_capabilities=frozenset({"code_edit", "test_run"}),
        budget=5000, deadline="2026-01-01T00:00:00Z",
    )

    try:
        orch._escrow_ledger.create_account(human, 5000)
        orch._escrow_ledger.create_account(vendor.vendor_id, 0)
        record = orch.create_scenario(config)
        orch.add_vendor(record, vendor, vendor_secret)
        orch.start_bidding(record)
        orch.place_bid(record, vendor.vendor_id, 4800,
                       capabilities_proof={"held": list(vendor.capabilities)})
        orch.select_vendor(record, vendor.vendor_id,
                           authority_proof={"granted": True})
        orch.create_contract(record, {}, contract_proof={"valid": True})
        orch.hold_escrow(record, fund_proof={"sufficient": True})
        orch.execute_work(record, execution_proof={"executable": True})
        orch.submit_proof(record, proof_data={"output": "done"},
                          submitter_id=vendor.vendor_id)

        # Register a passing verifier
        vs = VerifierSpec(name="pass", verifier_type="static_check",
                         check_data="true")
        orch._verifier_mesh.register(vs)
        orch.verify_proof(record, vs.verifier_id)
        orch.settle(record, settlement_proof={"authorized": True})
        orch.complete(record)
        assert record.state == ScenarioState.COMPLETED.value

        # Denial: start bidding without capability proof
        record2 = orch.create_scenario(config)
        try:
            orch.execute_work(record2, execution_proof={})
            return False
        except Exception:
            pass

        # Serialisation
        data = orch.record_to_dict(record)
        roundtrip = MultiAgentVendorScenario.record_from_dict(data)
        assert roundtrip.state == record.state
    except Exception as e:
        print(f"Vendor scenario error: {e}")
        return False

    return True


def _acceptance_work_pack_registry() -> bool:
    """Work pack registry: register, transition, serialisation."""
    wallet = CapabilityWallet(":memory:")
    # Grant to allow register and transition
    grant_reg = wallet.issue_for_intent(
        intent_id="admin", subject="admin",
        adapter="work_pack_registry", allowed_actions=("work_pack:register",),
        ttl_seconds=3600,
    )
    grant_trans = wallet.issue_for_intent(
        intent_id="admin", subject="admin",
        adapter="work_pack_registry", allowed_actions=("work_pack:transition",),
        ttl_seconds=3600,
    )
    registry = WorkPackRegistry(wallet=wallet)

    try:
        defn = WorkPackDefinition(
            name="TestPack", intent_template="code_change",
            required_authority=["code_edit"], instruments=["git"],
            verifiers=["lint"], risks={"delivery": 0.1}, cost=10.0,
            expected_outputs={"commit": True}, state="DRAFT",
        )
        registry.register(defn, grant_id=grant_reg.grant_id)
        assert registry.get(defn.pack_id) is not None

        # Transition DRAFT -> ACTIVE
        registry.transition(defn.pack_id, "ACTIVE", grant_id=grant_trans.grant_id)
        assert defn.state == "ACTIVE"

        # Denial: transition without proper grant
        bad_grant = wallet.create_grant(issuer="admin", holder="x", action="noop")
        try:
            registry.transition(defn.pack_id, "DEPRECATED", grant_id=bad_grant.grant_id)
            return False
        except Exception:
            pass

        # Serialisation
        data = registry.to_list()
        assert len(data) == 1
        registry2 = WorkPackRegistry.from_list(data)
        retrieved = registry2.require(defn.pack_id)
        assert retrieved.name == defn.name
    except Exception as e:
        print(f"Registry scenario error: {e}")
        return False

    return True


def register_standard_scenarios(suite: RealWorkPackAcceptanceSuite) -> None:
    suite.add_scenario("code_project", _acceptance_code_project)
    suite.add_scenario("research_synthesis", _acceptance_research_synthesis)
    suite.add_scenario("data_cleaning", _acceptance_data_cleaning)
    suite.add_scenario("procurement_negotiation", _acceptance_procurement)
    suite.add_scenario("compliance_evidence", _acceptance_compliance)
    suite.add_scenario("incident_response", _acceptance_incident)
    suite.add_scenario("multi_agent_vendor", _acceptance_multi_agent_vendor)
    suite.add_scenario("work_pack_registry", _acceptance_work_pack_registry)
