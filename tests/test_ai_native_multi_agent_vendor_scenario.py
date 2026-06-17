"""
Tests for multi_agent_vendor_scenario module.
"""

import json
import uuid
import os
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from agent_environment_lab.ai_native.multi_agent_vendor_scenario import (
    ScenarioState,
    ScenarioConfig,
    VendorProfile,
    Bid,
    MultiAgentVendorScenario,
    ScenarioRecord,
    CapabilityDeniedError,
    InsufficientFundsError,
    InvalidStateTransitionError,
)
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def contract_store(tmp_path):
    db = tmp_path / "contracts.db"
    return ContractStore(str(db))

@pytest.fixture
def escrow_ledger():
    return EscrowLedger(":memory:")

@pytest.fixture
def agent_port():
    return AgentPort(transport=InProcessAgentTransport())

@pytest.fixture
def verifier_mesh():
    return VerifierMesh(":memory:")

@pytest.fixture
def reputation_ledger():
    return ReputationLedger(":memory:")

@pytest.fixture
def causal_ledger():
    return CausalLedger(":memory:")

@pytest.fixture
def scenario_orchestrator(contract_store, agent_port, escrow_ledger, verifier_mesh, reputation_ledger, causal_ledger):
    return MultiAgentVendorScenario(
        contract_store=contract_store,
        agent_port=agent_port,
        escrow_ledger=escrow_ledger,
        verifier_mesh=verifier_mesh,
        reputation_ledger=reputation_ledger,
        causal_ledger=causal_ledger,
    )

@pytest.fixture
def human_principal():
    return "human-principal-1"

@pytest.fixture
def human_secret():
    return b"human-secret-000000000000000000000000"

@pytest.fixture
def vendor_a():
    return VendorProfile(
        vendor_id="vendor-a",
        capabilities=frozenset({"code_edit", "test_run"}),
        reputation=0.5,
    )

@pytest.fixture
def vendor_b():
    return VendorProfile(
        vendor_id="vendor-b",
        capabilities=frozenset({"code_edit"}),
        reputation=0.3,
    )

@pytest.fixture
def scenario_config(human_principal, human_secret):
    return ScenarioConfig(
        scenario_id="scenario-001",
        human_principal=human_principal,
        human_secret=human_secret,
        intent_id="intent-001",
        task="Implement feature X and test it",
        required_capabilities=frozenset({"code_edit", "test_run"}),
        budget=5000,  # in smallest unit
        currency="FCT",
        deadline="2026-01-01T00:00:00Z",
        metadata={"priority": "high"},
        reputation_bonus=0.1,
        reputation_penalty=-0.2,
    )


# ---------------------------------------------------------------------------
# Helper: register all participants in agent port
# ---------------------------------------------------------------------------

def register_participants(ap: AgentPort, participants: dict):
    for agent_id, secret in participants.items():
        try:
            ap.register_agent(agent_id, secret)
        except Exception:
            pass  # already registered

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMultiAgentVendorScenario:

    def test_successful_scenario_path(self, scenario_orchestrator, scenario_config, vendor_a, agent_port):
        orch = scenario_orchestrator
        config = scenario_config
        human = config.human_principal

        # Register participants
        register_participants(orch._agent_port, {
            human: config.human_secret,
            vendor_a.vendor_id: b"vendor-a-secret00000000000000000",
        })

        # Create scenario
        record = orch.create_scenario(config)
        assert record.state == ScenarioState.CREATED.value

        # Add vendor
        orch.add_vendor(record, vendor_a, b"vendor-a-secret00000000000000000")
        assert vendor_a.vendor_id in record.vendors

        # Start bidding
        orch.start_bidding(record)
        assert record.state == ScenarioState.BIDDING.value

        # Vendor places bid
        bid = orch.place_bid(record, vendor_a.vendor_id, amount=4800,
                             capabilities_proof={"held": list(vendor_a.capabilities)})
        assert bid.vendor_id == vendor_a.vendor_id

        # Human selects vendor
        orch.select_vendor(record, vendor_a.vendor_id, authority_proof={"granted": True})
        assert record.selected_vendor_id == vendor_a.vendor_id

        # Create contract
        contract_id = orch.create_contract(record, {"type": "standard"},
                                           contract_proof={"valid": True})
        assert contract_id

        # Hold escrow - ensure human has funds
        orch._escrow_ledger.create_account(human, config.budget)
        orch._escrow_ledger.create_account(vendor_a.vendor_id, 0)
        hold = orch.hold_escrow(record, fund_proof={"sufficient": True})
        assert hold.status == "held"

        # Execute work
        orch.execute_work(record, execution_proof={"executable": True})
        assert record.state == ScenarioState.EXECUTING.value

        # Submit proof
        orch.submit_proof(record, proof_data={"output": "task done", "hash": "abc123"},
                          submitter_id=vendor_a.vendor_id)
        assert record.state == ScenarioState.PROOF_SUBMITTED.value

        # Register a trivial passing verifier
        verifier_spec = VerifierSpec(
            name="pass_verifier",
            verifier_type="static_check",
            check_data="true",
        )
        orch._verifier_mesh.register(verifier_spec)

        # Verify
        verifier_run = orch.verify_proof(record, verifier_spec.verifier_id)
        assert verifier_run.passed
        assert record.state == ScenarioState.VERIFIED.value

        # Settle
        orch.settle(record, settlement_proof={"authorized": True})
        assert record.state == ScenarioState.SETTLED.value

        # Complete
        orch.complete(record)
        assert record.state == ScenarioState.COMPLETED.value

        # Check reputation updated
        try:
            updated_rep = orch._reputation.get(vendor_a.vendor_id)
            assert updated_rep.reputation == vendor_a.reputation + config.reputation_bonus
        except (KeyError, Exception):
            pytest.fail("Reputation should be recorded")

        # Check ledger events
        if orch._ledger:
            events = orch._ledger.replay()
            # Should have multiple events
            assert len(events) > 3

    def test_vendor_without_required_capability_denied(self, scenario_orchestrator, scenario_config, vendor_b, agent_port):
        orch = scenario_orchestrator
        config = scenario_config
        human = config.human_principal

        register_participants(orch._agent_port, {
            human: config.human_secret,
            vendor_b.vendor_id: b"vendor-b-secret00000000000000000",
        })

        record = orch.create_scenario(config)
        orch.add_vendor(record, vendor_b, b"vendor-b-secret00000000000000000")
        orch.start_bidding(record)

        # Vendor_b lacks 'test_run' capability
        with pytest.raises(CapabilityDeniedError, match="missing required capabilities"):
            orch.place_bid(record, vendor_b.vendor_id, 4500,
                           capabilities_proof={"held": list(vendor_b.capabilities)})

    def test_insufficient_funds_escrow(self, scenario_orchestrator, scenario_config, vendor_a, agent_port):
        orch = scenario_orchestrator
        config = scenario_config
        human = config.human_principal

        register_participants(orch._agent_port, {
            human: config.human_secret,
            vendor_a.vendor_id: b"vendor-a-secret00000000000000000",
        })

        record = orch.create_scenario(config)
        orch.add_vendor(record, vendor_a, b"vendor-a-secret00000000000000000")
        orch.start_bidding(record)
        orch.place_bid(record, vendor_a.vendor_id, 4800,
                       capabilities_proof={"held": list(vendor_a.capabilities)})
        orch.select_vendor(record, vendor_a.vendor_id, authority_proof={"granted": True})
        orch.create_contract(record, {}, contract_proof={"valid": True})

        # Give human insufficient balance
        orch._escrow_ledger.create_account(human, 1000)  # less than budget 5000
        orch._escrow_ledger.create_account(vendor_a.vendor_id, 0)

        with pytest.raises(InsufficientFundsError, match="Insufficient balance"):
            orch.hold_escrow(record, fund_proof={"sufficient": True})

    def test_failed_verification_path(self, scenario_orchestrator, scenario_config, vendor_a, agent_port):
        orch = scenario_orchestrator
        config = scenario_config
        human = config.human_principal

        register_participants(orch._agent_port, {
            human: config.human_secret,
            vendor_a.vendor_id: b"vendor-a-secret00000000000000000",
        })

        record = orch.create_scenario(config)
        orch.add_vendor(record, vendor_a, b"vendor-a-secret00000000000000000")
        orch.start_bidding(record)
        orch.place_bid(record, vendor_a.vendor_id, 4800, capabilities_proof={"held": list(vendor_a.capabilities)})
        orch.select_vendor(record, vendor_a.vendor_id, authority_proof={"granted": True})
        orch.create_contract(record, {}, contract_proof={"valid": True})
        orch._escrow_ledger.create_account(human, config.budget)
        orch._escrow_ledger.create_account(vendor_a.vendor_id, 0)
        orch.hold_escrow(record, fund_proof={"sufficient": True})
        orch.execute_work(record, execution_proof={"executable": True})
        orch.submit_proof(record, proof_data={"output": "failed"}, submitter_id=vendor_a.vendor_id)

        # Register a failing verifier
        verifier_spec = VerifierSpec(
            name="fail_verifier",
            verifier_type="static_check",
            check_data="",  # empty -> fails static check
        )
        orch._verifier_mesh.register(verifier_spec)

        run = orch.verify_proof(record, verifier_spec.verifier_id)
        assert not run.passed
        assert record.state == ScenarioState.FAILED.value

        # Escrow should remain held? In this implementation we don't auto-refund on fail,
        # but we could. For now we just assert failure.

    def test_dispute_and_resolution_path(self, scenario_orchestrator, scenario_config, vendor_a, agent_port):
        orch = scenario_orchestrator
        config = scenario_config
        human = config.human_principal

        register_participants(orch._agent_port, {
            human: config.human_secret,
            vendor_a.vendor_id: b"vendor-a-secret00000000000000000",
        })

        record = orch.create_scenario(config)
        orch.add_vendor(record, vendor_a, b"vendor-a-secret00000000000000000")
        orch.start_bidding(record)
        orch.place_bid(record, vendor_a.vendor_id, 4800, capabilities_proof={"held": list(vendor_a.capabilities)})
        orch.select_vendor(record, vendor_a.vendor_id, authority_proof={"granted": True})
        orch.create_contract(record, {}, contract_proof={"valid": True})
        orch._escrow_ledger.create_account(human, config.budget)
        orch._escrow_ledger.create_account(vendor_a.vendor_id, 0)
        orch.hold_escrow(record, fund_proof={"sufficient": True})
        orch.execute_work(record, execution_proof={"executable": True})
        orch.submit_proof(record, proof_data={"output": "ok"}, submitter_id=vendor_a.vendor_id)

        # Dispute before verification
        orch.dispute(record, dispute_initiator=human, dispute_reason="Unsatisfactory work",
                     dispute_proof={"valid": True})
        assert record.state == ScenarioState.DISPUTED.value

        # Resolve in favor of respondent (vendor)
        orch.resolve_dispute(record, outcome="respondent_wins",
                             resolution_proof={"authorized": True})
        assert record.state == ScenarioState.SETTLED.value

        orch.complete(record)
        assert record.state == ScenarioState.COMPLETED.value

    def test_serialization_roundtrip(self, scenario_orchestrator, scenario_config, vendor_a, agent_port):
        orch = scenario_orchestrator
        config = scenario_config
        human = config.human_principal

        register_participants(orch._agent_port, {
            human: config.human_secret,
            vendor_a.vendor_id: b"vendor-a-secret00000000000000000",
        })

        record = orch.create_scenario(config)
        orch.add_vendor(record, vendor_a, b"vendor-a-secret00000000000000000")
        orch.start_bidding(record)
        orch.place_bid(record, vendor_a.vendor_id, 4800, capabilities_proof={"held": list(vendor_a.capabilities)})

        # Serialize to dict and back
        serialized = orch.record_to_dict(record)
        deserialized = MultiAgentVendorScenario.record_from_dict(serialized)

        assert deserialized.scenario_id == record.scenario_id
        assert deserialized.state == record.state
        assert deserialized.config.required_capabilities == config.required_capabilities
        assert deserialized.vendors[vendor_a.vendor_id].capabilities == vendor_a.capabilities
        assert deserialized.bids

        # Also test JSON roundtrip
        json_str = MultiAgentVendorScenario.scenario_to_json(record)
        reloaded = MultiAgentVendorScenario.scenario_from_json(json_str)
        assert reloaded.state == record.state

    def test_invalid_transitions(self, scenario_orchestrator, scenario_config, vendor_a, agent_port):
        orch = scenario_orchestrator
        config = scenario_config
        human = config.human_principal

        register_participants(orch._agent_port, {
            human: config.human_secret,
            vendor_a.vendor_id: b"vendor-a-secret00000000000000000",
        })

        record = orch.create_scenario(config)
        orch.add_vendor(record, vendor_a, b"vendor-a-secret00000000000000000")
        # Try to select vendor without starting bidding
        with pytest.raises(InvalidStateTransitionError):
            orch.select_vendor(record, vendor_a.vendor_id, authority_proof={"granted": True})

    def test_cancel_scenario(self, scenario_orchestrator, scenario_config, vendor_a, agent_port):
        orch = scenario_orchestrator
        config = scenario_config
        human = config.human_principal

        register_participants(orch._agent_port, {
            human: config.human_secret,
            vendor_a.vendor_id: b"vendor-a-secret00000000000000000",
        })

        record = orch.create_scenario(config)
        orch.add_vendor(record, vendor_a, b"vendor-a-secret00000000000000000")
        orch.start_bidding(record)
        # Cancel while in BIDDING
        orch.cancel_scenario(record, cancel_proof={"authorized": True})
        assert record.state == ScenarioState.CANCELLED.value
