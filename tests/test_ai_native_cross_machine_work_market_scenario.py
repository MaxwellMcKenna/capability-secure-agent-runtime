"""Tests for cross-machine work market scenario."""

import json
import pytest

from agent_environment_lab.ai_native.cross_machine_work_market_scenario import (
    CrossMachineWorkMarketRunner,
    ScenarioState,
    WorkMarketScenario,
    ScenarioEvent,
)
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.reputation import ReputationLedger


# Helpers -----------------------------------------------------------------


def _build_runner() -> CrossMachineWorkMarketRunner:
    """Create a CrossMachineWorkMarketRunner with in-memory services."""
    market = AgentMarket(":memory:")
    escrow = EscrowLedger(":memory:")
    verifier = VerifierMesh(":memory:")
    dispute = DisputeResolver(":memory:")
    reputation = ReputationLedger(":memory:")
    return CrossMachineWorkMarketRunner(market, escrow, verifier, dispute, reputation)


def _register_verifier(
    runner: CrossMachineWorkMarketRunner,
    task_description: str,
    command: list[str],
) -> str:
    spec = VerifierSpec(command=command)
    return runner.register_verifier(task_description, spec)


# Tests -------------------------------------------------------------------


class TestSuccessScenario:
    """Full happy-path: create listing, bid, accept, escrow, submit, verify pass, settle, learn."""

    def test_success_path(self):
        runner = _build_runner()
        runner.setup_accounts("buyer-1", "seller-1", 200.0)
        # Register a passing verifier
        _register_verifier(runner, "Review code", ["echo", "ok"])

        scenario = runner.start_scenario("buyer-1", "Review code", 100.0)
        assert scenario.state == ScenarioState.CREATED

        scenario = runner.create_listing(scenario)
        assert scenario.state == ScenarioState.LISTING_ACTIVE
        assert scenario.listing_id is not None

        scenario = runner.place_bid(scenario, "seller-1")
        assert scenario.state == ScenarioState.BID_PLACED
        assert scenario.bid_id is not None
        assert scenario.seller_id == "seller-1"

        scenario = runner.accept_bid(scenario)
        assert scenario.state == ScenarioState.BID_ACCEPTED

        scenario = runner.fund_escrow(scenario)
        assert scenario.state == ScenarioState.ESCROW_FUNDED
        assert scenario.escrow_hold_id is not None

        scenario = runner.submit_work(scenario, {"result": "ok"})
        assert scenario.state == ScenarioState.WORK_SUBMITTED

        scenario = runner.verify_work(scenario)
        assert scenario.state == ScenarioState.VERIFICATION_PASSED

        scenario = runner.settle(scenario)
        assert scenario.state == ScenarioState.COMPLETED

        # Learn updates reputation
        runner.learn(scenario)
        rep_buyer = runner._reputation.score("buyer-1")
        rep_seller = runner._reputation.score("seller-1")
        assert rep_buyer > 0
        assert rep_seller > 0


class TestVerificationFailure:
    """Test verification failure → dispute → resolve with refund."""

    def test_failure_dispute_refund(self):
        runner = _build_runner()
        runner.setup_accounts("buyer-2", "seller-2", 200.0)
        _register_verifier(runner, "Bug fix", ["false"])

        scenario = runner.start_scenario("buyer-2", "Bug fix", 50.0)
        scenario = runner.create_listing(scenario)
        scenario = runner.place_bid(scenario, "seller-2")
        scenario = runner.accept_bid(scenario)
        scenario = runner.fund_escrow(scenario)
        scenario = runner.submit_work(scenario, {"fix": "none"})

        scenario = runner.verify_work(scenario)
        assert scenario.state == ScenarioState.VERIFICATION_FAILED

        scenario = runner.dispute(scenario, "Work not done")
        assert scenario.state == ScenarioState.DISPUTED
        assert scenario.dispute_case_id is not None

        scenario = runner.resolve_dispute(scenario, "refund", {"judge": "verdict"})
        assert scenario.state == ScenarioState.COMPLETED

        runner.learn(scenario)
        rep_seller = runner._reputation.score("seller-2")
        # Seller should have a negative delta
        assert rep_seller < 0


class TestDenialPathways:
    """Test that invalid state transitions raise errors."""

    def test_cannot_settle_immediately(self):
        runner = _build_runner()
        runner.setup_accounts("buyer-3", "seller-3", 100.0)
        _register_verifier(runner, "Task X", ["echo", "ok"])
        scenario = runner.start_scenario("buyer-3", "Task X", 30.0)
        scenario = runner.create_listing(scenario)
        scenario = runner.place_bid(scenario, "seller-3")
        scenario = runner.accept_bid(scenario)
        scenario = runner.fund_escrow(scenario)
        # Skip submit/verify and try settle
        with pytest.raises(ValueError, match="Cannot settle"):
            runner.settle(scenario)

    def test_cannot_dispute_without_failure(self):
        runner = _build_runner()
        runner.setup_accounts("buyer-4", "seller-4", 100.0)
        _register_verifier(runner, "Task Y", ["echo", "ok"])
        scenario = runner.start_scenario("buyer-4", "Task Y", 30.0)
        scenario = runner.create_listing(scenario)
        scenario = runner.place_bid(scenario, "seller-4")
        scenario = runner.accept_bid(scenario)
        scenario = runner.fund_escrow(scenario)
        scenario = runner.submit_work(scenario, {"state": "ok"})
        scenario = runner.verify_work(scenario)  # verification passed
        with pytest.raises(ValueError, match="Can only dispute after verification failure"):
            runner.dispute(scenario, "unfair")

    def test_cannot_double_settle(self):
        runner = _build_runner()
        runner.setup_accounts("buyer-5", "seller-5", 100.0)
        _register_verifier(runner, "Task Z", ["echo", "ok"])
        scenario = runner.start_scenario("buyer-5", "Task Z", 40.0)
        scenario = runner.create_listing(scenario)
        scenario = runner.place_bid(scenario, "seller-5")
        scenario = runner.accept_bid(scenario)
        scenario = runner.fund_escrow(scenario)
        scenario = runner.submit_work(scenario, {"done": "yes"})
        scenario = runner.verify_work(scenario)
        scenario = runner.settle(scenario)
        with pytest.raises(ValueError, match="Cannot transition"):
            runner.settle(scenario)


class TestCancellation:
    """Test cancelling a scenario before completion."""

    def test_cancel_after_listing(self):
        runner = _build_runner()
        runner.setup_accounts("buyer-6", "seller-6", 100.0)
        scenario = runner.start_scenario("buyer-6", "Task C", 20.0)
        scenario = runner.create_listing(scenario)
        scenario = runner.cancel(scenario, "buyer withdrew")
        assert scenario.state == ScenarioState.CANCELLED

    def test_cannot_cancel_completed(self):
        runner = _build_runner()
        runner.setup_accounts("buyer-7", "seller-7", 100.0)
        _register_verifier(runner, "Task D", ["echo", "ok"])
        scenario = runner.start_scenario("buyer-7", "Task D", 20.0)
        scenario = runner.create_listing(scenario)
        scenario = runner.place_bid(scenario, "seller-7")
        scenario = runner.accept_bid(scenario)
        scenario = runner.fund_escrow(scenario)
        scenario = runner.submit_work(scenario, {})
        scenario = runner.verify_work(scenario)
        scenario = runner.settle(scenario)
        with pytest.raises(ValueError, match="Already final"):
            runner.cancel(scenario)


class TestSerialization:
    """Test scenario to_dict / from_dict roundtrip."""

    def test_roundtrip(self):
        runner = _build_runner()
        runner.setup_accounts("buyer-8", "seller-8", 200.0)
        _register_verifier(runner, "Review code", ["echo", "ok"])
        scenario = runner.start_scenario("buyer-8", "Review code", 100.0)
        scenario = runner.create_listing(scenario)
        scenario = runner.place_bid(scenario, "seller-8")
        scenario = runner.accept_bid(scenario)
        scenario = runner.fund_escrow(scenario)
        scenario = runner.submit_work(scenario, {"result": "ok"})
        scenario = runner.verify_work(scenario)
        scenario = runner.settle(scenario)

        data = scenario.to_dict()
        data_json = json.dumps(data)
        data_loaded = json.loads(data_json)
        restored = WorkMarketScenario.from_dict(data_loaded)

        assert restored.scenario_id == scenario.scenario_id
        assert restored.state == scenario.state
        assert restored.buyer_id == scenario.buyer_id
        assert restored.seller_id == scenario.seller_id
        assert restored.listing_id == scenario.listing_id
        assert restored.bid_id == scenario.bid_id
        assert restored.escrow_hold_id == scenario.escrow_hold_id
        assert len(restored.events) == len(scenario.events)
        for a, b in zip(restored.events, scenario.events):
            assert a.event_type == b.event_type


class TestEdgeCaseNoVerifier:
    """If no verifier is registered, work should be auto-passed."""

    def test_no_verifier_auto_pass(self):
        runner = _build_runner()
        runner.setup_accounts("buyer-9", "seller-9", 150.0)
        # do NOT register a verifier
        scenario = runner.start_scenario("buyer-9", "No verifier task", 55.0)
        scenario = runner.create_listing(scenario)
        scenario = runner.place_bid(scenario, "seller-9")
        scenario = runner.accept_bid(scenario)
        scenario = runner.fund_escrow(scenario)
        scenario = runner.submit_work(scenario, {"ignored": True})
        scenario = runner.verify_work(scenario)
        assert scenario.state == ScenarioState.VERIFICATION_PASSED
        scenario = runner.settle(scenario)
        assert scenario.state == ScenarioState.COMPLETED
        # Check that learn did not crash
        runner.learn(scenario)
        assert runner._reputation.score("seller-9") > 0
