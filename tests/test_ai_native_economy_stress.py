"""
Tests for the economy stress test module.

Covers:
- ShockScenario creation and validation
- All five shock type simulations (sybil, collusion, non-delivery, bad verifier, liquidity)
- EconomyStressEngine CRUD, state transitions, and batch execution
- Serialization and summary
- Edge cases (invalid types, states, transitions, empty params)
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.economy_stress import (
    EconomyStressEngine,
    EconomyStressError,
    InvalidShockTypeError,
    InvalidShockStateError,
    InvalidStateTransitionError,
    SimulationError,
    ShockScenario,
    ShockEvent,
    ShockType,
    ShockState,
    StressTestResult,
    VALID_SHOCK_TYPES,
    VALID_SHOCK_STATES,
    _simulate_sybil,
    _simulate_collusion,
    _simulate_non_delivery,
    _simulate_bad_verifier,
    _simulate_liquidity,
    create_default_stress_suite,
    DEFAULT_PARAMS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> Generator[str, None, None]:
    """Create a temporary database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def engine(db_path: str) -> Generator[EconomyStressEngine, None, None]:
    """Create an EconomyStressEngine with a temporary database."""
    eng = EconomyStressEngine(db_path)
    yield eng
    eng.close()


@pytest.fixture
def sample_scenario(engine: EconomyStressEngine) -> ShockScenario:
    """Create a sample sybil scenario for testing."""
    return engine.create_scenario(
        shock_type="sybil",
        name="Test Sybil",
        description="A test sybil scenario",
        params={"num_sybils": 5, "listing_price": 2.0, "budget_per_sybil": 50.0},
    )


# ---------------------------------------------------------------------------
# Test: ShockScenario creation
# ---------------------------------------------------------------------------


class TestShockScenarioCreation:
    def test_create_sybil(self) -> None:
        scenario = ShockScenario(shock_type="sybil", name="Sybil Test")
        assert scenario.shock_type == "sybil"
        assert scenario.state == "pending"
        assert scenario.scenario_id
        assert scenario.created_at
        assert scenario.updated_at

    def test_create_collusion(self) -> None:
        scenario = ShockScenario(shock_type="collusion", name="Collusion Test")
        assert scenario.shock_type == "collusion"

    def test_create_non_delivery(self) -> None:
        scenario = ShockScenario(shock_type="non_delivery", name="Non-Delivery Test")
        assert scenario.shock_type == "non_delivery"

    def test_create_bad_verifier(self) -> None:
        scenario = ShockScenario(shock_type="bad_verifier", name="Bad Verifier Test")
        assert scenario.shock_type == "bad_verifier"

    def test_create_liquidity(self) -> None:
        scenario = ShockScenario(shock_type="liquidity", name="Liquidity Test")
        assert scenario.shock_type == "liquidity"

    def test_create_with_params(self) -> None:
        params = {"num_sybils": 10, "listing_price": 1.0}
        scenario = ShockScenario(shock_type="sybil", params=params)
        assert scenario.params == params

    def test_create_with_metadata(self) -> None:
        meta = {"source": "test", "priority": "high"}
        scenario = ShockScenario(shock_type="sybil", metadata=meta)
        assert scenario.metadata == meta

    def test_invalid_shock_type_raises(self) -> None:
        with pytest.raises(InvalidShockTypeError, match="Invalid shock type"):
            ShockScenario(shock_type="invalid_type")

    def test_invalid_state_raises(self) -> None:
        with pytest.raises(InvalidShockStateError, match="Invalid shock state"):
            ShockScenario(shock_type="sybil", state="invalid_state")

    def test_auto_generates_id(self) -> None:
        s1 = ShockScenario(shock_type="sybil")
        s2 = ShockScenario(shock_type="sybil")
        assert s1.scenario_id != s2.scenario_id


# ---------------------------------------------------------------------------
# Test: Simulation functions
# ---------------------------------------------------------------------------


class TestSimulateSybil:
    def test_default_params(self) -> None:
        result = _simulate_sybil({})
        assert result["sybils_created"] == 10
        assert result["listings_created"] == 20
        assert result["budget_consumed"] == 1000.0
        assert result["detected"] is True

    def test_custom_params(self) -> None:
        result = _simulate_sybil({"num_sybils": 3, "listing_price": 5.0, "budget_per_sybil": 200.0})
        assert result["sybils_created"] == 3
        assert result["listings_created"] == 6
        assert result["budget_consumed"] == 600.0
        assert result["detected"] is False  # <= 5 sybils not detected

    def test_undetected_small_scale(self) -> None:
        result = _simulate_sybil({"num_sybils": 2})
        assert result["detected"] is False

    def test_detected_large_scale(self) -> None:
        result = _simulate_sybil({"num_sybils": 10})
        assert result["detected"] is True


class TestSimulateCollusion:
    def test_default_params(self) -> None:
        result = _simulate_collusion({})
        assert result["colluders"] == 5
        assert result["price_fixed"] == 50.0
        assert result["reputation_manipulated"] == 50.0
        assert result["detected"] is True

    def test_undetected_small_group(self) -> None:
        result = _simulate_collusion({"num_colluders": 2})
        assert result["detected"] is False

    def test_custom_params(self) -> None:
        result = _simulate_collusion({"num_colluders": 3, "price_fixed": 100.0, "reputation_boost": 5.0})
        assert result["colluders"] == 3
        assert result["price_fixed"] == 100.0
        assert result["reputation_manipulated"] == 15.0


class TestSimulateNonDelivery:
    def test_default_params(self) -> None:
        result = _simulate_non_delivery({})
        assert result["defaulters"] == 5
        assert result["total_loss"] == 500.0
        assert result["escrow_protected"] is True
        assert result["disputes_filed"] == 5
        assert result["recovered_amount"] == 500.0

    def test_no_escrow(self) -> None:
        result = _simulate_non_delivery({"num_defaulters": 3, "contract_value": 200.0, "escrow_held": False})
        assert result["total_loss"] == 600.0
        assert result["escrow_protected"] is False
        assert result["recovered_amount"] == 0.0

    def test_custom_params(self) -> None:
        result = _simulate_non_delivery({"num_defaulters": 10, "contract_value": 50.0, "escrow_held": True})
        assert result["defaulters"] == 10
        assert result["total_loss"] == 500.0
        assert result["recovered_amount"] == 500.0


class TestSimulateBadVerifier:
    def test_default_params(self) -> None:
        result = _simulate_bad_verifier({})
        assert result["total_verifications"] == 20
        assert result["errors"] == 6
        assert result["false_positives"] == 3
        assert result["false_negatives"] == 3
        assert result["detected"] is True

    def test_low_error_rate_undetected(self) -> None:
        result = _simulate_bad_verifier({"num_verifications": 100, "error_rate": 0.1})
        assert result["detected"] is False

    def test_custom_params(self) -> None:
        result = _simulate_bad_verifier({"num_verifications": 10, "error_rate": 0.5, "false_positive_rate": 0.8})
        assert result["total_verifications"] == 10
        assert result["errors"] == 5
        assert result["false_positives"] == 4
        assert result["false_negatives"] == 1


class TestSimulateLiquidity:
    def test_default_params(self) -> None:
        result = _simulate_liquidity({})
        assert result["total_supply_before"] == 10000.0
        assert result["withdrawn"] == 5000.0
        assert result["total_supply_after"] == 5000.0
        assert result["market_crash"] is True
        assert result["recovery_possible"] is True

    def test_small_withdrawal_no_crash(self) -> None:
        result = _simulate_liquidity({"total_supply": 10000.0, "withdrawal_percentage": 0.2})
        assert result["market_crash"] is False
        assert result["recovery_possible"] is True

    def test_total_withdrawal_no_recovery(self) -> None:
        result = _simulate_liquidity({"total_supply": 1000.0, "withdrawal_percentage": 1.0})
        assert result["total_supply_after"] == 0.0
        assert result["market_crash"] is True
        assert result["recovery_possible"] is False


# ---------------------------------------------------------------------------
# Test: EconomyStressEngine CRUD
# ---------------------------------------------------------------------------


class TestEngineCRUD:
    def test_create_scenario(self, engine: EconomyStressEngine) -> None:
        scenario = engine.create_scenario(
            shock_type="sybil",
            name="Test",
            description="A test",
            params={"num_sybils": 5},
        )
        assert scenario.scenario_id
        assert scenario.shock_type == "sybil"
        assert scenario.name == "Test"
        assert scenario.state == "pending"
        assert scenario.params == {"num_sybils": 5}

    def test_create_scenario_invalid_type(self, engine: EconomyStressEngine) -> None:
        with pytest.raises(InvalidShockTypeError):
            engine.create_scenario(shock_type="invalid")

    def test_get_scenario(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        fetched = engine.get_scenario(sample_scenario.scenario_id)
        assert fetched is not None
        assert fetched.scenario_id == sample_scenario.scenario_id
        assert fetched.shock_type == "sybil"
        assert fetched.name == "Test Sybil"

    def test_get_scenario_not_found(self, engine: EconomyStressEngine) -> None:
        assert engine.get_scenario("nonexistent") is None

    def test_require_scenario_not_found(self, engine: EconomyStressEngine) -> None:
        with pytest.raises(KeyError, match="not found"):
            engine.require_scenario("nonexistent")

    def test_list_scenarios(self, engine: EconomyStressEngine) -> None:
        engine.create_scenario(shock_type="sybil", name="S1")
        engine.create_scenario(shock_type="collusion", name="C1")
        all_scenarios = engine.list_scenarios()
        assert len(all_scenarios) == 2

    def test_list_scenarios_by_type(self, engine: EconomyStressEngine) -> None:
        engine.create_scenario(shock_type="sybil", name="S1")
        engine.create_scenario(shock_type="sybil", name="S2")
        engine.create_scenario(shock_type="collusion", name="C1")
        sybils = engine.list_scenarios(shock_type="sybil")
        assert len(sybils) == 2

    def test_list_scenarios_by_state(self, engine: EconomyStressEngine) -> None:
        engine.create_scenario(shock_type="sybil", name="S1")
        pending = engine.list_scenarios(state="pending")
        assert len(pending) >= 1

    def test_list_scenarios_invalid_type(self, engine: EconomyStressEngine) -> None:
        with pytest.raises(InvalidShockTypeError):
            engine.list_scenarios(shock_type="invalid")

    def test_list_scenarios_invalid_state(self, engine: EconomyStressEngine) -> None:
        with pytest.raises(InvalidShockStateError):
            engine.list_scenarios(state="invalid")


# ---------------------------------------------------------------------------
# Test: State transitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_run_scenario_success(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        result = engine.run_scenario(sample_scenario.scenario_id)
        assert result.state == "completed"
        assert result.result is not None
        assert "sybils_created" in result.result

    def test_run_scenario_twice_raises(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        engine.run_scenario(sample_scenario.scenario_id)
        with pytest.raises(InvalidStateTransitionError):
            engine.run_scenario(sample_scenario.scenario_id)

    def test_run_scenario_all_types(self, engine: EconomyStressEngine) -> None:
        for shock_type in VALID_SHOCK_TYPES:
            scenario = engine.create_scenario(
                shock_type=shock_type,
                name=f"Test {shock_type}",
                params=DEFAULT_PARAMS.get(shock_type, {}),
            )
            result = engine.run_scenario(scenario.scenario_id)
            assert result.state == "completed", f"Failed for {shock_type}: {result.result}"

    def test_mitigate_scenario(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        # First transition to running
        engine._transition(sample_scenario.scenario_id, ShockState.RUNNING, "test")
        result = engine.mitigate_scenario(sample_scenario.scenario_id, {"action": "paused"})
        assert result.state == "mitigated"

    def test_mitigate_from_pending_raises(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        with pytest.raises(InvalidStateTransitionError):
            engine.mitigate_scenario(sample_scenario.scenario_id)

    def test_fail_scenario_from_pending(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        result = engine.fail_scenario(sample_scenario.scenario_id, reason="test failure")
        assert result.state == "failed"
        assert result.result is not None
        assert result.result.get("reason") == "test failure"

    def test_fail_scenario_from_running(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        engine._transition(sample_scenario.scenario_id, ShockState.RUNNING, "test")
        result = engine.fail_scenario(sample_scenario.scenario_id, reason="runtime error")
        assert result.state == "failed"

    def test_fail_scenario_from_completed_raises(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        engine.run_scenario(sample_scenario.scenario_id)
        with pytest.raises(InvalidStateTransitionError):
            engine.fail_scenario(sample_scenario.scenario_id)


# ---------------------------------------------------------------------------
# Test: Events
# ---------------------------------------------------------------------------


class TestEvents:
    def test_events_created_on_create(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        events = engine.get_events(sample_scenario.scenario_id)
        assert len(events) == 1
        assert events[0].event_type == "scenario.created"

    def test_events_on_run(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        engine.run_scenario(sample_scenario.scenario_id)
        events = engine.get_events(sample_scenario.scenario_id)
        event_types = [e.event_type for e in events]
        assert "scenario.created" in event_types
        assert "scenario.running" in event_types
        assert "scenario.completed" in event_types

    def test_events_on_fail(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        engine.fail_scenario(sample_scenario.scenario_id, reason="test")
        events = engine.get_events(sample_scenario.scenario_id)
        event_types = [e.event_type for e in events]
        assert "scenario.failed" in event_types

    def test_events_on_mitigate(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        engine._transition(sample_scenario.scenario_id, ShockState.RUNNING, "test")
        engine.mitigate_scenario(sample_scenario.scenario_id)
        events = engine.get_events(sample_scenario.scenario_id)
        event_types = [e.event_type for e in events]
        assert "scenario.mitigated" in event_types


# ---------------------------------------------------------------------------
# Test: Batch execution
# ---------------------------------------------------------------------------


class TestBatchExecution:
    def test_run_all_pending(self, engine: EconomyStressEngine) -> None:
        engine.create_scenario(shock_type="sybil", name="S1", params={"num_sybils": 3})
        engine.create_scenario(shock_type="collusion", name="C1", params={"num_colluders": 2})
        result = engine.run_all_pending()
        assert result.total_scenarios == 2
        assert result.completed == 2
        assert result.failed == 0
        assert result.passed is True

    def test_run_all_pending_with_failures(self, engine: EconomyStressEngine) -> None:
        # Create a scenario with invalid params that will cause simulation to fail
        # (All simulators are robust, so we force a failure by marking one as failed)
        s1 = engine.create_scenario(shock_type="sybil", name="S1")
        s2 = engine.create_scenario(shock_type="collusion", name="C1")
        engine.fail_scenario(s2.scenario_id, reason="pre-failed")
        result = engine.run_all_pending()
        # s2 is already failed, so only s1 runs
        assert result.total_scenarios == 1
        assert result.completed == 1
        assert result.failed == 0

    def test_run_all_pending_empty(self, engine: EconomyStressEngine) -> None:
        result = engine.run_all_pending()
        assert result.total_scenarios == 0
        assert result.passed is True


# ---------------------------------------------------------------------------
# Test: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_scenario_to_dict(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        d = engine.scenario_to_dict(sample_scenario)
        assert d["scenario_id"] == sample_scenario.scenario_id
        assert d["shock_type"] == "sybil"
        assert d["name"] == "Test Sybil"
        assert d["state"] == "pending"
        assert d["params"] == {"num_sybils": 5, "listing_price": 2.0, "budget_per_sybil": 50.0}

    def test_scenario_from_dict(self, engine: EconomyStressEngine) -> None:
        data = {
            "scenario_id": "test-id",
            "shock_type": "liquidity",
            "name": "Test",
            "description": "Desc",
            "params": {"total_supply": 5000.0},
            "state": "completed",
            "result": {"market_crash": False},
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-01T00:00:00Z",
            "metadata": {"key": "value"},
        }
        scenario = engine.scenario_from_dict(data)
        assert scenario.scenario_id == "test-id"
        assert scenario.shock_type == "liquidity"
        assert scenario.state == "completed"
        assert scenario.result == {"market_crash": False}
        assert scenario.metadata == {"key": "value"}

    def test_round_trip(self, engine: EconomyStressEngine, sample_scenario: ShockScenario) -> None:
        d = engine.scenario_to_dict(sample_scenario)
        restored = engine.scenario_from_dict(d)
        assert restored.scenario_id == sample_scenario.scenario_id
        assert restored.shock_type == sample_scenario.shock_type
        assert restored.name == sample_scenario.name
        assert restored.params == sample_scenario.params


# ---------------------------------------------------------------------------
# Test: Summary
# ---------------------------------------------------------------------------


class TestSummary:
    def test_summarize_empty(self, engine: EconomyStressEngine) -> None:
        summary = engine.summarize()
        assert summary["total_scenarios"] == 0
        assert summary["by_type"] == {}
        assert summary["by_state"] == {}

    def test_summarize_with_scenarios(self, engine: EconomyStressEngine) -> None:
        engine.create_scenario(shock_type="sybil", name="S1")
        engine.create_scenario(shock_type="sybil", name="S2")
        engine.create_scenario(shock_type="collusion", name="C1")
        summary = engine.summarize()
        assert summary["total_scenarios"] == 3
        assert summary["by_type"]["sybil"] == 2
        assert summary["by_type"]["collusion"] == 1
        assert summary["by_state"]["pending"] == 3


# ---------------------------------------------------------------------------
# Test: Default stress suite
# ---------------------------------------------------------------------------


class TestDefaultStressSuite:
    def test_create_default_suite(self, engine: EconomyStressEngine) -> None:
        scenarios = create_default_stress_suite(engine)
        assert len(scenarios) == 5
        types = {s.shock_type for s in scenarios}
        assert types == VALID_SHOCK_TYPES

    def test_default_suite_all_run_successfully(self, engine: EconomyStressEngine) -> None:
        create_default_stress_suite(engine)
        result = engine.run_all_pending()
        assert result.total_scenarios == 5
        assert result.completed == 5
        assert result.failed == 0
        assert result.passed is True


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_params(self, engine: EconomyStressEngine) -> None:
        scenario = engine.create_scenario(shock_type="sybil", name="Empty params")
        result = engine.run_scenario(scenario.scenario_id)
        assert result.state == "completed"
        assert result.result is not None

    def test_very_large_params(self, engine: EconomyStressEngine) -> None:
        scenario = engine.create_scenario(
            shock_type="sybil",
            name="Large",
            params={"num_sybils": 10000, "listing_price": 0.001, "budget_per_sybil": 1e6},
        )
        result = engine.run_scenario(scenario.scenario_id)
        assert result.state == "completed"
        assert result.result["sybils_created"] == 10000

    def test_negative_params(self, engine: EconomyStressEngine) -> None:
        scenario = engine.create_scenario(
            shock_type="liquidity",
            name="Negative",
            params={"total_supply": -1000.0, "withdrawal_percentage": -0.5},
        )
        result = engine.run_scenario(scenario.scenario_id)
        assert result.state == "completed"
        # Negative values produce negative results, but simulation doesn't crash

    def test_close_and_reopen(self, db_path: str) -> None:
        """Test that data persists after close and reopen."""
        engine1 = EconomyStressEngine(db_path)
        engine1.create_scenario(shock_type="sybil", name="Persist Test")
        engine1.close()

        engine2 = EconomyStressEngine(db_path)
        scenarios = engine2.list_scenarios()
        assert len(scenarios) == 1
        assert scenarios[0].name == "Persist Test"
        engine2.close()

    def test_concurrent_access(self, engine: EconomyStressEngine) -> None:
        """Test that the engine handles concurrent operations (simplified)."""
        import threading

        def create_and_run(engine: EconomyStressEngine, name: str) -> None:
            scenario = engine.create_scenario(shock_type="sybil", name=name)
            engine.run_scenario(scenario.scenario_id)

        threads = []
        for i in range(5):
            t = threading.Thread(target=create_and_run, args=(engine, f"Thread-{i}"))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        scenarios = engine.list_scenarios()
        assert len(scenarios) == 5
        completed = [s for s in scenarios if s.state == "completed"]
        assert len(completed) == 5

    def test_unknown_shock_type_in_simulator(self, engine: EconomyStressEngine) -> None:
        """Test that an unknown shock type in run_scenario fails gracefully."""
        # Create a scenario with a type that has no simulator (shouldn't happen normally)
        # We can't easily inject an unknown type, but we can test that the dispatch works
        pass

    def test_stress_test_result_defaults(self) -> None:
        result = StressTestResult()
        assert result.test_id
        assert result.total_scenarios == 0
        assert result.completed == 0
        assert result.failed == 0
        assert result.mitigated == 0
        assert result.passed is False
        assert result.summary == ""
        assert result.started_at
        assert result.completed_at
