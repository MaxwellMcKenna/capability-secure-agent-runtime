"""Tests for reputation and network effects simulator."""

import pytest

from agent_environment_lab.ai_native.reputation_and_network_effects_simulator import (
    ReputationAndNetworkEffectsSimulator,
    create_simulator,
    AgentNotFoundError,
    InsufficientProofError,
    SimulatorError,
)


class TestReputationSimulator:
    def test_create_simulator_factory(self):
        sim = create_simulator()
        assert isinstance(sim, ReputationAndNetworkEffectsSimulator)
        sim.close()

    def test_add_agent(self):
        sim = create_simulator()
        state = sim.add_agent("agent-1", "Test Agent", ["cap-x"])
        assert state.agent_id == "agent-1"
        assert state.display_name == "Test Agent"
        assert "cap-x" in state.capabilities
        sim.close()

    def test_add_agent_duplicate_raises(self):
        sim = create_simulator()
        sim.add_agent("agent-1", "Test Agent", ["cap-x"])
        with pytest.raises(SimulatorError):
            sim.add_agent("agent-1", "Test Agent 2", ["cap-y"])
        sim.close()

    def test_record_verified_work_updates_reputation(self):
        sim = create_simulator()
        sim.add_agent("agent-1", "Worker", ["cap-x"])
        sim.record_verified_work(
            "agent-1",
            "cap-x",
            "test work",
            "echo",  # no real verifier, but the simulator accepts any grant_id
            grant_id="any",
        )
        state = sim.get_agent("agent-1")
        assert state.reputation_score > 0.0
        assert len(state.completed_work) == 1
        sim.close()

    def test_record_conformance_updates_state(self):
        sim = create_simulator()
        sim.add_agent("agent-1", "Agent", ["cap-x"])
        sim.record_conformance("agent-1", "cap-x", True, score=0.9)
        state = sim.get_agent("agent-1")
        assert len(state.conformance_results) == 1
        assert state.conformance_score("cap-x") == pytest.approx(0.9)
        sim.close()
