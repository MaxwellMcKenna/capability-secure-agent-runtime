"""
Tests for distributed mesh integration: peer loss, duplicate messages,
stale revocation, and capsule conflict.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid

import pytest

from agent_environment_lab.ai_native.distributed_mesh_integration import (
    DistributedMeshSimulator,
    DistributedMeshIntegrationError,
    PeerLossError,
    DuplicateMessageError,
    StaleRevocationError,
    CapsuleConflictError,
    PeerSimulationConfig,
    MeshSimulationResult,
)
from agent_environment_lab.ai_native.mesh_policy_zones import MeshPolicyZone


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def simulator(db_path: str) -> DistributedMeshSimulator:
    """Create a DistributedMeshSimulator with a temporary database."""
    sim = DistributedMeshSimulator(db_path=db_path)
    yield sim
    sim.close()


@pytest.fixture
def two_peers(simulator: DistributedMeshSimulator) -> DistributedMeshSimulator:
    """Register two peers (alpha and beta) in the simulator."""
    simulator.register_peer(PeerSimulationConfig(
        peer_id="peer-alpha",
        display_name="Alpha",
        endpoint="http://alpha:8080",
        secret=b"alpha-secret-32bytes!",
        zone=MeshPolicyZone.PUBLIC,
        capabilities=["compute", "storage"],
    ))
    simulator.register_peer(PeerSimulationConfig(
        peer_id="peer-beta",
        display_name="Beta",
        endpoint="http://beta:8080",
        secret=b"beta-secret-32bytes!!",
        zone=MeshPolicyZone.PUBLIC,
        capabilities=["compute", "ml"],
    ))
    return simulator


@pytest.fixture
def three_peers(two_peers: DistributedMeshSimulator) -> DistributedMeshSimulator:
    """Register a third peer (gamma) in the simulator."""
    two_peers.register_peer(PeerSimulationConfig(
        peer_id="peer-gamma",
        display_name="Gamma",
        endpoint="http://gamma:8080",
        secret=b"gamma-secret-32bytes",
        zone=MeshPolicyZone.ORG_ONLY,
        capabilities=["storage"],
    ))
    return two_peers


# ---------------------------------------------------------------------------
# Tests: Peer registration
# ---------------------------------------------------------------------------


class TestPeerRegistration:
    """Tests for peer registration in the simulator."""

    def test_register_peer(self, simulator: DistributedMeshSimulator) -> None:
        """Registering a peer should succeed."""
        config = PeerSimulationConfig(
            peer_id="test-peer",
            display_name="Test",
            endpoint="http://test:8080",
            secret=b"test-secret-32bytes!",
        )
        simulator.register_peer(config)
        assert simulator.get_peer("test-peer") == config
        assert simulator.is_peer_alive("test-peer") is True

    def test_register_duplicate_peer(self, simulator: DistributedMeshSimulator) -> None:
        """Registering a duplicate peer should raise ValueError."""
        config = PeerSimulationConfig(
            peer_id="test-peer",
            display_name="Test",
            endpoint="http://test:8080",
            secret=b"test-secret-32bytes!",
        )
        simulator.register_peer(config)
        with pytest.raises(ValueError, match="already registered"):
            simulator.register_peer(config)

    def test_get_unknown_peer(self, simulator: DistributedMeshSimulator) -> None:
        """Getting an unknown peer should raise KeyError."""
        with pytest.raises(KeyError, match="not found"):
            simulator.get_peer("nonexistent")

    def test_peer_alive_status(self, simulator: DistributedMeshSimulator) -> None:
        """Setting peer alive status should work."""
        config = PeerSimulationConfig(
            peer_id="test-peer",
            display_name="Test",
            endpoint="http://test:8080",
            secret=b"test-secret-32bytes!",
        )
        simulator.register_peer(config)
        assert simulator.is_peer_alive("test-peer") is True
        simulator.set_peer_alive("test-peer", False)
        assert simulator.is_peer_alive("test-peer") is False
        simulator.set_peer_alive("test-peer", True)
        assert simulator.is_peer_alive("test-peer") is True


# ---------------------------------------------------------------------------
# Tests: Peer loss scenario
# ---------------------------------------------------------------------------


class TestPeerLoss:
    """Tests for peer loss detection and handling."""

    def test_peer_loss_detected(self, two_peers: DistributedMeshSimulator) -> None:
        """Peer loss should be detected and recorded."""
        result = two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="peer-alpha",
            timeout_seconds=1.0,
        )
        assert result.success is True
        assert result.scenario_name == "peer_loss_peer-beta_observed_by_peer-alpha"
        assert len(result.events) > 0

        # Check that the lost peer is marked unreachable
        assert two_peers.is_peer_alive("peer-beta") is False

        # Check that liveness was recorded
        assert len(result.peer_liveness) > 0
        assert result.peer_liveness[0]["status"] == "unreachable"

    def test_peer_loss_unknown_lost_peer(self, two_peers: DistributedMeshSimulator) -> None:
        """Peer loss with unknown lost peer should fail."""
        result = two_peers.simulate_peer_loss(
            lost_peer_id="nonexistent",
            observer_peer_id="peer-alpha",
        )
        assert result.success is False
        assert "not registered" in result.error

    def test_peer_loss_unknown_observer(self, two_peers: DistributedMeshSimulator) -> None:
        """Peer loss with unknown observer should fail."""
        result = two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="nonexistent",
        )
        assert result.success is False
        assert "not registered" in result.error

    def test_peer_loss_same_peer(self, two_peers: DistributedMeshSimulator) -> None:
        """Peer loss with same peer as lost and observer should work."""
        result = two_peers.simulate_peer_loss(
            lost_peer_id="peer-alpha",
            observer_peer_id="peer-alpha",
        )
        assert result.success is True

    def test_peer_loss_events_logged(self, two_peers: DistributedMeshSimulator) -> None:
        """Peer loss should log events."""
        result = two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="peer-alpha",
        )
        step_names = [e["step"] for e in result.events]
        assert "mark_unreachable" in step_names
        assert "send_attempt" in step_names
        assert "failure_recorded" in step_names


# ---------------------------------------------------------------------------
# Tests: Duplicate message scenario
# ---------------------------------------------------------------------------


class TestDuplicateMessage:
    """Tests for duplicate message detection and rejection."""

    def test_duplicate_detected(self, two_peers: DistributedMeshSimulator) -> None:
        """Duplicate messages should be detected and rejected."""
        result = two_peers.simulate_duplicate_message(
            sender_id="peer-alpha",
            recipient_id="peer-beta",
        )
        assert result.success is True
        assert result.scenario_name == "duplicate_message_peer-alpha_to_peer-beta"

        # Check that the duplicate was rejected
        steps = {e["step"]: e for e in result.events}
        assert steps["duplicate_receive"]["rejected"] is True

    def test_duplicate_ack_sent(self, two_peers: DistributedMeshSimulator) -> None:
        """A duplicate acknowledgement should be sent back to the sender."""
        result = two_peers.simulate_duplicate_message(
            sender_id="peer-alpha",
            recipient_id="peer-beta",
        )
        steps = {e["step"]: e for e in result.events}
        assert steps["ack_check"]["duplicate_acks"] >= 1

    def test_duplicate_unknown_sender(self, two_peers: DistributedMeshSimulator) -> None:
        """Duplicate message with unknown sender should fail."""
        result = two_peers.simulate_duplicate_message(
            sender_id="nonexistent",
            recipient_id="peer-beta",
        )
        assert result.success is False
        assert "not registered" in result.error

    def test_duplicate_unknown_recipient(self, two_peers: DistributedMeshSimulator) -> None:
        """Duplicate message with unknown recipient should fail."""
        result = two_peers.simulate_duplicate_message(
            sender_id="peer-alpha",
            recipient_id="nonexistent",
        )
        assert result.success is False
        assert "not registered" in result.error

    def test_duplicate_first_message_accepted(self, two_peers: DistributedMeshSimulator) -> None:
        """The first message should be accepted."""
        result = two_peers.simulate_duplicate_message(
            sender_id="peer-alpha",
            recipient_id="peer-beta",
        )
        steps = {e["step"]: e for e in result.events}
        assert steps["first_receive"]["accepted"] is True

    def test_duplicate_events_logged(self, two_peers: DistributedMeshSimulator) -> None:
        """Duplicate message scenario should log events."""
        result = two_peers.simulate_duplicate_message(
            sender_id="peer-alpha",
            recipient_id="peer-beta",
        )
        step_names = [e["step"] for e in result.events]
        assert "first_send" in step_names
        assert "first_receive" in step_names
        assert "duplicate_send" in step_names
        assert "duplicate_receive" in step_names
        assert "ack_check" in step_names


# ---------------------------------------------------------------------------
# Tests: Stale revocation scenario
# ---------------------------------------------------------------------------


class TestStaleRevocation:
    """Tests for stale revocation detection."""

    def test_stale_revocation_detected(self, two_peers: DistributedMeshSimulator) -> None:
        """Stale revocations should be detected."""
        result = two_peers.simulate_stale_revocation(
            issuer_id="peer-alpha",
            target_id="peer-beta",
        )
        assert result.success is True
        assert result.scenario_name == "stale_revocation_peer-alpha_revokes_peer-beta"

        # Check that stale revocation was detected
        steps = {e["step"]: e for e in result.events}
        assert steps["stale_revocation_detected"]["stale"] is True

    def test_stale_revocation_unknown_issuer(self, two_peers: DistributedMeshSimulator) -> None:
        """Stale revocation with unknown issuer should fail."""
        result = two_peers.simulate_stale_revocation(
            issuer_id="nonexistent",
            target_id="peer-beta",
        )
        assert result.success is False
        assert "not registered" in result.error

    def test_stale_revocation_unknown_target(self, two_peers: DistributedMeshSimulator) -> None:
        """Stale revocation with unknown target should fail."""
        result = two_peers.simulate_stale_revocation(
            issuer_id="peer-alpha",
            target_id="nonexistent",
        )
        assert result.success is False
        assert "not registered" in result.error

    def test_stale_revocation_events_logged(self, two_peers: DistributedMeshSimulator) -> None:
        """Stale revocation scenario should log events."""
        result = two_peers.simulate_stale_revocation(
            issuer_id="peer-alpha",
            target_id="peer-beta",
        )
        step_names = [e["step"] for e in result.events]
        assert "token_issued" in step_names
        assert "token_revoked" in step_names
        assert "revoked_token_use_denied" in step_names
        assert "stale_revocation_detected" in step_names

    def test_stale_revocation_denies_use(self, two_peers: DistributedMeshSimulator) -> None:
        """Using a revoked token should be denied."""
        result = two_peers.simulate_stale_revocation(
            issuer_id="peer-alpha",
            target_id="peer-beta",
        )
        steps = {e["step"]: e for e in result.events}
        assert steps["revoked_token_use_denied"]["result"] == "denied"


# ---------------------------------------------------------------------------
# Tests: Capsule conflict scenario
# ---------------------------------------------------------------------------


class TestCapsuleConflict:
    """Tests for capsule conflict detection."""

    def test_capsule_conflict_detected(self, two_peers: DistributedMeshSimulator) -> None:
        """Capsule conflicts should be detected."""
        capsule_id = f"capsule-{uuid.uuid4().hex[:8]}"
        result = two_peers.simulate_capsule_conflict(
            peer_a_id="peer-alpha",
            peer_b_id="peer-beta",
            capsule_id=capsule_id,
        )
        assert result.success is True
        assert result.scenario_name == f"capsule_conflict_{capsule_id}_between_peer-alpha_and_peer-beta"

        # Check that conflicts were detected
        assert len(result.capsule_conflicts) > 0
        assert result.capsule_conflicts[0]["capsule_id"] == capsule_id

    def test_capsule_conflict_unknown_peer_a(self, two_peers: DistributedMeshSimulator) -> None:
        """Capsule conflict with unknown peer A should fail."""
        result = two_peers.simulate_capsule_conflict(
            peer_a_id="nonexistent",
            peer_b_id="peer-beta",
            capsule_id="test-capsule",
        )
        assert result.success is False
        assert "not registered" in result.error

    def test_capsule_conflict_unknown_peer_b(self, two_peers: DistributedMeshSimulator) -> None:
        """Capsule conflict with unknown peer B should fail."""
        result = two_peers.simulate_capsule_conflict(
            peer_a_id="peer-alpha",
            peer_b_id="nonexistent",
            capsule_id="test-capsule",
        )
        assert result.success is False
        assert "not registered" in result.error

    def test_capsule_conflict_events_logged(self, two_peers: DistributedMeshSimulator) -> None:
        """Capsule conflict scenario should log events."""
        capsule_id = f"capsule-{uuid.uuid4().hex[:8]}"
        result = two_peers.simulate_capsule_conflict(
            peer_a_id="peer-alpha",
            peer_b_id="peer-beta",
            capsule_id=capsule_id,
        )
        step_names = [e["step"] for e in result.events]
        assert "peer_a_created" in step_names
        assert "peer_a_exported" in step_names
        assert "peer_b_imported" in step_names
        assert "peer_a_modified" in step_names
        assert "peer_b_modified" in step_names
        assert "conflict_check" in step_names

    def test_capsule_conflict_has_details(self, two_peers: DistributedMeshSimulator) -> None:
        """Capsule conflict should have detailed information."""
        capsule_id = f"capsule-{uuid.uuid4().hex[:8]}"
        result = two_peers.simulate_capsule_conflict(
            peer_a_id="peer-alpha",
            peer_b_id="peer-beta",
            capsule_id=capsule_id,
        )
        conflict = result.capsule_conflicts[0]
        assert conflict["capsule_id"] == capsule_id
        assert conflict["local_updated_at"] != ""
        assert conflict["incoming_updated_at"] != ""
        assert conflict["local_hash"] != ""
        assert conflict["incoming_hash"] != ""


# ---------------------------------------------------------------------------
# Tests: Simulation history and results
# ---------------------------------------------------------------------------


class TestSimulationHistory:
    """Tests for simulation event and result history."""

    def test_events_stored(self, two_peers: DistributedMeshSimulator) -> None:
        """Simulation events should be stored in the database."""
        two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="peer-alpha",
        )
        events = two_peers.get_simulation_events()
        assert len(events) > 0

    def test_events_filtered_by_scenario(self, two_peers: DistributedMeshSimulator) -> None:
        """Events should be filterable by scenario."""
        result = two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="peer-alpha",
        )
        events = two_peers.get_simulation_events(scenario=result.scenario_name)
        assert len(events) > 0
        for e in events:
            assert e["scenario"] == result.scenario_name

    def test_results_stored(self, two_peers: DistributedMeshSimulator) -> None:
        """Simulation results should be stored in the database."""
        two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="peer-alpha",
        )
        results = two_peers.get_simulation_results()
        assert len(results) > 0

    def test_results_filtered_by_scenario(self, two_peers: DistributedMeshSimulator) -> None:
        """Results should be filterable by scenario."""
        result = two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="peer-alpha",
        )
        results = two_peers.get_simulation_results(scenario=result.scenario_name)
        assert len(results) > 0
        for r in results:
            assert r["scenario"] == result.scenario_name

    def test_multiple_scenarios_stored(self, two_peers: DistributedMeshSimulator) -> None:
        """Multiple scenarios should all be stored."""
        two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="peer-alpha",
        )
        two_peers.simulate_duplicate_message(
            sender_id="peer-alpha",
            recipient_id="peer-beta",
        )
        two_peers.simulate_stale_revocation(
            issuer_id="peer-alpha",
            target_id="peer-beta",
        )

        events = two_peers.get_simulation_events()
        results = two_peers.get_simulation_results()
        assert len(events) >= 3
        assert len(results) >= 3


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases in distributed mesh integration."""

    def test_three_peers_peer_loss(self, three_peers: DistributedMeshSimulator) -> None:
        """Peer loss should work with three peers."""
        result = three_peers.simulate_peer_loss(
            lost_peer_id="peer-gamma",
            observer_peer_id="peer-alpha",
        )
        assert result.success is True

    def test_three_peers_duplicate(self, three_peers: DistributedMeshSimulator) -> None:
        """Duplicate message should work with three peers."""
        result = three_peers.simulate_duplicate_message(
            sender_id="peer-alpha",
            recipient_id="peer-gamma",
        )
        assert result.success is True

    def test_three_peers_capsule_conflict(self, three_peers: DistributedMeshSimulator) -> None:
        """Capsule conflict should work with three peers."""
        capsule_id = f"capsule-{uuid.uuid4().hex[:8]}"
        result = three_peers.simulate_capsule_conflict(
            peer_a_id="peer-alpha",
            peer_b_id="peer-gamma",
            capsule_id=capsule_id,
        )
        assert result.success is True

    def test_simulation_result_fields(self, two_peers: DistributedMeshSimulator) -> None:
        """MeshSimulationResult should have all expected fields."""
        result = two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="peer-alpha",
        )
        assert isinstance(result, MeshSimulationResult)
        assert result.scenario_name != ""
        assert isinstance(result.success, bool)
        assert isinstance(result.error, str)
        assert isinstance(result.events, list)
        assert isinstance(result.peer_liveness, list)
        assert isinstance(result.delivery_records, list)
        assert isinstance(result.capsule_conflicts, list)
        assert isinstance(result.route_decisions, list)

    def test_peer_simulation_config_defaults(self) -> None:
        """PeerSimulationConfig should have sensible defaults."""
        config = PeerSimulationConfig(
            peer_id="test",
            display_name="Test",
            endpoint="http://test:8080",
            secret=b"test-secret-32bytes!",
        )
        assert config.zone == MeshPolicyZone.PUBLIC
        assert config.capabilities == ["compute", "storage"]
        assert config.metadata == {}

    def test_close_then_operations_raise(self, simulator: DistributedMeshSimulator) -> None:
        """Operations after close should raise."""
        simulator.close()
        with pytest.raises(Exception):
            simulator.simulate_peer_loss(
                lost_peer_id="peer-beta",
                observer_peer_id="peer-alpha",
            )


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for serialization of simulation data."""

    def test_simulation_result_to_dict(self, two_peers: DistributedMeshSimulator) -> None:
        """MeshSimulationResult should be convertible to dict."""
        result = two_peers.simulate_peer_loss(
            lost_peer_id="peer-beta",
            observer_peer_id="peer-alpha",
        )
        data = {
            "scenario_name": result.scenario_name,
            "success": result.success,
            "error": result.error,
            "events": result.events,
            "peer_liveness": result.peer_liveness,
            "delivery_records": result.delivery_records,
            "capsule_conflicts": result.capsule_conflicts,
            "route_decisions": result.route_decisions,
        }
        json_str = json.dumps(data, sort_keys=True)
        parsed = json.loads(json_str)
        assert parsed["scenario_name"] == result.scenario_name
        assert parsed["success"] == result.success

    def test_peer_simulation_config_to_dict(self) -> None:
        """PeerSimulationConfig should be convertible to dict."""
        config = PeerSimulationConfig(
            peer_id="test-peer",
            display_name="Test",
            endpoint="http://test:8080",
            secret=b"test-secret-32bytes!",
            zone=MeshPolicyZone.ORG_ONLY,
            capabilities=["compute"],
            metadata={"key": "value"},
        )
        data = {
            "peer_id": config.peer_id,
            "display_name": config.display_name,
            "endpoint": config.endpoint,
            "zone": config.zone.value,
            "capabilities": config.capabilities,
            "metadata": config.metadata,
        }
        json_str = json.dumps(data, sort_keys=True)
        parsed = json.loads(json_str)
        assert parsed["peer_id"] == "test-peer"
        assert parsed["zone"] == "org_only"
        assert parsed["capabilities"] == ["compute"]
        assert parsed["metadata"] == {"key": "value"}
