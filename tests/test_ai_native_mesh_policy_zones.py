"""
Tests for mesh policy zones: local-only, org-only, approved-peer, and public routing.
"""

import json
import os
import tempfile
import uuid

import pytest

from agent_environment_lab.ai_native.mesh_policy_zones import (
    MeshPolicyZone,
    MeshPolicyZones,
    ZoneAssignment,
    ZoneRoutingDecision,
    UnknownZoneError,
    ZoneRoutingDeniedError,
    parse_zone,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_agent_id() -> str:
    return f"agent-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Tests for MeshPolicyZone enum
# ---------------------------------------------------------------------------


class TestMeshPolicyZone:
    def test_zone_ordering(self) -> None:
        """Verify zone ordering: LOCAL_ONLY < ORG_ONLY < APPROVED_PEER < PUBLIC."""
        assert MeshPolicyZone.LOCAL_ONLY.allows(MeshPolicyZone.LOCAL_ONLY) is True
        assert MeshPolicyZone.LOCAL_ONLY.allows(MeshPolicyZone.ORG_ONLY) is False
        assert MeshPolicyZone.LOCAL_ONLY.allows(MeshPolicyZone.APPROVED_PEER) is False
        assert MeshPolicyZone.LOCAL_ONLY.allows(MeshPolicyZone.PUBLIC) is False

        assert MeshPolicyZone.ORG_ONLY.allows(MeshPolicyZone.LOCAL_ONLY) is True
        assert MeshPolicyZone.ORG_ONLY.allows(MeshPolicyZone.ORG_ONLY) is True
        assert MeshPolicyZone.ORG_ONLY.allows(MeshPolicyZone.APPROVED_PEER) is False
        assert MeshPolicyZone.ORG_ONLY.allows(MeshPolicyZone.PUBLIC) is False

        assert MeshPolicyZone.APPROVED_PEER.allows(MeshPolicyZone.LOCAL_ONLY) is True
        assert MeshPolicyZone.APPROVED_PEER.allows(MeshPolicyZone.ORG_ONLY) is True
        assert MeshPolicyZone.APPROVED_PEER.allows(MeshPolicyZone.APPROVED_PEER) is True
        assert MeshPolicyZone.APPROVED_PEER.allows(MeshPolicyZone.PUBLIC) is False

        assert MeshPolicyZone.PUBLIC.allows(MeshPolicyZone.LOCAL_ONLY) is True
        assert MeshPolicyZone.PUBLIC.allows(MeshPolicyZone.ORG_ONLY) is True
        assert MeshPolicyZone.PUBLIC.allows(MeshPolicyZone.APPROVED_PEER) is True
        assert MeshPolicyZone.PUBLIC.allows(MeshPolicyZone.PUBLIC) is True

    def test_parse_zone_valid(self) -> None:
        """Verify parse_zone returns correct enum values."""
        assert parse_zone("local_only") == MeshPolicyZone.LOCAL_ONLY
        assert parse_zone("org_only") == MeshPolicyZone.ORG_ONLY
        assert parse_zone("approved_peer") == MeshPolicyZone.APPROVED_PEER
        assert parse_zone("public") == MeshPolicyZone.PUBLIC

    def test_parse_zone_invalid(self) -> None:
        """Verify parse_zone raises UnknownZoneError for invalid names."""
        with pytest.raises(UnknownZoneError):
            parse_zone("invalid_zone")
        with pytest.raises(UnknownZoneError):
            parse_zone("")
        with pytest.raises(UnknownZoneError):
            parse_zone("LOCAL_ONLY")  # wrong case


# ---------------------------------------------------------------------------
# Tests for MeshPolicyZones
# ---------------------------------------------------------------------------


class TestMeshPolicyZones:
    def test_assign_and_get_zone(self) -> None:
        """Test basic zone assignment and retrieval."""
        zones = MeshPolicyZones()
        agent_id = _make_agent_id()

        # Initially no zone
        assert zones.get_zone(agent_id) is None

        # Assign to LOCAL_ONLY
        assignment = zones.assign_zone(
            agent_id=agent_id,
            zone=MeshPolicyZone.LOCAL_ONLY,
            assigned_by="test",
            reason="unit test",
        )
        assert assignment.agent_id == agent_id
        assert assignment.zone == MeshPolicyZone.LOCAL_ONLY
        assert assignment.assigned_by == "test"
        assert assignment.reason == "unit test"

        # Retrieve
        assert zones.get_zone(agent_id) == MeshPolicyZone.LOCAL_ONLY

        zones.close()

    def test_reassign_zone(self) -> None:
        """Test reassigning an agent to a different zone."""
        zones = MeshPolicyZones()
        agent_id = _make_agent_id()

        zones.assign_zone(agent_id, MeshPolicyZone.LOCAL_ONLY, "test")
        assert zones.get_zone(agent_id) == MeshPolicyZone.LOCAL_ONLY

        # Reassign to PUBLIC
        zones.assign_zone(agent_id, MeshPolicyZone.PUBLIC, "test", "upgrade")
        assert zones.get_zone(agent_id) == MeshPolicyZone.PUBLIC

        # Check transition log
        transitions = zones.get_transition_log(agent_id=agent_id)
        assert len(transitions) == 2
        assert transitions[1]["old_zone"] == "local_only"
        assert transitions[1]["new_zone"] == "public"

        zones.close()

    def test_remove_assignment(self) -> None:
        """Test removing a zone assignment."""
        zones = MeshPolicyZones()
        agent_id = _make_agent_id()

        zones.assign_zone(agent_id, MeshPolicyZone.ORG_ONLY, "test")
        assert zones.get_zone(agent_id) == MeshPolicyZone.ORG_ONLY

        removed = zones.remove_assignment(agent_id)
        assert removed is True
        assert zones.get_zone(agent_id) is None

        # Removing again returns False
        assert zones.remove_assignment(agent_id) is False

        zones.close()

    def test_list_assignments(self) -> None:
        """Test listing all zone assignments."""
        zones = MeshPolicyZones()
        agent_a = _make_agent_id()
        agent_b = _make_agent_id()

        zones.assign_zone(agent_a, MeshPolicyZone.LOCAL_ONLY, "test")
        zones.assign_zone(agent_b, MeshPolicyZone.PUBLIC, "test")

        assignments = zones.list_assignments()
        assert len(assignments) == 2
        zones_by_agent = {a.agent_id: a.zone for a in assignments}
        assert zones_by_agent[agent_a] == MeshPolicyZone.LOCAL_ONLY
        assert zones_by_agent[agent_b] == MeshPolicyZone.PUBLIC

        zones.close()

    def test_list_agents_in_zone(self) -> None:
        """Test listing agents by zone."""
        zones = MeshPolicyZones()
        agent_a = _make_agent_id()
        agent_b = _make_agent_id()
        agent_c = _make_agent_id()

        zones.assign_zone(agent_a, MeshPolicyZone.LOCAL_ONLY, "test")
        zones.assign_zone(agent_b, MeshPolicyZone.LOCAL_ONLY, "test")
        zones.assign_zone(agent_c, MeshPolicyZone.PUBLIC, "test")

        local_agents = zones.list_agents_in_zone(MeshPolicyZone.LOCAL_ONLY)
        assert sorted(local_agents) == sorted([agent_a, agent_b])

        public_agents = zones.list_agents_in_zone(MeshPolicyZone.PUBLIC)
        assert public_agents == [agent_c]

        org_agents = zones.list_agents_in_zone(MeshPolicyZone.ORG_ONLY)
        assert org_agents == []

        zones.close()

    # ------------------------------------------------------------------
    # Routing policy tests
    # ------------------------------------------------------------------

    def test_routing_local_only_to_local_only_allowed(self) -> None:
        """Test LOCAL_ONLY can route to LOCAL_ONLY."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.LOCAL_ONLY, "test")
        zones.assign_zone(target, MeshPolicyZone.LOCAL_ONLY, "test")

        decision = zones.check_routing(sender, target, "test.message")
        assert decision.allowed is True
        assert decision.sender_zone == MeshPolicyZone.LOCAL_ONLY
        assert decision.target_zone == MeshPolicyZone.LOCAL_ONLY

        zones.close()

    def test_routing_local_only_to_org_only_denied(self) -> None:
        """Test LOCAL_ONLY cannot route to ORG_ONLY."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.LOCAL_ONLY, "test")
        zones.assign_zone(target, MeshPolicyZone.ORG_ONLY, "test")

        decision = zones.check_routing(sender, target, "test.message")
        assert decision.allowed is False
        assert "does not allow" in decision.reason

        zones.close()

    def test_routing_org_only_to_local_only_allowed(self) -> None:
        """Test ORG_ONLY can route to LOCAL_ONLY."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.ORG_ONLY, "test")
        zones.assign_zone(target, MeshPolicyZone.LOCAL_ONLY, "test")

        decision = zones.check_routing(sender, target, "test.message")
        assert decision.allowed is True

        zones.close()

    def test_routing_org_only_to_approved_peer_denied(self) -> None:
        """Test ORG_ONLY cannot route to APPROVED_PEER."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.ORG_ONLY, "test")
        zones.assign_zone(target, MeshPolicyZone.APPROVED_PEER, "test")

        decision = zones.check_routing(sender, target, "test.message")
        assert decision.allowed is False

        zones.close()

    def test_routing_approved_peer_to_org_only_allowed(self) -> None:
        """Test APPROVED_PEER can route to ORG_ONLY."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.APPROVED_PEER, "test")
        zones.assign_zone(target, MeshPolicyZone.ORG_ONLY, "test")

        decision = zones.check_routing(sender, target, "test.message")
        assert decision.allowed is True

        zones.close()

    def test_routing_approved_peer_to_public_denied(self) -> None:
        """Test APPROVED_PEER cannot route to PUBLIC."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.APPROVED_PEER, "test")
        zones.assign_zone(target, MeshPolicyZone.PUBLIC, "test")

        decision = zones.check_routing(sender, target, "test.message")
        assert decision.allowed is False

        zones.close()

    def test_routing_public_to_all_zones_allowed(self) -> None:
        """Test PUBLIC can route to all zones."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.PUBLIC, "test")

        for target_zone in MeshPolicyZone:
            target = _make_agent_id()
            zones.assign_zone(target, target_zone, "test")
            decision = zones.check_routing(sender, target, "test.message")
            assert decision.allowed is True, f"PUBLIC -> {target_zone.value} should be allowed"

        zones.close()

    def test_routing_sender_no_zone_denied(self) -> None:
        """Test routing is denied when sender has no zone."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(target, MeshPolicyZone.LOCAL_ONLY, "test")

        decision = zones.check_routing(sender, target, "test.message")
        assert decision.allowed is False
        assert "no zone assignment" in decision.reason

        zones.close()

    def test_routing_target_no_zone_denied(self) -> None:
        """Test routing is denied when target has no zone."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.PUBLIC, "test")

        decision = zones.check_routing(sender, target, "test.message")
        assert decision.allowed is False
        assert "no zone assignment" in decision.reason

        zones.close()

    # ------------------------------------------------------------------
    # History and inspection tests
    # ------------------------------------------------------------------

    def test_routing_decision_history(self) -> None:
        """Test that routing decisions are recorded and retrievable."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.LOCAL_ONLY, "test")
        zones.assign_zone(target, MeshPolicyZone.LOCAL_ONLY, "test")

        # Make a routing check
        decision = zones.check_routing(sender, target, "test.message", {"key": "value"})
        assert decision.allowed is True

        # Retrieve history
        history = zones.get_routing_decisions(sender_agent_id=sender)
        assert len(history) == 1
        assert history[0]["sender_agent_id"] == sender
        assert history[0]["target_agent_id"] == target
        assert history[0]["allowed"] == 1
        assert history[0]["message_type"] == "test.message"

        # Filter by target
        history_target = zones.get_routing_decisions(target_agent_id=target)
        assert len(history_target) == 1

        # No matches
        history_none = zones.get_routing_decisions(sender_agent_id="nonexistent")
        assert len(history_none) == 0

        zones.close()

    def test_transition_log(self) -> None:
        """Test that zone transitions are logged."""
        zones = MeshPolicyZones()
        agent_id = _make_agent_id()

        # Initial assignment
        zones.assign_zone(agent_id, MeshPolicyZone.LOCAL_ONLY, "admin", "initial")
        transitions = zones.get_transition_log(agent_id=agent_id)
        assert len(transitions) == 1
        assert transitions[0]["old_zone"] is None
        assert transitions[0]["new_zone"] == "local_only"
        assert transitions[0]["changed_by"] == "admin"
        assert transitions[0]["reason"] == "initial"

        # Reassignment
        zones.assign_zone(agent_id, MeshPolicyZone.PUBLIC, "admin", "upgrade")
        transitions = zones.get_transition_log(agent_id=agent_id)
        assert len(transitions) == 2
        assert transitions[1]["old_zone"] == "local_only"
        assert transitions[1]["new_zone"] == "public"

        # Removal
        zones.remove_assignment(agent_id)
        transitions = zones.get_transition_log(agent_id=agent_id)
        assert len(transitions) == 3
        assert transitions[2]["old_zone"] == "public"
        assert transitions[2]["new_zone"] == "none"

        zones.close()

    # ------------------------------------------------------------------
    # Serialization tests
    # ------------------------------------------------------------------

    def test_to_dict_and_from_dict(self) -> None:
        """Test serialization round-trip."""
        zones = MeshPolicyZones()
        agent_a = _make_agent_id()
        agent_b = _make_agent_id()

        zones.assign_zone(agent_a, MeshPolicyZone.LOCAL_ONLY, "admin", "test a")
        zones.assign_zone(agent_b, MeshPolicyZone.PUBLIC, "admin", "test b")

        data = zones.to_dict()
        assert len(data["assignments"]) == 2
        assert data["exported_at"] is not None

        # Reconstruct
        zones2 = MeshPolicyZones.from_dict(data)
        assert zones2.get_zone(agent_a) == MeshPolicyZone.LOCAL_ONLY
        assert zones2.get_zone(agent_b) == MeshPolicyZone.PUBLIC

        zones.close()
        zones2.close()

    def test_from_dict_empty(self) -> None:
        """Test from_dict with empty data."""
        zones = MeshPolicyZones.from_dict({"assignments": []})
        assert zones.list_assignments() == []
        zones.close()

    # ------------------------------------------------------------------
    # Edge case tests
    # ------------------------------------------------------------------

    def test_multiple_agents_same_zone(self) -> None:
        """Test multiple agents in the same zone."""
        zones = MeshPolicyZones()
        agents = [_make_agent_id() for _ in range(5)]

        for agent in agents:
            zones.assign_zone(agent, MeshPolicyZone.ORG_ONLY, "test")

        org_agents = zones.list_agents_in_zone(MeshPolicyZone.ORG_ONLY)
        assert len(org_agents) == 5
        assert sorted(org_agents) == sorted(agents)

        zones.close()

    def test_routing_decision_persistence(self) -> None:
        """Test that routing decisions persist across instances with file DB."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            zones = MeshPolicyZones(db_path=db_path)
            sender = _make_agent_id()
            target = _make_agent_id()

            zones.assign_zone(sender, MeshPolicyZone.LOCAL_ONLY, "test")
            zones.assign_zone(target, MeshPolicyZone.LOCAL_ONLY, "test")
            zones.check_routing(sender, target, "test.message")
            zones.close()

            # Reopen and verify history
            zones2 = MeshPolicyZones(db_path=db_path)
            history = zones2.get_routing_decisions()
            assert len(history) == 1
            assert history[0]["sender_agent_id"] == sender
            assert history[0]["target_agent_id"] == target
            zones2.close()
        finally:
            os.unlink(db_path)

    def test_denied_routing_reason_includes_zone_names(self) -> None:
        """Test that denied routing reasons include zone names."""
        zones = MeshPolicyZones()
        sender = _make_agent_id()
        target = _make_agent_id()

        zones.assign_zone(sender, MeshPolicyZone.LOCAL_ONLY, "test")
        zones.assign_zone(target, MeshPolicyZone.PUBLIC, "test")

        decision = zones.check_routing(sender, target, "test.message")
        assert decision.allowed is False
        assert "local_only" in decision.reason
        assert "public" in decision.reason

        zones.close()
