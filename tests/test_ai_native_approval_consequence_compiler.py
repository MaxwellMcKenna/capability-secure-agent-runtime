"""
Tests for the approval consequence compiler.

Covers success, denial/failure (authority denied), serialization form,
and an edge case with missing cost estimate.
"""

import unittest
from dataclasses import asdict

from agent_environment_lab.ai_native.approval_consequence_compiler import (
    ApprovalConsequenceCompiler,
)
from agent_environment_lab.ai_native.approval_queue import ConsequenceSummary
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.cost_model import CostEstimate, RiskEstimate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _first_grant_id(wallet: CapabilityWallet) -> str:
    grants = wallet.list()
    assert grants, "No grants available"
    return grants[0].grant_id


def _dummy_side_effect(allowed: bool, reason: str, risk: str):
    """Return a simple object that mimics a SideEffectResult for testing."""
    return type("DummySideEffect", (), {"allowed": allowed, "reason": reason, "risk": risk})()


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestCompileSuccess(unittest.TestCase):
    """Success cases: authority granted, all inputs provided."""

    def setUp(self):
        self.wallet = CapabilityWallet(":memory:")
        self.wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-42",
            adapter="*",
            allowed_actions=["read", "write"],
            ttl_seconds=3600,
        )
        self.compiler = ApprovalConsequenceCompiler(self.wallet)
        self.grant_id = _first_grant_id(self.wallet)

    def test_minimal_inputs(self):
        """Compile with only required authority inputs."""
        summary = self.compiler.compile(
            intent_id="intent-1",
            action_type="read",
            target="file:data.txt",
            requester="agent-42",
            grant_id=self.grant_id,
        )

        self.assertNotEqual(summary.description, "")
        self.assertIn("authorized", summary.description)
        self.assertIn(summary.risk_level, ("low", "medium", "high", "critical"))
        self.assertIsNone(summary.cost_estimate)
        self.assertEqual(summary.irreversibility, "unknown")
        self.assertTrue(summary.details["authority_allowed"])
        self.assertFalse(summary.details["stale_approval"])

    def test_full_inputs(self):
        """Compile with cost, risk, side effects, etc."""
        cost = CostEstimate(total_cost=12.5, details={})
        risk = RiskEstimate(overall_risk=0.3, details={})
        side = _dummy_side_effect(allowed=True, reason="ok", risk="low")

        summary = self.compiler.compile(
            intent_id="intent-1",
            action_type="write",
            target="db:users",
            requester="agent-42",
            grant_id=self.grant_id,
            description="Update user profiles",
            cost_estimate=cost,
            risk_estimate=risk,
            side_effects=side,
            privacy_impact="high",
            reversibility="reversible",
            stale_approval=False,
            affected_resources=["db:users"],
            affected_agents=["agent-42"],
        )

        self.assertEqual(summary.description, "Update user profiles")
        self.assertEqual(summary.risk_level, "low")
        self.assertEqual(summary.cost_estimate, 12.5)
        self.assertEqual(summary.irreversibility, "reversible")
        self.assertEqual(summary.affected_resources, ["db:users"])
        self.assertEqual(summary.affected_agents, ["agent-42"])
        self.assertTrue(summary.details["authority_allowed"])
        self.assertEqual(summary.details["privacy_impact"], "high")
        self.assertTrue(summary.details["side_effects"]["allowed"])


class TestCompileDenialFailure(unittest.TestCase):
    """Cases where authority is denied or missing."""

    def setUp(self):
        self.wallet = CapabilityWallet(":memory:")
        self.wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-42",
            adapter="*",
            allowed_actions=["read", "write"],
            ttl_seconds=3600,
        )
        self.grant_id = _first_grant_id(self.wallet)
        self.compiler = ApprovalConsequenceCompiler(self.wallet)

    def test_grant_not_found(self):
        """A non-existent grant should result in summary with denied authority."""
        summary = self.compiler.compile(
            intent_id="intent-1",
            action_type="read",
            target="file:data.txt",
            requester="agent-42",
            grant_id="does-not-exist",
        )

        self.assertFalse(summary.details["authority_allowed"])
        self.assertIn("UNAUTHORIZED", summary.description)
        self.assertNotEqual(summary.risk_level, "low")  # should be elevated

    def test_revoked_grant(self):
        """A revoked grant should produce an unauthorized summary."""
        self.wallet.revoke(self.grant_id)

        compiler = ApprovalConsequenceCompiler(self.wallet)
        summary = compiler.compile(
            intent_id="intent-1",
            action_type="read",
            target="file:data.txt",
            requester="agent-42",
            grant_id=self.grant_id,
        )

        self.assertFalse(summary.details["authority_allowed"])
        self.assertIn("UNAUTHORIZED", summary.description)

    def test_action_not_allowed(self):
        """Grant does not include the action -> authority denied."""
        summary = self.compiler.compile(
            intent_id="intent-1",
            action_type="delete",  # not in allowed list
            target="file:data.txt",
            requester="agent-42",
            grant_id=self.grant_id,
        )

        self.assertFalse(summary.details["authority_allowed"])
        self.assertIn("UNAUTHORIZED", summary.description)


class TestSerialization(unittest.TestCase):
    """Ensure ConsequenceSummary can be serialized and deserialized (roundtrip)."""

    def setUp(self):
        self.wallet = CapabilityWallet(":memory:")
        self.wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-42",
            adapter="*",
            allowed_actions=["read", "write"],
            ttl_seconds=3600,
        )
        self.compiler = ApprovalConsequenceCompiler(self.wallet)
        self.grant_id = _first_grant_id(self.wallet)

    def test_consequence_summary_to_dict_and_back(self):
        summary = self.compiler.compile(
            intent_id="intent-1",
            action_type="read",
            target="file:data.txt",
            requester="agent-42",
            grant_id=self.grant_id,
            cost_estimate=CostEstimate(total_cost=3.14, details={}),
        )

        data = asdict(summary)
        # reconstruct
        recreated = ConsequenceSummary(**data)
        self.assertEqual(recreated, summary)


class TestEdgeCases(unittest.TestCase):
    """Edge cases: missing cost estimate with high risk, side effect not provided."""

    def setUp(self):
        self.wallet = CapabilityWallet(":memory:")
        self.wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-42",
            adapter="*",
            allowed_actions=["read", "write"],
            ttl_seconds=3600,
        )
        self.compiler = ApprovalConsequenceCompiler(self.wallet)
        self.grant_id = _first_grant_id(self.wallet)

    def test_no_cost_estimate_high_risk(self):
        """When cost_estimate is None but risk is high, cost_estimate should remain None."""
        risk = RiskEstimate(overall_risk=0.9, details={})
        summary = self.compiler.compile(
            intent_id="intent-1",
            action_type="read",
            target="file:data.txt",
            requester="agent-42",
            grant_id=self.grant_id,
            risk_estimate=risk,
            stale_approval=True,
        )

        self.assertIsNone(summary.cost_estimate)
        self.assertEqual(summary.risk_level, "critical")
        self.assertTrue(summary.details["stale_approval"])

    def test_side_effect_not_provided(self):
        """When side_effects is omitted, it should not appear in details."""
        summary = self.compiler.compile(
            intent_id="intent-1",
            action_type="read",
            target="file:data.txt",
            requester="agent-42",
            grant_id=self.grant_id,
        )
        self.assertNotIn("side_effects", summary.details)


if __name__ == "__main__":
    unittest.main()
