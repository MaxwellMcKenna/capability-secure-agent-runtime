"""
Tests for PolicyLatticeEngine: success, denial, combinations, rate-limit,
proof, approval, quarantine, emergency-stop, serialisation, and edges.
"""

import unittest

from agent_environment_lab.ai_native.policy_lattice_engine import (
    PolicyLatticeEngine,
    PolicyLatticeRule,
    PolicyLatticeDecision,
    RateLimitStore,
)


class TestPolicyLatticeEngine(unittest.TestCase):

    def setUp(self):
        self.engine = PolicyLatticeEngine()
        self.store = RateLimitStore()

    # ------------------------------------------------------------------
    # Basic allow / deny
    # ------------------------------------------------------------------

    def test_allow_rule_allows(self):
        self.engine.add_rule("allow", priority=100)
        decision = self.engine.evaluate("req-1", "alice", "read", "doc1")
        self.assertTrue(decision.overall_allowed)
        self.assertEqual(decision.reason,
                         "An allow policy granted the request and no deny policy rejected it")

    def test_deny_rule_denies(self):
        self.engine.add_rule("deny", priority=50)
        decision = self.engine.evaluate("req-2", "bob", "delete", "doc2")
        self.assertFalse(decision.overall_allowed)
        self.assertIn("deny-type policy rejected", decision.reason)

    def test_default_deny_when_no_rules_match(self):
        # No rules → fail-closed
        decision = self.engine.evaluate("req-3", "carol", "update", "doc3")
        self.assertFalse(decision.overall_allowed)
        self.assertIn("default deny", decision.reason)

    def test_allow_and_deny_both_present_deny_wins(self):
        self.engine.add_rule("allow", priority=10)
        self.engine.add_rule("deny", priority=20)
        decision = self.engine.evaluate("req-4", "alice", "read", "doc1")
        self.assertFalse(decision.overall_allowed)

    # ------------------------------------------------------------------
    # Scope filtering
    # ------------------------------------------------------------------

    def test_allow_with_action_filter_matches(self):
        self.engine.add_rule("allow", priority=10, config={"allowed_actions": ["read"]})
        decision = self.engine.evaluate("req-5", "alice", "read", "doc1")
        self.assertTrue(decision.overall_allowed)

    def test_allow_with_action_filter_does_not_match(self):
        self.engine.add_rule("allow", priority=10, config={"allowed_actions": ["read"]})
        decision = self.engine.evaluate("req-6", "alice", "delete", "doc1")
        self.assertFalse(decision.overall_allowed)

    def test_deny_with_actor_filter(self):
        self.engine.add_rule("deny", priority=10, config={"denied_actors": ["bob"]})
        decision_for_bob = self.engine.evaluate("req-bob", "bob", "read", "")
        self.assertFalse(decision_for_bob.overall_allowed)
        decision_for_alice = self.engine.evaluate("req-alice", "alice", "read", "")
        # No other rules, so default deny
        self.assertFalse(decision_for_alice.overall_allowed)

    # ------------------------------------------------------------------
    # Require-proof
    # ------------------------------------------------------------------

    def test_require_proof_missing(self):
        self.engine.add_rule("require-proof", priority=10, config={"required_proofs": ["proof-1"]})
        decision = self.engine.evaluate("req-7", "alice", "write", "doc", context={"proofs": []})
        self.assertFalse(decision.overall_allowed)

    def test_require_proof_present(self):
        self.engine.add_rule("require-proof", priority=10, config={"required_proofs": ["proof-1"]})
        decision = self.engine.evaluate("req-8", "alice", "write", "doc", context={"proofs": ["proof-1"]})
        self.assertTrue(decision.overall_allowed)

    # ------------------------------------------------------------------
    # Require-approval
    # ------------------------------------------------------------------

    def test_require_approval_not_granted(self):
        self.engine.add_rule("require-approval", priority=10, config={})
        decision = self.engine.evaluate("req-9", "alice", "admin", "", context={"approval_granted": False})
        self.assertFalse(decision.overall_allowed)

    def test_require_approval_granted(self):
        self.engine.add_rule("require-approval", priority=10, config={})
        decision = self.engine.evaluate("req-10", "alice", "admin", "", context={"approval_granted": True})
        self.assertTrue(decision.overall_allowed)

    # ------------------------------------------------------------------
    # Rate-limit
    # ------------------------------------------------------------------

    def test_rate_limit_within_limit(self):
        self.engine.add_rule("rate-limit", priority=10, config={"max_requests": 2})
        store = RateLimitStore()
        self.assertTrue(
            self.engine.evaluate("req-11", "alice", "open", "", rate_limit_store=store).overall_allowed
        )
        self.assertTrue(
            self.engine.evaluate("req-12", "alice", "open", "", rate_limit_store=store).overall_allowed
        )

    def test_rate_limit_exceeded(self):
        self.engine.add_rule("rate-limit", priority=10, config={"max_requests": 1})
        store = RateLimitStore()
        self.assertTrue(
            self.engine.evaluate("req-13", "alice", "open", "", rate_limit_store=store).overall_allowed
        )
        self.assertFalse(
            self.engine.evaluate("req-14", "alice", "open", "", rate_limit_store=store).overall_allowed
        )

    def test_rate_limit_no_store(self):
        self.engine.add_rule("rate-limit", priority=10)
        decision = self.engine.evaluate("req-15", "alice", "open", "")
        self.assertFalse(decision.overall_allowed)

    # ------------------------------------------------------------------
    # Quarantine
    # ------------------------------------------------------------------

    def test_quarantine_actor_blocked(self):
        self.engine.add_rule("quarantine", priority=10, config={"quarantined_actors": ["mallory"]})
        decision = self.engine.evaluate("req-16", "mallory", "read", "")
        self.assertFalse(decision.overall_allowed)

    def test_quarantine_action_blocked(self):
        self.engine.add_rule("quarantine", priority=10, config={"quarantined_actions": ["delete"]})
        decision = self.engine.evaluate("req-17", "alice", "delete", "")
        self.assertFalse(decision.overall_allowed)

    def test_quarantine_not_match(self):
        self.engine.add_rule("quarantine", priority=10, config={"quarantined_actors": ["mallory"]})
        decision = self.engine.evaluate("req-18", "alice", "read", "")
        self.assertTrue(decision.overall_allowed)

    # ------------------------------------------------------------------
    # Emergency-stop
    # ------------------------------------------------------------------

    def test_emergency_stop_denies_everything(self):
        self.engine.add_rule("emergency-stop", priority=0, enabled=True)
        # Even an allow rule is ignored
        self.engine.add_rule("allow", priority=100)
        decision = self.engine.evaluate("req-19", "alice", "read", "doc")
        self.assertFalse(decision.overall_allowed)
        self.assertIn("Emergency stop", decision.reason)

    def test_emergency_stop_disabled_no_effect(self):
        self.engine.add_rule("emergency-stop", priority=0, enabled=False)
        self.engine.add_rule("allow", priority=100)
        decision = self.engine.evaluate("req-20", "alice", "read", "doc")
        self.assertTrue(decision.overall_allowed)

    # ------------------------------------------------------------------
    # Multiple rules and priority ordering
    # ------------------------------------------------------------------

    def test_mixed_rules_combine_correctly(self):
        self.engine.add_rule("require-proof", priority=5, config={"required_proofs": ["p1"]})
        self.engine.add_rule("allow", priority=10, config={"allowed_actions": ["read"]})
        self.engine.add_rule("deny", priority=20)

        # Without proof → denied
        dec_no_proof = self.engine.evaluate("req-21", "alice", "read", "", context={"proofs": []})
        self.assertFalse(dec_no_proof.overall_allowed)

        # With proof → allow rule triggers, deny rule also triggers => denied (deny wins)
        dec_with_proof = self.engine.evaluate("req-22", "alice", "read", "", context={"proofs": ["p1"]})
        self.assertFalse(dec_with_proof.overall_allowed)

    def test_priority_independent_outcome(self):
        # Regardless of priority, a deny will always win if applicable
        self.engine.add_rule("deny", priority=1000)
        self.engine.add_rule("allow", priority=1)
        decision = self.engine.evaluate("req-23", "alice", "read", "")
        self.assertFalse(decision.overall_allowed)

    # ------------------------------------------------------------------
    # Decision inspection
    # ------------------------------------------------------------------

    def test_decision_contains_per_rule_evaluations(self):
        self.engine.add_rule("allow", priority=10)
        self.engine.add_rule("deny", priority=20)
        decision = self.engine.evaluate("req-24", "alice", "read", "")
        self.assertEqual(len(decision.evaluations), 2)
        self.assertEqual(decision.evaluations[0].rule_type, "allow")
        self.assertEqual(decision.evaluations[1].rule_type, "deny")

    def test_evaluations_show_reasons(self):
        self.engine.add_rule("require-proof", priority=10, config={"required_proofs": ["p1"]})
        decision = self.engine.evaluate("req-25", "alice", "write", "", context={"proofs": []})
        eval_ = decision.evaluations[0]
        self.assertFalse(eval_.allowed)
        self.assertIn("Missing proofs", eval_.reason)

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_evaluate_no_rules(self):
        decision = self.engine.evaluate("req-26", "nobody", "anything", "")
        self.assertFalse(decision.overall_allowed)
        self.assertIn("default deny", decision.reason)

    def test_unknown_rule_type(self):
        # Should fail closed (through internal evaluation)
        rule = PolicyLatticeRule(rule_id="bad", type="unknown-x", priority=1, config={}, enabled=True)
        # Directly insert via _rules dict for testing
        self.engine._rules[rule.rule_id] = rule
        decision = self.engine.evaluate("req-27", "alice", "read", "")
        self.assertFalse(decision.overall_allowed)
        self.assertTrue(any("Unknown rule type" in e.reason for e in decision.evaluations))

    def test_remove_rule(self):
        r = self.engine.add_rule("allow", priority=10)
        self.assertTrue(self.engine.remove_rule(r.rule_id))
        decision = self.engine.evaluate("req-28", "alice", "read", "")
        self.assertFalse(decision.overall_allowed)  # default deny

    def test_list_rules_sorted(self):
        self.engine.add_rule("deny", priority=30)
        self.engine.add_rule("allow", priority=10)
        rules = self.engine.list_rules()
        self.assertEqual(rules[0].priority, 10)
        self.assertEqual(rules[1].priority, 30)


if __name__ == "__main__":
    unittest.main()
