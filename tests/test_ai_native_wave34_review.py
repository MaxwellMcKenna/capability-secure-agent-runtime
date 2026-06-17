"""
Wave 34 Ralph Review – acceptance tests and authority‑denial paths.

These tests verify that the agent‑internet acceptance suite is functioning,
that authority checks fail closed, and that results are serializable.
"""

import json
import tempfile
import uuid
from unittest.mock import patch

import pytest

from agent_environment_lab.ai_native.agent_internet_acceptance_suite import (
    AgentInternetAcceptanceSuite,
    AcceptanceTestResult,
)
from agent_environment_lab.ai_native.cross_agent_settlement_evidence import (
    SettlementAggregator,
)
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestationStore,
    create_attestation,
)
from agent_environment_lab.ai_native.contract_lifecycle import (
    ContractLifecycle,
    ContractLifecycleConfig,
)
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec

# Secret used by suite
SUITE_SECRET = b"acceptance-suite-secret-32-bytes!"


@pytest.fixture
def suite():
    """Create a fresh acceptance suite (in‑memory)."""
    s = AgentInternetAcceptanceSuite(db_dir=":memory:")
    yield s
    # suite does not hold resources to close explicitly
    s.results.clear()


# ---------------------------------------------------------------------------
# Suite runs and all tests pass
# ---------------------------------------------------------------------------
class TestSuiteRuns:
    def test_run_all_passes(self, suite):
        results = suite.run_all()
        assert len(results) >= 10, "Expected at least 10 acceptance tests"
        passed = sum(1 for r in results if r.passed)
        assert passed == len(results), f"All tests should pass, but failures: {[(r.test_name, r.error) for r in results if not r.passed]}"

    def test_individual_tests_pass(self, suite):
        """Run each test method individually to isolate failures."""
        for name in [
            "test_discovery",
            "test_handshake_success",
            "test_handshake_rejection",
            "test_mailbox",
            "test_negotiation_success",
            "test_negotiation_rejection",
            "test_delegation",
            "test_work_crew",
            "test_settlement",
            "test_abuse_replay",
            "test_abuse_rate_limit",
            "test_abuse_route_safety",
            "test_abuse_fake_reputation",
            "test_abuse_unauthorized_delegation",
        ]:
            method = getattr(suite, name)
            result = method()
            assert result.passed, f"Test {name} failed: {result.error}"


# ---------------------------------------------------------------------------
# Authority‑denial paths
# ---------------------------------------------------------------------------
class TestAuthorityDenials:
    def test_collect_evidence_without_authority(self):
        """Settlement evidence collection must be denied when authority proof is missing."""
        # Setup minimal stores with a terminal contract
        cs = ContractStore(":memory:")
        el = EscrowLedger(":memory:")
        dr = DisputeResolver(":memory:")
        rg = ReputationGraph(":memory:")
        vs = VerifierAttestationStore(":memory:")

        cs.create_draft("buyer", "seller", "task", contract_id="c1")
        cs.offer("c1")
        cs.reject("c1", reason="no")

        agg = SettlementAggregator(cs, el, dr, rg, vs)
        with pytest.raises(PermissionError, match="authority_proof"):
            agg.collect("c1", authority_proof={})   # empty dict also denied? The implementation checks `if not authority_proof:`, so empty dict is falsy? Actually `{}` is falsy. The check is `if not authority_proof:`, which will be True for empty dict, so it will raise PermissionError. Good.
            # Use explicit None to be safe:
            agg.collect("c1", authority_proof=None)

    def test_collect_refuses_non_terminal(self):
        cs = ContractStore(":memory:")
        el = EscrowLedger(":memory:")
        dr = DisputeResolver(":memory:")
        rg = ReputationGraph(":memory:")
        vs = VerifierAttestationStore(":memory:")

        cs.create_draft("buyer", "seller", "task", contract_id="c2")

        agg = SettlementAggregator(cs, el, dr, rg, vs)
        with pytest.raises(ValueError, match="not in a terminal state"):
            agg.collect("c2", authority_proof={"role": "auditor"})

    def test_verify_requires_authority_proof(self):
        """Verification should also be denied without authority proof."""
        cs = ContractStore(":memory:")
        el = EscrowLedger(":memory:")
        dr = DisputeResolver(":memory:")
        rg = ReputationGraph(":memory:")
        vs = VerifierAttestationStore(":memory:")

        cs.create_draft("buyer", "seller", "task", contract_id="c3")
        cs.offer("c3")
        cs.reject("c3", reason="")
        agg = SettlementAggregator(cs, el, dr, rg, vs)
        bundle = agg.collect("c3", authority_proof={"role": "auditor"})

        with pytest.raises(PermissionError, match="authority_proof"):
            agg.verify(bundle, SUITE_SECRET, authority_proof=None)

    def test_attest_requires_authority_proof(self):
        cs = ContractStore(":memory:")
        el = EscrowLedger(":memory:")
        dr = DisputeResolver(":memory:")
        rg = ReputationGraph(":memory:")
        vs = VerifierAttestationStore(":memory:")

        cs.create_draft("buyer", "seller", "task", contract_id="c4")
        cs.offer("c4")
        cs.reject("c4", reason="")
        agg = SettlementAggregator(cs, el, dr, rg, vs)
        bundle = agg.collect("c4", authority_proof={"role": "auditor"})
        verified = agg.verify(bundle, SUITE_SECRET, authority_proof={"role": "auditor"})

        with pytest.raises(PermissionError, match="authority_proof"):
            agg.attest(verified, SUITE_SECRET, authority_proof=None)

    def test_abuse_replay_requires_nonce(self):
        from agent_environment_lab.ai_native.agent_spam_and_abuse_controls import (
            AgentSpamAndAbuseControls,
            AbuseControlError,
        )
        controls = AgentSpamAndAbuseControls(":memory:")
        with pytest.raises(AbuseControlError, match="Nonce is required"):
            controls.check_replayed_message("", "agent-a")
        controls.close()

    def test_delegation_without_authorizer_denied(self):
        from agent_environment_lab.ai_native.agent_spam_and_abuse_controls import (
            AgentSpamAndAbuseControls,
        )
        controls = AgentSpamAndAbuseControls(":memory:")
        decision = controls.check_delegation_authority("alice", "bob", "ai://capability/x")
        assert not decision.allowed
        assert "no_delegation_authorizer" in decision.reason
        controls.close()

    def test_unsafe_route_blacklisted(self):
        from agent_environment_lab.ai_native.agent_spam_and_abuse_controls import (
            AgentSpamAndAbuseControls,
            RouteSafetyConfig,
        )
        controls = AgentSpamAndAbuseControls(
            ":memory:",
            route_safety_config=RouteSafetyConfig(
                blacklisted_agent_ids={"evil"}
            ),
        )
        decision = controls.check_route_safety("evil")
        assert not decision.allowed
        assert "blacklisted" in decision.reason
        controls.close()

    def test_handshake_policy_denial_fails(self, suite):
        """The acceptance suite's test_handshake_rejection should produce a passed result (policy denial is expected)."""
        result = suite.test_handshake_rejection()
        assert result.passed
        assert result.details["final_state"] == "rejected"

    def test_work_crew_policy_denied_goes_to_denied_state(self, suite):
        """Verify that policy denial in execution actor yields denied state."""
        from agent_environment_lab.ai_native.agent_execution_actor import AgentExecutionActor
        actor = AgentExecutionActor(
            ":memory:",
            policy_evaluator=lambda policy, ctx: False,
        )
        rec = actor.create_execution("worker", "intent-1", policy_refs=["deny"])
        updated = actor.start(rec.execution_id)
        assert updated.state == "denied"
        actor.close()


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------
class TestSerialization:
    def test_suite_summary_roundtrip(self, suite):
        suite.run_all()
        summary = suite.summary()
        # summary should contain results list
        assert "results" in summary
        for res_dict in summary["results"]:
            result = AcceptanceTestResult.from_dict(res_dict)
            assert result.test_name == res_dict["test_name"]
            assert result.passed == res_dict["passed"]

    def test_suite_to_json(self, suite):
        suite.run_all()
        json_str = suite.to_json()
        data = json.loads(json_str)
        assert data["schema_version"] == "1.0.0"
        assert data["summary"]["total"] >= 10
        assert data["summary"]["failed"] == 0

    def test_evidence_bundle_roundtrip(self):
        # Create a simple bundle and roundtrip
        cs = ContractStore(":memory:")
        el = EscrowLedger(":memory:")
        dr = DisputeResolver(":memory:")
        rg = ReputationGraph(":memory:")
        vs = VerifierAttestationStore(":memory:")

        cs.create_draft("buyer", "seller", "task", contract_id="rt")
        cs.offer("rt")
        cs.reject("rt", reason="test")
        agg = SettlementAggregator(cs, el, dr, rg, vs)
        bundle = agg.collect("rt", authority_proof={"r": "a"})
        verified = agg.verify(bundle, SUITE_SECRET, authority_proof={"r": "a"})
        attested = agg.attest(verified, SUITE_SECRET, authority_proof={"r": "a"})

        d = attested.to_dict()
        json_str = attested.to_json()
        reconstructed = SettlementEvidenceBundle.from_dict(json.loads(json_str))
        assert reconstructed.signature == attested.signature
        assert reconstructed.state == attested.state


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
class TestEdgeCases:
    def test_empty_suite_results(self, suite):
        """An empty suite should produce empty results."""
        assert len(suite.results) == 0

    def test_result_error_handling(self):
        """A failed result can be constructed directly."""
        result = AcceptanceTestResult(
            test_name="broken",
            passed=False,
            error="simulated",
        )
        assert not result.passed
        assert result.error == "simulated"

    def test_discovery_single_agent(self):
        """Discovery with only one agent still works."""
        book = __import__("agent_environment_lab.ai_native.agent_address_and_route_book", fromlist=["AgentAddressAndRouteBook"]).AgentAddressAndRouteBook(":memory:")
        try:
            book.register_agent("solo", "Solo", capabilities=["nlp"], trust_zone="public")
            book.activate_agent("solo")
            found = book.list_agents_by_capability("nlp")
            assert len(found) == 1
        finally:
            book.close()

    def test_rate_limit_exact_boundary(self):
        """Rate limit exactly at boundary (max_messages_per_window)."""
        from agent_environment_lab.ai_native.agent_spam_and_abuse_controls import (
            AgentSpamAndAbuseControls,
            SpamPolicy,
        )
        controls = AgentSpamAndAbuseControls(
            ":memory:",
            spam_policy=SpamPolicy(max_messages_per_window=2, window_seconds=60.0),
        )
        assert controls.check_rate_limit("sender").allowed
        assert controls.check_rate_limit("sender").allowed
        assert not controls.check_rate_limit("sender").allowed
        controls.close()

    def test_replay_with_empty_envelope_id_ok(self):
        """Replay check works even if envelope_id is empty."""
        from agent_environment_lab.ai_native.agent_spam_and_abuse_controls import (
            AgentSpamAndAbuseControls,
        )
        controls = AgentSpamAndAbuseControls(":memory:")
        nonce = str(uuid.uuid4())
        result = controls.check_replayed_message(nonce, "agent", envelope_id="")
        assert result.allowed
        result2 = controls.check_replayed_message(nonce, "agent", envelope_id="")
        assert not result2.allowed
        controls.close()
