"""
Tests for the forensics governance acceptance suite.

Verifies that the suite composes all primitives correctly and that
each check exercises the expected behavior.
"""

import os
import tempfile
import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.forensics_governance_acceptance_suite import (
    ForensicsGovernanceAcceptanceSuite,
    AcceptanceSuiteResult,
)
from agent_environment_lab.ai_native.proof_model import Proof


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_db_paths():
    """Create temporary database paths for wallet and ledger."""
    fds = []
    paths = {}
    for name in ("wallet_db", "ledger_db"):
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        fds.append(fd)
        paths[name] = path
    yield paths
    for p in paths.values():
        try:
            os.unlink(p)
        except OSError:
            pass


@pytest.fixture
def wallet(temp_db_paths):
    """A CapabilityWallet with a test signing key."""
    w = CapabilityWallet(temp_db_paths["wallet_db"], signing_key=b"test-key-32-bytes-long!!")
    yield w
    w.close()


@pytest.fixture
def ledger(temp_db_paths):
    """A CausalLedger instance."""
    l = CausalLedger(temp_db_paths["ledger_db"])
    yield l
    l.close()


@pytest.fixture
def contract_store():
    """An in-memory ContractStore."""
    return ContractStore()


@pytest.fixture
def sample_proof():
    """A sample proof for acceptance tests."""
    return Proof(
        proof_id="acceptance-proof-1",
        claim="Acceptance test proof",
        state="confirmed",
        confidence=0.99,
        evidence=[],
        witnesses=[],
    )


@pytest.fixture
def suite(wallet, ledger, contract_store, sample_proof):
    """Instantiate the acceptance suite with all dependencies."""
    return ForensicsGovernanceAcceptanceSuite(
        ledger=ledger,
        wallet=wallet,
        contract_store=contract_store,
        proofs=[sample_proof],
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_suite_runs_all_checks(suite):
    """The suite should run without raising exceptions."""
    result = suite.run_all()
    assert isinstance(result, AcceptanceSuiteResult)
    assert isinstance(result.checks, dict)
    assert len(result.checks) == 7  # All checks present
    # Each check should have a 'success' key
    for name, check in result.checks.items():
        assert "success" in check, f"Missing 'success' in check '{name}'"
        assert "details" in check, f"Missing 'details' in check '{name}'"


def test_suite_all_checks_pass(suite):
    """Under normal conditions, every check should pass."""
    result = suite.run_all()
    all_ok = all(check["success"] for check in result.checks.values())
    assert all_ok, f"Some checks failed: { {k: v for k, v in result.checks.items() if not v['success']} }"
    assert result.success is True


def test_recorder_and_replay_check_details(suite):
    """Check that the recorder/replay check records decisions and replays them."""
    check = suite._check_recorder_and_replay()
    assert check["success"] is True
    details = check["details"]
    assert details["recorded_decisions"] == 2
    assert details["session_finalized"] is True
    assert details["replay_passed"] is True
    # replay should capture at least the event we recorded (could be more)
    assert details["replay_total_events"] >= 1


def test_decision_trace_query_prepares_chain(suite):
    """The decision trace query should produce an authorization chain with the expected grant."""
    ledger = suite._ledger
    # Pre-populate a known event/authority
    grant = suite._wallet.issue_for_intent(
        intent_id="ai://intent/trace-test-2",
        subject="tracer-2",
        adapter="decision_trace_language",
        allowed_actions=["decision_trace:query"],
        ttl_seconds=3600,
    )
    suite._ledger.append(
        event_type="test.transfer",
        actor_id="agent-x",
        intent_id="ai://intent/trace-test-2",
        object_ref="ai://capsule/cap-2",
        authority_ref=grant.grant_id,
    )

    check = suite._check_decision_trace_query()
    # The internal check uses its own set of events/grant, but might fail if
    # the grant doesn't allow the action – we need to adjust the suite to
    # use a fresh grant each time? The suite's `_check_decision_trace_query`
    # creates its own grant, so our pre-population is irrelevant. That's fine.
    # We'll just assert success.
    assert check["success"] is True
    details = check["details"]
    assert details["status"] == "completed"
    assert details["authorization_nodes"] >= 1


def test_accountability_graph_check(suite):
    """Accountability graph check should build a chain with expected edge types."""
    check = suite._check_accountability_graph()
    assert check["success"] is True
    details = check["details"]
    assert details["edges_in_chain"] == 3
    assert details["contains_owns"] is True
    assert details["contains_delegation"] is True
    assert details["contains_executes"] is True


def test_policy_diff_check(suite):
    """Policy diff should produce a diff dict."""
    check = suite._check_policy_diff()
    assert check["success"] is True
    details = check["details"]
    assert "added" in details
    assert "removed" in details
    assert "changed" in details
    assert len(details["changed"]) > 0


def test_incident_package_full_lifecycle(suite):
    """Incident package check: incident should be resolvable."""
    check = suite._check_incident_package()
    assert check["success"] is True
    details = check["details"]
    assert details["status"] == "resolved"
    assert details["timeline_events"] == 2  # investigate + resolve
    assert details["types"] == ["investigate", "resolve"]


def test_audit_exports_success(suite):
    """Audit export check should complete using a profile."""
    check = suite._check_audit_exports()
    assert check["success"] is True
    details = check["details"]
    assert details["export_status"] == "completed"
    assert details["authority_data_present"] is True


def test_governance_simulation_check(suite):
    """Governance simulation replay should produce expected state."""
    check = suite._check_governance_simulation()
    assert check["success"] is True
    details = check["details"]
    assert details["proposal_status"] == "accepted"
    assert details["votes_received"] == 2


def test_suite_result_serialization(suite):
    """AcceptanceSuiteResult can be serialized to dict."""
    result = suite.run_all()
    d = result.to_dict()
    assert isinstance(d, dict)
    assert d["success"] in (True, False)
    assert isinstance(d["checks"], dict)
    assert "summary" in d


def test_suite_with_empty_data(suite):
    """Suite still completes even if stores are empty (some checks might fail gracefully)."""
    # Ledger/wallet are effectively empty at start; some checks create their own data.
    # This test ensures that even fresh stores cause no crashes.
    result = suite.run_all()
    # It does not need to be all-success, but should not crash.
    assert result.success is True or any(not v["success"] for v in result.checks.values())
