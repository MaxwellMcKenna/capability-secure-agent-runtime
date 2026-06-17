"""
Wave 44 Ralph Review Validation Tests (DS-400).

Verify the forensics/governance acceptance suite and enforce that:
- Every important decision is reconstructable from events, proofs, policies, authority.
- Success, denial, and serialization cases pass.
- Edge cases (revoked profile causing check failure) are handled correctly.
"""

import json
import os
import tempfile
from dataclasses import asdict

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.forensics_governance_acceptance_suite import (
    ForensicsGovernanceAcceptanceSuite,
    AcceptanceSuiteResult,
)
from agent_environment_lab.ai_native.proof_model import Proof
from agent_environment_lab.ai_native.audit_export_query_profiles import (
    AuditProfileState,
    AuditProfileKind,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _temp_db(name: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    return path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def wallet_path():
    p = _temp_db("wallet")
    yield p
    try:
        os.unlink(p)
    except OSError:
        pass


@pytest.fixture
def ledger_path():
    p = _temp_db("ledger")
    yield p
    try:
        os.unlink(p)
    except OSError:
        pass


@pytest.fixture
def wallet(wallet_path) -> CapabilityWallet:
    w = CapabilityWallet(wallet_path, signing_key=b"test-key-32-bytes-long!!")
    yield w
    w.close()


@pytest.fixture
def ledger(ledger_path) -> CausalLedger:
    l = CausalLedger(ledger_path)
    yield l
    l.close()


@pytest.fixture
def contract_store():
    return ContractStore()


@pytest.fixture
def sample_proof():
    return Proof(
        proof_id="wave44-proof",
        claim="Wave 44 acceptance proof",
        state="confirmed",
        confidence=1.0,
    )


@pytest.fixture
def suite(wallet, ledger, contract_store, sample_proof):
    """Instantiate the acceptance suite with fresh stores."""
    return ForensicsGovernanceAcceptanceSuite(
        ledger=ledger,
        wallet=wallet,
        contract_store=contract_store,
        proofs=[sample_proof],
    )


# ---------------------------------------------------------------------------
# Success tests
# ---------------------------------------------------------------------------

def test_acceptance_suite_all_checks_pass(suite):
    """Under normal conditions every check must pass."""
    result = suite.run_all()
    assert result.success is True, f"Suite failed: {result.checks}"
    assert result.summary == "All checks passed"


def test_suite_result_serialization(suite):
    """AcceptanceSuiteResult can be round-tripped via dict/journal."""
    result = suite.run_all()
    d = result.to_dict()
    # Rebuild from dict
    restored = AcceptanceSuiteResult(**d)
    assert restored.success == result.success
    assert restored.summary == result.summary
    assert set(restored.checks.keys()) == set(result.checks.keys())


def test_each_check_returns_details(suite):
    """Each built-in check returns a dict with 'success' and 'details'."""
    checks = [
        suite._check_recorder_and_replay,
        suite._check_decision_trace_query,
        suite._check_accountability_graph,
        suite._check_policy_diff,
        suite._check_incident_package,
        suite._check_audit_exports,
        suite._check_governance_simulation,
    ]
    for check_fn in checks:
        outcome = check_fn()
        assert "success" in outcome
        assert "details" in outcome
        assert outcome["success"] is True, f"{check_fn.__name__} failed: {outcome['details']}"


# ---------------------------------------------------------------------------
# Denial / failure edge case
# ---------------------------------------------------------------------------

def test_audit_export_fails_when_profile_revoked(suite):
    """If the security profile is revoked, the audit export check should fail."""
    # Get current security profile
    security_profiles = suite._profile_registry.list(AuditProfileKind.SECURITY)
    assert len(security_profiles) == 1
    profile = security_profiles[0]
    # Revoke it
    suite._profile_registry.update_state(profile.profile_id, AuditProfileState.REVOKED)

    # Now the audit export check must report failure
    check = suite._check_audit_exports()
    assert check["success"] is False
    assert "profile" in check["details"].get("error", "").lower()

    # Overall suite should also report failure
    result = suite.run_all()
    assert result.success is False


def test_recorder_requires_policy_ref(suite):
    """Without a policy_ref the BlackBoxRecorder refuses to create a session."""
    from agent_environment_lab.ai_native.substrate_black_box_recorder import (
        PolicyDeniedError,
    )
    with pytest.raises(PolicyDeniedError):
        suite._recorder.create_session(label="No policy")


# ---------------------------------------------------------------------------
# Serialization of suite components (extra safety)
# ---------------------------------------------------------------------------

def test_suite_components_serialization():
    """Ensure the suite can be instantiated and its result can be JSON serialized."""
    # We'll use a minimal in-memory setup to avoid side effects
    ledger = CausalLedger(":memory:")
    # Wallet requires a file path; we use a temporary one
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    wallet = CapabilityWallet(path, signing_key=b"test-key-32-bytes-long!!")
    contract_store = ContractStore()
    proof = Proof(proof_id="p1", state="confirmed", claim="x")
    suite = ForensicsGovernanceAcceptanceSuite(
        ledger=ledger,
        wallet=wallet,
        contract_store=contract_store,
        proofs=[proof],
    )
    result = suite.run_all()
    d = result.to_dict()
    json_str = json.dumps(d, sort_keys=True, default=str)
    # Ensure it decodes back to a dict
    loaded = json.loads(json_str)
    assert loaded["success"] is True
    assert len(loaded["checks"]) == 7
    wallet.close()
    os.unlink(path)


# ---------------------------------------------------------------------------
# Edge case: empty data yields a passing suite (all checks create their own data)
# ---------------------------------------------------------------------------

def test_suite_with_completely_empty_stores_passes(suite):
    """Even with no prior events, the suite should still pass because each check creates its own data."""
    # The suite's stores are empty apart from the sample proof. All checks create their own test data.
    result = suite.run_all()
    assert result.success is True
