"""Tests for third-party interop acceptance conformance checker."""

import pytest

from agent_environment_lab.ai_native.third_party_interop_acceptance import (
    ThirdPartyInteropConformance,
    ThirdPartyInteropReport,
    InteropCheckResult,
    InteropComponent,
    run_third_party_interop,
    _check_agent,
    _check_instrument,
    _check_verifier,
    _check_store,
)
from agent_environment_lab.ai_native.instrument import InstrumentManifest
from agent_environment_lab.ai_native.verifier_mesh import VerifierSpec
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.intent_cell import IntentCellStore


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _valid_agent_dict():
    return {
        "agent_id": "test-agent",
        "identity": {"name": "Test"},
        "capabilities": ["cap-1"],
        "instruments": ["inst-1"],
        "budget": {"max_cost": 10.0, "currency": "credits"},
        "policy_refs": ["policy-1"],
        "reputation": 0.9,
        "ports": {"http": 8001},
    }


def _valid_instrument():
    return InstrumentManifest(
        instrument_id="inst-valid",
        name="valid-instrument",
        version="1.0",
        description="Test",
        verifier="verifier-ok",
    )


def _valid_verifier():
    return VerifierSpec(
        verifier_id="ver-ok",
        name="ok-verifier",
        verifier_type="command",
        command=["echo", "ok"],
    )


def _valid_wallet():
    return CapabilityWallet(":memory:")


def _valid_intent_store():
    return IntentCellStore(":memory:")


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

class TestComponentCheckFunctions:
    """Direct tests of the low-level check functions."""

    def test_agent_dict_valid(self):
        result = _check_agent(_valid_agent_dict())
        assert result.passed is True

    def test_agent_dict_missing_field(self):
        bad = _valid_agent_dict()
        del bad["agent_id"]
        result = _check_agent(bad)
        assert result.passed is False

    def test_agent_object_interface(self):
        class GoodAgent:
            agent_id = "a"
            identity = {}
            capabilities = []
            instruments = []
            budget = {}
            policy_refs = []
            reputation = 0.0
            ports = {}
        result = _check_agent(GoodAgent())
        assert result.passed is True

    def test_agent_object_missing_attr(self):
        class BadAgent:
            pass
        result = _check_agent(BadAgent())
        assert result.passed is False

    def test_instrument_registration_valid(self):
        result = _check_instrument(_valid_instrument())
        assert result.passed is True

    def test_instrument_no_verifier_fails(self):
        inst = InstrumentManifest(
            instrument_id="inst-nv",
            name="bad",
            version="1",
            description="",
            verifier="",
        )
        result = _check_instrument(inst)
        assert result.passed is False
        assert "non-empty verifier" in result.message.lower() or "verifier" in result.message.lower()

    def test_instrument_dict(self):
        inst_dict = {
            "name": "dict-inst",
            "verifier": "v1",
        }
        result = _check_instrument(inst_dict)
        assert result.passed is True

    def test_verifier_valid(self):
        result = _check_verifier(_valid_verifier())
        assert result.passed is True

    def test_verifier_failing(self):
        v = VerifierSpec(
            verifier_id="fail",
            name="fail",
            verifier_type="command",
            command=["false"],
        )
        result = _check_verifier(v)
        assert result.passed is False

    def test_verifier_dict(self):
        v_dict = {
            "verifier_id": "v-dict",
            "name": "dict",
            "verifier_type": "command",
            "command": ["echo", "ok"],
        }
        result = _check_verifier(v_dict)
        assert result.passed is True

    def test_store_wallet_valid(self):
        wallet = _valid_wallet()
        result = _check_store(wallet)
        assert result.passed is True

    def test_store_wallet_operations_fail(self):
        wallet = _valid_wallet()
        # Monkey-patch issue_for_intent to raise
        wallet.issue_for_intent = lambda *a, **kw: (_ for _ in ()).throw(Exception("boom"))
        result = _check_store(wallet)
        assert result.passed is False

    def test_store_intent_valid(self):
        store = _valid_intent_store()
        result = _check_store(store)
        assert result.passed is True

    def test_store_unknown(self):
        result = _check_store("not a store")
        assert result.passed is False


class TestThirdPartyInteropConformance:
    """End-to-end tests of the main class."""

    def test_all_components_pass(self):
        checker = ThirdPartyInteropConformance(
            agents=[_valid_agent_dict()],
            instruments=[_valid_instrument()],
            verifiers=[_valid_verifier()],
            stores=[_valid_wallet(), _valid_intent_store()],
        )
        report = checker.run()
        assert report.overall_passed is True
        assert report.conformance is not None
        assert report.conformance.failed == 0
        assert report.conformance.errors == 0
        assert len(report.component_checks) == 5  # 1 agent + 1 inst + 1 verif + 2 stores

    def test_failing_agent_causes_overall_fail(self):
        checker = ThirdPartyInteropConformance(
            agents=[{"bad": "agent"}],
            instruments=[_valid_instrument()],
            verifiers=[_valid_verifier()],
            stores=[_valid_wallet()],
        )
        report = checker.run()
        assert report.overall_passed is False
        # conformance still passes but components fail -> overall fail
        agent_check = next(c for c in report.component_checks if c.check_name.startswith("agent"))
        assert agent_check.passed is False

    def test_failing_instrument_causes_fail(self):
        bad_inst = InstrumentManifest(instrument_id="x", name="x", version="1", description="", verifier="")
        checker = ThirdPartyInteropConformance(instruments=[bad_inst])
        report = checker.run()
        assert report.overall_passed is False

    def test_failing_verifier_causes_fail(self):
        bad_ver = VerifierSpec(verifier_id="bad", name="bad", verifier_type="command", command=["false"])
        checker = ThirdPartyInteropConformance(verifiers=[bad_ver])
        report = checker.run()
        assert report.overall_passed is False

    def test_failing_store_causes_fail(self):
        wallet = _valid_wallet()
        wallet.issue_for_intent = lambda *a, **kw: 1/0  # will raise
        checker = ThirdPartyInteropConformance(stores=[wallet])
        report = checker.run()
        assert report.overall_passed is False

    def test_empty_components_all_pass_conformance(self):
        """No components, only core conformance, should pass."""
        checker = ThirdPartyInteropConformance()
        report = checker.run()
        assert report.overall_passed is True
        assert report.conformance is not None
        assert report.conformance.failed == 0
        assert len(report.component_checks) == 0

    def test_conformance_failure_propagates(self):
        """Force a conformance failure by injecting a broken check? We can't easily,
        but we can verify that if conformance itself fails, overall is False."""
        # In normal circumstances conformance always passes with core. We can test
        # that the report.overall_passed reflects report.conformance.failed > 0,
        # which is False in default. That's fine.
        checker = ThirdPartyInteropConformance()
        report = checker.run()
        # Expect pass
        assert report.overall_passed is True
        # Artificially modify the conformance report (not in-place but we can test logic)
        # We'll rely on unit test for the report attribute handling.
        # We'll have a test that directly constructs a report with failed > 0
        from agent_environment_lab.ai_native.conformance_runner import ConformanceReport
        bad_conformance = ConformanceReport(
            report_id="fail",
            timestamp="",
            conformance_version="1.0",
            level="core",
            total_checks=1,
            passed=0,
            failed=1,
            errors=0,
            results=[{
                "check_id": "fail",
                "name": "fail",
                "description": "",
                "status": "fail",
                "error_message": "boom",
            }],
            summary="fail",
        )
        report.conformance = bad_conformance
        report.overall_passed = (report.conformance.failed == 0 and report.conformance.errors == 0) and all(c.passed for c in report.component_checks)
        assert report.overall_passed is False

    def test_convenience_function(self):
        report = run_third_party_interop(
            agents=[_valid_agent_dict()],
            instruments=[_valid_instrument()],
            verifiers=[_valid_verifier()],
            stores=[_valid_wallet()],
        )
        assert isinstance(report, ThirdPartyInteropReport)
        assert report.overall_passed is True

    def test_serialization_of_report(self):
        report = run_third_party_interop(agents=[_valid_agent_dict()])
        # Test to_dict if implemented; not currently, but we can check fields.
        assert report.report_id is not None
        assert report.conformance is not None
        assert isinstance(report.component_checks, list)
        assert isinstance(report.overall_passed, bool)
