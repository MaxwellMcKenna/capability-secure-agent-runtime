"""
Tests for real_work_benchmark_suite.
"""

import json
import os
import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.real_work_benchmark_suite import (
    RealWorkBenchmarkSuite,
    BenchmarkScenario,
    BenchmarkRun,
    BenchmarkReport,
    run_to_dict,
    run_from_dict,
    report_to_json,
    report_from_json,
    MODE_OLDWORLD,
    MODE_SUBSTRATE,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
)


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def wallet():
    return CapabilityWallet()


@pytest.fixture
def ledger():
    return CausalLedger()


@pytest.fixture
def gateway(wallet, ledger, temp_dir):
    return SideEffectGateway(
        wallet=wallet,
        ledger=ledger,
        command_sandbox=None,  # not needed for filesystem only
    )


@pytest.fixture
def suite(wallet, gateway, ledger):
    return RealWorkBenchmarkSuite(
        suite_name="test_suite",
        gateway=gateway,
        wallet=wallet,
        ledger=ledger,
    )


def _make_grant(wallet, allowed_actions=None):
    if allowed_actions is None:
        allowed_actions = ["filesystem:read", "filesystem:write", "filesystem:delete"]
    grant = wallet.create(
        grantor="test_issuer",
        grantee="test_user",
        target_ref="ai://side_effect/none",
        allowed_actions=allowed_actions,
    )
    return grant.grant_id


# ------------------------------------------------------------------
# Simple file-write scenario definitions
# ------------------------------------------------------------------


def _oldworld_file_write(path: str, content: str, **_):  # ignore extra kwargs
    try:
        with open(path, "w") as f:
            f.write(content)
        return True, None, f"wrote {len(content)} bytes"
    except Exception as e:
        return False, str(e), None


def _substrate_file_write(gateway: SideEffectGateway, intent_id: str, grant_id: str, path: str, content: str, **_):
    req = SideEffectRequest(
        kind="filesystem",
        action="write",
        params={"path": path, "content": content},
        grant_id=grant_id,
        intent_id=intent_id,
        actor_id="bench",
    )
    return gateway.execute(req)


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------


class TestBenchmarkSuite:
    def test_run_scenario_oldworld_and_substrate(self, suite, temp_dir):
        test_file = str(temp_dir / "test.txt")
        scenario = BenchmarkScenario(
            name="write_file",
            description="Write a small text file",
            oldworld_fn=_oldworld_file_write,
            substrate_fn=_substrate_file_write,
            required_capabilities=("filesystem:write",),
        )
        suite.add_scenario(scenario)

        # Create a valid grant
        grant_id = _make_grant(suite._wallet)

        runs = suite.run_scenario(
            scenario,
            trials=1,
            intent_id="intent1",
            grant_id=grant_id,
            path=test_file,
            content="hello",
        )
        assert len(runs) == 2  # one old, one substrate
        old_run = runs[0]
        sub_run = runs[1]
        assert old_run.mode == MODE_OLDWORLD
        assert old_run.success is True
        assert sub_run.mode == MODE_SUBSTRATE
        # substrate might succeed or fail depending on gateway; should succeed with valid grant
        assert sub_run.success is True
        # file should exist with content
        assert Path(test_file).read_text() == "hello"

    def test_substrate_denied_when_grant_missing_capability(self, suite, temp_dir):
        test_file = str(temp_dir / "denied.txt")
        scenario = BenchmarkScenario(
            name="write_file_denied",
            description="Write file, grant lacks capability",
            oldworld_fn=_oldworld_file_write,
            substrate_fn=_substrate_file_write,
            required_capabilities=("filesystem:write",),
        )
        suite.add_scenario(scenario)

        # Grant without filesystem:write
        grant_id = _make_grant(suite._wallet, allowed_actions=["filesystem:read"])
        runs = suite.run_scenario(
            scenario,
            trials=1,
            intent_id="intent2",
            grant_id=grant_id,
            path=test_file,
            content="secret",
        )
        old_run = runs[0]
        sub_run = runs[1]
        assert old_run.success is True
        # substrate should fail because write capability is missing
        assert sub_run.success is False
        assert sub_run.safety_checks_passed is False
        assert "required capability missing" in (sub_run.safety_error or "").lower()

    def test_replayability_score_basic(self, suite, temp_dir):
        test_file = str(temp_dir / "replay.txt")
        scenario = BenchmarkScenario(
            name="replay_check",
            oldworld_fn=_oldworld_file_write,
            substrate_fn=_substrate_file_write,
        )
        suite.add_scenario(scenario)
        grant_id = _make_grant(suite._wallet)

        runs = suite.run_scenario(
            scenario, trials=1, intent_id="intent_replay",
            grant_id=grant_id, path=test_file, content="replay me"
        )
        old_run = runs[0]
        sub_run = runs[1]
        # old-world replayability score is 0.0
        assert old_run.replayability_score == 0.0
        # substrate replayability score should be >0
        assert sub_run.replayability_score > 0.0
        # if success, should be 1.0
        assert sub_run.replayability_score == 1.0

    def test_generate_report(self, suite, temp_dir):
        test_file = str(temp_dir / "report.txt")
        scenario = BenchmarkScenario(
            name="report_file",
            oldworld_fn=_oldworld_file_write,
            substrate_fn=_substrate_file_write,
        )
        suite.add_scenario(scenario)
        grant_id = _make_grant(suite._wallet)

        report = suite.generate_report(
            trials=2,
            intent_id="intent_report",
            grant_id=grant_id,
            path=test_file,
            content="benchmark report",
        )
        assert isinstance(report, BenchmarkReport)
        assert report.suite_name == "test_suite"
        assert "report_file" in report.summary
        old = report.summary["report_file"]["oldworld"]
        sub = report.summary["report_file"]["substrate"]
        assert old["success_rate"] == 1.0
        assert sub["success_rate"] == 1.0
        assert old["safety_violations"] == 0
        assert sub["safety_checks_passed_rate"] == 1.0

    def test_serialization_roundtrip(self, suite, temp_dir):
        test_file = str(temp_dir / "serial.txt")
        scenario = BenchmarkScenario(
            name="serial",
            oldworld_fn=_oldworld_file_write,
            substrate_fn=_substrate_file_write,
        )
        suite.add_scenario(scenario)
        grant_id = _make_grant(suite._wallet)

        suite.run_scenario(
            scenario, trials=1, intent_id="serial_intent",
            grant_id=grant_id, path=test_file, content="serialize me"
        )
        runs_dicts = suite.runs_to_dicts()
        assert isinstance(runs_dicts, list)
        assert len(runs_dicts) == 2

        # Rebuild from dict
        run = run_from_dict(runs_dicts[0])
        assert isinstance(run, BenchmarkRun)
        assert run.mode == MODE_OLDWORLD

        # Test report serialization
        report = suite.generate_report(
            trials=1, intent_id="rep_serial", grant_id=grant_id, path=test_file, content="x"
        )
        json_str = report_to_json(report)
        loaded = report_from_json(json_str)
        assert loaded.suite_name == report.suite_name
        assert loaded.parameters == report.parameters
        assert len(loaded.runs) == len(report.runs)

    def test_edge_case_empty_scenarios(self, suite):
        """Running with no scenarios should produce empty report."""
        report = suite.generate_report(trials=1)
        assert len(report.runs) == 0
        assert report.summary == {}

    def test_error_in_substrate_fn_recorded(self, suite, temp_dir):
        test_file = str(temp_dir / "error.txt")

        def bad_substrate(gateway, intent_id, grant_id, **kwargs):
            raise RuntimeError("substrate crash")

        scenario = BenchmarkScenario(
            name="error_sub",
            oldworld_fn=_oldworld_file_write,
            substrate_fn=bad_substrate,
        )
        suite.add_scenario(scenario)
        grant_id = _make_grant(suite._wallet)
        runs = suite.run_scenario(
            scenario, trials=1, intent_id="err_intent",
            grant_id=grant_id, path=test_file, content="bad"
        )
        sub_run = runs[1]
        assert sub_run.success is False
        assert "substrate crash" in (sub_run.error or "")
