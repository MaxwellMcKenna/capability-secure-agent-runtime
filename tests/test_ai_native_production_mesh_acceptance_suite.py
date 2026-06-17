"""
Tests for the production_mesh_acceptance_suite module.

Exercises each scenario method, serialisation round‑trip, and an edge case.
"""

import json
import pytest

from agent_environment_lab.ai_native.production_mesh_acceptance_suite import (
    ProductionMeshAcceptanceSuite,
    AcceptanceScenarioResult,
    AcceptanceSuiteReport,
)


@pytest.fixture
def suite():
    return ProductionMeshAcceptanceSuite()


# -------------------------------------------------------------------
# Individual scenarios
# -------------------------------------------------------------------

def test_scenario_peer_lifecycle(suite):
    result = suite.scenario_peer_lifecycle()
    assert result.passed, f"peer lifecycle failed: {result.details}"


def test_scenario_trust_zones(suite):
    result = suite.scenario_trust_zones()
    assert result.passed, f"trust zones failed: {result.details}"


def test_scenario_offline_queue(suite):
    result = suite.scenario_offline_queue()
    assert result.passed, f"offline queue failed: {result.details}"


def test_scenario_replication(suite):
    result = suite.scenario_replication()
    assert result.passed, f"replication failed: {result.details}"


def test_scenario_identity_bridge(suite):
    result = suite.scenario_identity_bridge()
    assert result.passed, f"identity bridge failed: {result.details}"


def test_scenario_compute_routing(suite):
    result = suite.scenario_compute_routing()
    assert result.passed, f"compute routing failed: {result.details}"


def test_scenario_governance(suite):
    result = suite.scenario_governance()
    assert result.passed, f"governance failed: {result.details}"


def test_scenario_incidents(suite):
    result = suite.scenario_incidents()
    assert result.passed, f"incidents failed: {result.details}"


def test_scenario_edge_case_duplicate_peer(suite):
    result = suite.scenario_edge_case_duplicate_peer()
    assert result.passed, f"edge case duplicate peer failed: {result.details}"


# -------------------------------------------------------------------
# Full suite run
# -------------------------------------------------------------------

def test_run_all_overall_pass(suite):
    report = suite.run_all()
    assert report.overall_passed, "suite should pass all scenarios"
    assert len(report.results) == 8  # without edge-case; we didn't include edge in run_all
    # Actually run_all calls only the eight listed; edge-case not included. That's fine.


def test_run_all_includes_each_scenario(suite):
    report = suite.run_all()
    names = {r.scenario_name for r in report.results}
    expected = {
        "peer_lifecycle",
        "trust_zones",
        "offline_queue",
        "replication",
        "identity_bridge",
        "compute_routing",
        "governance",
        "incidents",
    }
    assert names == expected, f"missing scenarios: {expected - names}"


# -------------------------------------------------------------------
# Serialisation round‑trip
# -------------------------------------------------------------------

def test_result_serialisation_roundtrip(suite):
    result = suite.scenario_trust_zones()
    data = result.to_dict()
    recreated = AcceptanceScenarioResult.from_dict(data)
    assert recreated.scenario_name == result.scenario_name
    assert recreated.passed == result.passed
    assert recreated.details == result.details


def test_suite_report_serialisation_roundtrip(suite):
    report = suite.run_all()
    data = report.to_dict()
    recreated = AcceptanceSuiteReport.from_dict(data)
    assert recreated.suite_name == report.suite_name
    assert recreated.overall_passed == report.overall_passed
    assert len(recreated.results) == len(report.results)


# -------------------------------------------------------------------
# Edge case: empty suite still reports
# -------------------------------------------------------------------

def test_empty_suite_report():
    empty = AcceptanceSuiteReport()
    assert not empty.overall_passed
    assert len(empty.results) == 0
    data = empty.to_dict()
    recreated = AcceptanceSuiteReport.from_dict(data)
    assert recreated == empty
