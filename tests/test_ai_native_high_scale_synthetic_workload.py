import pytest
import time
from agent_environment_lab.ai_native.high_scale_synthetic_workload import (
    HighScaleWorkload,
    WorkloadStats,
)


@pytest.fixture
def workload():
    wl = HighScaleWorkload(db_path=":memory:", seed=123)
    yield wl
    wl.close()


def test_workload_generation(workload):
    workload.generate_intents(10, owner_prefix="owner")
    workload.generate_agents(5)
    workload.generate_capsules(8)
    workload.generate_contracts(6)
    workload.generate_peers(4)

    assert workload.stats.total_intents == 10
    assert workload.stats.total_agents == 5
    assert workload.stats.total_capsules == 8
    assert workload.stats.total_contracts == 6
    assert workload.stats.total_peers == 4

    # Verify entities exist in the underlying stores
    intents = workload.intent_store.list()
    assert len(intents) == 10

    capsules = workload.capsule_store.list()
    assert len(capsules) == 8

    contracts = workload.contract_store.list()
    assert len(contracts) == 6

    peers = workload.peer_registry.list_cards()
    assert len(peers) == 4


def test_workload_execution(workload):
    workload.generate_intents(5)
    workload.generate_agents(3)
    workload.generate_capsules(4)
    workload.generate_contracts(3)
    workload.generate_peers(2)
    workload.execute_workload(steps=50)

    stats = workload.collect_stats()
    assert stats.total_events > 0
    # At least one of these counters should be incremented
    assert stats.total_allocations > 0 or stats.total_routes > 0 or stats.total_transfers > 0


def test_budget_exhaustion(workload):
    intent = workload.intent_store.create(owner="agent-1", goal="test budget")
    workload.resource_allocator.set_budget(intent.intent_id, "money_credits", 5.0)
    workload.resource_allocator.set_budget(intent.intent_id, "model_calls", 1.0)
    workload.intents.append(intent)

    # Allocate within budget, then exceed
    workload.resource_allocator.allocate(intent.intent_id, "money_credits", 3.0)
    with pytest.raises(Exception) as excinfo:
        workload.resource_allocator.allocate(intent.intent_id, "money_credits", 2.5)
    assert "exhausted" in str(excinfo.value).lower()

    workload.ledger.append(
        event_type="workload.error",
        actor_id="system",
        intent_id=intent.intent_id,
        object_ref="",
        authority_ref="system",
        evidence={"error": str(excinfo.value)},
    )
    stats = workload.collect_stats()
    # The error was captured manually, so budget_errors count incremented only if
    # our workload code would have counted it; we test that the exception is raised.
    assert "exhausted" in str(excinfo.value).lower()


def test_serialization(workload):
    workload.generate_intents(3)
    workload.generate_agents(2)
    workload.execute_workload(steps=10)
    d = workload.export_stats_dict()
    assert isinstance(d, dict)
    assert d["total_intents"] == 3
    assert d["total_agents"] == 2
    assert "total_events" in d
    assert d["total_events"] > 0


def test_workload_determinism():
    wl1 = HighScaleWorkload(db_path=":memory:", seed=42)
    wl2 = HighScaleWorkload(db_path=":memory:", seed=42)
    try:
        wl1.generate_intents(10)
        wl2.generate_intents(10)
        assert [i.goal for i in wl1.intents] == [i.goal for i in wl2.intents]

        wl1.generate_agents(5)
        wl2.generate_agents(5)
        assert [a.agent_id for a in wl1.agents] == [a.agent_id for a in wl2.agents]

        stats1 = wl1.export_stats_dict()
        stats2 = wl2.export_stats_dict()
        assert stats1 == stats2
    finally:
        wl1.close()
        wl2.close()


def test_edge_case_no_intents(workload):
    # Should not crash when trying to operate with no intents
    workload.execute_workload(steps=5)
    stats = workload.collect_stats()
    assert stats.total_events >= 0
    # Since no intents, agents, capsules, etc., nothing should happen beyond error recording
    assert stats.total_intents == 0
    assert stats.total_agents == 0
