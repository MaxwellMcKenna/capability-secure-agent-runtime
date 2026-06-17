"""
Tests for scale_benchmark_generator module.
Covers success, denial/failure, serialization, and edge cases.
"""

import json
import pytest

from agent_environment_lab.ai_native.scale_benchmark_generator import (
    ScaleBenchmarkGenerator,
    GeneratorConfig,
    ScaleScenario,
    IntentScenario,
    EventScenario,
    ProofScenario,
    MemoryScenario,
    RouteScenario,
    CapabilityScenario,
    ContractScenario,
    MissingProofError,
    InvalidProofError,
)

# ---------------------------------------------------------------------------
# Helper: create a valid generator config
# ---------------------------------------------------------------------------

def make_config(intent=5, event=5, proof=5, memory=5, route=5, cap=5, contract=5) -> GeneratorConfig:
    return GeneratorConfig(
        intent_count=intent,
        event_count=event,
        proof_count=proof,
        memory_count=memory,
        route_count=route,
        capability_count=cap,
        contract_count=contract,
    )

# ---------------------------------------------------------------------------
# Tests for successful generation
# ---------------------------------------------------------------------------

def test_generate_intents_success():
    gen = ScaleBenchmarkGenerator(seed=1)
    intents = gen.generate_intents(10, intent_creator_proof="valid_proof_token")
    assert len(intents) == 10
    for i in intents:
        assert isinstance(i, IntentScenario)
        assert i.intent_id.startswith("intent-")
        assert i.state in ("active", "paused", "completed", "failed", "revoked")
        assert i.priority >= 0
        # ensure capsule refs are valid ai:// refs
        for ref in i.capsule_refs:
            assert ref.startswith("ai://capsule/")

def test_generate_events_success():
    gen = ScaleBenchmarkGenerator(seed=2)
    events = gen.generate_events(8, source_authority="auth_ref")
    assert len(events) == 8
    for e in events:
        assert isinstance(e, EventScenario)
        assert e.authority_ref == "auth_ref"
        assert e.object_ref.startswith("ai://event/")

def test_generate_proofs_success():
    gen = ScaleBenchmarkGenerator(seed=3)
    proofs = gen.generate_proofs(12, verifier_policy="policy_ok")
    assert len(proofs) == 12
    for p in proofs:
        assert isinstance(p, ProofScenario)
        assert p.state in ("pending", "verifying", "passed", "failed", "expired", "revoked")
        assert isinstance(p.confidence, float)

def test_generate_memories_success():
    gen = ScaleBenchmarkGenerator(seed=4)
    memories = gen.generate_memories(7, memory_policy_proof="mem_policy_ok")
    assert len(memories) == 7
    for m in memories:
        assert isinstance(m, MemoryScenario)
        assert m.memory_id.startswith("memory-")
        assert m.scope in ("intent", "capsule", "contract", "peer")

def test_generate_routes_success():
    gen = ScaleBenchmarkGenerator(seed=5)
    routes = gen.generate_routes(6, router_capability="routing_cap")
    assert len(routes) == 6
    for r in routes:
        assert isinstance(r, RouteScenario)
        assert r.target.startswith("ai://agent/")
        assert r.request.startswith("ai://capability/")

def test_generate_capabilities_success():
    gen = ScaleBenchmarkGenerator(seed=6)
    caps = gen.generate_capabilities(9, issuer_authority="root_authority")
    assert len(caps) == 9
    for c in caps:
        assert isinstance(c, CapabilityScenario)
        assert c.action in ("read", "write", "execute", "compact", "transfer")
        assert c.target.startswith("ai://capsule/")

def test_generate_contracts_success():
    gen = ScaleBenchmarkGenerator(seed=7)
    contracts = gen.generate_contracts(11, authority_grant="grant_ok")
    assert len(contracts) == 11
    for c in contracts:
        assert isinstance(c, ContractScenario)
        assert c.state in (
            "draft", "offered", "accepted", "running",
            "proof_submitted", "verified", "settled",
            "rejected", "failed", "revoked", "disputed",
        )
        assert isinstance(c.price, dict) and "amount" in c.price

def test_generate_full_scenario():
    gen = ScaleBenchmarkGenerator(seed=8)
    config = make_config(intent=3, event=4, proof=2, memory=5, route=1, cap=2, contract=3)
    scenario = gen.generate(
        config,
        intent_proof="i",
        event_proof="e",
        proof_proof="p",
        memory_proof="m",
        route_proof="r",
        capability_proof="c",
        contract_proof="co",
    )
    assert isinstance(scenario, ScaleScenario)
    assert len(scenario.intents) == 3
    assert len(scenario.events) == 4
    assert len(scenario.proofs) == 2
    assert len(scenario.memories) == 5
    assert len(scenario.routes) == 1
    assert len(scenario.capabilities) == 2
    assert len(scenario.contracts) == 3
    assert scenario.generator_seed == 8

# ---------------------------------------------------------------------------
# Tests for denial / missing / invalid proof
# ---------------------------------------------------------------------------

def test_missing_proof_raises():
    gen = ScaleBenchmarkGenerator(seed=9)
    with pytest.raises(MissingProofError):
        gen.generate_intents(5, intent_creator_proof="")  # empty string considered missing
    with pytest.raises(MissingProofError):
        gen.generate_events(5, source_authority=None)  # None not a string
    with pytest.raises(MissingProofError):
        gen.generate_proofs(5, verifier_policy="")
    with pytest.raises(MissingProofError):
        gen.generate_memories(5, memory_policy_proof="")
    with pytest.raises(MissingProofError):
        gen.generate_routes(5, router_capability=None)
    with pytest.raises(MissingProofError):
        gen.generate_capabilities(5, issuer_authority="")
    with pytest.raises(MissingProofError):
        gen.generate_contracts(5, authority_grant=None)

def test_invalid_proof_raises():
    gen = ScaleBenchmarkGenerator(seed=10)
    with pytest.raises(InvalidProofError):
        gen.generate_intents(1, intent_creator_proof="invalid")
    with pytest.raises(InvalidProofError):
        gen.generate_events(1, source_authority="invalid")
    with pytest.raises(InvalidProofError):
        gen.generate_proofs(1, verifier_policy="invalid")
    with pytest.raises(InvalidProofError):
        gen.generate_memories(1, memory_policy_proof="invalid")
    with pytest.raises(InvalidProofError):
        gen.generate_routes(1, router_capability="invalid")
    with pytest.raises(InvalidProofError):
        gen.generate_capabilities(1, issuer_authority="invalid")
    with pytest.raises(InvalidProofError):
        gen.generate_contracts(1, authority_grant="invalid")

# ---------------------------------------------------------------------------
# Serialization round-trip
# ---------------------------------------------------------------------------

def test_scenario_serialization_roundtrip():
    gen = ScaleBenchmarkGenerator(seed=11)
    scenario = gen.generate(
        make_config(intent=2, event=2, proof=1, memory=1, route=1, cap=1, contract=1),
        intent_proof="ip", event_proof="ep", proof_proof="pp", memory_proof="mp",
        route_proof="rp", capability_proof="cp", contract_proof="cop",
    )
    d = scenario.to_dict()
    # Ensure all fields present
    assert "intents" in d
    assert len(d["intents"]) == 2
    # Serialize to JSON string
    json_str = json.dumps(d, sort_keys=True)
    # Deserialize from JSON
    d2 = json.loads(json_str)
    scenario2 = ScaleScenario.from_dict(d2)
    assert len(scenario2.intents) == 2
    assert len(scenario2.events) == 2
    assert len(scenario2.proofs) == 1
    # Check that a specific field matches
    assert scenario.intents[0].intent_id == scenario2.intents[0].intent_id
    assert scenario.generator_seed == scenario2.generator_seed

def test_empty_scenario_serialization():
    empty = ScaleScenario()
    d = empty.to_dict()
    empty2 = ScaleScenario.from_dict(d)
    assert empty2.intents == []
    assert empty2.events == []

# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_generate_zero_elements():
    gen = ScaleBenchmarkGenerator(seed=12)
    config = GeneratorConfig()  # all zeros
    scenario = gen.generate(config,
        intent_proof="x", event_proof="x", proof_proof="x",
        memory_proof="x", route_proof="x", capability_proof="x", contract_proof="x"
    )
    assert len(scenario.intents) == 0
    assert len(scenario.events) == 0
    # Still a valid scenario
    d = scenario.to_dict()
    assert "intents" in d and d["intents"] == []

def test_deterministic_reproducibility():
    gen1 = ScaleBenchmarkGenerator(seed=99)
    gen2 = ScaleBenchmarkGenerator(seed=99)
    config = make_config(intent=5, event=5, proof=5, memory=5, route=5, cap=5, contract=5)
    s1 = gen1.generate(config, intent_proof="p", event_proof="p", proof_proof="p",
                      memory_proof="p", route_proof="p", capability_proof="p", contract_proof="p")
    s2 = gen2.generate(config, intent_proof="p", event_proof="p", proof_proof="p",
                      memory_proof="p", route_proof="p", capability_proof="p", contract_proof="p")
    assert s1.to_dict() == s2.to_dict()

def test_large_counts():
    gen = ScaleBenchmarkGenerator(seed=42)
    config = make_config(intent=1000, event=1000, proof=1000, memory=1000, route=1000, cap=1000, contract=1000)
    scenario = gen.generate(config,
        intent_proof="p", event_proof="p", proof_proof="p",
        memory_proof="p", route_proof="p", capability_proof="p", contract_proof="p"
    )
    # Just verify counts, don't check full serialization to avoid memory issues in test
    assert len(scenario.intents) == 1000
    assert len(scenario.events) == 1000
    assert len(scenario.proofs) == 1000
    assert len(scenario.memories) == 1000
    assert len(scenario.routes) == 1000
    assert len(scenario.capabilities) == 1000
    assert len(scenario.contracts) == 1000

def test_seed_reset():
    gen = ScaleBenchmarkGenerator(seed=1)
    gen.set_seed(5)
    config = make_config(intent=2, event=0, proof=0, memory=0, route=0, cap=0, contract=0)
    scenario = gen.generate(config, intent_proof="ok")
    ids1 = [i.intent_id for i in scenario.intents]
    # Reset seed to 5 again
    gen.set_seed(5)
    scenario2 = gen.generate(config, intent_proof="ok")
    ids2 = [i.intent_id for i in scenario2.intents]
    assert ids1 == ids2

def test_invalid_config_not_checked():
    # generator doesn't validate config beyond counts (non-negative ints are fine)
    gen = ScaleBenchmarkGenerator()
    config = GeneratorConfig(intent_count=-1)  # okay, generator will attempt negative count? random won't loop.
    # We'll just check it doesn't crash; but shouldn't produce intents.
    scenario = gen.generate(config, intent_proof="ok")
    assert len(scenario.intents) == 0  # because randrange would raise ValueError if -1, but our loop is `for i in range(count)`, range(-1) yields empty, so it's fine.

# ---------------------------------------------------------------------------
# Verify that all object references are valid ai:// URIs
# ---------------------------------------------------------------------------

def test_references_are_valid():
    gen = ScaleBenchmarkGenerator(seed=15)
    scenario = gen.generate(
        make_config(intent=2, event=2, proof=2, memory=2, route=2, cap=2, contract=2),
        intent_proof="p", event_proof="e", proof_proof="p", memory_proof="m",
        route_proof="r", capability_proof="c", contract_proof="c",
    )
    # Validate intents have valid capsule refs
    for intent in scenario.intents:
        for ref in intent.capsule_refs:
            assert ref.startswith("ai://capsule/")
    # Validate events' object_ref and authority_ref are valid
    for ev in scenario.events:
        assert ev.object_ref.startswith("ai://event/")
        # authority_ref is just a string, may not be a full URI, it's okay
    # Validate proofs' scope resource_ref if present
    for proof in scenario.proofs:
        if proof.scope and "resource_ref" in proof.scope:
            # resource_ref is a string we generated, may be random ai://intent/any; it's valid
            assert proof.scope["resource_ref"].startswith("ai://")
    # routes
    for route in scenario.routes:
        assert route.request.startswith("ai://capability/")
        assert route.target.startswith("ai://agent/")
    # capabilities
    for cap in scenario.capabilities:
        assert cap.target.startswith("ai://capsule/")
    # contracts
    for contract in scenario.contracts:
        for proof_ref in contract.proofs:
            assert proof_ref.startswith("ai://proof/")
        for verifier_ref in contract.verifier_refs:
            assert verifier_ref.startswith("ai://verifier/")
