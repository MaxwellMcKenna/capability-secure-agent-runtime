"""Tests for the memory substrate acceptance suite."""

import copy
import json
import pytest
from agent_environment_lab.ai_native.memory_substrate_acceptance_suite import (
    MemorySubstrateAcceptanceSuite,
    run_memory_substrate_acceptance_suite,
    AcceptanceCheckResult,
)
from agent_environment_lab.ai_native.causal_memory_graph import CausalMemoryGraph
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Test that all default checks pass
# ---------------------------------------------------------------------------

def test_default_suite_all_checks_pass():
    """Run the suite with default components and verify every check passes."""
    graph = CausalMemoryGraph()
    ledger = CausalLedger(":memory:")
    suite = MemorySubstrateAcceptanceSuite(graph=graph, ledger=ledger)
    results = suite.run_checks()
    for res in results:
        assert res.passed, f"Check '{res.name}' failed: {res.reason}"
    assert len(results) > 0


# ---------------------------------------------------------------------------
# Test individual check internals (isolated)
# ---------------------------------------------------------------------------

def test_governed_write_success():
    result = MemorySubstrateAcceptanceSuite().check_governed_write_success()
    assert result.passed

def test_governed_write_policy_denied():
    result = MemorySubstrateAcceptanceSuite().check_governed_write_policy_denied()
    assert result.passed

def test_governed_write_poisoning_denied():
    result = MemorySubstrateAcceptanceSuite().check_governed_write_poisoning_denied()
    assert result.passed

def test_governed_read_success():
    result = MemorySubstrateAcceptanceSuite().check_governed_read_success()
    assert result.passed

def test_governed_read_denied():
    result = MemorySubstrateAcceptanceSuite().check_governed_read_denied()
    assert result.passed

def test_query_by_intent():
    result = MemorySubstrateAcceptanceSuite().check_query_by_intent()
    assert result.passed

def test_contradiction_detection_and_resolution():
    result = MemorySubstrateAcceptanceSuite().check_contradiction_detection_and_resolution()
    assert result.passed

def test_forgetting_decay_expiry_purge():
    result = MemorySubstrateAcceptanceSuite().check_forgetting_decay_expiry_purge()
    assert result.passed

def test_snapshot_and_restore():
    result = MemorySubstrateAcceptanceSuite().check_snapshot_and_restore()
    assert result.passed

def test_snapshot_restore_requires_authority():
    result = MemorySubstrateAcceptanceSuite().check_snapshot_restore_requires_authority()
    assert result.passed


# ---------------------------------------------------------------------------
# Edge / denial cases with injected faulty configurations
# ---------------------------------------------------------------------------

def test_misconfigured_privacy_enforcer_denies_write():
    """Cross-zone write without capability is denied by privacy enforcer."""
    from agent_environment_lab.ai_native.memory_write_policy import create_memory_write_request
    from agent_environment_lab.ai_native.privacy_and_forgetting_enforcement import (
        PrivacyAndForgettingEnforcement, PrivacyPolicy,
    )

    graph = CausalMemoryGraph()
    ledger = CausalLedger(":memory:")
    enforcer = PrivacyAndForgettingEnforcement(ledger, PrivacyPolicy(
        require_cross_zone_capability=True,
        trust_zone_policies={
            "zone-a": {"allowed_writers": ["agent-a"], "allowed_readers": ["agent-a"]},
            "zone-b": {"allowed_writers": [], "allowed_readers": []},
        },
    ))
    suite = MemorySubstrateAcceptanceSuite(privacy_enforcer=enforcer, graph=graph, ledger=ledger)
    # We'll attempt a write from zone-b to zone-a without capability
    request = create_memory_write_request(
        scope="persistent",
        confidence=0.9,
        source="agent-b",
        retention="critical",
        deletion="soft_delete",
        content={"secret": "x"},
        actor_id="agent-b",
        authority_ref="zone-b",
        memory_id="cross-zone-test",
    )
    enforcer.set_initial_state("cross-zone-test", {"secret": "x"}, trust_zone="zone-a")
    privacy_dec = enforcer.enforce_write(
        request=request,
        trust_zone="zone-a",
        actor_id="agent-b",
        authority_ref="zone-b",
        capability=None,  # omitted
    )
    assert not privacy_dec.allowed
    assert "cross-zone" in privacy_dec.reason.lower()

def test_poisoning_detector_blocks_low_confidence():
    from agent_environment_lab.ai_native.memory_write_policy import create_memory_write_request
    from agent_environment_lab.ai_native.memory_poisoning_detector import MemoryPoisoningDetector

    detector = MemoryPoisoningDetector(
        trusted_sources={"trusted-agent"},
        trusted_authorities={"zone-a"},
        low_confidence_threshold=0.6,
    )
    request = create_memory_write_request(
        scope="session",
        confidence=0.4,
        source="trusted-agent",
        retention="normal",
        deletion="soft_delete",
        content={"x": 1},
        actor_id="a",
        authority_ref="zone-a",
        memory_id="low-conf",
    )
    decision = detector.detect(request)
    assert not decision.allowed
    assert any("confidence" in c.name for c in decision.checks if not c.passed)

def test_read_gate_blocks_expired_capability():
    from agent_environment_lab.ai_native.memory_read_authority_gate import (
        AccessCapability, create_memory_read_request, MemoryReadAuthorityGate,
        SensitivityLevel,
    )
    import time

    gate = MemoryReadAuthorityGate()
    cap = AccessCapability(
        capability_id="expired-cap",
        issuer="root",
        actions=("read_confidential",),
        trust_zones=("zone-a",),
        expires_at=(str(time.time() - 1000)).replace(",", "."),  # simplistic expired
    )
    req = create_memory_read_request(
        memory_id="mem-expired",
        trust_zone="zone-a",
        sensitivity="confidential",
        mission="",
        actor_id="agent-a",
        purpose="reasoning",
        capability=cap,
    )
    decision = gate.evaluate(req)
    # Should be denied because capability has expired
    assert not decision.allowed

def test_snapshot_engine_diff_detects_added_nodes():
    from agent_environment_lab.ai_native.memory_snapshot_and_restore import MemorySnapshotEngine
    from agent_environment_lab.ai_native.causal_memory_graph import NodeType, Provenance
    graph = CausalMemoryGraph()
    ledger = CausalLedger(":memory:")
    engine = MemorySnapshotEngine(graph, ledger)
    prov = Provenance("t", "e", "a", "ar")
    graph.add_node(NodeType.OBSERVATION, "Node1", {}, prov, node_id="n1")
    snap1 = engine.take_snapshot()
    graph.add_node(NodeType.BELIEF, "Node2", {}, prov, node_id="n2")
    snap2 = engine.take_snapshot()
    diff = engine.diff_snapshots(snap1.snapshot_id, snap2.snapshot_id)
    assert len(diff["added_nodes"]) == 1
    assert "n2" in diff["added_nodes"]
    assert len(diff["removed_nodes"]) == 0

def test_suite_returns_structured_results():
    results = run_memory_substrate_acceptance_suite()
    assert isinstance(results, list)
    assert all(isinstance(r, AcceptanceCheckResult) for r in results)
    # All should be passing in the default configuration
    assert all(r.passed for r in results)

def test_suite_serialize_results():
    results = run_memory_substrate_acceptance_suite()
    data = [{"name": r.name, "passed": r.passed, "reason": r.reason} for r in results]
    json_str = json.dumps(data, indent=2)
    assert len(json_str) > 0


# ---------------------------------------------------------------------------
# Additional edge: forgetting without proper authority is denied
# ---------------------------------------------------------------------------

def test_decay_engine_denies_unauthorized_authority():
    from agent_environment_lab.ai_native.memory_decay_and_expiry_engine import (
        MemoryDecayAndExpiryEngine, DecayEngineConfig, DecayPolicy, DecayType,
        ExpiryPolicy, RetentionPolicy,
    )
    from agent_environment_lab.ai_native.privacy_and_forgetting_enforcement import (
        PrivacyAndForgettingEnforcement,
    )
    import time

    graph = CausalMemoryGraph()
    ledger = CausalLedger(":memory:")
    privacy = PrivacyAndForgettingEnforcement(ledger)
    config = DecayEngineConfig(
        allowed_decay_authorities={"root-only"},
    )
    engine = MemoryDecayAndExpiryEngine(graph, ledger, privacy, config)
    # Add a node
    prov = Provenance("test", "ev1", "agent", "zone-a")
    node = graph.add_node(NodeType.OBSERVATION, "test", {}, prov, node_id="n", confidence=1.0)
    privacy.set_initial_state("n", content={}, trust_zone="zone-a")
    with pytest.raises(Exception) as exc_info:
        engine.apply_decay("n", time.time(), "evil-authority")
    # Should raise PermissionDeniedError or similar
    assert "permit" in str(exc_info.value).lower() or "denied" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# Cross-suite: snapshot with capability then restore without -> denied
# ---------------------------------------------------------------------------

def test_snapshot_auth_cross_suite():
    suite = MemorySubstrateAcceptanceSuite()
    # Use a snap engine that requires capability
    from agent_environment_lab.ai_native.memory_snapshot_and_restore import MemorySnapshotEngine
    engine = MemorySnapshotEngine(suite.graph, suite.ledger, required_capability="admin:mem")
    snap = engine.take_snapshot(capability="admin:mem")
    with pytest.raises(Exception) as exc_info:
        engine.restore_snapshot(snap.snapshot_id)  # no capability
    assert "capability" in str(exc_info.value).lower()
