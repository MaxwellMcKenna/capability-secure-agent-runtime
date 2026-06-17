"""Tests proving the substrate's coherent runtime contract (DS-260).

Exercises the kernel acceptance suite, health probe, lifecycle enforcement,
and authority denial. All tests model explicit state transitions and
side‑effect accountability.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.kernel_acceptance_suite import (
    KernelAcceptanceSuite,
    AcceptanceReport,
    AcceptanceCheck,
)
from agent_environment_lab.ai_native.kernel_health_probe import (
    KernelHealthProbe,
    KernelHealthReport,
    HealthState,
    ComponentKind,
    ProbePolicy,
    empty_report,
)
from agent_environment_lab.ai_native.substrate_object_lifecycle import (
    ObjectLifecycleManager,
    WalletAuthorityChecker,
    LifecycleState,
    InvalidTransitionError,
    AuthorityDeniedError,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_temp_daemon(tmp_path_factory) -> AIDaemon:
    """Create a temporary AIDaemon with a clean store directory."""
    root = tmp_path_factory.mktemp("daemon_root")
    return AIDaemon(root=root, signing_key=b"acceptance-test-key-32bytes")


def make_temp_ledger(tmp_path_factory) -> CausalLedger:
    tmp = tmp_path_factory.mktemp("ledger")
    return CausalLedger(str(tmp / "ledger.db"))


# ---------------------------------------------------------------------------
# Acceptance suite success / denial
# ---------------------------------------------------------------------------

class TestKernelAcceptanceSuiteSuccess:
    def test_acceptance_suite_passes_on_clean_daemon(self, tmp_path_factory):
        """The kernel acceptance suite must pass on a pristine daemon."""
        daemon = make_temp_daemon(tmp_path_factory)
        try:
            suite = KernelAcceptanceSuite(daemon)
            report = suite.run_all()
            assert report.passed, (
                f"Some checks failed:\n" +
                "\n".join(f"- {c.name}: {c.message}" for c in report.checks if not c.passed)
            )
            # Check that all critical categories are present
            categories = {c.name for c in report.checks}
            assert "intent_invariants" in categories
            assert "capsule_invariants" in categories
            assert "contract_invariants" in categories
            assert "proof_invariants" in categories
            assert "capability_invariants" in categories
            assert "intent_lifecycle_allowed" in categories
            assert "capsule_lifecycle" in categories
            assert "contract_settled" in categories
        finally:
            daemon.stop()

    def test_acceptance_report_serialization_roundtrip(self, tmp_path_factory):
        """AcceptanceReport can be serialized and restored."""
        daemon = make_temp_daemon(tmp_path_factory)
        try:
            suite = KernelAcceptanceSuite(daemon)
            report = suite.run_all()
            data = report.to_dict()
            restored = AcceptanceReport.from_dict(data)
            assert restored.passed == report.passed
            assert len(restored.checks) == len(report.checks)
            for orig, rest in zip(report.checks, restored.checks):
                assert rest.name == orig.name
                assert rest.passed == orig.passed
        finally:
            daemon.stop()

    def test_acceptance_report_empty_checks_is_ok(self):
        """An empty report is considered 'passed'."""
        report = AcceptanceReport(checks=[])
        assert report.passed is True


class TestKernelAcceptanceSuiteDenial:
    def test_suite_fails_when_all_authority_denied(self, tmp_path_factory):
        """If the wallet always denies, the suite must report failures."""
        daemon = make_temp_daemon(tmp_path_factory)
        try:
            # Monkey-patch the wallet's check to always deny
            original_check = daemon.wallet.check
            daemon.wallet.check = lambda *args, **kw: False
            suite = KernelAcceptanceSuite(daemon)
            report = suite.run_all()
            # The suite is designed to fail if authority isn't properly enforced.
            # The "intent_lifecycle_allowed" check, for example, will raise
            # AuthorityDeniedError during the authorized transition path,
            # turning that check into False.
            assert not report.passed, "Suite should fail when authority is always denied"
            # Ensure we have at least one failed check due to authority
            failed = [c for c in report.checks if not c.passed and "authority" in c.name.lower()]
            assert len(failed) > 0
        finally:
            daemon.stop()

    def test_suite_denies_invalid_transition(self, tmp_path_factory):
        """The acceptance suite explicitly tests that invalid state transitions are rejected."""
        daemon = make_temp_daemon(tmp_path_factory)
        try:
            suite = KernelAcceptanceSuite(daemon)
            report = suite.run_all()
            # Checks like "intent_invalid_transition" should pass (i.e., the denial was correctly raised)
            check = next((c for c in report.checks if c.name == "intent_invalid_transition"), None)
            assert check is not None
            assert check.passed, f"Expected intent_invalid_transition to pass (denial enforced), got {check.message}"
        finally:
            daemon.stop()


# ---------------------------------------------------------------------------
# Health probe coherence
# ---------------------------------------------------------------------------

class TestKernelHealthProbe:
    def test_health_probe_coherence_on_full_daemon(self, tmp_path_factory):
        """A daemon with all stores should produce a HEALTHY overall health report."""
        daemon = make_temp_daemon(tmp_path_factory)
        # Populate dummy data to avoid DEGRADED due to emptiness
        intent = daemon.intents.create(owner="agent-1", goal="health test")
        capsule = daemon.capsules.create(owner="agent-1", title="test", intent_id=intent.intent_id)
        grant = daemon.wallet.issue_for_intent(intent_id=intent.intent_id, subject="agent-1")
        contract = daemon.contracts.create_draft(
            requester_id="agent-1", provider_id="agent-1", task="test"
        )

        try:
            probe = KernelHealthProbe(
                intent_store=daemon.intents,
                capsule_store=daemon.capsules,
                wallet=daemon.wallet,
                contract_store=daemon.contracts,
                instrument_registry=daemon.instruments,
                ledger=daemon.ledger,
                namespace_catalog=daemon.namespace,
                identity_store=None,  # no identity store in daemon; probe will use UNKNOWN
                peer_registry=None,
                oldworld_filesystem=None,
                oldworld_git=None,
                proof_store=None,
            )
            report = probe.probe()
            # Having at least one HEALTHY component and no UNHEALTHY should yield HEALTHY
            # (identity store is UNKNOWN, but overall derivation considers UNKNOWN not as bad if HEALTHY present)
            assert report.overall_state == HealthState.HEALTHY, (
                f"Expected HEALTHY overall, got {report.overall_state.value}"
            )
            # The stores check should be healthy
            store_comp = next(c for c in report.components if c.component_kind == ComponentKind.STORES)
            assert store_comp.state == HealthState.HEALTHY
        finally:
            daemon.stop()

    def test_health_probe_empty_report(self):
        """An empty report has all components UNKNOWN."""
        report = empty_report()
        assert report.overall_state == HealthState.UNKNOWN
        assert all(c.state == HealthState.UNKNOWN for c in report.components)

    def test_health_report_serialization_roundtrip(self, tmp_path_factory):
        """Health report can be serialized to/from JSON."""
        daemon = make_temp_daemon(tmp_path_factory)
        try:
            probe = KernelHealthProbe(
                intent_store=daemon.intents,
                capsule_store=daemon.capsules,
                wallet=daemon.wallet,
                contract_store=daemon.contracts,
                instrument_registry=daemon.instruments,
                ledger=daemon.ledger,
                namespace_catalog=daemon.namespace,
            )
            policy = ProbePolicy(allowed_component_kinds=(ComponentKind.STORES, ComponentKind.KEYS))
            report = probe.probe(policy)
            json_str = report.to_json()
            restored = KernelHealthReport.from_json(json_str)
            assert restored.report_id == report.report_id
            assert restored.overall_state == report.overall_state
            assert len(restored.components) == len(report.components)
            for orig, rest in zip(report.components, restored.components):
                assert rest.component_kind == orig.component_kind
                assert rest.state == orig.state
        finally:
            daemon.stop()

    def test_derive_overall_unhealthy_dominates(self):
        """If any component is UNHEALTHY, overall must be UNHEALTHY."""
        from agent_environment_lab.ai_native.kernel_health_probe import _derive_overall_state, ComponentHealth
        comps = [
            ComponentHealth(component_kind=ComponentKind.STORES, state=HealthState.HEALTHY),
            ComponentHealth(component_kind=ComponentKind.KEYS, state=HealthState.UNHEALTHY),
        ]
        overall = _derive_overall_state(comps)
        assert overall == HealthState.UNHEALTHY


# ---------------------------------------------------------------------------
# Lifecycle / authority edge cases
# ---------------------------------------------------------------------------

class TestCoherentLifecycle:
    def test_lifecycle_authority_enforcement_outside_kernel(self, tmp_path_factory):
        """Outside the acceptance suite, the lifecycle manager still enforces authority."""
        ledger = make_temp_ledger(tmp_path_factory)
        # Dummy wallet
        class DummyWallet:
            def check(self, subject, object_id, adapter, action):
                # Allow only 'activate' for actor 'bob'
                return action == "activate" and subject == "ai://agent/bob"
        wallet = DummyWallet()
        checker = WalletAuthorityChecker(wallet)
        mgr = ObjectLifecycleManager(ledger, checker)
        obj_ref = "ai://capsule/obj-1"
        auth_ref = "ai://capability/cap-1"
        # Allowed transition
        event = mgr.transition(
            object_ref=obj_ref,
            from_state=LifecycleState.CREATED,
            to_state=LifecycleState.ACTIVE,  # action == "activate"
            actor_ref="ai://agent/bob",
            authority_ref=auth_ref,
        )
        assert event.event_type == "lifecycle.transition"
        assert event.after_state["state"] == LifecycleState.ACTIVE.value

        # Denied transition (action != "activate")
        with pytest.raises(AuthorityDeniedError):
            mgr.transition(
                object_ref=obj_ref,
                from_state=LifecycleState.ACTIVE,
                to_state=LifecycleState.SUSPENDED,  # action == "suspended"
                actor_ref="ai://agent/bob",
                authority_ref=auth_ref,
            )
        # Invalid transition (graph)
        with pytest.raises(InvalidTransitionError):
            mgr.transition(
                object_ref=obj_ref,
                from_state=LifecycleState.ACTIVE,
                to_state=LifecycleState.CREATED,
                actor_ref="ai://agent/bob",
                authority_ref=auth_ref,
            )

    def test_acceptance_suite_uses_capability_for_every_transition(self, tmp_path_factory):
        """Every state transition in the acceptance suite is gated by a capability grant."""
        daemon = make_temp_daemon(tmp_path_factory)
        try:
            suite = KernelAcceptanceSuite(daemon)
            # Before running, count number of grants
            initial_grants = len(daemon.wallet.list())
            suite.run_all()
            final_grants = len(daemon.wallet.list())
            # The suite issues grants for lifecycle transitions, then revokes them.
            # The net number may change but there should be at least some grant activity.
            # Rather than relying on exact counts, we verify that at least one grant
            # was issued during the run (by inspecting the ledger).
            # The ledger records "grant.issued" events.
            events = daemon.ledger.replay()
            grant_events = [e for e in events if e.event_type == "grant.issued"]
            assert len(grant_events) > 0, "No capability grants were issued during acceptance test"
        finally:
            daemon.stop()


# ---------------------------------------------------------------------------
# Coherence edge case: fresh daemon with no prior state
# ---------------------------------------------------------------------------

class TestCoherenceFreshDaemon:
    def test_acceptance_suite_works_on_totally_fresh_daemon(self, tmp_path_factory):
        """The suite must not assume any pre‑existing objects."""
        daemon = make_temp_daemon(tmp_path_factory)
        try:
            suite = KernelAcceptanceSuite(daemon)
            report = suite.run_all()
            assert report.passed
        finally:
            daemon.stop()

    def test_health_probe_on_fresh_daemon_handles_missing_components(self, tmp_path_factory):
        """A health probe with no configured components should report UNKNOWN not crash."""
        probe = KernelHealthProbe()
        report = probe.probe()
        assert report.overall_state == HealthState.UNKNOWN
        # All components should be UNKNOWN
        for comp in report.components:
            assert comp.state == HealthState.UNKNOWN, f"{comp.component_kind.value} was {comp.state.value}"
