"""Tests for daemon bootstrap supervisor.

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.daemon_http import AIDaemonHTTPServer
from agent_environment_lab.ai_native.daemon_bootstrap_supervisor import (
    DaemonBootstrapSupervisor,
    DaemonServiceSpec,
    DaemonServiceRecord,
    ServiceState,
    DaemonBootstrapError,
    CapabilityDeniedError,
    InvalidServiceStateError,
    ServiceNotFoundError,
)


class TestDaemonBootstrapSupervisor(unittest.TestCase):
    """Unit tests for DaemonBootstrapSupervisor."""

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def setUp(self):
        # Create a fresh temporary directory for each test to isolate ledger/daemon state
        self.data_dir = tempfile.mkdtemp(dir=self.temp_dir.name)
        self.ledger_path = os.path.join(self.data_dir, "ledger.sqlite")
        self.ledger = CausalLedger(self.ledger_path)
        self.supervisor = DaemonBootstrapSupervisor(self.ledger)

    def tearDown(self):
        # Clean up the daemon stores (they close on stop, but we also remove dir)
        if not self.data_dir:
            return
        try:
            import shutil
            shutil.rmtree(self.data_dir, ignore_errors=True)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Helper to create a new service spec with real daemons
    # ------------------------------------------------------------------
    def _create_service_spec(
        self,
        name: str = "test-svc",
        *,
        with_http: bool = False,
        daemon_kwargs: dict | None = None,
    ) -> DaemonServiceSpec:
        root = Path(self.data_dir) / name
        daemon = AIDaemon(root)
        http_daemon = None
        if with_http:
            http_daemon = AIDaemonHTTPServer(daemon, host="127.0.0.1", port=0)
        return DaemonServiceSpec(
            name=name,
            daemon=daemon,
            http_daemon=http_daemon,
            metadata={"test": True},
        )

    # ------------------------------------------------------------------
    # Success cases
    # ------------------------------------------------------------------
    def test_register_and_list_services(self):
        spec = self._create_service_spec("svc1")
        self.supervisor.register_service(spec)
        self.assertEqual(self.supervisor.list_services(), ["svc1"])

    def test_start_stop_lifecycle(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)

        # Initial state is STOPPED
        rec = self.supervisor.get_record("svc")
        self.assertEqual(rec.state, ServiceState.STOPPED)

        # Start
        started = self.supervisor.start_service("svc")
        self.assertEqual(started.state, ServiceState.RUNNING)
        self.assertTrue(started.daemon_running)

        # Inspect
        info = self.supervisor.inspect_service("svc")
        self.assertEqual(info["state"], "running")

        # Stop
        stopped = self.supervisor.stop_service("svc")
        self.assertEqual(stopped.state, ServiceState.STOPPED)
        self.assertFalse(stopped.daemon_running)

    def test_restart(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)
        self.supervisor.start_service("svc")
        rec = self.supervisor.restart_service("svc")
        self.assertEqual(rec.state, ServiceState.RUNNING)

    def test_stop_idempotent(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)
        # Stop a stopped service should succeed without error
        self.supervisor.stop_service("svc")
        rec = self.supervisor.get_record("svc")
        self.assertEqual(rec.state, ServiceState.STOPPED)
        # Second stop is allowed
        self.supervisor.stop_service("svc")
        rec2 = self.supervisor.get_record("svc")
        self.assertEqual(rec2.state, ServiceState.STOPPED)

    def test_repair_from_failed(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)

        # Manually force the service into FAILED state by killing the daemon directly
        # and then using internal _record_update (not public API).
        # We'll simulate by setting state directly, which is acceptable for unit tests.
        rec = self.supervisor.get_record("svc")
        from agent_environment_lab.ai_native.daemon_bootstrap_supervisor import DaemonServiceRecord
        self.supervisor._records["svc"] = DaemonServiceRecord(
            name="svc",
            state=ServiceState.FAILED,
        )

        # Repair
        repaired = self.supervisor.repair_service("svc")
        self.assertEqual(repaired.state, ServiceState.RUNNING)

    def test_recover_from_failed(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)

        # Set to FAILED
        self.supervisor._records["svc"] = DaemonServiceRecord(
            name="svc",
            state=ServiceState.FAILED,
        )
        repaired = self.supervisor.recover_service("svc")
        self.assertEqual(repaired.state, ServiceState.RUNNING)

    def test_serialization_roundtrip(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)
        self.supervisor.start_service("svc")

        data = self.supervisor.to_dict()
        self.assertIn("svc", data["records"])
        self.assertEqual(data["records"]["svc"]["state"], "running")

        # Reconstruct with a spec_loader
        loaded = DaemonBootstrapSupervisor.from_dict(
            data,
            self.ledger,
            spec_loader=lambda name: self._create_service_spec(name),
        )
        rec = loaded.get_record("svc")
        self.assertEqual(rec.state, ServiceState.RUNNING)

    def test_state_transitions_recorded_in_ledger(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)
        self.supervisor.start_service("svc")
        self.supervisor.stop_service("svc")

        events = self.ledger.replay()
        # We expect at least: registered, transition to starting, started, transition to stopping, stopped
        self.assertGreaterEqual(len(events), 5)

    # ------------------------------------------------------------------
    # Denial / failure cases
    # ------------------------------------------------------------------
    def test_policy_denies_start(self):
        def deny_policy(action, service_name, metadata, grant_id):
            raise CapabilityDeniedError(f"denied action {action}")

        sup = DaemonBootstrapSupervisor(self.ledger, policy_check=deny_policy)
        spec = self._create_service_spec("svc")
        sup.register_service(spec)

        with self.assertRaises(CapabilityDeniedError):
            sup.start_service("svc")

    def test_start_failed_service_raises(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)
        self.supervisor._records["svc"] = DaemonServiceRecord(
            name="svc",
            state=ServiceState.FAILED,
        )
        with self.assertRaises(InvalidServiceStateError):
            self.supervisor.start_service("svc")

    def test_non_existent_service_raises(self):
        with self.assertRaises(ServiceNotFoundError):
            self.supervisor.get_record("nonexistent")

    def test_inspect_unknown_service_raises(self):
        with self.assertRaises(ServiceNotFoundError):
            self.supervisor.inspect_service("nope")

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------
    def test_start_service_that_fails_during_daemon_start(self):
        # Simulate a daemon that raises on start()
        class BrokenDaemon:
            def start(self):
                raise RuntimeError("simulated failure")
            def stop(self):
                pass

        spec = DaemonServiceSpec(name="broken", daemon=BrokenDaemon())
        self.supervisor.register_service(spec)

        with self.assertRaises(DaemonBootstrapError):
            self.supervisor.start_service("broken")

        rec = self.supervisor.get_record("broken")
        self.assertEqual(rec.state, ServiceState.FAILED)

    def test_multiple_services_independent(self):
        spec_a = self._create_service_spec("A")
        spec_b = self._create_service_spec("B")
        self.supervisor.register_service(spec_a)
        self.supervisor.register_service(spec_b)

        self.supervisor.start_service("A")
        self.assertEqual(self.supervisor.get_record("A").state, ServiceState.RUNNING)
        self.assertEqual(self.supervisor.get_record("B").state, ServiceState.STOPPED)

        self.supervisor.stop_service("A")
        self.assertEqual(self.supervisor.get_record("A").state, ServiceState.STOPPED)

    def test_recover_from_stopped_is_disallowed(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)
        with self.assertRaises(InvalidServiceStateError):
            self.supervisor.recover_service("svc")

    def test_stop_failed_service_succeeds(self):
        spec = self._create_service_spec("svc")
        self.supervisor.register_service(spec)
        self.supervisor._records["svc"] = DaemonServiceRecord(
            name="svc",
            state=ServiceState.FAILED,
        )
        # stop is allowed from FAILED → STOPPED
        self.supervisor.stop_service("svc")
        self.assertEqual(self.supervisor.get_record("svc").state, ServiceState.STOPPED)


if __name__ == "__main__":
    unittest.main()
