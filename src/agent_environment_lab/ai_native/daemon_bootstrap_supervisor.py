"""Daemon Bootstrap Supervisor: start, stop, inspect, repair, and recover local substrate services.

Provides a narrow module for managing the lifecycle of AI-native daemon services.
Models state transitions explicitly and records them in a causal ledger for
later inspection, replay, or verification.  Where authority, side effects, or
cross-peer communication appear, explicit policy/capability/proof inputs are
required.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.daemon_http import AIDaemonHTTPServer


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DaemonBootstrapError(Exception):
    """Base exception for daemon bootstrap supervisor errors."""
    pass


class ServiceNotFoundError(DaemonBootstrapError):
    """Raised when a service is not registered."""


class InvalidServiceStateError(DaemonBootstrapError):
    """Raised when an operation is requested on a service in an incompatible state."""


class CapabilityDeniedError(DaemonBootstrapError):
    """Raised when an authority check denies an action."""


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class ServiceState(Enum):
    """Well-known states for a managed daemon service."""
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    FAILED = "failed"
    RECOVERING = "recovering"


# Allowed transitions: (current, target) -> True if allowed
_VALID_TRANSITIONS: Dict[Tuple[ServiceState, ServiceState], bool] = {
    (ServiceState.STOPPED, ServiceState.STARTING): True,
    (ServiceState.STARTING, ServiceState.RUNNING): True,
    (ServiceState.STARTING, ServiceState.FAILED): True,
    (ServiceState.RUNNING, ServiceState.STOPPING): True,
    (ServiceState.STOPPING, ServiceState.STOPPED): True,
    (ServiceState.STOPPING, ServiceState.FAILED): True,
    (ServiceState.RUNNING, ServiceState.FAILED): True,
    (ServiceState.FAILED, ServiceState.RECOVERING): True,
    (ServiceState.RECOVERING, ServiceState.RUNNING): True,
    (ServiceState.RECOVERING, ServiceState.FAILED): True,
    (ServiceState.RUNNING, ServiceState.STOPPED): True,  # fast-stop (force)
    (ServiceState.FAILED, ServiceState.STOPPED): True,   # force-stop failed service
}


def _validate_transition(current: ServiceState, target: ServiceState) -> None:
    """Check whether a state transition is allowed."""
    if (current, target) not in _VALID_TRANSITIONS:
        raise InvalidServiceStateError(
            f"Transition from {current.value} to {target.value} is not allowed"
        )


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DaemonServiceSpec:
    """Descriptor for a service managed by the supervisor.

    Holds references to the actual daemon and its HTTP server so that
    the supervisor can start and stop them.
    """
    name: str
    daemon: AIDaemon
    http_daemon: Optional[AIDaemonHTTPServer] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DaemonServiceRecord:
    """Runtime record reflecting the current state of a service."""
    name: str
    state: ServiceState
    daemon_running: bool = False
    http_running: bool = False
    last_event_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------


class DaemonBootstrapSupervisor:
    """Manages the lifecycle of local substrate daemon services.

    Every state change is recorded in the provided causal ledger so that
    later waves can inspect, replay, or verify the transitions.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        *,
        policy_check: Optional[Callable[[str, str, dict, Optional[str]], None]] = None,
    ) -> None:
        self._ledger = ledger
        self._policy_check = policy_check  # (action, service_name, metadata, grant_id) -> raises CapabilityDeniedError on deny
        self._specs: Dict[str, DaemonServiceSpec] = {}
        self._records: Dict[str, DaemonServiceRecord] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_service(self, spec: DaemonServiceSpec) -> None:
        """Register a new service for the supervisor to manage.

        The service must not already be registered.  The initial state is STOPPED.
        """
        if spec.name in self._records:
            raise DaemonBootstrapError(f"Service '{spec.name}' is already registered")
        self._specs[spec.name] = spec
        self._records[spec.name] = DaemonServiceRecord(
            name=spec.name,
            state=ServiceState.STOPPED,
        )
        # Record registration in the ledger
        self._emit_event(spec.name, "daemon.registered", before=ServiceState.STOPPED, after=ServiceState.STOPPED)

    # ------------------------------------------------------------------
    # Lifecycle commands
    # ------------------------------------------------------------------

    def start_service(
        self,
        service_name: str,
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DaemonServiceRecord:
        """Transition a STOPPED service to RUNNING.

        Steps:
        1. Move to STARTING.
        2. Start the underlying daemon and HTTP server.
        3. On success, move to RUNNING; on failure, move to FAILED.

        Raises CapabilityDeniedError if the authority check fails.
        """
        record = self._get_record(service_name)
        spec = self._specs[service_name]

        self._check_policy("start", service_name, metadata or {}, grant_id)
        self._assert_state(record.state, frozenset({ServiceState.STOPPED}))

        # 1. Move to STARTING
        self._transition(service_name, ServiceState.STARTING)

        try:
            # 2. Start daemon and HTTP server
            spec.daemon.start()
            daemon_ok = True
            http_ok = True
            if spec.http_daemon is not None:
                self._start_http(spec.http_daemon)
                http_ok = True
        except Exception as exc:
            # Rollback to FAILED
            self._record_update(
                service_name,
                ServiceState.FAILED,
                daemon_running=False,
                http_running=False,
                event_id=self._emit_event(
                    service_name,
                    "daemon.start_failed",
                    before=ServiceState.STARTING,
                    after=ServiceState.FAILED,
                ),
            )
            raise DaemonBootstrapError(f"Start of '{service_name}' failed: {exc}") from exc

        # 3. Transition to RUNNING
        self._record_update(
            service_name,
            ServiceState.RUNNING,
            daemon_running=True,
            http_running=http_ok,
            event_id=self._emit_event(
                service_name,
                "daemon.started",
                before=ServiceState.STARTING,
                after=ServiceState.RUNNING,
            ),
        )
        return self._get_record(service_name)

    def stop_service(
        self,
        service_name: str,
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DaemonServiceRecord:
        """Transition a RUNNING or FAILED service to STOPPED.

        Steps:
        1. Move to STOPPING (if currently RUNNING).
        2. Stop the HTTP server and daemon.
        3. Move to STOPPED.

        Raises CapabilityDeniedError if the authority check fails.
        """
        record = self._get_record(service_name)
        spec = self._specs[service_name]

        self._check_policy("stop", service_name, metadata or {}, grant_id)
        # Allowed states: RUNNING, FAILED, and possibly already STOPPED (idempotent)
        allowed = frozenset({ServiceState.RUNNING, ServiceState.FAILED, ServiceState.STOPPED})
        if record.state == ServiceState.STOPPED:
            return record  # already stopped
        self._assert_state(record.state, allowed)

        # If running, transition to STOPPING first
        if record.state == ServiceState.RUNNING:
            self._transition(service_name, ServiceState.STOPPING)

        try:
            # Stop HTTP server first
            if spec.http_daemon is not None:
                self._stop_http(spec.http_daemon)
            # Stop the daemon
            spec.daemon.stop()
        except Exception as exc:
            self._record_update(
                service_name,
                ServiceState.FAILED,
                daemon_running=False,
                http_running=False,
                event_id=self._emit_event(
                    service_name,
                    "daemon.stop_failed",
                    before=ServiceState.STOPPING if record.state == ServiceState.RUNNING else record.state,
                    after=ServiceState.FAILED,
                ),
            )
            raise DaemonBootstrapError(f"Stop of '{service_name}' failed: {exc}") from exc

        # Transition to STOPPED
        self._record_update(
            service_name,
            ServiceState.STOPPED,
            daemon_running=False,
            http_running=False,
            event_id=self._emit_event(
                service_name,
                "daemon.stopped",
                before=ServiceState.STOPPING if record.state == ServiceState.RUNNING else record.state,
                after=ServiceState.STOPPED,
            ),
        )
        return self._get_record(service_name)

    def restart_service(
        self,
        service_name: str,
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DaemonServiceRecord:
        """Restart a RUNNING or FAILED service.

        Internally calls stop_service() then start_service().
        If the stop fails the service will be left in FAILED.
        """
        self._check_policy("restart", service_name, metadata or {}, grant_id)
        # Stop (idempotent)
        try:
            self.stop_service(service_name, grant_id=grant_id, metadata=metadata)
        except DaemonBootstrapError:
            # Record may already be in FAILED; bail out
            raise
        # Start
        return self.start_service(service_name, grant_id=grant_id, metadata=metadata)

    def inspect_service(self, service_name: str) -> Dict[str, Any]:
        """Return a detailed snapshot of the service's current state and health.

        Useful for operators and downstream tooling.
        """
        record = self._get_record(service_name)
        spec = self._specs[service_name]
        return {
            "name": record.name,
            "state": record.state.value,
            "daemon_running": record.daemon_running,
            "http_running": record.http_running,
            "last_event_id": record.last_event_id,
            "metadata": dict(record.metadata),
            "spec": {
                "name": spec.name,
                "has_http_server": spec.http_daemon is not None,
                "metadata": dict(spec.metadata),
            },
        }

    def repair_service(
        self,
        service_name: str,
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DaemonServiceRecord:
        """Attempt to repair a service by stopping and then starting it.

        Only allowed when the service is in STOPPED or FAILED state.
        """
        self._check_policy("repair", service_name, metadata or {}, grant_id)
        record = self._get_record(service_name)
        allowed = frozenset({ServiceState.STOPPED, ServiceState.FAILED})
        self._assert_state(record.state, allowed)

        # Force-stop if needed (includes FAILED -> STOPPED via allowed transition)
        if record.state != ServiceState.STOPPED:
            self._transition(service_name, ServiceState.STOPPED)
            # Actually reset daemon state: we need to stop it if it was running
            self._stop_daemons_force(service_name)

        # Now start
        return self.start_service(service_name, grant_id=grant_id, metadata=metadata)

    def recover_service(
        self,
        service_name: str,
        *,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DaemonServiceRecord:
        """Attempt to recover a FAILED service.

        Transitions: FAILED → RECOVERING → RUNNING (or back to FAILED).
        """
        self._check_policy("recover", service_name, metadata or {}, grant_id)
        record = self._get_record(service_name)
        self._assert_state(record.state, frozenset({ServiceState.FAILED}))

        # 1. RECOVERING
        self._transition(service_name, ServiceState.RECOVERING)

        try:
            # Perform a full stop+start clean-up
            self._stop_daemons_force(service_name)
            spec = self._specs[service_name]
            spec.daemon.start()
            if spec.http_daemon is not None:
                self._start_http(spec.http_daemon)
        except Exception:
            self._record_update(
                service_name,
                ServiceState.FAILED,
                daemon_running=False,
                http_running=False,
                event_id=self._emit_event(
                    service_name,
                    "daemon.recover_failed",
                    before=ServiceState.RECOVERING,
                    after=ServiceState.FAILED,
                ),
            )
            raise

        # 2. RUNNING
        self._record_update(
            service_name,
            ServiceState.RUNNING,
            daemon_running=True,
            http_running=spec.http_daemon is not None,
            event_id=self._emit_event(
                service_name,
                "daemon.recovered",
                before=ServiceState.RECOVERING,
                after=ServiceState.RUNNING,
            ),
        )
        return self._get_record(service_name)

    # ------------------------------------------------------------------
    # State inspection
    # ------------------------------------------------------------------

    def get_record(self, service_name: str) -> DaemonServiceRecord:
        """Return the current runtime record for a service."""
        if service_name not in self._records:
            raise ServiceNotFoundError(f"Service {service_name!r} not registered")
        return self._records[service_name]

    def list_services(self) -> List[str]:
        """Return the sorted names of all registered services."""
        return sorted(self._records.keys())

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize supervisor state (specs + records) to a dictionary."""
        return {
            "version": "1.0.0",
            "specs": {
                name: {
                    "name": spec.name,
                    "metadata": dict(spec.metadata),
                    # We do *not* serialise the daemon instances themselves;
                    # a spec_loader must be provided during deserialisation.
                }
                for name, spec in self._specs.items()
            },
            "records": {
                name: {
                    "name": rec.name,
                    "state": rec.state.value,
                    "daemon_running": rec.daemon_running,
                    "http_running": rec.http_running,
                    "last_event_id": rec.last_event_id,
                    "metadata": dict(rec.metadata),
                }
                for name, rec in self._records.items()
            },
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        ledger: CausalLedger,
        *,
        policy_check: Optional[Callable] = None,
        spec_loader: Optional[Callable[[str], DaemonServiceSpec]] = None,
    ) -> "DaemonBootstrapSupervisor":
        """Reconstruct a supervisor from a serialized dict.

        Because daemon objects cannot be serialised in a portable way, the
        caller *must* supply a `spec_loader` callable that takes a service
        name and returns a fresh `DaemonServiceSpec` with live daemon instances.
        """
        sup = cls(ledger, policy_check=policy_check)
        specs_data = data.get("specs", {})
        records_data = data.get("records", {})

        for name, spec_raw in specs_data.items():
            if spec_loader is not None:
                spec = spec_loader(name)
            else:
                raise DaemonBootstrapError(
                    "spec_loader is required to reconstruct daemon instances"
                )
            sup._specs[name] = spec

        for name, rec_raw in records_data.items():
            state = ServiceState(rec_raw["state"])
            sup._records[name] = DaemonServiceRecord(
                name=name,
                state=state,
                daemon_running=rec_raw.get("daemon_running", False),
                http_running=rec_raw.get("http_running", False),
                last_event_id=rec_raw.get("last_event_id", ""),
                metadata=dict(rec_raw.get("metadata", {})),
            )
        return sup

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_record(self, name: str) -> DaemonServiceRecord:
        if name not in self._records:
            raise ServiceNotFoundError(f"Service {name!r} not registered")
        return self._records[name]

    def _assert_state(self, current: ServiceState, allowed: frozenset[ServiceState]) -> None:
        if current not in allowed:
            allowed_str = ", ".join(s.value for s in sorted(allowed, key=lambda s: s.value))
            raise InvalidServiceStateError(
                f"Service must be in one of [{allowed_str}], current state: {current.value}"
            )

    def _check_policy(
        self,
        action: str,
        service_name: str,
        metadata: dict,
        grant_id: Optional[str],
    ) -> None:
        """Invoke the external policy check if one is configured."""
        if self._policy_check is not None:
            try:
                self._policy_check(action, service_name, metadata, grant_id)
            except CapabilityDeniedError:
                raise
            except Exception as e:
                raise CapabilityDeniedError(
                    f"Policy denied action '{action}' on service '{service_name}': {e}"
                )

    def _transition(self, service_name: str, target: ServiceState) -> None:
        """Transition to a new state, validating and emitting an event."""
        record = self._records[service_name]
        current = record.state
        _validate_transition(current, target)
        self._record_update(
            service_name,
            target,
            daemon_running=record.daemon_running,
            http_running=record.http_running,
            event_id=self._emit_event(
                service_name,
                f"daemon.transition.{current.value}->{target.value}",
                before=current,
                after=target,
            ),
        )

    def _record_update(
        self,
        name: str,
        state: ServiceState,
        *,
        daemon_running: bool,
        http_running: bool,
        event_id: str,
    ) -> None:
        old = self._records[name]
        self._records[name] = DaemonServiceRecord(
            name=name,
            state=state,
            daemon_running=daemon_running,
            http_running=http_running,
            last_event_id=event_id,
            metadata=dict(old.metadata),
        )

    def _emit_event(
        self,
        service_name: str,
        event_type: str,
        before: ServiceState,
        after: ServiceState,
    ) -> str:
        event = self._ledger.append(
            event_type=event_type,
            actor_id="daemon_bootstrap_supervisor",
            intent_id="bootstrap",
            object_ref=f"svc/{service_name}",
            before_state={"state": before.value},
            after_state={"state": after.value},
            authority_ref="self",
            evidence={"service_name": service_name},
        )
        return event.event_id

    def _start_http(self, http_daemon: AIDaemonHTTPServer) -> None:
        """Start the HTTP daemon in a way that does not interfere with tests."""
        http_daemon.start()

    def _stop_http(self, http_daemon: AIDaemonHTTPServer) -> None:
        http_daemon.stop()

    def _stop_daemons_force(self, service_name: str) -> None:
        """Force-stop the daemon and HTTP server without state tracking."""
        spec = self._specs[service_name]
        try:
            if spec.http_daemon is not None:
                spec.http_daemon.stop()
        except Exception:
            pass
        try:
            spec.daemon.stop()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Re-export helpers for tests
# ---------------------------------------------------------------------------

__all__ = [
    "DaemonBootstrapSupervisor",
    "DaemonServiceSpec",
    "DaemonServiceRecord",
    "ServiceState",
    "DaemonBootstrapError",
    "ServiceNotFoundError",
    "InvalidServiceStateError",
    "CapabilityDeniedError",
]
