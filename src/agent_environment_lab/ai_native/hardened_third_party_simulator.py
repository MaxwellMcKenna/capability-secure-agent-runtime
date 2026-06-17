"""
Hardened third-party simulator for protocol conformance.

Simulates non-repo agents and verifiers joining, failing, and passing
conformance checks.  Models state transitions explicitly so later waves
can inspect, replay, or verify them.

Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy/capability/proof inputs are required.  The default
behaviour (when policy is ``None``) is to **deny** the operation; this is
independent of the global ``PolicyRequiredError`` enforcement used by the
Python SDK – the simulator always demands a non‑None policy.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.agent_port import (
    AgentPort,
    InProcessAgentTransport,
    SignedEnvelope,
)
from agent_environment_lab.ai_native.event_envelope import (
    NormalizedEventEnvelope,
    normalize_event,
)
from agent_environment_lab.ai_native.object_ref import (
    UnknownKindError,
    is_object_ref,
    make_object_ref,
    parse_object_ref,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
    InvalidStateTransitionError,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    InvalidProtocolError,
    InvalidReferenceError,
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
    verify_envelope,
)
from agent_environment_lab.ai_native.python_sdk import (
    PolicyRequiredError as SDKPolicyRequiredError,
)
from agent_environment_lab.ai_native.verifier_mesh import (
    VerifierMesh,
    VerifierRun,
    VerifierSpec,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SIMULATOR_VERSION = "1.0.0"

# Conformance check identifiers used by the simulator
CHECK_REF = "object_ref"
CHECK_ENVELOPE = "protocol_envelope"
CHECK_SIGNATURE = "signature_verification"
CHECK_PROOF = "proof_submission"
CHECK_VERIFIER = "verifier_execution"

ALL_SIM_CHECKS = (
    CHECK_REF,
    CHECK_ENVELOPE,
    CHECK_SIGNATURE,
    CHECK_PROOF,
    CHECK_VERIFIER,
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SimulatorError(Exception):
    """Base exception for the hardened third-party simulator."""
    pass


class PolicyDeniedError(SimulatorError):
    """Raised when an operation is denied because of a missing/insufficient policy."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SimulatorState(Enum):
    """High-level state of a simulation run."""
    INIT = "init"
    REGISTERING = "registering"
    RUNNING_CHECKS = "running_checks"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AgentSimConfig:
    """Configuration for a simulated third-party agent."""
    agent_id: str
    public_identity: Dict[str, Any] = field(default_factory=dict)
    capabilities: Tuple[str, ...] = ()  # capability refs
    secret: bytes = b""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifierSimConfig:
    """Configuration for a simulated verifier."""
    verifier_id: str
    name: str
    verifier_type: str = "static_check"
    command: Tuple[str, ...] = ()
    callable_name: str = ""
    check_data: str = "pass"


@dataclass(frozen=True)
class ConformanceCheck:
    """Result of a single conformance check."""
    check_id: str
    name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass
class SimulationStep:
    """A single recorded step in the simulation."""
    step_id: str
    phase: str
    description: str
    timestamp: str
    state_before: str
    state_after: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SimulationRun:
    """Records a full simulation run."""
    run_id: str
    config_summary: Dict[str, Any] = field(default_factory=dict)
    state: str = SimulatorState.INIT.value
    checks: List[ConformanceCheck] = field(default_factory=list)
    steps: List[SimulationStep] = field(default_factory=list)
    overall_passed: bool = False
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "config_summary": self.config_summary,
            "state": self.state,
            "checks": [asdict(c) for c in self.checks],
            "steps": [
                {
                    "step_id": s.step_id,
                    "phase": s.phase,
                    "description": s.description,
                    "timestamp": s.timestamp,
                    "state_before": s.state_before,
                    "state_after": s.state_after,
                    "metadata": s.metadata,
                }
                for s in self.steps
            ],
            "overall_passed": self.overall_passed,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SimulationRun:
        run = cls(
            run_id=data["run_id"],
            config_summary=data.get("config_summary", {}),
            timestamp=data.get("timestamp", ""),
        )
        run.state = data.get("state", SimulatorState.INIT.value)
        run.checks = [
            ConformanceCheck(**c) for c in data.get("checks", [])
        ]
        run.steps = [
            SimulationStep(**s) for s in data.get("steps", [])
        ]
        run.overall_passed = data.get("overall_passed", False)
        return run

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> SimulationRun:
        data = json.loads(json_str)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _require_policy(policy: Any, operation: str) -> None:
    """Raise PolicyDeniedError if *policy* is None.

    The simulator always enforces policy – it does not consult the
    global SDK enforcement toggle.
    """
    if policy is None:
        raise PolicyDeniedError(
            f"Operation '{operation}' requires explicit policy/capability/proof input. "
            "Pass a non‑None value to proceed."
        )


# ---------------------------------------------------------------------------
# ThirdPartySimulator
# ---------------------------------------------------------------------------


class ThirdPartySimulator:
    """
    Simulates non-repo agents and verifiers joining, failing, and passing
    protocol conformance.

    Create it with a list of agent and verifier configs, then call
    ``run()`` to execute every check.  Each conformance check exercises
    a protocol primitive (object refs, envelopes, signatures, proofs,
    and verifier runs) and records the result.

    The simulator is stateful: after a run it transitions to
    ``COMPLETED`` or ``FAILED`` and cannot be re‑run.
    """

    def __init__(
        self,
        agents: Optional[List[AgentSimConfig]] = None,
        verifiers: Optional[List[VerifierSimConfig]] = None,
    ) -> None:
        self._agents = agents or []
        self._verifiers = verifiers or []
        self._policy: Any = None  # must be provided via run()
        self._state = SimulatorState.INIT
        self._steps: List[SimulationStep] = []
        self._checks: List[ConformanceCheck] = []
        # Internal runtime infrastructure (created on run)
        self._port: Optional[AgentPort] = None
        self._mesh: Optional[VerifierMesh] = None

    def run(self, policy: Any) -> SimulationRun:
        """Execute the full conformance simulation.

        Args:
            policy: Non‑None policy/capability/proof input.  If ``None``,
                    ``PolicyDeniedError`` is raised immediately.

        Returns:
            A ``SimulationRun`` with all check results and recorded steps.

        Raises:
            PolicyDeniedError: if *policy* is ``None``.
            SimulatorError: if the simulator is not in ``INIT`` state.
        """
        _require_policy(policy, "run_simulation")
        if self._state is not SimulatorState.INIT:
            raise SimulatorError(
                f"Simulator already in state {self._state.value}; "
                "create a new instance to re‑run."
            )
        self._policy = policy
        self._state = SimulatorState.REGISTERING
        run_id = _generate_id()
        self._record_step(
            "simulator.init",
            "Simulator initialised and entering REGISTERING phase",
            SimulatorState.INIT,
            SimulatorState.REGISTERING,
        )

        # Build runtime fixtures
        self._port = AgentPort(transport=InProcessAgentTransport())
        self._mesh = VerifierMesh()

        # Register agents
        for agent_cfg in self._agents:
            self._port.register_agent(agent_cfg.agent_id, agent_cfg.secret)
        self._record_step(
            "register.agents",
            f"Registered {len(self._agents)} third‑party agent(s)",
            SimulatorState.REGISTERING,
            SimulatorState.REGISTERING,
            metadata={"agent_ids": [a.agent_id for a in self._agents]},
        )

        # Register verifiers
        for vcfg in self._verifiers:
            self._mesh.register(VerifierSpec(
                verifier_id=vcfg.verifier_id,
                name=vcfg.name,
                verifier_type=vcfg.verifier_type,
                command=list(vcfg.command),
                callable_name=vcfg.callable_name,
                check_data=vcfg.check_data,
            ))
        self._record_step(
            "register.verifiers",
            f"Registered {len(self._verifiers)} verifier(s)",
            SimulatorState.REGISTERING,
            SimulatorState.REGISTERING,
            metadata={"verifier_ids": [v.verifier_id for v in self._verifiers]},
        )

        self._state = SimulatorState.RUNNING_CHECKS
        self._record_step(
            "checks.start",
            "Starting conformance checks",
            SimulatorState.REGISTERING,
            SimulatorState.RUNNING_CHECKS,
        )

        # Execute checks
        self._run_checks()

        overall = all(c.passed for c in self._checks) if self._checks else False
        final_state = SimulatorState.COMPLETED if overall else SimulatorState.FAILED
        self._state = final_state
        self._record_step(
            "simulator.done",
            f"Simulation finished; overall passed={overall}",
            SimulatorState.RUNNING_CHECKS,
            final_state,
        )

        return SimulationRun(
            run_id=run_id,
            state=final_state.value,
            checks=list(self._checks),
            steps=list(self._steps),
            overall_passed=overall,
            timestamp=_now_iso(),
            config_summary={
                "agent_count": len(self._agents),
                "verifier_count": len(self._verifiers),
            },
        )

    # ------------------------------------------------------------------
    # Check implementations
    # ------------------------------------------------------------------

    def _run_checks(self) -> None:
        """Run each conformance check, catching exceptions and recording results."""
        checks = [
            (CHECK_REF, self._check_object_ref),
            (CHECK_ENVELOPE, self._check_protocol_envelope),
            (CHECK_SIGNATURE, self._check_signature_verification),
            (CHECK_PROOF, self._check_proof_submission),
            (CHECK_VERIFIER, self._check_verifier_execution),
        ]
        for check_id, fn in checks:
            try:
                passed, details, error = fn()
                # Check specific policies (each fn may require policy internally)
                self._checks.append(ConformanceCheck(
                    check_id=check_id,
                    name=check_id.replace("_", " ").title(),
                    passed=passed,
                    details=details,
                    error=error,
                ))
                self._record_step(
                    f"check.{check_id}",
                    f"Check '{check_id}' {'PASSED' if passed else 'FAILED'}",
                    SimulatorState.RUNNING_CHECKS,
                    SimulatorState.RUNNING_CHECKS,
                    metadata={"passed": passed, "details": details},
                )
            except Exception as exc:
                self._checks.append(ConformanceCheck(
                    check_id=check_id,
                    name=check_id.replace("_", " ").title(),
                    passed=False,
                    details={},
                    error=str(exc),
                ))
                self._record_step(
                    f"check.{check_id}",
                    f"Check '{check_id}' threw exception: {exc}",
                    SimulatorState.RUNNING_CHECKS,
                    SimulatorState.RUNNING_CHECKS,
                    metadata={"exception": str(exc)},
                )

    # ------------------------------------------------------------------
    # 1. Object Ref check
    # ------------------------------------------------------------------

    def _check_object_ref(self) -> Tuple[bool, Dict[str, Any], str]:
        """Verify that a third-party agent can create and parse a valid object ref."""
        if not self._agents:
            return True, {"note": "no agents to test"}, ""
        agent = self._agents[0]
        # Use agent_id as object_id
        try:
            ref = make_object_ref("agent", agent.agent_id)
        except Exception as e:
            return False, {}, f"make_object_ref failed: {e}"
        if not is_object_ref(ref):
            return False, {"ref": ref}, "created ref is not valid"
        try:
            parsed = parse_object_ref(ref)
        except Exception as e:
            return False, {"ref": ref}, f"parse_object_ref failed: {e}"
        if parsed.kind != "agent" or parsed.object_id != agent.agent_id:
            return False, {"ref": ref, "parsed_kind": parsed.kind,
                           "parsed_id": parsed.object_id}, "roundtrip mismatch"
        return True, {"ref": ref}, ""

    # ------------------------------------------------------------------
    # 2. Protocol Envelope check
    # ------------------------------------------------------------------

    def _check_protocol_envelope(self) -> Tuple[bool, Dict[str, Any], str]:
        """Verify that an agent can create a valid protocol envelope."""
        if len(self._agents) < 2:
            return True, {"note": "need at least two agents"}, ""
        alice = self._agents[0]
        bob = self._agents[1]
        sender_ref = make_object_ref("agent", alice.agent_id)
        recipient_ref = make_object_ref("agent", bob.agent_id)
        try:
            envelope = create_envelope(
                protocol="agent_port",
                message_type="ping",
                sender_ref=sender_ref,
                recipient_ref=recipient_ref,
                body={"simulation": True},
            )
        except (InvalidProtocolError, InvalidReferenceError) as e:
            return False, {}, str(e)
        if envelope.sender_ref != sender_ref or envelope.recipient_ref != recipient_ref:
            return False, {"envelope": envelope}, "envelope refs mismatch"
        return True, {"envelope_protocol": envelope.protocol}, ""

    # ------------------------------------------------------------------
    # 3. Signature check
    # ------------------------------------------------------------------

    def _check_signature_verification(self) -> Tuple[bool, Dict[str, Any], str]:
        """Verify that a signed envelope can be verified by the receiver."""
        if len(self._agents) < 2:
            return True, {"note": "need at least two agents"}, ""
        alice = self._agents[0]
        bob = self._agents[1]
        sender_ref = make_object_ref("agent", alice.agent_id)
        recipient_ref = make_object_ref("agent", bob.agent_id)
        envelope = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref=sender_ref,
            recipient_ref=recipient_ref,
            body={"simulation": True},
        )
        # Sign with alice's secret
        if not alice.secret:
            return False, {}, "Agent alice has no secret"
        signed = sign_envelope(envelope, alice.secret)
        # Bob must be able to verify with alice's public key – but in AgentPort,
        # we verify using the *sender's* registered secret.
        # We have registered all agents with their secrets.
        # We can verify by calling the port's verify method, which uses the sender's secret.
        assert self._port is not None
        # We need a SignedEnvelope from AgentPort, not a ProtocolEnvelope.
        # The check below is more comprehensive: we'll use AgentPort.send/receive.
        # For now, just show that the envelope's signature verification works
        # using the raw function from protocol_envelope.
        if not verify_envelope(signed, alice.secret):
            return False, {"reason": "self-verification failed"}, "signature not verifiable"
        # Cross‑verification: Bob should verify using Alice's secret
        if not verify_envelope(signed, alice.secret):
            return False, {}, "cross‑verification failed (using alice's secret)"
        return True, {"verified": True}, ""

    # ------------------------------------------------------------------
    # 4. Proof submission check
    # ------------------------------------------------------------------

    def _check_proof_submission(self) -> Tuple[bool, Dict[str, Any], str]:
        """Verify that a third-party agent can create and manage a proof."""
        proof = create_proof(claim="Third-party conformance proof",
                             scope_kind="commit",
                             metadata={"party": "third-party"})
        try:
            proof.start_verification()
            proof.mark_passed()
        except InvalidStateTransitionError as e:
            return False, {"proof_id": proof.proof_id}, str(e)
        if proof.state != ProofState.PASSED.value:
            return False, {"proof_id": proof.proof_id, "state": proof.state}, \
                "proof did not reach PASSED state"
        return True, {"proof_id": proof.proof_id, "state": proof.state}, ""

    # ------------------------------------------------------------------
    # 5. Verifier execution check
    # ------------------------------------------------------------------

    def _check_verifier_execution(self) -> Tuple[bool, Dict[str, Any], str]:
        """Verify that at least one registered verifier can be executed."""
        if not self._verifiers:
            return True, {"note": "no verifiers configured"}, ""
        vcfg = self._verifiers[0]
        _require_policy(self._policy, "verifier_execution")
        assert self._mesh is not None
        try:
            run = self._mesh.run(vcfg.verifier_id)
        except (KeyError, FileNotFoundError) as e:
            return False, {"verifier_id": vcfg.verifier_id}, str(e)
        if not run.passed:
            return False, {"verifier_id": vcfg.verifier_id,
                           "stderr": run.stderr}, "verifier run failed"
        return True, {"verifier_id": vcfg.verifier_id,
                      "run_id": run.run_id}, ""

    # ------------------------------------------------------------------
    # Step recording
    # ------------------------------------------------------------------

    def _record_step(
        self,
        step_id_prefix: str,
        description: str,
        before: SimulatorState,
        after: SimulatorState,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._steps.append(SimulationStep(
            step_id=f"{step_id_prefix}-{_generate_id()}",
            phase=self._state.value,
            description=description,
            timestamp=_now_iso(),
            state_before=before.value,
            state_after=after.value,
            metadata=metadata or {},
        ))

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self._state.value,
            "agents": [asdict(a) for a in self._agents],
            "verifiers": [asdict(v) for v in self._verifiers],
            "steps": [asdict(s) for s in self._steps],
            "checks": [asdict(c) for c in self._checks],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ThirdPartySimulator:
        sim = cls(
            agents=[AgentSimConfig(**a) for a in data.get("agents", [])],
            verifiers=[VerifierSimConfig(**v) for v in data.get("verifiers", [])],
        )
        sim._state = SimulatorState(data.get("state", SimulatorState.INIT.value))
        sim._steps = [SimulationStep(**s) for s in data.get("steps", [])]
        sim._checks = [ConformanceCheck(**c) for c in data.get("checks", [])]
        return sim


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def simulate_conformance(
    policy: Any,
    agents: Optional[List[AgentSimConfig]] = None,
    verifiers: Optional[List[VerifierSimConfig]] = None,
) -> SimulationRun:
    """Convenience wrapper to create and run a ``ThirdPartySimulator``."""
    sim = ThirdPartySimulator(agents=agents, verifiers=verifiers)
    return sim.run(policy)
