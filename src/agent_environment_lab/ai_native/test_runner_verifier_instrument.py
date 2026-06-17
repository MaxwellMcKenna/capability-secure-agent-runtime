"""
Test runner verifier instrument: run tests as verifier evidence tied to intent,
capsule, command, hashes, and resource budget.

Provides a narrow module that executes test commands within the substrate,
capturing outcomes as verifiable evidence. Integrates with VerifierMesh,
IntentCellStore, StateCapsuleStore, CausalLedger, ResourceAllocator, and
CommandSandbox. Models explicit state transitions: PENDING -> RUNNING ->
PASSED / FAILED / BLOCKED.

Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec, VerifierRun
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    ResourceAllocation,
    BudgetExhaustedError,
    AllocationNotFoundError,
)
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_RESOURCE_TYPES = frozenset({"test_execution", "cpu_time", "memory", "storage"})
DEFAULT_RESOURCE_TYPE = "test_execution"
DEFAULT_RESOURCE_AMOUNT = 1

VALID_EXECUTION_STATES = frozenset({
    "pending",
    "running",
    "passed",
    "failed",
    "blocked",
    "error",
})

_VALID_EXECUTION_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"running", "blocked"}),
    "running": frozenset({"passed", "failed", "error"}),
    "passed": frozenset(),
    "failed": frozenset(),
    "blocked": frozenset(),
    "error": frozenset(),
}


def _validate_execution_transition(from_state: str, to_state: str) -> None:
    allowed = _VALID_EXECUTION_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        raise ValueError(
            f"Invalid execution state transition from {from_state!r} to {to_state!r}. "
            f"Allowed: {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_id() -> str:
    return str(uuid.uuid4())


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _compute_sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _compute_hash(content: str, algorithm: str = "sha256") -> str:
    if algorithm.lower() not in {"sha256", "sha1", "md5"}:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}")
    h = hashlib.new(algorithm.lower())
    h.update(content.encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class TestExecutionSpec:
    """Specification for a test runner execution."""
    intent_id: str
    command: list[str] = field(default_factory=list)
    capsule_id: str | None = None
    timeout_seconds: float | None = None
    resource_type: str = DEFAULT_RESOURCE_TYPE
    resource_amount: float = DEFAULT_RESOURCE_AMOUNT
    expected_hashes: dict[str, str] | None = None  # e.g., {"stdout": "abc123"}
    metadata: dict[str, Any] = field(default_factory=dict)
    authority_ref: str = ""  # explicit authority reference
    execution_id: str = ""  # auto‑generated if empty

    def __post_init__(self) -> None:
        if not self.intent_id:
            raise ValueError("intent_id must be non‑empty")
        if not self.command:
            raise ValueError("command must be non‑empty")
        if self.resource_type not in VALID_RESOURCE_TYPES:
            raise ValueError(
                f"resource_type must be one of {sorted(VALID_RESOURCE_TYPES)}, got {self.resource_type!r}"
            )
        if self.resource_amount < 0:
            raise ValueError("resource_amount must be >= 0")
        if not self.execution_id:
            self.execution_id = _generate_id()


@dataclass
class TestExecutionResult:
    """Result of a test runner execution."""
    execution_id: str
    intent_id: str
    capsule_id: str | None
    command: list[str]
    passed: bool
    state: str  # passed, failed, blocked, error
    stdout: str = ""
    stderr: str = ""
    returncode: int = -1
    duration_seconds: float = 0.0
    resource_used: float = 0.0
    resource_type: str = ""
    allocation_id: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    started_at: str = ""
    finished_at: str = ""
    ledger_event_id: str = ""

    @property
    def is_blocked(self) -> bool:
        return self.state == "blocked"

    @property
    def is_error(self) -> bool:
        return self.state == "error"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TestExecutionResult:
        return cls(**data)


# ---------------------------------------------------------------------------
# TestRunnerVerifierInstrument
# ---------------------------------------------------------------------------


class TestRunnerVerifierInstrument:
    """
    Run tests as verifier evidence, tied to intent, capsule, command, hashes,
    and resource budget.

    State transitions:
        pending -> running -> passed | failed | error
        pending -> blocked (resource budget exhausted)

    The module integrates with:
    - VerifierMesh: can register a callable verifier to execute a test spec.
    - IntentCellStore: validates intent existence.
    - StateCapsuleStore: validates capsule existence (optional).
    - CausalLedger: logs execution events and evidence.
    - ResourceAllocator: checks and consumes resource budget per intent.
    - CommandSandbox: executes the test command safely.
    """

    def __init__(
        self,
        intent_store: IntentCellStore,
        capsule_store: StateCapsuleStore,
        ledger: CausalLedger,
        allocator: ResourceAllocator,
        sandbox: CommandSandbox,
        verifier_mesh: VerifierMesh | None = None,
    ) -> None:
        self._intent_store = intent_store
        self._capsule_store = capsule_store
        self._ledger = ledger
        self._allocator = allocator
        self._sandbox = sandbox
        self._verifier_mesh = verifier_mesh

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, spec: TestExecutionSpec) -> TestExecutionResult:
        """
        Execute a test command under budget and policy constraints.

        Args:
            spec: fully specified test execution request.

        Returns:
            TestExecutionResult with state, outputs, evidence, and resource use.
        """
        result = TestExecutionResult(
            execution_id=spec.execution_id,
            intent_id=spec.intent_id,
            capsule_id=spec.capsule_id,
            command=list(spec.command),
            passed=False,
            state="pending",
            resource_type=spec.resource_type,
        )

        # Validate intent and optional capsule
        try:
            self._intent_store.require(spec.intent_id)
        except KeyError as e:
            result.state = "error"
            result.error_message = f"Intent not found: {e}"
            self._record_ledger_event(result, spec, passed=False)
            return result
        if spec.capsule_id:
            try:
                self._capsule_store.require(spec.capsule_id)
            except KeyError as e:
                result.state = "error"
                result.error_message = f"Capsule not found: {e}"
                self._record_ledger_event(result, spec, passed=False)
                return result

        # Check resource budget (transition to blocked if necessary)
        usage = self._allocator.get_usage(spec.intent_id, spec.resource_type)
        limit = usage.budget_limit
        current_used = usage.total_used
        if limit > 0 and current_used + spec.resource_amount > limit:
            result.state = "blocked"
            result.error_message = (
                f"Resource budget exhausted for intent {spec.intent_id!r} "
                f"on {spec.resource_type!r}: used {current_used}, limit {limit}, "
                f"requested {spec.resource_amount}"
            )
            self._record_ledger_event(result, spec, passed=False)
            return result

        # Allocate resource
        allocation: Optional[ResourceAllocation] = None
        allocation_id: Optional[str] = None
        if spec.resource_amount > 0:
            try:
                allocation = self._allocator.allocate(
                    intent_id=spec.intent_id,
                    resource_type=spec.resource_type,
                    amount=spec.resource_amount,
                    unit="runs",
                    metadata={"execution_id": spec.execution_id},
                )
                allocation_id = allocation.allocation_id
                result.allocation_id = allocation_id
            except BudgetExhaustedError as e:
                result.state = "blocked"
                result.error_message = str(e)
                self._record_ledger_event(result, spec, passed=False)
                return result
            except Exception as e:
                result.state = "error"
                result.error_message = f"Resource allocation failed: {e}"
                self._record_ledger_event(result, spec, passed=False)
                return result

        # Transition to running
        result.state = "running"
        started = _now_iso()
        result.started_at = started

        # Execute command via sandbox
        sandbox_result: CommandResult
        try:
            sandbox_result = self._sandbox.run(
                argv=spec.command,
                timeout=spec.timeout_seconds,
            )
        except Exception as e:
            sandbox_result = CommandResult(
                returncode=-1,
                stdout="",
                stderr=str(e),
                timed_out=False,
                blocked=False,
                reason=f"sandbox error: {e}",
            )

        finished = _now_iso()
        result.finished_at = finished

        # Capture outputs
        result.stdout = sandbox_result.stdout
        result.stderr = sandbox_result.stderr
        result.returncode = sandbox_result.returncode
        result.duration_seconds = self._compute_duration(started, finished)

        # Determine pass/fail/error
        if sandbox_result.blocked:
            result.state = "blocked"
            result.error_message = sandbox_result.reason
            result.passed = False
        elif sandbox_result.timed_out:
            result.state = "failed"
            result.error_message = "command timed out"
            result.passed = False
        elif sandbox_result.returncode == 0:
            result.state = "passed"
            result.passed = True
        else:
            result.state = "failed"
            result.passed = False
            if not result.error_message:
                result.error_message = f"returncode={sandbox_result.returncode}"

        # Build evidence
        evidence = {
            "intent_id": spec.intent_id,
            "capsule_id": spec.capsule_id,
            "command": spec.command,
            "stdout_sha256": _compute_sha256(result.stdout),
            "stderr_sha256": _compute_sha256(result.stderr),
            "returncode": result.returncode,
            "duration_seconds": result.duration_seconds,
            "resource_type": spec.resource_type,
            "resource_amount": spec.resource_amount,
            "allocation_id": result.allocation_id,
            "timeout_seconds": spec.timeout_seconds,
        }
        # Verify expected hashes if provided
        hash_mismatch = None
        if spec.expected_hashes:
            for stream, expected_hash in spec.expected_hashes.items():
                actual_hash = evidence.get(f"{stream}_sha256", "")
                if actual_hash != expected_hash:
                    hash_mismatch = (
                        f"Hash mismatch for {stream}: "
                        f"expected {expected_hash}, got {actual_hash}"
                    )
                    break
        if hash_mismatch:
            evidence["hash_mismatch"] = hash_mismatch
            # Optionally mark as failed if hash check fails
            if result.state != "blocked":
                result.state = "failed"
                result.passed = False
                if not result.error_message:
                    result.error_message = hash_mismatch

        evidence["metadata"] = spec.metadata
        result.evidence = evidence
        result.resource_used = spec.resource_amount

        # Record in causal ledger
        self._record_ledger_event(result, spec, passed=result.passed)

        # If we allocated a resource, retain it (already committed). No further action.
        return result

    def register_as_verifier(
        self,
        spec: TestExecutionSpec,
        name: str | None = None,
    ) -> str:
        """
        Register a test spec as a callable verifier in the VerifierMesh.

        When the verifier is executed via VerifierMesh.run, the test will be
        re‑run and the outcome returned as verifier evidence.

        Args:
            spec: the test specification to register.
            name: optional human-readable name. Defaults to a generated name.

        Returns:
            verifier_id of the registered VerifierSpec.

        Raises:
            ValueError: if no VerifierMesh was configured.
        """
        if self._verifier_mesh is None:
            raise ValueError("VerifierMesh not configured; cannot register verifier")

        callable_name = f"test_runner_verifier_{spec.execution_id}"
        if callable_name in self._verifier_mesh._callable_registry:
            raise ValueError(f"Callable name {callable_name!r} already registered")

        def _verifier_callable(input_data: str | None = None) -> str:
            # Re-run the test via self.run (ignoring external input)
            result = self.run(spec)
            return json.dumps(
                {
                    "passed": result.passed,
                    "state": result.state,
                    "evidence": result.evidence,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "error_message": result.error_message,
                },
                default=str,
            )

        self._verifier_mesh._callable_registry[callable_name] = _verifier_callable

        verifier_spec = VerifierSpec(
            name=name or spec.execution_id,
            verifier_type="python_callable_name",
            callable_name=callable_name,
        )
        self._verifier_mesh.register(verifier_spec)
        return verifier_spec.verifier_id

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _record_ledger_event(
        self,
        result: TestExecutionResult,
        spec: TestExecutionSpec,
        passed: bool,
    ) -> None:
        """Append a CausalEvent documenting the test execution."""
        event_id = _generate_id()
        try:
            self._ledger.append(
                event_type="test_runner.executed",
                actor_id="test_runner_verifier_instrument",
                intent_id=spec.intent_id,
                object_ref=f"ai://test_runner/{spec.execution_id}",
                authority_ref=spec.authority_ref or "ai://principal/test_runner",
                evidence={
                    "execution_id": result.execution_id,
                    "passed": passed,
                    "state": result.state,
                    "returncode": result.returncode,
                    "duration_seconds": result.duration_seconds,
                    "resource_type": spec.resource_type,
                    "resource_amount": spec.resource_amount,
                    "allocation_id": result.allocation_id,
                    "stdout_sha256": _compute_sha256(result.stdout),
                    "stderr_sha256": _compute_sha256(result.stderr),
                    "metadata": result.evidence.get("metadata", {}),
                },
                passed=passed,
                metadata={"execution_id": result.execution_id},
            )
            result.ledger_event_id = event_id
        except Exception:
            # Ledger failure should not block the result
            pass

    @staticmethod
    def _compute_duration(start_iso: str, end_iso: str) -> float:
        """Compute duration in seconds between two ISO 8601 timestamps."""
        try:
            from datetime import datetime

            fmt = "%Y-%m-%dT%H:%M:%S.%fZ"
            t1 = datetime.strptime(start_iso, fmt)
            t2 = datetime.strptime(end_iso, fmt)
            return (t2 - t1).total_seconds()
        except Exception:
            return 0.0


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def spec_to_dict(spec: TestExecutionSpec) -> dict[str, Any]:
    return asdict(spec)


def spec_from_dict(data: dict[str, Any]) -> TestExecutionSpec:
    return TestExecutionSpec(**data)


def result_to_dict(result: TestExecutionResult) -> dict[str, Any]:
    return asdict(result)


def result_from_dict(data: dict[str, Any]) -> TestExecutionResult:
    return TestExecutionResult(**data)
