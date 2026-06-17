"""
External Verifier Adapter Kit

Provides a minimal adapter contract and runtime host for third-party verifiers to run and report evidence into the AI-native substrate. Designed for Wave DS-387 (Protocol Standardization And Ecosystem).

Key components:
- ExternalVerifier (ABC): contract that independent verifiers must implement
- VerifierHost: in-process host that registers verifiers, enforces capability‑based access, runs verifications, and captures evidence as Proof records
- VerificationRunRecord: explicit state machine for each verification run (PENDING → RUNNING → COMPLETED / FAILED)
- VerifierResult: the output of a single verification, including structured evidence

All operations that involve side effects, authority checks, or state transitions require an explicit PolicyInput.
"""

from __future__ import annotations

import abc
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from agent_environment_lab.ai_native.proof_model import Proof, ProofState, create_proof
from agent_environment_lab.ai_native.reference_adapter_interface import PolicyInput


# ---------------------------------------------------------------------------
# exceptions
# ---------------------------------------------------------------------------


class ExternalVerifierError(Exception):
    """Base exception for external verifier operations."""


class PolicyRequiredError(ExternalVerifierError):
    """Raised when an operation requires a PolicyInput and none was provided."""


class AuthorizationError(ExternalVerifierError):
    """Raised when policy evaluation denies the operation."""


class VerifierNotRegisteredError(ExternalVerifierError):
    """Raised when a verifier id is not recognised."""


class DuplicateVerifierError(ExternalVerifierError):
    """Raised when attempting to register a verifier that already exists."""


class SerializationError(ExternalVerifierError):
    """Raised when serialisation / deserialisation fails."""


# ---------------------------------------------------------------------------
# state model for individual verification runs
# ---------------------------------------------------------------------------

class VerificationRunState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


_VALID_RUN_TRANSITIONS: Dict[VerificationRunState, Set[VerificationRunState]] = {
    VerificationRunState.PENDING: {VerificationRunState.RUNNING},
    VerificationRunState.RUNNING: {VerificationRunState.COMPLETED, VerificationRunState.FAILED},
    VerificationRunState.COMPLETED: set(),
    VerificationRunState.FAILED: set(),
}


# ---------------------------------------------------------------------------
# data structures
# ---------------------------------------------------------------------------


@dataclass
class ExternalVerifierSpec:
    """Metadata describing a verifier implementation."""
    verifier_id: str
    name: str
    verifier_type: str  # free‑form type tag (e.g. "command", "callable", "static")
    required_capabilities: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verifier_id": self.verifier_id,
            "name": self.name,
            "verifier_type": self.verifier_type,
            "required_capabilities": list(self.required_capabilities),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExternalVerifierSpec:
        return cls(
            verifier_id=data["verifier_id"],
            name=data["name"],
            verifier_type=data["verifier_type"],
            required_capabilities=tuple(data.get("required_capabilities", [])),
            metadata=data.get("metadata", {}),
        )


@dataclass
class VerifierResult:
    """Result of a single verification, including structured evidence.

    The `evidence` list contains dicts that each describe a claim
    (with optional confidence and details).  The VerifierHost automatically
    converts these into full `Proof` records during run processing.
    """
    passed: bool
    output: Dict[str, Any] = field(default_factory=dict)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    error: str = ""
    duration: float = 0.0
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> VerifierResult:
        return cls(**data)


@dataclass
class VerificationRunRecord:
    """Explicit state‑tracked record of a single verification run.

    Intended for inspection, replay, and audit by downstream waves.
    """
    run_id: str
    verifier_id: str
    state: str = VerificationRunState.PENDING.value
    started_at: str = ""
    finished_at: str = ""
    result: Optional[VerifierResult] = None
    proofs: List[Proof] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "run_id": self.run_id,
            "verifier_id": self.verifier_id,
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result.to_dict() if self.result else None,
            "proofs": [p.to_dict() for p in self.proofs],
            "metadata": self.metadata,
        }
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> VerificationRunRecord:
        result_data = data.get("result")
        result = VerifierResult.from_dict(result_data) if result_data else None
        proofs_data = data.get("proofs", [])
        proofs = [Proof.from_dict(p) for p in proofs_data]
        return cls(
            run_id=data["run_id"],
            verifier_id=data["verifier_id"],
            state=data["state"],
            started_at=data.get("started_at", ""),
            finished_at=data.get("finished_at", ""),
            result=result,
            proofs=proofs,
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# abstract external verifier contract
# ---------------------------------------------------------------------------


class ExternalVerifier(abc.ABC):
    """Contract that every independent verifier must implement.

    Implementers provide a specification and a verification function.
    The verifier itself does NOT need to enforce capability policies;
    that is the host's responsibility.
    """

    @abc.abstractmethod
    def get_spec(self) -> ExternalVerifierSpec:
        """Return the immutable specification for this verifier."""
        ...

    @abc.abstractmethod
    def verify(self, input_data: Any, policy: PolicyInput) -> VerifierResult:
        """Execute the verification.

        Args:
            input_data: The data to verify (schema is agreement between caller and verifier).
            policy: The PolicyInput supplied by the caller (may be used for additional
                    verifier‑internal checks but implementation is optional).

        Returns:
            A VerifierResult with passed/failed, output, and structured evidence.
        """
        ...


# ---------------------------------------------------------------------------
# verifier host
# ---------------------------------------------------------------------------


class VerifierHost:
    """In‑process host that manages external verifiers and enforces capability gates.

    External verifier authors should use this host (or an equivalent adapter)
    to register their implementations.  The host implements the register/run/audit
    portions of the VerifierAdapter contract and produces
    :class:`VerificationRunRecord` instances with causal evidence (Proof records).

    Mutating operations must be accompanied by a :class:`PolicyInput` whose
    capabilities cover the verifier's required capabilities.
    """

    def __init__(self) -> None:
        self._verifiers: Dict[str, ExternalVerifier] = {}
        self._specs: Dict[str, ExternalVerifierSpec] = {}
        self._run_history: Dict[str, List[VerificationRunRecord]] = {}

    # ------------------------------------------------------------------
    # registration
    # ------------------------------------------------------------------

    def register_verifier(self, verifier: ExternalVerifier, policy: PolicyInput) -> None:
        """Register an external verifier instance.

        Args:
            verifier: The verifier implementation.
            policy: Authority proof required to perform registration.
                    Must not be None.

        Raises:
            PolicyRequiredError: if *policy* is None.
            DuplicateVerifierError: if a verifier with the same id is already registered.
        """
        if policy is None:
            raise PolicyRequiredError("PolicyInput is required for registration")
        spec = verifier.get_spec()
        vid = spec.verifier_id
        if vid in self._verifiers:
            raise DuplicateVerifierError(f"Verifier '{vid}' already registered")
        self._verifiers[vid] = verifier
        self._specs[vid] = spec
        self._run_history[vid] = []

    def unregister_verifier(self, verifier_id: str, policy: PolicyInput) -> None:
        """Unregister a verifier.

        Args:
            verifier_id: The verifier id.
            policy: Authority proof (must be present).

        Raises:
            PolicyRequiredError: if *policy* is None.
            VerifierNotRegisteredError: if the verifier is not registered.
        """
        if policy is None:
            raise PolicyRequiredError("PolicyInput is required for unregistration")
        if verifier_id not in self._verifiers:
            raise VerifierNotRegisteredError(f"Verifier '{verifier_id}' not registered")
        del self._verifiers[verifier_id]
        del self._specs[verifier_id]
        # keep run history for audit; do not delete

    # ------------------------------------------------------------------
    # query
    # ------------------------------------------------------------------

    def get_spec(self, verifier_id: str) -> ExternalVerifierSpec:
        """Return the spec for a registered verifier (no side effects)."""
        spec = self._specs.get(verifier_id)
        if spec is None:
            raise VerifierNotRegisteredError(f"Verifier '{verifier_id}' not registered")
        return spec

    def list_registered(self) -> List[str]:
        """Return ids of all registered verifiers."""
        return sorted(self._verifiers.keys())

    # ------------------------------------------------------------------
    # execution
    # ------------------------------------------------------------------

    def run_verifier(
        self,
        verifier_id: str,
        input_data: Any,
        policy: PolicyInput,
    ) -> VerificationRunRecord:
        """Execute a registered verifier and return a persisted run record.

        The host:
        1. Validates that the caller's policy covers the verifier's required capabilities.
        2. Creates a :class:`VerificationRunRecord` and transitions it through
           PENDING → RUNNING → (COMPLETED or FAILED).
        3. Calls :meth:`ExternalVerifier.verify`.
        4. Converts each evidence dict from the result into a signed :class:`Proof`
           record and attaches them to the run record.

        Args:
            verifier_id: The id of the registered verifier.
            input_data: Arbitrary data to pass to the verifier.
            policy: Must contain capabilities that cover the verifier's
                    required capabilities.

        Returns:
            A fully populated :class:`VerificationRunRecord`.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy capabilities are insufficient.
            VerifierNotRegisteredError: if the verifier is not registered.
        """
        if policy is None:
            raise PolicyRequiredError("PolicyInput is required to run a verifier")

        spec = self.get_spec(verifier_id)   # raises if missing

        # capability enforcement
        caller_caps = set(policy.capabilities)
        required_caps = set(spec.required_capabilities)
        if not required_caps.issubset(caller_caps):
            missing = sorted(required_caps - caller_caps)
            raise AuthorizationError(
                f"Missing required capabilities: {missing}"
            )

        verifier = self._verifiers[verifier_id]

        # create run record – PENDING
        run_id = str(uuid.uuid4())
        started_at = _now_iso()
        record = VerificationRunRecord(
            run_id=run_id,
            verifier_id=verifier_id,
            state=VerificationRunState.PENDING.value,
            started_at=started_at,
        )

        # transition to RUNNING
        self._transition_run(record, VerificationRunState.RUNNING)

        # execute verifier
        start = time.monotonic()
        try:
            result = verifier.verify(input_data, policy)
        except Exception as exc:
            # treat exceptions as a verification failure
            result = VerifierResult(
                passed=False,
                output={"error": str(exc)},
                evidence=[],
                error=str(exc),
                duration=time.monotonic() - start,
            )

        duration = time.monotonic() - start
        result.duration = duration

        # convert evidence into Proof records
        proofs: List[Proof] = []
        for ev in result.evidence:
            proof = create_proof(
                claim=ev.get("claim", "evidence from verifier run"),
                metadata={
                    "verifier_id": verifier_id,
                    "run_id": run_id,
                    "evidence_details": ev,
                },
            )
            # directly mark PASSED or FAILED based on overall result
            if result.passed:
                proof.start_verification()
                proof.mark_passed()
            else:
                proof.start_verification()
                proof.mark_failed()
            proof.confidence = ev.get("confidence", 1.0 if result.passed else 0.0)
            proofs.append(proof)

        record.result = result
        record.proofs = proofs
        record.finished_at = _now_iso()

        # transition terminal state
        terminal_state = (
            VerificationRunState.COMPLETED if result.passed
            else VerificationRunState.FAILED
        )
        self._transition_run(record, terminal_state)

        # persist in history
        self._run_history[verifier_id].append(record)

        return record

    def _transition_run(
        self, record: VerificationRunRecord, new_state: VerificationRunState
    ) -> None:
        current = VerificationRunState(record.state)
        if new_state not in _VALID_RUN_TRANSITIONS.get(current, set()):
            raise ExternalVerifierError(
                f"Invalid run state transition from {current.value} to {new_state.value}"
            )
        record.state = new_state.value

    # ------------------------------------------------------------------
    # history
    # ------------------------------------------------------------------

    def get_run_history(self, verifier_id: str) -> List[VerificationRunRecord]:
        """Return all run records for a verifier (newest first)."""
        if verifier_id not in self._specs:
            raise VerifierNotRegisteredError(f"Verifier '{verifier_id}' not registered")
        history = self._run_history.get(verifier_id, [])
        return list(reversed(history))

    def get_run(self, verifier_id: str, run_id: str) -> VerificationRunRecord:
        """Return a single run record by id."""
        if verifier_id not in self._specs:
            raise VerifierNotRegisteredError(f"Verifier '{verifier_id}' not registered")
        for record in self._run_history.get(verifier_id, []):
            if record.run_id == run_id:
                return record
        raise KeyError(f"Run '{run_id}' not found for verifier '{verifier_id}'")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
