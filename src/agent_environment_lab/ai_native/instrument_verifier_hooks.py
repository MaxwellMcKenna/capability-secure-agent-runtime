"""Instrument verifier hooks: preflight, runtime, output, proof, rollback verifiers.

This module enforces synchronous execution of mandatory verifiers at each
stage of an instrument run for instruments classified as *risky*.

State machine::

  PENDING -> PREFLIGHT_RUNNING -> PREFLIGHT_PASSED
              -> RUNTIME_RUNNING -> RUNTIME_PASSED
              -> OUTPUT_RUNNING -> OUTPUT_VERIFIED
              -> PROOF_RUNNING -> PROOF_VERIFIED
  on any failure -> FAILED -> ROLLBACK_RUNNING -> ROLLBACK_DONE

If the instrument is not risky, empty verifier-ids are allowed and the
corresponding stages become no-ops that still progress the state.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierRun

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class InstrumentVerifierError(Exception):
    """Base exception for instrument verifier hooks."""
    pass


class HookNotFoundError(InstrumentVerifierError):
    """A required verifier was not found in the VerifierMesh."""

    def __init__(self, stage: str, verifier_id: str) -> None:
        self.stage = stage
        self.verifier_id = verifier_id
        super().__init__(f"Verifier '{verifier_id}' not found for stage '{stage}'")


class InvalidHookStateError(InstrumentVerifierError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Cannot transition from '{current}' to '{target}'")


class HookFailedError(InstrumentVerifierError):
    """A hook verifier returned a failure."""

    def __init__(self, stage: str, verifier_id: str, details: str = "") -> None:
        self.stage = stage
        self.verifier_id = verifier_id
        super().__init__(
            f"Hook '{stage}' failed on verifier '{verifier_id}'"
            + (f": {details}" if details else "")
        )


class InvalidHookConfigurationError(InstrumentVerifierError):
    """The hook configuration is invalid (e.g., missing required verifiers)."""

    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class HookStage(str, Enum):
    PREFLIGHT = "preflight"
    RUNTIME = "runtime"
    OUTPUT = "output"
    PROOF = "proof"
    ROLLBACK = "rollback"


class HookState(str, Enum):
    PENDING = "pending"
    PREFLIGHT_RUNNING = "preflight_running"
    PREFLIGHT_PASSED = "preflight_passed"
    RUNTIME_RUNNING = "runtime_running"
    RUNTIME_PASSED = "runtime_passed"
    OUTPUT_RUNNING = "output_running"
    OUTPUT_VERIFIED = "output_verified"
    PROOF_RUNNING = "proof_running"
    PROOF_VERIFIED = "proof_verified"
    FAILED = "failed"
    ROLLBACK_RUNNING = "rollback_running"
    ROLLBACK_DONE = "rollback_done"


# Valid state transitions
_VALID_TRANSITIONS: dict[HookState, set[HookState]] = {
    HookState.PENDING: {HookState.PREFLIGHT_RUNNING},
    HookState.PREFLIGHT_RUNNING: {HookState.PREFLIGHT_PASSED, HookState.FAILED},
    HookState.PREFLIGHT_PASSED: {HookState.RUNTIME_RUNNING, HookState.FAILED},
    HookState.RUNTIME_RUNNING: {HookState.RUNTIME_PASSED, HookState.FAILED},
    HookState.RUNTIME_PASSED: {HookState.OUTPUT_RUNNING, HookState.FAILED},
    HookState.OUTPUT_RUNNING: {HookState.OUTPUT_VERIFIED, HookState.FAILED},
    HookState.OUTPUT_VERIFIED: {HookState.PROOF_RUNNING, HookState.FAILED},
    HookState.PROOF_RUNNING: {HookState.PROOF_VERIFIED, HookState.FAILED},
    HookState.PROOF_VERIFIED: {HookState.FAILED},    # normal end; any failure from here goes to FAILED
    HookState.FAILED: {HookState.ROLLBACK_RUNNING},
    HookState.ROLLBACK_RUNNING: {HookState.ROLLBACK_DONE, HookState.FAILED},
    HookState.ROLLBACK_DONE: set(),
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifierHookConfig:
    """Per-instrument configuration mapping stages to verifier IDs.

    If *requires_full_verification* is ``True``, all five verifier IDs
    must be non-empty – this is enforced during `validate()`.
    """

    preflight_verifier_id: str = ""
    runtime_verifier_id: str = ""
    output_verifier_id: str = ""
    proof_verifier_id: str = ""
    rollback_verifier_id: str = ""
    requires_full_verification: bool = False

    def validate(self) -> None:
        """Validate the configuration; raises InvalidHookConfigurationError."""
        if self.requires_full_verification:
            missing: list[str] = []
            for field, label in [
                ("preflight_verifier_id", "preflight"),
                ("runtime_verifier_id", "runtime"),
                ("output_verifier_id", "output"),
                ("proof_verifier_id", "proof"),
                ("rollback_verifier_id", "rollback"),
            ]:
                if not getattr(self, field).strip():
                    missing.append(label)
            if missing:
                raise InvalidHookConfigurationError(
                    f"Full verification required but missing verifier IDs for: {missing}"
                )

    def verifier_for(self, stage: HookStage) -> Optional[str]:
        """Return the verifier ID for the given stage, or None."""
        mapping = {
            HookStage.PREFLIGHT: self.preflight_verifier_id,
            HookStage.RUNTIME: self.runtime_verifier_id,
            HookStage.OUTPUT: self.output_verifier_id,
            HookStage.PROOF: self.proof_verifier_id,
            HookStage.ROLLBACK: self.rollback_verifier_id,
        }
        vid = mapping.get(stage, "")
        return vid if vid else None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VerifierHookConfig":
        """Deserialize from a dict."""
        return cls(
            preflight_verifier_id=data.get("preflight_verifier_id", ""),
            runtime_verifier_id=data.get("runtime_verifier_id", ""),
            output_verifier_id=data.get("output_verifier_id", ""),
            proof_verifier_id=data.get("proof_verifier_id", ""),
            rollback_verifier_id=data.get("rollback_verifier_id", ""),
            requires_full_verification=data.get("requires_full_verification", False),
        )


# ---------------------------------------------------------------------------
# Execution state machine
# ---------------------------------------------------------------------------


@dataclass
class InstrumentHookExecution:
    """Tracks the lifecycle of verifier hooks for one instrument run."""

    run_id: str = field(default_factory=_generate_id)
    instrument_id: str = ""
    config: VerifierHookConfig = field(default_factory=VerifierHookConfig)
    verifier_mesh: Optional[VerifierMesh] = None
    state: HookState = HookState.PENDING
    results: dict[HookStage, VerifierRun] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        self.config.validate()

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, new_state: HookState) -> None:
        allowed = _VALID_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidHookStateError(self.state.value, new_state.value)
        self.state = new_state
        self.updated_at = _now_iso()

    def _run_verifier(self, verifier_id: str, stage: HookStage) -> VerifierRun:
        """Run a verifier via the VerifierMesh.

        Guarantees a minimum latency of 0.01 s and stores the run result.
        Raises HookFailedError if the verifier does not pass.
        """
        if self.verifier_mesh is None:
            raise InstrumentVerifierError("VerifierMesh not bound")

        # Ensure the verifier exists
        try:
            self.verifier_mesh.require(verifier_id)
        except KeyError as e:
            raise HookNotFoundError(stage.value, verifier_id) from e

        time.sleep(0.01)   # minimum observable latency
        run_result = self.verifier_mesh.run(verifier_id)
        self.results[stage] = run_result
        if not run_result.passed:
            raise HookFailedError(
                stage.value,
                verifier_id,
                run_result.stderr or "verifier returned non-zero",
            )
        return run_result

    # ------------------------------------------------------------------
    # Stage execution
    # ------------------------------------------------------------------

    def run_preflight(self) -> None:
        """Execute the preflight hook."""
        vid = self.config.verifier_for(HookStage.PREFLIGHT)
        if vid:
            self._transition(HookState.PREFLIGHT_RUNNING)
            self._run_verifier(vid, HookStage.PREFLIGHT)
        self._transition(HookState.PREFLIGHT_PASSED)

    def run_runtime(self) -> None:
        """Execute the runtime hook."""
        vid = self.config.verifier_for(HookStage.RUNTIME)
        if vid:
            self._transition(HookState.RUNTIME_RUNNING)
            self._run_verifier(vid, HookStage.RUNTIME)
        self._transition(HookState.RUNTIME_PASSED)

    def run_output(self) -> None:
        """Execute the output verification hook."""
        vid = self.config.verifier_for(HookStage.OUTPUT)
        if vid:
            self._transition(HookState.OUTPUT_RUNNING)
            self._run_verifier(vid, HookStage.OUTPUT)
        self._transition(HookState.OUTPUT_VERIFIED)

    def run_proof(self) -> None:
        """Execute the proof verification hook."""
        vid = self.config.verifier_for(HookStage.PROOF)
        if vid:
            self._transition(HookState.PROOF_RUNNING)
            self._run_verifier(vid, HookStage.PROOF)
        self._transition(HookState.PROOF_VERIFIED)

    def run_rollback(self) -> None:
        """Execute the rollback hook (idempotent if already done)."""
        # If rollback already ran successfully, don't run again
        if self.state == HookState.ROLLBACK_DONE:
            return
        vid = self.config.verifier_for(HookStage.ROLLBACK)
        if vid:
            self._transition(HookState.ROLLBACK_RUNNING)
            try:
                self._run_verifier(vid, HookStage.ROLLBACK)
            except (HookFailedError, HookNotFoundError):
                # Even if rollback fails, we record the attempt and mark done
                self._transition(HookState.FAILED)
                raise
        self._transition(HookState.ROLLBACK_DONE)

    def execute_full(self) -> dict[HookStage, VerifierRun]:
        """Run the full lifecycle: preflight -> runtime -> output -> proof.

        On any hook failure, the execution is set to FAILED, rollback is run,
        and the original HookFailedError is re-raised.

        Returns the result dict (stage -> VerifierRun) on success.
        """
        try:
            self.run_preflight()
            self.run_runtime()
            self.run_output()
            self.run_proof()
        except HookFailedError:
            self._transition(HookState.FAILED)
            self.run_rollback()
            raise
        return dict(self.results)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict (excluding the verifier mesh)."""
        return {
            "run_id": self.run_id,
            "instrument_id": self.instrument_id,
            "config": self.config.to_dict(),
            "state": self.state.value,
            "results": {
                k.value: v.to_dict() if hasattr(v, "to_dict") else asdict(v)
                for k, v in self.results.items()
            },
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        verifier_mesh: Optional[VerifierMesh] = None,
    ) -> "InstrumentHookExecution":
        """Deserialize from a dict.

        The caller must provide a *verifier_mesh* instance because it
        cannot be serialized.
        """
        config = VerifierHookConfig.from_dict(data.get("config", {}))
        results: dict[HookStage, VerifierRun] = {}
        for k, v in data.get("results", {}).items():
            stage = HookStage(k)
            results[stage] = VerifierRun(
                run_id=v.get("run_id", ""),
                verifier_id=v.get("verifier_id", ""),
                verifier_type=v.get("verifier_type", ""),
                stdout=v.get("stdout", ""),
                stderr=v.get("stderr", ""),
                returncode=v.get("returncode", -1),
                passed=v.get("passed", False),
                duration=v.get("duration", 0.0),
                started_at=v.get("started_at", ""),
                finished_at=v.get("finished_at", ""),
            )

        exec_obj = cls(
            run_id=data.get("run_id", ""),
            instrument_id=data.get("instrument_id", ""),
            config=config,
            verifier_mesh=verifier_mesh,
            state=HookState(data.get("state", HookState.PENDING.value)),
            results=results,
            created_at=data.get("created_at", _now_iso()),
            updated_at=data.get("updated_at", _now_iso()),
            metadata=data.get("metadata", {}),
        )
        return exec_obj


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------


def create_hook_execution(
    instrument_id: str,
    config: VerifierHookConfig,
    verifier_mesh: VerifierMesh,
    *,
    run_id: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> InstrumentHookExecution:
    """Create a new InstrumentHookExecution, validating the config first."""
    config.validate()
    return InstrumentHookExecution(
        run_id=run_id or _generate_id(),
        instrument_id=instrument_id,
        config=config,
        verifier_mesh=verifier_mesh,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Convenience: determine if an instrument is risky based on its manifest
# ---------------------------------------------------------------------------

def config_for_instrument_manifest(
    manifest: Any,  # expecting InstrumentManifest (avoid circular import)
    *,
    verifier_mesh: Optional[VerifierMesh] = None,
) -> VerifierHookConfig:
    """Infer a VerifierHookConfig from an InstrumentManifest.

    If the manifest's risk field is 'high' or 'critical', we require full
    verification and default verifier IDs are taken from the manifest's
    verifier field (if any). Otherwise we return a config with no hooks.
    """
    risk = getattr(manifest, "risk", "low")
    requires = risk in ("high", "critical")
    config = VerifierHookConfig(requires_full_verification=requires)
    if requires:
        # Use the manifest's verifier as the proof verifier (if present)
        verifier = getattr(manifest, "verifier", "")
        if verifier:
            config = VerifierHookConfig(
                preflight_verifier_id="",
                runtime_verifier_id="",
                output_verifier_id="",
                proof_verifier_id=verifier,
                rollback_verifier_id="",
                requires_full_verification=True,
            )
    return config
