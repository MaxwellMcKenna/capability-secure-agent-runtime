"""
Instrument Promotion: promote successful one-off scripts into instruments
only after verifier and regression gates.

Provides PromotionRequest, PromotionResult, PromotionGate, and
InstrumentPromotionPipeline for gated promotion of scripts to instruments.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from .instrument import InstrumentManifest, InstrumentRegistry
from .verifier_mesh import VerifierMesh, VerifierRun
from .causal_ledger import CausalLedger


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PromotionError(Exception):
    """Base exception for promotion pipeline errors."""
    pass


class GateDeniedError(PromotionError):
    """Raised when a promotion gate denies the promotion."""
    def __init__(self, gate_name: str, reason: str) -> None:
        self.gate_name = gate_name
        self.reason = reason
        super().__init__(f"Gate '{gate_name}' denied: {reason}")


class InvalidTransitionError(PromotionError):
    """Raised when an invalid state transition is attempted."""
    pass


# ---------------------------------------------------------------------------
# Enums / Constants
# ---------------------------------------------------------------------------


VALID_PROMOTION_STATES = frozenset({
    "pending",
    "verifier_gate",
    "regression_gate",
    "promoted",
    "denied",
    "failed",
})

_VALID_TRANSITIONS: dict[str, set[str]] = {
    "pending": {"verifier_gate", "denied", "failed"},
    "verifier_gate": {"regression_gate", "denied", "failed"},
    "regression_gate": {"promoted", "denied", "failed"},
    "promoted": set(),
    "denied": set(),
    "failed": set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class PromotionRequest:
    """Request to promote a script to an instrument."""
    script_path: str
    script_content: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    required_capabilities: tuple[str, ...] = ()
    verifier_id: str = ""
    regression_verifier_ids: tuple[str, ...] = ()
    cost_model: str = ""
    risk: str = "low"
    provenance: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PromotionGate:
    """Result of a single promotion gate check."""
    gate_name: str
    passed: bool
    verifier_runs: list[VerifierRun] = field(default_factory=list)
    reason: str = ""


@dataclass
class PromotionResult:
    """Result of a full promotion pipeline run."""
    promotion_id: str
    request: PromotionRequest
    state: str
    instrument_id: str = ""
    gates: list[PromotionGate] = field(default_factory=list)
    error: str = ""
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.promotion_id:
            self.promotion_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


# ---------------------------------------------------------------------------
# InstrumentPromotionPipeline
# ---------------------------------------------------------------------------


class InstrumentPromotionPipeline:
    """
    Gated promotion pipeline for promoting scripts to instruments.

    State machine: pending -> verifier_gate -> regression_gate -> promoted
    At each gate, the pipeline runs verifiers and can deny or fail the promotion.
    """

    def __init__(
        self,
        registry: InstrumentRegistry,
        verifier_mesh: VerifierMesh,
        ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._registry = registry
        self._verifier_mesh = verifier_mesh
        self._ledger = ledger

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _validate_transition(self, current: str, next_state: str) -> None:
        allowed = _VALID_TRANSITIONS.get(current, set())
        if next_state not in allowed:
            raise InvalidTransitionError(
                f"Cannot transition from '{current}' to '{next_state}'"
            )

    def _transition(
        self,
        result: PromotionResult,
        next_state: str,
    ) -> None:
        self._validate_transition(result.state, next_state)
        result.state = next_state
        result.updated_at = _now_iso()

    # ------------------------------------------------------------------
    # Gate checks
    # ------------------------------------------------------------------

    def _run_verifier_gate(
        self,
        request: PromotionRequest,
    ) -> PromotionGate:
        """Run the verifier gate: execute the primary verifier."""
        gate = PromotionGate(gate_name="verifier_gate", passed=False)

        if not request.verifier_id:
            gate.reason = "No verifier_id provided"
            return gate

        try:
            run = self._verifier_mesh.run(request.verifier_id)
            gate.verifier_runs = [run]
            if run.passed:
                gate.passed = True
                gate.reason = "Verifier passed"
            else:
                gate.reason = f"Verifier failed: {run.stderr or 'unknown error'}"
        except Exception as e:
            gate.reason = f"Verifier execution error: {e}"

        return gate

    def _run_regression_gate(
        self,
        request: PromotionRequest,
    ) -> PromotionGate:
        """Run the regression gate: execute all regression verifiers."""
        gate = PromotionGate(gate_name="regression_gate", passed=False)

        if not request.regression_verifier_ids:
            gate.reason = "No regression verifiers provided"
            return gate

        runs: list[VerifierRun] = []
        failures: list[str] = []
        for verifier_id in request.regression_verifier_ids:
            try:
                run = self._verifier_mesh.run(verifier_id)
                runs.append(run)
                if not run.passed:
                    failures.append(
                        f"Verifier '{verifier_id}' failed: {run.stderr or 'unknown error'}"
                    )
            except Exception as e:
                runs.append(
                    VerifierRun(
                        verifier_id=verifier_id,
                        passed=False,
                        stderr=str(e),
                    )
                )
                failures.append(f"Verifier '{verifier_id}' execution error: {e}")

        gate.verifier_runs = runs
        if not failures:
            gate.passed = True
            gate.reason = "All regression verifiers passed"
        else:
            gate.reason = "; ".join(failures)

        return gate

    # ------------------------------------------------------------------
    # Ledger logging
    # ------------------------------------------------------------------

    def _log_to_ledger(
        self,
        result: PromotionResult,
        event_type: str,
        passed: Optional[bool] = None,
    ) -> None:
        if self._ledger is None:
            return
        self._ledger.append(
            event_type=event_type,
            actor_id="instrument_promotion_pipeline",
            intent_id=result.promotion_id,
            object_ref=f"ai://instrument/{result.instrument_id}" if result.instrument_id else "",
            authority_ref="instrument_promotion_pipeline",
            evidence={
                "promotion_id": result.promotion_id,
                "state": result.state,
                "script_path": result.request.script_path,
                "name": result.request.name,
            },
            passed=passed,
            metadata={"promotion_id": result.promotion_id},
        )

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def promote(self, request: PromotionRequest) -> PromotionResult:
        """
        Run the full promotion pipeline.

        Steps:
        1. Validate request
        2. Run verifier gate
        3. Run regression gate
        4. Register instrument if all gates pass
        5. Log to causal ledger if available

        Returns a PromotionResult with the final state and gate results.
        """
        result = PromotionResult(
            request=request,
            state="pending",
        )

        # Validate request
        if not request.script_path:
            result.error = "script_path is required"
            self._transition(result, "failed")
            self._log_to_ledger(result, "promotion_failed", passed=False)
            return result

        if not request.script_content:
            result.error = "script_content is required"
            self._transition(result, "failed")
            self._log_to_ledger(result, "promotion_failed", passed=False)
            return result

        if not request.name:
            result.error = "name is required"
            self._transition(result, "failed")
            self._log_to_ledger(result, "promotion_failed", passed=False)
            return result

        # --- Verifier Gate ---
        self._transition(result, "verifier_gate")
        verifier_gate = self._run_verifier_gate(request)
        result.gates.append(verifier_gate)

        if not verifier_gate.passed:
            self._transition(result, "denied")
            result.error = verifier_gate.reason
            self._log_to_ledger(result, "promotion_denied_verifier", passed=False)
            return result

        # --- Regression Gate ---
        self._transition(result, "regression_gate")
        regression_gate = self._run_regression_gate(request)
        result.gates.append(regression_gate)

        if not regression_gate.passed:
            self._transition(result, "denied")
            result.error = regression_gate.reason
            self._log_to_ledger(result, "promotion_denied_regression", passed=False)
            return result

        # --- Register Instrument ---
        instrument_id = _generate_id()
        manifest = InstrumentManifest(
            instrument_id=instrument_id,
            name=request.name,
            version="0.1.0",
            description=request.description,
            input_schema=request.input_schema,
            output_schema=request.output_schema,
            required_capabilities=request.required_capabilities,
            verifier=request.verifier_id,
            cost_model=request.cost_model,
            risk=request.risk,
            provenance=request.provenance,
        )

        try:
            self._registry.register(manifest)
        except ValueError as e:
            self._transition(result, "failed")
            result.error = f"Registration failed: {e}"
            self._log_to_ledger(result, "promotion_failed_registration", passed=False)
            return result

        result.instrument_id = instrument_id
        self._transition(result, "promoted")
        self._log_to_ledger(result, "promotion_succeeded", passed=True)

        return result

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def result_to_dict(self, result: PromotionResult) -> dict[str, Any]:
        """Serialize a PromotionResult to a JSON-compatible dict."""
        return {
            "promotion_id": result.promotion_id,
            "request": {
                "script_path": result.request.script_path,
                "script_content": result.request.script_content,
                "name": result.request.name,
                "description": result.request.description,
                "input_schema": result.request.input_schema,
                "output_schema": result.request.output_schema,
                "required_capabilities": list(result.request.required_capabilities),
                "verifier_id": result.request.verifier_id,
                "regression_verifier_ids": list(result.request.regression_verifier_ids),
                "cost_model": result.request.cost_model,
                "risk": result.request.risk,
                "provenance": result.request.provenance,
                "metadata": result.request.metadata,
            },
            "state": result.state,
            "instrument_id": result.instrument_id,
            "gates": [
                {
                    "gate_name": g.gate_name,
                    "passed": g.passed,
                    "reason": g.reason,
                    "verifier_runs": [
                        {
                            "run_id": r.run_id,
                            "verifier_id": r.verifier_id,
                            "passed": r.passed,
                            "stdout": r.stdout,
                            "stderr": r.stderr,
                            "returncode": r.returncode,
                        }
                        for r in g.verifier_runs
                    ],
                }
                for g in result.gates
            ],
            "error": result.error,
            "created_at": result.created_at,
            "updated_at": result.updated_at,
        }

    def result_from_dict(self, data: dict[str, Any]) -> PromotionResult:
        """Deserialize a PromotionResult from a dict."""
        req_data = data.get("request", {})
        request = PromotionRequest(
            script_path=req_data.get("script_path", ""),
            script_content=req_data.get("script_content", ""),
            name=req_data.get("name", ""),
            description=req_data.get("description", ""),
            input_schema=req_data.get("input_schema", {}),
            output_schema=req_data.get("output_schema", {}),
            required_capabilities=tuple(req_data.get("required_capabilities", [])),
            verifier_id=req_data.get("verifier_id", ""),
            regression_verifier_ids=tuple(req_data.get("regression_verifier_ids", [])),
            cost_model=req_data.get("cost_model", ""),
            risk=req_data.get("risk", "low"),
            provenance=req_data.get("provenance", ""),
            metadata=req_data.get("metadata", {}),
        )

        gates = []
        for g in data.get("gates", []):
            verifier_runs = [
                VerifierRun(
                    run_id=r.get("run_id", ""),
                    verifier_id=r.get("verifier_id", ""),
                    passed=r.get("passed", False),
                    stdout=r.get("stdout", ""),
                    stderr=r.get("stderr", ""),
                    returncode=r.get("returncode", -1),
                )
                for r in g.get("verifier_runs", [])
            ]
            gates.append(
                PromotionGate(
                    gate_name=g.get("gate_name", ""),
                    passed=g.get("passed", False),
                    verifier_runs=verifier_runs,
                    reason=g.get("reason", ""),
                )
            )

        return PromotionResult(
            promotion_id=data.get("promotion_id", ""),
            request=request,
            state=data.get("state", "pending"),
            instrument_id=data.get("instrument_id", ""),
            gates=gates,
            error=data.get("error", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )
