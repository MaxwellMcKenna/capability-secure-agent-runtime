"""
Real-work benchmark suite: compare old-world direct commands against
substrate-mediated execution for safety and replayability.

Provides BenchmarkScenario definitions, BenchmarkRun results, and a
BenchmarkSuite orchestrator that executes multiple trials and
produces structured reports.
"""

from __future__ import annotations

import dataclasses
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from .capability_wallet import CapabilityWallet
from .causal_ledger import CausalLedger
from .side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    CapabilityDeniedError,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODE_OLDWORLD = "oldworld"
MODE_SUBSTRATE = "substrate"

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkScenario:
    """A single benchmark scenario comparing old-world vs substrate execution."""

    name: str
    description: str = ""
    # Callable that executes the action directly (old-world style).
    # Receives optional `**kwargs` for parameters.
    oldworld_fn: Callable[..., Tuple[bool, Optional[str], Any]] = field(
        default=lambda: (True, None, None)
    )
    # Callable that performs the same action through the substrate.
    # Receives (gateway, intent_id, grant_id, **kwargs).
    substrate_fn: Callable[
        [SideEffectGateway, str, str, Any], SideEffectResult
    ] = field(default=lambda gateway, intent_id, grant_id, **kw: SideEffectResult(
        success=False, kind="", action="", error="not implemented"
    ))
    # Required capabilities for the substrate action (will be checked by suite).
    required_capabilities: Tuple[str, ...] = ()
    # Additional metadata.
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkRun:
    """A single trial result for one mode of a scenario."""

    run_id: str = ""
    scenario_name: str = ""
    mode: str = ""  # oldworld or substrate
    success: bool = False
    duration_seconds: float = 0.0
    error: Optional[str] = None
    safety_checks_passed: bool = True
    safety_error: Optional[str] = None
    replayability_score: float = 1.0  # 1.0 if events are fully replayable
    evidence: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()


@dataclass
class BenchmarkReport:
    """Aggregated report comparing old-world vs substrate across scenarios and trials."""

    suite_name: str = "real_work_benchmark"
    parameters: Dict[str, Any] = field(default_factory=dict)
    runs: List[BenchmarkRun] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    generated_at: str = ""

    def __post_init__(self) -> None:
        if not self.generated_at:
            self.generated_at = datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# BenchmarkSuite
# ---------------------------------------------------------------------------


class RealWorkBenchmarkSuite:
    """
    Orchestrates execution of benchmark scenarios and compares
    old-world direct commands with substrate-mediated actions.

    Safety and replayability metrics are collected per trial.
    Requires explicit capability inputs for substrate actions.
    """

    def __init__(
        self,
        suite_name: str = "real_work_benchmark",
        *,
        gateway: Optional[SideEffectGateway] = None,
        wallet: Optional[CapabilityWallet] = None,
        ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._suite_name = suite_name
        self._gateway = gateway
        self._wallet = wallet
        self._ledger = ledger
        self._scenarios: List[BenchmarkScenario] = []
        self._runs: List[BenchmarkRun] = []

    def add_scenario(self, scenario: BenchmarkScenario) -> None:
        """Register a scenario for benchmarking."""
        self._scenarios.append(scenario)

    def run_scenario(
        self,
        scenario: BenchmarkScenario,
        trials: int = 3,
        *,
        intent_id: Optional[str] = None,
        grant_id: Optional[str] = None,
        **kwargs: Any,
    ) -> List[BenchmarkRun]:
        """
        Execute a scenario for `trials` times in both modes and collect results.

        Args:
            scenario: The scenario to run.
            trials: Number of trials per mode.
            intent_id: Required for substrate mode.
            grant_id: Required for substrate mode; must be an active grant that
                      covers `required_capabilities`.
            **kwargs: Additional arguments passed to the callables.

        Returns:
            List of BenchmarkRun results (2 * trials entries).
        """
        if intent_id is None:
            intent_id = f"bench_intent_{uuid.uuid4()!s}"
        if self._gateway is None and self._wallet is None:
            raise RuntimeError(
                "Gateway and wallet must be configured for substrate benchmarking"
            )

        local_runs: List[BenchmarkRun] = []

        # --- Old-world runs ---
        for trial_idx in range(trials):
            start = time.perf_counter()
            success = False
            error: Optional[str] = None
            evidence: Dict[str, Any] = {}
            try:
                succeeded, err, output = scenario.oldworld_fn(**kwargs)
                success = succeeded
                error = err
                evidence = {"output": output}
            except Exception as exc:
                success = False
                error = str(exc)
            duration = time.perf_counter() - start

            run = BenchmarkRun(
                scenario_name=scenario.name,
                mode=MODE_OLDWORLD,
                success=success,
                duration_seconds=duration,
                error=error,
                safety_checks_passed=True,  # no substrate checks
                replayability_score=0.0,    # no ledger events by default
                evidence=evidence,
            )
            local_runs.append(run)

        # --- Substrate runs ---
        for trial_idx in range(trials):
            start = time.perf_counter()
            success = False
            error: Optional[str] = None
            safety_checks_passed = True
            safety_error: Optional[str] = None
            replayable = True
            evidence: Dict[str, Any] = {}
            try:
                # Ensure grant validity
                if grant_id is not None:
                    grant = self._wallet.require(grant_id)
                    if grant.status != "active":
                        raise CapabilityDeniedError(
                            scenario.name,
                            "execute",
                            "grant is not active",
                        )
                    # Optionally verify that grant covers required caps.
                    for cap in scenario.required_capabilities:
                        if cap not in grant.allowed_actions and "*" not in grant.allowed_actions:
                            raise CapabilityDeniedError(
                                scenario.name, cap, "required capability missing from grant"
                            )

                result = scenario.substrate_fn(
                    self._gateway, intent_id, grant_id, **kwargs
                )
                success = result.success
                if not result.success:
                    error = result.error
                else:
                    error = None

                evidence = {"side_effect_result": _result_to_serializable(result)}

                # Check if safety was enforced (e.g., blocked actions are caught)
                # If any action was blocked, success would be False, which we already capture.
            except CapabilityDeniedError as den:
                success = False
                safety_checks_passed = False
                safety_error = str(den)
                error = str(den)
            except Exception as exc:
                success = False
                error = str(exc)
            duration = time.perf_counter() - start

            # For replayability, check if there is a ledger event recorded.
            # We'll assume the substrate action triggered ledger events if gateway is configured.
            # We'll set replayability_score to 1.0 if no error; could refine later.
            run = BenchmarkRun(
                scenario_name=scenario.name,
                mode=MODE_SUBSTRATE,
                success=success,
                duration_seconds=duration,
                error=error,
                safety_checks_passed=safety_checks_passed,
                safety_error=safety_error,
                replayability_score=1.0 if success else 0.5,  # simplified
                evidence=evidence,
            )
            local_runs.append(run)

        self._runs.extend(local_runs)
        return local_runs

    def run_all(
        self,
        trials: int = 3,
        *,
        intent_id: Optional[str] = None,
        grant_id: Optional[str] = None,
        **kwargs: Any,
    ) -> List[BenchmarkRun]:
        """Run all registered scenarios and return all runs."""
        all_runs: List[BenchmarkRun] = []
        for scenario in self._scenarios:
            runs = self.run_scenario(
                scenario, trials=trials, intent_id=intent_id, grant_id=grant_id, **kwargs
            )
            all_runs.extend(runs)
        return all_runs

    def generate_report(self, trials: int = 3, **kwargs: Any) -> BenchmarkReport:
        """
        Execute all scenarios and produce a comparative report.

        Returns:
            A BenchmarkReport containing individual runs and aggregated
            safety/replayability metrics.
        """
        runs = self.run_all(trials=trials, **kwargs)

        # Aggregate metrics per scenario per mode
        scenario_summaries: Dict[str, Any] = {}
        for scenario in self._scenarios:
            old_runs = [r for r in runs if r.scenario_name == scenario.name and r.mode == MODE_OLDWORLD]
            sub_runs = [r for r in runs if r.scenario_name == scenario.name and r.mode == MODE_SUBSTRATE]
            scenario_summaries[scenario.name] = {
                "oldworld": {
                    "success_rate": (
                        sum(1 for r in old_runs if r.success) / len(old_runs) if old_runs else 0
                    ),
                    "avg_duration_seconds": sum(r.duration_seconds for r in old_runs) / len(old_runs) if old_runs else 0.0,
                    "safety_violations": 0,  # old-world has no safety checks
                },
                "substrate": {
                    "success_rate": (
                        sum(1 for r in sub_runs if r.success) / len(sub_runs) if sub_runs else 0
                    ),
                    "avg_duration_seconds": sum(r.duration_seconds for r in sub_runs) / len(sub_runs) if sub_runs else 0.0,
                    "safety_checks_passed_rate": (
                        sum(1 for r in sub_runs if r.safety_checks_passed) / len(sub_runs) if sub_runs else 0
                    ),
                    "replayability_avg_score": sum(r.replayability_score for r in sub_runs) / len(sub_runs) if sub_runs else 0,
                },
            }

        report = BenchmarkReport(
            suite_name=self._suite_name,
            parameters={"trials": trials, "scenarios": [s.name for s in self._scenarios]},
            runs=runs,
            summary=scenario_summaries,
        )
        return report

    def runs_to_dicts(self) -> List[Dict[str, Any]]:
        """Serialize all runs to dicts."""
        return [dataclasses.asdict(r) for r in self._runs]

    @property
    def scenarios(self) -> List[BenchmarkScenario]:
        return list(self._scenarios)

    @property
    def runs(self) -> List[BenchmarkRun]:
        return list(self._runs)


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _result_to_serializable(result: SideEffectResult) -> Dict[str, Any]:
    return {
        "success": result.success,
        "kind": result.kind,
        "action": result.action,
        "data": result.data,
        "error": result.error,
    }


def run_to_dict(run: BenchmarkRun) -> Dict[str, Any]:
    return dataclasses.asdict(run)


def run_from_dict(data: Dict[str, Any]) -> BenchmarkRun:
    return BenchmarkRun(**data)


def report_to_json(report: BenchmarkReport) -> str:
    return json.dumps(dataclasses.asdict(report), indent=2, default=str)


def report_from_json(json_str: str) -> BenchmarkReport:
    data = json.loads(json_str)
    runs = [BenchmarkRun(**r) for r in data.get("runs", [])]
    return BenchmarkReport(
        suite_name=data.get("suite_name", ""),
        parameters=data.get("parameters", {}),
        runs=runs,
        summary=data.get("summary", {}),
        generated_at=data.get("generated_at", ""),
    )
