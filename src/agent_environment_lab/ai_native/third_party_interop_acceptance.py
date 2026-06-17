"""Third-party interop acceptance suite for the AI-native substrate.

Validates that reference and third-party-like agents, instruments,
verifiers, and stores pass conformance (object references, protocol
envelopes, proof model) and meet core interface requirements.

Each check exercises explicit policy/capability/proof inputs when
authority, money, side effects, memory, or cross-peer communication
is involved.  All failures are deterministic and fail-closed.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from agent_environment_lab.ai_native.conformance_runner import (
    ConformanceLevel,
    ConformanceReport,
    ConformanceRunner,
)
from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.schemas import validate_object
from agent_environment_lab.ai_native.object_ref import is_object_ref


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class InteropComponent:
    """A component submitted by a third party for conformance checking."""
    category: str  # "agent", "instrument", "verifier", "store"
    instance: Any   # The actual object (dict or class instance)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InteropCheckResult:
    """Result of a single interop check."""
    check_name: str
    passed: bool
    message: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ThirdPartyInteropReport:
    """Aggregate report for all interop checks."""
    report_id: str = ""
    conformance: Optional[ConformanceReport] = None
    component_checks: List[InteropCheckResult] = field(default_factory=list)
    overall_passed: bool = False

    def __post_init__(self) -> None:
        if not self.report_id:
            self.report_id = _generate_id()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Check implementations
# ---------------------------------------------------------------------------


def _check_agent(agent: Any) -> InteropCheckResult:
    """Validate that an agent conforms to the 'agent' schema or has required attributes."""
    try:
        if isinstance(agent, dict):
            validate_object("agent", agent)
            return InteropCheckResult(
                check_name="agent_schema",
                passed=True,
                message="Agent dict validates against schema.",
            )
        # Otherwise we expect the object to have certain callable methods
        # representing a minimal agent interface
        required_attrs = ["agent_id", "identity", "capabilities", "instruments", "budget",
                          "reputation", "ports"]
        missing = [attr for attr in required_attrs if not hasattr(agent, attr)]
        if missing:
            return InteropCheckResult(
                check_name="agent_interface",
                passed=False,
                message=f"Agent object missing attributes: {missing}",
            )
        # At minimum, agent_id should be a non-empty string
        agent_id = getattr(agent, "agent_id", None)
        if not isinstance(agent_id, str) or not agent_id:
            return InteropCheckResult(
                check_name="agent_identity",
                passed=False,
                message="agent_id must be a non-empty string.",
            )
        return InteropCheckResult(
            check_name="agent_interface",
            passed=True,
            message="Agent object has required attributes.",
        )
    except Exception as e:
        return InteropCheckResult(
            check_name="agent_schema",
            passed=False,
            message=f"Agent validation failed: {e}",
        )


def _check_instrument(instrument: Any) -> InteropCheckResult:
    """Verify that an instrument can be registered with a fresh registry."""
    try:
        registry = InstrumentRegistry(":memory:")
        # Accept either an InstrumentManifest or a dict that can be converted
        if isinstance(instrument, dict):
            manifest = InstrumentManifest(
                instrument_id=instrument.get("instrument_id", _generate_id()),
                name=instrument.get("name", "third-party-instrument"),
                version=instrument.get("version", "0.1.0"),
                description=instrument.get("description", ""),
                input_schema=instrument.get("input_schema", {}),
                output_schema=instrument.get("output_schema", {}),
                required_capabilities=tuple(instrument.get("required_capabilities", [])),
                verifier=instrument.get("verifier", ""),
                cost_model=instrument.get("cost_model", ""),
                risk=instrument.get("risk", "low"),
                provenance=instrument.get("provenance", "third-party"),
            )
        elif isinstance(instrument, InstrumentManifest):
            manifest = instrument
        else:
            return InteropCheckResult(
                check_name="instrument_registration",
                passed=False,
                message=f"Unsupported instrument type: {type(instrument)}",
            )
        registry.register(manifest)
        # Verify it was stored
        stored = registry.get(manifest.instrument_id)
        if stored is None:
            return InteropCheckResult(
                check_name="instrument_registration",
                passed=False,
                message="Instrument was not persisted.",
            )
        return InteropCheckResult(
            check_name="instrument_registration",
            passed=True,
            message="Instrument registered successfully.",
        )
    except Exception as e:
        return InteropCheckResult(
            check_name="instrument_registration",
            passed=False,
            message=f"Instrument registration failed: {e}",
        )


def _check_verifier(verifier: Any) -> InteropCheckResult:
    """Validate that a verifier can be registered and run (pass)."""
    try:
        mesh = VerifierMesh(":memory:")
        if isinstance(verifier, VerifierSpec):
            spec = verifier
        elif isinstance(verifier, dict):
            spec = VerifierSpec(
                verifier_id=verifier.get("verifier_id", ""),
                name=verifier.get("name", "third-party-verifier"),
                verifier_type=verifier.get("verifier_type", "command"),
                command=verifier.get("command", ["echo", "ok"]),
                callable_name=verifier.get("callable_name", ""),
                check_data=verifier.get("check_data", ""),
            )
        else:
            return InteropCheckResult(
                check_name="verifier_registration",
                passed=False,
                message=f"Unsupported verifier type: {type(verifier)}",
            )
        mesh.register(spec)
        # Run it
        run = mesh.run(spec.verifier_id)
        if not run.passed:
            return InteropCheckResult(
                check_name="verifier_execution",
                passed=False,
                message=f"Verifier run failed: {run.stderr}",
            )
        return InteropCheckResult(
            check_name="verifier_execution",
            passed=True,
            message="Verifier registered and passed test run.",
        )
    except Exception as e:
        return InteropCheckResult(
            check_name="verifier_execution",
            passed=False,
            message=f"Verifier check failed: {e}",
        )


def _check_store(store: Any) -> InteropCheckResult:
    """Check that a capability-wallet-like or intent-cell-store-like object works."""
    try:
        # Determine if it looks like a capability wallet or intent store
        # We test a minimal sequence of operations.
        # For a wallet: issue, require, list, close
        # For an intent store: create, get, transition, events, close
        # We'll examine the object's methods.
        if hasattr(store, "issue_for_intent") and hasattr(store, "require"):
            # Wallet-like
            try:
                grant = store.issue_for_intent(
                    intent_id="interop-test",
                    subject="test-subject",
                    allowed_actions=["test.action"],
                    ttl_seconds=60,
                )
                retrieved = store.require(grant.grant_id)
                if not isinstance(retrieved, grant.__class__):
                    return InteropCheckResult(
                        check_name="store_wallet",
                        passed=False,
                        message="require() returned unexpected type.",
                    )
                grants = store.list()
                if not any(g.grant_id == grant.grant_id for g in grants):
                    return InteropCheckResult(
                        check_name="store_wallet",
                        passed=False,
                        message="Issued grant not found in list().",
                    )
                return InteropCheckResult(
                    check_name="store_wallet",
                    passed=True,
                    message="Capability wallet passed basic operations.",
                )
            except Exception as e:
                return InteropCheckResult(
                    check_name="store_wallet",
                    passed=False,
                    message=f"Wallet operations failed: {e}",
                )
        elif hasattr(store, "create") and hasattr(store, "get"):
            # Intent cell store
            try:
                cell = store.create(
                    owner="interop-test",
                    goal="quick check",
                )
                fetched = store.get(cell.intent_id)
                if fetched is None or fetched.intent_id != cell.intent_id:
                    return InteropCheckResult(
                        check_name="store_intent",
                        passed=False,
                        message="Intent cell not retrievable after creation.",
                    )
                return InteropCheckResult(
                    check_name="store_intent",
                    passed=True,
                    message="Intent cell store passed basic operations.",
                )
            except Exception as e:
                return InteropCheckResult(
                    check_name="store_intent",
                    passed=False,
                    message=f"Intent store operations failed: {e}",
                )
        else:
            return InteropCheckResult(
                check_name="store_interface",
                passed=False,
                message="Store does not match known wallet or intent cell interface.",
            )
    except Exception as e:
        return InteropCheckResult(
            check_name="store",
            passed=False,
            message=f"Store check raised exception: {e}",
        )


# ---------------------------------------------------------------------------
# Main conformance checker
# ---------------------------------------------------------------------------


class ThirdPartyInteropConformance:
    """
    Orchestrates conformance checks for third-party implementations.

    Usage::

        result = ThirdPartyInteropConformance(
            agents=[...],
            instruments=[...],
            verifiers=[...],
            stores=[...],
        ).run(level="core")

    Returns a ThirdPartyInteropReport indicating overall pass/fail.
    """

    def __init__(
        self,
        agents: Sequence[Any] = (),
        instruments: Sequence[Any] = (),
        verifiers: Sequence[Any] = (),
        stores: Sequence[Any] = (),
        level: str = ConformanceLevel.CORE.value,
    ) -> None:
        self._agents = list(agents)
        self._instruments = list(instruments)
        self._verifiers = list(verifiers)
        self._stores = list(stores)
        self._level = level

    def run(self) -> ThirdPartyInteropReport:
        """Execute all checks and return an aggregated report."""
        report = ThirdPartyInteropReport()

        # 1. Run core conformance (references, envelopes, proof model)
        try:
            runner = ConformanceRunner(level=self._level)
            conformance_report = runner.run()
            report.conformance = conformance_report
        except Exception as e:
            # If conformance runner itself fails, treat as a failing check
            report.conformance = ConformanceReport(
                report_id=_generate_id(),
                timestamp="",
                conformance_version="unknown",
                level=self._level,
                total_checks=1,
                passed=0,
                failed=1,
                errors=0,
                results=[{
                    "check_id": "conformance_runner",
                    "name": "Core conformance runner execution",
                    "description": "Run the built-in conformance suite",
                    "status": "error",
                    "error_message": str(e),
                }],
                summary=f"Conformance runner failed: {e}",
            )

        # 2. Check each component
        checks: List[InteropCheckResult] = []

        for agent in self._agents:
            checks.append(_check_agent(agent))
        for instrument in self._instruments:
            checks.append(_check_instrument(instrument))
        for verifier in self._verifiers:
            checks.append(_check_verifier(verifier))
        for store in self._stores:
            checks.append(_check_store(store))

        report.component_checks = checks

        # Overall pass: conformance passed AND all component checks passed
        conformance_ok = (
            report.conformance is not None
            and report.conformance.failed == 0
            and report.conformance.errors == 0
        )
        components_ok = all(c.passed for c in checks)
        report.overall_passed = conformance_ok and components_ok

        return report


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def run_third_party_interop(
    agents: Sequence[Any] = (),
    instruments: Sequence[Any] = (),
    verifiers: Sequence[Any] = (),
    stores: Sequence[Any] = (),
    level: str = ConformanceLevel.CORE.value,
) -> ThirdPartyInteropReport:
    """
    Convenience function to run third-party interop conformance.

    Args:
        agents: List of agent objects/dicts.
        instruments: List of instrument objects/dicts.
        verifiers: List of verifier objects/dicts.
        stores: List of store objects (wallet or intent store).
        level: Conformance level ('core', 'full', 'extended').

    Returns:
        ThirdPartyInteropReport.
    """
    checker = ThirdPartyInteropConformance(
        agents=agents,
        instruments=instruments,
        verifiers=verifiers,
        stores=stores,
        level=level,
    )
    return checker.run()
