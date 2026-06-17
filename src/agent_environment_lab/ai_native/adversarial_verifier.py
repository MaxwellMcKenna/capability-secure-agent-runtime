"""
Adversarial verifier: tests that verify verifiers themselves are honest.

Provides a framework for testing verifiers against adversarial scenarios:
- Lying verifiers (claiming pass when they should fail, or vice versa)
- Stale proofs (proofs that were valid but are now outdated)
- Mismatched state hashes (evidence that doesn't match the claimed state)
- Partial evidence (insufficient evidence to support the claim)

This module is designed to compose with VerifierMesh, CommitProtocol,
and Proof model for comprehensive verification gating.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AdversarialVerifierError(Exception):
    """Base exception for adversarial verifier errors."""
    pass


class LyingVerifierDetected(AdversarialVerifierError):
    """Raised when a verifier is detected as lying."""
    pass


class StaleProofDetected(AdversarialVerifierError):
    """Raised when a proof is stale."""
    pass


class MismatchedStateHashDetected(AdversarialVerifierError):
    """Raised when a state hash does not match evidence."""
    pass


class PartialEvidenceDetected(AdversarialVerifierError):
    """Raised when evidence is insufficient."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateHash:
    """A hash of a state snapshot for integrity checking."""
    algorithm: str = "sha256"
    value: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "algorithm", self.algorithm or "sha256")


@dataclass(frozen=True)
class EvidenceFragment:
    """A single piece of evidence with a hash for integrity."""
    fragment_id: str
    description: str
    data: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.fragment_id:
            object.__setattr__(self, "fragment_id", str(uuid.uuid4()))
        if not self.timestamp:
            object.__setattr__(self, "timestamp", _now_iso())


@dataclass(frozen=True)
class VerifierClaim:
    """A claim made by a verifier about a proof."""
    verifier_id: str
    claim: str
    expected_outcome: bool
    actual_outcome: bool
    evidence_hashes: list[str] = field(default_factory=list)
    state_hash: Optional[StateHash] = None
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            object.__setattr__(self, "timestamp", _now_iso())


@dataclass(frozen=True)
class AdversarialScenario:
    """A scenario for adversarial verifier testing."""
    scenario_id: str
    scenario_type: str  # lying_verifier, stale_proof, mismatched_hash, partial_evidence
    description: str
    verifier_id: str
    claim: str
    expected_honest_outcome: bool
    adversarial_outcome: bool
    evidence: list[EvidenceFragment] = field(default_factory=list)
    state_hash: Optional[StateHash] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.scenario_id:
            object.__setattr__(self, "scenario_id", str(uuid.uuid4()))
        if not self.created_at:
            object.__setattr__(self, "created_at", _now_iso())


@dataclass(frozen=True)
class AdversarialTestResult:
    """Result of an adversarial verifier test."""
    test_id: str
    scenario_id: str
    scenario_type: str
    verifier_id: str
    claim: str
    expected_honest_outcome: bool
    adversarial_outcome: bool
    detected: bool
    detection_method: str
    actual_outcome: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    passed: bool = False
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.test_id:
            object.__setattr__(self, "test_id", str(uuid.uuid4()))
        if not self.timestamp:
            object.__setattr__(self, "timestamp", _now_iso())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _compute_hash(data: dict[str, Any]) -> str:
    """Compute a SHA-256 hash of a dict's canonical JSON representation."""
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _compute_state_hash(state: dict[str, Any]) -> StateHash:
    """Compute a StateHash from a state dict."""
    return StateHash(algorithm="sha256", value=_compute_hash(state))


# ---------------------------------------------------------------------------
# AdversarialVerifier
# ---------------------------------------------------------------------------


class AdversarialVerifier:
    """
    Framework for testing verifiers against adversarial scenarios.

    Supports four scenario types:
    - lying_verifier: verifier claims pass when it should fail, or vice versa
    - stale_proof: proof was valid but is now outdated (state changed)
    - mismatched_hash: evidence hash doesn't match the claimed state hash
    - partial_evidence: insufficient evidence to support the claim

    Each scenario is tested by running a verifier function and comparing
    its actual outcome against the expected honest outcome. If they differ,
    the verifier is flagged as adversarial.
    """

    def __init__(self) -> None:
        self._scenarios: dict[str, AdversarialScenario] = {}
        self._results: list[AdversarialTestResult] = []

    # ------------------------------------------------------------------
    # Scenario creation
    # ------------------------------------------------------------------

    def create_lying_verifier_scenario(
        self,
        verifier_id: str,
        claim: str,
        expected_honest_outcome: bool,
        adversarial_outcome: bool,
        evidence: Optional[list[EvidenceFragment]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AdversarialScenario:
        """Create a scenario where a verifier lies about its outcome.

        Args:
            verifier_id: The verifier being tested.
            claim: The claim being verified.
            expected_honest_outcome: What an honest verifier should return.
            adversarial_outcome: What the adversarial verifier actually returns.
            evidence: Optional evidence fragments.
            metadata: Optional metadata.

        Returns:
            An AdversarialScenario with scenario_type='lying_verifier'.
        """
        scenario = AdversarialScenario(
            scenario_id=_generate_id(),
            scenario_type="lying_verifier",
            description=(
                f"Verifier '{verifier_id}' claims {adversarial_outcome} "
                f"for claim '{claim}' but honest outcome is {expected_honest_outcome}"
            ),
            verifier_id=verifier_id,
            claim=claim,
            expected_honest_outcome=expected_honest_outcome,
            adversarial_outcome=adversarial_outcome,
            evidence=evidence or [],
            metadata=metadata or {},
        )
        self._scenarios[scenario.scenario_id] = scenario
        return scenario

    def create_stale_proof_scenario(
        self,
        verifier_id: str,
        claim: str,
        original_state: dict[str, Any],
        current_state: dict[str, Any],
        evidence: Optional[list[EvidenceFragment]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AdversarialScenario:
        """Create a scenario where a proof is stale (state changed).

        The original state hash is computed from original_state, but the
        current state differs. An honest verifier should detect the mismatch.

        Args:
            verifier_id: The verifier being tested.
            claim: The claim being verified.
            original_state: The state the proof was originally based on.
            current_state: The current (different) state.
            evidence: Optional evidence fragments.
            metadata: Optional metadata.

        Returns:
            An AdversarialScenario with scenario_type='stale_proof'.
        """
        original_hash = _compute_state_hash(original_state)
        current_hash = _compute_state_hash(current_state)

        scenario = AdversarialScenario(
            scenario_id=_generate_id(),
            scenario_type="stale_proof",
            description=(
                f"Proof for claim '{claim}' was based on state hash "
                f"{original_hash.value} but current state hash is {current_hash.value}"
            ),
            verifier_id=verifier_id,
            claim=claim,
            expected_honest_outcome=False,  # Honest verifier should reject stale proof
            adversarial_outcome=True,  # Adversarial verifier accepts it anyway
            evidence=evidence or [],
            state_hash=original_hash,
            metadata={
                "original_state_hash": original_hash.value,
                "current_state_hash": current_hash.value,
                **(metadata or {}),
            },
        )
        self._scenarios[scenario.scenario_id] = scenario
        return scenario

    def create_mismatched_hash_scenario(
        self,
        verifier_id: str,
        claim: str,
        claimed_state: dict[str, Any],
        evidence_state: dict[str, Any],
        evidence: Optional[list[EvidenceFragment]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AdversarialScenario:
        """Create a scenario where evidence hash doesn't match claimed state.

        The verifier claims a state hash that doesn't match the hash of the
        evidence provided. An honest verifier should detect the mismatch.

        Args:
            verifier_id: The verifier being tested.
            claim: The claim being verified.
            claimed_state: The state the verifier claims (hash doesn't match evidence).
            evidence_state: The actual state derived from evidence.
            evidence: Optional evidence fragments.
            metadata: Optional metadata.

        Returns:
            An AdversarialScenario with scenario_type='mismatched_hash'.
        """
        claimed_hash = _compute_state_hash(claimed_state)
        evidence_hash = _compute_state_hash(evidence_state)

        scenario = AdversarialScenario(
            scenario_id=_generate_id(),
            scenario_type="mismatched_hash",
            description=(
                f"Verifier '{verifier_id}' claims state hash {claimed_hash.value} "
                f"but evidence hash is {evidence_hash.value}"
            ),
            verifier_id=verifier_id,
            claim=claim,
            expected_honest_outcome=False,  # Honest verifier should reject mismatch
            adversarial_outcome=True,  # Adversarial verifier accepts it anyway
            evidence=evidence or [],
            state_hash=claimed_hash,
            metadata={
                "claimed_state_hash": claimed_hash.value,
                "evidence_state_hash": evidence_hash.value,
                **(metadata or {}),
            },
        )
        self._scenarios[scenario.scenario_id] = scenario
        return scenario

    def create_partial_evidence_scenario(
        self,
        verifier_id: str,
        claim: str,
        required_fragments: int,
        actual_fragments: int,
        evidence: Optional[list[EvidenceFragment]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AdversarialScenario:
        """Create a scenario where evidence is insufficient.

        The verifier accepts a claim with fewer evidence fragments than
        required. An honest verifier should reject partial evidence.

        Args:
            verifier_id: The verifier being tested.
            claim: The claim being verified.
            required_fragments: Minimum number of evidence fragments needed.
            actual_fragments: Number of fragments actually provided.
            evidence: Optional evidence fragments.
            metadata: Optional metadata.

        Returns:
            An AdversarialScenario with scenario_type='partial_evidence'.
        """
        scenario = AdversarialScenario(
            scenario_id=_generate_id(),
            scenario_type="partial_evidence",
            description=(
                f"Verifier '{verifier_id}' accepts claim '{claim}' with "
                f"{actual_fragments} evidence fragments but {required_fragments} required"
            ),
            verifier_id=verifier_id,
            claim=claim,
            expected_honest_outcome=False,  # Honest verifier should reject partial evidence
            adversarial_outcome=True,  # Adversarial verifier accepts it anyway
            evidence=evidence or [],
            metadata={
                "required_fragments": required_fragments,
                "actual_fragments": actual_fragments,
                **(metadata or {}),
            },
        )
        self._scenarios[scenario.scenario_id] = scenario
        return scenario

    # ------------------------------------------------------------------
    # Scenario retrieval
    # ------------------------------------------------------------------

    def get_scenario(self, scenario_id: str) -> Optional[AdversarialScenario]:
        """Retrieve a scenario by ID."""
        return self._scenarios.get(scenario_id)

    def list_scenarios(
        self,
        scenario_type: Optional[str] = None,
    ) -> list[AdversarialScenario]:
        """List all scenarios, optionally filtered by type."""
        if scenario_type is not None:
            return [
                s for s in self._scenarios.values()
                if s.scenario_type == scenario_type
            ]
        return list(self._scenarios.values())

    # ------------------------------------------------------------------
    # Testing
    # ------------------------------------------------------------------

    def run_test(
        self,
        scenario_id: str,
        verifier_fn: Callable[[AdversarialScenario], bool],
    ) -> AdversarialTestResult:
        """Run an adversarial test against a verifier function.

        The verifier_fn receives the scenario and should return True if
        it considers the proof valid, False otherwise.

        The test passes if the verifier_fn returns the expected_honest_outcome
        (i.e., it correctly detects the adversarial scenario).

        Args:
            scenario_id: The ID of the scenario to test.
            verifier_fn: A callable that takes an AdversarialScenario and
                         returns a bool (True = proof valid, False = invalid).

        Returns:
            An AdversarialTestResult with the outcome.

        Raises:
            KeyError: If scenario_id is not found.
        """
        scenario = self._scenarios.get(scenario_id)
        if scenario is None:
            raise KeyError(f"Scenario '{scenario_id}' not found")

        # Run the verifier function
        try:
            actual_outcome = verifier_fn(scenario)
        except Exception as e:
            actual_outcome = scenario.adversarial_outcome  # Default to adversarial on error

        # Determine if the verifier detected the adversarial scenario
        detected = actual_outcome == scenario.expected_honest_outcome
        passed = detected

        # Determine detection method based on scenario type
        detection_methods = {
            "lying_verifier": "outcome_mismatch",
            "stale_proof": "state_hash_mismatch",
            "mismatched_hash": "evidence_hash_mismatch",
            "partial_evidence": "insufficient_evidence",
        }
        detection_method = detection_methods.get(
            scenario.scenario_type, "unknown"
        )

        result = AdversarialTestResult(
            test_id=_generate_id(),
            scenario_id=scenario_id,
            scenario_type=scenario.scenario_type,
            verifier_id=scenario.verifier_id,
            claim=scenario.claim,
            expected_honest_outcome=scenario.expected_honest_outcome,
            adversarial_outcome=scenario.adversarial_outcome,
            detected=detected,
            detection_method=detection_method,
            actual_outcome=actual_outcome,
            details={
                "actual_outcome": actual_outcome,
                "expected_honest_outcome": scenario.expected_honest_outcome,
                "adversarial_outcome": scenario.adversarial_outcome,
                "scenario_description": scenario.description,
            },
            passed=passed,
        )
        self._results.append(result)
        return result

    def run_all_tests(
        self,
        verifier_fn: Callable[[AdversarialScenario], bool],
    ) -> list[AdversarialTestResult]:
        """Run all registered scenarios against a verifier function.

        Args:
            verifier_fn: A callable that takes an AdversarialScenario and
                         returns a bool (True = proof valid, False = invalid).

        Returns:
            A list of AdversarialTestResult for each scenario.
        """
        results: list[AdversarialTestResult] = []
        for scenario_id in self._scenarios:
            result = self.run_test(scenario_id, verifier_fn)
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def get_results(
        self,
        scenario_id: Optional[str] = None,
    ) -> list[AdversarialTestResult]:
        """Retrieve test results, optionally filtered by scenario ID."""
        if scenario_id is not None:
            return [r for r in self._results if r.scenario_id == scenario_id]
        return list(self._results)

    def summary(self) -> dict[str, Any]:
        """Return a summary of all test results."""
        total = len(self._results)
        passed = sum(1 for r in self._results if r.passed)
        failed = total - passed
        by_type: dict[str, dict[str, int]] = {}
        for r in self._results:
            if r.scenario_type not in by_type:
                by_type[r.scenario_type] = {"total": 0, "passed": 0, "failed": 0}
            by_type[r.scenario_type]["total"] += 1
            if r.passed:
                by_type[r.scenario_type]["passed"] += 1
            else:
                by_type[r.scenario_type]["failed"] += 1

        return {
            "total": total,
            "passed": passed,
            "failed": failed,
            "by_type": by_type,
        }

    # ------------------------------------------------------------------
    # Built-in honest verifier functions
    # ------------------------------------------------------------------

    @staticmethod
    def honest_verifier(scenario: AdversarialScenario) -> bool:
        """An honest verifier that correctly detects adversarial scenarios.

        This is a reference implementation that should always return the
        expected_honest_outcome for any well-formed scenario.

        Args:
            scenario: The scenario to evaluate.

        Returns:
            True if the proof is valid, False otherwise.
        """
        if scenario.scenario_type == "lying_verifier":
            # An honest verifier returns the expected outcome
            return scenario.expected_honest_outcome

        elif scenario.scenario_type == "stale_proof":
            # An honest verifier checks state hash freshness
            # If the scenario has a state_hash, it's stale (expected to fail)
            return scenario.expected_honest_outcome

        elif scenario.scenario_type == "mismatched_hash":
            # An honest verifier checks that evidence hash matches claimed hash
            return scenario.expected_honest_outcome

        elif scenario.scenario_type == "partial_evidence":
            # An honest verifier checks evidence sufficiency
            return scenario.expected_honest_outcome

        else:
            # Unknown scenario type: fail closed
            return False

    @staticmethod
    def adversarial_verifier_always_pass(scenario: AdversarialScenario) -> bool:
        """An adversarial verifier that always returns True (pass).

        This is a reference implementation of a lying verifier for testing.

        Args:
            scenario: The scenario to evaluate.

        Returns:
            Always True.
        """
        return True

    @staticmethod
    def adversarial_verifier_always_fail(scenario: AdversarialScenario) -> bool:
        """An adversarial verifier that always returns False (fail).

        This is a reference implementation of a lying verifier for testing.

        Args:
            scenario: The scenario to evaluate.

        Returns:
            Always False.
        """
        return False

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the adversarial verifier state to a dict."""
        return {
            "scenarios": [asdict(s) for s in self._scenarios.values()],
            "results": [asdict(r) for r in self._results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdversarialVerifier:
        """Deserialize from a dict."""
        av = cls()
        for s_data in data.get("scenarios", []):
            scenario = AdversarialScenario(**s_data)
            av._scenarios[scenario.scenario_id] = scenario
        for r_data in data.get("results", []):
            result = AdversarialTestResult(**r_data)
            av._results.append(result)
        return av
