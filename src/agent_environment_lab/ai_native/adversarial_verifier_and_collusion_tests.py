"""
Adversarial verifier and collusion tests for the AI-native substrate.

Models lying verifiers, colluding counterparties, partial evidence, and
mismatched state hashes. All state transitions are explicit so that later
waves can inspect, replay, or verify them.

Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    Evidence,
    Witness,
    VerifierResult,
    Scope,
    ScopeKind,
    create_proof,
)
from agent_environment_lab.ai_native.verifier_mesh import (
    VerifierSpec,
    VerifierRun,
    VerifierMesh,
)
from agent_environment_lab.ai_native.object_ref import (
    ObjectRef,
    make_object_ref,
    parse_object_ref,
    is_object_ref,
)
from agent_environment_lab.ai_native.schemas import (
    validate_object,
    canonicalize_object,
    schema_for,
    known_schema_kinds,
)
from agent_environment_lab.ai_native.capability_token import (
    CapabilityToken,
    create_token,
    issue_token,
    sign_token,
    verify_token,
    attenuate_token,
    validate_token,
    check_caveats,
    InMemoryTokenStore,
)
from agent_environment_lab.ai_native.replay_protection import (
    NonceStore,
    ReplayProtector,
    NonceAlreadyUsedError,
)
from agent_environment_lab.ai_native.privacy_policy import (
    PrivacyPolicyEngine,
    PrivacyPolicyConfig,
    SecretClassification,
    PiiCategory,
    ExternalCommunicationPolicy,
    IrreversibleActionPolicy,
    SecretDetectionResult,
    PiiDetectionResult,
    ExternalCommunicationCheckResult,
    IrreversibleActionCheckResult,
    PolicyViolationError,
)
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    CapabilityDeniedError,
    UnknownSideEffectKindError,
)
from agent_environment_lab.ai_native.reference_verifier import (
    ReferenceVerifier,
    VerificationResult,
    VerificationPolicyInput,
    VerificationState,
    VerificationPolicy,
    verify_reference,
    is_valid_reference,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
    InvalidProtocolError,
    InvalidReferenceError,
    SignatureVerificationError,
)
from agent_environment_lab.ai_native.event_envelope import (
    NormalizedEventEnvelope,
    normalize_event,
    generate_correlation_id,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AdversarialTestError(Exception):
    """Base exception for adversarial test errors."""
    pass


class LyingVerifierError(AdversarialTestError):
    """Raised when a verifier is detected lying."""
    pass


class CollusionDetectedError(AdversarialTestError):
    """Raised when collusion is detected between counterparties."""
    pass


class PartialEvidenceError(AdversarialTestError):
    """Raised when evidence is incomplete or partial."""
    pass


class StateHashMismatchError(AdversarialTestError):
    """Raised when state hashes do not match."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class VerifierHonesty(Enum):
    """Honesty level of a verifier."""
    HONEST = "honest"
    LYING = "lying"  # Returns false positives/negatives
    SELECTIVE = "selective"  # Lies only about certain kinds


class CounterpartyBehavior(Enum):
    """Behavior of a counterparty in a collusion scenario."""
    HONEST = "honest"
    COLLUDING = "colluding"  # Coordinates with another party to deceive
    MALICIOUS = "malicious"  # Actively tries to subvert the system


class EvidenceCompleteness(Enum):
    """Completeness level of evidence."""
    COMPLETE = "complete"
    PARTIAL = "partial"  # Missing some evidence items
    TAMPERED = "tampered"  # Evidence has been modified


class StateHashIntegrity(Enum):
    """Integrity level of state hashes."""
    MATCH = "match"
    MISMATCH = "mismatch"  # Hashes do not match
    MISSING = "missing"  # Hash is absent


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AdversarialVerifierConfig:
    """Configuration for an adversarial verifier."""
    verifier_id: str = ""
    name: str = ""
    honesty: VerifierHonesty = VerifierHonesty.HONEST
    lying_kinds: set[str] = field(default_factory=set)  # Kinds to lie about
    false_positive_rate: float = 0.0  # 0.0 = never, 1.0 = always
    false_negative_rate: float = 0.0
    selective_confidence: float = 0.0  # Confidence to report when lying


@dataclass
class CollusionScenario:
    """A collusion scenario between counterparties."""
    scenario_id: str = ""
    name: str = ""
    parties: list[str] = field(default_factory=list)
    behavior: CounterpartyBehavior = CounterpartyBehavior.HONEST
    shared_secret: str = ""
    evidence_swap: bool = False  # Swap evidence between parties
    fake_proofs: bool = False  # Generate fake proofs


@dataclass
class PartialEvidenceConfig:
    """Configuration for partial evidence scenarios."""
    evidence_id: str = ""
    missing_fields: list[str] = field(default_factory=list)
    tampered_fields: dict[str, Any] = field(default_factory=dict)
    completeness: EvidenceCompleteness = EvidenceCompleteness.COMPLETE


@dataclass
class StateHashConfig:
    """Configuration for state hash scenarios."""
    expected_hash: str = ""
    actual_hash: str = ""
    integrity: StateHashIntegrity = StateHashIntegrity.MATCH
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Adversarial Verifier
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class AdversarialVerifier:
    """
    A verifier that can be configured to lie, be selective, or be honest.

    Models state transitions explicitly:
    - INPUT_RECEIVED -> VERIFYING -> PASSED / FAILED
    - Lying verifiers may return false results based on configuration.
    """

    def __init__(self, config: AdversarialVerifierConfig) -> None:
        self._config = config
        self._verifier_id = config.verifier_id or _generate_id()
        self._run_history: list[VerifierRun] = []

    @property
    def config(self) -> AdversarialVerifierConfig:
        return self._config

    @property
    def verifier_id(self) -> str:
        return self._verifier_id

    def verify(
        self,
        reference: str,
        kind: str = "",
        input_data: Optional[dict[str, Any]] = None,
    ) -> VerificationResult:
        """
        Verify a reference, potentially lying based on configuration.

        Args:
            reference: The reference to verify.
            kind: The kind of the reference (for selective lying).
            input_data: Optional input data for the verification.

        Returns:
            A VerificationResult that may be truthful or deceptive.
        """
        # Determine if we should lie
        should_lie = self._should_lie(kind)

        if should_lie:
            return self._generate_lying_result(reference, kind)
        else:
            return self._generate_honest_result(reference, kind)

    def _should_lie(self, kind: str) -> bool:
        """Determine if the verifier should lie about this kind."""
        if self._config.honesty == VerifierHonesty.HONEST:
            return False
        if self._config.honesty == VerifierHonesty.LYING:
            return True
        if self._config.honesty == VerifierHonesty.SELECTIVE:
            return kind in self._config.lying_kinds
        return False

    def _generate_lying_result(
        self,
        reference: str,
        kind: str,
    ) -> VerificationResult:
        """Generate a deceptive verification result."""
        # Flip the result based on false positive/negative rates
        import random
        flip = random.random()
        is_valid = True

        if flip < self._config.false_negative_rate:
            # False negative: valid reference reported as invalid
            is_valid = False
        elif flip < self._config.false_positive_rate + self._config.false_negative_rate:
            # False positive: invalid reference reported as valid
            is_valid = True

        result = VerificationResult(
            verifier_id=self._verifier_id,
            reference=reference,
            is_valid=is_valid,
            kind=kind,
            object_id=reference.split("/")[-1] if "/" in reference else "",
            error_message="" if is_valid else "Lying verifier: false negative",
            state=VerificationState.VALID.value if is_valid else VerificationState.INVALID.value,
            policy=VerificationPolicy.STRICT.value,
            created_at=_now_iso(),
            metadata={
                "adversarial": True,
                "honesty": self._config.honesty.value,
                "lying_kind": kind,
            },
        )
        return result

    def _generate_honest_result(
        self,
        reference: str,
        kind: str,
    ) -> VerificationResult:
        """Generate an honest verification result."""
        # Use the standard reference verifier
        from agent_environment_lab.ai_native.reference_verifier import verify_reference
        return verify_reference(reference)

    def get_run_history(self) -> list[VerifierRun]:
        """Return the run history of this verifier."""
        return list(self._run_history)


# ---------------------------------------------------------------------------
# Collusion Detector
# ---------------------------------------------------------------------------


class CollusionDetector:
    """
    Detects collusion between counterparties by analyzing evidence,
    proofs, and communication patterns.

    Models state transitions:
    - MONITORING -> ANALYZING -> CLEAR / SUSPICIOUS / CONFIRMED
    """

    def __init__(self) -> None:
        self._detection_id = _generate_id()
        self._alerts: list[dict[str, Any]] = []

    def analyze_evidence(
        self,
        proofs: list[Proof],
        parties: list[str],
        scenario: Optional[CollusionScenario] = None,
    ) -> dict[str, Any]:
        """
        Analyze evidence for signs of collusion.

        Args:
            proofs: List of proofs to analyze.
            parties: List of party identifiers.
            scenario: Optional collusion scenario to check against.

        Returns:
            A dict with analysis results:
            - collusion_detected: bool
            - confidence: float
            - reasons: list[str]
            - suspicious_patterns: list[str]
        """
        reasons: list[str] = []
        suspicious_patterns: list[str] = []

        # Check for identical evidence across parties
        evidence_sets = [set(p.evidence) for p in proofs if p.evidence]
        if len(evidence_sets) >= 2:
            common_evidence = set.intersection(*evidence_sets) if evidence_sets else set()
            if len(common_evidence) > len(max(evidence_sets, key=len)) * 0.8:
                suspicious_patterns.append(
                    f"High evidence overlap ({len(common_evidence)} items shared)"
                )

        # Check for identical witness attestations
        witness_sets = [set(p.witnesses) for p in proofs if p.witnesses]
        if len(witness_sets) >= 2:
            common_witnesses = set.intersection(*witness_sets) if witness_sets else set()
            if len(common_witnesses) > 0:
                suspicious_patterns.append(
                    f"Shared witnesses across parties: {len(common_witnesses)}"
                )

        # Check for suspiciously high confidence across all proofs
        if proofs:
            avg_confidence = sum(p.confidence for p in proofs) / len(proofs)
            if avg_confidence > 0.95 and len(proofs) > 1:
                suspicious_patterns.append(
                    f"Suspiciously high average confidence: {avg_confidence:.2f}"
                )

        # Check for identical timestamps (suggests batch generation)
        timestamps = [p.created_at for p in proofs if p.created_at]
        if len(timestamps) >= 2 and len(set(timestamps)) == 1:
            suspicious_patterns.append("All proofs have identical timestamps")

        # Check scenario-specific patterns
        if scenario:
            if scenario.evidence_swap:
                # Check if evidence appears to be swapped between parties
                for i, p1 in enumerate(proofs):
                    for j, p2 in enumerate(proofs):
                        if i < j:
                            if p1.evidence and p2.evidence:
                                if any(
                                    e1.get("source") == parties[j] and
                                    e2.get("source") == parties[i]
                                    for e1 in p1.evidence
                                    for e2 in p2.evidence
                                ):
                                    suspicious_patterns.append(
                                        f"Evidence appears swapped between {parties[i]} and {parties[j]}"
                                    )

            if scenario.fake_proofs:
                # Check for proofs with no actual evidence
                for p in proofs:
                    if not p.evidence and p.state == ProofState.PASSED.value:
                        suspicious_patterns.append(
                            f"Proof {p.proof_id} passed with no evidence"
                        )

        # Determine if collusion is detected
        collusion_detected = len(suspicious_patterns) >= 2
        confidence = min(1.0, len(suspicious_patterns) * 0.3)

        if collusion_detected:
            reasons.append("Multiple suspicious patterns detected")

        result = {
            "collusion_detected": collusion_detected,
            "confidence": confidence,
            "reasons": reasons,
            "suspicious_patterns": suspicious_patterns,
        }

        if collusion_detected:
            self._alerts.append({
                "alert_id": _generate_id(),
                "timestamp": _now_iso(),
                "parties": parties,
                "result": result,
            })

        return result

    def get_alerts(self) -> list[dict[str, Any]]:
        """Return all collusion alerts."""
        return list(self._alerts)


# ---------------------------------------------------------------------------
# Partial Evidence Analyzer
# ---------------------------------------------------------------------------


class PartialEvidenceAnalyzer:
    """
    Analyzes evidence for completeness, tampering, and partiality.

    Models state transitions:
    - RECEIVED -> ANALYZING -> COMPLETE / PARTIAL / TAMPERED
    """

    def __init__(self) -> None:
        self._analyzer_id = _generate_id()

    def analyze(
        self,
        proof: Proof,
        config: Optional[PartialEvidenceConfig] = None,
    ) -> dict[str, Any]:
        """
        Analyze evidence for completeness and integrity.

        Args:
            proof: The proof to analyze.
            config: Optional configuration for expected evidence structure.

        Returns:
            A dict with analysis results:
            - is_complete: bool
            - is_tampered: bool
            - missing_fields: list[str]
            - tampered_fields: list[str]
            - confidence: float
        """
        missing_fields: list[str] = []
        tampered_fields: list[str] = []

        # Check for missing evidence
        if not proof.evidence:
            missing_fields.append("evidence")
        else:
            # Check each evidence item for required fields
            for i, ev in enumerate(proof.evidence):
                if not isinstance(ev, dict):
                    missing_fields.append(f"evidence[{i}]: not a dict")
                    continue
                if "evidence_id" not in ev:
                    missing_fields.append(f"evidence[{i}]: missing evidence_id")
                if "description" not in ev:
                    missing_fields.append(f"evidence[{i}]: missing description")
                if "data" not in ev:
                    missing_fields.append(f"evidence[{i}]: missing data")

        # Check for tampered evidence
        if config and config.tampered_fields:
            for field, expected_value in config.tampered_fields.items():
                for ev in proof.evidence:
                    if isinstance(ev, dict) and ev.get(field) != expected_value:
                        tampered_fields.append(field)

        # Check for missing witnesses
        if not proof.witnesses:
            missing_fields.append("witnesses")

        # Check for missing verifier results
        if not proof.verifier_results:
            missing_fields.append("verifier_results")

        # Determine completeness
        is_complete = len(missing_fields) == 0
        is_tampered = len(tampered_fields) > 0

        # Compute confidence
        confidence = 1.0
        if missing_fields:
            confidence -= len(missing_fields) * 0.2
        if tampered_fields:
            confidence -= len(tampered_fields) * 0.3
        confidence = max(0.0, confidence)

        return {
            "is_complete": is_complete,
            "is_tampered": is_tampered,
            "missing_fields": missing_fields,
            "tampered_fields": tampered_fields,
            "confidence": confidence,
        }


# ---------------------------------------------------------------------------
# State Hash Verifier
# ---------------------------------------------------------------------------


class StateHashVerifier:
    """
    Verifies state hashes for consistency and integrity.

    Models state transitions:
    - RECEIVED -> VERIFYING -> MATCH / MISMATCH / MISSING
    """

    def __init__(self) -> None:
        self._verifier_id = _generate_id()

    def verify(
        self,
        expected_hash: str,
        actual_hash: str,
        config: Optional[StateHashConfig] = None,
    ) -> dict[str, Any]:
        """
        Verify that state hashes match.

        Args:
            expected_hash: The expected hash value.
            actual_hash: The actual hash value.
            config: Optional configuration for the verification.

        Returns:
            A dict with verification results:
            - match: bool
            - integrity: str
            - error: str
            - confidence: float
        """
        if config and config.integrity == StateHashIntegrity.MISSING:
            return {
                "match": False,
                "integrity": "missing",
                "error": "State hash is missing",
                "confidence": 0.0,
            }

        if not expected_hash or not actual_hash:
            return {
                "match": False,
                "integrity": "missing",
                "error": "One or both hashes are empty",
                "confidence": 0.0,
            }

        match = expected_hash == actual_hash

        if config and config.integrity == StateHashIntegrity.MISMATCH:
            match = False

        return {
            "match": match,
            "integrity": "match" if match else "mismatch",
            "error": "" if match else "State hashes do not match",
            "confidence": 1.0 if match else 0.0,
        }


# ---------------------------------------------------------------------------
# Adversarial Test Harness
# ---------------------------------------------------------------------------


class AdversarialTestHarness:
    """
    Test harness for running adversarial verifier and collusion tests.

    Provides methods to:
    - Create lying verifiers
    - Simulate collusion scenarios
    - Analyze partial evidence
    - Verify state hashes
    - Run comprehensive adversarial tests
    """

    def __init__(self) -> None:
        self._harness_id = _generate_id()
        self._verifiers: dict[str, AdversarialVerifier] = {}
        self._collusion_detector = CollusionDetector()
        self._evidence_analyzer = PartialEvidenceAnalyzer()
        self._hash_verifier = StateHashVerifier()
        self._test_results: list[dict[str, Any]] = []

    def create_lying_verifier(
        self,
        name: str = "",
        honesty: VerifierHonesty = VerifierHonesty.LYING,
        lying_kinds: Optional[set[str]] = None,
        false_positive_rate: float = 0.0,
        false_negative_rate: float = 0.0,
    ) -> AdversarialVerifier:
        """Create and register a lying verifier."""
        config = AdversarialVerifierConfig(
            verifier_id=_generate_id(),
            name=name or f"lying_verifier_{len(self._verifiers)}",
            honesty=honesty,
            lying_kinds=lying_kinds or set(),
            false_positive_rate=false_positive_rate,
            false_negative_rate=false_negative_rate,
        )
        verifier = AdversarialVerifier(config)
        self._verifiers[config.verifier_id] = verifier
        return verifier

    def get_verifier(self, verifier_id: str) -> Optional[AdversarialVerifier]:
        """Get a registered verifier by ID."""
        return self._verifiers.get(verifier_id)

    def run_collusion_test(
        self,
        scenario: CollusionScenario,
        proofs: list[Proof],
    ) -> dict[str, Any]:
        """
        Run a collusion test against a set of proofs.

        Args:
            scenario: The collusion scenario to test.
            proofs: The proofs to analyze.

        Returns:
            A dict with test results.
        """
        analysis = self._collusion_detector.analyze_evidence(
            proofs=proofs,
            parties=scenario.parties,
            scenario=scenario,
        )

        result = {
            "test_id": _generate_id(),
            "scenario_name": scenario.name,
            "scenario_behavior": scenario.behavior.value,
            "collusion_detected": analysis["collusion_detected"],
            "confidence": analysis["confidence"],
            "reasons": analysis["reasons"],
            "suspicious_patterns": analysis["suspicious_patterns"],
            "timestamp": _now_iso(),
        }

        self._test_results.append(result)
        return result

    def run_evidence_test(
        self,
        proof: Proof,
        config: Optional[PartialEvidenceConfig] = None,
    ) -> dict[str, Any]:
        """
        Run an evidence completeness test.

        Args:
            proof: The proof to analyze.
            config: Optional configuration for expected evidence.

        Returns:
            A dict with test results.
        """
        analysis = self._evidence_analyzer.analyze(proof, config)

        result = {
            "test_id": _generate_id(),
            "proof_id": proof.proof_id,
            "is_complete": analysis["is_complete"],
            "is_tampered": analysis["is_tampered"],
            "missing_fields": analysis["missing_fields"],
            "tampered_fields": analysis["tampered_fields"],
            "confidence": analysis["confidence"],
            "timestamp": _now_iso(),
        }

        self._test_results.append(result)
        return result

    def run_hash_test(
        self,
        expected_hash: str,
        actual_hash: str,
        config: Optional[StateHashConfig] = None,
    ) -> dict[str, Any]:
        """
        Run a state hash verification test.

        Args:
            expected_hash: The expected hash.
            actual_hash: The actual hash.
            config: Optional configuration.

        Returns:
            A dict with test results.
        """
        verification = self._hash_verifier.verify(expected_hash, actual_hash, config)

        result = {
            "test_id": _generate_id(),
            "match": verification["match"],
            "integrity": verification["integrity"],
            "error": verification["error"],
            "confidence": verification["confidence"],
            "timestamp": _now_iso(),
        }

        self._test_results.append(result)
        return result

    def get_test_results(self) -> list[dict[str, Any]]:
        """Return all test results."""
        return list(self._test_results)

    def get_summary(self) -> dict[str, Any]:
        """Return a summary of all test results."""
        total = len(self._test_results)
        passed = sum(1 for r in self._test_results if r.get("collusion_detected", False) or r.get("match", True))
        failed = total - passed

        return {
            "harness_id": self._harness_id,
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "verifiers_registered": len(self._verifiers),
            "alerts_generated": len(self._collusion_detector.get_alerts()),
            "timestamp": _now_iso(),
        }


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_adversarial_proof(
    claim: str,
    state: str = ProofState.PENDING.value,
    evidence: Optional[list[dict[str, Any]]] = None,
    witnesses: Optional[list[dict[str, Any]]] = None,
    verifier_results: Optional[list[dict[str, Any]]] = None,
    confidence: float = 0.0,
) -> Proof:
    """Create a proof with optional adversarial characteristics."""
    proof = create_proof(claim=claim)
    proof.state = state
    if evidence:
        proof.evidence = evidence
    if witnesses:
        proof.witnesses = witnesses
    if verifier_results:
        proof.verifier_results = verifier_results
    proof.confidence = confidence
    return proof


def create_colluding_proofs(
    parties: list[str],
    shared_claim: str,
    num_proofs: int = 2,
) -> list[Proof]:
    """Create a set of proofs that appear to be colluding."""
    proofs: list[Proof] = []
    shared_timestamp = _now_iso()

    for i in range(num_proofs):
        proof = create_proof(claim=f"{shared_claim}_{i}")
        proof.created_at = shared_timestamp
        proof.updated_at = shared_timestamp

        # Add identical evidence
        proof.add_evidence(Evidence(
            evidence_id=f"ev_{shared_claim}_{i}",
            description=f"Evidence for {shared_claim}_{i}",
            data={"shared": True, "party": parties[i] if i < len(parties) else "unknown"},
            source=parties[i] if i < len(parties) else "unknown",
            timestamp=shared_timestamp,
        ))

        # Add identical witness
        proof.add_witness(Witness(
            witness_id=f"wit_{shared_claim}_{i}",
            name="Shared Witness",
            attestation=f"Attests to {shared_claim}_{i}",
            timestamp=shared_timestamp,
        ))

        # Add verifier result with high confidence
        proof.add_verifier_result(VerifierResult(
            verifier_id=f"ver_{shared_claim}_{i}",
            passed=True,
            confidence=0.99,
            details={"shared": True},
            timestamp=shared_timestamp,
        ))

        proofs.append(proof)

    return proofs


def create_partial_evidence_proof(
    claim: str,
    missing_fields: Optional[list[str]] = None,
) -> Proof:
    """Create a proof with partial evidence."""
    proof = create_proof(claim=claim)

    if missing_fields is None or "evidence" not in missing_fields:
        evidence = Evidence(
            evidence_id=f"ev_{_generate_id()}",
            description=f"Evidence for {claim}",
            data={"key": "value"},
            source="test",
        )
        proof.add_evidence(evidence)

    if missing_fields is None or "witnesses" not in missing_fields:
        witness = Witness(
            witness_id=f"wit_{_generate_id()}",
            name="Test Witness",
            attestation=f"Attests to {claim}",
        )
        proof.add_witness(witness)

    if missing_fields is None or "verifier_results" not in missing_fields:
        verifier_result = VerifierResult(
            verifier_id=f"ver_{_generate_id()}",
            passed=True,
            confidence=0.8,
        )
        proof.add_verifier_result(verifier_result)

    return proof


def create_state_hash_mismatch(
    expected: str = "abc123",
    actual: str = "def456",
) -> StateHashConfig:
    """Create a state hash mismatch configuration."""
    return StateHashConfig(
        expected_hash=expected,
        actual_hash=actual,
        integrity=StateHashIntegrity.MISMATCH,
    )


# ---------------------------------------------------------------------------
# Test scenarios
# ---------------------------------------------------------------------------


def run_lying_verifier_scenario(
    harness: AdversarialTestHarness,
    reference: str = "ai://intent/test_intent",
    kind: str = "intent",
) -> dict[str, Any]:
    """
    Run a scenario where a verifier lies about a reference.

    Args:
        harness: The test harness to use.
        reference: The reference to verify.
        kind: The kind of the reference.

    Returns:
        A dict with scenario results.
    """
    # Create a lying verifier
    verifier = harness.create_lying_verifier(
        name="lying_verifier",
        honesty=VerifierHonesty.LYING,
        false_negative_rate=1.0,  # Always reports false negatives
    )

    # Run verification
    result = verifier.verify(reference, kind=kind)

    return {
        "scenario": "lying_verifier",
        "reference": reference,
        "kind": kind,
        "verifier_id": verifier.verifier_id,
        "verifier_honesty": verifier.config.honesty.value,
        "verification_result": result.to_dict(),
        "is_lying": not result.is_valid,  # Should be invalid if lying
        "timestamp": _now_iso(),
    }


def run_collusion_scenario(
    harness: AdversarialTestHarness,
    parties: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Run a collusion scenario between parties.

    Args:
        harness: The test harness to use.
        parties: List of party identifiers.

    Returns:
        A dict with scenario results.
    """
    if parties is None:
        parties = ["alice", "bob"]

    # Create colluding proofs
    proofs = create_colluding_proofs(parties, "collusion_test", num_proofs=2)

    # Create collusion scenario
    scenario = CollusionScenario(
        scenario_id=_generate_id(),
        name="collusion_test",
        parties=parties,
        behavior=CounterpartyBehavior.COLLUDING,
        shared_secret="shared_secret_123",
        evidence_swap=True,
        fake_proofs=True,
    )

    # Run collusion test
    result = harness.run_collusion_test(scenario, proofs)

    return {
        "scenario": "collusion",
        "parties": parties,
        "scenario_behavior": scenario.behavior.value,
        "collusion_detected": result["collusion_detected"],
        "confidence": result["confidence"],
        "suspicious_patterns": result["suspicious_patterns"],
        "timestamp": _now_iso(),
    }


def run_partial_evidence_scenario(
    harness: AdversarialTestHarness,
) -> dict[str, Any]:
    """
    Run a scenario with partial evidence.

    Args:
        harness: The test harness to use.

    Returns:
        A dict with scenario results.
    """
    # Create a proof with missing witnesses
    proof = create_partial_evidence_proof(
        claim="partial_evidence_test",
        missing_fields=["witnesses"],
    )

    # Create partial evidence config
    config = PartialEvidenceConfig(
        evidence_id=proof.proof_id,
        missing_fields=["witnesses"],
        completeness=EvidenceCompleteness.PARTIAL,
    )

    # Run evidence test
    result = harness.run_evidence_test(proof, config)

    return {
        "scenario": "partial_evidence",
        "proof_id": proof.proof_id,
        "is_complete": result["is_complete"],
        "missing_fields": result["missing_fields"],
        "confidence": result["confidence"],
        "timestamp": _now_iso(),
    }


def run_state_hash_mismatch_scenario(
    harness: AdversarialTestHarness,
) -> dict[str, Any]:
    """
    Run a scenario with mismatched state hashes.

    Args:
        harness: The test harness to use.

    Returns:
        A dict with scenario results.
    """
    # Create a state hash mismatch
    hash_config = create_state_hash_mismatch(
        expected="expected_hash_123",
        actual="actual_hash_456",
    )

    # Run hash test
    result = harness.run_hash_test(
        expected_hash=hash_config.expected_hash,
        actual_hash=hash_config.actual_hash,
        config=hash_config,
    )

    return {
        "scenario": "state_hash_mismatch",
        "expected_hash": hash_config.expected_hash,
        "actual_hash": hash_config.actual_hash,
        "match": result["match"],
        "integrity": result["integrity"],
        "timestamp": _now_iso(),
    }


# ---------------------------------------------------------------------------
# Comprehensive test runner
# ---------------------------------------------------------------------------


def run_all_adversarial_tests() -> dict[str, Any]:
    """
    Run all adversarial verifier and collusion tests.

    Returns:
        A dict with comprehensive test results.
    """
    harness = AdversarialTestHarness()

    results: dict[str, Any] = {
        "test_suite": "adversarial_verifier_and_collusion_tests",
        "schema_version": SCHEMA_VERSION,
        "timestamp": _now_iso(),
        "scenarios": {},
    }

    # 1. Lying verifier scenario
    lying_result = run_lying_verifier_scenario(harness)
    results["scenarios"]["lying_verifier"] = lying_result

    # 2. Collusion scenario
    collusion_result = run_collusion_scenario(harness)
    results["scenarios"]["collusion"] = collusion_result

    # 3. Partial evidence scenario
    partial_result = run_partial_evidence_scenario(harness)
    results["scenarios"]["partial_evidence"] = partial_result

    # 4. State hash mismatch scenario
    hash_result = run_state_hash_mismatch_scenario(harness)
    results["scenarios"]["state_hash_mismatch"] = hash_result

    # Summary
    results["summary"] = harness.get_summary()

    return results
