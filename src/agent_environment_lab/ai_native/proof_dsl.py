"""
Proof DSL: a small description language for claims, evidence, verifiers,
inputs, outputs, hashes, and acceptance rules.

This module provides a declarative proof specification that can be executed
against a VerifierMesh and other substrate services to produce a Proof object
with explicit state transitions.

Where authority, side effects, memory, or cross-peer communication appear,
explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional, List, Dict

from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    Evidence,
    VerifierResult,
    create_proof,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec as MeshVerifierSpec
from agent_environment_lab.ai_native.object_ref import (
    is_object_ref,
    normalize_object_ref,
    parse_object_ref,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProofDSLError(Exception):
    """Base exception for Proof DSL errors."""
    pass


class InvalidSpecError(ProofDSLError):
    """Raised when a proof spec is invalid."""
    pass


class PolicyRequiredError(ProofDSLError):
    """Raised when required policy/capability inputs are missing."""
    pass


class EvidenceError(ProofDSLError):
    """Raised when evidence collection fails."""
    pass


class VerifierExecutionError(ProofDSLError):
    """Raised when a verifier execution fails unexpectedly."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ProofExecutionState(Enum):
    """Explicit states for proof execution."""
    SPEC_LOADED = "spec_loaded"
    VALIDATING_INPUTS = "validating_inputs"
    COLLECTING_EVIDENCE = "collecting_evidence"
    RUNNING_VERIFIERS = "running_verifiers"
    EVALUATING_RULES = "evaluating_rules"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Dataclasses for Proof Spec
# ---------------------------------------------------------------------------


@dataclass
class ClaimSpec:
    """A claim statement in the proof DSL."""
    claim: str = ""
    confidence: float = 1.0


@dataclass
class VerifierRef:
    """Reference to a verifier, either by ID or inline definition."""
    verifier_id: Optional[str] = None
    inline_spec: Optional[Dict[str, Any]] = None  # e.g. {"type": "command", "command": [...]}

    def resolve_verifier_id(self) -> str:
        """Return the verifier ID, generating a temporary one for inline specs."""
        if self.verifier_id:
            return self.verifier_id
        if self.inline_spec:
            # Generate a pseudo-ID for inline spec (not persisted)
            payload = json.dumps(self.inline_spec, sort_keys=True)
            return "inline_" + hashlib.sha256(payload.encode()).hexdigest()[:16]
        raise ProofDSLError("VerifierRef must have either verifier_id or inline_spec")


@dataclass
class EvidenceSpec:
    """Specification for a piece of evidence."""
    type: str = "file"  # "file", "capsule_artifact", "inline", "verifier_output"
    source: str = ""
    expected_hash: Optional[str] = None
    hash_algorithm: str = "sha256"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HashSpec:
    """Specification for a hash to verify."""
    algorithm: str = "sha256"
    source_ref: str = ""   # e.g., "evidence.file_x.hash" or "verifier_output.v1.stdout"
    expected: str = ""


@dataclass
class AcceptanceRule:
    """Rule for accepting a proof."""
    type: str = "all_verifiers_pass"  # "all_verifiers_pass", "any_verifier_pass", "threshold_confidence", "all_evidence_present", "hash_match", "custom"
    params: Dict[str, Any] = field(default_factory=dict)

    def evaluate(
        self,
        verifier_results: List[VerifierResult],
        evidence_collected: List[Dict[str, Any]],
        hash_checks: Dict[str, bool],
        custom_handler: Optional[Any] = None,
    ) -> bool:
        """Evaluate this rule against the collected evidence and verifier results."""
        if self.type == "all_verifiers_pass":
            return all(vr.passed for vr in verifier_results)
        elif self.type == "any_verifier_pass":
            return any(vr.passed for vr in verifier_results)
        elif self.type == "threshold_confidence":
            threshold = self.params.get("threshold", 0.8)
            if not verifier_results:
                return False
            avg_conf = sum(vr.confidence for vr in verifier_results) / len(verifier_results)
            return avg_conf >= threshold
        elif self.type == "all_evidence_present":
            required_count = self.params.get("count", len(evidence_collected))
            return len(evidence_collected) >= required_count
        elif self.type == "hash_match":
            return all(hash_checks.values()) if hash_checks else True
        elif self.type == "custom":
            if custom_handler is not None:
                return custom_handler(self, verifier_results, evidence_collected, hash_checks)
            raise ProofDSLError("Custom acceptance rule requires a custom handler")
        else:
            raise ProofDSLError(f"Unknown acceptance rule type: {self.type}")


@dataclass
class ProofSpec:
    """A complete proof specification in the DSL."""
    spec_id: str = ""
    name: str = ""
    description: str = ""
    claims: List[ClaimSpec] = field(default_factory=list)
    evidence_specs: List[EvidenceSpec] = field(default_factory=list)
    verifier_refs: List[VerifierRef] = field(default_factory=list)
    acceptance_rules: List[AcceptanceRule] = field(default_factory=list)
    hash_specs: List[HashSpec] = field(default_factory=list)
    required_policies: List[str] = field(default_factory=list)  # e.g. ["authority:x", "capability:read_file"]
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.spec_id:
            self.spec_id = str(uuid.uuid4())


@dataclass
class ProofSpecResult:
    """Result of executing a proof specification."""
    spec_id: str = ""
    state: str = ProofExecutionState.SPEC_LOADED.value
    proof: Optional[Proof] = None
    errors: List[str] = field(default_factory=list)
    verifier_runs: List[VerifierResult] = field(default_factory=list)
    evidence_collected: List[Dict[str, Any]] = field(default_factory=list)
    hash_checks: Dict[str, bool] = field(default_factory=dict)
    transitions: List[Dict[str, Any]] = field(default_factory=list)

    def _add_transition(self, from_state: str, to_state: str, reason: str = "") -> None:
        self.transitions.append({
            "from": from_state,
            "to": to_state,
            "timestamp": _now_iso(),
            "reason": reason,
        })
        self.state = to_state


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _compute_hash(data: str, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    h.update(data.encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# ProofSpecRunner
# ---------------------------------------------------------------------------


class ProofSpecRunner:
    """
    Executes a ProofSpec against the substrate services to produce a concrete
    Proof and determine acceptance.

    Requires a VerifierMesh for running verifiers. Optionally accepts an evidence
    provider callable that, given an EvidenceSpec and proof_inputs, returns
    the evidence data (for side-effect evidence collection).

    Authority and side effects: proof_inputs must include required capabilities
    or authority tokens as specified by spec.required_policies.
    """

    def __init__(
        self,
        verifier_mesh: VerifierMesh,
        evidence_provider: Optional[Any] = None,
    ) -> None:
        self._verifier_mesh = verifier_mesh
        self._evidence_provider = evidence_provider

    def run(
        self,
        spec: ProofSpec,
        proof_inputs: Optional[Dict[str, Any]] = None,
    ) -> ProofSpecResult:
        """Execute the proof specification.

        Args:
            spec: The ProofSpec to execute.
            proof_inputs: Dictionary of proofs, policies, capabilities required
                          for execution. Must contain entries for each required policy.
                          For example:
                          {"authority": "ai://principal/agent1",
                           "capability_read_file": "ai://capability/read_x",
                           ...}

        Returns:
            A ProofSpecResult with final state and details.
        """
        if proof_inputs is None:
            proof_inputs = {}

        result = ProofSpecResult(spec_id=spec.spec_id)
        result._add_transition("", ProofExecutionState.SPEC_LOADED.value, "spec loaded")

        # ------------------------------------------------------------------
        # 1. Validate required policies/policy inputs
        # ------------------------------------------------------------------
        result._add_transition(
            result.state,
            ProofExecutionState.VALIDATING_INPUTS.value,
            "checking required policies",
        )
        for policy_key in spec.required_policies:
            if policy_key not in proof_inputs or not proof_inputs[policy_key]:
                msg = f"Missing required policy/proof input: {policy_key}"
                result.errors.append(msg)
                result._add_transition(
                    result.state,
                    ProofExecutionState.ERROR.value,
                    msg,
                )
                return result

        # ------------------------------------------------------------------
        # 2. Collect evidence
        # ------------------------------------------------------------------
        result._add_transition(
            result.state,
            ProofExecutionState.COLLECTING_EVIDENCE.value,
            "collecting evidence",
        )
        evidence_items = []
        for ev_spec in spec.evidence_specs:
            try:
                item = self._collect_evidence(ev_spec, proof_inputs)
                if item is not None:
                    evidence_items.append(item)
            except EvidenceError as e:
                result.errors.append(str(e))
                result._add_transition(
                    result.state,
                    ProofExecutionState.ERROR.value,
                    f"evidence error: {e}",
                )
                return result

        result.evidence_collected = evidence_items

        # ------------------------------------------------------------------
        # 3. Run verifiers
        # ------------------------------------------------------------------
        result._add_transition(
            result.state,
            ProofExecutionState.RUNNING_VERIFIERS.value,
            "running verifiers",
        )
        verifier_runs = []
        for vref in spec.verifier_refs:
            try:
                run = self._run_verifier(vref, proof_inputs)
                verifier_runs.append(run)
            except VerifierExecutionError as e:
                result.errors.append(str(e))
                # Record a failed VerifierResult for this verifier
                run = VerifierResult(
                    verifier_id=vref.resolve_verifier_id(),
                    passed=False,
                    confidence=0.0,
                    details={"error": str(e)},
                )
                verifier_runs.append(run)
            except Exception as e:
                result.errors.append(f"Unexpected error running verifier: {e}")
                run = VerifierResult(
                    verifier_id=vref.resolve_verifier_id(),
                    passed=False,
                    confidence=0.0,
                    details={"error": str(e)},
                )
                verifier_runs.append(run)

        result.verifier_runs = verifier_runs

        # ------------------------------------------------------------------
        # 4. Check hashes
        # ------------------------------------------------------------------
        hash_checks: Dict[str, bool] = {}
        for hash_spec in spec.hash_specs:
            # resolve source
            source = hash_spec.source_ref
            actual_hash = None
            # Currently supports evidence hash and verifier output checks
            if source.startswith("evidence."):
                # e.g., evidence.0.hash or evidence.file_name.hash
                parts = source.split(".")
                idx = int(parts[1]) if len(parts) > 1 else 0
                if idx < len(evidence_items):
                    item = evidence_items[idx]
                    if "hash" in item:
                        actual_hash = item["hash"]
            elif source.startswith("verifier_output."):
                # Not yet implemented
                pass
            if actual_hash is not None:
                expected = hash_spec.expected
                hash_checks[source] = (actual_hash == expected)
            else:
                hash_checks[source] = False

        result.hash_checks = hash_checks

        # ------------------------------------------------------------------
        # 5. Build Proof object (using proof_model) from claims, evidence,
        #    verifier results.
        # ------------------------------------------------------------------
        proof = create_proof(
            claim="; ".join(c.claim for c in spec.claims),
            metadata={
                "spec_id": spec.spec_id,
                "name": spec.name,
            },
        )
        # Add evidence from collected items
        for item in evidence_items:
            proof.add_evidence(Evidence(
                description=item.get("description", ""),
                data=item,
                source="proof_dsl_evidence_collector",
            ))
        # Add verifier results
        for vr in verifier_runs:
            proof.add_verifier_result(vr)

        # ------------------------------------------------------------------
        # 6. Evaluate acceptance rules
        # ------------------------------------------------------------------
        result._add_transition(
            result.state,
            ProofExecutionState.EVALUATING_RULES.value,
            "evaluating acceptance rules",
        )
        accepted = True
        for rule in spec.acceptance_rules:
            # Use the rule's evaluate method, pass necessary context
            rule_passed = rule.evaluate(
                verifier_results=verifier_runs,
                evidence_collected=evidence_items,
                hash_checks=hash_checks,
                custom_handler=None,  # Could be injected via proof_inputs
            )
            if not rule_passed:
                accepted = False
                result.errors.append(
                    f"Acceptance rule '{rule.type}' failed with params {rule.params}"
                )
                break

        if accepted:
            proof.start_verification()
            proof.mark_passed()
            result._add_transition(
                result.state,
                ProofExecutionState.ACCEPTED.value,
                "all acceptance rules passed",
            )
        else:
            proof.start_verification()
            proof.mark_failed()
            result._add_transition(
                result.state,
                ProofExecutionState.REJECTED.value,
                "acceptance rules failed",
            )

        result.proof = proof
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _collect_evidence(self, ev_spec: EvidenceSpec, proof_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Collect a single piece of evidence according to the spec.

        Side-effect access (file, capsule artifact) requires explicit
        capability in proof_inputs.
        """
        if ev_spec.type == "file":
            # Requires capability "read_file:<source>" or "capability:read_file"
            cap_key = f"read_file_{ev_spec.source}"
            if cap_key not in proof_inputs and "capability_read_file" not in proof_inputs:
                raise EvidenceError(
                    f"Missing capability to read file evidence source '{ev_spec.source}'"
                )
            # Simulate reading file and hashing (using file content, actual I/O)
            try:
                with open(ev_spec.source, "r") as f:
                    content = f.read()
                file_hash = _compute_hash(content, ev_spec.hash_algorithm or "sha256")
                return {
                    "type": "file",
                    "source": ev_spec.source,
                    "content": content,
                    "hash": file_hash,
                    "description": f"File evidence: {ev_spec.source}",
                }
            except FileNotFoundError:
                raise EvidenceError(f"Evidence file not found: {ev_spec.source}")
            except PermissionError:
                raise EvidenceError(f"Permission denied reading evidence file: {ev_spec.source}")

        elif ev_spec.type == "capsule_artifact":
            # Requires capsule access capability
            cap_key = f"capsule_access_{ev_spec.source}"
            if cap_key not in proof_inputs and "capability_capsule_access" not in proof_inputs:
                raise EvidenceError(
                    f"Missing capability to access capsule artifact '{ev_spec.source}'"
                )
            # This would involve fetching artifact from capsule store; stub for now
            return {
                "type": "capsule_artifact",
                "source": ev_spec.source,
                "data": "stub",
                "hash": _compute_hash("stub", ev_spec.hash_algorithm or "sha256"),
                "description": f"Capsule artifact: {ev_spec.source}",
            }

        elif ev_spec.type == "inline":
            # Inline evidence, no side effect
            return {
                "type": "inline",
                "source": ev_spec.source,
                "data": ev_spec.source,
                "hash": _compute_hash(ev_spec.source, ev_spec.hash_algorithm or "sha256"),
                "description": "Inline evidence",
            }

        elif ev_spec.type == "verifier_output":
            # This would be derived from verifier runs; collected later
            # For now, we skip; it will be captured during verifier execution
            return {
                "type": "verifier_output",
                "source": ev_spec.source,
                "data": None,
                "hash": None,
                "description": "Verifier output evidence placeholder",
            }

        else:
            raise EvidenceError(f"Unknown evidence type: {ev_spec.type}")

    def _run_verifier(self, vref: VerifierRef, proof_inputs: Dict[str, Any]) -> VerifierResult:
        """Execute a verifier referenced by the spec.

        Requires verifier mesh. If inline spec, registers a temporary verifier.
        """
        if vref.verifier_id:
            verifier_id = vref.verifier_id
            spec = self._verifier_mesh.require(verifier_id)
        elif vref.inline_spec:
            # Register inline spec as a temporary verifier in mesh
            inline = vref.inline_spec
            if inline.get("type") == "command":
                command = inline.get("command", [])
                spec = MeshVerifierSpec(
                    name=inline.get("name", "inline_verifier"),
                    verifier_type="command",
                    command=command,
                )
            elif inline.get("type") == "python_callable_name":
                callable_name = inline.get("callable_name", "")
                spec = MeshVerifierSpec(
                    name=inline.get("name", "inline_verifier"),
                    verifier_type="python_callable_name",
                    callable_name=callable_name,
                )
            else:
                raise VerifierExecutionError(f"Unsupported inline verifier type: {inline.get('type')}")
            self._verifier_mesh.register(spec)
            verifier_id = spec.verifier_id
        else:
            raise VerifierExecutionError("VerifierRef missing both verifier_id and inline_spec")

        # Run verifier, require no extra policy (verifier mesh typically doesn't need)
        verifier_run = self._verifier_mesh.run(verifier_id)
        return VerifierResult(
            verifier_id=verifier_id,
            passed=verifier_run.passed,
            confidence=1.0 if verifier_run.passed else 0.0,
            details={"stdout": verifier_run.stdout, "stderr": verifier_run.stderr},
        )


# ---------------------------------------------------------------------------
# Serialization utilities
# ---------------------------------------------------------------------------

def spec_to_dict(spec: ProofSpec) -> Dict[str, Any]:
    """Serialize a ProofSpec to a JSON-compatible dict."""
    data = asdict(spec)
    # Convert enums to strings if present
    return data


def spec_from_dict(data: Dict[str, Any]) -> ProofSpec:
    """Deserialize a ProofSpec from a dict."""
    claims = [ClaimSpec(**c) for c in data.get("claims", [])]
    evidence_specs = [EvidenceSpec(**e) for e in data.get("evidence_specs", [])]
    verifier_refs = [VerifierRef(**v) for v in data.get("verifier_refs", [])]
    acceptance_rules = [AcceptanceRule(**r) for r in data.get("acceptance_rules", [])]
    hash_specs = [HashSpec(**h) for h in data.get("hash_specs", [])]
    return ProofSpec(
        spec_id=data.get("spec_id", ""),
        name=data.get("name", ""),
        description=data.get("description", ""),
        claims=claims,
        evidence_specs=evidence_specs,
        verifier_refs=verifier_refs,
        acceptance_rules=acceptance_rules,
        hash_specs=hash_specs,
        required_policies=data.get("required_policies", []),
        metadata=data.get("metadata", {}),
        schema_version=data.get("schema_version", SCHEMA_VERSION),
    )


def spec_to_json(spec: ProofSpec) -> str:
    """Serialize a ProofSpec to JSON."""
    return json.dumps(spec_to_dict(spec), indent=2, default=str)


def spec_from_json(json_str: str) -> ProofSpec:
    """Deserialize a ProofSpec from JSON."""
    data = json.loads(json_str)
    return spec_from_dict(data)
