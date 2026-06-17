"""
Instrument Fabric Acceptance Suite

Verifies instrument ABI, discovery, sandboxing, capability binding,
composition, provenance, and rollback.

Each verification method returns a list of error strings (empty = pass).
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Imports from the instrument fabric
# ---------------------------------------------------------------------------

from .instrument_abi import (
    InstrumentABI,
    SideEffectSpec,
    SideEffectKind,
    ProofRequirement,
    ProofKind,
    CostSpec,
    CostUnit,
    RollbackSpec,
    InstrumentExecution,
    ExecutionState,
    validate_execution_against_abi,
    InvalidABIError,
)
from .instrument_discovery_index import InstrumentDiscoveryIndex, InstrumentIndexEntry
from .instrument_sandbox_profile import (
    InstrumentSandboxProfile,
    InstrumentSandboxEnforcer,
    SandboxPolicyViolation,
)
from .instrument_capability_binding import (
    InstrumentCapabilityBinder,
    InstrumentCapabilityBinding,
    InsufficientCapabilitiesError,
    AmbientAuthorityDeniedError,
)
from .instrument_composition_pipeline import (
    InstrumentCompositionError,
    StepExecutionError,
    InstrumentPipelineComposer,
    InstrumentPipeline,
    InstrumentPipelineStep,
    InstrumentPipelineResult,
)
from .instrument_provenance_ledger import (
    InstrumentProvenanceLedger,
    ProvenanceRecord,
    VerificationResult,
    InvalidProvenanceDataError,
)
from .instrument_rollback import (
    InstrumentRollback,
    RollbackReason,
    RollbackDeniedError,
    InstrumentEvaluator,
)
from .instrument import InstrumentRegistry, InstrumentManifest
from .state_capsule import StateCapsuleStore
from .verifier_mesh import VerifierMesh, VerifierSpec
from .capability_wallet import CapabilityWallet, WalletGrant
from .shadow_world import ShadowWorld
from .causal_ledger import CausalLedger
from .object_ref import make_object_ref
from .instrument_evolution import InstrumentVariant


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _temp_db() -> str:
    fd, name = tempfile.mkstemp(suffix=".db")
    Path(name).unlink(missing_ok=True)
    return name


def _make_instrument(registry: InstrumentRegistry, name: str, verifier: str) -> None:
    manifest = InstrumentManifest(
        instrument_id=name,
        name=name,
        version="1.0.0",
        description=f"Instrument {name}",
        verifier=verifier,
        required_capabilities=(),
        cost_model="",
        risk="low",
    )
    registry.register(manifest)


def _make_verifier(mesh: VerifierMesh, verifier_id: str, passes: bool = True) -> None:
    spec = VerifierSpec(
        verifier_id=verifier_id,
        name=verifier_id,
        verifier_type="static_check",
        check_data="true" if passes else "false",
    )
    mesh.register(spec)


# ---------------------------------------------------------------------------
# Acceptance suite
# ---------------------------------------------------------------------------

@dataclass
class InstrumentFabricAcceptanceSuite:
    """
    Runs acceptance checks for the instrument fabric.

    Each public ``verify_*`` method returns a list of error strings.
    An empty list means the check passed.
    """

    # ------------------------------------------------------------------
    # ABI verification
    # ------------------------------------------------------------------

    def verify_abi(self) -> List[str]:
        """Check that typed ABI validates, serializes, and rejects invalid inputs."""
        errors: List[str] = []

        # Build a valid ABI
        try:
            abi = InstrumentABI(
                name="test-instrument",
                version="1.0.0",
                description="Acceptance test instrument",
                input_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
                output_schema={"type": "object", "properties": {"y": {"type": "string"}}},
                required_capabilities=("read",),
                side_effects=(
                    SideEffectSpec(
                        kind=SideEffectKind.FILESYSTEM,
                        action="read",
                        description="read file",
                    ),
                ),
                proof_requirements=(
                    ProofRequirement(
                        proof_id="p1",
                        claim="output matches",
                        kind=ProofKind.VERIFICATION,
                        verifier_ref="v1",
                    ),
                ),
                cost_model=CostSpec(
                    unit=CostUnit.CREDITS,
                    estimated_amount=1.0,
                    max_budget=10.0,
                ),
                rollback=RollbackSpec(
                    supported=True,
                    strategy="undo_side_effects",
                    max_rollback_time_seconds=5.0,
                ),
            )
        except Exception as e:
            errors.append(f"ABI creation failed: {e}")
            return errors

        # Validation
        validation_errors = abi.validate()
        if validation_errors:
            errors.extend(validation_errors)

        # Serialization roundtrip
        try:
            json_str = abi.to_json()
            abi2 = InstrumentABI.from_json(json_str)
            if abi != abi2:
                errors.append("ABI serialization roundtrip mismatch")
        except Exception as e:
            errors.append(f"ABI serialization error: {e}")

        # Test execution state machine
        try:
            exec_ = InstrumentExecution(abi_ref="test-instrument/1.0.0")
            call = __import__("agent_environment_lab.ai_native.instrument_abi", fromlist=["InstrumentCall"]).InstrumentCall(
                instrument_name="test-instrument",
                instrument_version="1.0.0",
                inputs={"x": 42},
                authority_grants=["g1"],
            )
            exec_.set_call(call)
            exec_.start()
            exec_.authorize(True)
            exec_.record_proof({"proof_id": "p1"})
            exec_.complete({"y": "ok"})
            state_errors = validate_execution_against_abi(exec_, abi)
            if state_errors:
                errors.extend(state_errors)
        except Exception as e:
            errors.append(f"Execution state machine error: {e}")

        # Invalid ABI should raise
        try:
            InstrumentABI(
                name="  ",
                version="1",
                description="bad",
                input_schema={},
                output_schema={},
                required_capabilities=(),
                side_effects=(),
                proof_requirements=(),
                cost_model=CostSpec(unit=CostUnit.CREDITS, estimated_amount=1.0, max_budget=10.0),
                rollback=RollbackSpec(supported=False),
            )
            errors.append("Invalid ABI (empty name) did not raise")
        except InvalidABIError:
            pass

        return errors

    # ------------------------------------------------------------------
    # Discovery verification
    # ------------------------------------------------------------------

    def verify_discovery(self) -> List[str]:
        """Check that discovery index supports search and filtering."""
        errors: List[str] = []
        idx = InstrumentDiscoveryIndex()

        entry1 = InstrumentIndexEntry(
            instrument_id="inst-a",
            capability="echo",
            schema_info={"input": {"type": "string"}},
            trust_domain="local",
            proof_strength=0.9,
            cost=1.0,
            latency=0.5,
            reputation=5.0,
            policy_requirements=("human_approval_required",),
        )
        entry2 = InstrumentIndexEntry(
            instrument_id="inst-b",
            capability="translate",
            schema_info={"input": {"type": "string"}},
            trust_domain="public",
            proof_strength=0.5,
            cost=3.0,
            latency=2.0,
            reputation=3.0,
            policy_requirements=(),
        )

        idx.index(entry1)
        idx.index(entry2)

        # Search by capability
        results = idx.search(capability="echo")
        if len(results) != 1 or results[0].instrument_id != "inst-a":
            errors.append("Discovery: capability search failed")

        # Search by trust domain
        results = idx.search(trust_domain="public")
        if len(results) != 1 or results[0].instrument_id != "inst-b":
            errors.append("Discovery: trust domain search failed")

        # Search by required policies
        results = idx.search(required_policies=["human_approval_required"])
        if len(results) != 1 or results[0].instrument_id != "inst-a":
            errors.append("Discovery: policy filter failed")

        # No results
        results = idx.search(capability="nonexistent")
        if results:
            errors.append("Discovery: expected empty result")

        idx.close()
        return errors

    # ------------------------------------------------------------------
    # Sandboxing verification
    # ------------------------------------------------------------------

    def verify_sandboxing(self) -> List[str]:
        """Check that sandbox profile enforces command blacklist and whitelist."""
        errors: List[str] = []
        profile = InstrumentSandboxProfile(
            profile_id="test-profile",
            allowed_commands=["echo", "ls"],
            blocked_commands=["rm"],
        )
        enforcer = InstrumentSandboxEnforcer(profile)

        # Allowed command
        ok, _ = enforcer.check_command(["echo", "hello"])
        if not ok:
            errors.append("Sandbox: allowed command denied")

        # Blocked command
        ok, reason = enforcer.check_command(["rm", "-rf", "/"])
        if ok:
            errors.append("Sandbox: blocked command allowed")

        # Unknown command (not in allowed list)
        ok, reason = enforcer.check_command(["cat", "file"])
        if ok:
            errors.append("Sandbox: unknown command allowed without wildcard")

        # Enforcement raises on violation
        try:
            enforcer.enforce("command", "execute", {"argv": ["rm"]})
            errors.append("Sandbox: enforce did not raise on blocked command")
        except SandboxPolicyViolation:
            pass

        # Wildcard allows any (except blocked)
        permissive = InstrumentSandboxProfile(
            profile_id="wildcard",
            allowed_commands=["*"],
            blocked_commands=["danger"],
        )
        enf = InstrumentSandboxEnforcer(permissive)
        ok, _ = enf.check_command(["any"])
        if not ok:
            errors.append("Sandbox: wildcard denied command")
        ok, reason = enf.check_command(["danger"])
        if ok:
            errors.append("Sandbox: wildcard allowed blocked command")

        return errors

    # ------------------------------------------------------------------
    # Capability binding verification
    # ------------------------------------------------------------------

    def verify_capability_binding(self) -> List[str]:
        """Check that capability binder issues, enforces, and revokes bindings."""
        errors: List[str] = []
        db = _temp_db()
        wallet = CapabilityWallet(db)
        registry = InstrumentRegistry(":memory:")

        _make_instrument(registry, "inst-bind", "verif-bind")
        _make_verifier(VerifierMesh(":memory:"), "verif-bind")

        binder = InstrumentCapabilityBinder(wallet, registry)

        # Issue parent grant
        parent_grant = wallet.issue_for_intent(
            intent_id="i1",
            subject="agent-1",
            allowed_actions=["*"],
            granted_capabilities=["read"],
        )

        # Bind
        try:
            binding = binder.bind("run-1", "inst-bind", parent_grant.grant_id)
        except Exception as e:
            errors.append(f"Binding failed: {e}")
            wallet.close()
            return errors

        # Retrieve active binding
        try:
            active = binder.get_active_binding_for_run("run-1")
        except AmbientAuthorityDeniedError:
            errors.append("Binding: active binding not found")
            wallet.close()
            return errors

        # Revoke binding
        try:
            binder.revoke_binding(binding.binding_id)
        except Exception as e:
            errors.append(f"Binding revoke error: {e}")

        new_binding = binder.get_binding(binding.binding_id)
        if new_binding.status != "revoked":
            errors.append("Binding: status not revoked after revoke")

        # Ambient authority should be denied after revoke
        try:
            binder.get_active_binding_for_run("run-1")
            errors.append("Binding: ambient authority not denied after revoke")
        except AmbientAuthorityDeniedError:
            pass

        wallet.close()
        return errors

    # ------------------------------------------------------------------
    # Composition pipeline verification
    # ------------------------------------------------------------------

    def verify_composition(self) -> List[str]:
        """Check that a two‑step pipeline completes successfully."""
        errors: List[str] = []
        registry = InstrumentRegistry(":memory:")
        capsule_store = StateCapsuleStore(":memory:")
        verifier_mesh = VerifierMesh(":memory:")
        wallet = CapabilityWallet(":memory:")

        # Register instruments and always‑passing verifiers
        _make_instrument(registry, "comp-a", "verif-a")
        _make_instrument(registry, "comp-b", "verif-b")
        _make_verifier(verifier_mesh, "verif-a")
        _make_verifier(verifier_mesh, "verif-b")

        def executor(instrument_id: str, input_data: dict) -> dict:
            return {"result": input_data}

        composer = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=executor,
            wallet=wallet,
        )

        pipeline = InstrumentPipeline(
            pipeline_id="accept-pipe",
            steps=(
                InstrumentPipelineStep(
                    step_id="s1",
                    instrument_ref="ai://instrument/comp-a",
                    proof_required=True,
                ),
                InstrumentPipelineStep(
                    step_id="s2",
                    instrument_ref="ai://instrument/comp-b",
                    proof_required=True,
                ),
            ),
        )

        result = composer.compose(pipeline)
        if not result.success:
            errors.append("Composition: pipeline failed")
        if len(result.steps_results) != 2:
            errors.append("Composition: expected 2 step results")
        if not all(sr.success for sr in result.steps_results):
            errors.append("Composition: not all steps succeeded")
        if not result.final_capsule_id:
            errors.append("Composition: missing final capsule")

        wallet.close()
        return errors

    # ------------------------------------------------------------------
    # Provenance verification
    # ------------------------------------------------------------------

    def verify_provenance(self) -> List[str]:
        """Check that provenance ledger records and verifies execution hashes."""
        errors: List[str] = []
        ledger = InstrumentProvenanceLedger(":memory:")
        authority_ref = make_object_ref("principal", "test-principal")
        policy_ref = make_object_ref("constraint", "test-policy")

        input_data = {"text": "hello"}
        output_data = {"echo": "hello"}

        # Record
        try:
            rec = ledger.record(
                instrument_id="inst-prove",
                input_data=input_data,
                output_data=output_data,
                source="test",
                version="1.0",
                authority_ref=authority_ref,
                policy_ref=policy_ref,
            )
        except Exception as e:
            errors.append(f"Provenance record failed: {e}")
            ledger.close()
            return errors

        # Verify with matching data
        result = ledger.verify(rec.record_id, input_data, output_data)
        if not result.passed:
            errors.append(f"Provenance verification failed: {result.reason}")

        # Tampered input should fail
        tampered = {"text": "world"}
        result2 = ledger.verify(rec.record_id, tampered, output_data)
        if result2.passed:
            errors.append("Provenance: tampered input not caught")

        # Fetch updated record
        rec2 = ledger.get(rec.record_id)
        if rec2.state != "disputed":
            errors.append("Provenance: record state not set to disputed on mismatch")

        ledger.close()
        return errors

    # ------------------------------------------------------------------
    # Rollback verification
    # ------------------------------------------------------------------

    def verify_rollback(self) -> List[str]:
        """Check that rollback detects quality/safety/cost regression."""
        errors: List[str] = []
        registry = InstrumentRegistry(":memory:")
        _make_instrument(registry, "rollback-inst", "verif-roll")

        rollback = InstrumentRollback(registry, ":memory:")

        # Create a variant and an improved successor
        v1 = InstrumentVariant(
            variant_id="v1",
            parent_id=None,
            generation=0,
            score=0.8,
            metadata={"quality": 0.8, "safety": 0.9, "cost": 0.1},
        )
        v2 = InstrumentVariant(
            variant_id="v2",
            parent_id="v1",
            generation=1,
            score=0.5,
            metadata={"quality": 0.3, "safety": 0.9, "cost": 0.1},
        )

        # Detect regression
        reason = rollback.detect_regression(v2, v1, "rollback-inst")
        if reason is None:
            errors.append("Rollback: regression not detected when quality dropped")

        # Rollback should succeed
        try:
            record = rollback.rollback(v2, v1, "rollback-inst", reason or RollbackReason(reason_type="quality", description="quality drop"))
            if record.rolled_back_to_variant_id != "v1":
                errors.append("Rollback: wrong rollback target")
        except Exception as e:
            errors.append(f"Rollback execution error: {e}")

        rollback.close()
        return errors

    # ------------------------------------------------------------------
    # Run all verifications and return a summary dict
    # ------------------------------------------------------------------

    def run_all(self) -> Dict[str, List[str]]:
        """Run every verification and return a mapping of area -> errors."""
        return {
            "abi": self.verify_abi(),
            "discovery": self.verify_discovery(),
            "sandboxing": self.verify_sandboxing(),
            "capability_binding": self.verify_capability_binding(),
            "composition": self.verify_composition(),
            "provenance": self.verify_provenance(),
            "rollback": self.verify_rollback(),
        }
