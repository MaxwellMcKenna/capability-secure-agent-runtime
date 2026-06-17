"""
Tests for Wave 33 Ralph review: prove instruments are AI-native affordances
and that authority, policy, and side-effect gates fail closed.
"""

import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.instrument_fabric_acceptance_suite import (
    InstrumentFabricAcceptanceSuite,
)
from agent_environment_lab.ai_native.instrument import (
    InstrumentManifest,
    InstrumentRegistry,
)
from agent_environment_lab.ai_native.instrument_abi import (
    InstrumentABI,
    SideEffectSpec,
    SideEffectKind,
    ProofRequirement,
    ProofKind,
    CostSpec,
    CostUnit,
    RollbackSpec,
    InstrumentExecution,
    InstrumentCall,
    ExecutionState,
    validate_execution_against_abi,
)
from agent_environment_lab.ai_native.instrument_capability_binding import (
    InstrumentCapabilityBinder,
    AmbientAuthorityDeniedError,
    InsufficientCapabilitiesError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.instrument_composition_pipeline import (
    InstrumentPipelineComposer,
    InstrumentPipeline,
    InstrumentPipelineStep,
    CapabilityDeniedError,
    InvalidPipelineError,
)
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.instrument_sandbox_profile import (
    InstrumentSandboxProfile,
    InstrumentSandboxEnforcer,
    SandboxPolicyViolation,
)
from agent_environment_lab.ai_native.instrument_provenance_ledger import (
    InstrumentProvenanceLedger,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


def _make_verifier(mesh: VerifierMesh, verifier_id: str) -> None:
    spec = VerifierSpec(
        verifier_id=verifier_id,
        name=verifier_id,
        verifier_type="static_check",
        check_data="true",
    )
    mesh.register(spec)


# ---------------------------------------------------------------------------
# Acceptance Suite Must Pass
# ---------------------------------------------------------------------------

class TestAcceptanceSuitePasses:
    """The existing fabric acceptance suite must run without errors."""

    def test_abi_verify_passes(self):
        suite = InstrumentFabricAcceptanceSuite()
        assert suite.verify_abi() == []

    def test_discovery_verify_passes(self):
        suite = InstrumentFabricAcceptanceSuite()
        assert suite.verify_discovery() == []

    def test_sandboxing_verify_passes(self):
        suite = InstrumentFabricAcceptanceSuite()
        assert suite.verify_sandboxing() == []

    def test_capability_binding_verify_passes(self):
        suite = InstrumentFabricAcceptanceSuite()
        assert suite.verify_capability_binding() == []

    def test_composition_verify_passes(self):
        suite = InstrumentFabricAcceptanceSuite()
        assert suite.verify_composition() == []

    def test_provenance_verify_passes(self):
        suite = InstrumentFabricAcceptanceSuite()
        assert suite.verify_provenance() == []

    def test_rollback_verify_passes(self):
        suite = InstrumentFabricAcceptanceSuite()
        assert suite.verify_rollback() == []


# ---------------------------------------------------------------------------
# Fail‑Closed Authority and Policy Tests
# ---------------------------------------------------------------------------

class TestAmbientAuthorityDenied:
    """Instrument capability binding must deny ambient authority."""

    def test_no_binding_raises(self):
        wallet = CapabilityWallet(":memory:")
        registry = InstrumentRegistry(":memory:")
        _make_instrument(registry, "inst", "v")
        binder = InstrumentCapabilityBinder(wallet, registry)

        with pytest.raises(AmbientAuthorityDeniedError):
            binder.get_active_binding_for_run("nonexistent-run")

        # Even if we have an unrelated binding, a different run must be denied.
        parent = wallet.issue_for_intent(
            intent_id="i1", subject="s", allowed_actions=["*"],
        )
        binder.bind("run-1", "inst", parent.grant_id)
        with pytest.raises(AmbientAuthorityDeniedError):
            binder.get_active_binding_for_run("run-2")


class TestCompositionCapabilityDenied:
    """Pipeline must reject missing required capabilities before any state
    changes."""

    def test_missing_capability_raises(self):
        registry = InstrumentRegistry(":memory:")
        capsule_store = StateCapsuleStore(":memory:")
        verifier_mesh = VerifierMesh(":memory:")
        wallet = CapabilityWallet(":memory:")

        _make_instrument(registry, "comp-a", "verif-a")
        _make_verifier(verifier_mesh, "verif-a")

        composer = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=lambda iid, inp: {"result": inp},
            wallet=wallet,
        )
        pipeline = InstrumentPipeline(
            pipeline_id="pipe-1",
            steps=(
                InstrumentPipelineStep(
                    step_id="s1",
                    instrument_ref="ai://instrument/comp-a",
                    proof_required=True,
                ),
            ),
            required_capabilities=("command:execute",),
        )
        with pytest.raises(CapabilityDeniedError):
            composer.compose(pipeline)

        # The capsule store must remain untouched (no capsules created)
        assert len(capsule_store.list()) == 0


class TestSandboxPolicyViolation:
    """Sandbox enforcer must raise on blocked or unlisted commands."""

    def test_blocked_command_raises(self):
        profile = InstrumentSandboxProfile(
            profile_id="test",
            allowed_commands=["echo", "ls"],
            blocked_commands=["rm"],
        )
        enf = InstrumentSandboxEnforcer(profile)
        with pytest.raises(SandboxPolicyViolation):
            enf.enforce("command", "execute", {"argv": ["rm", "-rf", "/"]})

    def test_unlisted_command_raises(self):
        profile = InstrumentSandboxProfile(profile_id="test", allowed_commands=["echo"])
        enf = InstrumentSandboxEnforcer(profile)
        with pytest.raises(SandboxPolicyViolation):
            enf.enforce("command", "execute", {"argv": ["cat"]})


class TestProvenanceTamperDetection:
    """Provenance ledger must reject tampered input/output hashes."""

    def test_mismatched_input_disputes(self):
        ledger = InstrumentProvenanceLedger(":memory:")
        auth_ref = make_object_ref("principal", "test")
        pol_ref = make_object_ref("constraint", "test")

        rec = ledger.record(
            instrument_id="inst",
            input_data={"text": "hello"},
            output_data={"echo": "hello"},
            authority_ref=auth_ref,
            policy_ref=pol_ref,
        )

        result = ledger.verify(
            rec.record_id,
            input_data={"text": "world"},  # tampered
            output_data={"echo": "hello"},
        )
        assert result.passed is False
        stored = ledger.get(rec.record_id)
        assert stored.state == "disputed"


class TestABIExecutionAuthorityCheck:
    """An ABI that requires capabilities must fail execution if no grants are
    provided."""

    def test_missing_grants_in_call_fails_validation(self):
        abi = InstrumentABI(
            name="echo",
            version="1.0.0",
            description="Echo instrument",
            input_schema={},
            output_schema={},
            required_capabilities=("filesystem:read",),
            side_effects=(),
            proof_requirements=(),
            cost_model=CostSpec(unit=CostUnit.CREDITS, estimated_amount=1.0, max_budget=10.0),
            rollback=RollbackSpec(supported=False),
        )
        call = InstrumentCall(
            instrument_name="echo",
            instrument_version="1.0.0",
            inputs={"message": "hello"},
            # authority_grants left empty
        )
        errors = call.validate_against_abi(abi)
        assert any("authority grants" in e for e in errors)
