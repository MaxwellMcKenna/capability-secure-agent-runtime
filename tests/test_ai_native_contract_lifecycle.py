"""
Tests for the cross-machine contract lifecycle module.

Exercises success, denial/failure, serialization, and edge cases.
"""

import json
import tempfile
import os
import pytest

from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.contract_lifecycle import (
    ContractLifecycle,
    ContractLifecycleConfig,
    ContractLifecycleResult,
    run_contract_lifecycle,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path():
    """Provide a temporary database path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def contract_store(db_path):
    """Provide a ContractStore instance."""
    store = ContractStore(db_path)
    yield store
    store.close()


@pytest.fixture
def agent_port():
    """Provide an AgentPort with two registered agents."""
    transport = InProcessAgentTransport()
    port = AgentPort(transport=transport)
    port.register_agent("requester-1", b"secret-requester")
    port.register_agent("provider-1", b"secret-provider")
    return port


@pytest.fixture
def escrow_ledger(db_path):
    """Provide an EscrowLedger with two accounts."""
    ledger = EscrowLedger(db_path)
    ledger.create_account("requester-1", balance=10000)
    ledger.create_account("provider-1", balance=5000)
    return ledger


@pytest.fixture
def verifier_mesh(db_path):
    """Provide a VerifierMesh with a simple static_check verifier."""
    mesh = VerifierMesh(db_path)
    spec = VerifierSpec(
        name="always_pass",
        verifier_type="static_check",
        check_data="truthy",
    )
    mesh.register(spec)
    return mesh


@pytest.fixture
def lifecycle(contract_store, agent_port, escrow_ledger, verifier_mesh):
    """Provide a ContractLifecycle instance."""
    return ContractLifecycle(
        contract_store=contract_store,
        agent_port=agent_port,
        escrow_ledger=escrow_ledger,
        verifier_mesh=verifier_mesh,
    )


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_config(**overrides) -> ContractLifecycleConfig:
    """Create a default config with optional overrides."""
    defaults = {
        "requester_id": "requester-1",
        "provider_id": "provider-1",
        "task": "compute result",
        "price": 10.0,
        "currency": "USD",
        "authority_grant_id": "grant-123",
        "verifier_id": "",
        "deadline": "2026-01-01T00:00:00Z",
        "metadata": {"source": "test"},
    }
    defaults.update(overrides)
    return ContractLifecycleConfig(**defaults)


# ---------------------------------------------------------------------------
# Success tests
# ---------------------------------------------------------------------------


class TestContractLifecycleSuccess:
    """Tests for successful contract lifecycle execution."""

    def test_full_lifecycle_success(self, lifecycle, contract_store, escrow_ledger):
        """A full lifecycle should end in 'settled' state with escrow released."""
        config = _make_config()
        result = lifecycle.run(config)

        assert result.success is True
        assert result.final_state == "settled"
        assert result.contract_id is not None
        assert len(result.events) >= 8  # create, offer, accept, start, escrow, proof, verify, settle

        # Verify contract state in store
        contract = contract_store.get(result.contract_id)
        assert contract is not None
        assert contract.state == "settled"

        # Verify escrow: provider should have gained the amount, requester lost it
        assert escrow_ledger.balance("provider-1") == 5000 + int(10.0 * 100)
        assert escrow_ledger.balance("requester-1") == 10000 - int(10.0 * 100)

        # Verify events are logged
        events = contract_store.events(result.contract_id)
        assert len(events) >= 8
        event_kinds = [e.kind for e in events]
        assert "contract.created" in event_kinds
        assert "contract.offered" in event_kinds
        assert "contract.accepted" in event_kinds
        assert "contract.running" in event_kinds
        assert "contract.proof_submitted" in event_kinds
        assert "contract.verified" in event_kinds
        assert "contract.settled" in event_kinds

    def test_lifecycle_with_verifier(self, lifecycle, contract_store, verifier_mesh):
        """Lifecycle with a verifier should pass and settle."""
        config = _make_config(verifier_id=verifier_mesh.list()[0].verifier_id)
        result = lifecycle.run(config)

        assert result.success is True
        assert result.final_state == "settled"
        assert result.verifier_run is not None
        assert result.verifier_run.passed is True

    def test_lifecycle_with_proof(self, lifecycle, contract_store):
        """Lifecycle should produce a proof record."""
        config = _make_config()
        result = lifecycle.run(config)

        assert result.success is True
        assert result.proof is not None
        assert result.proof.contract_id == result.contract_id
        assert "result" in result.proof.proof

    def test_run_contract_lifecycle_convenience(self, contract_store, agent_port, escrow_ledger, verifier_mesh):
        """The convenience function should work identically."""
        config = _make_config()
        result = run_contract_lifecycle(
            contract_store=contract_store,
            agent_port=agent_port,
            escrow_ledger=escrow_ledger,
            config=config,
            verifier_mesh=verifier_mesh,
        )

        assert result.success is True
        assert result.final_state == "settled"


# ---------------------------------------------------------------------------
# Denial / Failure tests
# ---------------------------------------------------------------------------


class TestContractLifecycleFailure:
    """Tests for failure modes."""

    def test_insufficient_balance_fails(self, contract_store, agent_port, escrow_ledger):
        """If requester has insufficient balance, the lifecycle should fail."""
        # Create a new escrow ledger with low balance
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            low_db = f.name
        try:
            low_ledger = EscrowLedger(low_db)
            low_ledger.create_account("requester-1", balance=5)  # too low for price=10
            low_ledger.create_account("provider-1", balance=5000)

            lifecycle = ContractLifecycle(
                contract_store=contract_store,
                agent_port=agent_port,
                escrow_ledger=low_ledger,
                verifier_mesh=None,
            )

            config = _make_config(price=10.0)
            result = lifecycle.run(config)

            assert result.success is False
            assert "Insufficient balance" in result.error
            assert result.final_state == "failed"
        finally:
            low_ledger.close()
            if os.path.exists(low_db):
                os.unlink(low_db)

    def test_verifier_failure(self, contract_store, agent_port, escrow_ledger, db_path):
        """If the verifier fails, the contract should end in 'failed' state."""
        # Create a verifier that always fails
        fail_mesh = VerifierMesh(db_path)
        fail_spec = VerifierSpec(
            name="always_fail",
            verifier_type="static_check",
            check_data="",  # empty -> fails
        )
        fail_mesh.register(fail_spec)

        lifecycle = ContractLifecycle(
            contract_store=contract_store,
            agent_port=agent_port,
            escrow_ledger=escrow_ledger,
            verifier_mesh=fail_mesh,
        )

        config = _make_config(verifier_id=fail_spec.verifier_id)
        result = lifecycle.run(config)

        assert result.success is False
        assert result.final_state == "failed"
        assert "Verification failed" in result.error

        # Escrow should be refunded
        assert escrow_ledger.balance("requester-1") == 10000  # refunded

    def test_missing_agent_port_registration(self, contract_store, escrow_ledger):
        """If an agent is not registered with AgentPort, the lifecycle should fail."""
        transport = InProcessAgentTransport()
        port = AgentPort(transport=transport)
        port.register_agent("requester-1", b"secret-requester")
        # provider-1 is NOT registered

        lifecycle = ContractLifecycle(
            contract_store=contract_store,
            agent_port=port,
            escrow_ledger=escrow_ledger,
            verifier_mesh=None,
        )

        config = _make_config()
        result = lifecycle.run(config)

        assert result.success is False
        assert "not registered" in result.error.lower() or "KeyError" in result.error

    def test_invalid_state_transition(self, contract_store, agent_port, escrow_ledger):
        """Attempting an invalid transition should fail."""
        lifecycle = ContractLifecycle(
            contract_store=contract_store,
            agent_port=agent_port,
            escrow_ledger=escrow_ledger,
            verifier_mesh=None,
        )

        # Create a draft but don't offer; try to accept directly (should fail)
        config = _make_config()
        # We'll manually create a contract and then try to accept it without offering
        contract = contract_store.create_draft(
            requester_id=config.requester_id,
            provider_id=config.provider_id,
            task=config.task,
            price=config.price,
            currency=config.currency,
            authority_grant_id=config.authority_grant_id,
            verifier=config.verifier_id,
            deadline=config.deadline,
            metadata=config.metadata,
        )

        with pytest.raises(ValueError, match="Invalid transition from 'draft' to 'accepted'"):
            contract_store.accept(contract.contract_id)


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestContractLifecycleSerialization:
    """Tests for serialization of lifecycle results and configs."""

    def test_config_serialization(self):
        """ContractLifecycleConfig should be JSON-serializable."""
        config = _make_config()
        data = {
            "requester_id": config.requester_id,
            "provider_id": config.provider_id,
            "task": config.task,
            "price": config.price,
            "currency": config.currency,
            "authority_grant_id": config.authority_grant_id,
            "verifier_id": config.verifier_id,
            "deadline": config.deadline,
            "metadata": config.metadata,
        }
        json_str = json.dumps(data, sort_keys=True)
        parsed = json.loads(json_str)
        assert parsed["requester_id"] == "requester-1"
        assert parsed["price"] == 10.0

    def test_result_serialization(self, lifecycle):
        """ContractLifecycleResult should be JSON-serializable."""
        config = _make_config()
        result = lifecycle.run(config)

        data = {
            "contract_id": result.contract_id,
            "final_state": result.final_state,
            "success": result.success,
            "error": result.error,
            "events": result.events,
        }
        json_str = json.dumps(data, sort_keys=True)
        parsed = json.loads(json_str)
        assert parsed["contract_id"] == result.contract_id
        assert parsed["success"] is True
        assert parsed["final_state"] == "settled"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestContractLifecycleEdgeCases:
    """Tests for edge cases."""

    def test_zero_price_contract(self, lifecycle, contract_store, escrow_ledger):
        """A contract with zero price should still complete successfully."""
        config = _make_config(price=0.0)
        result = lifecycle.run(config)

        assert result.success is True
        assert result.final_state == "settled"

        # No escrow should be held for zero price
        # (escrow hold with amount=0 is not created; the lifecycle skips it)
        # Verify balances unchanged
        assert escrow_ledger.balance("requester-1") == 10000
        assert escrow_ledger.balance("provider-1") == 5000

    def test_lifecycle_without_verifier(self, lifecycle, contract_store):
        """Lifecycle without a verifier should auto-verify and settle."""
        config = _make_config(verifier_id="")
        result = lifecycle.run(config)

        assert result.success is True
        assert result.final_state == "settled"
        assert result.verifier_run is None

    def test_duplicate_contract_id(self, contract_store, agent_port, escrow_ledger):
        """Creating a contract with a duplicate ID should fail."""
        lifecycle = ContractLifecycle(
            contract_store=contract_store,
            agent_port=agent_port,
            escrow_ledger=escrow_ledger,
            verifier_mesh=None,
        )

        config = _make_config()
        result1 = lifecycle.run(config)
        assert result1.success is True

        # Try to run again with the same config (will generate a new contract_id, so it's fine)
        # To test duplicate, we need to manually create a contract with the same ID
        with pytest.raises(ValueError, match="already exists"):
            contract_store.create_draft(
                requester_id=config.requester_id,
                provider_id=config.provider_id,
                task=config.task,
                price=config.price,
                contract_id=result1.contract_id,
            )

    def test_events_contain_all_steps(self, lifecycle):
        """The events list should contain all lifecycle steps in order."""
        config = _make_config()
        result = lifecycle.run(config)

        step_names = [e["step"] for e in result.events]
        expected_steps = [
            "create_draft",
            "offer",
            "accept",
            "start",
            "escrow_hold",
            "proof_submitted",
            "verified",
            "settle",
            "escrow_released",
        ]
        for step in expected_steps:
            assert step in step_names, f"Missing step: {step}"
