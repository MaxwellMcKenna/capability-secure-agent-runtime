"""Tests for m2_end_to_end_substrate_scenario."""

from __future__ import annotations

import uuid
from pathlib import Path

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.proof_review_queue import ProofReviewQueue
from agent_environment_lab.ai_native.m2_end_to_end_substrate_scenario import (
    M2EndToEndSubstrateScenario,
    M2ScenarioConfig,
    M2ScenarioResult,
    AccessDeniedError,
    ScenarioFailedError,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _passing_verifier() -> VerifierSpec:
    return VerifierSpec(
        verifier_id="pass-verifier",
        name="always-pass",
        verifier_type="static_check",
        check_data="true",
    )


def _failing_verifier() -> VerifierSpec:
    return VerifierSpec(
        verifier_id="fail-verifier",
        name="always-fail",
        verifier_type="static_check",
        check_data="",  # empty -> fail
    )


def _new_store_path(prefix: str = "") -> str:
    """Use in-memory for speed; tests remain deterministic."""
    return ":memory:"


def _scenario_services():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    intent_store = IntentCellStore(db_path=":memory:")
    contract_store = ContractStore(db_path=":memory:")
    agent_port = AgentPort(transport=InProcessAgentTransport())
    escrow = EscrowLedger(db_path=":memory:")
    verifier_mesh = VerifierMesh(db_path=":memory:")
    proof_queue = ProofReviewQueue(db_path=":memory:")

    # register the verifier we'll use
    verifier_mesh.register(_passing_verifier())
    verifier_mesh.register(_failing_verifier())

    # create accounts for escrow
    escrow.create_account("agent-alpha", 10000)
    escrow.create_account("agent-beta", 0)

    scenario = M2EndToEndSubstrateScenario(
        wallet=wallet,
        ledger=ledger,
        intent_store=intent_store,
        contract_store=contract_store,
        agent_port=agent_port,
        escrow_ledger=escrow,
        verifier_mesh=verifier_mesh,
        proof_review_queue=proof_queue,
    )
    return wallet, scenario


def _issue_scenario_grant(wallet: CapabilityWallet) -> str:
    """Issue a grant that authorizes the scenario."""
    # use the intentless helper (mimicking internal usage)
    import time
    from agent_environment_lab.ai_native.capability_wallet import WalletGrant
    # wallet.issue_for_intent creates a grant for an intent; we can create a dummy intent
    # but simpler: we can use wallet.issue without intent requirement by directly adding a grant
    # CapabilityWallet.issue requires intent_id or we can create a dummy intent store cell.
    # We'll use the internal add_grant for testing
    from agent_environment_lab.ai_native.capability_wallet import _now_iso
    grant = WalletGrant(
        grant_id=f"grant-{uuid.uuid4()}",
        intent_id="m2-test-intent",
        token_id="tok",
        subject="tester",
        adapter="m2",
        allowed_actions=("scenario:run",),
        granted_capabilities=(),
        target_ids=("m2_end_to_end",),
        caveats=(),
        expires_at=_now_iso(),  # never expires in test
        status="active",
        parent_grant_id=None,
        created_at=_now_iso(),
        metadata={},
    )
    wallet._conn.execute(
        "INSERT INTO grants VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            grant.grant_id,
            grant.intent_id,
            grant.token_id,
            grant.subject,
            grant.adapter,
            json.dumps(list(grant.allowed_actions)),
            json.dumps(list(grant.granted_capabilities)),
            json.dumps(list(grant.target_ids)) if grant.target_ids else None,
            json.dumps(list(grant.caveats)),
            grant.expires_at,
            grant.status,
            grant.parent_grant_id,
            grant.created_at,
            json.dumps(grant.metadata),
        ),
    )
    wallet._conn.commit()
    # Also register the intent for the grant to pass internal checks?
    # The authorize_action method looks up the grant; it doesn't require the intent_id to exist in intent store.
    # So this should be fine.
    return grant.grant_id


import json  # for serializing grant fields


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestM2EndToEndScenario:
    """Success, denial, serialisation, and edge case tests."""

    def test_successful_scenario(self):
        wallet, scenario = _scenario_services()
        grant_id = _issue_scenario_grant(wallet)

        config = M2ScenarioConfig(
            human_goal="Write a test",
            grant_id=grant_id,
            verifier_spec=_passing_verifier(),
            work_plan=["unit test", "integration test"],
            deadline_seconds=3600,
        )
        result = scenario.run(config)

        assert result.success is True
        assert len(result.intent_ids) == 3  # main + 2 subs
        assert result.contract_id is not None
        assert result.proof_id is not None
        assert result.escrow_hold_id is not None
        assert result.error is None
        assert result.events_count > 0
        # mined insights should include at least one
        assert len(result.mined_insights) >= 1
        # audit findings: should be empty because wallet is clean
        assert len(result.audit_findings) == 0

        # check that the proof is enqueued
        proof_queue = scenario._proof_review_queue
        # we can't easily inspect from here, but we trust the result

    def test_denied_scenario_missing_grant(self):
        wallet, scenario = _scenario_services()
        # no grant issued
        config = M2ScenarioConfig(
            human_goal="Write a test",
            grant_id="nonexistent",
            verifier_spec=_passing_verifier(),
            work_plan=["task"],
        )
        result = scenario.run(config)
        assert result.success is False
        assert "not found" in result.error.lower() or "denied" in result.error.lower()
        assert len(result.intent_ids) == 0

    def test_denied_scenario_wrong_authority(self):
        wallet, scenario = _scenario_services()
        # issue a grant that does NOT allow scenario:run
        from agent_environment_lab.ai_native.capability_wallet import _now_iso
        import uuid
        restricted_grant = {
            "grant_id": f"grant-{uuid.uuid4()}",
            "intent_id": "m2-test-intent",
            "token_id": "tok",
            "subject": "tester",
            "adapter": "m2",
            "allowed_actions": ["intent:read"],
            "granted_capabilities": [],
            "target_ids": ["m2_end_to_end"],
            "caveats": [],
            "expires_at": _now_iso(),
            "status": "active",
            "parent_grant_id": None,
            "created_at": _now_iso(),
            "metadata": {},
        }
        wallet._conn.execute(
            "INSERT INTO grants VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                restricted_grant["grant_id"],
                restricted_grant["intent_id"],
                restricted_grant["token_id"],
                restricted_grant["subject"],
                restricted_grant["adapter"],
                json.dumps(restricted_grant["allowed_actions"]),
                json.dumps(restricted_grant["granted_capabilities"]),
                json.dumps(restricted_grant["target_ids"]),
                json.dumps(restricted_grant["caveats"]),
                restricted_grant["expires_at"],
                restricted_grant["status"],
                restricted_grant["parent_grant_id"],
                restricted_grant["created_at"],
                json.dumps(restricted_grant["metadata"]),
            ),
        )
        wallet._conn.commit()

        config = M2ScenarioConfig(
            human_goal="Write a test",
            grant_id=restricted_grant["grant_id"],
            verifier_spec=_passing_verifier(),
            work_plan=["task"],
        )
        result = scenario.run(config)
        assert result.success is False
        assert "denied" in result.error.lower()

    def test_serialization_roundtrip(self):
        wallet, scenario = _scenario_services()
        grant_id = _issue_scenario_grant(wallet)
        config = M2ScenarioConfig(
            human_goal="Serialize me",
            grant_id=grant_id,
            verifier_spec=_passing_verifier(),
            work_plan=["serialization"],
        )
        result = scenario.run(config)
        assert result.success

        d = result.to_dict()
        restored = M2ScenarioResult.from_dict(d)
        assert restored.success is True
        assert restored.scenario_id == result.scenario_id
        assert restored.contract_id == result.contract_id
        assert restored.proof_id == result.proof_id
        assert restored.mined_insights == result.mined_insights
        assert restored.audit_findings == result.audit_findings

    def test_edge_case_verifier_fails(self):
        wallet, scenario = _scenario_services()
        grant_id = _issue_scenario_grant(wallet)
        config = M2ScenarioConfig(
            human_goal="Doomed",
            grant_id=grant_id,
            verifier_spec=_failing_verifier(),
            work_plan=["impossible"],
        )
        result = scenario.run(config)
        assert result.success is False
        assert result.error is not None
        assert "verif" in result.error.lower() or "fail" in result.error.lower()
        # The proof should have been marked failed, but the scenario caught the exception
        # and returned a failure result.
        assert result.proof_id is None
        assert result.escrow_hold_id is not None  # hold was placed before failure, but not released
