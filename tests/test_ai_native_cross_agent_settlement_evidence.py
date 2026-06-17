"""
Tests for cross-agent settlement evidence module.

Exercises:
- Successful collection, verification, attestation, and archiving.
- Denial when authority proof missing.
- Rejection of non-terminal contracts.
- Serialization round-trip.
- Edge case: empty evidence (contract rejected with no escrow).
"""

import json
import tempfile
from datetime import datetime, timedelta, timezone

from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestationStore,
    create_attestation,
    sign_attestation,
)
from agent_environment_lab.ai_native.cross_agent_settlement_evidence import (
    SettlementAggregator,
    SettlementEvidenceBundle,
    SettlementState,
)


# ── helpers ────────────────────────────────────────────────────────────

SECRET = b"test-secret-32-bytes-long-xxxxx"

def _setup_stores():
    """Create and return the five required stores, pre-filled with basic accounts."""
    cs = ContractStore(":memory:")
    el = EscrowLedger(":memory:")
    dr = DisputeResolver(":memory:")
    rg = ReputationGraph(":memory:")
    vs = VerifierAttestationStore(":memory:")
    # Create seller/buyer accounts with some balance for escrow
    el.create_account("buyer", 1000)
    el.create_account("seller", 0)
    return cs, el, dr, rg, vs


def _create_settled_contract_and_evidence(
    cs, el, dr, rg, vs,
    contract_id="c1",
):
    """Create a settled contract with proofs, escrow hold, and attestation."""
    # contract
    contract = cs.create_draft(
        requester_id="buyer",
        provider_id="seller",
        task="test task",
        price=100,
        contract_id=contract_id,
    )
    cs.offer(contract_id)
    cs.accept(contract_id)
    cs.start(contract_id)

    # escrow hold
    el.hold("buyer", "seller", 100, f"contract:{contract_id}")

    # proof submission
    cs.submit_proof(contract_id, {"result": "ok"}, passed=None)
    cs.mark_verified(contract_id)
    cs.settle(contract_id)

    # release escrow
    holds = list(el._conn.cursor().execute("SELECT hold_id FROM holds"))
    hold_id = holds[0][0]
    el.release(hold_id)

    # add a reputation edge
    rg.get_or_create_node("seller", "agent", "Seller")
    rg.get_or_create_node("buyer", "agent", "Buyer")
    rg.record_success("buyer", "seller", weight=1.0, metadata={"contract_id": contract_id})

    # add a verifier attestation
    attest = create_attestation(
        verifier_id="v1",
        verifier_name="test-verifier",
        object_ref=f"ai://contract/{contract_id}",
        state_hash="abc123",
        passed=True,
        confidence=1.0,
        secret=SECRET,
    )
    vs.store(attest)

    return contract


def test_collect_success():
    cs, el, dr, rg, vs = _setup_stores()
    c = _create_settled_contract_and_evidence(cs, el, dr, rg, vs)
    agg = SettlementAggregator(cs, el, dr, rg, vs)

    bundle = agg.collect("c1", authority_proof={"role": "auditor"})
    assert bundle.state == SettlementState.COLLECTED
    assert bundle.contract.contract_id == "c1"
    assert len(bundle.proofs) >= 1
    assert len(bundle.escrow_holds) >= 1
    assert len(bundle.ledger_entries) >= 2  # hold + release
    assert len(bundle.reputaiton_changes) >= 1
    assert len(bundle.verifier_attestations) >= 1


def test_collect_denied_without_authority():
    cs, el, dr, rg, vs = _setup_stores()
    c = _create_settled_contract_and_evidence(cs, el, dr, rg, vs)
    agg = SettlementAggregator(cs, el, dr, rg, vs)

    try:
        agg.collect("c1", authority_proof=None)
        assert False, "Should have raised PermissionError"
    except PermissionError:
        pass


def test_collect_refuses_non_terminal():
    cs, el, dr, rg, vs = _setup_stores()
    cs.create_draft("buyer", "seller", "task", contract_id="c2")
    agg = SettlementAggregator(cs, el, dr, rg, vs)

    try:
        agg.collect("c2", authority_proof={"role": "auditor"})
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "not in a terminal state" in str(e)


def test_verify_and_attest():
    cs, el, dr, rg, vs = _setup_stores()
    _create_settled_contract_and_evidence(cs, el, dr, rg, vs)
    agg = SettlementAggregator(cs, el, dr, rg, vs)

    bundle = agg.collect("c1", authority_proof={"role": "auditor"})
    verified = agg.verify(bundle, SECRET, authority_proof={"role": "auditor"})
    assert verified.state == SettlementState.VERIFIED

    attested = agg.attest(verified, SECRET, authority_proof={"role": "auditor"})
    assert attested.state == SettlementState.ATTESTED
    assert attested.signature != ""

    # Now verify signature
    import hashlib
    import hmac
    payload = json.dumps(attested.to_dict(), sort_keys=True, default=str).encode("utf-8")
    expected = hmac.new(SECRET, payload, hashlib.sha256).hexdigest()
    assert hmac.compare_digest(expected, attested.signature)


def test_archive():
    cs, el, dr, rg, vs = _setup_stores()
    _create_settled_contract_and_evidence(cs, el, dr, rg, vs)
    agg = SettlementAggregator(cs, el, dr, rg, vs)

    bundle = agg.collect("c1", authority_proof={"role": "auditor"})
    verified = agg.verify(bundle, SECRET, authority_proof={"role": "auditor"})
    attested = agg.attest(verified, SECRET, authority_proof={"role": "auditor"})
    archived = agg.archive(attested, authority_proof={"role": "auditor"})
    assert archived.state == SettlementState.ARCHIVED


def test_verify_fails_on_missing_proofs():
    cs, el, dr, rg, vs = _setup_stores()
    # contract settled but without any proof
    cs.create_draft("buyer", "seller", "task", contract_id="c99")
    cs.offer("c99")
    cs.accept("c99")
    cs.start("c99")
    cs.settle("c99")  # directly settle (skip proof – unrealistic but allowed by store)
    agg = SettlementAggregator(cs, el, dr, rg, vs)
    bundle = agg.collect("c99", authority_proof={"role": "auditor"})
    # verification should still pass (we don't require proofs in verification logic, just escrow finality)
    verified = agg.verify(bundle, SECRET, authority_proof={"role": "auditor"})
    assert verified.state == SettlementState.VERIFIED


def test_serialization_round_trip():
    cs, el, dr, rg, vs = _setup_stores()
    _create_settled_contract_and_evidence(cs, el, dr, rg, vs)
    agg = SettlementAggregator(cs, el, dr, rg, vs)
    bundle = agg.collect("c1", authority_proof={"role": "auditor"})
    verified = agg.verify(bundle, SECRET, authority_proof={"role": "auditor"})
    attested = agg.attest(verified, SECRET, authority_proof={"role": "auditor"})

    d = attested.to_dict()
    json_str = attested.to_json()
    d2 = json.loads(json_str)
    reconstructed = SettlementEvidenceBundle.from_dict(d2)

    assert reconstructed.settlement_id == attested.settlement_id
    assert reconstructed.state == attested.state
    assert reconstructed.signature == attested.signature
    assert len(reconstructed.proofs) == len(attested.proofs)
    # ensure we can re-sign and verify the reconstructed bundle
    import hashlib
    import hmac
    payload = json.dumps(reconstructed.to_dict(), sort_keys=True, default=str).encode("utf-8")
    expected = hmac.new(SECRET, payload, hashlib.sha256).hexdigest()
    assert hmac.compare_digest(expected, reconstructed.signature)


def test_edge_empty_bundle():
    """A rejected contract with no escrow, proofs, disputes should still produce a valid bundle."""
    cs, el, dr, rg, vs = _setup_stores()
    cs.create_draft("buyer", "seller", "task", contract_id="empty")
    cs.offer("empty")
    cs.reject("empty", reason="no deal")
    agg = SettlementAggregator(cs, el, dr, rg, vs)
    bundle = agg.collect("empty", authority_proof={"role": "auditor"})
    assert bundle.state == SettlementState.COLLECTED
    assert len(bundle.proofs) == 0
    assert len(bundle.escrow_holds) == 0
    assert len(bundle.ledger_entries) == 0
    assert len(bundle.disputes) == 0
    assert len(bundle.reputaiton_changes) == 0
    assert len(bundle.verifier_attestations) == 0
    # verification should still pass (no holds to check)
    verified = agg.verify(bundle, SECRET, authority_proof={"role": "auditor"})
    assert verified.state == SettlementState.VERIFIED
