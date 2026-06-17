"""
Tests for the settlement risk reserve module.
"""

import json
import pytest
from agent_environment_lab.ai_native.settlement_risk_reserve import (
    SettlementRiskReserve,
    RiskAllocation,
    ReserveEvent,
    InvalidRiskTypeError,
    InsufficientReserveError,
    AllocationNotFoundError,
    InvalidStatusTransitionError,
    MissingProofError,
    ReserveNotInitializedError,
)

VALID_PROOF = {"capability": "settlement_risk_reserve.allocate", "grant_id": "g1"}


@pytest.fixture
def reserve():
    r = SettlementRiskReserve(":memory:")
    r.initialize(100.0)
    return r


def test_initialize():
    r = SettlementRiskReserve(":memory:")
    with pytest.raises(ReserveNotInitializedError):
        _ = r.total_reserve
    r.initialize(50.0)
    assert r.total_reserve == 50.0
    assert r.remaining == 50.0
    assert r.allocated == 0.0


def test_allocate_success(reserve):
    alloc = reserve.allocate("dispute", 30.0, proof=VALID_PROOF)
    assert alloc.risk_type == "dispute"
    assert alloc.amount == 30.0
    assert alloc.status == "reserved"
    assert reserve.remaining == 70.0
    assert reserve.allocated == 30.0


def test_allocate_insufficient_reserve(reserve):
    with pytest.raises(InsufficientReserveError):
        reserve.allocate("retry", 101.0, proof=VALID_PROOF)


def test_allocate_missing_proof(reserve):
    with pytest.raises(MissingProofError):
        reserve.allocate("retry", 10.0, proof={})


def test_allocate_invalid_risk_type(reserve):
    with pytest.raises(InvalidRiskTypeError):
        reserve.allocate("invalid_risk", 10.0, proof=VALID_PROOF)


def test_allocate_negative_amount(reserve):
    with pytest.raises(ValueError, match="non-negative"):
        reserve.allocate("compensation", -5.0, proof=VALID_PROOF)


def test_commit_and_release(reserve):
    alloc = reserve.allocate("rollback", 40.0, proof=VALID_PROOF)
    # commit
    committed = reserve.commit(alloc.allocation_id, proof=VALID_PROOF)
    assert committed.status == "committed"
    assert reserve.allocated == 40.0  # still locked
    assert reserve.remaining == 60.0
    # release
    released = reserve.release(committed.allocation_id, proof=VALID_PROOF)
    assert released.status == "released"
    # After release, allocated should drop? But our allocated only sums reserved/committed.
    # So after release, allocated should be 0.
    assert reserve.allocated == 0.0
    assert reserve.remaining == 100.0


def test_refund(reserve):
    alloc = reserve.allocate("verifier_challenge", 20.0, proof=VALID_PROOF)
    committed = reserve.commit(alloc.allocation_id, proof=VALID_PROOF)
    refunded = reserve.refund(committed.allocation_id, proof=VALID_PROOF)
    assert refunded.status == "refunded"
    assert reserve.allocated == 0.0
    assert reserve.remaining == 100.0


def test_revoke_reserved(reserve):
    alloc = reserve.allocate("dispute", 10.0, proof=VALID_PROOF)
    revoked = reserve.revoke(alloc.allocation_id, proof=VALID_PROOF)
    assert revoked.status == "revoked"
    # Revoked should not count toward allocated
    assert reserve.allocated == 0.0
    assert reserve.remaining == 100.0


def test_revoke_committed(reserve):
    alloc = reserve.allocate("retry", 10.0, proof=VALID_PROOF)
    reserve.commit(alloc.allocation_id, proof=VALID_PROOF)
    revoked = reserve.revoke(alloc.allocation_id, proof=VALID_PROOF)
    assert revoked.status == "revoked"
    assert reserve.allocated == 0.0


def test_invalid_transition():
    r = SettlementRiskReserve(":memory:")
    r.initialize(50.0)
    a = r.allocate("failed_delivery", 10.0, proof=VALID_PROOF)
    # commit
    r.commit(a.allocation_id, proof=VALID_PROOF)
    # cannot commit again
    with pytest.raises(InvalidStatusTransitionError):
        r.commit(a.allocation_id, proof=VALID_PROOF)
    # release, then cannot refund
    r.release(a.allocation_id, proof=VALID_PROOF)
    with pytest.raises(InvalidStatusTransitionError):
        r.refund(a.allocation_id, proof=VALID_PROOF)


def test_transition_missing_proof(reserve):
    a = reserve.allocate("compensation", 10.0, proof=VALID_PROOF)
    with pytest.raises(MissingProofError):
        reserve.commit(a.allocation_id, proof={})


def test_allocation_not_found(reserve):
    with pytest.raises(AllocationNotFoundError):
        reserve.require_allocation("nonexistent")


def test_events(reserve):
    a = reserve.allocate("dispute", 10.0, proof=VALID_PROOF)
    reserve.commit(a.allocation_id, proof=VALID_PROOF)
    reserve.release(a.allocation_id, proof=VALID_PROOF)
    evts = reserve.events(a.allocation_id)
    assert len(evts) == 3  # reserved, committed, released
    assert evts[0].to_status == "reserved"
    assert evts[1].to_status == "committed"
    assert evts[2].to_status == "released"


def test_multiple_allocations(reserve):
    a1 = reserve.allocate("dispute", 30.0, proof=VALID_PROOF)
    a2 = reserve.allocate("retry", 20.0, proof=VALID_PROOF)
    assert reserve.remaining == 50.0
    assert reserve.allocated == 50.0
    reserve.commit(a1.allocation_id, proof=VALID_PROOF)
    reserve.release(a1.allocation_id, proof=VALID_PROOF)
    assert reserve.remaining == 80.0


def test_serialization(reserve):
    reserve.allocate("dispute", 10.0, proof=VALID_PROOF)
    d = reserve.to_dict()
    assert d["total_reserve"] == 100.0
    assert d["remaining"] == 90.0
    assert len(d["allocations"]) == 1
    json_str = reserve.to_json()
    back = json.loads(json_str)
    assert back["total_reserve"] == 100.0


def test_list_allocations_filter(reserve):
    a1 = reserve.allocate("dispute", 10.0, proof=VALID_PROOF)
    a2 = reserve.allocate("retry", 5.0, proof=VALID_PROOF)
    disputes = reserve.list_allocations(risk_type="dispute")
    assert len(disputes) == 1
    assert disputes[0].allocation_id == a1.allocation_id
    reserved = reserve.list_allocations(status="reserved")
    assert len(reserved) == 2
    reserve.commit(a1.allocation_id, proof=VALID_PROOF)
    committed = reserve.list_allocations(status="committed")
    assert len(committed) == 1
    assert committed[0].allocation_id == a1.allocation_id


def test_edge_zero_amount(reserve):
    a = reserve.allocate("compensation", 0.0, proof=VALID_PROOF)
    assert a.amount == 0.0
    assert reserve.allocated == 0.0
    assert reserve.remaining == 100.0
    # committing a zero-amount allocation is allowed
    reserve.commit(a.allocation_id, proof=VALID_PROOF)
    assert reserve.allocated == 0.0
    reserve.release(a.allocation_id, proof=VALID_PROOF)
    assert reserve.allocated == 0.0
    assert reserve.remaining == 100.0


def test_allocate_exact_reserve(reserve):
    a = reserve.allocate("rollback", 100.0, proof=VALID_PROOF)
    assert reserve.remaining == 0.0
    assert a.status == "reserved"


def test_commit_then_revoke(reserve):
    a = reserve.allocate("dispute", 20.0, proof=VALID_PROOF)
    reserve.commit(a.allocation_id, proof=VALID_PROOF)
    reserve.revoke(a.allocation_id, proof=VALID_PROOF)
    assert reserve.allocated == 0.0


def test_close(reserve):
    reserve.close()
    # should not raise
