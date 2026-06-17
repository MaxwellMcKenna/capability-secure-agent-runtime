"""
Tests for learning ROI benchmarks: memory, routing, and instrument evolution ROI.
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.learning_roi_benchmarks import (
    LearningDomain,
    LearningROIBenchmark,
    LearningROIResult,
    InvalidDomainError,
    InsufficientAuthorityError,
    default_cost_fn,
    default_benefit_fn,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_event(
    event_id: str,
    event_type: str,
    actor_id: str = "test_actor",
    intent_id: str = "test_intent",
    object_ref: str = "",
    authority_ref: str = "",
    timestamp: str = "",
    passed: bool | None = None,
    evidence: dict | None = None,
    metadata: dict | None = None,
) -> CausalEvent:
    """Create a minimal CausalEvent for tests."""
    return CausalEvent(
        event_id=event_id,
        event_type=event_type,
        actor_id=actor_id,
        intent_id=intent_id,
        object_ref=object_ref,
        authority_ref=authority_ref,
        timestamp=timestamp,
        passed=passed,
        evidence=evidence or {},
        metadata=metadata or {},
    )


@pytest.fixture
def ledger():
    """Return an in-memory CausalLedger."""
    return CausalLedger(db_path=":memory:")


# ---------------------------------------------------------------------------
# Default cost / benefit functions
# ---------------------------------------------------------------------------


def test_default_cost_fn_evidence():
    ev = make_event("1", "x", evidence={"cost": 5.0})
    assert default_cost_fn(ev) == 5.0


def test_default_cost_fn_metadata_fallback():
    ev = make_event("2", "x", evidence={}, metadata={"cost": 3.0})
    assert default_cost_fn(ev) == 3.0


def test_default_cost_fn_default():
    ev = make_event("3", "x")
    assert default_cost_fn(ev) == 1.0


def test_default_benefit_fn_passed():
    ev = make_event("4", "x", passed=True)
    assert default_benefit_fn(ev) == 1.0


def test_default_benefit_fn_failed():
    ev = make_event("5", "x", passed=False)
    assert default_benefit_fn(ev) == 0.0


def test_default_benefit_fn_unknown():
    ev = make_event("6", "x", passed=None)
    assert default_benefit_fn(ev) == 0.0


# ---------------------------------------------------------------------------
# Core ROI computation
# ---------------------------------------------------------------------------


class TestMemoryROI:
    def test_positive_roi(self, ledger):
        # Investments: two memory writes, costing 2 each
        ledger.append_event(
            make_event(
                "i1", "memory_write", timestamp="2025-01-01T10:00:00Z",
                evidence={"cost": 2.0}
            )
        )
        ledger.append_event(
            make_event(
                "i2", "memory_write", timestamp="2025-01-01T10:05:00Z",
                evidence={"cost": 2.0}
            )
        )
        # Outcomes: three instrument runs after investments, all passed, benefit 1 each
        ledger.append_event(
            make_event(
                "o1", "instrument_run", timestamp="2025-01-01T10:10:00Z",
                passed=True
            )
        )
        ledger.append_event(
            make_event(
                "o2", "instrument_run", timestamp="2025-01-01T10:15:00Z",
                passed=True
            )
        )
        ledger.append_event(
            make_event(
                "o3", "instrument_run", timestamp="2025-01-01T10:20:00Z",
                passed=True
            )
        )

        bench = LearningROIBenchmark(ledger)
        result = bench.compute_roi(LearningDomain.MEMORY.value)

        assert result.total_investment_cost == 4.0
        assert result.total_outcome_benefit == 3.0
        assert result.investment_count == 2
        assert result.outcome_count == 3
        assert result.roi == pytest.approx((3.0 - 4.0) / 4.0)  # -0.25

    def test_outcome_before_investment_excluded(self, ledger):
        # Outcome happens before any investment – should not count in benefit
        ledger.append_event(
            make_event(
                "o_early", "instrument_run", timestamp="2025-01-01T08:00:00Z",
                passed=True
            )
        )
        ledger.append_event(
            make_event(
                "i_late", "memory_write", timestamp="2025-01-01T10:00:00Z",
                evidence={"cost": 10.0}
            )
        )
        ledger.append_event(
            make_event(
                "o_late", "instrument_run", timestamp="2025-01-01T10:10:00Z",
                passed=True
            )
        )

        bench = LearningROIBenchmark(ledger)
        result = bench.compute_roi(LearningDomain.MEMORY.value)

        # Only the late outcome counts
        assert result.total_outcome_benefit == 1.0
        assert result.total_investment_cost == 10.0
        assert result.roi == pytest.approx((1.0 - 10.0) / 10.0)

    def test_no_investments_zero_roi(self, ledger):
        ledger.append_event(
            make_event("o1", "instrument_run", timestamp="2025-01-01T09:00:00Z",
                        passed=True)
        )
        bench = LearningROIBenchmark(ledger)
        result = bench.compute_roi(LearningDomain.MEMORY.value)
        assert result.roi == 0.0
        assert result.total_investment_cost == 0.0
        # benefit is zero because no learning investment, but we still could count outcomes... default code counts outcomes after first investment, and since there are none, benefit=0.
        assert result.total_outcome_benefit == 0.0


class TestRoutingROI:
    def test_positive_roi(self, ledger):
        # Investment: route decisions
        ledger.append_event(
            make_event("r1", "route_decision", timestamp="2025-02-01T12:00:00Z",
                        evidence={"cost": 1.5})
        )
        # Outcome: route resolved successfully
        ledger.append_event(
            make_event("r_out", "route_resolved", timestamp="2025-02-01T12:05:00Z",
                        passed=True)
        )
        bench = LearningROIBenchmark(ledger)
        result = bench.compute_roi(LearningDomain.ROUTING.value)
        assert result.roi == pytest.approx((1.0 - 1.5) / 1.5)  # -0.333...


class TestInstrumentEvolutionROI:
    def test_positive_roi(self, ledger):
        # Investment: evolution run cost 5.0
        ledger.append_event(
            make_event("ev1", "evolution_run", timestamp="2025-03-01T08:00:00Z",
                        evidence={"cost": 5.0})
        )
        # Outcomes: instrument runs all passed
        ledger.append_event(
            make_event("ir1", "instrument_run", timestamp="2025-03-01T08:10:00Z",
                        passed=True)
        )
        ledger.append_event(
            make_event("ir2", "instrument_run", timestamp="2025-03-01T08:20:00Z",
                        passed=True)
        )
        ledger.append_event(
            make_event("ir3", "instrument_run", timestamp="2025-03-01T08:30:00Z",
                        passed=True)
        )
        ledger.append_event(
            make_event("ir4", "instrument_run", timestamp="2025-03-01T08:30:00Z",
                        passed=True)
        )
        bench = LearningROIBenchmark(ledger)
        result = bench.compute_roi(LearningDomain.INSTRUMENT_EVOLUTION.value)
        assert result.total_investment_cost == 5.0
        assert result.total_outcome_benefit == 4.0
        assert result.roi == pytest.approx((4.0 - 5.0) / 5.0)


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


def test_invalid_domain(ledger):
    bench = LearningROIBenchmark(ledger)
    with pytest.raises(InvalidDomainError, match="unknown"):
        bench.compute_roi("unknown")


def test_require_authority_proof_missing(ledger):
    bench = LearningROIBenchmark(ledger)
    with pytest.raises(InsufficientAuthorityError):
        bench.compute_roi(LearningDomain.MEMORY.value,
                           require_authority_proof="")


def test_require_authority_proof_valid(ledger):
    bench = LearningROIBenchmark(ledger)
    # Should not raise when proof string is non-empty
    result = bench.compute_roi(LearningDomain.MEMORY.value,
                                require_authority_proof="ok")
    assert result is not None


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_result_to_dict_from_dict_roundtrip():
    result = LearningROIResult(
        domain="memory",
        total_investment_cost=10.0,
        total_outcome_benefit=15.0,
        investment_count=2,
        outcome_count=3,
        metadata={"key": "value"},
    )
    d = result.to_dict()
    r2 = LearningROIResult.from_dict(d)
    assert r2.domain == "memory"
    assert r2.total_investment_cost == 10.0
    assert r2.total_outcome_benefit == 15.0
    assert r2.investment_count == 2
    assert r2.outcome_count == 3
    assert r2.roi == 0.5
    assert r2.metadata == {"key": "value"}


def test_result_roi_calculation():
    # ROI = (15 - 10) / 10 = 0.5
    result = LearningROIResult(
        domain="memory",
        total_investment_cost=10.0,
        total_outcome_benefit=15.0,
        investment_count=1,
        outcome_count=1,
    )
    assert result.roi == 0.5


def test_result_zero_cost_roi_zero():
    result = LearningROIResult(
        domain="memory",
        total_investment_cost=0.0,
        total_outcome_benefit=100.0,
        investment_count=0,
        outcome_count=1,
    )
    assert result.roi == 0.0


# ---------------------------------------------------------------------------
# Policy checks
# ---------------------------------------------------------------------------


def test_policy_check_blocks_computation(ledger):
    def deny(_domain: str, _meta: dict) -> None:
        from agent_environment_lab.ai_native.learning_roi_benchmarks import PolicyDeniedError
        raise PolicyDeniedError("blocked by test")

    bench = LearningROIBenchmark(ledger)
    bench.add_policy_check(deny)
    with pytest.raises(PolicyDeniedError, match="blocked by test"):
        bench.compute_roi(LearningDomain.MEMORY.value)


def test_benchmark_all_returns_three_results(ledger):
    bench = LearningROIBenchmark(ledger)
    results = bench.benchmark_all()
    assert set(results.keys()) == {
        LearningDomain.MEMORY.value,
        LearningDomain.ROUTING.value,
        LearningDomain.INSTRUMENT_EVOLUTION.value,
    }
    for res in results.values():
        assert isinstance(res, LearningROIResult)
