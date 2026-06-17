"""
Tests for the cost model module (CostEstimate, RiskEstimate, CostModel).
"""

import pytest
from agent_environment_lab.ai_native.cost_model import (
    CostEstimate,
    RiskEstimate,
    CostModel,
)


class TestCostEstimate:
    """Tests for CostEstimate dataclass."""

    def test_default_values(self):
        """CostEstimate should have sensible defaults."""
        est = CostEstimate()
        assert est.compute_cost == 0.0
        assert est.model_cost == 0.0
        assert est.instrument_cost == 0.0
        assert est.total_cost == 0.0
        assert est.currency == "credits"
        assert est.details == {}

    def test_custom_values(self):
        """CostEstimate should accept custom values."""
        est = CostEstimate(
            compute_cost=1.0,
            model_cost=2.0,
            instrument_cost=3.0,
            total_cost=6.0,
            currency="usd",
            details={"key": "value"},
        )
        assert est.compute_cost == 1.0
        assert est.model_cost == 2.0
        assert est.instrument_cost == 3.0
        assert est.total_cost == 6.0
        assert est.currency == "usd"
        assert est.details == {"key": "value"}


class TestRiskEstimate:
    """Tests for RiskEstimate dataclass."""

    def test_default_values(self):
        """RiskEstimate should have sensible defaults."""
        risk = RiskEstimate()
        assert risk.reversibility == 0.0
        assert risk.external_side_effects == 0.0
        assert risk.money_at_risk == 0.0
        assert risk.sensitive_data == 0.0
        assert risk.overall_risk == "low"
        assert risk.details == {}

    def test_custom_values(self):
        """RiskEstimate should accept custom values."""
        risk = RiskEstimate(
            reversibility=0.5,
            external_side_effects=0.3,
            money_at_risk=0.8,
            sensitive_data=0.1,
            overall_risk="medium",
            details={"key": "value"},
        )
        assert risk.reversibility == 0.5
        assert risk.external_side_effects == 0.3
        assert risk.money_at_risk == 0.8
        assert risk.sensitive_data == 0.1
        assert risk.overall_risk == "medium"
        assert risk.details == {"key": "value"}


class TestCostModelEstimateCompute:
    """Tests for CostModel.estimate_compute."""

    def test_zero_seconds(self):
        """Zero seconds should yield zero cost."""
        est = CostModel.estimate_compute(0.0, 1.0)
        assert est.compute_cost == 0.0
        assert est.total_cost == 0.0

    def test_positive_seconds(self):
        """Positive seconds should yield positive cost."""
        est = CostModel.estimate_compute(100.0, 1.0)
        # 100 * 1 * 0.01 = 1.0
        assert est.compute_cost == 1.0
        assert est.total_cost == 1.0

    def test_multiple_cpu_units(self):
        """More CPU units should increase cost."""
        est = CostModel.estimate_compute(10.0, 2.0)
        # 10 * 2 * 0.01 = 0.2
        assert est.compute_cost == 0.2
        assert est.total_cost == 0.2

    def test_negative_seconds_raises(self):
        """Negative seconds should raise ValueError."""
        with pytest.raises(ValueError, match="seconds must be non-negative"):
            CostModel.estimate_compute(-1.0, 1.0)

    def test_zero_cpu_units_raises(self):
        """Zero cpu_units should raise ValueError."""
        with pytest.raises(ValueError, match="cpu_units must be positive"):
            CostModel.estimate_compute(1.0, 0.0)

    def test_negative_cpu_units_raises(self):
        """Negative cpu_units should raise ValueError."""
        with pytest.raises(ValueError, match="cpu_units must be positive"):
            CostModel.estimate_compute(1.0, -1.0)

    def test_deterministic(self):
        """Same inputs should produce same output."""
        est1 = CostModel.estimate_compute(50.0, 1.5)
        est2 = CostModel.estimate_compute(50.0, 1.5)
        assert est1.compute_cost == est2.compute_cost
        assert est1.total_cost == est2.total_cost
        assert est1.details == est2.details


class TestCostModelEstimateModel:
    """Tests for CostModel.estimate_model."""

    def test_zero_tokens(self):
        """Zero tokens should yield zero cost."""
        est = CostModel.estimate_model(0, 0, 0.002)
        assert est.model_cost == 0.0
        assert est.total_cost == 0.0

    def test_positive_tokens(self):
        """Positive tokens should yield positive cost."""
        est = CostModel.estimate_model(500, 500, 0.002)
        # (500+500)/1000 * 0.002 = 0.002
        assert est.model_cost == 0.002
        assert est.total_cost == 0.002

    def test_custom_rate(self):
        """Custom rate should affect cost."""
        est = CostModel.estimate_model(1000, 0, 0.001)
        # 1000/1000 * 0.001 = 0.001
        assert est.model_cost == 0.001

    def test_negative_tokens_in_raises(self):
        """Negative tokens_in should raise ValueError."""
        with pytest.raises(ValueError, match="tokens_in must be non-negative"):
            CostModel.estimate_model(-1, 0, 0.002)

    def test_negative_tokens_out_raises(self):
        """Negative tokens_out should raise ValueError."""
        with pytest.raises(ValueError, match="tokens_out must be non-negative"):
            CostModel.estimate_model(0, -1, 0.002)

    def test_negative_rate_raises(self):
        """Negative rate should raise ValueError."""
        with pytest.raises(ValueError, match="rate must be positive"):
            CostModel.estimate_model(0, 0, -0.001)

    def test_zero_rate_raises(self):
        """Zero rate should raise ValueError."""
        with pytest.raises(ValueError, match="rate must be positive"):
            CostModel.estimate_model(0, 0, 0.0)

    def test_deterministic(self):
        """Same inputs should produce same output."""
        est1 = CostModel.estimate_model(100, 200, 0.003)
        est2 = CostModel.estimate_model(100, 200, 0.003)
        assert est1.model_cost == est2.model_cost
        assert est1.total_cost == est2.total_cost
        assert est1.details == est2.details


class TestCostModelEstimateInstrument:
    """Tests for CostModel.estimate_instrument."""

    def test_none_manifest(self):
        """None manifest should yield zero cost."""
        est = CostModel.estimate_instrument(None)
        assert est.instrument_cost == 0.0
        assert est.total_cost == 0.0

    def test_empty_manifest(self):
        """Empty manifest should yield zero cost."""
        est = CostModel.estimate_instrument({})
        assert est.instrument_cost == 0.0
        assert est.total_cost == 0.0

    def test_cost_model_field_number(self):
        """cost_model field as number should be used."""
        manifest = {"cost_model": 5.0}
        est = CostModel.estimate_instrument(manifest)
        assert est.instrument_cost == 5.0
        assert est.total_cost == 5.0

    def test_cost_model_field_string(self):
        """cost_model field as string should be parsed."""
        manifest = {"cost_model": "3.5"}
        est = CostModel.estimate_instrument(manifest)
        assert est.instrument_cost == 3.5
        assert est.total_cost == 3.5

    def test_cost_field_fallback(self):
        """cost field should be used if cost_model is empty."""
        manifest = {"cost": 2.0}
        est = CostModel.estimate_instrument(manifest)
        assert est.instrument_cost == 2.0
        assert est.total_cost == 2.0

    def test_cost_model_precedence(self):
        """cost_model should take precedence over cost."""
        manifest = {"cost_model": 10.0, "cost": 5.0}
        est = CostModel.estimate_instrument(manifest)
        assert est.instrument_cost == 10.0
        assert est.total_cost == 10.0

    def test_invalid_cost_model_string(self):
        """Invalid cost_model string should fallback to cost."""
        manifest = {"cost_model": "invalid", "cost": 1.5}
        est = CostModel.estimate_instrument(manifest)
        assert est.instrument_cost == 1.5
        assert est.total_cost == 1.5

    def test_deterministic(self):
        """Same inputs should produce same output."""
        manifest = {"cost_model": 7.5}
        est1 = CostModel.estimate_instrument(manifest)
        est2 = CostModel.estimate_instrument(manifest)
        assert est1.instrument_cost == est2.instrument_cost
        assert est1.total_cost == est2.total_cost
        assert est1.details == est2.details


class TestCostModelCombine:
    """Tests for CostModel.combine."""

    def test_empty_list(self):
        """Empty list should yield zero costs."""
        combined = CostModel.combine([])
        assert combined.compute_cost == 0.0
        assert combined.model_cost == 0.0
        assert combined.instrument_cost == 0.0
        assert combined.total_cost == 0.0
        assert combined.details["num_estimates"] == 0

    def test_single_estimate(self):
        """Single estimate should be returned as-is."""
        est = CostEstimate(compute_cost=1.0, total_cost=1.0)
        combined = CostModel.combine([est])
        assert combined.compute_cost == 1.0
        assert combined.total_cost == 1.0
        assert combined.details["num_estimates"] == 1

    def test_multiple_estimates(self):
        """Multiple estimates should be summed."""
        est1 = CostEstimate(compute_cost=1.0, model_cost=2.0, total_cost=3.0)
        est2 = CostEstimate(compute_cost=4.0, instrument_cost=5.0, total_cost=9.0)
        combined = CostModel.combine([est1, est2])
        assert combined.compute_cost == 5.0
        assert combined.model_cost == 2.0
        assert combined.instrument_cost == 5.0
        assert combined.total_cost == 12.0
        assert combined.details["num_estimates"] == 2

    def test_deterministic(self):
        """Same inputs should produce same output."""
        est1 = CostEstimate(compute_cost=1.0, total_cost=1.0)
        est2 = CostEstimate(model_cost=2.0, total_cost=2.0)
        combined1 = CostModel.combine([est1, est2])
        combined2 = CostModel.combine([est1, est2])
        assert combined1.total_cost == combined2.total_cost
        assert combined1.details == combined2.details


class TestCostModelEstimateRisk:
    """Tests for CostModel.estimate_risk."""

    def test_all_zero(self):
        """All zero factors should yield low risk."""
        risk = CostModel.estimate_risk(0.0, 0.0, 0.0, 0.0)
        assert risk.reversibility == 0.0
        assert risk.external_side_effects == 0.0
        assert risk.money_at_risk == 0.0
        assert risk.sensitive_data == 0.0
        assert risk.overall_risk == "low"

    def test_low_risk(self):
        """Low weighted sum should yield low risk."""
        risk = CostModel.estimate_risk(0.1, 0.1, 0.1, 0.1)
        # weighted sum = 0.1*0.3 + 0.1*0.3 + 0.1*0.2 + 0.1*0.2 = 0.1
        assert risk.overall_risk == "low"

    def test_medium_risk(self):
        """Medium weighted sum should yield medium risk."""
        risk = CostModel.estimate_risk(0.5, 0.5, 0.5, 0.5)
        # weighted sum = 0.5*0.3 + 0.5*0.3 + 0.5*0.2 + 0.5*0.2 = 0.5
        assert risk.overall_risk == "medium"

    def test_high_risk(self):
        """High weighted sum should yield high risk."""
        risk = CostModel.estimate_risk(1.0, 1.0, 1.0, 1.0)
        # weighted sum = 1.0*0.3 + 1.0*0.3 + 1.0*0.2 + 1.0*0.2 = 1.0
        assert risk.overall_risk == "high"

    def test_boundary_low_medium(self):
        """Boundary at 0.33 should be medium."""
        # reversibility=1.0, others=0.0 => 1.0*0.3 = 0.3 -> low
        risk = CostModel.estimate_risk(1.0, 0.0, 0.0, 0.0)
        assert risk.overall_risk == "low"
        # reversibility=1.0, external=0.1 => 1.0*0.3 + 0.1*0.3 = 0.33 -> medium
        risk = CostModel.estimate_risk(1.0, 0.1, 0.0, 0.0)
        assert risk.overall_risk == "medium"

    def test_boundary_medium_high(self):
        """Boundary at 0.66 should be high."""
        # reversibility=1.0, external=1.0, money=0.3 => 1.0*0.3+1.0*0.3+0.3*0.2 = 0.66 -> high
        risk = CostModel.estimate_risk(1.0, 1.0, 0.3, 0.0)
        assert risk.overall_risk == "high"

    def test_invalid_reversibility_raises(self):
        """Invalid reversibility should raise ValueError."""
        with pytest.raises(ValueError, match="reversibility must be between 0.0 and 1.0"):
            CostModel.estimate_risk(-0.1, 0.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="reversibility must be between 0.0 and 1.0"):
            CostModel.estimate_risk(1.1, 0.0, 0.0, 0.0)

    def test_invalid_external_side_effects_raises(self):
        """Invalid external_side_effects should raise ValueError."""
        with pytest.raises(ValueError, match="external_side_effects must be between 0.0 and 1.0"):
            CostModel.estimate_risk(0.0, -0.1, 0.0, 0.0)

    def test_invalid_money_at_risk_raises(self):
        """Invalid money_at_risk should raise ValueError."""
        with pytest.raises(ValueError, match="money_at_risk must be between 0.0 and 1.0"):
            CostModel.estimate_risk(0.0, 0.0, 1.5, 0.0)

    def test_invalid_sensitive_data_raises(self):
        """Invalid sensitive_data should raise ValueError."""
        with pytest.raises(ValueError, match="sensitive_data must be between 0.0 and 1.0"):
            CostModel.estimate_risk(0.0, 0.0, 0.0, -0.01)

    def test_deterministic(self):
        """Same inputs should produce same output."""
        risk1 = CostModel.estimate_risk(0.2, 0.3, 0.4, 0.5)
        risk2 = CostModel.estimate_risk(0.2, 0.3, 0.4, 0.5)
        assert risk1.overall_risk == risk2.overall_risk
        assert risk1.details == risk2.details
