"""Tests for substrate_completeness_score module."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pytest

from agent_environment_lab.ai_native.substrate_completeness_score import (
    SubstrateCompletenessScore,
    compute_substrate_completeness_score,
    AuthorityDeniedError,
    SubstrateCompletenessScoreError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy


# ---------------------------------------------------------------------------
# Minimal stubs for testing (avoid heavy imports)
# ---------------------------------------------------------------------------

class DummyPeerRegistry:
    def __init__(self, cards: Optional[List[Any]] = None):
        self._cards = cards or []

    def list_cards(self) -> List[Any]:
        return self._cards


@dataclass
class DummyRouteDecision:
    accepted: bool = True


class DummyMeshRouter:
    def route(self, request: Any) -> DummyRouteDecision:
        return DummyRouteDecision(accepted=True)


@dataclass
class DummyMoatMetrics:
    ecosystem_readiness: float = 0.0


@dataclass
class DummySecurityScorecard:
    overall_score: float = 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_wallet() -> CapabilityWallet:
    return CapabilityWallet(db_path=":memory:")


def _create_ledger() -> CausalLedger:
    return CausalLedger(db_path=":memory:")


def _issue_scoring_grant(wallet: CapabilityWallet, allowed: bool = True) -> str:
    """Issue a grant that authorises scoring:compute."""
    import json
    grant_id = f"grant-{uuid.uuid4()}"
    actions = ["scoring:compute"] if allowed else ["other:action"]
    # Use wallet internal insert to avoid needing intent_store
    grant_data = {
        "grant_id": grant_id,
        "intent_id": "test_intent",
        "token_id": "tok",
        "subject": "tester",
        "adapter": "test",
        "allowed_actions": actions,
        "granted_capabilities": [],
        "target_ids": ["substrate_completeness_score"],
        "caveats": [],
        "expires_at": "9999-12-31T00:00:00Z",
        "status": "active",
        "parent_grant_id": None,
        "created_at": "2025-01-01T00:00:00Z",
        "metadata": {},
    }
    wallet._conn.execute(
        "INSERT INTO grants VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            grant_data["grant_id"],
            grant_data["intent_id"],
            grant_data["token_id"],
            grant_data["subject"],
            grant_data["adapter"],
            json.dumps(grant_data["allowed_actions"]),
            json.dumps(grant_data["granted_capabilities"]),
            json.dumps(grant_data["target_ids"]),
            json.dumps(grant_data["caveats"]),
            grant_data["expires_at"],
            grant_data["status"],
            grant_data["parent_grant_id"],
            grant_data["created_at"],
            json.dumps(grant_data["metadata"]),
        ),
    )
    wallet._conn.commit()
    return grant_id


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSubstrateCompletenessScore:
    """Success, failure, and edge-case tests."""

    def test_all_components_present_scores_high(self):
        wallet = _create_wallet()
        ledger = _create_ledger()
        grant_id = _issue_scoring_grant(wallet, allowed=True)
        sandbox = CommandSandbox(policy=CommandPolicy(blocked_commands=frozenset(["rm"])))

        peer_reg = DummyPeerRegistry(cards=[1, 2])  # non-empty
        mesh = DummyMeshRouter()

        result = compute_substrate_completeness_score(
            wallet=wallet,
            ledger=ledger,
            grant_id=grant_id,
            command_sandbox=sandbox,
            peer_registry=peer_reg,
            mesh_router=mesh,
            # other components None – will lower coverage but still some
        )

        assert result.overall_score > 0.0
        assert result.coverage > 0.0  # because wallet, ledger, command, peer, mesh are present
        assert result.safety > 0.0  # wallet audit with no findings (empty wallet) -> 1.0
        assert result.human_command > 0.0
        assert result.interoperability == 1.0  # peers >0, routing accepted

        # Ledger should contain an event
        events = list(ledger.replay())
        assert any(
            e.event_type == "substrate_completeness_score.computed"
            for e in events
        )

    def test_missing_grant_id_does_not_record_but_scores_zero_for_safety(self):
        wallet = _create_wallet()
        ledger = _create_ledger()
        sandbox = CommandSandbox(policy=CommandPolicy(blocked_commands=frozenset(["rm"])))

        result = compute_substrate_completeness_score(
            wallet=wallet,
            ledger=ledger,
            grant_id=None,  # no grant
            command_sandbox=sandbox,
        )

        assert result.safety == 0.0  # no grant -> can't compute safety
        assert result.overall_score < 1.0
        events = list(ledger.replay())
        assert len(events) == 0  # no event recorded

    def test_invalid_grant_raises_authority_denied(self):
        wallet = _create_wallet()
        grant_id = _issue_scoring_grant(wallet, allowed=False)  # not scoring:compute

        with pytest.raises(AuthorityDeniedError):
            compute_substrate_completeness_score(
                wallet=wallet,
                ledger=_create_ledger(),
                grant_id=grant_id,
            )

    def test_grant_id_without_wallet_raises_valueerror(self):
        with pytest.raises(ValueError, match="wallet is required"):
            compute_substrate_completeness_score(grant_id="fake", wallet=None)

    def test_all_components_none_returns_zero_scores(self):
        result = compute_substrate_completeness_score()
        assert result.coverage == 0.0
        assert result.integration_depth == 0.0
        assert result.safety == 0.0
        assert result.portability == 0.0
        assert result.interoperability == 0.0
        assert result.human_command == 0.0
        assert result.economic_behavior == 0.0
        assert result.moat == 0.0
        assert result.overall_score == 0.0

    def test_partial_components_scores_proportionally(self):
        wallet = _create_wallet()
        ledger = _create_ledger()
        grant_id = _issue_scoring_grant(wallet, allowed=True)
        # only wallet, ledger, and sandbox present
        sandbox = CommandSandbox(policy=CommandPolicy(blocked_commands=frozenset(["rm"])))

        result = compute_substrate_completeness_score(
            wallet=wallet,
            ledger=ledger,
            grant_id=grant_id,
            command_sandbox=sandbox,
        )

        # coverage should be 3 / 16? Actually we have wallet, ledger, sandbox -> 3 present out of 16 primitive names -> 3/16 ~ 0.1875
        assert 0.0 < result.coverage < 0.5
        # integration depth: only (wallet, ledger) pair is present -> 1/7 ~ 0.1428
        assert 0.0 < result.integration_depth < 0.5
        # safety: wallet audit with no findings -> 1.0
        assert result.safety == 1.0

    def test_safety_downgrades_for_high_risk_findings(self):
        wallet = _create_wallet()
        grant_id = _issue_scoring_grant(wallet, allowed=True)
        # create an active grant with a high-risk action (like "delete")
        import json
        risky_grant_id = f"grant-risky-{uuid.uuid4()}"
        wallet._conn.execute(
            "INSERT INTO grants VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                risky_grant_id,
                "test_intent",
                "tok",
                "tester",
                "test",
                json.dumps(["delete", "scoring:compute"]),  # allowed actions
                json.dumps([]),
                json.dumps(["substrate_completeness_score"]),
                json.dumps([]),
                "9999-12-31T00:00:00Z",
                "active",
                None,
                "2025-01-01T00:00:00Z",
                "{}",
            ),
        )
        wallet._conn.commit()

        result = compute_substrate_completeness_score(
            wallet=wallet,
            grant_id=grant_id,
            ledger=_create_ledger(),
        )
        assert result.safety <= 0.3  # high risk -> 0.3

    def test_serialization_roundtrip(self):
        score = SubstrateCompletenessScore(
            coverage=0.5,
            integration_depth=0.3,
            safety=0.8,
            portability=0.1,
            interoperability=0.9,
            human_command=1.0,
            economic_behavior=0.0,
            moat=0.2,
            evidence={"test": 1},
        )
        data = score.to_dict()
        restored = SubstrateCompletenessScore.from_dict(data)
        assert restored.coverage == 0.5
        assert restored.overall_score == pytest.approx((0.5+0.3+0.8+0.1+0.9+1.0+0.0+0.2)/8)
        assert restored.evidence == {"test": 1}

    def test_moat_metrics_contribute_to_score(self):
        moat = DummyMoatMetrics(ecosystem_readiness=0.75)
        sec = DummySecurityScorecard(overall_score=0.6)
        result = compute_substrate_completeness_score(
            moat_metrics=moat,
            security_scorecard=sec,
        )
        # moat dimension = (0.75 + 0.6) / 2 = 0.675
        assert result.moat == pytest.approx(0.675)
        # other dimensions are 0, so overall = 0.675 / 8 ≈ 0.084375
        assert result.overall_score == pytest.approx(0.675 / 8)

    def test_economic_behavior_scores(self):
        # All three present -> 1.0
        result = compute_substrate_completeness_score(
            agent_market="dummy",
            escrow_ledger="dummy",
            market_clearing_engine="dummy",
        )
        assert result.economic_behavior == 1.0

        # Two present -> 0.6
        result2 = compute_substrate_completeness_score(
            agent_market="dummy",
            escrow_ledger="dummy",
        )
        assert result2.economic_behavior == 0.6

        # One present -> 0.0
        result3 = compute_substrate_completeness_score(agent_market="dummy")
        assert result3.economic_behavior == 0.0
