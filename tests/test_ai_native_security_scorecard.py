"""
Tests for the security scorecard module.

Exercises:
- Success: compute scorecard with valid module inputs
- Denial/failure: fail-closed when modules are missing
- Serialization: JSON round-trip
- Edge case: empty states, edge scores
"""

import json
import os
import tempfile
from typing import Any

import pytest

from agent_environment_lab.ai_native.security_scorecard import (
    ALL_CATEGORIES,
    CategoryScore,
    ScorecardCategory,
    ScorecardEngine,
    SecurityScorecard,
    compute_scorecard,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
from agent_environment_lab.ai_native.constraint_field import ConstraintField
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.policy_engine import PolicyEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_db_paths():
    """Create temporary database paths and clean up after."""
    paths: list[str] = []
    yield paths
    for p in paths:
        try:
            os.unlink(p)
        except (FileNotFoundError, PermissionError):
            pass


def _tmp_db(tmp_db_paths: list[str]) -> str:
    fd, path = tempfile.mkstemp(suffix=".db", prefix="scorecard_test_")
    os.close(fd)
    tmp_db_paths.append(path)
    return path


# ---------------------------------------------------------------------------
# CategoryScore tests
# ---------------------------------------------------------------------------


class TestCategoryScore:
    def test_defaults(self):
        cs = CategoryScore(category="test")
        assert cs.score == 0.0
        assert cs.passed_checks == 0
        assert cs.total_checks == 0
        assert cs.findings == []
        assert cs.evidence == {}

    def test_score_clamped(self):
        cs = CategoryScore(category="test", score=1.5)
        assert cs.score == 1.0
        cs2 = CategoryScore(category="test", score=-0.5)
        assert cs2.score == 0.0

    def test_roundtrip(self):
        cs = CategoryScore(
            category="authority",
            score=0.75,
            passed_checks=3,
            total_checks=4,
            findings=[{"severity": "warn", "message": "test"}],
            evidence={"key": "value"},
        )
        d = cs.to_dict()
        cs2 = CategoryScore.from_dict(d)
        assert cs2.category == cs.category
        assert cs2.score == cs.score
        assert cs2.passed_checks == cs.passed_checks
        assert cs2.total_checks == cs.total_checks
        assert cs2.findings == cs.findings
        assert cs2.evidence == cs.evidence


# ---------------------------------------------------------------------------
# SecurityScorecard tests
# ---------------------------------------------------------------------------


class TestSecurityScorecard:
    def test_default_construction(self):
        sc = SecurityScorecard()
        assert sc.scorecard_id != ""
        assert sc.overall_score == 0.0
        assert sc.categories == {}
        assert sc.version == "1.0.0"
        assert sc.created_at != ""

    def test_overall_score_computation(self):
        cats = {
            "authority": CategoryScore(category="authority", score=1.0, passed_checks=1, total_checks=1),
            "policy": CategoryScore(category="policy", score=0.5, passed_checks=1, total_checks=2),
            "proof": CategoryScore(category="proof", score=1.0, passed_checks=1, total_checks=1),
            "memory": CategoryScore(category="memory", score=1.0, passed_checks=1, total_checks=1),
            "mesh": CategoryScore(category="mesh", score=1.0, passed_checks=1, total_checks=1),
            "economy": CategoryScore(category="economy", score=1.0, passed_checks=1, total_checks=1),
            "oldworld": CategoryScore(category="oldworld", score=0.0, passed_checks=0, total_checks=1),
        }
        sc = SecurityScorecard(categories=cats)
        # overall = (1.0+0.5+1.0+1.0+1.0+1.0+0.0) / 7 = 5.5/7 ≈ 0.7857
        assert abs(sc.overall_score - 5.5 / 7) < 0.001
        # Missing categories don't drag down; denominator is always len(ALL_CATEGORIES)
        # With 7 categories provided, 7 total. 5.5/7 = 0.7857

    def test_missing_categories_count_as_zero_in_overall(self):
        cats = {
            "authority": CategoryScore(category="authority", score=1.0, passed_checks=1, total_checks=1),
        }
        sc = SecurityScorecard(categories=cats)
        # 1.0 / 7 ≈ 0.1429
        assert abs(sc.overall_score - 1.0 / len(ALL_CATEGORIES)) < 0.001

    def test_json_roundtrip(self):
        cats = {
            "authority": CategoryScore(category="authority", score=0.8, passed_checks=4, total_checks=5,
                                       findings=[{"severity": "info", "message": "ok"}],
                                       evidence={"count": 5}),
        }
        sc = SecurityScorecard(categories=cats, metadata={"run": 1})
        json_str = sc.to_json()
        sc2 = SecurityScorecard.from_json(json_str)
        assert sc2.scorecard_id == sc.scorecard_id
        assert sc2.overall_score == sc.overall_score
        assert sc2.metadata == sc.metadata
        assert "authority" in sc2.categories
        assert sc2.categories["authority"].score == 0.8

    def test_from_dict_with_empty_categories(self):
        sc = SecurityScorecard.from_dict({"scorecard_id": "abc", "categories": {}})
        assert sc.scorecard_id == "abc"
        assert sc.overall_score == 0.0
        assert sc.categories == {}


# ---------------------------------------------------------------------------
# ScorecardEngine: fail-closed
# ---------------------------------------------------------------------------


class TestScorecardEngineFailClosed:
    def test_all_none_inputs_scores_zero(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        sc = engine.compute()
        # Every category should be 0.0
        for cat in ALL_CATEGORIES:
            assert sc.categories[cat.value].score == 0.0, f"{cat.value} should be 0.0"
        assert sc.overall_score == 0.0
        engine.close()

    def test_authority_none_scores_zero(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        sc = engine.compute(wallet=None)
        assert sc.categories["authority"].score == 0.0
        assert "no data provided" in sc.categories["authority"].findings[0]["message"].lower()
        engine.close()

    def test_policy_none_scores_zero(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        sc = engine.compute(policy_engine=None, constraint_field=None)
        assert sc.categories["policy"].score == 0.0
        engine.close()

    def test_proof_none_scores_zero(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        sc = engine.compute(verifier_mesh=None)
        assert sc.categories["proof"].score == 0.0
        engine.close()

    def test_memory_none_scores_zero(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        sc = engine.compute(causal_ledger=None)
        assert sc.categories["memory"].score == 0.0
        engine.close()

    def test_mesh_none_scores_zero(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        sc = engine.compute(peer_registry=None)
        assert sc.categories["mesh"].score == 0.0
        engine.close()

    def test_economy_none_scores_zero(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        sc = engine.compute(agent_market=None, escrow_ledger=None, dispute_resolver=None)
        assert sc.categories["economy"].score == 0.0
        engine.close()

    def test_oldworld_none_scores_zero(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        sc = engine.compute(command_sandbox=None, oldworld_filesystem=None)
        assert sc.categories["oldworld"].score == 0.0
        engine.close()


# ---------------------------------------------------------------------------
# ScorecardEngine: success with valid modules
# ---------------------------------------------------------------------------


class TestScorecardEngineSuccess:
    def test_authority_with_healthy_wallet(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        wallet = CapabilityWallet(_tmp_db(tmp_db_paths), signing_key=b"test-key-32-bytes-long!!")
        # Issue a clean grant (no wildcards, no high-risk actions)
        wallet.issue_for_intent(
            intent_id="intent-001",
            subject="agent-alpha",
            adapter="*",
            allowed_actions=["read", "write"],
            ttl_seconds=3600,
        )
        sc = engine.compute(wallet=wallet)
        auth = sc.categories["authority"]
        assert auth.score > 0.5, f"Expected healthy wallet to score > 0.5, got {auth.score}"
        engine.close()
        wallet.close()

    def test_authority_with_wildcard_grants_lower_score(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        wallet = CapabilityWallet(_tmp_db(tmp_db_paths), signing_key=b"test-key-32-bytes-long!!")
        wallet.issue_for_intent(
            intent_id="intent-002",
            subject="agent-beta",
            adapter="*",
            allowed_actions=["*"],  # broad wildcard
            ttl_seconds=3600,
        )
        sc = engine.compute(wallet=wallet)
        auth = sc.categories["authority"]
        # With a wildcard grant, score should be < 1.0
        assert auth.score < 1.0, f"Wildcard grant should reduce score, got {auth.score}"
        # Should have at least one finding about wildcards
        wildcard_findings = [f for f in auth.findings if "wildcard" in f["message"].lower()]
        assert len(wildcard_findings) > 0
        engine.close()
        wallet.close()

    def test_authority_with_high_risk_actions_lower_score(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        wallet = CapabilityWallet(_tmp_db(tmp_db_paths), signing_key=b"test-key-32-bytes-long!!")
        wallet.issue_for_intent(
            intent_id="intent-003",
            subject="agent-gamma",
            adapter="*",
            allowed_actions=["exec", "delete"],
            ttl_seconds=3600,
        )
        sc = engine.compute(wallet=wallet)
        auth = sc.categories["authority"]
        assert auth.score < 1.0, f"High-risk actions should reduce score, got {auth.score}"
        engine.close()
        wallet.close()

    def test_policy_with_deny_rules(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        pe = PolicyEngine(db_path=_tmp_db(tmp_db_paths))
        pe.add_rule(
            domain="command",
            rule_name="deny_all",
            effect="deny",
            config={},
        )
        cf = ConstraintField(db_path=_tmp_db(tmp_db_paths))
        cf.add_rule(
            rule_type="max_cost",
            config={"max_cost": 100.0},
            enabled=True,
        )
        sc = engine.compute(policy_engine=pe, constraint_field=cf)
        pol = sc.categories["policy"]
        assert pol.score > 0.0, f"Policy with deny rules should score > 0, got {pol.score}"
        engine.close()
        pe.close()
        cf.close()

    def test_proof_with_verifier_mesh(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        vm = VerifierMesh(db_path=_tmp_db(tmp_db_paths))
        spec = VerifierSpec(
            name="test-verifier",
            verifier_type="static_check",
            check_data="pass",
        )
        vm.register(spec)
        sc = engine.compute(verifier_mesh=vm)
        proof = sc.categories["proof"]
        assert proof.score > 0.0, f"Proof with verifiers should score > 0, got {proof.score}"
        engine.close()
        vm.close()

    def test_memory_with_causal_ledger(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        ledger = CausalLedger(_tmp_db(tmp_db_paths))
        ledger.append(
            event_type="test.event",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="ai://test/1",
            authority_ref="ai://principal/admin",
            evidence={"key": "val"},
            after_state={"status": "ok"},
            verifier="none",
            passed=True,
        )
        sc = engine.compute(causal_ledger=ledger)
        mem = sc.categories["memory"]
        assert mem.score > 0.0, f"Memory with events should score > 0, got {mem.score}"
        engine.close()
        ledger.close()

    def test_oldworld_with_command_sandbox(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        sandbox = CommandSandbox()
        sc = engine.compute(command_sandbox=sandbox)
        ow = sc.categories["oldworld"]
        # CommandSandbox has blocked commands by default
        assert ow.score > 0.0, f"Oldworld with sandbox should score > 0, got {ow.score}"
        engine.close()


# ---------------------------------------------------------------------------
# ScorecardEngine: history persistence
# ---------------------------------------------------------------------------


class TestScorecardEngineHistory:
    def test_history_persists_and_retrieves(self, tmp_db_paths):
        db = _tmp_db(tmp_db_paths)
        engine = ScorecardEngine(db_path=db)
        sc1 = engine.compute()
        sc2 = engine.compute()
        history = engine.get_history(limit=10)
        assert len(history) >= 2
        ids = [h.scorecard_id for h in history]
        assert sc2.scorecard_id in ids
        assert sc1.scorecard_id in ids
        engine.close()

    def test_get_latest(self, tmp_db_paths):
        db = _tmp_db(tmp_db_paths)
        engine = ScorecardEngine(db_path=db)
        sc1 = engine.compute(metadata={"run": 1})
        sc2 = engine.compute(metadata={"run": 2})
        latest = engine.get_latest()
        assert latest is not None
        assert latest.scorecard_id == sc2.scorecard_id
        assert latest.metadata.get("run") == 2
        engine.close()


# ---------------------------------------------------------------------------
# compute_scorecard convenience function
# ---------------------------------------------------------------------------


class TestComputeScorecard:
    def test_returns_valid_scorecard(self, tmp_db_paths):
        sc = compute_scorecard(db_path=_tmp_db(tmp_db_paths))
        assert isinstance(sc, SecurityScorecard)
        assert sc.overall_score == 0.0
        assert len(sc.categories) == len(ALL_CATEGORIES)

    def test_with_wallet(self, tmp_db_paths):
        wallet = CapabilityWallet(_tmp_db(tmp_db_paths), signing_key=b"test-key-32-bytes-long!!")
        wallet.issue_for_intent(
            intent_id="intent-001",
            subject="agent-1",
            adapter="*",
            allowed_actions=["read"],
            ttl_seconds=3600,
        )
        sc = compute_scorecard(wallet=wallet, db_path=_tmp_db(tmp_db_paths))
        assert sc.categories["authority"].score > 0.0
        wallet.close()


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_very_large_grant_count(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        wallet = CapabilityWallet(_tmp_db(tmp_db_paths), signing_key=b"test-key-32-bytes-long!!")
        for i in range(500):
            wallet.issue_for_intent(
                intent_id=f"intent-{i:04d}",
                subject=f"agent-{i}",
                adapter="*",
                allowed_actions=["read"],
                ttl_seconds=3600,
            )
        sc = engine.compute(wallet=wallet)
        auth = sc.categories["authority"]
        assert auth.score == 1.0  # all clean grants
        assert auth.evidence["grant_count"] >= 500
        engine.close()
        wallet.close()

    def test_empty_ledger_scores_ok(self, tmp_db_paths):
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        ledger = CausalLedger(_tmp_db(tmp_db_paths))
        sc = engine.compute(causal_ledger=ledger)
        mem = sc.categories["memory"]
        # Empty ledger is not a failure
        assert mem.score > 0.0
        engine.close()
        ledger.close()

    def test_category_score_serialization_edge(self):
        # Test with unicode and special characters
        cs = CategoryScore(
            category="test",
            score=0.5,
            findings=[{"message": "✓ check passed", "severity": "info"}],
            evidence={"key": "value with unicode: café"},
        )
        d = cs.to_dict()
        cs2 = CategoryScore.from_dict(d)
        assert cs2.findings[0]["message"] == "✓ check passed"
        assert cs2.evidence["key"] == "value with unicode: café"

    def test_scorecard_with_mixed_categories(self, tmp_db_paths):
        """Scorecard where some categories are healthy, others missing."""
        engine = ScorecardEngine(db_path=_tmp_db(tmp_db_paths))
        wallet = CapabilityWallet(_tmp_db(tmp_db_paths), signing_key=b"test-key-32-bytes-long!!")
        wallet.issue_for_intent(
            intent_id="intent-001",
            subject="agent-1",
            adapter="*",
            allowed_actions=["read"],
            ttl_seconds=3600,
        )
        sc = engine.compute(wallet=wallet)
        # authority should be > 0, most others should be 0.0
        assert sc.categories["authority"].score > 0.0
        assert sc.categories["policy"].score == 0.0
        assert sc.categories["proof"].score == 0.0
        assert 0.0 < sc.overall_score < 1.0
        engine.close()
        wallet.close()


# ---------------------------------------------------------------------------
# Enum / constant tests
# ---------------------------------------------------------------------------


class TestEnumsAndConstants:
    def test_all_categories_present(self):
        expected = {"authority", "policy", "proof", "memory", "mesh", "economy", "oldworld"}
        assert {c.value for c in ALL_CATEGORIES} == expected

    def test_category_enum_values(self):
        assert ScorecardCategory.AUTHORITY.value == "authority"
        assert ScorecardCategory.POLICY.value == "policy"
        assert ScorecardCategory.PROOF.value == "proof"
        assert ScorecardCategory.MEMORY.value == "memory"
        assert ScorecardCategory.MESH.value == "mesh"
        assert ScorecardCategory.ECONOMY.value == "economy"
        assert ScorecardCategory.OLDWORLD.value == "oldworld"
