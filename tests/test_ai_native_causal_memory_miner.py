"""
Tests for CausalMemoryMiner.
"""

import tempfile
import os
from dataclasses import dataclass

import pytest

from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner, MinedInsight


def _make_ledger() -> CausalLedger:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    tmp.close()
    ledger = CausalLedger(tmp.name)
    # Store path for cleanup
    ledger._db_path = tmp.name
    return ledger


def _cleanup_ledger(ledger: CausalLedger) -> None:
    path = ledger._db_path
    ledger.close()
    if os.path.exists(path):
        os.unlink(path)


class TestCausalMemoryMiner:
    def test_mine_failures_empty(self) -> None:
        ledger = _make_ledger()
        try:
            miner = CausalMemoryMiner(ledger)
            insights = miner.mine_failures()
            assert insights == []
        finally:
            _cleanup_ledger(ledger)

    def test_mine_failures_no_repeats(self) -> None:
        ledger = _make_ledger()
        try:
            ledger.append("test", "actor1", "intent1", "obj1", "auth1", passed=False)
            miner = CausalMemoryMiner(ledger)
            insights = miner.mine_failures()
            assert insights == []
        finally:
            _cleanup_ledger(ledger)

    def test_mine_failures_repeated(self) -> None:
        ledger = _make_ledger()
        try:
            ledger.append("test", "actor1", "intent1", "obj1", "auth1", passed=False)
            ledger.append("test", "actor1", "intent2", "obj2", "auth1", passed=False)
            miner = CausalMemoryMiner(ledger)
            insights = miner.mine_failures()
            assert len(insights) == 1
            insight = insights[0]
            assert insight.insight_type == "failure_pattern"
            assert insight.count == 2
            assert insight.details["event_type"] == "test"
            assert insight.details["actor_id"] == "actor1"
        finally:
            _cleanup_ledger(ledger)

    def test_mine_successes_empty(self) -> None:
        ledger = _make_ledger()
        try:
            miner = CausalMemoryMiner(ledger)
            insights = miner.mine_successes()
            assert insights == []
        finally:
            _cleanup_ledger(ledger)

    def test_mine_successes_best_instrument(self) -> None:
        ledger = _make_ledger()
        try:
            ledger.append("type_a", "actor1", "intent1", "obj1", "auth1", passed=True)
            ledger.append("type_a", "actor2", "intent2", "obj2", "auth1", passed=True)
            ledger.append("type_b", "actor1", "intent3", "obj3", "auth1", passed=True)
            miner = CausalMemoryMiner(ledger)
            insights = miner.mine_successes()
            # Should have best_instrument (type_a with 2) and best_agent (actor1 with 2)
            instrument_insights = [i for i in insights if i.insight_type == "best_instrument"]
            agent_insights = [i for i in insights if i.insight_type == "best_agent"]
            assert len(instrument_insights) == 1
            assert instrument_insights[0].label == "Best instrument: type_a"
            assert instrument_insights[0].count == 2
            assert len(agent_insights) == 1
            assert agent_insights[0].label == "Best agent: actor1"
            assert agent_insights[0].count == 2
        finally:
            _cleanup_ledger(ledger)

    def test_mine_authority_denials_empty(self) -> None:
        ledger = _make_ledger()
        try:
            miner = CausalMemoryMiner(ledger)
            insights = miner.mine_authority_denials()
            assert insights == []
        finally:
            _cleanup_ledger(ledger)

    def test_mine_authority_denials_found(self) -> None:
        ledger = _make_ledger()
        try:
            ledger.append("deny", "actor1", "intent1", "obj1", "auth_x", passed=False)
            ledger.append("denied", "actor2", "intent2", "obj2", "auth_y", passed=False)
            ledger.append("deny", "actor1", "intent3", "obj3", "auth_x", passed=False)
            miner = CausalMemoryMiner(ledger)
            insights = miner.mine_authority_denials()
            assert len(insights) == 2
            auth_x_insights = [i for i in insights if i.details["authority_ref"] == "auth_x"]
            auth_y_insights = [i for i in insights if i.details["authority_ref"] == "auth_y"]
            assert len(auth_x_insights) == 1
            assert auth_x_insights[0].count == 2
            assert len(auth_y_insights) == 1
            assert auth_y_insights[0].count == 1
        finally:
            _cleanup_ledger(ledger)

    def test_summarize_combines_all(self) -> None:
        ledger = _make_ledger()
        try:
            ledger.append("test", "actor1", "intent1", "obj1", "auth1", passed=False)
            ledger.append("test", "actor1", "intent2", "obj2", "auth1", passed=False)
            ledger.append("type_a", "actor1", "intent3", "obj3", "auth1", passed=True)
            ledger.append("type_a", "actor2", "intent4", "obj4", "auth1", passed=True)
            ledger.append("deny", "actor3", "intent5", "obj5", "auth_z", passed=False)
            miner = CausalMemoryMiner(ledger)
            insights = miner.summarize()
            # Expect: 1 failure, 2 successes (best_instrument, best_agent), 1 authority_denial
            assert len(insights) == 4
            types = {i.insight_type for i in insights}
            assert types == {"failure_pattern", "best_instrument", "best_agent", "authority_denial"}
        finally:
            _cleanup_ledger(ledger)
