"""
Tests for the economy CLI module.

Covers:
- Market views (listings, events)
- Contract views (list, get, events, proofs)
- Escrow views (account)
- Dispute views (get)
- Reputation views (score, history)
- Error cases (missing data, invalid IDs)
- CLI argument parsing
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.economy_cli import (
    main,
    cmd_market_listings,
    cmd_market_events,
    cmd_contract_list,
    cmd_contract_get,
    cmd_contract_events,
    cmd_contract_proofs,
    cmd_escrow_account,
    cmd_dispute_get,
    cmd_reputation_score,
    cmd_reputation_history,
)
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation import ReputationLedger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def data_dir() -> Generator[str, None, None]:
    """Create a temporary data directory with initialized databases."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    # Cleanup
    for f in Path(tmpdir).glob("*.db"):
        f.unlink()
    os.rmdir(tmpdir)


@pytest.fixture
def populated_data_dir(data_dir: str) -> str:
    """Create a data directory with sample data."""
    root = data_dir

    # Market
    market = AgentMarket(str(Path(root) / "market.db"))
    listing = market.create_listing(
        seller_id="agent_seller_1",
        affordance_name="code_review",
        description="Review Python code for bugs and style issues.",
        price=50.0,
        currency="FCT",
        required_capabilities=["code_review", "python"],
        verifier="verifier_alpha",
    )
    market.place_bid(listing.listing_id, "agent_buyer_1", price=50.0)
    market.close()

    # Contracts
    store = ContractStore(str(Path(root) / "contracts.db"))
    contract = store.create_draft(
        requester_id="agent_buyer_1",
        provider_id="agent_seller_1",
        task="Review PR #42",
        price=50.0,
        verifier="verifier_alpha",
    )
    store.offer(contract.contract_id)
    store.accept(contract.contract_id)
    store.start(contract.contract_id)
    store.submit_proof(contract.contract_id, {"result": "all_clear"}, passed=True)
    store.mark_verified(contract.contract_id)
    store.settle(contract.contract_id)
    store.close()

    # Escrow
    escrow = EscrowLedger(str(Path(root) / "escrow.db"))
    escrow.create_account("agent_buyer_1", balance=1000)
    escrow.create_account("agent_seller_1", balance=0)
    escrow.hold("agent_buyer_1", "agent_seller_1", 50, "contract-1")
    escrow.close()

    # Disputes
    resolver = DisputeResolver(str(Path(root) / "disputes.db"))
    case = resolver.open_case(
        ref="contract-1",
        claimant="agent_buyer_1",
        respondent="agent_seller_1",
        claim="Work was not completed as specified",
        evidence=["Screenshot of incomplete work"],
    )
    resolver.resolve(case.case_id, outcome="claimant_wins", reason="Evidence supports claimant", release_to="agent_buyer_1")
    resolver.close()

    # Reputation
    ledger = ReputationLedger(str(Path(root) / "reputation.db"))
    ledger.record("agent_seller_1", "contract.completed", 10.0, evidence="Completed code review", subject_ref="contract-1")
    ledger.record("agent_seller_1", "contract.completed", 5.0, evidence="Another successful review", subject_ref="contract-2")
    ledger.record("agent_seller_1", "dispute.lost", -3.0, evidence="Dispute resolved against seller", subject_ref="dispute-1")
    ledger.close()

    return root


# ---------------------------------------------------------------------------
# Helper: create a Namespace-like object
# ---------------------------------------------------------------------------


class FakeArgs:
    """Simulate argparse.Namespace for testing command functions directly."""
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


# ---------------------------------------------------------------------------
# Market tests
# ---------------------------------------------------------------------------


class TestMarketListings:
    def test_list_all(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, status=None, seller=None)
        result = cmd_market_listings(args)
        assert result["count"] >= 1
        assert any(l["affordance_name"] == "code_review" for l in result["listings"])

    def test_list_by_status(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, status="active", seller=None)
        result = cmd_market_listings(args)
        assert all(l["status"] == "active" for l in result["listings"])

    def test_list_by_seller(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, status=None, seller="agent_seller_1")
        result = cmd_market_listings(args)
        assert all(l["seller_id"] == "agent_seller_1" for l in result["listings"])

    def test_list_empty(self, data_dir: str) -> None:
        args = FakeArgs(root=data_dir, status=None, seller=None)
        result = cmd_market_listings(args)
        assert result["count"] == 0
        assert result["listings"] == []


class TestMarketEvents:
    def test_events_for_listing(self, populated_data_dir: str) -> None:
        # Get a listing ID first
        market = AgentMarket(str(Path(populated_data_dir) / "market.db"))
        listings = market.list_listings()
        market.close()
        assert len(listings) > 0
        listing_id = listings[0].listing_id

        args = FakeArgs(root=populated_data_dir, listing_id=listing_id)
        result = cmd_market_events(args)
        assert result["listing_id"] == listing_id
        assert result["count"] >= 1

    def test_events_nonexistent_listing(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, listing_id="nonexistent")
        result = cmd_market_events(args)
        assert "error" in result


# ---------------------------------------------------------------------------
# Contract tests
# ---------------------------------------------------------------------------


class TestContractList:
    def test_list_all(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, state=None)
        result = cmd_contract_list(args)
        assert result["count"] >= 1
        assert any(c["task"] == "Review PR #42" for c in result["contracts"])

    def test_list_by_state(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, state="settled")
        result = cmd_contract_list(args)
        assert all(c["state"] == "settled" for c in result["contracts"])

    def test_list_empty(self, data_dir: str) -> None:
        args = FakeArgs(root=data_dir, state=None)
        result = cmd_contract_list(args)
        assert result["count"] == 0


class TestContractGet:
    def test_get_existing(self, populated_data_dir: str) -> None:
        store = ContractStore(str(Path(populated_data_dir) / "contracts.db"))
        contracts = store.list()
        store.close()
        assert len(contracts) > 0
        contract_id = contracts[0].contract_id

        args = FakeArgs(root=populated_data_dir, contract_id=contract_id)
        result = cmd_contract_get(args)
        assert result["contract_id"] == contract_id
        assert result["task"] == "Review PR #42"
        assert result["state"] == "settled"

    def test_get_nonexistent(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, contract_id="nonexistent")
        result = cmd_contract_get(args)
        assert "error" in result


class TestContractEvents:
    def test_events_existing(self, populated_data_dir: str) -> None:
        store = ContractStore(str(Path(populated_data_dir) / "contracts.db"))
        contracts = store.list()
        store.close()
        assert len(contracts) > 0
        contract_id = contracts[0].contract_id

        args = FakeArgs(root=populated_data_dir, contract_id=contract_id)
        result = cmd_contract_events(args)
        assert result["contract_id"] == contract_id
        assert result["count"] >= 1

    def test_events_nonexistent(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, contract_id="nonexistent")
        result = cmd_contract_events(args)
        assert "error" in result


class TestContractProofs:
    def test_proofs_existing(self, populated_data_dir: str) -> None:
        store = ContractStore(str(Path(populated_data_dir) / "contracts.db"))
        contracts = store.list()
        store.close()
        assert len(contracts) > 0
        contract_id = contracts[0].contract_id

        args = FakeArgs(root=populated_data_dir, contract_id=contract_id)
        result = cmd_contract_proofs(args)
        assert result["contract_id"] == contract_id
        assert result["count"] >= 1
        assert any(p["passed"] is True for p in result["proofs"])

    def test_proofs_nonexistent(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, contract_id="nonexistent")
        result = cmd_contract_proofs(args)
        assert "error" in result


# ---------------------------------------------------------------------------
# Escrow tests
# ---------------------------------------------------------------------------


class TestEscrowAccount:
    def test_account_exists(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, agent_id="agent_buyer_1")
        result = cmd_escrow_account(args)
        assert result["agent_id"] == "agent_buyer_1"
        assert result["balance"] >= 0

    def test_account_nonexistent(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, agent_id="nonexistent_agent")
        result = cmd_escrow_account(args)
        assert "error" in result


# ---------------------------------------------------------------------------
# Dispute tests
# ---------------------------------------------------------------------------


class TestDisputeGet:
    def test_get_existing(self, populated_data_dir: str) -> None:
        resolver = DisputeResolver(str(Path(populated_data_dir) / "disputes.db"))
        # We need to find a case ID; we know one was created in the fixture
        # Since DisputeResolver doesn't have a list method, we use a known pattern
        # For this test, we'll just verify the function works with a valid case
        # by creating a new one and querying it
        case = resolver.open_case(
            ref="test-ref",
            claimant="test_claimant",
            respondent="test_respondent",
            claim="Test claim",
        )
        resolver.close()

        args = FakeArgs(root=populated_data_dir, case_id=case.case_id)
        result = cmd_dispute_get(args)
        assert result["case_id"] == case.case_id
        assert result["claimant"] == "test_claimant"
        assert result["respondent"] == "test_respondent"
        assert result["claim"] == "Test claim"

    def test_get_nonexistent(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, case_id="nonexistent")
        result = cmd_dispute_get(args)
        assert "error" in result


# ---------------------------------------------------------------------------
# Reputation tests
# ---------------------------------------------------------------------------


class TestReputationScore:
    def test_score_existing(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, agent_id="agent_seller_1")
        result = cmd_reputation_score(args)
        assert result["agent_id"] == "agent_seller_1"
        assert "score" in result
        assert "summary" in result
        # agent_seller_1 has 10 + 5 - 3 = 12
        assert result["score"] == 12.0

    def test_score_nonexistent(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, agent_id="nonexistent_agent")
        result = cmd_reputation_score(args)
        assert result["agent_id"] == "nonexistent_agent"
        assert result["score"] == 0.0


class TestReputationHistory:
    def test_history_existing(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, agent_id="agent_seller_1")
        result = cmd_reputation_history(args)
        assert result["agent_id"] == "agent_seller_1"
        assert result["count"] == 3
        assert any(h["event_type"] == "contract.completed" for h in result["history"])
        assert any(h["event_type"] == "dispute.lost" for h in result["history"])

    def test_history_nonexistent(self, populated_data_dir: str) -> None:
        args = FakeArgs(root=populated_data_dir, agent_id="nonexistent_agent")
        result = cmd_reputation_history(args)
        assert result["agent_id"] == "nonexistent_agent"
        assert result["count"] == 0
        assert result["history"] == []


# ---------------------------------------------------------------------------
# CLI argument parsing tests
# ---------------------------------------------------------------------------


class TestCLIEntryPoint:
    def test_market_listings(self, populated_data_dir: str) -> None:
        exit_code = main([
            "--root", populated_data_dir,
            "market", "listings",
        ])
        assert exit_code == 0

    def test_market_listings_with_filters(self, populated_data_dir: str) -> None:
        exit_code = main([
            "--root", populated_data_dir,
            "market", "listings",
            "--status", "active",
            "--seller", "agent_seller_1",
        ])
        assert exit_code == 0

    def test_market_events(self, populated_data_dir: str) -> None:
        # Get a listing ID
        market = AgentMarket(str(Path(populated_data_dir) / "market.db"))
        listings = market.list_listings()
        market.close()
        assert len(listings) > 0
        listing_id = listings[0].listing_id

        exit_code = main([
            "--root", populated_data_dir,
            "market", "events",
            "--listing-id", listing_id,
        ])
        assert exit_code == 0

    def test_contract_list(self, populated_data_dir: str) -> None:
        exit_code = main([
            "--root", populated_data_dir,
            "contract", "list",
        ])
        assert exit_code == 0

    def test_contract_get(self, populated_data_dir: str) -> None:
        store = ContractStore(str(Path(populated_data_dir) / "contracts.db"))
        contracts = store.list()
        store.close()
        assert len(contracts) > 0
        contract_id = contracts[0].contract_id

        exit_code = main([
            "--root", populated_data_dir,
            "contract", "get",
            "--contract-id", contract_id,
        ])
        assert exit_code == 0

    def test_contract_events(self, populated_data_dir: str) -> None:
        store = ContractStore(str(Path(populated_data_dir) / "contracts.db"))
        contracts = store.list()
        store.close()
        assert len(contracts) > 0
        contract_id = contracts[0].contract_id

        exit_code = main([
            "--root", populated_data_dir,
            "contract", "events",
            "--contract-id", contract_id,
        ])
        assert exit_code == 0

    def test_contract_proofs(self, populated_data_dir: str) -> None:
        store = ContractStore(str(Path(populated_data_dir) / "contracts.db"))
        contracts = store.list()
        store.close()
        assert len(contracts) > 0
        contract_id = contracts[0].contract_id

        exit_code = main([
            "--root", populated_data_dir,
            "contract", "proofs",
            "--contract-id", contract_id,
        ])
        assert exit_code == 0

    def test_escrow_account(self, populated_data_dir: str) -> None:
        exit_code = main([
            "--root", populated_data_dir,
            "escrow", "account",
            "--agent-id", "agent_buyer_1",
        ])
        assert exit_code == 0

    def test_dispute_get(self, populated_data_dir: str) -> None:
        # Create a case to get a valid ID
        resolver = DisputeResolver(str(Path(populated_data_dir) / "disputes.db"))
        case = resolver.open_case(
            ref="cli-test",
            claimant="cli_claimant",
            respondent="cli_respondent",
            claim="CLI test claim",
        )
        resolver.close()

        exit_code = main([
            "--root", populated_data_dir,
            "dispute", "get",
            "--case-id", case.case_id,
        ])
        assert exit_code == 0

    def test_reputation_score(self, populated_data_dir: str) -> None:
        exit_code = main([
            "--root", populated_data_dir,
            "reputation", "score",
            "--agent-id", "agent_seller_1",
        ])
        assert exit_code == 0

    def test_reputation_history(self, populated_data_dir: str) -> None:
        exit_code = main([
            "--root", populated_data_dir,
            "reputation", "history",
            "--agent-id", "agent_seller_1",
        ])
        assert exit_code == 0

    def test_nonexistent_domain(self, populated_data_dir: str) -> None:
        exit_code = main([
            "--root", populated_data_dir,
            "nonexistent", "list",
        ])
        assert exit_code == 1

    def test_nonexistent_command(self, populated_data_dir: str) -> None:
        exit_code = main([
            "--root", populated_data_dir,
            "market", "nonexistent",
        ])
        assert exit_code == 1

    def test_missing_required_argument(self, populated_data_dir: str) -> None:
        """Test that missing required arguments produce an error exit code."""
        # This will fail at argparse level, which calls sys.exit(2)
        with pytest.raises(SystemExit) as exc_info:
            main([
                "--root", populated_data_dir,
                "contract", "get",
                # missing --contract-id
            ])
        assert exc_info.value.code == 2

    def test_empty_data_dir(self, data_dir: str) -> None:
        """Test that commands work with an empty data directory."""
        exit_code = main([
            "--root", data_dir,
            "market", "listings",
        ])
        assert exit_code == 0

    def test_json_output_format(self, populated_data_dir: str, capsys: Any) -> None:
        """Test that output is valid JSON."""
        exit_code = main([
            "--root", populated_data_dir,
            "market", "listings",
        ])
        assert exit_code == 0
        captured = capsys.readouterr()
        output = json.loads(captured.out)
        assert "listings" in output
        assert "count" in output


# ---------------------------------------------------------------------------
# Error case tests
# ---------------------------------------------------------------------------


class TestErrorCases:
    def test_missing_root_directory(self) -> None:
        """Test that a non-existent root directory is handled gracefully."""
        exit_code = main([
            "--root", "/nonexistent/path",
            "market", "listings",
        ])
        # The backend will create the DB file in the non-existent directory,
        # which will fail. The error should be caught and returned as JSON.
        assert exit_code == 1

    def test_invalid_agent_id_for_escrow(self, populated_data_dir: str) -> None:
        """Test that querying a non-existent escrow account returns an error."""
        args = FakeArgs(root=populated_data_dir, agent_id="")
        result = cmd_escrow_account(args)
        assert "error" in result

    def test_invalid_case_id_for_dispute(self, populated_data_dir: str) -> None:
        """Test that querying a non-existent dispute case returns an error."""
        args = FakeArgs(root=populated_data_dir, case_id="")
        result = cmd_dispute_get(args)
        assert "error" in result

    def test_contract_list_with_invalid_state(self, populated_data_dir: str) -> None:
        """Test that filtering by an invalid state returns empty results."""
        args = FakeArgs(root=populated_data_dir, state="invalid_state")
        result = cmd_contract_list(args)
        assert result["count"] == 0
        assert result["contracts"] == []

    def test_market_listings_with_invalid_seller(self, populated_data_dir: str) -> None:
        """Test that filtering by a non-existent seller returns empty results."""
        args = FakeArgs(root=populated_data_dir, status=None, seller="nonexistent_seller")
        result = cmd_market_listings(args)
        assert result["count"] == 0
        assert result["listings"] == []
