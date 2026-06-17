"""
Tests for compliance exports module.
"""

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pytest

from agent_environment_lab.ai_native.compliance_exports import (
    EXPORT_FORMATS,
    AuthorityExportRow,
    EventExportRow,
    ProofExportRow,
    ContractExportRow,
    LineageExportRow,
    ExportManifest,
    ComplianceExportError,
    UnsupportedFormatError,
    ExportPolicyError,
    export_authority,
    export_events,
    export_proofs,
    export_contracts,
    export_lineage,
    export_all,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.proof_model import Proof, ProofState, create_proof


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_wallet() -> CapabilityWallet:
    return CapabilityWallet(":memory:")


def _make_ledger() -> CausalLedger:
    return CausalLedger(":memory:")


def _make_contract_store() -> ContractStore:
    return ContractStore(":memory:")


def _make_proofs() -> List[Proof]:
    p1 = create_proof(claim="commit verification passed", metadata={"verifier": "mesh"})
    p1.start_verification()
    p1.mark_passed()
    p2 = create_proof(claim="settlement proof", metadata={"verifier": "escrow"})
    p2.start_verification()
    p2.mark_failed()
    return [p1, p2]


# ---------------------------------------------------------------------------
# Tests for export_authority
# ---------------------------------------------------------------------------


class TestExportAuthority:
    def test_export_json(self) -> None:
        wallet = _make_wallet()
        grant = wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read", "write"],
        )
        result = export_authority(
            wallet=wallet,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert isinstance(data, list)
        assert len(data) == 1
        row = data[0]
        assert row["grant_id"] == grant.grant_id
        assert row["intent_id"] == "intent-1"
        assert row["subject"] == "agent-1"
        assert row["adapter"] == "filesystem"
        assert row["status"] == "active"

    def test_export_csv(self) -> None:
        wallet = _make_wallet()
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read"],
        )
        result = export_authority(
            wallet=wallet,
            fmt="csv",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        assert "grant_id" in result
        assert "intent-1" in result
        assert result.count("\n") >= 2  # header + at least one row

    def test_export_jsonl(self) -> None:
        wallet = _make_wallet()
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read"],
        )
        result = export_authority(
            wallet=wallet,
            fmt="jsonl",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        lines = [l for l in result.strip().split("\n") if l]
        assert len(lines) == 1
        row = json.loads(lines[0])
        assert row["intent_id"] == "intent-1"

    def test_export_empty(self) -> None:
        wallet = _make_wallet()
        result = export_authority(
            wallet=wallet,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert data == []

    def test_export_filter_by_intent(self) -> None:
        wallet = _make_wallet()
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read"],
        )
        wallet.issue_for_intent(
            intent_id="intent-2",
            subject="agent-2",
            adapter="network",
            allowed_actions=["connect"],
        )
        result = export_authority(
            wallet=wallet,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
            intent_id="intent-1",
        )
        data = json.loads(result)
        assert len(data) == 1
        assert data[0]["intent_id"] == "intent-1"

    def test_export_filter_by_status(self) -> None:
        wallet = _make_wallet()
        g1 = wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read"],
        )
        wallet.revoke(g1.grant_id)
        wallet.issue_for_intent(
            intent_id="intent-2",
            subject="agent-2",
            adapter="network",
            allowed_actions=["connect"],
        )
        result = export_authority(
            wallet=wallet,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
            status="active",
        )
        data = json.loads(result)
        assert len(data) == 1
        assert data[0]["status"] == "active"

    def test_unsupported_format(self) -> None:
        wallet = _make_wallet()
        with pytest.raises(UnsupportedFormatError):
            export_authority(
                wallet=wallet,
                fmt="xml",
                policy_ref="ai://capability/export-policy-1",
                exporter="auditor-1",
            )

    def test_missing_policy_ref(self) -> None:
        wallet = _make_wallet()
        with pytest.raises(ExportPolicyError, match="policy_ref is required"):
            export_authority(
                wallet=wallet,
                fmt="json",
                policy_ref="",
                exporter="auditor-1",
            )


# ---------------------------------------------------------------------------
# Tests for export_events
# ---------------------------------------------------------------------------


class TestExportEvents:
    def test_export_json(self) -> None:
        ledger = _make_ledger()
        event = ledger.append(
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/intent/intent-1",
            authority_ref="self",
            evidence={"goal": "test"},
        )
        result = export_events(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert isinstance(data, list)
        assert len(data) == 1
        row = data[0]
        assert row["event_id"] == event.event_id
        assert row["event_type"] == "intent.created"
        assert row["actor_id"] == "agent-1"

    def test_export_csv(self) -> None:
        ledger = _make_ledger()
        ledger.append(
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/intent/intent-1",
            authority_ref="self",
        )
        result = export_events(
            ledger=ledger,
            fmt="csv",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        assert "event_id" in result
        assert "intent.created" in result

    def test_export_jsonl(self) -> None:
        ledger = _make_ledger()
        ledger.append(
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/intent/intent-1",
            authority_ref="self",
        )
        result = export_events(
            ledger=ledger,
            fmt="jsonl",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        lines = [l for l in result.strip().split("\n") if l]
        assert len(lines) == 1
        row = json.loads(lines[0])
        assert row["event_type"] == "intent.created"

    def test_export_empty(self) -> None:
        ledger = _make_ledger()
        result = export_events(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert data == []

    def test_export_filter_by_type(self) -> None:
        ledger = _make_ledger()
        ledger.append(
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/intent/intent-1",
            authority_ref="self",
        )
        ledger.append(
            event_type="capsule.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/state/capsule-1",
            authority_ref="self",
        )
        result = export_events(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
            event_type="intent.created",
        )
        data = json.loads(result)
        assert len(data) == 1
        assert data[0]["event_type"] == "intent.created"

    def test_export_with_passed(self) -> None:
        ledger = _make_ledger()
        ledger.append(
            event_type="verifier.run",
            actor_id="verifier-1",
            intent_id="intent-1",
            object_ref="/verifier/v1",
            authority_ref="self",
            passed=True,
        )
        result = export_events(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert data[0]["passed"] == "true"

    def test_unsupported_format(self) -> None:
        ledger = _make_ledger()
        with pytest.raises(UnsupportedFormatError):
            export_events(
                ledger=ledger,
                fmt="xml",
                policy_ref="ai://capability/export-policy-1",
                exporter="auditor-1",
            )

    def test_missing_policy_ref(self) -> None:
        ledger = _make_ledger()
        with pytest.raises(ExportPolicyError, match="policy_ref is required"):
            export_events(
                ledger=ledger,
                fmt="json",
                policy_ref="",
                exporter="auditor-1",
            )


# ---------------------------------------------------------------------------
# Tests for export_proofs
# ---------------------------------------------------------------------------


class TestExportProofs:
    def test_export_json(self) -> None:
        proofs = _make_proofs()
        result = export_proofs(
            proofs=proofs,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert isinstance(data, list)
        assert len(data) == 2

    def test_export_csv(self) -> None:
        proofs = _make_proofs()
        result = export_proofs(
            proofs=proofs,
            fmt="csv",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        assert "proof_id" in result
        assert "passed" in result or "state" in result

    def test_export_jsonl(self) -> None:
        proofs = _make_proofs()
        result = export_proofs(
            proofs=proofs,
            fmt="jsonl",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        lines = [l for l in result.strip().split("\n") if l]
        assert len(lines) == 2

    def test_export_empty(self) -> None:
        result = export_proofs(
            proofs=[],
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert data == []

    def test_export_filter_by_state(self) -> None:
        proofs = _make_proofs()
        result = export_proofs(
            proofs=proofs,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
            state="passed",
        )
        data = json.loads(result)
        assert len(data) == 1
        assert data[0]["state"] == "passed"

    def test_unsupported_format(self) -> None:
        with pytest.raises(UnsupportedFormatError):
            export_proofs(
                proofs=[],
                fmt="xml",
                policy_ref="ai://capability/export-policy-1",
                exporter="auditor-1",
            )

    def test_missing_policy_ref(self) -> None:
        with pytest.raises(ExportPolicyError, match="policy_ref is required"):
            export_proofs(
                proofs=[],
                fmt="json",
                policy_ref="",
                exporter="auditor-1",
            )


# ---------------------------------------------------------------------------
# Tests for export_contracts
# ---------------------------------------------------------------------------


class TestExportContracts:
    def test_export_json(self) -> None:
        store = _make_contract_store()
        contract = store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="process data",
            price=100.0,
        )
        result = export_contracts(
            contract_store=store,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert "contracts" in data
        assert len(data["contracts"]) == 1
        assert data["contracts"][0]["contract_id"] == contract.contract_id

    def test_export_csv(self) -> None:
        store = _make_contract_store()
        store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="process data",
        )
        result = export_contracts(
            contract_store=store,
            fmt="csv",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        assert "contract_id" in result
        assert "process data" in result

    def test_export_jsonl(self) -> None:
        store = _make_contract_store()
        store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="process data",
        )
        result = export_contracts(
            contract_store=store,
            fmt="jsonl",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        lines = [l for l in result.strip().split("\n") if l]
        assert len(lines) == 1

    def test_export_empty(self) -> None:
        store = _make_contract_store()
        result = export_contracts(
            contract_store=store,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert data["contracts"] == []
        assert data["count"] == 0

    def test_export_filter_by_state(self) -> None:
        store = _make_contract_store()
        c1 = store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="task-1",
        )
        c2 = store.create_draft(
            requester_id="agent-3",
            provider_id="agent-4",
            task="task-2",
        )
        store.offer(c2.contract_id)
        result = export_contracts(
            contract_store=store,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
            state="draft",
        )
        data = json.loads(result)
        assert len(data["contracts"]) == 1
        assert data["contracts"][0]["state"] == "draft"

    def test_export_with_events(self) -> None:
        store = _make_contract_store()
        contract = store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="task-1",
        )
        store.offer(contract.contract_id)
        result = export_contracts(
            contract_store=store,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
            include_events=True,
        )
        data = json.loads(result)
        assert "events" in data
        assert data["event_count"] >= 2  # created + offered

    def test_export_with_proofs(self) -> None:
        store = _make_contract_store()
        contract = store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="task-1",
        )
        store.offer(contract.contract_id)
        store.accept(contract.contract_id)
        store.start(contract.contract_id)
        store.submit_proof(contract.contract_id, {"result": "ok"}, passed=True)
        result = export_contracts(
            contract_store=store,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
            include_proofs=True,
        )
        data = json.loads(result)
        assert "proofs" in data
        assert data["proof_count"] >= 1

    def test_unsupported_format(self) -> None:
        store = _make_contract_store()
        with pytest.raises(UnsupportedFormatError):
            export_contracts(
                contract_store=store,
                fmt="xml",
                policy_ref="ai://capability/export-policy-1",
                exporter="auditor-1",
            )

    def test_missing_policy_ref(self) -> None:
        store = _make_contract_store()
        with pytest.raises(ExportPolicyError, match="policy_ref is required"):
            export_contracts(
                contract_store=store,
                fmt="json",
                policy_ref="",
                exporter="auditor-1",
            )


# ---------------------------------------------------------------------------
# Tests for export_lineage
# ---------------------------------------------------------------------------


class TestExportLineage:
    def test_export_json(self) -> None:
        ledger = _make_ledger()
        event = ledger.append(
            event_type="capsule.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/state/capsule-1",
            authority_ref="ai://capability/grant-1",
            evidence={"title": "test capsule"},
        )
        result = export_lineage(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert isinstance(data, list)
        assert len(data) == 1
        row = data[0]
        assert row["source_event_id"] == event.event_id
        assert row["target_object_ref"] == "/state/capsule-1"
        assert row["action"] == "capsule.created"
        assert row["actor_id"] == "agent-1"
        assert row["authority_ref"] == "ai://capability/grant-1"

    def test_export_csv(self) -> None:
        ledger = _make_ledger()
        ledger.append(
            event_type="capsule.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/state/capsule-1",
            authority_ref="ai://capability/grant-1",
        )
        result = export_lineage(
            ledger=ledger,
            fmt="csv",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        assert "lineage_id" in result
        assert "capsule.created" in result

    def test_export_jsonl(self) -> None:
        ledger = _make_ledger()
        ledger.append(
            event_type="capsule.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/state/capsule-1",
            authority_ref="ai://capability/grant-1",
        )
        result = export_lineage(
            ledger=ledger,
            fmt="jsonl",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        lines = [l for l in result.strip().split("\n") if l]
        assert len(lines) == 1
        row = json.loads(lines[0])
        assert row["action"] == "capsule.created"

    def test_export_empty(self) -> None:
        ledger = _make_ledger()
        result = export_lineage(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert data == []

    def test_export_filter_by_intent(self) -> None:
        ledger = _make_ledger()
        ledger.append(
            event_type="capsule.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/state/capsule-1",
            authority_ref="ai://capability/grant-1",
        )
        ledger.append(
            event_type="capsule.created",
            actor_id="agent-2",
            intent_id="intent-2",
            object_ref="/state/capsule-2",
            authority_ref="ai://capability/grant-2",
        )
        result = export_lineage(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
            intent_id="intent-1",
        )
        data = json.loads(result)
        assert len(data) == 1
        assert data[0]["target_object_ref"] == "/state/capsule-1"

    def test_unsupported_format(self) -> None:
        ledger = _make_ledger()
        with pytest.raises(UnsupportedFormatError):
            export_lineage(
                ledger=ledger,
                fmt="xml",
                policy_ref="ai://capability/export-policy-1",
                exporter="auditor-1",
            )

    def test_missing_policy_ref(self) -> None:
        ledger = _make_ledger()
        with pytest.raises(ExportPolicyError, match="policy_ref is required"):
            export_lineage(
                ledger=ledger,
                fmt="json",
                policy_ref="",
                exporter="auditor-1",
            )


# ---------------------------------------------------------------------------
# Tests for export_all
# ---------------------------------------------------------------------------


class TestExportAll:
    def test_export_all_json(self) -> None:
        wallet = _make_wallet()
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read"],
        )
        ledger = _make_ledger()
        ledger.append(
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/intent/intent-1",
            authority_ref="self",
        )
        store = _make_contract_store()
        store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="process data",
        )
        proofs = _make_proofs()

        result = export_all(
            wallet=wallet,
            ledger=ledger,
            contract_store=store,
            proofs=proofs,
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert data["export_type"] == "all"
        assert "authority" in data
        assert "events" in data
        assert "proofs" in data
        assert "contracts" in data
        assert "lineage" in data
        assert len(data["authority"]) == 1
        assert len(data["events"]) == 1
        assert len(data["proofs"]) == 2
        assert data["contracts"]["count"] == 1
        assert len(data["lineage"]) == 1

    def test_export_all_empty(self) -> None:
        wallet = _make_wallet()
        ledger = _make_ledger()
        store = _make_contract_store()
        result = export_all(
            wallet=wallet,
            ledger=ledger,
            contract_store=store,
            proofs=[],
            fmt="json",
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
        )
        data = json.loads(result)
        assert data["authority"] == []
        assert data["events"] == []
        assert data["proofs"] == []
        assert data["contracts"]["count"] == 0
        assert data["lineage"] == []

    def test_unsupported_format(self) -> None:
        wallet = _make_wallet()
        ledger = _make_ledger()
        store = _make_contract_store()
        with pytest.raises(UnsupportedFormatError):
            export_all(
                wallet=wallet,
                ledger=ledger,
                contract_store=store,
                proofs=[],
                fmt="xml",
                policy_ref="ai://capability/export-policy-1",
                exporter="auditor-1",
            )

    def test_missing_policy_ref(self) -> None:
        wallet = _make_wallet()
        ledger = _make_ledger()
        store = _make_contract_store()
        with pytest.raises(ExportPolicyError, match="policy_ref is required"):
            export_all(
                wallet=wallet,
                ledger=ledger,
                contract_store=store,
                proofs=[],
                fmt="json",
                policy_ref="",
                exporter="auditor-1",
            )


# ---------------------------------------------------------------------------
# Tests for data types
# ---------------------------------------------------------------------------


class TestDataTypes:
    def test_authority_export_row_creation(self) -> None:
        row = AuthorityExportRow(
            grant_id="g-1",
            intent_id="i-1",
            token_id="t-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions='["read"]',
            granted_capabilities='[]',
            target_ids=None,
            caveats='[]',
            expires_at="2025-01-01T00:00:00Z",
            status="active",
            parent_grant_id=None,
            created_at="2024-01-01T00:00:00Z",
            metadata='{}',
        )
        assert row.grant_id == "g-1"
        assert row.target_ids is None

    def test_event_export_row_creation(self) -> None:
        row = EventExportRow(
            event_id="e-1",
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="i-1",
            object_ref="/intent/i-1",
            authority_ref="self",
            evidence='{"goal": "test"}',
            before_state='{}',
            after_state='{}',
            verifier="",
            passed="true",
            created_at="2024-01-01T00:00:00Z",
            metadata='{}',
        )
        assert row.passed == "true"

    def test_proof_export_row_creation(self) -> None:
        row = ProofExportRow(
            proof_id="p-1",
            claim="test claim",
            state="passed",
            confidence=0.95,
            scope='{"kind": "commit"}',
            evidence='[]',
            witnesses='[]',
            verifier_results='[]',
            metadata='{}',
            created_at="2024-01-01T00:00:00Z",
            updated_at="2024-01-01T00:00:00Z",
        )
        assert row.confidence == 0.95

    def test_contract_export_row_creation(self) -> None:
        row = ContractExportRow(
            contract_id="c-1",
            requester_id="agent-1",
            provider_id="agent-2",
            task="process data",
            price=100.0,
            currency="USD",
            authority_grant_id="g-1",
            verifier="v-1",
            deadline="2025-01-01T00:00:00Z",
            state="draft",
            created_at="2024-01-01T00:00:00Z",
            updated_at="2024-01-01T00:00:00Z",
            metadata='{}',
        )
        assert row.price == 100.0

    def test_lineage_export_row_creation(self) -> None:
        row = LineageExportRow(
            lineage_id="l-1",
            source_event_id="e-1",
            target_object_ref="/state/capsule-1",
            action="capsule.created",
            actor_id="agent-1",
            authority_ref="ai://capability/grant-1",
            timestamp="2024-01-01T00:00:00Z",
            metadata='{"intent_id": "i-1"}',
        )
        assert row.source_event_id == "e-1"

    def test_export_manifest_creation(self) -> None:
        manifest = ExportManifest(
            export_id="exp-1",
            export_type="authority",
            format="json",
            exported_at="2024-01-01T00:00:00Z",
            record_count=5,
            policy_ref="ai://capability/export-policy-1",
            exporter="auditor-1",
            metadata={"reason": "annual audit"},
        )
        assert manifest.record_count == 5
        assert manifest.metadata["reason"] == "annual audit"
