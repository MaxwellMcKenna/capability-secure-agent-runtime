"""
Tests for ResearchSynthesisWorkPack.
"""

import json
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from agent_environment_lab.ai_native.capability_wallet import (
    CapabilityWallet,
    WalletGrant,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.constraint_field import ConstraintField, ConstraintContext
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.memory_contradiction_resolver import (
    Contradiction,
    ResolutionOutcome,
)
from agent_environment_lab.ai_native.research_synthesis_work_pack import (
    Claim,
    EvidenceItem,
    MissingCapabilityError,
    ResearchSynthesisError,
    ResearchSynthesisRecord,
    ResearchSynthesisWorkPack,
    Source,
    WorkPackState,
    WorkPackStateError,
)
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    CapabilityDeniedError,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def intent_store():
    store = IntentCellStore(":memory:")
    return store

@pytest.fixture
def wallet():
    wallet = CapabilityWallet(":memory:")
    return wallet

@pytest.fixture
def gateway(wallet):
    return SideEffectGateway(wallet=wallet, ledger=CausalLedger(":memory:"))

@pytest.fixture
def grant(wallet):
    # create a grant with allowed actions
    grant = wallet.create_grant(
        name="research_grant",
        allowed_actions=[
            "research_synthesis:ingest_sources",
            "research_synthesis:extract_claims",
            "research_synthesis:collect_evidence",
            "research_synthesis:detect_contradictions",
            "research_synthesis:summarize",
            "research_synthesis:review",
            "research_synthesis:finalize",
        ],
        status="active",
    )
    return grant

@pytest.fixture
def work_pack(intent_store, wallet, gateway, grant):
    wp = ResearchSynthesisWorkPack(
        intent_store=intent_store,
        wallet=wallet,
        gateway=gateway,
    )
    return wp

@pytest.fixture
def intent(intent_store):
    intent = intent_store.create(owner="researcher", goal="synthesize research")
    return intent

@pytest.fixture
def sources():
    return [
        Source(source_id="s1", uri="doc1", content="The sky is blue. Water is wet."),
        Source(source_id="s2", uri="doc2", content="The sky is not blue. Water is dry."),
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestResearchSynthesisWorkPack:

    def test_create_and_initial_state(self, work_pack, intent):
        record = work_pack.create(intent.intent_id)
        assert record.state == WorkPackState.PENDING
        assert record.intent_id == intent.intent_id
        assert record.work_pack_id

    def test_ingest_sources_success(self, work_pack, intent, sources, grant):
        record = work_pack.create(intent.intent_id)
        record = work_pack.ingest_sources(record.work_pack_id, sources, grant.grant_id)
        assert record.state == WorkPackState.INGESTED
        assert len(record.sources) == 2

    def test_ingest_sources_denied_wrong_grant(self, work_pack, intent, sources, wallet):
        record = work_pack.create(intent.intent_id)
        # create grant without ingest_sources
        limited_grant = wallet.create_grant(
            name="limited",
            allowed_actions=["research_synthesis:other"],
            status="active",
        )
        with pytest.raises(MissingCapabilityError):
            work_pack.ingest_sources(record.work_pack_id, sources, limited_grant.grant_id)

    def test_extract_claims(self, work_pack, intent, sources, grant):
        record = work_pack.create(intent.intent_id)
        record = work_pack.ingest_sources(record.work_pack_id, sources, grant.grant_id)
        record = work_pack.extract_claims(record.work_pack_id, grant.grant_id)
        assert record.state == WorkPackState.CLAIMS_EXTRACTED
        # Our sources have 2 and 2 sentences -> 4 claims
        assert len(record.claims) >= 4
        # each claim should have source_refs
        for claim in record.claims:
            assert len(claim.source_refs) >= 1

    def test_collect_evidence(self, work_pack, intent, sources, grant):
        record = work_pack.create(intent.intent_id)
        record = work_pack.ingest_sources(record.work_pack_id, sources, grant.grant_id)
        record = work_pack.extract_claims(record.work_pack_id, grant.grant_id)
        record = work_pack.collect_evidence(record.work_pack_id, grant.grant_id)
        assert record.state == WorkPackState.EVIDENCE_COLLECTED
        # Some evidence should be found (e.g., "water is wet" appears in source1, source2 has "water is dry")
        assert len(record.evidence_items) > 0

    def test_detect_contradictions(self, work_pack, intent, sources, grant):
        record = work_pack.create(intent.intent_id)
        record = work_pack.ingest_sources(record.work_pack_id, sources, grant.grant_id)
        record = work_pack.extract_claims(record.work_pack_id, grant.grant_id)
        record = work_pack.collect_evidence(record.work_pack_id, grant.grant_id)
        record = work_pack.detect_contradictions(record.work_pack_id, grant.grant_id)
        assert record.state == WorkPackState.CONTRADICTIONS_RESOLVED
        # Our sources have contradictory statements about sky and water
        # Simple detection should find some contradictions
        assert len(record.contradictions) > 0

    def test_summarize(self, work_pack, intent, sources, grant):
        record = work_pack.create(intent.intent_id)
        record = work_pack.ingest_sources(record.work_pack_id, sources, grant.grant_id)
        record = work_pack.extract_claims(record.work_pack_id, grant.grant_id)
        record = work_pack.collect_evidence(record.work_pack_id, grant.grant_id)
        record = work_pack.detect_contradictions(record.work_pack_id, grant.grant_id)
        record = work_pack.summarize(record.work_pack_id, grant.grant_id)
        assert record.state == WorkPackState.SUMMARIZED
        assert len(record.summary) > 0

    def test_review(self, work_pack, intent, sources, grant):
        record = work_pack.create(intent.intent_id)
        record = work_pack.ingest_sources(record.work_pack_id, sources, grant.grant_id)
        record = work_pack.extract_claims(record.work_pack_id, grant.grant_id)
        record = work_pack.collect_evidence(record.work_pack_id, grant.grant_id)
        record = work_pack.detect_contradictions(record.work_pack_id, grant.grant_id)
        record = work_pack.summarize(record.work_pack_id, grant.grant_id)
        record = work_pack.review(record.work_pack_id, grant.grant_id)
        assert record.state == WorkPackState.REVIEWED
        assert "review" in record.review_report.lower()

    def test_full_pipeline(self, work_pack, intent, sources, grant):
        record = work_pack.execute_full_pipeline(
            intent.intent_id, sources, grant.grant_id
        )
        assert record.state == WorkPackState.COMPLETED
        assert len(record.summary) > 0

    def test_invalid_transition(self, work_pack, intent, sources, grant):
        record = work_pack.create(intent.intent_id)
        # Trying to go directly to completed should fail
        with pytest.raises(WorkPackStateError):
            work_pack.finalize(record.work_pack_id, grant.grant_id)

    def test_serialization_roundtrip(self, work_pack, intent, sources, grant):
        record = work_pack.create(intent.intent_id)
        record = work_pack.ingest_sources(record.work_pack_id, sources, grant.grant_id)
        record = work_pack.extract_claims(record.work_pack_id, grant.grant_id)
        record = work_pack.collect_evidence(record.work_pack_id, grant.grant_id)
        record = work_pack.detect_contradictions(record.work_pack_id, grant.grant_id)
        record = work_pack.summarize(record.work_pack_id, grant.grant_id)
        record = work_pack.review(record.work_pack_id, grant.grant_id)

        data = record.to_dict()
        new_record = ResearchSynthesisRecord.from_dict(data)
        assert new_record.work_pack_id == record.work_pack_id
        assert new_record.state == record.state
        assert len(new_record.claims) == len(record.claims)
        assert len(new_record.sources) == len(record.sources)
        assert new_record.summary == record.summary

    def test_denied_capability_raises(self, work_pack, intent, sources, wallet):
        record = work_pack.create(intent.intent_id)
        # grant with only empty actions
        bad_grant = wallet.create_grant(
            name="empty",
            allowed_actions=[],
            status="active",
        )
        with pytest.raises(MissingCapabilityError):
            work_pack.ingest_sources(record.work_pack_id, sources, bad_grant.grant_id)

    def test_get_record_and_list(self, work_pack, intent, grant):
        record = work_pack.create(intent.intent_id)
        wp_id = record.work_pack_id
        retrieved = work_pack.get_record(wp_id)
        assert retrieved.work_pack_id == wp_id
        all_records = work_pack.list_records()
        assert len(all_records) == 1
        assert all_records[0].work_pack_id == wp_id
