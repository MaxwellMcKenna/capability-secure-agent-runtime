"""
Tests for WorkPackRegistry.
"""

import json
import pytest
from unittest.mock import MagicMock

from agent_environment_lab.ai_native.work_pack_registry import (
    WorkPackRegistry,
    WorkPackDefinition,
    WorkPackNotFoundError,
    InvalidStateTransitionError,
    AuthorityDeniedError,
    WorkPackRegistryError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def empty_wallet():
    """Wallet with no grants – every action will be denied."""
    return CapabilityWallet(":memory:")


@pytest.fixture
def wallet_with_grants(empty_wallet):
    """Wallet with grants that allow registration and transition."""
    wallet = empty_wallet
    # Grant for registration
    grant_reg = wallet.issue_for_intent(
        intent_id="admin",
        subject="admin",
        adapter="work_pack_registry",
        allowed_actions=("work_pack:register",),
        ttl_seconds=3600,
    )
    # Grant for transition
    grant_trans = wallet.issue_for_intent(
        intent_id="admin",
        subject="admin",
        adapter="work_pack_registry",
        allowed_actions=("work_pack:transition",),
        ttl_seconds=3600,
    )
    return wallet, grant_reg.grant_id, grant_trans.grant_id


@pytest.fixture
def sample_definition():
    return WorkPackDefinition(
        name="code_review_pack",
        intent_template="code_change",
        required_authority=["code_edit", "review_approval"],
        instruments=["git_change_instrument"],
        verifiers=["lint_verifier"],
        risks={"fraud": 0.1, "non_delivery": 0.2},
        cost=10.0,
        expected_outputs={"commit": True, "tests_passed": True},
        state="DRAFT",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWorkPackRegistryHappyPath:

    def test_register_new_def(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, _ = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registered = registry.register(sample_definition, grant_id=reg_grant_id)
        assert registered.pack_id == sample_definition.pack_id
        assert registered.state == "DRAFT"

    def test_get_existing(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, _ = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registry.register(sample_definition, grant_id=reg_grant_id)
        retrieved = registry.get(sample_definition.pack_id)
        assert retrieved is not None
        assert retrieved.name == "code_review_pack"

    def test_require_existing(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, _ = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registry.register(sample_definition, grant_id=reg_grant_id)
        retrieved = registry.require(sample_definition.pack_id)
        assert retrieved == sample_definition

    def test_list_all_and_filter(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, _ = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registry.register(sample_definition, grant_id=reg_grant_id)
        # Register a second pack in ACTIVE state
        active_def = WorkPackDefinition(
            name="data_clean_pack",
            intent_template="data_transform",
            state="ACTIVE",
        )
        registry.register(active_def, grant_id=reg_grant_id)

        all_packs = registry.list()
        assert len(all_packs) == 2
        drafts = registry.list(state="DRAFT")
        assert len(drafts) == 1
        assert drafts[0].state == "DRAFT"
        actives = registry.list(state="ACTIVE")
        assert len(actives) == 1
        assert actives[0].state == "ACTIVE"

    def test_transition_state(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, trans_grant_id = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registry.register(sample_definition, grant_id=reg_grant_id)

        # Transition DRAFT -> ACTIVE
        updated = registry.transition(
            sample_definition.pack_id, "ACTIVE", grant_id=trans_grant_id
        )
        assert updated.state == "ACTIVE"
        assert sample_definition.state == "ACTIVE"

    def test_transition_to_deprecated_and_reactivate(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, trans_grant_id = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registry.register(sample_definition, grant_id=reg_grant_id)

        # ACTIVE -> DEPRECATED
        registry.transition(sample_definition.pack_id, "ACTIVE", grant_id=trans_grant_id)
        registry.transition(sample_definition.pack_id, "DEPRECATED", grant_id=trans_grant_id)
        assert sample_definition.state == "DEPRECATED"

        # DEPRECATED -> ACTIVE (allowed)
        registry.transition(sample_definition.pack_id, "ACTIVE", grant_id=trans_grant_id)
        assert sample_definition.state == "ACTIVE"

    def test_transition_to_retired_is_terminal(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, trans_grant_id = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registry.register(sample_definition, grant_id=reg_grant_id)
        registry.transition(sample_definition.pack_id, "ACTIVE", grant_id=trans_grant_id)
        registry.transition(sample_definition.pack_id, "DEPRECATED", grant_id=trans_grant_id)
        registry.transition(sample_definition.pack_id, "RETIRED", grant_id=trans_grant_id)
        with pytest.raises(InvalidStateTransitionError):
            registry.transition(sample_definition.pack_id, "ACTIVE", grant_id=trans_grant_id)

    def test_serialization_roundtrip(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, _ = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registry.register(sample_definition, grant_id=reg_grant_id)
        # Export to list of dicts
        data = registry.to_list()
        assert len(data) == 1
        # Create a new registry from that data
        registry2 = WorkPackRegistry.from_list(data)
        restored = registry2.require(sample_definition.pack_id)
        assert restored.name == sample_definition.name
        assert restored.risks == sample_definition.risks


class TestWorkPackRegistryErrors:

    def test_register_duplicate_fails(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, _ = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registry.register(sample_definition, grant_id=reg_grant_id)
        with pytest.raises(WorkPackRegistryError, match="already registered"):
            registry.register(sample_definition, grant_id=reg_grant_id)

    def test_register_without_grant_denied(self, empty_wallet, sample_definition):
        registry = WorkPackRegistry(wallet=empty_wallet)
        with pytest.raises(AuthorityDeniedError):
            registry.register(sample_definition, grant_id="nonexistent")

    def test_transition_without_grant_denied(self, empty_wallet, sample_definition):
        # First register without enforcement by using a registry without wallet
        registry_no_wallet = WorkPackRegistry(wallet=None)
        registry_no_wallet.register(sample_definition)

        # Now attempt transition with a wallet that has no grants
        registry_with_denial = WorkPackRegistry(wallet=empty_wallet)
        # Re-register the same definition in the new registry (skip grant)
        registry_with_denial._entries[sample_definition.pack_id] = sample_definition
        with pytest.raises(AuthorityDeniedError):
            registry_with_denial.transition(
                sample_definition.pack_id, "ACTIVE", grant_id="bad_grant"
            )

    def test_invalid_transition_from_draft_to_retired(self, wallet_with_grants, sample_definition):
        wallet, reg_grant_id, trans_grant_id = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        registry.register(sample_definition, grant_id=reg_grant_id)
        with pytest.raises(InvalidStateTransitionError):
            registry.transition(sample_definition.pack_id, "RETIRED", grant_id=trans_grant_id)

    def test_require_missing_raises(self):
        registry = WorkPackRegistry()
        with pytest.raises(WorkPackNotFoundError):
            registry.require("no-such-pack")

    def test_get_missing_returns_none(self):
        registry = WorkPackRegistry()
        assert registry.get("missing") is None

    def test_invalid_state_in_definition(self):
        with pytest.raises(WorkPackRegistryError):
            WorkPackDefinition(name="bad", state="INVALID")

    def test_invalid_risk_score(self, wallet_with_grants):
        wallet, reg_grant_id, _ = wallet_with_grants
        registry = WorkPackRegistry(wallet=wallet)
        bad_def = WorkPackDefinition(
            name="bad_risk",
            risks={"fraud": 2.0},  # > 1.0
        )
        with pytest.raises(WorkPackRegistryError, match="between 0.0 and 1.0"):
            registry.register(bad_def, grant_id=reg_grant_id)

    def test_list_invalid_filter_state(self):
        registry = WorkPackRegistry()
        with pytest.raises(WorkPackRegistryError):
            registry.list(state="NOT_A_STATE")
