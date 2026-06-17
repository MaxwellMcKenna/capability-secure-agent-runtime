"""
Tests for the unified listing schema module.
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.listing_schema import (
    Listing,
    ListingType,
    ListingState,
    AgentListingPayload,
    InstrumentListingPayload,
    VerifierListingPayload,
    ComputeListingPayload,
    HumanReviewListingPayload,
    InvalidListingTypeError,
    InvalidListingStateError,
    InvalidStateTransitionError,
    SerializationError,
    validate_listing_type,
    validate_listing_state,
    validate_listing,
    create_agent_listing,
    create_instrument_listing,
    create_verifier_listing,
    create_compute_listing,
    create_human_review_listing,
    VALID_LISTING_TYPES,
    VALID_LISTING_STATES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_agent_listing() -> Listing:
    return create_agent_listing(
        seller_ref="ai://agent/seller-1",
        title="Python code agent",
        description="An agent that writes Python code",
        price=10.0,
        currency="FCT",
        payload=AgentListingPayload(
            agent_id="ai://agent/agent-1",
            capabilities=["code_gen", "testing"],
            instruments=["ai://instrument/py-compile"],
            reputation_min=0.5,
            budget_max=100.0,
        ),
        tags=["python", "code"],
        metadata={"source": "test"},
    )


@pytest.fixture
def sample_instrument_listing() -> Listing:
    return create_instrument_listing(
        seller_ref="ai://agent/seller-2",
        title="Data validator",
        description="Validates data schemas",
        price=5.0,
        payload=InstrumentListingPayload(
            instrument_id="ai://instrument/validator-1",
            name="schema-validator",
            version="1.0.0",
            description="Validates JSON schemas",
            required_capabilities=["schema_read"],
            verifier_ref="ai://verifier/schema-check",
            risk="low",
        ),
    )


@pytest.fixture
def sample_verifier_listing() -> Listing:
    return create_verifier_listing(
        seller_ref="ai://agent/seller-3",
        title="Code linter verifier",
        description="Runs pylint on submitted code",
        price=2.0,
        payload=VerifierListingPayload(
            verifier_id="ai://verifier/linter-1",
            name="pylint-runner",
            verifier_type="command",
            command=["pylint", "--output-format=json", "."],
        ),
    )


@pytest.fixture
def sample_compute_listing() -> Listing:
    return create_compute_listing(
        seller_ref="ai://agent/seller-4",
        title="GPU compute",
        description="NVIDIA A100 GPU time",
        price=50.0,
        payload=ComputeListingPayload(
            resource_type="gpu",
            amount=1.0,
            unit="hours",
            price_per_unit=50.0,
            constraints={"min_memory_gb": 40},
        ),
    )


@pytest.fixture
def sample_human_review_listing() -> Listing:
    return create_human_review_listing(
        seller_ref="ai://agent/seller-5",
        title="Code review",
        description="Human code review for Python PRs",
        price=25.0,
        payload=HumanReviewListingPayload(
            review_type="code_review",
            description="Review Python pull request",
            required_expertise=["Python", "Django"],
            estimated_duration_minutes=60,
        ),
    )


# ---------------------------------------------------------------------------
# Creation tests
# ---------------------------------------------------------------------------


class TestListingCreation:
    def test_create_agent_listing(self, sample_agent_listing: Listing) -> None:
        listing = sample_agent_listing
        assert listing.listing_type == "agent"
        assert listing.seller_ref == "ai://agent/seller-1"
        assert listing.title == "Python code agent"
        assert listing.price == 10.0
        assert listing.currency == "FCT"
        assert listing.state == "draft"
        assert listing.tags == ["python", "code"]
        assert listing.payload["agent_id"] == "ai://agent/agent-1"
        assert listing.payload["capabilities"] == ["code_gen", "testing"]

    def test_create_instrument_listing(self, sample_instrument_listing: Listing) -> None:
        listing = sample_instrument_listing
        assert listing.listing_type == "instrument"
        assert listing.payload["name"] == "schema-validator"
        assert listing.payload["version"] == "1.0.0"

    def test_create_verifier_listing(self, sample_verifier_listing: Listing) -> None:
        listing = sample_verifier_listing
        assert listing.listing_type == "verifier"
        assert listing.payload["verifier_type"] == "command"
        assert listing.payload["command"] == ["pylint", "--output-format=json", "."]

    def test_create_compute_listing(self, sample_compute_listing: Listing) -> None:
        listing = sample_compute_listing
        assert listing.listing_type == "compute"
        assert listing.payload["resource_type"] == "gpu"
        assert listing.payload["amount"] == 1.0
        assert listing.payload["unit"] == "hours"

    def test_create_human_review_listing(self, sample_human_review_listing: Listing) -> None:
        listing = sample_human_review_listing
        assert listing.listing_type == "human_review"
        assert listing.payload["review_type"] == "code_review"
        assert listing.payload["estimated_duration_minutes"] == 60

    def test_invalid_listing_type_raises(self) -> None:
        with pytest.raises(InvalidListingTypeError):
            Listing(listing_type="invalid_type")

    def test_invalid_listing_state_raises(self) -> None:
        with pytest.raises(InvalidListingStateError):
            Listing(listing_type="agent", state="invalid_state")

    def test_auto_generates_id_and_timestamps(self) -> None:
        listing = Listing(listing_type="agent")
        assert listing.listing_id
        assert listing.created_at
        assert listing.updated_at


# ---------------------------------------------------------------------------
# State transition tests
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_draft_to_active(self) -> None:
        listing = Listing(listing_type="agent")
        assert listing.state == "draft"
        listing.activate()
        assert listing.state == "active"

    def test_active_to_filled(self) -> None:
        listing = Listing(listing_type="agent")
        listing.activate()
        listing.fill()
        assert listing.state == "filled"

    def test_active_to_expired(self) -> None:
        listing = Listing(listing_type="agent")
        listing.activate()
        listing.expire()
        assert listing.state == "expired"

    def test_draft_to_cancelled(self) -> None:
        listing = Listing(listing_type="agent")
        listing.cancel()
        assert listing.state == "cancelled"

    def test_active_to_cancelled(self) -> None:
        listing = Listing(listing_type="agent")
        listing.activate()
        listing.cancel()
        assert listing.state == "cancelled"

    def test_invalid_transition_draft_to_filled(self) -> None:
        listing = Listing(listing_type="agent")
        with pytest.raises(InvalidStateTransitionError):
            listing.fill()

    def test_invalid_transition_filled_to_active(self) -> None:
        listing = Listing(listing_type="agent")
        listing.activate()
        listing.fill()
        with pytest.raises(InvalidStateTransitionError):
            listing.activate()

    def test_invalid_transition_expired_to_active(self) -> None:
        listing = Listing(listing_type="agent")
        listing.activate()
        listing.expire()
        with pytest.raises(InvalidStateTransitionError):
            listing.activate()

    def test_invalid_transition_cancelled_to_active(self) -> None:
        listing = Listing(listing_type="agent")
        listing.cancel()
        with pytest.raises(InvalidStateTransitionError):
            listing.activate()


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_dict(self, sample_agent_listing: Listing) -> None:
        d = sample_agent_listing.to_dict()
        assert d["listing_type"] == "agent"
        assert d["title"] == "Python code agent"
        assert d["price"] == 10.0
        assert d["state"] == "draft"
        assert d["payload"]["agent_id"] == "ai://agent/agent-1"

    def test_from_dict(self, sample_agent_listing: Listing) -> None:
        d = sample_agent_listing.to_dict()
        restored = Listing.from_dict(d)
        assert restored.listing_id == sample_agent_listing.listing_id
        assert restored.listing_type == "agent"
        assert restored.title == "Python code agent"
        assert restored.price == 10.0
        assert restored.state == "draft"
        assert restored.payload["agent_id"] == "ai://agent/agent-1"

    def test_to_json(self, sample_agent_listing: Listing) -> None:
        json_str = sample_agent_listing.to_json()
        parsed = json.loads(json_str)
        assert parsed["listing_type"] == "agent"
        assert parsed["title"] == "Python code agent"

    def test_from_json(self, sample_agent_listing: Listing) -> None:
        json_str = sample_agent_listing.to_json()
        restored = Listing.from_json(json_str)
        assert restored.listing_id == sample_agent_listing.listing_id
        assert restored.title == "Python code agent"

    def test_round_trip_all_types(self, sample_instrument_listing: Listing,
                                  sample_verifier_listing: Listing,
                                  sample_compute_listing: Listing,
                                  sample_human_review_listing: Listing) -> None:
        for listing in [sample_instrument_listing, sample_verifier_listing,
                        sample_compute_listing, sample_human_review_listing]:
            d = listing.to_dict()
            restored = Listing.from_dict(d)
            assert restored.listing_type == listing.listing_type
            assert restored.title == listing.title
            assert restored.price == listing.price

    def test_from_dict_with_defaults(self) -> None:
        restored = Listing.from_dict({"listing_type": "agent", "title": "test"})
        assert restored.listing_type == "agent"
        assert restored.title == "test"
        assert restored.state == "draft"
        assert restored.price == 0.0
        assert restored.currency == "FCT"
        assert restored.payload == {}
        assert restored.tags == []


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


class TestValidation:
    def test_validate_listing_type_valid(self) -> None:
        for t in VALID_LISTING_TYPES:
            validate_listing_type(t)  # should not raise

    def test_validate_listing_type_invalid(self) -> None:
        with pytest.raises(InvalidListingTypeError):
            validate_listing_type("invalid")

    def test_validate_listing_state_valid(self) -> None:
        for s in VALID_LISTING_STATES:
            validate_listing_state(s)  # should not raise

    def test_validate_listing_state_invalid(self) -> None:
        with pytest.raises(InvalidListingStateError):
            validate_listing_state("invalid")

    def test_validate_listing_valid(self, sample_agent_listing: Listing) -> None:
        validate_listing(sample_agent_listing)  # should not raise

    def test_validate_listing_missing_seller_ref(self) -> None:
        listing = Listing(listing_type="agent", title="test")
        with pytest.raises(Exception):
            validate_listing(listing)

    def test_validate_listing_missing_title(self) -> None:
        listing = Listing(listing_type="agent", seller_ref="ai://agent/seller")
        with pytest.raises(Exception):
            validate_listing(listing)

    def test_validate_listing_negative_price(self) -> None:
        listing = Listing(
            listing_type="agent",
            seller_ref="ai://agent/seller",
            title="test",
            price=-1.0,
        )
        with pytest.raises(Exception):
            validate_listing(listing)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_payload(self) -> None:
        listing = Listing(
            listing_type="agent",
            seller_ref="ai://agent/seller",
            title="test",
        )
        assert listing.payload == {}

    def test_zero_price(self) -> None:
        listing = Listing(
            listing_type="agent",
            seller_ref="ai://agent/seller",
            title="free listing",
            price=0.0,
        )
        assert listing.price == 0.0
        validate_listing(listing)  # should not raise

    def test_very_high_price(self) -> None:
        listing = Listing(
            listing_type="compute",
            seller_ref="ai://agent/seller",
            title="expensive compute",
            price=1e12,
        )
        assert listing.price == 1e12

    def test_long_title(self) -> None:
        title = "a" * 1000
        listing = Listing(
            listing_type="agent",
            seller_ref="ai://agent/seller",
            title=title,
        )
        assert listing.title == title

    def test_special_characters_in_tags(self) -> None:
        listing = Listing(
            listing_type="agent",
            seller_ref="ai://agent/seller",
            title="test",
            tags=["tag-1", "tag_2", "tag.3", "tag:4"],
        )
        assert len(listing.tags) == 4

    def test_metadata_with_nested_dict(self) -> None:
        listing = Listing(
            listing_type="agent",
            seller_ref="ai://agent/seller",
            title="test",
            metadata={"nested": {"key": "value", "count": 42}},
        )
        assert listing.metadata["nested"]["key"] == "value"
        assert listing.metadata["nested"]["count"] == 42

    def test_serialization_preserves_state_after_transition(self) -> None:
        listing = Listing(listing_type="agent")
        listing.activate()
        d = listing.to_dict()
        restored = Listing.from_dict(d)
        assert restored.state == "active"
        restored.fill()
        assert restored.state == "filled"
