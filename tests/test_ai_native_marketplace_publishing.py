"""
Tests for marketplace publishing format.

Covers:
- Creating artifacts (instrument, verifier, agent)
- State transitions (success and denial/failure)
- Review lifecycle
- Policy checks
- Serialization roundtrip
- Edge cases (invalid transitions, missing proofs, duplicate IDs)
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.marketplace_publishing import (
    ArtifactKind,
    ArtifactMetadata,
    MarketplacePublisher,
    PolicyCheck,
    PublishState,
    PublishingArtifact,
    ReviewDecision,
    ReviewRecord,
    create_instrument_artifact,
    create_verifier_artifact,
    create_agent_artifact,
    full_publish_flow,
    InvalidStateTransitionError,
    InvalidArtifactError,
    PolicyDeniedError,
    SerializationError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def publisher() -> MarketplacePublisher:
    return MarketplacePublisher()


@pytest.fixture
def instrument_artifact(publisher: MarketplacePublisher) -> PublishingArtifact:
    return create_instrument_artifact(
        publisher=publisher,
        owner_id="agent-owner-1",
        name="test-instrument",
        version="1.0.0",
        description="A test instrument",
        content_ref="ai://instrument/test-instrument-1",
        author_id="agent-author-1",
        tags=["test", "demo"],
        required_capabilities=["cap:compute"],
        verifier_refs=["ai://verifier/v1"],
    )


@pytest.fixture
def verifier_artifact(publisher: MarketplacePublisher) -> PublishingArtifact:
    return create_verifier_artifact(
        publisher=publisher,
        owner_id="agent-owner-2",
        name="test-verifier",
        version="0.1.0",
        description="A test verifier",
        content_ref="ai://verifier/test-verifier-1",
        author_id="agent-author-2",
        tags=["verifier", "security"],
    )


@pytest.fixture
def agent_artifact(publisher: MarketplacePublisher) -> PublishingArtifact:
    return create_agent_artifact(
        publisher=publisher,
        owner_id="agent-owner-3",
        name="test-agent",
        version="2.0.0",
        description="A test agent",
        content_ref="ai://agent/test-agent-1",
        author_id="agent-author-3",
        tags=["agent", "worker"],
        required_capabilities=["cap:network"],
        verifier_refs=["ai://verifier/v2"],
    )


# ---------------------------------------------------------------------------
# Creation tests
# ---------------------------------------------------------------------------


class TestCreateArtifact:
    def test_create_instrument(self, publisher: MarketplacePublisher) -> None:
        artifact = create_instrument_artifact(
            publisher=publisher,
            owner_id="owner-1",
            name="my-instrument",
            version="0.1.0",
            description="My instrument",
            content_ref="ai://instrument/my-inst",
        )
        assert artifact.kind == ArtifactKind.INSTRUMENT.value
        assert artifact.owner_id == "owner-1"
        assert artifact.metadata.name == "my-instrument"
        assert artifact.metadata.version == "0.1.0"
        assert artifact.metadata.description == "My instrument"
        assert artifact.content_ref == "ai://instrument/my-inst"
        assert artifact.state == PublishState.DRAFT.value
        assert artifact.artifact_id != ""

    def test_create_verifier(self, publisher: MarketplacePublisher) -> None:
        artifact = create_verifier_artifact(
            publisher=publisher,
            owner_id="owner-2",
            name="my-verifier",
            version="1.0.0",
            description="My verifier",
            content_ref="ai://verifier/my-ver",
        )
        assert artifact.kind == ArtifactKind.VERIFIER.value
        assert artifact.owner_id == "owner-2"
        assert artifact.metadata.name == "my-verifier"
        assert artifact.content_ref == "ai://verifier/my-ver"

    def test_create_agent(self, publisher: MarketplacePublisher) -> None:
        artifact = create_agent_artifact(
            publisher=publisher,
            owner_id="owner-3",
            name="my-agent",
            version="3.0.0",
            description="My agent",
            content_ref="ai://agent/my-agent",
        )
        assert artifact.kind == ArtifactKind.AGENT.value
        assert artifact.owner_id == "owner-3"
        assert artifact.metadata.name == "my-agent"
        assert artifact.content_ref == "ai://agent/my-agent"

    def test_create_with_explicit_id(self, publisher: MarketplacePublisher) -> None:
        artifact = publisher.create_artifact(
            kind=ArtifactKind.INSTRUMENT.value,
            owner_id="owner-1",
            metadata=ArtifactMetadata(name="explicit", version="1.0", description=""),
            content_ref="ai://instrument/explicit",
            artifact_id="my-custom-id",
        )
        assert artifact.artifact_id == "my-custom-id"

    def test_create_duplicate_id_raises(self, publisher: MarketplacePublisher) -> None:
        publisher.create_artifact(
            kind=ArtifactKind.INSTRUMENT.value,
            owner_id="owner-1",
            metadata=ArtifactMetadata(name="dup", version="1.0", description=""),
            content_ref="ai://instrument/dup",
            artifact_id="dup-id",
        )
        with pytest.raises(InvalidArtifactError, match="already exists"):
            publisher.create_artifact(
                kind=ArtifactKind.INSTRUMENT.value,
                owner_id="owner-2",
                metadata=ArtifactMetadata(name="dup2", version="1.0", description=""),
                content_ref="ai://instrument/dup2",
                artifact_id="dup-id",
            )

    def test_create_invalid_kind_raises(self, publisher: MarketplacePublisher) -> None:
        with pytest.raises(InvalidArtifactError, match="Invalid artifact kind"):
            publisher.create_artifact(
                kind="invalid_kind",
                owner_id="owner-1",
                metadata=ArtifactMetadata(name="bad", version="1.0", description=""),
                content_ref="ai://instrument/bad",
            )

    def test_create_empty_content_ref_raises(self, publisher: MarketplacePublisher) -> None:
        with pytest.raises(InvalidArtifactError, match="content_ref must be non-empty"):
            publisher.create_artifact(
                kind=ArtifactKind.INSTRUMENT.value,
                owner_id="owner-1",
                metadata=ArtifactMetadata(name="empty", version="1.0", description=""),
                content_ref="",
            )


# ---------------------------------------------------------------------------
# State transition tests
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_full_success_path(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"
        capability_proof = {"proof_type": "capability_token", "token": "pub-token-123"}

        # DRAFT -> SUBMITTED
        publisher.submit_artifact(artifact_id, owner_id)
        assert publisher.get_artifact(artifact_id).state == PublishState.SUBMITTED.value

        # SUBMITTED -> UNDER_REVIEW
        publisher.start_review(artifact_id, reviewer_id)
        assert publisher.get_artifact(artifact_id).state == PublishState.UNDER_REVIEW.value

        # UNDER_REVIEW -> APPROVED
        publisher.review_artifact(artifact_id, reviewer_id, ReviewDecision.APPROVE.value, reason="Looks good")
        assert publisher.get_artifact(artifact_id).state == PublishState.APPROVED.value

        # APPROVED -> PUBLISHED
        publisher.publish_artifact(artifact_id, owner_id, capability_proof)
        assert publisher.get_artifact(artifact_id).state == PublishState.PUBLISHED.value

    def test_rejection_path(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"

        publisher.submit_artifact(artifact_id, owner_id)
        publisher.start_review(artifact_id, reviewer_id)
        publisher.review_artifact(artifact_id, reviewer_id, ReviewDecision.REJECT.value, reason="Does not meet standards")
        assert publisher.get_artifact(artifact_id).state == PublishState.REJECTED.value

    def test_request_changes_returns_to_draft(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"

        publisher.submit_artifact(artifact_id, owner_id)
        publisher.start_review(artifact_id, reviewer_id)
        publisher.review_artifact(artifact_id, reviewer_id, ReviewDecision.REQUEST_CHANGES.value, reason="Needs more tests")
        assert publisher.get_artifact(artifact_id).state == PublishState.DRAFT.value

    def test_unpublish_and_republish(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"
        capability_proof = {"proof_type": "capability_token", "token": "pub-token-456"}

        full_publish_flow(publisher, artifact_id, owner_id, reviewer_id, capability_proof)
        assert publisher.get_artifact(artifact_id).state == PublishState.PUBLISHED.value

        # PUBLISHED -> UNPUBLISHED
        publisher.unpublish_artifact(artifact_id, owner_id, reason="Deprecated")
        assert publisher.get_artifact(artifact_id).state == PublishState.UNPUBLISHED.value

        # UNPUBLISHED -> PUBLISHED (republish)
        publisher.publish_artifact(artifact_id, owner_id, capability_proof)
        assert publisher.get_artifact(artifact_id).state == PublishState.PUBLISHED.value

    def test_archive_from_draft(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        publisher.archive_artifact(artifact_id, "owner-1", reason="No longer needed")
        assert publisher.get_artifact(artifact_id).state == PublishState.ARCHIVED.value

    def test_archive_from_published(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"
        capability_proof = {"proof_type": "capability_token", "token": "archive-token"}

        full_publish_flow(publisher, artifact_id, owner_id, reviewer_id, capability_proof)
        publisher.archive_artifact(artifact_id, owner_id, reason="End of life")
        assert publisher.get_artifact(artifact_id).state == PublishState.ARCHIVED.value

    def test_invalid_transition_raises(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        # DRAFT -> PUBLISHED is invalid
        with pytest.raises(InvalidStateTransitionError, match="Cannot transition"):
            publisher.publish_artifact(artifact_id, "owner-1", {"proof": "x"})

    def test_publish_without_proof_raises(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"

        publisher.submit_artifact(artifact_id, owner_id)
        publisher.start_review(artifact_id, reviewer_id)
        publisher.review_artifact(artifact_id, reviewer_id, ReviewDecision.APPROVE.value, reason="ok")

        # APPROVED -> PUBLISHED without capability_proof
        with pytest.raises(PolicyDeniedError, match="requires explicit capability proof"):
            publisher.publish_artifact(artifact_id, owner_id, None)  # type: ignore

    def test_archive_already_archived_raises(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        publisher.archive_artifact(artifact_id, "owner-1")
        with pytest.raises(InvalidStateTransitionError, match="Already archived"):
            publisher.archive_artifact(artifact_id, "owner-1")


# ---------------------------------------------------------------------------
# Policy check tests
# ---------------------------------------------------------------------------


class TestPolicyChecks:
    def test_policy_checks_pass(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        checks = [
            PolicyCheck(policy_name="content_scan", passed=True, reason="Clean"),
            PolicyCheck(policy_name="license_check", passed=True, reason="MIT"),
        ]
        publisher.submit_artifact(artifact_id, "owner-1", policy_checks=checks)
        artifact = publisher.get_artifact(artifact_id)
        assert len(artifact.policy_checks) == 2
        assert artifact.state == PublishState.SUBMITTED.value

    def test_policy_checks_fail_raises(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        checks = [
            PolicyCheck(policy_name="content_scan", passed=True, reason="Clean"),
            PolicyCheck(policy_name="security_scan", passed=False, reason="Contains malware signature"),
        ]
        with pytest.raises(PolicyDeniedError, match="security_scan"):
            publisher.submit_artifact(artifact_id, "owner-1", policy_checks=checks)
        # Artifact should still be in DRAFT
        assert publisher.get_artifact(artifact_id).state == PublishState.DRAFT.value


# ---------------------------------------------------------------------------
# Review tests
# ---------------------------------------------------------------------------


class TestReviews:
    def test_review_records_are_stored(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"

        publisher.submit_artifact(artifact_id, owner_id)
        publisher.start_review(artifact_id, reviewer_id)
        publisher.review_artifact(
            artifact_id,
            reviewer_id,
            ReviewDecision.APPROVE.value,
            reason="All checks passed",
            evidence={"test_results": "passed"},
        )

        reviews = publisher.get_reviews(artifact_id)
        assert len(reviews) == 1
        assert reviews[0]["reviewer_id"] == reviewer_id
        assert reviews[0]["decision"] == ReviewDecision.APPROVE.value
        assert reviews[0]["reason"] == "All checks passed"
        assert reviews[0]["evidence"]["test_results"] == "passed"

    def test_multiple_reviews(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id

        # First review: reject
        publisher.submit_artifact(artifact_id, owner_id)
        publisher.start_review(artifact_id, "reviewer-1")
        publisher.review_artifact(artifact_id, "reviewer-1", ReviewDecision.REJECT.value, reason="Not ready")

        reviews = publisher.get_reviews(artifact_id)
        assert len(reviews) == 1

        # Return to draft and resubmit
        publisher.return_to_draft(artifact_id, owner_id, reason="Fixed issues")
        publisher.submit_artifact(artifact_id, owner_id)
        publisher.start_review(artifact_id, "reviewer-2")
        publisher.review_artifact(artifact_id, "reviewer-2", ReviewDecision.APPROVE.value, reason="Now ready")

        reviews = publisher.get_reviews(artifact_id)
        assert len(reviews) == 2
        assert reviews[0]["reviewer_id"] == "reviewer-1"
        assert reviews[0]["decision"] == ReviewDecision.REJECT.value
        assert reviews[1]["reviewer_id"] == "reviewer-2"
        assert reviews[1]["decision"] == ReviewDecision.APPROVE.value


# ---------------------------------------------------------------------------
# Event tests
# ---------------------------------------------------------------------------


class TestEvents:
    def test_events_are_recorded(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"
        capability_proof = {"proof_type": "capability_token", "token": "event-token"}

        full_publish_flow(publisher, artifact_id, owner_id, reviewer_id, capability_proof)

        events = publisher.get_events(artifact_id)
        # Expected events: submit, start_review, approve, publish
        assert len(events) >= 4
        event_types = [e["event_type"] for e in events]
        assert "state_transition" in event_types

        # Check state transitions in order
        states = [(e["from_state"], e["to_state"]) for e in events if e["event_type"] == "state_transition"]
        assert (PublishState.DRAFT.value, PublishState.SUBMITTED.value) in states
        assert (PublishState.SUBMITTED.value, PublishState.UNDER_REVIEW.value) in states
        assert (PublishState.UNDER_REVIEW.value, PublishState.APPROVED.value) in states
        assert (PublishState.APPROVED.value, PublishState.PUBLISHED.value) in states


# ---------------------------------------------------------------------------
# Listing/filtering tests
# ---------------------------------------------------------------------------


class TestListing:
    def test_list_all_artifacts(self, publisher: MarketplacePublisher) -> None:
        create_instrument_artifact(publisher, "o1", "i1", "1.0", "", "ai://instrument/i1")
        create_verifier_artifact(publisher, "o2", "v1", "1.0", "", "ai://verifier/v1")
        create_agent_artifact(publisher, "o3", "a1", "1.0", "", "ai://agent/a1")

        all_artifacts = publisher.list_artifacts()
        assert len(all_artifacts) == 3

    def test_list_by_kind(self, publisher: MarketplacePublisher) -> None:
        create_instrument_artifact(publisher, "o1", "i1", "1.0", "", "ai://instrument/i1")
        create_instrument_artifact(publisher, "o2", "i2", "1.0", "", "ai://instrument/i2")
        create_verifier_artifact(publisher, "o3", "v1", "1.0", "", "ai://verifier/v1")

        instruments = publisher.list_artifacts(kind=ArtifactKind.INSTRUMENT.value)
        assert len(instruments) == 2

        verifiers = publisher.list_artifacts(kind=ArtifactKind.VERIFIER.value)
        assert len(verifiers) == 1

        agents = publisher.list_artifacts(kind=ArtifactKind.AGENT.value)
        assert len(agents) == 0

    def test_list_by_owner(self, publisher: MarketplacePublisher) -> None:
        create_instrument_artifact(publisher, "owner-a", "i1", "1.0", "", "ai://instrument/i1")
        create_instrument_artifact(publisher, "owner-b", "i2", "1.0", "", "ai://instrument/i2")
        create_instrument_artifact(publisher, "owner-a", "i3", "1.0", "", "ai://instrument/i3")

        owner_a = publisher.list_artifacts(owner_id="owner-a")
        assert len(owner_a) == 2

        owner_b = publisher.list_artifacts(owner_id="owner-b")
        assert len(owner_b) == 1

    def test_list_by_state(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id

        drafts = publisher.list_artifacts(state=PublishState.DRAFT.value)
        assert len(drafts) == 1

        publisher.submit_artifact(artifact_id, owner_id)
        submitted = publisher.list_artifacts(state=PublishState.SUBMITTED.value)
        assert len(submitted) == 1
        drafts = publisher.list_artifacts(state=PublishState.DRAFT.value)
        assert len(drafts) == 0


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_dict_roundtrip(self, instrument_artifact: PublishingArtifact) -> None:
        data = instrument_artifact.to_dict()
        restored = PublishingArtifact.from_dict(data)
        assert restored.artifact_id == instrument_artifact.artifact_id
        assert restored.kind == instrument_artifact.kind
        assert restored.owner_id == instrument_artifact.owner_id
        assert restored.state == instrument_artifact.state
        assert restored.metadata.name == instrument_artifact.metadata.name
        assert restored.metadata.version == instrument_artifact.metadata.version
        assert restored.content_ref == instrument_artifact.content_ref
        assert restored.required_capabilities == instrument_artifact.required_capabilities
        assert restored.verifier_refs == instrument_artifact.verifier_refs

    def test_to_json_roundtrip(self, instrument_artifact: PublishingArtifact) -> None:
        json_str = instrument_artifact.to_json()
        restored = PublishingArtifact.from_json(json_str)
        assert restored.artifact_id == instrument_artifact.artifact_id
        assert restored.kind == instrument_artifact.kind
        assert restored.state == instrument_artifact.state

    def test_json_after_state_changes(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"
        capability_proof = {"proof_type": "capability_token", "token": "serial-token"}

        full_publish_flow(publisher, artifact_id, owner_id, reviewer_id, capability_proof)

        artifact = publisher.get_artifact(artifact_id)
        json_str = artifact.to_json()
        restored = PublishingArtifact.from_json(json_str)
        assert restored.state == PublishState.PUBLISHED.value
        assert len(restored.events) >= 4
        assert len(restored.reviews) == 1

    def test_from_dict_with_missing_fields(self) -> None:
        data = {}
        artifact = PublishingArtifact.from_dict(data)
        assert artifact.artifact_id != ""
        assert artifact.state == PublishState.DRAFT.value
        assert artifact.metadata.name == ""
        assert artifact.content_ref == ""

    def test_serialization_error_on_bad_json(self) -> None:
        with pytest.raises(SerializationError):
            PublishingArtifact.from_json("not valid json")


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_require_artifact_not_found(self, publisher: MarketplacePublisher) -> None:
        with pytest.raises(KeyError, match="not found"):
            publisher.require_artifact("nonexistent")

    def test_get_artifact_nonexistent(self, publisher: MarketplacePublisher) -> None:
        assert publisher.get_artifact("nonexistent") is None

    def test_return_to_draft_from_invalid_state(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        # DRAFT -> return_to_draft is invalid
        with pytest.raises(InvalidStateTransitionError, match="Cannot return to draft"):
            publisher.return_to_draft(artifact_id, "owner-1")

    def test_return_to_draft_from_approved(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"

        publisher.submit_artifact(artifact_id, owner_id)
        publisher.start_review(artifact_id, reviewer_id)
        publisher.review_artifact(artifact_id, reviewer_id, ReviewDecision.APPROVE.value, reason="ok")

        # APPROVED -> return_to_draft is invalid
        with pytest.raises(InvalidStateTransitionError, match="Cannot return to draft"):
            publisher.return_to_draft(artifact_id, owner_id)

    def test_full_publish_flow_convenience(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"
        capability_proof = {"proof_type": "capability_token", "token": "flow-token"}

        artifact = full_publish_flow(publisher, artifact_id, owner_id, reviewer_id, capability_proof)
        assert artifact.state == PublishState.PUBLISHED.value
        assert len(artifact.events) >= 4
        assert len(artifact.reviews) == 1

    def test_full_publish_flow_with_policy_checks(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"
        capability_proof = {"proof_type": "capability_token", "token": "policy-token"}
        policy_checks = [
            PolicyCheck(policy_name="scan", passed=True, reason="Clean"),
        ]

        artifact = full_publish_flow(publisher, artifact_id, owner_id, reviewer_id, capability_proof, policy_checks)
        assert artifact.state == PublishState.PUBLISHED.value
        assert len(artifact.policy_checks) == 1

    def test_invalid_review_decision_raises(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"

        publisher.submit_artifact(artifact_id, owner_id)
        publisher.start_review(artifact_id, reviewer_id)

        with pytest.raises(InvalidArtifactError, match="Invalid review decision"):
            publisher.review_artifact(artifact_id, reviewer_id, "invalid_decision")

    def test_events_include_actor_and_timestamps(self, publisher: MarketplacePublisher, instrument_artifact: PublishingArtifact) -> None:
        artifact_id = instrument_artifact.artifact_id
        owner_id = instrument_artifact.owner_id
        reviewer_id = "reviewer-1"
        capability_proof = {"proof_type": "capability_token", "token": "ts-token"}

        full_publish_flow(publisher, artifact_id, owner_id, reviewer_id, capability_proof)

        events = publisher.get_events(artifact_id)
        for event in events:
            assert "event_id" in event
            assert "event_type" in event
            assert "actor_id" in event
            assert "from_state" in event
            assert "to_state" in event
            assert "timestamp" in event
            assert event["timestamp"] != ""

    def test_artifact_metadata_extra_fields(self, publisher: MarketplacePublisher) -> None:
        metadata = ArtifactMetadata(
            name="extra",
            version="1.0",
            description="With extra fields",
            author_id="author-1",
            tags=["extra"],
            external_url="https://example.com",
            extra={"custom_field": "value", "nested": {"key": 42}},
        )
        artifact = publisher.create_artifact(
            kind=ArtifactKind.INSTRUMENT.value,
            owner_id="owner-1",
            metadata=metadata,
            content_ref="ai://instrument/extra",
        )
        assert artifact.metadata.external_url == "https://example.com"
        assert artifact.metadata.extra["custom_field"] == "value"
        assert artifact.metadata.extra["nested"]["key"] == 42

    def test_multiple_artifacts_same_owner(self, publisher: MarketplacePublisher) -> None:
        a1 = create_instrument_artifact(publisher, "owner-x", "i1", "1.0", "", "ai://instrument/i1")
        a2 = create_instrument_artifact(publisher, "owner-x", "i2", "1.0", "", "ai://instrument/i2")
        a3 = create_verifier_artifact(publisher, "owner-x", "v1", "1.0", "", "ai://verifier/v1")

        owner_artifacts = publisher.list_artifacts(owner_id="owner-x")
        assert len(owner_artifacts) == 3
        assert a1.artifact_id != a2.artifact_id
        assert a2.artifact_id != a3.artifact_id
