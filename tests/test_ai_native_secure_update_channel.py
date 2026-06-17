"""
Tests for the secure update channel module.
Exercises success, denial/failure, serialization, and an edge case.
"""

import json
import secrets

import pytest

from agent_environment_lab.ai_native.secure_update_channel import (
    UpdateChannel,
    UpdateMetadata,
    UpdateRecord,
    UpdateState,
    CanaryPolicy,
    CanaryState,
    generate_update_keypair,
    SignatureVerificationError,
    CanaryRuleError,
    MigrationError,
    RollbackError,
    UpdateAlreadyAppliedError,
    UpdateNotAppliedError,
    PolicyDeniedError,
)


@pytest.fixture
def channel_keypair():
    return generate_update_keypair()


@pytest.fixture
def channel(channel_keypair):
    seed, pub = channel_keypair
    return UpdateChannel("stable", pub, private_key_seed=seed)


@pytest.fixture
def channel_with_authorizer(channel_keypair):
    seed, pub = channel_keypair

    def authorizer(action, proof):
        if proof != "valid_token":
            raise PolicyDeniedError(f"Authorization denied for {action}: missing proof")
    return UpdateChannel("stable", pub, private_key_seed=seed, authorizer=authorizer)


def _make_update(channel, version="1.0.0", payload=None):
    if payload is None:
        payload = {"description": "Test update"}
    return channel.propose_update(version, payload)


class TestSignatureVerification:
    def test_propose_and_verify_success(self, channel):
        meta = _make_update(channel)
        assert channel.verify_update(meta)

    def test_signature_failure_with_wrong_key(self, channel):
        meta = _make_update(channel)
        # Corrupt signature
        bad_meta = UpdateMetadata(
            **{**meta.__dict__, "signature": "00" * 64}
        )
        assert not channel.verify_update(bad_meta)

    def test_apply_update_invalid_signature_raises(self, channel):
        meta = _make_update(channel)
        bad_meta = UpdateMetadata(
            **{**meta.__dict__, "signature": "ff" * 64}
        )
        with pytest.raises(SignatureVerificationError):
            channel.apply_update(bad_meta)


class TestApplyUpdate:
    def test_success(self, channel):
        meta = _make_update(channel)
        record = channel.apply_update(meta)
        assert record.state == UpdateState.APPLIED
        assert record.version == "1.0.0"

    def test_already_applied_raises(self, channel):
        meta = _make_update(channel)
        channel.apply_update(meta)
        with pytest.raises(UpdateAlreadyAppliedError):
            channel.apply_update(meta)

    def test_preflight_failure(self, channel):
        def preflight(meta):
            return False, "compatible version not met"
        channel.preflight_check = preflight
        meta = _make_update(channel)
        with pytest.raises(MigrationError, match="compatible version"):
            channel.apply_update(meta)

    def test_canary_rule_failure_manual_approval(self, channel):
        channel.canary_policy = CanaryPolicy(rule_type="manual")
        meta = _make_update(channel)
        canary = CanaryState(
            update_id=meta.update_id,
            rule_type="manual",
            start_time="2025-01-01T00:00:00Z",
            percentage=0,
            manual_approval_received=False,
        )
        with pytest.raises(CanaryRuleError):
            channel.apply_update(meta, canary_state=canary)

    def test_canary_rule_pass_manual_approved(self, channel):
        channel.canary_policy = CanaryPolicy(rule_type="manual")
        meta = _make_update(channel)
        canary = CanaryState(
            update_id=meta.update_id,
            rule_type="manual",
            start_time="2025-01-01T00:00:00Z",
            percentage=0,
            manual_approval_received=True,
        )
        record = channel.apply_update(meta, canary_state=canary)
        assert record.state == UpdateState.APPLIED

    def test_authorizer_denies_apply(self, channel_with_authorizer):
        meta = _make_update(channel_with_authorizer)
        with pytest.raises(PolicyDeniedError, match="missing proof"):
            channel_with_authorizer.apply_update(meta, proof=None)

    def test_authorizer_allows_with_token(self, channel_with_authorizer):
        meta = _make_update(channel_with_authorizer)
        record = channel_with_authorizer.apply_update(meta, proof="valid_token")
        assert record.state == UpdateState.APPLIED


class TestRollback:
    def test_rollback_success(self, channel):
        meta = _make_update(channel)
        record = channel.apply_update(meta)
        rolled = channel.rollback(record.record_id)
        assert rolled.state == UpdateState.ROLLED_BACK

    def test_rollback_not_applied_raises(self, channel):
        with pytest.raises(UpdateNotAppliedError):
            channel.rollback("nonexistent_id")

    def test_rollback_already_rolled_back_raises(self, channel):
        meta = _make_update(channel)
        record = channel.apply_update(meta)
        channel.rollback(record.record_id)
        with pytest.raises(UpdateNotAppliedError):
            channel.rollback(record.record_id)

    def test_rollback_function_called(self, channel):
        called = []

        def rollback_fn(record):
            called.append(record.update_id)

        channel.rollback_fn = rollback_fn
        meta = _make_update(channel)
        record = channel.apply_update(meta)
        channel.rollback(record.record_id)
        assert called == [meta.update_id]

    def test_rollback_authorizer_denies(self, channel_with_authorizer):
        meta = _make_update(channel_with_authorizer)
        record = channel_with_authorizer.apply_update(meta, proof="valid_token")
        with pytest.raises(PolicyDeniedError, match="missing proof"):
            channel_with_authorizer.rollback(record.record_id, proof=None)

    def test_rollback_function_failure_propagates(self, channel):
        def fail_fn(record):
            raise RuntimeError("boom")
        channel.rollback_fn = fail_fn
        meta = _make_update(channel)
        record = channel.apply_update(meta)
        with pytest.raises(RollbackError, match="boom"):
            channel.rollback(record.record_id)
        # State should still be APPLIED (since rollback failed)
        rec = channel.get_record(record.record_id)
        assert rec.state == UpdateState.APPLIED


class TestSerialization:
    def test_update_metadata_roundtrip(self):
        meta = UpdateMetadata(
            update_id="upd_123",
            version="2.0.0",
            channel="stable",
            release_date="2025-03-01T00:00:00Z",
            changelog="Fixes",
            signature="abcd1234",
            payload={"key": "value"},
        )
        data = meta.to_dict()
        restored = UpdateMetadata.from_dict(data)
        assert restored == meta

    def test_update_record_roundtrip(self):
        rec = UpdateRecord(
            record_id="rec_1",
            update_id="upd_1",
            version="1.0.0",
            channel="stable",
            state=UpdateState.APPLIED,
            applied_at="2025-01-01T00:00:00Z",
            error="",
        )
        data = rec.to_dict()
        restored = UpdateRecord.from_dict(data)
        assert restored.state == UpdateState.APPLIED
        assert restored == rec

    def test_channel_serialization_roundtrip(self, channel):
        meta = _make_update(channel)
        channel.apply_update(meta)
        data = channel.to_dict()
        restored = UpdateChannel.from_dict(data, public_key=channel.public_key)
        assert restored.channel_name == channel.channel_name
        assert restored.get_record(list(channel._records.keys())[0]) is not None


class TestEdgeCases:
    def test_update_with_no_preflight_is_allowed(self, channel):
        meta = _make_update(channel)
        record = channel.apply_update(meta)
        assert record.state == UpdateState.APPLIED

    def test_canary_percentage_rule(self, channel):
        channel.canary_policy = CanaryPolicy(rule_type="percentage", percentage_target=50)
        meta = _make_update(channel)
        canary = CanaryState(
            update_id=meta.update_id,
            rule_type="percentage",
            start_time="2025-01-01T00:00:00Z",
            percentage=30,  # below target
        )
        with pytest.raises(CanaryRuleError):
            channel.apply_update(meta, canary_state=canary)
        canary = CanaryState(
            update_id=meta.update_id,
            rule_type="percentage",
            start_time="2025-01-01T00:00:00Z",
            percentage=60,  # above target
        )
        record = channel.apply_update(meta, canary_state=canary)
        assert record.state == UpdateState.APPLIED

    def test_apply_update_clears_canary_state(self, channel):
        channel.canary_policy = CanaryPolicy(rule_type="manual")
        meta = _make_update(channel)
        canary = CanaryState(
            update_id=meta.update_id,
            rule_type="manual",
            start_time="2025-01-01T00:00:00Z",
            percentage=0,
            manual_approval_received=True,
        )
        channel.set_canary_state(canary)
        channel.apply_update(meta, canary_state=canary)
        assert channel.get_canary_state(meta.update_id) is None

    def test_different_keys_for_signing_and_verification(self):
        seed_a, pub_a = generate_update_keypair()
        seed_b, pub_b = generate_update_keypair()
        # Channel expects to verify with pub_a, but we sign with pub_b's key
        channel = UpdateChannel("stable", pub_a, private_key_seed=seed_b)
        meta = channel.propose_update("1.0.0", {})
        # update was signed with seed_b, so verification with pub_a should fail
        assert not channel.verify_update(meta)
