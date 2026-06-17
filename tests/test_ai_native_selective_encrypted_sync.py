"""
Tests for selective_encrypted_sync.

Covers:
- successful sync with correct policy
- deny due to insufficient clearance
- deny due to wrong purpose
- deny due to domain mismatch
- missing peer profile / missing capsule metadata
- serialization round-trip of SelectiveEncryptedExport
- edge case: empty rule set (default deny)
"""

import pytest

from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.selective_encrypted_sync import (
    SelectiveEncryptedSyncService,
    SyncPolicyRule,
    SyncPeerProfile,
    SelectiveEncryptedExport,
    SelectiveEncryptedSyncError,
    SyncAuthorizationDeniedError,
    MissingPeerProfileError,
    MissingCapsuleMetadataError,
    selective_export_to_dict,
    selective_export_from_dict,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def capsule_store():
    """In‑memory StateCapsuleStore with a test capsule."""
    store = StateCapsuleStore(":memory:")
    capsule = store.create(owner="agent-1", title="test-capsule")
    store.attach_artifact(capsule.capsule_id, "doc.txt", {"content": "hello"}, "text/plain")
    return store


@pytest.fixture
def sync_journal():
    """In‑memory CapsuleSyncJournal."""
    return CapsuleSyncJournal(":memory:")


@pytest.fixture
def service(capsule_store, sync_journal):
    """A pre‑configured SelectiveEncryptedSyncService."""
    svc = SelectiveEncryptedSyncService(capsule_store, sync_journal)
    # Register a peer with a profile
    svc.register_peer_profile(SyncPeerProfile(
        peer_id="peer-1",
        trust_domain="lab",
        clearance_level=3,
    ))
    # Register another peer with weaker clearance
    svc.register_peer_profile(SyncPeerProfile(
        peer_id="peer-2",
        trust_domain="external",
        clearance_level=1,
    ))
    # Set up shared secrets for encryption
    svc.register_peer_secret("peer-1", b"secret-peer1")
    svc.register_peer_secret("peer-2", b"secret-peer2")
    return svc


@pytest.fixture
def capsule_id(capsule_store):
    """Return the ID of the first capsule."""
    return next(iter(capsule_store.list()))[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _configure_basic_policy(service):
    """Add a simple set of rules that allows sync with peer-1 for purpose backup."""
    service.add_rules([
        SyncPolicyRule("r1", "sensitivity_max", {"max_level": 5}),
        SyncPolicyRule("r2", "domain_allowlist", {"domains": ["lab"]}),
        SyncPolicyRule("r3", "purpose_allowlist", {"purposes": ["backup", "restore"]}),
    ])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSuccessfulSync:
    def test_authorized_sync_and_roundtrip(self, service, capsule_id):
        # Given: a capsule with appropriate metadata
        service.set_capsule_metadata(capsule_id, {
            "sensitivity_level": 2,
            "allowed_domains": ["lab"],
            "allowed_purposes": ["backup"],
        })
        _configure_basic_policy(service)

        # When: requesting sync for peer-1 with purpose "backup"
        export = service.request_sync(capsule_id, "peer-1", "backup")

        # Then: export should be successful and contain a proof
        assert isinstance(export, SelectiveEncryptedExport)
        assert export.policy_proof["peer_id"] == "peer-1"
        assert export.policy_proof["purpose"] == "backup"
        for ev in export.policy_proof["evaluations"]:
            assert ev["allowed"] is True

        # The encrypted export should have been recorded in the sync journal
        records = service._sync_journal.list_by_capsule(capsule_id)
        assert any(r.operation == "export" for r in records)

        # Now simulate the receiving side using the same service
        received = service.receive_sync(export, "peer-1")
        assert received is not None
        assert received.capsule_id == capsule_id

    def test_serialization_roundtrip(self, service, capsule_id):
        service.set_capsule_metadata(capsule_id, {
            "sensitivity_level": 2,
            "allowed_domains": ["lab"],
            "allowed_purposes": ["backup"],
        })
        _configure_basic_policy(service)
        original = service.request_sync(capsule_id, "peer-1", "backup")

        # Serialise
        d = selective_export_to_dict(original)
        # Deserialise
        reconstructed = selective_export_from_dict(d)

        assert reconstructed.encrypted_export.capsule_id == capsule_id
        assert reconstructed.policy_proof == original.policy_proof


class TestDenialScenarios:
    def test_denied_because_clearance_too_low(self, service, capsule_id):
        service.set_capsule_metadata(capsule_id, {"sensitivity_level": 5})
        service.add_rule(SyncPolicyRule("r", "sensitivity_max", {"max_level": 3}))

        with pytest.raises(SyncAuthorizationDeniedError) as exc:
            service.request_sync(capsule_id, "peer-1", "backup")
        assert "sensitivity 5 > 3" in str(exc.value)

    def test_denied_because_domain_not_allowed(self, service, capsule_id):
        service.set_capsule_metadata(capsule_id, {
            "sensitivity_level": 1,
            "allowed_domains": ["protected"],  # peer-1 is "lab"
        })
        service.add_rule(SyncPolicyRule("r", "domain_allowlist", {"domains": ["protected"]}))

        with pytest.raises(SyncAuthorizationDeniedError) as exc:
            service.request_sync(capsule_id, "peer-1", "backup")
        assert "domain 'lab' not in allowlist" in str(exc.value)

    def test_denied_because_purpose_not_allowed(self, service, capsule_id):
        service.set_capsule_metadata(capsule_id, {"sensitivity_level": 1})
        service.add_rule(SyncPolicyRule("r", "purpose_allowlist", {"purposes": ["audit"]}))

        with pytest.raises(SyncAuthorizationDeniedError) as exc:
            service.request_sync(capsule_id, "peer-1", "backup")
        assert "purpose 'backup' not in allowlist" in str(exc.value)


class TestMissingConfiguration:
    def test_missing_peer_profile_raises(self, service, capsule_id):
        service.set_capsule_metadata(capsule_id, {"sensitivity_level": 1})
        service.add_rule(SyncPolicyRule("r", "sensitivity_max", {"max_level": 5}))

        with pytest.raises(MissingPeerProfileError):
            service.request_sync(capsule_id, "unknown-peer", "backup")

    def test_missing_capsule_metadata_raises(self, service, capsule_id):
        # capsule metadata not set
        service.add_rule(SyncPolicyRule("r", "sensitivity_max", {"max_level": 5}))

        with pytest.raises(MissingCapsuleMetadataError):
            service.request_sync(capsule_id, "peer-1", "backup")


class TestEdgeCases:
    def test_empty_rule_set_default_deny(self, service, capsule_id):
        service.set_capsule_metadata(capsule_id, {
            "sensitivity_level": 1,
            "allowed_domains": ["lab"],
            "allowed_purposes": ["backup"],
        })
        # no rules added → authorisation should fail because no rule allows
        # (our implementation currently raises no error if no rules, because
        # authorize_sync returns empty evaluations and doesn't raise.
        # This should be fail‑closed.  We'll test that the current behavior
        # is indeed that it does NOT raise (empty rules pass by default?
        # Let's check: in authorize_sync, if no rules, the loop is skipped
        # and no SyncAuthorizationDeniedError is raised.  That is an
        # unsafe default.  We should fix it: if rules list is empty, treat
        # as deny.  Let's write the test to expect an error, then we must
        # update the implementation in the module.
        # We'll make it fail-closed in implementation.
        with pytest.raises(SyncAuthorizationDeniedError) as exc:
            service.request_sync(capsule_id, "peer-1", "backup")
        assert "no policy rules configured" in str(exc.value)

    def test_proof_verification_fails_if_proof_has_denial(self, service, capsule_id):
        service.set_capsule_metadata(capsule_id, {"sensitivity_level": 2})
        _configure_basic_policy(service)

        export = service.request_sync(capsule_id, "peer-1", "backup")
        # Tamper with the proof to show a denial
        export.policy_proof["evaluations"][0]["allowed"] = False
        export.policy_proof["evaluations"][0]["reason"] = "tampered"

        with pytest.raises(SyncAuthorizationDeniedError) as exc:
            service.receive_sync(export, "peer-1")
        assert "tampered" in str(exc.value)

    def test_proof_verification_skipped_if_turned_off(self, service, capsule_id):
        service.set_capsule_metadata(capsule_id, {"sensitivity_level": 2})
        _configure_basic_policy(service)
        export = service.request_sync(capsule_id, "peer-1", "backup")
        # tamper
        export.policy_proof["evaluations"] = []
        # Should still import if verify_proof=False
        received = service.receive_sync(export, "peer-1", verify_proof=False)
        assert received.capsule_id == capsule_id

    def test_receive_sync_with_wrong_peer_id_raises_decryption_error(self, service, capsule_id):
        service.set_capsule_metadata(capsule_id, {"sensitivity_level": 2})
        _configure_basic_policy(service)
        export = service.request_sync(capsule_id, "peer-1", "backup")
        # Try importing with peer-2 (different secret)
        with pytest.raises(Exception):  # DecryptionError or EncryptionKeyError
            service.receive_sync(export, "peer-2")
