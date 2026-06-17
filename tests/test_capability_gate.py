from __future__ import annotations

import json
import base64
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import inspect
from pathlib import Path
import re
import tempfile
from typing import Any
import unittest

from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
from agent_environment_lab.capabilities import (
    TAG_EXTERNAL_COMMUNICATION,
    TAG_FINANCIAL,
    TAG_IRREVERSIBLE,
    TAG_SCHEDULE_CHANGE,
    TAG_SENSITIVE_DATA,
    CapabilityGate,
    CapabilityToken,
    FileBackedRevocationStore,
    InMemoryRevocationStore,
    IssuerRegistry,
    RevocationFeed,
    _canonical,
    _sign,
    ed25519_public_key_from_seed,
)
from agent_environment_lab.domains.triage import triage_definitions
from agent_environment_lab.event_store import EventStore
from agent_environment_lab.models import Action, Entity, Plan, SimulationResult
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime, StagedDecision


KEY = b"test-signing-key-32-bytes-long!!"
ED25519_TEST_SEED = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
ED25519_TEST_PUBLIC = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
ED25519_SEED_TWO = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")


class _Raises:
    def __init__(self, exc_type: type[BaseException], match: str) -> None:
        self._exc_type = exc_type
        self._match = match

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object,
    ) -> bool:
        if exc_type is None or exc is None:
            raise AssertionError(f"{self._exc_type.__name__} was not raised")
        if not issubclass(exc_type, self._exc_type):
            return False
        if not re.search(self._match, str(exc)):
            raise AssertionError(f"{exc!r} does not match {self._match!r}")
        return True


class _PytestCompat:
    @staticmethod
    def raises(exc_type: type[BaseException], match: str) -> _Raises:
        return _Raises(exc_type, match)


pytest = _PytestCompat()


def _utc(offset_seconds: int = 0) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=offset_seconds)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _write_jwks(path: Path, keys: dict[str, bytes]) -> None:
    path.write_text(
        json.dumps(
            {
                "keys": [
                    {
                        "kty": "OKP",
                        "crv": "Ed25519",
                        "alg": "EdDSA",
                        "kid": kid,
                        "x": _b64url(public_key),
                    }
                    for kid, public_key in keys.items()
                ]
            }
        ),
        encoding="utf-8",
    )


def _noop_schema(state: object, entity: Entity) -> list[Action]:
    return []


def _noop_effect(state: object, action: Action) -> None:
    return None


def _def(
    kind: str,
    *,
    reversible: bool = True,
    tags: tuple[str, ...] = (),
    required_capabilities: tuple[str, ...] = (),
) -> ActionDefinition:
    return ActionDefinition(
        kind=kind,
        schema=_noop_schema,
        effect=_noop_effect,
        reversible=reversible,
        metadata={"tags": list(tags)} if tags else {},
        required_capabilities=list(required_capabilities),
    )


def _registry(*defs: ActionDefinition) -> ActionRegistry:
    registry = ActionRegistry()
    registry.register_all(list(defs))
    return registry


def _gate() -> CapabilityGate:
    return CapabilityGate(signing_key=KEY)


def _issue(
    gate: CapabilityGate,
    *,
    adapter: str = "fixture",
    allowed_actions: tuple[str, ...] = ("read",),
    granted_capabilities: tuple[str, ...] = (),
    target_ids: tuple[str, ...] | None = None,
    caveats: tuple[str, ...] = (),
    ttl_seconds: int = 3600,
    expires_at: str | None = None,
    alg: str = "HS256",
    iss: str | None = None,
    aud: str | None = None,
    kid: str | None = None,
    signing_key: bytes | None = None,
) -> str:
    token = gate.issue(
        subject="agent:test",
        adapter=adapter,
        allowed_actions=allowed_actions,
        granted_capabilities=granted_capabilities,
        target_ids=target_ids,
        caveats=caveats,
        ttl_seconds=ttl_seconds,
        expires_at=expires_at,
        alg=alg,  # type: ignore[arg-type]
        iss=iss,
        aud=aud,
        kid=kid,
        signing_key=signing_key,
    )
    return token.token_id


def _authorize(
    gate: CapabilityGate,
    cap_id: str,
    action: Action | None = None,
    *,
    adapter: str = "fixture",
    action_def: ActionDefinition | None = None,
):
    return gate.authorize_action(
        action or Action(kind="read", target_id="doc_1", capability_id=cap_id),
        adapter,
        action_def or _def("read"),
        cap_id,
    )


def test_issue_minimum_valid_token_authorizes() -> None:
    gate = _gate()
    cap_id = _issue(gate)
    decision = _authorize(gate, cap_id)
    assert decision.allowed is True
    assert decision.reason == "ok"


def test_issue_max_rich_token_preserves_fields() -> None:
    gate = _gate()
    token = gate.issue(
        subject="agent:max",
        adapter="gmail",
        allowed_actions=("draft_reply", "send_reply"),
        target_ids=("msg_1", "msg_2"),
        caveats=("no_irreversible", "require_param:reviewed=true"),
        ttl_seconds=120,
    )
    assert token.subject == "agent:max"
    assert token.adapter == "gmail"
    assert token.allowed_actions == ("draft_reply", "send_reply")
    assert token.granted_capabilities == ()
    assert token.target_ids == ("msg_1", "msg_2")
    assert token.caveats == ("no_irreversible", "require_param:reviewed=true")
    assert token.parent_id is None
    assert len(token.signature) == 64


def test_issue_with_alg_hs256_is_default_and_authorizes() -> None:
    gate = _gate()
    token = gate.issue(subject="agent:test", adapter="fixture", allowed_actions=("read",))
    assert token.alg == "HS256"
    assert token.iss is None
    assert token.aud is None
    assert token.kid is None
    assert _authorize(gate, token.token_id).allowed is True


def test_issue_with_alg_eddsa_round_trips_with_issuer_registry() -> None:
    assert ed25519_public_key_from_seed(ED25519_TEST_SEED) == ED25519_TEST_PUBLIC
    registry = IssuerRegistry()
    registry.register_issuer(
        "https://issuer.example.test",
        "test-ed25519-1",
        "EdDSA",
        ED25519_TEST_PUBLIC,
    )
    gate = CapabilityGate(
        signing_key=ED25519_TEST_SEED,
        issuer_registry=registry,
        audience="fixture",
    )
    token = gate.issue(
        subject="agent:test",
        adapter="fixture",
        allowed_actions=("read",),
        alg="EdDSA",
        iss="https://issuer.example.test",
        aud="fixture",
        kid="test-ed25519-1",
    )
    assert token.alg == "EdDSA"
    assert len(token.signature) == 128
    assert _authorize(gate, token.token_id).allowed is True


def test_audience_mismatch_denies() -> None:
    gate = _gate()
    cap_id = _issue(gate, aud="other-service")
    decision = _authorize(gate, cap_id, adapter="fixture")
    assert decision.allowed is False
    assert "audience" in decision.reason


def test_unknown_issuer_denies() -> None:
    gate = CapabilityGate(
        signing_key=ED25519_TEST_SEED,
        issuer_registry=IssuerRegistry(),
        audience="fixture",
    )
    cap_id = _issue(
        gate,
        alg="EdDSA",
        iss="https://unknown.example.test",
        aud="fixture",
        kid="test-ed25519-1",
    )
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert decision.reason == "unknown issuer"


def test_kid_rotation_allows_multiple_registered_keys() -> None:
    seed_two = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    public_two = ed25519_public_key_from_seed(seed_two)
    registry = IssuerRegistry()
    registry.register_issuer("https://issuer.example.test", "old", "EdDSA", ED25519_TEST_PUBLIC)
    registry.register_issuer("https://issuer.example.test", "new", "EdDSA", public_two)
    gate = CapabilityGate(
        signing_key=ED25519_TEST_SEED,
        issuer_registry=registry,
        audience="fixture",
    )
    old_id = _issue(
        gate,
        alg="EdDSA",
        iss="https://issuer.example.test",
        aud="fixture",
        kid="old",
        signing_key=ED25519_TEST_SEED,
    )
    new_id = _issue(
        gate,
        alg="EdDSA",
        iss="https://issuer.example.test",
        aud="fixture",
        kid="new",
        signing_key=seed_two,
    )
    assert _authorize(gate, old_id).allowed is True
    assert _authorize(gate, new_id).allowed is True


def test_file_backed_store_persists_revocation_across_instantiations() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "revocations.jsonl"
        store = FileBackedRevocationStore(path)
        store.revoke("cap_persist", "test", "2026-01-01T00:00:00Z")

        reopened = FileBackedRevocationStore(path)
        assert reopened.is_revoked("cap_persist") is True
        records = reopened.list_revoked(None)
        assert [record.token_id for record in records] == ["cap_persist"]
        assert records[0].reason == "test"


def test_file_backed_store_supports_incremental_poll() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = FileBackedRevocationStore(Path(tmp) / "revocations.jsonl")
        store.revoke("cap_1", None, "2026-01-01T00:00:00Z")
        store.revoke("cap_2", "second", "2026-01-01T00:01:00Z")
        records, cursor = store.poll(None)
        assert [record.token_id for record in records] == ["cap_1", "cap_2"]
        assert cursor == "2026-01-01T00:01:00Z"

        store.revoke("cap_3", "third", "2026-01-01T00:02:00Z")
        records, cursor = store.poll(cursor)
        assert [record.token_id for record in records] == ["cap_3"]
        assert cursor == "2026-01-01T00:02:00Z"


def test_revocation_feed_sync_imports_new_records() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        feed_path = Path(tmp) / "feed.jsonl"
        feed_path.write_text(
            "\n".join([
                json.dumps({"token_id": "cap_feed_1", "reason": "compromised", "ts": "2026-01-01T00:00:00Z"}),
                json.dumps({"token_id": "cap_feed_2", "reason": None, "ts": "2026-01-01T00:01:00Z"}),
                "",
            ]),
            encoding="utf-8",
        )
        store = InMemoryRevocationStore()
        feed = RevocationFeed(store)

        assert feed.sync(feed_path.as_uri()) == 2
        assert store.is_revoked("cap_feed_1") is True
        assert store.is_revoked("cap_feed_2") is True
        assert feed.sync(feed_path.as_uri()) == 0


def test_jwks_rotation_in_flight_token_still_valid_during_grace() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        current = datetime(2026, 1, 1, tzinfo=timezone.utc)
        jwks_path = Path(tmp) / "issuer.jwks.json"
        public_two = ed25519_public_key_from_seed(ED25519_SEED_TWO)
        _write_jwks(jwks_path, {"old": ED25519_TEST_PUBLIC})
        registry = IssuerRegistry(now=lambda: current)
        registry.register_issuer(
            "https://issuer.example.test",
            "old",
            "EdDSA",
            ED25519_TEST_PUBLIC,
            issuer_jwks_url=jwks_path.as_uri(),
            rotation_grace_seconds=60,
        )
        gate = CapabilityGate(signing_key=ED25519_TEST_SEED, issuer_registry=registry, audience="fixture")
        old_id = _issue(
            gate,
            alg="EdDSA",
            iss="https://issuer.example.test",
            aud="fixture",
            kid="old",
            signing_key=ED25519_TEST_SEED,
        )

        _write_jwks(jwks_path, {"new": public_two})
        registry.refresh_keys("https://issuer.example.test")
        assert _authorize(gate, old_id).allowed is True


def test_jwks_rotation_invalidates_kid_after_grace_period() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        current = datetime(2026, 1, 1, tzinfo=timezone.utc)
        jwks_path = Path(tmp) / "issuer.jwks.json"
        public_two = ed25519_public_key_from_seed(ED25519_SEED_TWO)
        _write_jwks(jwks_path, {"old": ED25519_TEST_PUBLIC})
        registry = IssuerRegistry(now=lambda: current)
        registry.register_issuer(
            "https://issuer.example.test",
            "old",
            "EdDSA",
            ED25519_TEST_PUBLIC,
            issuer_jwks_url=jwks_path.as_uri(),
            rotation_grace_seconds=60,
        )
        gate = CapabilityGate(signing_key=ED25519_TEST_SEED, issuer_registry=registry, audience="fixture")
        old_id = _issue(
            gate,
            alg="EdDSA",
            iss="https://issuer.example.test",
            aud="fixture",
            kid="old",
            signing_key=ED25519_TEST_SEED,
        )

        _write_jwks(jwks_path, {"new": public_two})
        registry.refresh_keys("https://issuer.example.test")
        current = current + timedelta(seconds=61)
        decision = _authorize(gate, old_id)
        assert decision.allowed is False
        assert decision.reason == "key rotated out"


def test_in_memory_store_unchanged_for_backward_compat() -> None:
    gate = _gate()
    cap_id = _issue(gate)
    assert _authorize(gate, cap_id).allowed is True
    gate.revoke(cap_id)
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert decision.reason == "capability revoked"


def test_eddsa_payload_tampering_is_denied() -> None:
    registry = IssuerRegistry()
    registry.register_issuer("https://issuer.example.test", "test-ed25519-1", "EdDSA", ED25519_TEST_PUBLIC)
    gate = CapabilityGate(
        signing_key=ED25519_TEST_SEED,
        issuer_registry=registry,
        audience="fixture",
    )
    cap_id = _issue(
        gate,
        allowed_actions=("read",),
        alg="EdDSA",
        iss="https://issuer.example.test",
        aud="fixture",
        kid="test-ed25519-1",
    )
    token = gate.get(cap_id)
    assert token is not None
    gate._tokens[cap_id] = replace(token, allowed_actions=("read", "delete"))  # type: ignore[attr-defined]
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="delete", target_id="doc_1", capability_id=cap_id),
        action_def=_def("delete"),
    )
    assert decision.allowed is False
    assert "signature invalid" in decision.reason


def test_issue_default_ttl_is_about_one_hour() -> None:
    gate = _gate()
    before = datetime.now(timezone.utc) + timedelta(seconds=3590)
    token = gate.issue(subject="agent:test")
    after = datetime.now(timezone.utc) + timedelta(seconds=3610)
    expires = datetime.fromisoformat(token.expires_at.replace("Z", "+00:00"))
    assert before <= expires <= after


def test_issue_custom_ttl_is_used() -> None:
    gate = _gate()
    before = datetime.now(timezone.utc) + timedelta(seconds=55)
    token = gate.issue(subject="agent:test", ttl_seconds=60)
    after = datetime.now(timezone.utc) + timedelta(seconds=65)
    expires = datetime.fromisoformat(token.expires_at.replace("Z", "+00:00"))
    assert before <= expires <= after


def test_signature_validation_accepts_untampered_token() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("write",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="write", target_id="doc_1", capability_id=cap_id),
        action_def=_def("write"),
    )
    assert decision.allowed is True


def test_signature_tampering_is_denied() -> None:
    gate = _gate()
    cap_id = _issue(gate)
    token = gate.get(cap_id)
    assert token is not None
    gate._tokens[cap_id] = replace(token, signature="0" * 64)  # type: ignore[attr-defined]
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert decision.reason == "capability signature invalid"


def test_payload_tampering_is_denied_even_if_signature_shape_is_valid() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read",))
    token = gate.get(cap_id)
    assert token is not None
    gate._tokens[cap_id] = replace(token, allowed_actions=("read", "delete"))  # type: ignore[attr-defined]
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="delete", target_id="doc_1", capability_id=cap_id),
        action_def=_def("delete"),
    )
    assert decision.allowed is False
    assert "signature invalid" in decision.reason


def test_many_issued_tokens_have_unique_ids_and_valid_signatures() -> None:
    gate = _gate()
    ids = {
        gate.issue(subject=f"agent:{i}", allowed_actions=(f"act_{i}",)).token_id
        for i in range(50)
    }
    assert len(ids) == 50
    for i, cap_id in enumerate(sorted(ids)):
        token = gate.get(cap_id)
        assert token is not None
        decision = _authorize(
            gate,
            token.token_id,
            Action(kind=token.allowed_actions[0], target_id="doc_1", capability_id=token.token_id),
            action_def=_def(token.allowed_actions[0]),
        )
        assert decision.allowed is True, f"token {i} should authorize its action"


def test_authorization_allows_action_in_allowlist() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read", "write"))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="write", target_id="doc_1", capability_id=cap_id),
        action_def=_def("write"),
    )
    assert decision.allowed is True


def test_required_capability_denied_when_token_does_not_grant_label() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("send_reply",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="send_reply", target_id="msg_1", capability_id=cap_id),
        action_def=_def("send_reply", required_capabilities=("triage:send_external",)),
    )
    assert decision.allowed is False
    assert "missing required_capabilities" in decision.reason


def test_required_capability_allows_when_granted_capability_present() -> None:
    gate = _gate()
    cap_id = _issue(
        gate,
        allowed_actions=("send_reply",),
        granted_capabilities=("triage:send_external",),
    )
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="send_reply", target_id="msg_1", capability_id=cap_id),
        action_def=_def("send_reply", required_capabilities=("triage:send_external",)),
    )
    assert decision.allowed is True


def test_required_capability_can_be_granted_by_allowed_actions_for_backcompat() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("send_reply", "triage:send_external"))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="send_reply", target_id="msg_1", capability_id=cap_id),
        action_def=_def("send_reply", required_capabilities=("triage:send_external",)),
    )
    assert decision.allowed is True


def test_required_capabilities_subset_coverage_fails() -> None:
    gate = _gate()
    cap_id = _issue(
        gate,
        allowed_actions=("send_reply",),
        granted_capabilities=("triage:send_external",),
    )
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="send_reply", target_id="msg_1", capability_id=cap_id),
        action_def=_def(
            "send_reply",
            required_capabilities=("triage:send_external", "triage:write_internal"),
        ),
    )
    assert decision.allowed is False
    assert "triage:write_internal" in decision.reason


def test_required_capabilities_existing_triage_actions_authorize_with_demo_grants() -> None:
    gate = _gate()
    defs = [d for d in triage_definitions() if d.kind in {"mark_triaged", "draft_reply", "send_reply"}]
    cap_id = _issue(
        gate,
        allowed_actions=tuple(d.kind for d in defs),
        granted_capabilities=(
            "triage:read",
            "triage:write_draft",
            "triage:send_external",
        ),
    )
    for action_def in defs:
        decision = _authorize(
            gate,
            cap_id,
            Action(kind=action_def.kind, target_id="msg_1", capability_id=cap_id),
            action_def=action_def,
        )
        assert decision.allowed is True, decision.reason


def test_authorization_allows_target_in_target_ids() -> None:
    gate = _gate()
    cap_id = _issue(gate, target_ids=("doc_1", "doc_2"))
    assert _authorize(gate, cap_id).allowed is True


def test_authorization_allows_no_caveats() -> None:
    gate = _gate()
    cap_id = _issue(gate, caveats=())
    assert _authorize(gate, cap_id).allowed is True


def test_authorization_allows_when_all_caveats_satisfied() -> None:
    gate = _gate()
    cap_id = _issue(
        gate,
        caveats=(
            "no_irreversible",
            "no_sensitive_export",
            "no_external_communication",
            "no_schedule_change",
            "no_financial",
            "deny_action:delete",
            "deny_tag:dangerous",
            "require_param:reviewed=true",
        ),
    )
    action = Action(
        kind="read",
        target_id="doc_1",
        params={"reviewed": True},
        capability_id=cap_id,
    )
    decision = _authorize(gate, cap_id, action, action_def=_def("read"))
    assert decision.allowed is True


def test_caveat_no_irreversible_denies_non_reversible_action() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("delete",), caveats=("no_irreversible",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="delete", target_id="doc_1", capability_id=cap_id),
        action_def=_def("delete", reversible=False),
    )
    assert decision.allowed is False
    assert decision.caveat == "no_irreversible"


def test_caveat_no_sensitive_export_denies_sensitive_params() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("send",), caveats=("no_sensitive_export",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="send", target_id="msg_1", params={"sensitive": True}, capability_id=cap_id),
        action_def=_def("send"),
    )
    assert decision.allowed is False
    assert decision.caveat == "no_sensitive_export"


def test_caveat_no_sensitive_export_denies_sensitive_tag() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("export",), caveats=("no_sensitive_export",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="export", target_id="acct_1", capability_id=cap_id),
        action_def=_def("export", tags=(TAG_SENSITIVE_DATA,)),
    )
    assert decision.allowed is False
    assert decision.caveat == "no_sensitive_export"


def test_caveat_no_external_communication_denies_external_tag() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("send",), caveats=("no_external_communication",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="send", target_id="msg_1", capability_id=cap_id),
        action_def=_def("send", tags=(TAG_EXTERNAL_COMMUNICATION,)),
    )
    assert decision.allowed is False
    assert decision.caveat == "no_external_communication"


def test_caveat_no_schedule_change_denies_schedule_tag() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("reschedule",), caveats=("no_schedule_change",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="reschedule", target_id="event_1", capability_id=cap_id),
        action_def=_def("reschedule", tags=(TAG_SCHEDULE_CHANGE,)),
    )
    assert decision.allowed is False
    assert decision.caveat == "no_schedule_change"


def test_caveat_no_financial_denies_financial_tag() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("transfer",), caveats=("no_financial",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="transfer", target_id="acct_1", capability_id=cap_id),
        action_def=_def("transfer", tags=(TAG_FINANCIAL,)),
    )
    assert decision.allowed is False
    assert decision.caveat == "no_financial"


def test_caveat_deny_action_denies_named_action() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read", "delete"), caveats=("deny_action:delete",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="delete", target_id="doc_1", capability_id=cap_id),
        action_def=_def("delete"),
    )
    assert decision.allowed is False
    assert decision.caveat == "deny_action:delete"


def test_caveat_deny_tag_denies_named_tag() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("archive",), caveats=("deny_tag:irreversible",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="archive", target_id="doc_1", capability_id=cap_id),
        action_def=_def("archive", tags=(TAG_IRREVERSIBLE,)),
    )
    assert decision.allowed is False
    assert decision.caveat == "deny_tag:irreversible"


def test_caveat_require_param_denies_missing_or_wrong_value() -> None:
    gate = _gate()
    cap_id = _issue(gate, caveats=("require_param:identity_verified=true",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="read", target_id="doc_1", params={"identity_verified": False}, capability_id=cap_id),
    )
    assert decision.allowed is False
    assert decision.caveat == "require_param:identity_verified=true"


def test_caveat_max_actions_denies_at_plan_level() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read",), caveats=("max_actions:1",))
    allowed, decisions = gate.authorize_plan(
        [
            Action(kind="read", target_id="doc_1", capability_id=cap_id),
            Action(kind="read", target_id="doc_2", capability_id=cap_id),
        ],
        "fixture",
        _registry(_def("read")),
    )
    assert allowed is False
    assert all(d.caveat == "max_actions:1" for d in decisions)


def test_unknown_caveat_fails_safe_deny() -> None:
    gate = _gate()
    cap_id = _issue(gate, caveats=("only_on_tuesdays",))
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert "unknown caveat" in decision.reason


def test_adapter_wildcard_authorizes_any_adapter() -> None:
    gate = _gate()
    cap_id = _issue(gate, adapter="*")
    assert _authorize(gate, cap_id, adapter="gmail").allowed is True
    assert _authorize(gate, cap_id, adapter="calendar").allowed is True


def test_mismatched_adapter_is_denied() -> None:
    gate = _gate()
    cap_id = _issue(gate, adapter="gmail")
    decision = _authorize(gate, cap_id, adapter="calendar")
    assert decision.allowed is False
    assert "not permitted" in decision.reason


def test_allowed_actions_wildcard_authorizes_any_kind() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("*",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="delete", target_id="doc_1", capability_id=cap_id),
        action_def=_def("delete"),
    )
    assert decision.allowed is True


def test_action_kind_not_in_allowed_list_is_denied() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="write", target_id="doc_1", capability_id=cap_id),
        action_def=_def("write"),
    )
    assert decision.allowed is False
    assert "not in allowed_actions" in decision.reason


def test_target_ids_none_means_any_target() -> None:
    gate = _gate()
    cap_id = _issue(gate, target_ids=None)
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="read", target_id="anything", capability_id=cap_id),
    )
    assert decision.allowed is True


def test_specific_target_list_authorizes_member() -> None:
    gate = _gate()
    cap_id = _issue(gate, target_ids=("doc_1", "doc_2"))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="read", target_id="doc_2", capability_id=cap_id),
    )
    assert decision.allowed is True


def test_target_mismatch_is_denied() -> None:
    gate = _gate()
    cap_id = _issue(gate, target_ids=("doc_1",))
    decision = _authorize(
        gate,
        cap_id,
        Action(kind="read", target_id="doc_2", capability_id=cap_id),
    )
    assert decision.allowed is False
    assert "not in capability target_ids" in decision.reason


def test_expiry_not_yet_expired_is_allowed() -> None:
    gate = _gate()
    cap_id = _issue(gate, expires_at=_utc(30))
    assert _authorize(gate, cap_id).allowed is True


def test_expires_caveat_malformed_fails_closed() -> None:
    gate = _gate()
    cap_id = _issue(gate, caveats=("expires:not-a-date",))
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert "malformed" in decision.reason
    assert decision.caveat == "expires:not-a-date"


def test_expires_caveat_expired_denies() -> None:
    gate = _gate()
    caveat = f"expires:{_utc(-1)}"
    cap_id = _issue(gate, expires_at=_utc(3600), caveats=(caveat,))
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert decision.caveat == caveat
    assert "expired at" in decision.reason


def test_expires_caveat_not_yet_expired_allows() -> None:
    gate = _gate()
    cap_id = _issue(gate, expires_at=_utc(3600), caveats=(f"expires:{_utc(30)}",))
    assert _authorize(gate, cap_id).allowed is True


def test_expires_caveat_tighter_than_token_level_wins() -> None:
    gate = _gate()
    cap_id = _issue(gate, expires_at=_utc(3600), caveats=(f"expires:{_utc(-1)}",))
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert decision.reason.startswith("caveat 'expires:")


def test_just_expired_token_is_denied() -> None:
    gate = _gate()
    cap_id = _issue(gate, expires_at=_utc(-1))
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert decision.reason.startswith("capability expired at")


def test_malformed_expiry_is_denied() -> None:
    gate = _gate()
    cap_id = _issue(gate, expires_at="not-a-date")
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert decision.reason == "capability expiry malformed"


def test_direct_token_revocation_is_denied() -> None:
    gate = _gate()
    cap_id = _issue(gate)
    gate.revoke(cap_id)
    decision = _authorize(gate, cap_id)
    assert decision.allowed is False
    assert decision.reason == "capability revoked"


def test_ancestor_revocation_propagates_to_child() -> None:
    gate = _gate()
    parent = gate.issue(subject="agent:test", allowed_actions=("read",), ttl_seconds=3600)
    child = gate.attenuate(parent.token_id, target_ids=("doc_1",))
    gate.revoke(parent.token_id)
    decision = _authorize(gate, child.token_id)
    assert decision.allowed is False
    assert decision.reason == "capability revoked"


def test_revocation_persists_across_calls() -> None:
    gate = _gate()
    cap_id = _issue(gate)
    gate.revoke(cap_id)
    assert _authorize(gate, cap_id).allowed is False
    assert _authorize(gate, cap_id).allowed is False


def test_attenuation_cannot_expand_allowed_actions() -> None:
    gate = _gate()
    parent = gate.issue(subject="agent:test", allowed_actions=("read",), ttl_seconds=3600)
    with pytest.raises(ValueError, match="cannot expand allowed_actions"):
        gate.attenuate(parent.token_id, allowed_actions=("read", "write"))


def test_attenuation_cannot_expand_target_ids() -> None:
    gate = _gate()
    parent = gate.issue(subject="agent:test", target_ids=("doc_1",), ttl_seconds=3600)
    with pytest.raises(ValueError, match="cannot expand target_ids"):
        gate.attenuate(parent.token_id, target_ids=("doc_1", "doc_2"))


def test_attenuation_cannot_extend_ttl_beyond_parent() -> None:
    gate = _gate()
    parent = gate.issue(subject="agent:test", ttl_seconds=30)
    child = gate.attenuate(parent.token_id, ttl_seconds=3600)
    parent_expiry = datetime.fromisoformat(parent.expires_at.replace("Z", "+00:00"))
    child_expiry = datetime.fromisoformat(child.expires_at.replace("Z", "+00:00"))
    assert child_expiry <= parent_expiry


def test_attenuation_can_narrow_allowed_actions() -> None:
    gate = _gate()
    parent = gate.issue(subject="agent:test", allowed_actions=("read", "write"))
    child = gate.attenuate(parent.token_id, allowed_actions=("read",))
    assert child.allowed_actions == ("read",)


def test_attenuation_can_narrow_target_ids() -> None:
    gate = _gate()
    parent = gate.issue(subject="agent:test", target_ids=("doc_1", "doc_2"))
    child = gate.attenuate(parent.token_id, target_ids=("doc_2",))
    assert child.target_ids == ("doc_2",)


def test_attenuation_can_add_caveats_and_inherits_parent_caveats() -> None:
    gate = _gate()
    parent = gate.issue(subject="agent:test", caveats=("no_irreversible",))
    child = gate.attenuate(parent.token_id, add_caveats=("deny_action:delete",))
    assert child.caveats == ("no_irreversible", "deny_action:delete")
    assert child.parent_id == parent.token_id


def test_all_or_nothing_plan_denies_whole_plan_on_single_denial() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read",))
    allowed, decisions = gate.authorize_plan(
        [
            Action(kind="read", target_id="doc_1", capability_id=cap_id),
            Action(kind="write", target_id="doc_1", capability_id=cap_id),
        ],
        "fixture",
        _registry(_def("read"), _def("write")),
    )
    assert allowed is False
    assert [d.allowed for d in decisions] == [True, False]


def test_plan_level_max_actions_counts_per_token() -> None:
    gate = _gate()
    cap_a = _issue(gate, allowed_actions=("read",), caveats=("max_actions:1",))
    cap_b = _issue(gate, allowed_actions=("read",), caveats=("max_actions:2",))
    allowed, decisions = gate.authorize_plan(
        [
            Action(kind="read", target_id="a1", capability_id=cap_a),
            Action(kind="read", target_id="a2", capability_id=cap_a),
            Action(kind="read", target_id="b1", capability_id=cap_b),
        ],
        "fixture",
        _registry(_def("read")),
    )
    assert allowed is False
    assert [d.allowed for d in decisions] == [False, False, True]


def test_authorization_matrix_properties_are_stable() -> None:
    gate = _gate()
    allowed_actions = ("read", "write", "archive")
    targets = ("doc_1", "doc_2")
    cap_id = _issue(gate, allowed_actions=allowed_actions, target_ids=targets)
    registry = _registry(*[_def(kind) for kind in allowed_actions], _def("delete"))

    for kind in allowed_actions + ("delete",):
        for target in targets + ("doc_3",):
            allowed, decisions = gate.authorize_plan(
                [Action(kind=kind, target_id=target, capability_id=cap_id)],
                "fixture",
                registry,
            )
            assert allowed is (kind in allowed_actions and target in targets)
            assert len(decisions) == 1


class RecordingAdapter:
    name = "fixture"

    def __init__(self, definitions: list[ActionDefinition]) -> None:
        self._definitions = definitions
        self.committed: list[list[Action]] = []

    def poll(self) -> list[Entity]:
        return []

    def commit(self, actions: list[Action]) -> list[str]:
        self.committed.append(actions)
        return [f"{action.kind}:{action.target_id}" for action in actions]

    def action_definitions(self) -> list[ActionDefinition]:
        return self._definitions

    def policy_rules(self) -> list[tuple[Any, Any]]:
        return []


def _runtime(tmp_path: Path, *, caveats: tuple[str, ...] = (), allowed_actions: tuple[str, ...] = ("read",)):
    gate = _gate()
    token = gate.issue(
        subject="agent:test",
        adapter="fixture",
        allowed_actions=allowed_actions,
        caveats=caveats,
    )
    adapter = RecordingAdapter([_def("read"), _def("write")])
    runtime = PersistentRuntime(
        event_store=EventStore(tmp_path / "events.jsonl"),
        adapters=[AdapterConfig(adapter=adapter, poll_interval=10.0)],
        capability_gate=gate,
        default_capability_id=token.token_id,
        weight_profile_path=tmp_path / "weights.json",
    )
    return runtime, adapter, runtime._store  # type: ignore[attr-defined]


def _decision(plan: Plan) -> StagedDecision:
    return StagedDecision(
        cycle_id="cycle_1",
        trigger_ids=["doc_1"],
        winner=plan,
        result=SimulationResult(
            plan_name=plan.name,
            total_score=1.0,
            verifier_results=[],
            events=[],
            state_snapshot={},
        ),
        adapter_name="fixture",
    )


def test_audit_denied_event_has_required_fields(tmp_path: Path) -> None:
    runtime, adapter, store = _runtime(tmp_path, allowed_actions=("read",))
    committed = runtime.commit_decision(
        _decision(Plan("bad_plan", [Action(kind="write", target_id="doc_1")]))
    )
    events = store.replay()
    assert committed == []
    assert adapter.committed == []
    assert [event.kind for event in events] == ["capability_denied"]
    data = events[0].data
    assert data["cycle_id"] == "cycle_1"
    assert data["plan_name"] == "bad_plan"
    assert data["adapter"] == "fixture"
    assert isinstance(data["decisions"], list)
    assert "write(doc_1)" in data["denial_summary"]


def test_audit_granted_event_has_decisions_list(tmp_path: Path) -> None:
    runtime, adapter, store = _runtime(tmp_path, allowed_actions=("read",))
    committed = runtime.commit_decision(
        _decision(Plan("good_plan", [Action(kind="read", target_id="doc_1")]))
    )
    events = store.replay()
    assert committed == ["read:doc_1"]
    assert len(adapter.committed) == 1
    assert events[0].kind == "capability_granted"
    assert events[0].data["cycle_id"] == "cycle_1"
    assert events[0].data["plan_name"] == "good_plan"
    assert events[0].data["adapter"] == "fixture"
    assert events[0].data["decisions"][0]["allowed"] is True


def test_audit_event_order_matches_actual_operations(tmp_path: Path) -> None:
    runtime, _adapter, store = _runtime(tmp_path, allowed_actions=("read",))
    runtime.commit_decision(_decision(Plan("good_plan", [Action(kind="read", target_id="doc_1")])))
    events = store.replay()
    assert [event.kind for event in events] == ["capability_granted", "plan_committed"]
    assert events[1].data["committed_actions"] == ["read:doc_1"]


def test_denied_plan_does_not_emit_plan_committed(tmp_path: Path) -> None:
    runtime, _adapter, store = _runtime(tmp_path, allowed_actions=("read",))
    runtime.commit_decision(_decision(Plan("bad_plan", [Action(kind="write", target_id="doc_1")])))
    assert [event.kind for event in store.replay()] == ["capability_denied"]


# --- Bug-fix lock-in tests ---
# The next five tests assert the policy decisions documented in THREAT_MODEL.md
# under "Current Gate Limitations". If any of these fails, a previously-fixed
# bug has regressed.


def test_caveat_max_actions_malformed_value_fails_closed() -> None:
    """A non-integer max_actions value must deny, not silently pass."""
    gate = _gate()
    cap = _issue(gate, allowed_actions=("read",), caveats=("max_actions:abc",))
    decision = _authorize(gate, cap, Action(kind="read", target_id="doc_1"))
    assert decision.allowed is False
    assert "malformed" in decision.reason.lower()


def test_caveat_max_actions_zero_denies_all_actions() -> None:
    """max_actions:0 explicitly denies everything; the demo never accidentally permits."""
    gate = _gate()
    cap = _issue(gate, allowed_actions=("read",), caveats=("max_actions:0",))
    decision = _authorize(gate, cap, Action(kind="read", target_id="doc_1"))
    assert decision.allowed is False
    assert "max_actions:0" in decision.reason


def test_caveat_max_actions_negative_value_fails_closed() -> None:
    """Negative max_actions is malformed; should not be silently accepted."""
    gate = _gate()
    cap = _issue(gate, allowed_actions=("read",), caveats=("max_actions:-3",))
    decision = _authorize(gate, cap, Action(kind="read", target_id="doc_1"))
    assert decision.allowed is False
    assert "malformed" in decision.reason.lower()


def test_target_scoped_token_denies_targetless_action() -> None:
    """A token with explicit target_ids must NOT authorize an action with target_id=None."""
    gate = _gate()
    cap = _issue(
        gate,
        allowed_actions=("read",),
        target_ids=("doc_1",),
    )
    decision = _authorize(gate, cap, Action(kind="read", target_id=None))
    assert decision.allowed is False
    assert "targetless" in decision.reason.lower()


def test_target_scoped_token_with_matching_target_still_allowed() -> None:
    """Sanity check: the targetless-denial fix didn't break the positive case."""
    gate = _gate()
    cap = _issue(
        gate,
        allowed_actions=("read",),
        target_ids=("doc_1",),
    )
    decision = _authorize(gate, cap, Action(kind="read", target_id="doc_1"))
    assert decision.allowed is True


def _fixture_path(name: str) -> Path:
    root = Path(__file__).parents[1]
    if name in {"cross_lang_token.json", "cross_lang_eddsa_token.json"}:
        return root / "typescript" / "test" / "fixtures" / name
    return root / "tests" / "fixtures" / name


def _load_fixture_token(name: str) -> tuple[bytes, CapabilityToken]:
    payload = json.loads(_fixture_path(name).read_text())
    return bytes.fromhex(payload["key_hex"]), CapabilityToken(**payload["token"])


def _load_eddsa_fixture_token(name: str) -> tuple[bytes, CapabilityToken]:
    payload = json.loads(_fixture_path(name).read_text())
    return bytes.fromhex(payload["public_key_hex"]), CapabilityToken(**payload["token"])


def test_cross_language_python_fixture_signature_verifies() -> None:
    key, token = _load_fixture_token("cross_lang_token.json")
    unsigned = replace(token, signature="")
    assert _sign(_canonical(unsigned), key) == token.signature


def test_cross_language_ts_fixture_signature_verifies_and_authorizes() -> None:
    key, token = _load_fixture_token("cross_lang_token_from_ts.json")
    unsigned = replace(token, signature="")
    assert _sign(_canonical(unsigned), key) == token.signature

    gate = CapabilityGate(signing_key=key)
    gate._tokens[token.token_id] = token  # type: ignore[attr-defined]
    decision = gate.authorize_action(
        Action(
            kind="send_reply",
            target_id="msg_cross",
            params={"reviewed": True},
            capability_id=token.token_id,
        ),
        "fixture",
        _def("send_reply", required_capabilities=("triage:send_external",)),
        token.token_id,
    )
    assert decision.allowed is True


def test_cross_language_python_eddsa_fixture_verifies_and_authorizes() -> None:
    public_key, token = _load_eddsa_fixture_token("cross_lang_eddsa_token.json")
    assert public_key == ED25519_TEST_PUBLIC

    registry = IssuerRegistry()
    registry.register_issuer(token.iss or "", token.kid or "", "EdDSA", public_key)
    gate = CapabilityGate(issuer_registry=registry, audience="fixture")
    gate._tokens[token.token_id] = token  # type: ignore[attr-defined]
    decision = gate.authorize_action(
        Action(
            kind="send_reply",
            target_id="msg_cross",
            params={"reviewed": True},
            capability_id=token.token_id,
        ),
        "fixture",
        _def("send_reply", required_capabilities=("triage:send_external",)),
        token.token_id,
    )
    assert decision.allowed is True


def test_cross_language_ts_eddsa_fixture_verifies_and_authorizes() -> None:
    public_key, token = _load_eddsa_fixture_token("cross_lang_eddsa_token_from_ts.json")
    assert public_key == ED25519_TEST_PUBLIC

    registry = IssuerRegistry()
    registry.register_issuer(token.iss or "", token.kid or "", "EdDSA", public_key)
    gate = CapabilityGate(issuer_registry=registry, audience="fixture")
    gate._tokens[token.token_id] = token  # type: ignore[attr-defined]
    decision = gate.authorize_action(
        Action(
            kind="send_reply",
            target_id="msg_cross",
            params={"reviewed": True},
            capability_id=token.token_id,
        ),
        "fixture",
        _def("send_reply", required_capabilities=("triage:send_external",)),
        token.token_id,
    )
    assert decision.allowed is True


def _as_unittest_case(fn):
    def run() -> None:
        signature = inspect.signature(fn)
        if "tmp_path" in signature.parameters:
            with tempfile.TemporaryDirectory() as temp_dir:
                fn(Path(temp_dir))
        else:
            fn()

    run.__name__ = fn.__name__
    return unittest.FunctionTestCase(run)


def load_tests(
    loader: unittest.TestLoader,
    tests: unittest.TestSuite,
    pattern: str | None,
) -> unittest.TestSuite:
    suite = unittest.TestSuite()
    for name, obj in sorted(globals().items()):
        if name.startswith("test_") and callable(obj):
            suite.addTest(_as_unittest_case(obj))
    return suite
