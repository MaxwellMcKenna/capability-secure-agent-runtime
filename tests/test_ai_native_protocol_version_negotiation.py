"""
Tests for protocol version negotiation module.
"""

import pytest
from agent_environment_lab.ai_native import protocol_version_negotiation as mod
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
    verify_envelope,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref

# Helper secrets
SECRET_A = b"secret-for-agent-alice-32bytes"
SECRET_B = b"secret-for-agent-bob-32bytes!!"

def test_version_spec_valid():
    spec = mod.VersionSpec("agent_port", "1.0.0", features=["f1"], deprecations=["f0"])
    assert spec.supports_feature("f1") is True
    assert spec.supports_feature("f2") is False
    assert spec.deprecates_feature("f0") is True
    assert spec.deprecates_feature("f2") is False

def test_version_spec_invalid_version_raises():
    with pytest.raises(mod.InvalidVersionError):
        mod.VersionSpec("agent_port", "1.0")

def test_compare_versions():
    assert mod.compare_versions("1.0.0", "1.0.0") == 0
    assert mod.compare_versions("2.1.1", "2.0.9") > 0
    assert mod.compare_versions("0.9.0", "1.0.0") < 0

def test_check_compatibility_same():
    local = mod.VersionSpec("agent_port", "1.2.0", features=["a", "b"])
    remote = mod.VersionSpec("agent_port", "1.3.0", features=["a", "b"])
    compatible, reason = mod.check_compatibility(local, remote)
    assert compatible is True

def test_check_compatibility_major_mismatch():
    local = mod.VersionSpec("agent_port", "1.0.0")
    remote = mod.VersionSpec("agent_port", "2.0.0")
    compatible, reason = mod.check_compatibility(local, remote)
    assert compatible is False
    assert "Major" in reason

def test_check_compatibility_feature_missing_local():
    local = mod.VersionSpec("agent_port", "1.0.0", features=[])
    remote = mod.VersionSpec("agent_port", "1.0.0", features=["new_feature"])
    compatible, reason = mod.check_compatibility(local, remote)
    assert compatible is False
    assert "not supported" in reason

def test_check_compatibility_deprecation_warning():
    local = mod.VersionSpec("agent_port", "1.0.0", deprecations=["old"])
    remote = mod.VersionSpec("agent_port", "1.0.0", features=["old"])
    compatible, reason = mod.check_compatibility(local, remote)
    assert compatible is True
    assert "deprecated" in reason.lower()

def test_negotiate_version():
    local = mod.VersionSpec("agent_port", "1.2.0")
    remote = mod.VersionSpec("agent_port", "1.3.0")
    version, agreed, reason = mod.negotiate_version(local, remote)
    assert agreed is True
    assert version == "1.3.0"

    local = mod.VersionSpec("agent_port", "1.4.0")
    remote = mod.VersionSpec("agent_port", "1.3.0")
    version, agreed, _ = mod.negotiate_version(local, remote)
    assert agreed is True
    assert version == "1.4.0"

def test_negotiate_version_rejects_incompatible():
    local = mod.VersionSpec("agent_port", "1.0.0", features=["a"])
    remote = mod.VersionSpec("agent_port", "1.0.0", features=["b"])
    _, agreed, reason = mod.negotiate_version(local, remote)
    assert agreed is False

def test_session_initiate_offer_requires_policy():
    session = mod.NegotiationSession(
        protocol_name="agent_port",
        local_spec=mod.VersionSpec("agent_port", "1.0.0"),
    )
    recipient_ref = make_object_ref("agent", "bob")
    with pytest.raises(mod.PolicyRequiredError):
        session.initiate_offer(recipient_ref, SECRET_A, policy=None)

def test_session_initiate_offer_transitions_state():
    session = mod.NegotiationSession(
        protocol_name="agent_port",
        local_spec=mod.VersionSpec("agent_port", "1.0.0"),
    )
    recipient_ref = make_object_ref("agent", "bob")
    offer = session.initiate_offer(recipient_ref, SECRET_A, policy="allow")
    assert session.state == mod.NegotiationState.OFFER_SENT
    assert offer.message_type == mod.NEGOTIATION_MESSAGE_TYPE_REQUEST
    assert verify_envelope(offer, SECRET_A) is True

def test_session_process_response_accept():
    # Set up session with offer sent
    session = mod.NegotiationSession(
        protocol_name="agent_port",
        local_spec=mod.VersionSpec("agent_port", "1.0.0"),
    )
    recipient_ref = make_object_ref("agent", "bob")
    session.initiate_offer(recipient_ref, SECRET_A, policy="allow")

    # Construct a signed accept response
    response_body = {
        "agreed": True,
        "version": "1.0.0",
        "spec": mod.VersionSpec("agent_port", "1.0.0").to_dict(),
        "negotiation_type": "response",
    }
    response = create_envelope(
        protocol="agent_port",
        message_type=mod.NEGOTIATION_MESSAGE_TYPE_RESPONSE,
        sender_ref=recipient_ref,
        recipient_ref=make_object_ref("agent", "alice"),
        body=response_body,
    )
    signed_response = sign_envelope(response, SECRET_A)  # both use same secret for test
    session.process_response(signed_response, SECRET_A, policy="allow")
    assert session.state == mod.NegotiationState.ACCEPTED
    assert session.agreed_version == "1.0.0"

def test_session_process_response_reject():
    session = mod.NegotiationSession(
        protocol_name="agent_port",
        local_spec=mod.VersionSpec("agent_port", "1.0.0"),
    )
    recipient_ref = make_object_ref("agent", "bob")
    session.initiate_offer(recipient_ref, SECRET_A, policy="allow")

    response_body = {
        "agreed": False,
        "reason": "Major version mismatch",
    }
    response = create_envelope(
        protocol="agent_port",
        message_type=mod.NEGOTIATION_MESSAGE_TYPE_RESPONSE,
        sender_ref=recipient_ref,
        recipient_ref=make_object_ref("agent", "alice"),
        body=response_body,
    )
    signed_response = sign_envelope(response, SECRET_A)
    with pytest.raises(mod.CompatibilityError, match="Major version mismatch"):
        session.process_response(signed_response, SECRET_A, policy="allow")
    assert session.state == mod.NegotiationState.REJECTED

def test_session_process_response_invalid_state():
    session = mod.NegotiationSession(
        protocol_name="agent_port",
        local_spec=mod.VersionSpec("agent_port", "1.0.0"),
        state=mod.NegotiationState.ACCEPTED,
    )
    envelope = create_envelope(
        protocol="agent_port",
        message_type="any",
        sender_ref=make_object_ref("agent", "bob"),
        recipient_ref=make_object_ref("agent", "alice"),
        body={},
    )
    with pytest.raises(mod.InvalidStateError):
        session.process_response(envelope, SECRET_A, policy="allow")

def test_create_negotiation_response_accept():
    local = mod.VersionSpec("agent_port", "1.2.0", features=["a", "b"])
    remote = mod.VersionSpec("agent_port", "1.2.1", features=["a", "b"])
    request_body = {
        "spec": remote.to_dict(),
        "negotiation_type": "request",
    }
    request = create_envelope(
        protocol="agent_port",
        message_type=mod.NEGOTIATION_MESSAGE_TYPE_REQUEST,
        sender_ref=make_object_ref("agent", "remote"),
        recipient_ref=make_object_ref("agent", "local"),
        body=request_body,
    )
    signed_req = sign_envelope(request, SECRET_B)  # remote's secret
    response = mod.create_negotiation_response(signed_req, local, SECRET_A, policy="allow")
    assert response.message_type == mod.NEGOTIATION_MESSAGE_TYPE_RESPONSE
    assert verify_envelope(response, SECRET_A)
    assert response.body["agreed"] is True
    assert response.body["version"] in ("1.2.1", "1.2.0")  # max

def test_create_negotiation_response_reject():
    local = mod.VersionSpec("agent_port", "1.0.0")
    remote = mod.VersionSpec("agent_port", "2.0.0")
    request_body = {"spec": remote.to_dict(), "negotiation_type": "request"}
    request = create_envelope(
        protocol="agent_port",
        message_type=mod.NEGOTIATION_MESSAGE_TYPE_REQUEST,
        sender_ref=make_object_ref("agent", "remote"),
        recipient_ref=make_object_ref("agent", "local"),
        body=request_body,
    )
    signed_req = sign_envelope(request, SECRET_B)
    response = mod.create_negotiation_response(signed_req, local, SECRET_A, policy="allow")
    assert response.body["agreed"] is False
    assert "Major" in response.body["reason"]

def test_serialization_roundtrip():
    spec = mod.VersionSpec("agent_port", "1.0.0", features=["f1"], deprecations=["old"])
    data = spec.to_dict()
    restored = mod.VersionSpec.from_dict(data)
    assert restored == spec  # dataclass equality

    session = mod.NegotiationSession(
        protocol_name="agent_port",
        local_spec=spec,
        state=mod.NegotiationState.OFFER_SENT,
        envelope_id="env-123",
        agreed_version="1.0.0",
        remote_spec=mod.VersionSpec("agent_port", "1.0.0"),
    )
    data = session.to_dict()
    restored = mod.NegotiationSession.from_dict(data)
    assert restored.state == session.state
    assert restored.local_spec == session.local_spec
    assert restored.remote_spec == session.remote_spec
    assert restored.agreed_version == session.agreed_version

def test_policy_required_on_process_response():
    session = mod.NegotiationSession(
        protocol_name="agent_port",
        local_spec=mod.VersionSpec("agent_port", "1.0.0"),
        state=mod.NegotiationState.OFFER_SENT,
    )
    envelope = create_envelope(
        protocol="agent_port",
        message_type="anything",
        sender_ref=make_object_ref("agent", "bob"),
        recipient_ref=make_object_ref("agent", "alice"),
        body={},
    )
    with pytest.raises(mod.PolicyRequiredError):
        session.process_response(envelope, SECRET_A, policy=None)

def test_policy_required_on_create_negotiation_response():
    request = create_envelope(
        protocol="agent_port",
        message_type=mod.NEGOTIATION_MESSAGE_TYPE_REQUEST,
        sender_ref=make_object_ref("agent", "remote"),
        recipient_ref=make_object_ref("agent", "local"),
        body={"spec": mod.VersionSpec("agent_port", "1.0.0").to_dict()},
    )
    with pytest.raises(mod.PolicyRequiredError):
        mod.create_negotiation_response(request, mod.VersionSpec("agent_port", "1.0.0"), SECRET_A, policy=None)

def test_edge_case_feature_mismatch_deprecation():
    # Local has feature 'x' deprecated, remote requires 'x' -> still compatible but warning.
    local = mod.VersionSpec("agent_port", "1.0.0", deprecations=["x"])
    remote = mod.VersionSpec("agent_port", "1.0.0", features=["x"])
    compatible, reason = mod.check_compatibility(local, remote)
    assert compatible is True
    assert "deprecated" in reason
