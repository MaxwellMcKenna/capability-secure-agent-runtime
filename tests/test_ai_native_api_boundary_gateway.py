"""
Tests for api_boundary_gateway module.

Coverage: successful API call with grant, capability denial, egress policy violation,
serialization round-trip, and replay of a past call.
"""

import json
import uuid
from unittest.mock import patch, MagicMock, Mock
from typing import Any, Dict, Optional, Tuple

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.api_boundary_gateway import (
    ApiCapability,
    ApiCallRequest,
    ApiCallResult,
    ApiEgressPolicy,
    ApiBoundaryGateway,
    ApiBoundaryGatewayError,
    CapabilityDeniedError,
    EgressPolicyViolationError,
    ApiNotFoundError,
    ReplayDataMissingError,
)


@pytest.fixture
def wallet() -> CapabilityWallet:
    return CapabilityWallet(":memory:")


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger(":memory:")


@pytest.fixture
def gateway(wallet, ledger) -> ApiBoundaryGateway:
    return ApiBoundaryGateway(wallet, ledger)


def test_register_api(gateway):
    api = ApiCapability(api_id="httpbin_get", name="Httpbin GET", method="GET",
                        endpoint_template="https://httpbin.org/get")
    gateway.register_api(api)
    assert gateway.get_api("httpbin_get") == api


def test_get_unregistered_api_raises(gateway):
    with pytest.raises(ApiNotFoundError):
        gateway.get_api("nonexistent")


def test_capability_denied_missing_grant(gateway, wallet):
    api = ApiCapability(api_id="httpbin_get", name="Httpbin GET", method="GET",
                        endpoint_template="https://httpbin.org/get")
    gateway.register_api(api)
    request = ApiCallRequest(api_id="httpbin_get", grant_id="nonexistent")
    with pytest.raises(CapabilityDeniedError):
        gateway.execute(request)


def test_capability_denied_wrong_allowed_actions(gateway, wallet):
    api = ApiCapability(api_id="httpbin_get", name="Httpbin GET", method="GET",
                        endpoint_template="https://httpbin.org/get")
    gateway.register_api(api)
    # Create a grant without the required action
    grant = wallet.create_grant(
        holder_id="test_holder",
        target_id="api",
        action="api:other",
        allowed_actions=["api:other"],
    )
    request = ApiCallRequest(api_id="httpbin_get", grant_id=grant.grant_id)
    with pytest.raises(CapabilityDeniedError):
        gateway.execute(request)


def test_successful_call(monkeypatch, wallet, ledger):
    # Provide a mock HTTP call
    mock_http = MagicMock(return_value=(200, {"origin": "1.2.3.4"}))
    gw = ApiBoundaryGateway(wallet, ledger, http_call=mock_http)
    api = ApiCapability(api_id="httpbin_get", name="Httpbin GET", method="GET",
                        endpoint_template="https://httpbin.org/get")
    gw.register_api(api)

    # Create a grant that allows this API
    grant = wallet.create_grant(
        holder_id="test_holder",
        target_id="api",
        action="api:httpbin_get",
        allowed_actions=["*"],  # wildcard
    )
    request = ApiCallRequest(
        api_id="httpbin_get",
        grant_id=grant.grant_id,
        actor_id="tester",
        intent_id="intent-1",
    )
    result = gw.execute(request)
    assert result.success is True
    assert result.status_code == 200
    assert result.response_body == {"origin": "1.2.3.4"}
    assert result.error is None
    assert result.proof is not None
    assert result.cost is not None
    mock_http.assert_called_once_with("https://httpbin.org/get", method="GET", params={})


def test_egress_policy_blocked_host(gateway, wallet):
    api = ApiCapability(api_id="local", name="Local API", method="GET",
                        endpoint_template="http://127.0.0.1/api")
    gateway.register_api(api)
    # Set a blocked hosts policy
    gateway._egress_policy = ApiEgressPolicy(blocked_hosts={"127.0.0.1"})
    grant = wallet.create_grant(
        holder_id="test_holder",
        target_id="api",
        action="api:local",
        allowed_actions=["*"],
    )
    request = ApiCallRequest(api_id="local", grant_id=grant.grant_id)
    with pytest.raises(EgressPolicyViolationError, match="blocked"):
        gateway.execute(request)


def test_replay_success(gateway, wallet, ledger):
    # We need to set up a recorded event that matches a request_id
    api_id = "replay_test"
    request_id = str(uuid.uuid4())
    evidence = {
        "request_id": request_id,
        "api_id": api_id,
        "response": {
            "status_code": 200,
            "body": {"message": "cached"},
            "success": True,
            "error": None,
        },
        "proof": {"type": "wallet_grant"},
        "cost": {},
        "replay_metadata": {},
    }
    # Append a fake event using ledger
    ledger.append(
        event_type="api_call",
        actor_id="tester",
        intent_id="intent-1",
        object_ref=f"ai://instrument/{api_id}",
        authority_ref="",
        evidence=evidence,
        metadata={"request_id": request_id},
        passed=True,
    )

    # Create an API capability
    api = ApiCapability(api_id=api_id, name="Replay Test", method="GET",
                        endpoint_template="https://example.com")
    gateway.register_api(api)

    result = gateway.replay(request_id)
    assert result.status_code == 200
    assert result.response_body == {"message": "cached"}
    assert result.success is True
    assert result.proof == {"type": "wallet_grant"}


def test_replay_missing(gateway):
    with pytest.raises(ReplayDataMissingError):
        gateway.replay("nonexistent")


def test_serialization_roundtrip():
    # Test that ApiCallResult can be serialized to dict and back
    result = ApiCallResult(
        request_id="req-1", api_id="api-1", status_code=200,
        response_body={"key": "val"}, success=True,
        proof={"type": "test"}, replay_metadata={}, cost={"call_cost_estimate": 0.0},
    )
    data = result.__dict__.copy()  # not immutable but okay for test
    # Reconstruct
    recon = ApiCallResult(
        request_id=data["request_id"], api_id=data["api_id"],
        status_code=data["status_code"], response_body=data["response_body"],
        success=data["success"], error=data["error"], proof=data["proof"],
        replay_metadata=data["replay_metadata"], cost=data["cost"],
        event_id=data["event_id"], timestamp=data["timestamp"],
    )
    assert recon.request_id == result.request_id
    assert recon.success == result.success
    assert recon.response_body == result.response_body
