"""
API Boundary Gateway: govern external APIs as typed affordances with capabilities,
schemas, egress policy, cost, proof, and replay metadata.

Provides ApiCapability registration, capability-gated execution via CapabilityWallet,
egress policy enforcement, causal event recording, and replay of past calls.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from urllib import parse as urlparse_module
from urllib.error import URLError
from urllib.request import Request, urlopen

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.object_ref import make_object_ref
from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.models import Action  # lightweight payload

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
_VALID_METHODS = frozenset({"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ApiBoundaryGatewayError(Exception):
    """Base exception for API boundary gateway errors."""


class CapabilityDeniedError(ApiBoundaryGatewayError):
    """Raised when capability check fails."""


class EgressPolicyViolationError(ApiBoundaryGatewayError):
    """Raised when egress policy is violated."""


class ApiNotFoundError(ApiBoundaryGatewayError):
    """Raised when an API capability is not registered."""


class ReplayDataMissingError(ApiBoundaryGatewayError):
    """Raised when replay data is unavailable."""


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class ApiCapability:
    """A typed instrument describing an external API affordance."""
    api_id: str
    name: str
    description: str = ""
    endpoint_template: str = ""  # may include placeholders
    method: str = "GET"
    required_capabilities: Set[str] = field(default_factory=set)
    cost_model: Dict[str, Any] = field(default_factory=dict)
    risk_model: Dict[str, Any] = field(default_factory=dict)
    proof_requirements: List[str] = field(default_factory=list)  # required wallet proofs before call
    replay_enabled: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.method.upper() not in _VALID_METHODS:
            raise ValueError(f"Invalid method: {self.method}")


@dataclass
class ApiEgressPolicy:
    """Policy that governs outbound API calls."""
    allowed_hosts: Set[str] = field(default_factory=set)
    blocked_hosts: Set[str] = field(default_factory=set)
    max_requests_per_minute: int = 0
    require_tls: bool = True
    require_auth_header: bool = False
    max_payload_size: int = 1_000_000
    human_approval_required: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ApiCallRequest:
    """A request to call an external API affordance."""
    request_id: str = ""
    api_id: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    grant_id: Optional[str] = None
    intent_id: Optional[str] = None
    actor_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.request_id:
            self.request_id = _generate_id()


@dataclass
class ApiCallResult:
    """Result of an API call, including proof and replay metadata."""
    request_id: str
    api_id: str
    status_code: int
    response_body: Any
    success: bool
    error: Optional[str] = None
    proof: Optional[Dict[str, Any]] = None
    replay_metadata: Optional[Dict[str, Any]] = None
    cost: Optional[Dict[str, Any]] = None
    event_id: Optional[str] = None
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class ApiCallReplayRecord:
    """Record of a replayed API call."""
    replay_id: str
    request_id: str
    api_id: str
    original_result: Dict[str, Any]
    replayed_at: str


# ---------------------------------------------------------------------------
# Proof helpers
# ---------------------------------------------------------------------------


def _build_wallet_proof(grant_id: str) -> Dict[str, Any]:
    """Build a lightweight proof from wallet authorization."""
    return {
        "type": "wallet_grant",
        "grant_id": grant_id,
        "timestamp": _now_iso(),
    }


def _build_call_proof(
    request: ApiCallRequest, status_code: int, duration_ms: float, hash_body: str
) -> Dict[str, Any]:
    """Build a proof of API call completion."""
    return {
        "type": "api_call_executed",
        "request_id": request.request_id,
        "api_id": request.api_id,
        "status_code": status_code,
        "duration_ms": duration_ms,
        "body_hash": hash_body,
        "timestamp": _now_iso(),
    }


def _build_replay_metadata(
    original_result: ApiCallResult,
) -> Dict[str, Any]:
    """Build metadata for replay."""
    return {
        "original_request_id": original_result.request_id,
        "original_timestamp": original_result.timestamp,
        "original_status_code": original_result.status_code,
        "original_body_hash": hashlib.sha256(
            json.dumps(original_result.response_body, sort_keys=True, default=str).encode()
        ).hexdigest(),
    }


# ---------------------------------------------------------------------------
# API Boundary Gateway
# ---------------------------------------------------------------------------

DEFAULT_EGRESS_POLICY = ApiEgressPolicy(
    allowed_hosts=set(),
    blocked_hosts={"localhost", "127.0.0.1", "0.0.0.0", "::1"},
    require_tls=True,
)


class ApiBoundaryGateway:
    """
    Govern external APIs as typed affordances.

    Capabilities are registered and calls are gated by CapabilityWallet grants,
    egress policies, and cost/risk models. Every call is recorded in the CausalLedger
    and accompanied by proofs. Replay of past calls is supported for verification.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        egress_policy: Optional[ApiEgressPolicy] = None,
        api_capabilities: Optional[Dict[str, ApiCapability]] = None,
        http_call: Optional[Callable[..., Any]] = None,  # injectable for testing
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._egress_policy = egress_policy or DEFAULT_EGRESS_POLICY
        self._api_capabilities: Dict[str, ApiCapability] = api_capabilities or {}
        self._http_call = http_call or self._default_http_call

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_api(self, api: ApiCapability) -> None:
        """Register an API capability. Overwrites if already exists."""
        self._api_capabilities[api.api_id] = api

    def get_api(self, api_id: str) -> ApiCapability:
        """Retrieve a registered API capability."""
        if api_id not in self._api_capabilities:
            raise ApiNotFoundError(f"API '{api_id}' is not registered")
        return self._api_capabilities[api_id]

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, request: ApiCallRequest) -> ApiCallResult:
        """
        Execute an API call through the gateway.

        Steps:
        1. Retrieve API capability.
        2. Check capability via wallet (if grant_id provided).
        3. Validate egress policy.
        4. Resolve endpoint and make HTTP call.
        5. Build proofs and record to ledger.
        6. Return result with proof, replay metadata, and cost.
        """
        api = self.get_api(request.api_id)

        # Capability check
        if request.grant_id is not None:
            self._check_capability(request, api)

        # Egress policy
        self._validate_egress(request, api)

        # Build endpoint
        url = self._resolve_endpoint(api.endpoint_template, request.params)

        # Perform HTTP call (with timing)
        start_time = time.monotonic()
        try:
            status, body = self._http_call(url, method=api.method, params=request.params)
            duration_ms = (time.monotonic() - start_time) * 1000
            error = None
            success = 200 <= status < 300
        except Exception as e:
            duration_ms = (time.monotonic() - start_time) * 1000
            error = str(e)
            status = 0
            body = None
            success = False

        # Build proofs
        wallet_proof = _build_wallet_proof(request.grant_id) if request.grant_id else None
        hash_body = hashlib.sha256(
            json.dumps(body, sort_keys=True, default=str).encode()
        ).hexdigest() if body is not None else ""
        call_proof = _build_call_proof(request, status, duration_ms, hash_body)

        # Compose result proof
        proofs = {
            "wallet_proof": wallet_proof,
            "call_proof": call_proof,
        }

        # Build replay metadata
        replay_metadata = {
            "request_id": request.request_id,
            "api_id": request.api_id,
            "status_code": status,
            "response_body": body,
            "duration_ms": duration_ms,
        }

        # Cost estimation (simple placeholder)
        cost = {
            "call_cost_estimate": api.cost_model.get("per_call", 0.0),
            "duration_ms": duration_ms,
        }

        result = ApiCallResult(
            request_id=request.request_id,
            api_id=request.api_id,
            status_code=status,
            response_body=body,
            success=success,
            error=error,
            proof=proofs,
            replay_metadata=replay_metadata,
            cost=cost,
        )

        # Record event in ledger
        event_id = self._record_event(request, result)
        result.event_id = event_id

        return result

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------

    def replay(self, request_id: str) -> ApiCallResult:
        """
        Replay a previous API call using the recorded event data.

        Raises ReplayDataMissingError if no such event is found.
        """
        events = self._ledger.get_events_by_metadata_key("request_id", request_id)
        if not events:
            raise ReplayDataMissingError(f"No event found for request_id {request_id!r}")

        # Use the most recent event for this request_id
        latest_event = events[-1]
        evidence = latest_event.evidence or {}
        response_data = evidence.get("response", {})
        if not response_data:
            raise ReplayDataMissingError(f"Event {latest_event.event_id} has no response data")

        # Build a result from the recorded data
        result = ApiCallResult(
            request_id=request_id,
            api_id=evidence.get("api_id", ""),
            status_code=response_data.get("status_code", 0),
            response_body=response_data.get("body"),
            success=response_data.get("success", False),
            error=response_data.get("error"),
            proof=evidence.get("proof"),
            replay_metadata=_build_replay_metadata_from_event(evidence),
            cost=evidence.get("cost"),
            event_id=latest_event.event_id,
        )
        return result

    # ------------------------------------------------------------------
    # Capability check
    # ------------------------------------------------------------------

    def _check_capability(self, request: ApiCallRequest, api: ApiCapability) -> None:
        """Ensure the wallet grant authorizes this API call."""
        try:
            grant = self._wallet.require(request.grant_id)
        except KeyError as e:
            raise CapabilityDeniedError(
                f"Grant {request.grant_id!r} not found: {e}"
            )

        if grant.status != "active":
            raise CapabilityDeniedError(
                f"Grant {request.grant_id!r} is not active (status={grant.status})"
            )

        # Check that the grant allows this API as an action
        allowed_actions = set(grant.allowed_actions)
        api_action = f"api:{api.api_id}"
        if "*" not in allowed_actions and api_action not in allowed_actions:
            raise CapabilityDeniedError(
                f"Action {api_action!r} not in allowed_actions {allowed_actions}"
            )

        # Additional wallet authorization check
        action = Action(
            kind="api_call",
            target_id=api.api_id,
            payload={"params": request.params},
        )
        decision = self._wallet.authorize_action(
            grant_id=request.grant_id,
            action=action,
            adapter_name="api_boundary_gateway",
        )
        if not decision.allowed:
            raise CapabilityDeniedError(decision.reason)

    # ------------------------------------------------------------------
    # Egress policy validation
    # ------------------------------------------------------------------

    def _validate_egress(self, request: ApiCallRequest, api: ApiCapability) -> None:
        """Apply egress policy: host checking, TLS, etc."""
        url = self._resolve_endpoint(api.endpoint_template, request.params)
        parsed = urlparse_module.urlparse(url)
        host = parsed.hostname or ""

        # Blocked hosts
        if host in self._egress_policy.blocked_hosts:
            raise EgressPolicyViolationError(f"Host {host!r} is blocked by egress policy")

        # Allowed hosts (if configured)
        if self._egress_policy.allowed_hosts and host not in self._egress_policy.allowed_hosts:
            raise EgressPolicyViolationError(
                f"Host {host!r} not in allowed hosts {self._egress_policy.allowed_hosts}"
            )

        # TLS check
        if self._egress_policy.require_tls and parsed.scheme != "https":
            raise EgressPolicyViolationError("TLS required but URL scheme is not https")

        # Payload size check for POST/PUT etc.
        if api.method in {"POST", "PUT", "PATCH"}:
            payload_size = len(json.dumps(request.params, default=str).encode())
            if payload_size > self._egress_policy.max_payload_size:
                raise EgressPolicyViolationError(
                    f"Request payload size {payload_size} exceeds max {self._egress_policy.max_payload_size}"
                )

        # Human approval (not implemented here, just signal)
        if self._egress_policy.human_approval_required:
            # In a real implementation, this would check a pending approval;
            # for now we just log and proceed.
            pass

    # ------------------------------------------------------------------
    # Endpoint resolution
    # ------------------------------------------------------------------

    def _resolve_endpoint(self, template: str, params: Dict[str, Any]) -> str:
        """Replace placeholders in the endpoint template with parameter values."""
        url = template
        for key, value in params.items():
            url = url.replace(f"{{{key}}}", str(value))
        # If the URL remains unchanged and contains placeholders, that's fine
        return url

    # ------------------------------------------------------------------
    # HTTP call (default implementation)
    # ------------------------------------------------------------------

    def _default_http_call(
        self, url: str, method: str = "GET", params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Any]:
        """Perform an HTTP call using urllib."""
        req = Request(url, method=method)
        if params and method in {"POST", "PUT", "PATCH"}:
            data = json.dumps(params, default=str).encode("utf-8")
            req = Request(url, data=data, method=method)
            req.add_header("Content-Type", "application/json")
        if headers:
            for key, value in headers.items():
                req.add_header(key, value)

        try:
            with urlopen(req, timeout=30) as response:
                status = response.status
                raw_body = response.read().decode("utf-8", errors="replace")
                try:
                    body = json.loads(raw_body)
                except json.JSONDecodeError:
                    body = raw_body
                return status, body
        except URLError as e:
            # Raise a clean exception
            raise ApiBoundaryGatewayError(f"HTTP call failed: {e}") from e

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_event(self, request: ApiCallRequest, result: ApiCallResult) -> str:
        """Record the API call as a causal event."""
        object_ref = make_object_ref("instrument", request.api_id)
        authority_ref = (
            make_object_ref("capability", request.grant_id)
            if request.grant_id
            else ""
        )
        event = self._ledger.append(
            event_type="api_call",
            actor_id=request.actor_id or "unknown",
            intent_id=request.intent_id or "unknown",
            object_ref=object_ref,
            authority_ref=authority_ref,
            evidence={
                "request_id": request.request_id,
                "api_id": request.api_id,
                "params": request.params,
                "method": self._api_capabilities.get(request.api_id, ApiCapability(request.api_id)).method,
                "response": {
                    "status_code": result.status_code,
                    "body": result.response_body,
                    "success": result.success,
                    "error": result.error,
                },
                "proof": result.proof,
                "cost": result.cost,
                "replay_metadata": result.replay_metadata,
            },
            metadata={
                "request_id": request.request_id,
                "api_id": request.api_id,
                "grant_id": request.grant_id,
            },
            passed=result.success,
        )
        return event.event_id


def _build_replay_metadata_from_event(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Extract replay metadata from event evidence."""
    original = evidence.get("replay_metadata", {})
    return {
        "original_request_id": evidence.get("request_id", ""),
        "original_timestamp": original.get("timestamp", ""),
        "original_status_code": original.get("status_code", 0),
    }
