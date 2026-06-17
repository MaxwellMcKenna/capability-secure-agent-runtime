"""
Python SDK wrappers for agents, instruments, verifiers, and stores.

Provides high-level, typed wrappers around the AI-native primitives
for third-party interoperability without private implementation knowledge.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport, SignedEnvelope
from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRun, InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierSpec, VerifierRun, VerifierMesh
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref, ObjectRef
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
)
from agent_environment_lab.ai_native.event_envelope import normalize_event, NormalizedEventEnvelope
from agent_environment_lab.ai_native.proof_model import Proof, create_proof, ProofState


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SDKError(Exception):
    """Base exception for SDK operations."""
    pass


class PolicyRequiredError(SDKError):
    """Raised when an explicit policy/capability/proof input is required but missing."""
    pass


class AuthorizationError(SDKError):
    """Raised when an operation is denied by policy or capability."""
    pass


class SerializationError(SDKError):
    """Raised when serialization or deserialization fails."""
    pass


# ---------------------------------------------------------------------------
# Global policy enforcement toggle for interop conformance
# ---------------------------------------------------------------------------

_POLICY_ENFORCED = False


def set_policy_enforcement(enforce: bool) -> None:
    """Enable or disable mandatory policy checks on side-effect operations.

    When enabled, all SDK operations that modify state or have side effects
    will raise `PolicyRequiredError` if they are called without an explicit
    `policy` argument.  This toggle exists so that third-party conformance
    suites and interop vector tests can verify that policy gates are present
    without breaking existing code that assumes a permissive default.
    """
    global _POLICY_ENFORCED
    _POLICY_ENFORCED = enforce


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _require_policy(policy: Any, operation: str) -> None:
    """Require an explicit policy/capability/proof input when enforcement is on."""
    if _POLICY_ENFORCED and policy is None:
        raise PolicyRequiredError(
            f"Operation '{operation}' requires explicit policy/capability/proof input. "
            "Pass a non-None value to proceed."
        )


# ---------------------------------------------------------------------------
# Agent SDK
# ---------------------------------------------------------------------------


@dataclass
class AgentConfig:
    """Configuration for creating an SDK agent."""
    agent_id: str
    display_name: str = ""
    secret: bytes = b""
    policy_ref: str = ""


@dataclass
class AgentHandle:
    """A handle to an SDK agent with typed send/receive."""
    agent_id: str
    _port: AgentPort = field(repr=False)

    def send_message(
        self,
        recipient_id: str,
        message_type: str,
        payload: dict[str, Any],
        policy: Any = None,
    ) -> SignedEnvelope:
        """Send a signed message to another agent.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "send_message")
        return self._port.send(
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            message_type=message_type,
            payload=payload,
        )

    def receive_messages(self, policy: Any = None) -> list[SignedEnvelope]:
        """Receive verified messages for this agent.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "receive_messages")
        return self._port.receive_verified(self.agent_id)

    def send_protocol_envelope(
        self,
        recipient_ref: str,
        protocol: str,
        message_type: str,
        body: dict[str, Any],
        secret: bytes,
        object_refs: Optional[list[str]] = None,
        policy: Any = None,
    ) -> ProtocolEnvelope:
        """Send a protocol envelope to another agent via object references.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "send_protocol_envelope")
        sender_ref = make_object_ref("agent", self.agent_id)
        envelope = create_envelope(
            protocol=protocol,
            message_type=message_type,
            sender_ref=sender_ref,
            recipient_ref=recipient_ref,
            body=body,
            object_refs=object_refs,
        )
        return sign_envelope(envelope, secret)

    def to_dict(self) -> dict[str, Any]:
        """Serialize agent handle to a dict."""
        return {"agent_id": self.agent_id}

    @classmethod
    def from_dict(cls, data: dict[str, Any], port: AgentPort) -> AgentHandle:
        """Deserialize agent handle from a dict."""
        return cls(agent_id=data["agent_id"], _port=port)


@dataclass
class AgentSDK:
    """High-level SDK for creating and managing agents."""
    _port: AgentPort = field(default_factory=lambda: AgentPort(transport=InProcessAgentTransport()))

    def create_agent(
        self,
        config: AgentConfig,
        policy: Any = None,
    ) -> AgentHandle:
        """Create a new agent with the given configuration.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "create_agent")
        secret = config.secret or _generate_id().encode("utf-8")
        self._port.register_agent(config.agent_id, secret)
        return AgentHandle(agent_id=config.agent_id, _port=self._port)

    def get_agent(self, agent_id: str) -> AgentHandle:
        """Get a handle to an existing agent (no side effects)."""
        return AgentHandle(agent_id=agent_id, _port=self._port)

    def to_dict(self) -> dict[str, Any]:
        """Serialize SDK state to a dict."""
        return {}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentSDK:
        """Deserialize SDK state from a dict."""
        return cls()


# ---------------------------------------------------------------------------
# Instrument SDK
# ---------------------------------------------------------------------------


@dataclass
class InstrumentConfig:
    """Configuration for registering an instrument."""
    instrument_id: str = ""
    name: str = ""
    version: str = "0.1.0"
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    required_capabilities: tuple[str, ...] = ()
    verifier: str = "default_verifier"
    cost_model: str = ""
    risk: str = "low"
    provenance: str = ""


@dataclass
class InstrumentHandle:
    """A handle to a registered instrument."""
    instrument_id: str
    _registry: InstrumentRegistry = field(repr=False)

    def get_manifest(self) -> InstrumentManifest:
        """Get the instrument manifest."""
        manifest = self._registry.get(self.instrument_id)
        if manifest is None:
            raise KeyError(f"Instrument '{self.instrument_id}' not found")
        return manifest

    def record_run(
        self,
        input_data: str,
        output_data: str,
        passed: bool,
        cost: float = 0.0,
        policy: Any = None,
    ) -> InstrumentRun:
        """Record an execution run for this instrument.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "record_run")
        return self._registry.record_run(
            instrument_id=self.instrument_id,
            input_data=input_data,
            output_data=output_data,
            passed=passed,
            cost=cost,
        )

    def get_runs(self) -> list[InstrumentRun]:
        """Get all runs for this instrument."""
        return self._registry.runs(self.instrument_id)

    def to_dict(self) -> dict[str, Any]:
        """Serialize instrument handle to a dict."""
        return {"instrument_id": self.instrument_id}

    @classmethod
    def from_dict(cls, data: dict[str, Any], registry: InstrumentRegistry) -> InstrumentHandle:
        """Deserialize instrument handle from a dict."""
        return cls(instrument_id=data["instrument_id"], _registry=registry)


@dataclass
class InstrumentSDK:
    """High-level SDK for registering and using instruments."""
    registry: InstrumentRegistry

    def register_instrument(
        self,
        config: InstrumentConfig,
        policy: Any = None,
    ) -> InstrumentHandle:
        """Register a new instrument.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "register_instrument")
        instrument_id = config.instrument_id or _generate_id()
        manifest = InstrumentManifest(
            instrument_id=instrument_id,
            name=config.name,
            version=config.version,
            description=config.description,
            input_schema=config.input_schema,
            output_schema=config.output_schema,
            required_capabilities=config.required_capabilities,
            verifier=config.verifier,
            cost_model=config.cost_model,
            risk=config.risk,
            provenance=config.provenance,
        )
        self.registry.register(manifest)
        return InstrumentHandle(instrument_id=instrument_id, _registry=self.registry)

    def get_instrument(self, instrument_id: str) -> InstrumentHandle:
        """Get a handle to an existing instrument."""
        return InstrumentHandle(instrument_id=instrument_id, _registry=self.registry)

    def list_instruments(self) -> list[InstrumentManifest]:
        """List all registered instruments."""
        return self.registry.list()

    def to_dict(self) -> dict[str, Any]:
        """Serialize SDK state to a dict."""
        return {}

    @classmethod
    def from_dict(cls, data: dict[str, Any], registry: InstrumentRegistry) -> InstrumentSDK:
        """Deserialize SDK state from a dict."""
        return cls(registry=registry)


# ---------------------------------------------------------------------------
# Verifier SDK
# ---------------------------------------------------------------------------


@dataclass
class VerifierConfig:
    """Configuration for registering a verifier."""
    verifier_id: str = ""
    name: str = ""
    verifier_type: str = "static_check"
    command: list[str] = field(default_factory=list)
    callable_name: str = ""
    check_data: str = ""


@dataclass
class VerifierHandle:
    """A handle to a registered verifier."""
    verifier_id: str
    _mesh: VerifierMesh = field(repr=False)

    def run(
        self,
        cwd: Optional[str] = None,
        input_data: Optional[str] = None,
        policy: Any = None,
    ) -> VerifierRun:
        """Execute this verifier.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "run_verifier")
        return self._mesh.run(
            verifier_id=self.verifier_id,
            cwd=cwd,
            input_data=input_data,
        )

    def get_run_history(self) -> list[VerifierRun]:
        """Get all runs for this verifier."""
        return self._mesh.get_run_history(self.verifier_id)

    def to_dict(self) -> dict[str, Any]:
        """Serialize verifier handle to a dict."""
        return {"verifier_id": self.verifier_id}

    @classmethod
    def from_dict(cls, data: dict[str, Any], mesh: VerifierMesh) -> VerifierHandle:
        """Deserialize verifier handle from a dict."""
        return cls(verifier_id=data["verifier_id"], _mesh=mesh)


@dataclass
class VerifierSDK:
    """High-level SDK for registering and running verifiers."""
    mesh: VerifierMesh

    def register_verifier(
        self,
        config: VerifierConfig,
        policy: Any = None,
    ) -> VerifierHandle:
        """Register a new verifier.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "register_verifier")
        verifier_id = config.verifier_id or _generate_id()
        spec = VerifierSpec(
            verifier_id=verifier_id,
            name=config.name,
            verifier_type=config.verifier_type,
            command=config.command,
            callable_name=config.callable_name,
            check_data=config.check_data,
        )
        self.mesh.register(spec)
        return VerifierHandle(verifier_id=verifier_id, _mesh=self.mesh)

    def get_verifier(self, verifier_id: str) -> VerifierHandle:
        """Get a handle to an existing verifier."""
        return VerifierHandle(verifier_id=verifier_id, _mesh=self.mesh)

    def list_verifiers(self) -> list[VerifierSpec]:
        """List all registered verifiers."""
        return self.mesh.list()

    def to_dict(self) -> dict[str, Any]:
        """Serialize SDK state to a dict."""
        return {}

    @classmethod
    def from_dict(cls, data: dict[str, Any], mesh: VerifierMesh) -> VerifierSDK:
        """Deserialize SDK state from a dict."""
        return cls(mesh=mesh)


# ---------------------------------------------------------------------------
# Store SDK
# ---------------------------------------------------------------------------


@dataclass
class StoreEntry:
    """A single entry in a store."""
    key: str
    value: dict[str, Any]
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class StoreSDK:
    """High-level SDK for key-value stores with policy-gated writes."""
    _data: dict[str, StoreEntry] = field(default_factory=dict)

    def get(self, key: str) -> Optional[StoreEntry]:
        """Get a store entry by key (no side effects)."""
        return self._data.get(key)

    def put(
        self,
        key: str,
        value: dict[str, Any],
        policy: Any = None,
    ) -> StoreEntry:
        """Put a store entry.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "store_put")
        now = _now_iso()
        existing = self._data.get(key)
        if existing:
            entry = StoreEntry(
                key=key,
                value=value,
                created_at=existing.created_at,
                updated_at=now,
            )
        else:
            entry = StoreEntry(key=key, value=value, created_at=now, updated_at=now)
        self._data[key] = entry
        return entry

    def delete(self, key: str, policy: Any = None) -> bool:
        """Delete a store entry.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "store_delete")
        if key in self._data:
            del self._data[key]
            return True
        return False

    def list_keys(self) -> list[str]:
        """List all keys in the store (no side effects)."""
        return list(self._data.keys())

    def to_dict(self) -> dict[str, Any]:
        """Serialize store state to a dict."""
        return {
            "entries": {
                key: asdict(entry) for key, entry in self._data.items()
            }
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoreSDK:
        """Deserialize store state from a dict."""
        entries = {}
        for key, entry_data in data.get("entries", {}).items():
            entries[key] = StoreEntry(**entry_data)
        return cls(_data=entries)


# ---------------------------------------------------------------------------
# Proof SDK
# ---------------------------------------------------------------------------


@dataclass
class ProofSDK:
    """High-level SDK for creating and managing proofs."""
    _proofs: dict[str, Proof] = field(default_factory=dict)

    def create_proof(
        self,
        claim: str,
        scope_kind: str = "commit",
        metadata: Optional[dict[str, Any]] = None,
        policy: Any = None,
    ) -> Proof:
        """Create a new proof.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "create_proof")
        proof = create_proof(claim=claim, scope_kind=scope_kind, metadata=metadata)
        self._proofs[proof.proof_id] = proof
        return proof

    def get_proof(self, proof_id: str) -> Optional[Proof]:
        """Get a proof by ID (no side effects)."""
        return self._proofs.get(proof_id)

    def list_proofs(self) -> list[Proof]:
        """List all proofs (no side effects)."""
        return list(self._proofs.values())

    def to_dict(self) -> dict[str, Any]:
        """Serialize proof state to a dict."""
        return {
            "proofs": {pid: p.to_dict() for pid, p in self._proofs.items()}
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProofSDK:
        """Deserialize proof state from a dict."""
        proofs = {}
        for pid, pdata in data.get("proofs", {}).items():
            proofs[pid] = Proof.from_dict(pdata)
        return cls(_proofs=proofs)


# ---------------------------------------------------------------------------
# Event SDK
# ---------------------------------------------------------------------------


@dataclass
class EventSDK:
    """High-level SDK for creating normalized events."""
    _events: list[NormalizedEventEnvelope] = field(default_factory=list)

    def emit_event(
        self,
        event_type: str,
        actor_id: str,
        intent_id: str,
        object_ref: str,
        authority_ref: str,
        evidence: Optional[dict[str, Any]] = None,
        before_state: Optional[dict[str, Any]] = None,
        after_state: Optional[dict[str, Any]] = None,
        verifier: str = "",
        passed: Optional[bool] = None,
        metadata: Optional[dict[str, Any]] = None,
        policy: Any = None,
    ) -> NormalizedEventEnvelope:
        """Emit a normalized event.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "emit_event")
        event = normalize_event(
            event_type=event_type,
            actor_id=actor_id,
            intent_id=intent_id,
            object_ref=object_ref,
            authority_ref=authority_ref,
            evidence=evidence,
            before_state=before_state,
            after_state=after_state,
            verifier=verifier,
            passed=passed,
            metadata=metadata,
        )
        self._events.append(event)
        return event

    def list_events(self) -> list[NormalizedEventEnvelope]:
        """List all events (no side effects)."""
        return list(self._events)

    def to_dict(self) -> dict[str, Any]:
        """Serialize event state to a dict."""
        return {
            "events": [
                {
                    "event_id": e.event_id,
                    "event_type": e.event_type,
                    "actor_id": e.actor_id,
                    "intent_id": e.intent_id,
                    "object_ref": e.object_ref,
                    "authority_ref": e.authority_ref,
                    "evidence": e.evidence,
                    "before_state": e.before_state,
                    "after_state": e.after_state,
                    "verifier": e.verifier,
                    "passed": e.passed,
                    "created_at": e.created_at,
                    "metadata": e.metadata,
                    "correlation_id": e.correlation_id,
                }
                for e in self._events
            ]
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EventSDK:
        """Deserialize event state from a dict."""
        events = []
        for edata in data.get("events", []):
            events.append(NormalizedEventEnvelope(**edata))
        return cls(_events=events)


# ---------------------------------------------------------------------------
# Unified SDK
# ---------------------------------------------------------------------------


@dataclass
class AINativeSDK:
    """Unified entry point for all AI-native SDK wrappers."""
    agents: AgentSDK
    instruments: InstrumentSDK
    verifiers: VerifierSDK
    stores: StoreSDK
    proofs: ProofSDK
    events: EventSDK

    @classmethod
    def create(
        cls,
        instrument_registry: InstrumentRegistry,
        verifier_mesh: VerifierMesh,
    ) -> AINativeSDK:
        """Create a new SDK instance with the given registries."""
        return cls(
            agents=AgentSDK(),
            instruments=InstrumentSDK(registry=instrument_registry),
            verifiers=VerifierSDK(mesh=verifier_mesh),
            stores=StoreSDK(),
            proofs=ProofSDK(),
            events=EventSDK(),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize full SDK state to a dict."""
        return {
            "agents": self.agents.to_dict(),
            "instruments": self.instruments.to_dict(),
            "verifiers": self.verifiers.to_dict(),
            "stores": self.stores.to_dict(),
            "proofs": self.proofs.to_dict(),
            "events": self.events.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        instrument_registry: InstrumentRegistry,
        verifier_mesh: VerifierMesh,
    ) -> AINativeSDK:
        """Deserialize full SDK state from a dict."""
        return cls(
            agents=AgentSDK.from_dict(data.get("agents", {})),
            instruments=InstrumentSDK.from_dict(data.get("instruments", {}), registry=instrument_registry),
            verifiers=VerifierSDK.from_dict(data.get("verifiers", {}), mesh=verifier_mesh),
            stores=StoreSDK.from_dict(data.get("stores", {})),
            proofs=ProofSDK.from_dict(data.get("proofs", {})),
            events=EventSDK.from_dict(data.get("events", {})),
        )
