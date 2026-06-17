"""
Reference Adapter Interface: minimal abstract contracts for stores, agents,
instruments, verifiers, mesh peers, and economy components.

This module defines protocol-compliant adapter interfaces that third-party
implementations can implement to interoperate with the AI-native substrate
without depending on private implementation internals.

Design:
- Each adapter interface is an abstract base class (ABC) with typed
  dataclass inputs and outputs.
- All methods that may cause side effects, change state, or involve
  authority require an explicit `PolicyInput` argument containing
  capability, proof, and authority references.
- Methods that purely read state do not require `PolicyInput`.
- Adapters that implement these interfaces must enforce the stated
  state transition invariants and raise appropriate exceptions.
- The interfaces themselves are defined with only stdlib `abc` or
  small dataclasses composed with existing `agent_environment_lab.ai_native`
  primitives (e.g., `ObjectRef`, `ProtocolEnvelope`) where needed.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Common inputs / outputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyInput:
    """Explicit policy/capability/proof inputs required for side‑effects.

    All fields are optional; concrete implementations decide which
    combinations are sufficient for each operation.  A `None` PolicyInput
    MUST cause the operation to be denied (typically raising a
    ``PolicyRequiredError`` or a concrete adapter‑specific error).
    """

    # Capability references (ai://capability/... strings)
    capabilities: Tuple[str, ...] = ()
    # Proof references that attest the caller is authorised
    proofs: Tuple[str, ...] = ()
    # Authority references (e.g. ai://principal/...)
    authorities: Tuple[str, ...] = ()
    # Arbitrary metadata (e.g. correlation ids)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capabilities": list(self.capabilities),
            "proofs": list(self.proofs),
            "authorities": list(self.authorities),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PolicyInput:
        return cls(
            capabilities=tuple(data.get("capabilities", [])),
            proofs=tuple(data.get("proofs", [])),
            authorities=tuple(data.get("authorities", [])),
            metadata=data.get("metadata", {}),
        )


@dataclass(frozen=True)
class AdapterConfig:
    """Minimal configuration for initialising an adapter instance.

    Third‑party adapters typically accept this (or a subclass) in their
    constructors.
    """
    adapter_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AdapterError(Exception):
    """Base for all adapter-related errors."""
    pass


class PolicyRequiredError(AdapterError):
    """Raised when an operation required an explicit PolicyInput and none was supplied."""


class AuthorizationError(AdapterError):
    """Raised when policy evaluation denies the operation."""


class SerializationError(AdapterError):
    """Raised when serialisation / deserialisation fails."""


class NotFoundError(AdapterError):
    """Raised when a requested entity does not exist."""


class DuplicateError(AdapterError):
    """Raised when attempting to create an entity that already exists."""


class InvalidStateTransitionError(AdapterError):
    """Raised when an invalid state transition is attempted."""


# ---------------------------------------------------------------------------
# Store adapter (key‑value store with policy‑gated writes)
# ---------------------------------------------------------------------------


class StoreAdapter(abc.ABC):
    """Abstract key‑value store adapter.

    Reads are unrestricted; writes and deletes require a PolicyInput.
    """

    @abc.abstractmethod
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve the value for *key* (no side effects)."""
        ...

    @abc.abstractmethod
    def put(self, key: str, value: Dict[str, Any], policy: PolicyInput) -> None:
        """Store *value* under *key*.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the write.
        """
        ...

    @abc.abstractmethod
    def delete(self, key: str, policy: PolicyInput) -> bool:
        """Delete *key*.  Returns True if the key existed.

        Raisgs:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the delete.
        """
        ...

    @abc.abstractmethod
    def list_keys(self) -> List[str]:
        """Return all keys currently in the store (no side effects)."""
        ...


# ---------------------------------------------------------------------------
# Agent adapter (communication and registration)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentConfig:
    """Registration information for an agent."""
    agent_id: str
    public_identity: Dict[str, Any]
    endpoint: str = ""
    capabilities: Tuple[str, ...] = ()


class AgentAdapter(abc.ABC):
    """Abstract agent adapter for messaging and lifecycle management."""

    @abc.abstractmethod
    def register_agent(self, config: AgentConfig, policy: PolicyInput) -> None:
        """Register a new agent.

        Raises:
            PolicyRequiredError: if *policy* is None.
            DuplicateError: if the agent already exists.
            AuthorizationError: if policy denies registration.
        """
        ...

    @abc.abstractmethod
    def send_message(
        self,
        sender_id: str,
        recipient_id: str,
        message_type: str,
        payload: Dict[str, Any],
        policy: PolicyInput,
    ) -> Dict[str, Any]:
        """Send a signed message to another agent.

        Returns a dict representation of the resulting envelope.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the send.
            NotFoundError: if sender or recipient is not known.
        """
        ...

    @abc.abstractmethod
    def receive_messages(
        self, agent_id: str, policy: PolicyInput
    ) -> List[Dict[str, Any]]:
        """Receive verified messages for *agent_id*.

        Returns a list of envelope dicts.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the receive.
            NotFoundError: if the agent is not registered.
        """
        ...

    @abc.abstractmethod
    def get_agent_config(self, agent_id: str) -> Optional[AgentConfig]:
        """Retrieve the stored configuration for *agent_id* (no side effects)."""
        ...


# ---------------------------------------------------------------------------
# Instrument adapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstrumentConfig:
    """Description needed to register an instrument."""
    instrument_id: str
    name: str
    version: str
    manifest: Dict[str, Any]
    required_capabilities: Tuple[str, ...] = ()
    verifier_refs: Tuple[str, ...] = ()


class InstrumentAdapter(abc.ABC):
    """Abstract instrument adapter."""

    @abc.abstractmethod
    def register_instrument(
        self, config: InstrumentConfig, policy: PolicyInput
    ) -> None:
        """Register a new instrument.

        Raises:
            PolicyRequiredError: if *policy* is None.
            DuplicateError: if the instrument already exists.
            AuthorizationError: if policy denies registration.
        """
        ...

    @abc.abstractmethod
    def get_manifest(self, instrument_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve the manifest for *instrument_id* (no side effects)."""
        ...

    @abc.abstractmethod
    def record_run(
        self,
        instrument_id: str,
        input_data: str,
        output_data: str,
        passed: bool,
        cost: float,
        policy: PolicyInput,
    ) -> str:
        """Record an execution run.

        Returns the generated run id.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the recording.
            NotFoundError: if the instrument is not registered.
        """
        ...

    @abc.abstractmethod
    def list_runs(self, instrument_id: str) -> List[Dict[str, Any]]:
        """Return all runs for *instrument_id* (no side effects)."""
        ...


# ---------------------------------------------------------------------------
# Verifier adapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifierConfig:
    """Description needed to register a verifier."""
    verifier_id: str = ""
    name: str = ""
    verifier_type: str = "command"
    command: Tuple[str, ...] = ()
    callable_name: str = ""
    check_data: str = ""


class VerifierAdapter(abc.ABC):
    """Abstract verifier adapter."""

    @abc.abstractmethod
    def register_verifier(
        self, config: VerifierConfig, policy: PolicyInput
    ) -> None:
        """Register a new verifier.

        Raises:
            PolicyRequiredError: if *policy* is None.
            DuplicateError: if the verifier already exists.
            AuthorizationError: if policy denies registration.
        """
        ...

    @abc.abstractmethod
    def get_spec(self, verifier_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve the verifier specification (no side effects)."""
        ...

    @abc.abstractmethod
    def run(
        self,
        verifier_id: str,
        cwd: Optional[str],
        input_data: Optional[str],
        policy: PolicyInput,
    ) -> Dict[str, Any]:
        """Execute a verifier and return a run result dict.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the execution.
            NotFoundError: if the verifier is not registered.
        """
        ...

    @abc.abstractmethod
    def get_run_history(self, verifier_id: str) -> List[Dict[str, Any]]:
        """Return all runs for *verifier_id* (no side effects)."""
        ...


# ---------------------------------------------------------------------------
# Mesh peer adapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeerCard:
    """Minimal peer card for discovery."""
    agent_id: str
    display_name: str
    endpoint: str
    capabilities: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "endpoint": self.endpoint,
            "capabilities": list(self.capabilities),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PeerCard:
        return cls(
            agent_id=data["agent_id"],
            display_name=data["display_name"],
            endpoint=data["endpoint"],
            capabilities=tuple(data.get("capabilities", [])),
        )


class MeshPeerAdapter(abc.ABC):
    """Abstract mesh peer adapter."""

    @abc.abstractmethod
    def publish_peer(self, card: PeerCard, policy: PolicyInput) -> None:
        """Publish a peer card to the mesh.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the publish.
        """
        ...

    @abc.abstractmethod
    def discover_peers(
        self, capability: str, policy: PolicyInput
    ) -> List[PeerCard]:
        """Return peers that offer *capability*.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the discovery.
        """
        ...

    @abc.abstractmethod
    def get_peer_card(self, agent_id: str) -> Optional[PeerCard]:
        """Return a single peer card (no side effects)."""
        ...

    @abc.abstractmethod
    def update_reachability(
        self, agent_id: str, reachable: bool, policy: PolicyInput
    ) -> None:
        """Update the reachability status of a peer.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the update.
        """
        ...


# ---------------------------------------------------------------------------
# Economy adapter (credit accounts, escrow, disputes)
# ---------------------------------------------------------------------------


class EconomyAdapter(abc.ABC):
    """Abstract economy adapter for fake‑credit operations."""

    @abc.abstractmethod
    def create_account(
        self, agent_id: str, initial_balance: int, policy: PolicyInput
    ) -> None:
        """Create a credit account for *agent_id*.

        Raises:
            PolicyRequiredError: if *policy* is None.
            DuplicateError: if the account already exists.
            AuthorizationError: if policy denies creation.
        """
        ...

    @abc.abstractmethod
    def get_balance(self, agent_id: str) -> int:
        """Return the current balance (no side effects)."""
        ...

    @abc.abstractmethod
    def hold_escrow(
        self,
        buyer: str,
        seller: str,
        amount: int,
        ref: str,
        policy: PolicyInput,
    ) -> int:
        """Place *amount* in escrow between *buyer* and *seller*.

        Returns the hold id.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the hold.
            ValueError: if buyer has insufficient balance.
        """
        ...

    @abc.abstractmethod
    def release_escrow(self, hold_id: int, policy: PolicyInput) -> None:
        """Release escrowed funds to the seller.

        Raises:
            PolicyRequiredError: if *policy* is None.
            NotFoundError: if the hold does not exist.
            InvalidStateTransitionError: if the hold is not in 'held' state.
            AuthorizationError: if policy denies the release.
        """
        ...

    @abc.abstractmethod
    def refund_escrow(self, hold_id: int, policy: PolicyInput) -> None:
        """Refund escrowed funds to the buyer.

        Raises:
            PolicyRequiredError: if *policy* is None.
            NotFoundError: if the hold does not exist.
            InvalidStateTransitionError: if the hold is not in 'held' state.
            AuthorizationError: if policy denies the refund.
        """
        ...

    @abc.abstractmethod
    def open_dispute(
        self,
        ref: str,
        claimant: str,
        respondent: str,
        claim: str,
        evidence: List[str],
        policy: PolicyInput,
    ) -> str:
        """Open a dispute case and return its case id.

        Raises:
            PolicyRequiredError: if *policy* is None.
            AuthorizationError: if policy denies the action.
        """
        ...

    @abc.abstractmethod
    def resolve_dispute(
        self,
        case_id: str,
        outcome: str,
        reason: str,
        release_to: Optional[str],
        policy: PolicyInput,
    ) -> None:
        """Resolve a dispute.

        Raises:
            PolicyRequiredError: if *policy* is None.
            NotFoundError: if the case does not exist.
            InvalidStateTransitionError: if the case is already resolved.
            AuthorizationError: if policy denies the resolution.
        """
        ...
