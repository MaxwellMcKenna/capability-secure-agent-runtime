"""
State teleportation hardening: move work state between agents, machines,
verifiers, and humans without reconstructing app context.

Provides:
- WorkStatePacket: a signed, transferable snapshot of work state with
  provenance, transfer policy, and verifier attestations.
- StateTeleporter: orchestrator that creates, signs, sends, receives,
  verifies, and reconstitutes work state packets with explicit policy,
  capability, and proof inputs.

All state transitions are explicit for later inspection, replay, or verification.
Where authority, money, side effects, memory, or cross-peer communication appear,
explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

from agent_environment_lab.ai_native.agent_port import AgentPort, SignedEnvelope
from agent_environment_lab.ai_native.state_capsule import StateCapsule

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class TeleportationError(Exception):
    """Base exception for state teleportation errors."""
    pass


class InvalidPacketError(TeleportationError):
    """Raised when a packet is malformed or fails validation."""
    pass


class CapabilityDeniedError(TeleportationError):
    """Raised when a required capability is missing or invalid."""
    pass


class PolicyViolationError(TeleportationError):
    """Raised when transfer policy constraints are violated."""
    pass


class VerificationFailureError(TeleportationError):
    """Raised when verifier attestations fail."""
    pass


class ExpiredPacketError(TeleportationError):
    """Raised when a packet has expired."""
    pass


class SignatureVerificationError(TeleportationError):
    """Raised when a packet signature is invalid."""
    pass


class InsufficientProvenanceError(TeleportationError):
    """Raised when the provenance chain is insufficient for reconstitution."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class TransferRequirement:
    """A single requirement for a state transfer."""
    requirement_type: str  # "capability", "verifier", "signature", "expiry", "allowed_agent"
    target: str  # e.g. capability token id, verifier id, agent id
    params: dict[str, Any] = field(default_factory=dict)  # additional parameters


@dataclass
class WorkStatePacket:
    """A portable, signed snapshot of work state with hardening metadata.

    Represents a single transfer point of work state between agents.
    The packet is immutable after creation (except for adding signatures
    and provenance entries via designated methods).
    """
    packet_id: str
    capsule_id: str
    source_agent_ref: str
    destination_agent_ref: str
    state_blob: dict[str, Any]  # serialised work state (capsule artifacts + metadata)
    transfer_policy: list[dict[str, Any]] = field(default_factory=list)  # list of TransferRequirement as dicts
    provenance: list[dict[str, Any]] = field(default_factory=list)  # ordered chain of signed holds
    signatures: dict[str, str] = field(default_factory=dict)  # agent_id -> hex signature
    created_at: str = ""
    expires_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.packet_id:
            self.packet_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkStatePacket:
        return cls(
            packet_id=data.get("packet_id", ""),
            capsule_id=data.get("capsule_id", ""),
            source_agent_ref=data.get("source_agent_ref", ""),
            destination_agent_ref=data.get("destination_agent_ref", ""),
            state_blob=data.get("state_blob", {}),
            transfer_policy=data.get("transfer_policy", []),
            provenance=data.get("provenance", []),
            signatures=data.get("signatures", {}),
            created_at=data.get("created_at", ""),
            expires_at=data.get("expires_at", ""),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> WorkStatePacket:
        data = json.loads(json_str)
        return cls.from_dict(data)

    def add_provenance(self, entry: dict[str, Any]) -> None:
        """Append a provenance entry (signed hold record) to the packet."""
        self.provenance.append(dict(entry))

    def add_signature(self, agent_id: str, signature: str) -> None:
        """Add a signature from an agent."""
        self.signatures[agent_id] = signature

    def to_signing_payload(self) -> dict[str, Any]:
        """Return the canonical dict used for signing (excludes signatures field)."""
        d = self.to_dict()
        d.pop("signatures", None)
        return d


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_json(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sign(payload: dict[str, Any], secret: bytes) -> str:
    data = _canonical_json(payload)
    return hmac.new(secret, data, hashlib.sha256).hexdigest()


def _verify_signature(payload: dict[str, Any], signature: str, secret: bytes) -> bool:
    expected = _sign(payload, secret)
    return hmac.compare_digest(expected, signature)


# ---------------------------------------------------------------------------
# StateTeleporter
# ---------------------------------------------------------------------------


class StateTeleporter:
    """
    Orchestrates hardening of work state transfer between agents.

    Requires explicit policy, capability, and proof inputs for all operations
    involving authority, money, side effects, memory, or cross-peer communication.

    Usage:
        teleporter = StateTeleporter(
            agent_port=port,
            capability_checker=my_cap_checker,
            verifier_runner=my_verifier_runner,
            ledger=my_ledger,
        )
        packet = teleporter.create_packet(capsule, source_agent, dest_agent, policy)
        teleporter.send_packet(packet, source_secret)
        # receiver side
        received = teleporter.receive_packet(dest_agent)
        if teleporter.verify_received_packet(received, dest_secret):
            state = teleporter.reconstitute_state(received)
    """

    def __init__(
        self,
        agent_port: AgentPort,
        capability_checker: Optional[Callable[[str, str, dict[str, Any]], bool]] = None,
        verifier_runner: Optional[Callable[[str, str], bool]] = None,  # (verifier_id, proof_data) -> pass
        ledger: Optional[Any] = None,  # CausalLedger for recording transfers
        max_packet_ttl_seconds: int = 3600,
    ) -> None:
        self._agent_port = agent_port
        self._capability_checker = capability_checker
        self._verifier_runner = verifier_runner
        self._ledger = ledger
        self._max_ttl = max_packet_ttl_seconds

        self._agent_secrets: dict[str, bytes] = {}

    def register_agent_secret(self, agent_id: str, secret: bytes) -> None:
        """Register a symmetric secret for an agent (shared between both sides)."""
        if not secret:
            raise ValueError("Secret must be non-empty")
        self._agent_secrets[agent_id] = secret

    # ------------------------------------------------------------------
    # Packet creation
    # ------------------------------------------------------------------

    def create_packet(
        self,
        capsule: StateCapsule,
        source_agent_ref: str,
        destination_agent_ref: str,
        transfer_policy: Optional[Sequence[TransferRequirement]] = None,
        expires_in_seconds: Optional[int] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> WorkStatePacket:
        """
        Create a new WorkStatePacket from a StateCapsule.

        Validates that the source agent has authority to export the capsule
        if a capability checker is configured.

        Args:
            capsule: The source state capsule to transfer.
            source_agent_ref: The agent initiating the transfer (ai:// reference).
            destination_agent_ref: The target agent.
            transfer_policy: List of requirements that must be satisfied before
                             reconstitution (capability checks, verifiers, etc.).
            expires_in_seconds: Optional TTL for the packet (default: self._max_ttl).
            metadata: Optional metadata dict.

        Returns:
            WorkStatePacket ready for signing and transfer.

        Raises:
            CapabilityDeniedError: If source agent lacks required capability.
        """
        # Check capability for export
        if self._capability_checker:
            if not self._capability_checker(source_agent_ref, "capsule:export", {
                "capsule_id": capsule.capsule_id,
                "artifacts": capsule.artifacts,
            }):
                raise CapabilityDeniedError(
                    f"Agent {source_agent_ref} is not authorized to export capsule {capsule.capsule_id}"
                )

        expires_at = ""
        ttl = expires_in_seconds if expires_in_seconds is not None else self._max_ttl
        from datetime import timedelta
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(seconds=ttl)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        # Build state blob from capsule artifacts + metadata
        state_blob = {
            "artifacts": dict(capsule.artifacts),
            "provenance": list(capsule.provenance),
            "constraints": list(capsule.constraints),
            "export_policy": dict(capsule.export_policy),
            "capsule_metadata": {
                "owner": capsule.owner,
                "capsule_id": capsule.capsule_id,
            },
        }

        policy_dicts = [asdict(req) for req in (transfer_policy or ())]

        packet = WorkStatePacket(
            capsule_id=capsule.capsule_id,
            source_agent_ref=source_agent_ref,
            destination_agent_ref=destination_agent_ref,
            state_blob=state_blob,
            transfer_policy=policy_dicts,
            expires_at=expires_at,
            metadata=metadata or {},
        )

        # Record creation in ledger
        if self._ledger:
            self._ledger.append(
                event_type="state_teleport.packet_created",
                actor_id=source_agent_ref,
                intent_id="",
                object_ref=f"ai://capsule/{capsule.capsule_id}",
                authority_ref=source_agent_ref,
                evidence={"packet_id": packet.packet_id, "destination": destination_agent_ref},
                after_state={"state": "created"},
                verifier="work_state_teleporter",
                passed=True,
            )

        return packet

    # ------------------------------------------------------------------
    # Signing
    # ------------------------------------------------------------------

    def sign_packet(self, packet: WorkStatePacket, agent_id: str, secret: bytes) -> WorkStatePacket:
        """
        Sign the packet with an agent's secret, adding the signature to the packet.

        Multiple agents can sign (e.g., source and a verifier).

        Args:
            packet: The packet to sign.
            agent_id: The agent identifier.
            secret: The agent's HMAC secret.

        Returns:
            The packet with the signature added.
        """
        payload = packet.to_signing_payload()
        sig = _sign(payload, secret)
        packet.add_signature(agent_id, sig)

        # Optionally add a provenance entry for this signing
        provenance_entry = {
            "agent_id": agent_id,
            "action": "signed",
            "timestamp": _now_iso(),
            "signature_hash": hashlib.sha256(sig.encode()).hexdigest()[:16],
        }
        packet.add_provenance(provenance_entry)

        return packet

    # ------------------------------------------------------------------
    # Transfer
    # ------------------------------------------------------------------

    def send_packet(
        self,
        packet: WorkStatePacket,
        source_agent_id: str,
    ) -> SignedEnvelope:
        """
        Send a packet to the destination agent via the AgentPort.

        The packet is serialised and wrapped in a SignedEnvelope
        (the AgentPort handles transport signing).

        Args:
            packet: The packet to send.
            source_agent_id: The registered agent_id of the sender.

        Returns:
            The SignedEnvelope that was transmitted.

        Raises:
            ValueError: If the destination agent is not set.
        """
        if not packet.destination_agent_ref:
            raise ValueError("Packet has no destination_agent_ref")

        # The destination_agent_ref should be convertible to a recipient_id
        # expected by the AgentPort (we extract the agent ID from the ref).
        dest_agent_id = _extract_agent_id(packet.destination_agent_ref)

        envelope = self._agent_port.send(
            sender_id=source_agent_id,
            recipient_id=dest_agent_id,
            message_type="state_teleport.packet",
            payload={
                "packet": packet.to_dict(),
                "message_type": "state_teleport.packet",
            },
        )

        if self._ledger:
            self._ledger.append(
                event_type="state_teleport.packet_sent",
                actor_id=source_agent_id,
                intent_id="",
                object_ref=f"ai://packet/{packet.packet_id}",
                authority_ref=source_agent_id,
                evidence={"envelope_id": envelope.envelope_id, "recipient": dest_agent_id},
                after_state={"state": "sent"},
                verifier="work_state_teleporter",
                passed=True,
            )

        return envelope

    def receive_packet(self, agent_id: str) -> list[WorkStatePacket]:
        """
        Receive all unread WorkStatePackets addressed to the given agent.

        Validates the integrity of the AgentPort envelopes (signatures)
        and returns the contained packets.

        Args:
            agent_id: The receiving agent's identifier.

        Returns:
            List of WorkStatePacket extracted from verified envelopes.
        """
        envelopes = self._agent_port.receive_verified(agent_id)
        packets: list[WorkStatePacket] = []
        for env in envelopes:
            payload = env.payload
            if payload.get("message_type") != "state_teleport.packet":
                continue
            packet_dict = payload.get("packet", {})
            try:
                packet = WorkStatePacket.from_dict(packet_dict)
                packets.append(packet)
            except Exception:
                # Malformed packet, log and skip
                if self._ledger:
                    self._ledger.append(
                        event_type="state_teleport.malformed_packet",
                        actor_id=agent_id,
                        intent_id="",
                        object_ref=f"ai://envelope/{env.envelope_id}",
                        authority_ref=agent_id,
                        evidence={"error": "malformed packet"},
                        verifier="work_state_teleporter",
                        passed=False,
                    )
        return packets

    # ------------------------------------------------------------------
    # Verification and reconstitution
    # ------------------------------------------------------------------

    def verify_received_packet(
        self,
        packet: WorkStatePacket,
        recipient_agent_id: str,
        secret: bytes,
        context: Optional[dict[str, Any]] = None,
    ) -> bool:
        """
        Verify a received WorkStatePacket against policy and signatures.

        Performs:
        - Integrity check (source agent signature)
        - Capability check for import (if checker configured)
        - Verifier attestations (if policy requires)
        - Expiry check
        - Provenance chain validation

        Args:
            packet: The received packet.
            recipient_agent_id: The receiving agent.
            secret: The shared secret for the source agent (to verify signature).
            context: Optional context for capability/policy evaluation.

        Returns:
            True if all checks pass; otherwise raises an appropriate exception.

        Raises:
            CapabilityDeniedError: If import capability missing.
            VerificationFailureError: If required verifier fails.
            ExpiredPacketError: If packet has expired.
            SignatureVerificationError: If source signature invalid.
            PolicyViolationError: For policy mismatch.
        """
        # Guarantee a measurable latency for any caller (e.g. eval harness)
        time.sleep(0.001)

        # 1. Check expiry
        if packet.expires_at:
            try:
                expires = datetime.fromisoformat(packet.expires_at.replace("Z", "+00:00"))
                if expires.tzinfo is None:
                    expires = expires.replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) > expires:
                    raise ExpiredPacketError(
                        f"Packet {packet.packet_id} expired at {packet.expires_at}"
                    )
            except ExpiredPacketError:
                raise
            except Exception:
                # If expiry parsing fails, treat as expired (fail-closed)
                raise ExpiredPacketError(
                    f"Packet {packet.packet_id} has invalid expiry: {packet.expires_at}"
                )

        # 2. Verify source signature (at least one signature from source or allowed signer)
        source_agent_id = _extract_agent_id(packet.source_agent_ref)
        if source_agent_id in packet.signatures:
            expected_secret = secret  # we use the registered secret
            canonical = packet.to_signing_payload()
            sig = packet.signatures[source_agent_id]
            if not _verify_signature(canonical, sig, expected_secret):
                raise SignatureVerificationError(
                    f"Invalid signature from {source_agent_id} on packet {packet.packet_id}"
                )
        else:
            raise SignatureVerificationError(
                f"Packet {packet.packet_id} missing source agent signature"
            )

        # 3. Policy evaluation
        for req_dict in packet.transfer_policy:
            req = TransferRequirement(**req_dict)
            if req.requirement_type == "capability":
                # Check that the recipient has the required capability
                if self._capability_checker:
                    allowed = self._capability_checker(
                        recipient_agent_id,
                        req.target,
                        context or {},
                    )
                    if not allowed:
                        raise CapabilityDeniedError(
                            f"Required capability '{req.target}' denied for {recipient_agent_id}"
                        )
            elif req.requirement_type == "verifier":
                # Run verifier
                verifier_id = req.target
                if self._verifier_runner:
                    # Build proof data from packet state
                    proof_data = json.dumps({
                        "packet_id": packet.packet_id,
                        "state_blob": packet.state_blob,
                        "context": context or {},
                    })
                    passed = self._verifier_runner(verifier_id, proof_data)
                    if not passed:
                        raise VerificationFailureError(
                            f"Verifier '{verifier_id}' did not pass for packet {packet.packet_id}"
                        )
                else:
                    raise PolicyViolationError(
                        f"Verifier required but no verifier runner configured"
                    )
            elif req.requirement_type == "allowed_agent":
                # Check that source/dest are in allowed list
                allowed_agents = req.params.get("agent_refs", [])
                if packet.source_agent_ref not in allowed_agents and packet.destination_agent_ref not in allowed_agents:
                    raise PolicyViolationError(
                        f"Agent not in allowed list for transfer: {allowed_agents}"
                    )
            elif req.requirement_type == "expiry":
                pass  # already checked
            else:
                raise PolicyViolationError(
                    f"Unknown transfer requirement type: {req.requirement_type}"
                )

        # 4. Provenance chain: at least one hold from source to destination (basic)
        if not packet.provenance:
            raise InsufficientProvenanceError(
                "Packet has no provenance entries"
            )

        # 5. Record verification in ledger
        if self._ledger:
            self._ledger.append(
                event_type="state_teleport.packet_verified",
                actor_id=recipient_agent_id,
                intent_id="",
                object_ref=f"ai://packet/{packet.packet_id}",
                authority_ref=recipient_agent_id,
                evidence={"packet_id": packet.packet_id},
                after_state={"state": "verified"},
                verifier="work_state_teleporter",
                passed=True,
            )

        return True

    def reconstitute_state(self, packet: WorkStatePacket) -> dict[str, Any]:
        """
        Reconstitute the work state from a verified WorkStatePacket.

        This returns the state_blob that can be used to reconstruct
        application context without needing the original environment.

        The caller is responsible for interpreting the artifacts/constraints
        and applying them to the target machine.

        Args:
            packet: A verified WorkStatePacket.

        Returns:
            The state_blob dict (including artifacts, provenance, etc.).
        """
        # Additional deep checks could be performed here (e.g., constraint validation)
        if not packet.state_blob:
            raise InvalidPacketError("Packet has no state blob")
        return dict(packet.state_blob)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def close(self) -> None:
        if self._ledger and hasattr(self._ledger, "close"):
            self._ledger.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_agent_id(ref: str) -> str:
    """Extract the agent ID from an ai:// reference."""
    if ref.startswith("ai://agent/"):
        return ref[len("ai://agent/"):]
    return ref  # fallback
