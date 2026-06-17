"""
Capsule Transfer Protocol over Agent Port.

Provides first-class helpers for exporting, sending, and receiving
StateCapsule objects via AgentPort message envelopes.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from .agent_port import AgentPort, AgentPortMessage
from .state_capsule import StateCapsule, StateCapsuleStore


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class CapsuleTransferRequest:
    """A prepared capsule transfer request ready to be sent over AgentPort."""

    transfer_id: str
    sender_id: str
    recipient_id: str
    capsule_id: str
    capsule_export: dict[str, Any]
    created_at: str
    message_type: str = AgentPortMessage.CAPSULE_TRANSFERRED

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_payload(cls, data: dict[str, Any]) -> CapsuleTransferRequest:
        return cls(**data)


@dataclass
class CapsuleTransferResult:
    """Result of a capsule transfer operation."""

    success: bool
    transfer_id: str
    capsule_id: str
    message: str = ""
    capsule: StateCapsule | None = None


class CapsuleTransferService:
    """Service for transferring StateCapsule objects between agents via AgentPort."""

    def __init__(
        self,
        capsule_store: StateCapsuleStore,
        agent_port: AgentPort,
    ) -> None:
        self._capsule_store = capsule_store
        self._agent_port = agent_port

    def export_for_transfer(
        self,
        capsule_id: str,
        sender_id: str,
        recipient_id: str,
        transfer_id: str | None = None,
    ) -> CapsuleTransferRequest:
        """Export a capsule and wrap it in a transfer request."""
        capsule_export = self._capsule_store.export(capsule_id)
        if transfer_id is None:
            transfer_id = _generate_id()
        return CapsuleTransferRequest(
            transfer_id=transfer_id,
            sender_id=sender_id,
            recipient_id=recipient_id,
            capsule_id=capsule_id,
            capsule_export=capsule_export,
            created_at=_now_iso(),
        )

    def send_capsule(
        self,
        capsule_id: str,
        sender_id: str,
        recipient_id: str,
    ) -> CapsuleTransferResult:
        """Export and send a capsule via AgentPort."""
        request = self.export_for_transfer(capsule_id, sender_id, recipient_id)
        payload = request.to_payload()
        try:
            self._agent_port.send(
                sender_id=sender_id,
                recipient_id=recipient_id,
                message_type=AgentPortMessage.CAPSULE_TRANSFERRED,
                payload=payload,
            )
        except Exception as e:
            return CapsuleTransferResult(
                success=False,
                transfer_id=request.transfer_id,
                capsule_id=capsule_id,
                message=f"Failed to send capsule: {e}",
            )
        return CapsuleTransferResult(
            success=True,
            transfer_id=request.transfer_id,
            capsule_id=capsule_id,
            message="Capsule sent successfully",
        )

    def receive_capsule(
        self,
        raw_payload: dict[str, Any],
        overwrite: bool = False,
    ) -> StateCapsule:
        """Receive a capsule from a raw payload and import it into the store."""
        request = CapsuleTransferRequest.from_payload(raw_payload)
        capsule_export = request.capsule_export
        capsule = self._capsule_store.import_capsule(capsule_export, overwrite=overwrite)
        return capsule
