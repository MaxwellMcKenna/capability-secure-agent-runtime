"""
Substrate boot sequence: bootstrapping identities, stores, policies,
root capabilities, local daemon state, and recovery checkpoints.

Provides a deterministic boot sequence for the AI-native substrate
that models state transitions explicitly and requires explicit
capability/policy inputs for authority-bearing operations.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.schemas import canonicalize_object, SCHEMA_VERSION

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BOOTSTRAP_PRINCIPAL_ID = "system"
BOOTSTRAP_NAMESPACE = uuid.UUID("a1b2c3d4-e5f6-7890-abcd-ef1234567890")
CHECKPOINT_NAMESPACE = uuid.UUID("f0e1d2c3-b4a5-9687-1112-131415161718")

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SubstrateBootError(Exception):
    """Base exception for substrate boot errors."""
    pass


class BootAlreadyCompletedError(SubstrateBootError):
    """Raised when attempting to boot after successful boot."""
    def __init__(self) -> None:
        super().__init__("Substrate boot already completed.")


class BootNotCompletedError(SubstrateBootError):
    """Raised when checkpoint/recovery is requested before boot."""
    def __init__(self) -> None:
        super().__init__("Substrate boot has not been completed.")


class InvalidCheckpointError(SubstrateBootError):
    """Raised when a checkpoint is invalid or corrupted."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BootConfig:
    """Configuration for the substrate boot sequence.

    Attributes:
        root_dir: Directory for daemon data stores.
        signing_key: HMAC key for signing checkpoints and grants.
        bootstrap_principal_id: ID for the bootstrap principal.
        default_policy_ids: Optional list of policy identifiers to install.
        require_verifiers: If True, boot refuses to start without verifiers.
    """
    root_dir: str | Path
    signing_key: bytes
    bootstrap_principal_id: str = BOOTSTRAP_PRINCIPAL_ID
    default_policy_ids: List[str] = field(default_factory=list)
    require_verifiers: bool = False

    def __post_init__(self) -> None:
        if not self.root_dir:
            raise ValueError("root_dir must be non-empty.")
        if len(self.signing_key) < 16:
            raise ValueError("signing_key must be at least 16 bytes.")


@dataclass
class SubstrateBootState:
    """Snapshot of the substrate after boot.

    Contains references to the created objects and metadata.
    """
    substrate_id: str
    bootstrap_principal_ref: str
    root_capability_refs: List[str] = field(default_factory=list)
    policy_refs: List[str] = field(default_factory=list)
    ledger_state_hash: str = ""
    nonce: str = ""
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "substrate_id": self.substrate_id,
            "bootstrap_principal_ref": self.bootstrap_principal_ref,
            "root_capability_refs": self.root_capability_refs,
            "policy_refs": self.policy_refs,
            "ledger_state_hash": self.ledger_state_hash,
            "nonce": self.nonce,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SubstrateBootState:
        return cls(
            substrate_id=data["substrate_id"],
            bootstrap_principal_ref=data["bootstrap_principal_ref"],
            root_capability_refs=data.get("root_capability_refs", []),
            policy_refs=data.get("policy_refs", []),
            ledger_state_hash=data.get("ledger_state_hash", ""),
            nonce=data.get("nonce", ""),
            created_at=data.get("created_at", ""),
        )


@dataclass
class SubstrateCheckpoint:
    """A signed recovery checkpoint.

    Contains the boot state and a signature for integrity verification.
    """
    state: SubstrateBootState
    signature: str = ""

    def to_serializable(self) -> Dict[str, Any]:
        return {
            "state": self.state.to_dict(),
            "signature": self.signature,
        }

    @classmethod
    def from_serializable(cls, data: Dict[str, Any]) -> SubstrateCheckpoint:
        state = SubstrateBootState.from_dict(data["state"])
        return cls(state=state, signature=data.get("signature", ""))


# ---------------------------------------------------------------------------
# SubstrateBootSequence
# ---------------------------------------------------------------------------


class SubstrateBootSequence:
    """Manages the deterministic boot sequence of the AI-native substrate.

    Creates bootstrap identities, stores, policies, root capabilities,
    and produces signed recovery checkpoints.

    Authority transitions are explicitly modelled: no operation that
    issues authority, modifies state, or allocates resources is performed
    without explicit capability or policy input.
    """

    def __init__(self) -> None:
        self._daemon: Optional[AIDaemon] = None
        self._config: Optional[BootConfig] = None
        self._boot_state: Optional[SubstrateBootState] = None
        self._boot_completed: bool = False

    @property
    def boot_completed(self) -> bool:
        return self._boot_completed

    def boot(self, config: BootConfig) -> SubstrateBootState:
        """Execute the substrate boot sequence.

        This creates the daemon, initialises stores, creates the bootstrap
        principal, issues root capabilities, installs policies, and records
        the boot state.

        Args:
            config: Boot configuration.

        Returns:
            The resulting SubstrateBootState.

        Raises:
            BootAlreadyCompletedError: If boot() has already succeeded.
            SubstrateBootError: If required verifiers are missing.
        """
        if self._boot_completed:
            raise BootAlreadyCompletedError()

        # Validate configuration
        if config.require_verifiers and not config.default_policy_ids:
            raise SubstrateBootError(
                "require_verifiers=True but no default_policy_ids provided."
            )

        root_dir = Path(config.root_dir).resolve()
        root_dir.mkdir(parents=True, exist_ok=True)

        # Create daemon (does not start automatically)
        daemon = AIDaemon(root=root_dir, signing_key=config.signing_key)
        daemon.start()

        # Create bootstrap principal as a regular identity entry
        # Stored in the namespace as a serialized principal object
        principal_ref = make_object_ref("principal", config.bootstrap_principal_id)
        principal_obj = {
            "principal_id": config.bootstrap_principal_id,
            "kind": "principal",
            "public_identity": {"name": "Bootstrap"},
            "trust_domain": "bootstrap",
            "policy_refs": config.default_policy_ids[:],
            "revoked": False,
            "schema_version": SCHEMA_VERSION,
        }
        # Validate and canonicalize
        principal_obj = canonicalize_object("principal", principal_obj)

        # Register in namespace
        daemon.namespace.register(
            path=f"/principal/{config.bootstrap_principal_id}",
            object_type="principal",
            object_id=config.bootstrap_principal_id,
            title="Bootstrap Principal",
            metadata=principal_obj,
        )

        # Record bootstrap event
        daemon.ledger.append(
            event_type="substrate.boot.principal_created",
            actor_id=config.bootstrap_principal_id,
            intent_id="",
            object_ref=principal_ref,
            authority_ref="self",
            evidence={"bootstrap": True},
            metadata={},
        )

        # Issue root capability grants for the bootstrap principal
        # Typically a super-user capability
        root_cap = daemon.wallet.issue_for_intent(
            intent_id="",  # root intent is not an intent cell
            subject=config.bootstrap_principal_id,
            adapter="*",
            allowed_actions=("*",),
            metadata={"description": "Root bootstrap capability"},
        )
        root_cap_ref = make_object_ref("capability", root_cap.grant_id)
        daemon.namespace.register(
            path=f"/cap/{root_cap.grant_id}",
            object_type="grant",
            object_id=root_cap.grant_id,
            title="Root Capability Grant",
            metadata={
                "intent_id": "",
                "subject": config.bootstrap_principal_id,
                "adapter": "*",
                "allowed_actions": ["*"],
                "grant_id": root_cap.grant_id,
                "token_id": root_cap.token_id,
                "expires_at": root_cap.expires_at,
            },
        )
        daemon.ledger.append(
            event_type="substrate.boot.root_capability_issued",
            actor_id=config.bootstrap_principal_id,
            intent_id="",
            object_ref=root_cap_ref,
            authority_ref=principal_ref,
            evidence={"bootstrap": True},
        )

        # Install default policies
        policy_refs: List[str] = []
        for policy_id in config.default_policy_ids:
            # Each policy is a constraint rule; store it in namespace
            constraint_obj = {
                "constraint_id": policy_id,
                "type": "policy",
                "rule": {"policy_id": policy_id, "enforce": True},
                "severity": "mandatory",
                "enforced_by": "substrate",
            }
            try:
                constraint_obj = canonicalize_object("constraint", constraint_obj)
            except Exception as e:
                raise SubstrateBootError(f"Invalid policy {policy_id}: {e}") from e
            policy_ref = make_object_ref("constraint", policy_id)
            daemon.namespace.register(
                path=f"/policy/{policy_id}",
                object_type="constraint",
                object_id=policy_id,
                title=f"Policy {policy_id}",
                metadata=constraint_obj,
            )
            daemon.ledger.append(
                event_type="substrate.boot.policy_registered",
                actor_id=config.bootstrap_principal_id,
                intent_id="",
                object_ref=policy_ref,
                authority_ref=principal_ref,
                evidence={"policy_id": policy_id},
            )
            policy_refs.append(policy_ref)

        # Compute a state hash based on ledger events (count for now)
        ledger_events_count = len(daemon.ledger.replay())
        state_hash = hashlib.sha256(
            f"events:{ledger_events_count}".encode("utf-8")
        ).hexdigest()

        nonce = str(uuid.uuid5(BOOTSTRAP_NAMESPACE, config.bootstrap_principal_id))
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        substrate_id = f"substrate-{nonce[:8]}"

        boot_state = SubstrateBootState(
            substrate_id=substrate_id,
            bootstrap_principal_ref=principal_ref,
            root_capability_refs=[root_cap_ref],
            policy_refs=policy_refs,
            ledger_state_hash=state_hash,
            nonce=nonce,
            created_at=now,
        )

        self._daemon = daemon
        self._config = config
        self._boot_state = boot_state
        self._boot_completed = True

        # Record boot completion in ledger
        daemon.ledger.append(
            event_type="substrate.boot.completed",
            actor_id=config.bootstrap_principal_id,
            intent_id="",
            object_ref="/substrate/boot",
            authority_ref=principal_ref,
            evidence={"substrate_id": substrate_id},
        )

        return boot_state

    def create_checkpoint(self) -> SubstrateCheckpoint:
        """Create a signed recovery checkpoint from the current boot state.

        The checkpoint includes the boot state and a signature computed
        with the configured signing key.

        Returns:
            A SubstrateCheckpoint.

        Raises:
            BootNotCompletedError: If boot has not been completed.
        """
        if not self._boot_completed or self._boot_state is None:
            raise BootNotCompletedError()
        if self._config is None:
            raise BootNotCompletedError()

        # Sign the serialized state
        state_bytes = json.dumps(
            self._boot_state.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        signature = hmac.new(
            self._config.signing_key, state_bytes, hashlib.sha256
        ).hexdigest()

        return SubstrateCheckpoint(
            state=self._boot_state,
            signature=signature,
        )

    def recover_from_checkpoint(self, checkpoint: SubstrateCheckpoint) -> bool:
        """Verify a checkpoint and attempt recovery.

        Recovery verifies the signature, then checks that the current
        daemon state matches the expected bootstrap state.  If validation
        passes, the system is considered recovered.

        Args:
            checkpoint: The recovery checkpoint.

        Returns:
            True if recovery succeeded.

        Raises:
            BootNotCompletedError: If no boot has been performed yet.
            InvalidCheckpointError: If signature invalid or state mismatch.
        """
        if not self._boot_completed or self._boot_state is None:
            raise BootNotCompletedError()
        if self._config is None:
            raise BootNotCompletedError()

        # Verify signature
        state_bytes = json.dumps(
            checkpoint.state.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        expected_sig = hmac.new(
            self._config.signing_key, state_bytes, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected_sig, checkpoint.signature):
            raise InvalidCheckpointError("Invalid signature.")

        # Verify that boot state matches the expected one
        if checkpoint.state.substrate_id != self._boot_state.substrate_id:
            raise InvalidCheckpointError("Substrate ID mismatch.")
        if checkpoint.state.bootstrap_principal_ref != self._boot_state.bootstrap_principal_ref:
            raise InvalidCheckpointError("Bootstrap principal ref mismatch.")
        if set(checkpoint.state.root_capability_refs) != set(self._boot_state.root_capability_refs):
            raise InvalidCheckpointError("Root capability refs mismatch.")
        if set(checkpoint.state.policy_refs) != set(self._boot_state.policy_refs):
            raise InvalidCheckpointError("Policy refs mismatch.")
        if checkpoint.state.ledger_state_hash != self._boot_state.ledger_state_hash:
            raise InvalidCheckpointError("Ledger state hash mismatch.")

        # Verify that the daemon still contains these objects
        try:
            principal_ref = checkpoint.state.bootstrap_principal_ref
            parsed = parse_object_ref(principal_ref)
            entries = self._daemon.namespace.list(prefix=f"/principal/{parsed.object_id}")
            if not entries:
                raise InvalidCheckpointError("Bootstrap principal not found in namespace.")
            for cap_ref in checkpoint.state.root_capability_refs:
                cap_parsed = parse_object_ref(cap_ref)
                grant = self._daemon.wallet.get(cap_parsed.object_id)
                if grant is None:
                    raise InvalidCheckpointError(f"Root capability {cap_ref} not found.")
            for pol_ref in checkpoint.state.policy_refs:
                pol_parsed = parse_object_ref(pol_ref)
                entries = self._daemon.namespace.list(prefix=f"/policy/{pol_parsed.object_id}")
                if not entries:
                    raise InvalidCheckpointError(f"Policy {pol_ref} not found.")
        except InvalidCheckpointError:
            raise
        except Exception as e:
            raise InvalidCheckpointError(f"Recovery validation failed: {e}") from e

        return True

    @property
    def daemon(self) -> AIDaemon:
        """Return the underlying AIDaemon instance.

        Raises:
            BootNotCompletedError if boot has not been completed.
        """
        if not self._boot_completed or self._daemon is None:
            raise BootNotCompletedError()
        return self._daemon

    @property
    def boot_state(self) -> SubstrateBootState:
        if self._boot_state is None:
            raise BootNotCompletedError()
        return self._boot_state
