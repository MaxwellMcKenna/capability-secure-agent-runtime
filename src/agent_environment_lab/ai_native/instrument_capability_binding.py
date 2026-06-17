"""
Instrument Capability Binding: bind attenuated capabilities to an instrument run
and deny ambient authority.

This module ensures that every instrument run presents an explicit capability
grant before executing any side-effect actions. The binder creates short-lived,
run-specific tokens that tie a parent capability grant to a particular
instrument run, preventing unrestricted access.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Dict, List, Tuple

from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class InstrumentCapabilityBindingError(Exception):
    """Base exception for instrument capability binding errors."""
    pass


class BindingNotFoundError(InstrumentCapabilityBindingError):
    """Raised when a binding is not found."""
    def __init__(self, binding_id: str) -> None:
        self.binding_id = binding_id
        super().__init__(f"Binding '{binding_id}' not found")


class BindingNotActiveError(InstrumentCapabilityBindingError):
    """Raised when a binding is not active (revoked/expired)."""
    def __init__(self, binding_id: str, status: str) -> None:
        self.binding_id = binding_id
        self.status = status
        super().__init__(f"Binding '{binding_id}' is {status}")


class AmbientAuthorityDeniedError(InstrumentCapabilityBindingError):
    """Raised when an instrument run attempts to act without an active binding."""
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        super().__init__(f"No active capability binding for run '{run_id}' – ambient authority denied")


class InsufficientCapabilitiesError(InstrumentCapabilityBindingError):
    """Raised when the parent grant does not cover required instrument capabilities."""
    def __init__(self, instrument_id: str, required: Tuple[str, ...], grant_id: str) -> None:
        self.instrument_id = instrument_id
        self.required = required
        self.grant_id = grant_id
        super().__init__(
            f"Grant '{grant_id}' lacks required capabilities {required} for instrument '{instrument_id}'"
        )


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstrumentCapabilityBinding:
    """Record of a capability grant bound to a specific instrument run."""
    binding_id: str
    run_id: str
    instrument_id: str
    parent_grant_id: str
    bound_grant_id: str
    status: str
    caveats: Tuple[str, ...] = ()
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in ("active", "revoked", "expired"):
            raise ValueError(f"Invalid binding status: {self.status}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# InstrumentCapabilityBinder
# ---------------------------------------------------------------------------


class InstrumentCapabilityBinder:
    """
    Manages the lifecycle of capability bindings for instrument runs.

    This binder:
    - Issues attenuated capability grants tied to a specific run ID.
    - Validates that the parent grant covers the instrument's required capabilities.
    - Stores binding records and enforces that every run must have an active
      binding (ambient authority denied otherwise).
    - Allows revocation of bindings to revoke the bound token.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        registry: InstrumentRegistry,
    ) -> None:
        self._wallet = wallet
        self._registry = registry
        # In-memory store of bindings (maps binding_id to InstrumentCapabilityBinding)
        self._bindings: Dict[str, InstrumentCapabilityBinding] = {}

    # ------------------------------------------------------------------
    # Binding creation
    # ------------------------------------------------------------------

    def bind(
        self,
        run_id: str,
        instrument_id: str,
        parent_grant_id: str,
        *,
        ttl_seconds: int = 300,
        max_actions: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> InstrumentCapabilityBinding:
        """
        Create a capability binding for an instrument run.

        Args:
            run_id: The instrument run ID.
            instrument_id: The instrument being executed.
            parent_grant_id: The grant that authorizes this instrument execution.
            ttl_seconds: Lifetime of the bound token (default 5 minutes).
            max_actions: If set, a max_actions caveat is added to limit total
                         actions the run can perform.
            metadata: Optional metadata attached to the binding.

        Returns:
            A new active InstrumentCapabilityBinding.

        Raises:
            BindingNotFoundError: If the parent grant does not exist.
            InsufficientCapabilitiesError: If the parent grant does not cover
                                           the instrument's required capabilities.
            InstrumentCapabilityBindingError: If an active binding already exists
                                             for this run ID.
        """
        # Check for existing active binding for this run
        for existing in self._bindings.values():
            if existing.run_id == run_id and existing.status == "active":
                raise InstrumentCapabilityBindingError(
                    f"Active binding already exists for run '{run_id}' (binding_id={existing.binding_id})"
                )

        # Validate parent grant
        parent_grant = self._wallet.require(parent_grant_id)
        if parent_grant.status != "active":
            raise InstrumentCapabilityBindingError(
                f"Parent grant '{parent_grant_id}' is not active (status={parent_grant.status})"
            )

        # Check instrument capabilities
        instrument = self._registry.require(instrument_id)
        required_caps = instrument.required_capabilities
        if required_caps:
            # The parent grant's allowed_actions and granted_capabilities together
            # must cover all required capabilities.
            allowed_set = set(parent_grant.allowed_actions) | set(parent_grant.granted_capabilities)
            missing = [c for c in required_caps if c not in allowed_set and "*" not in allowed_set]
            if missing:
                raise InsufficientCapabilitiesError(
                    instrument_id=instrument_id,
                    required=required_caps,
                    grant_id=parent_grant_id,
                )

        # Build caveats for the bound token
        add_caveats = [f"run_id:{run_id}"]
        if max_actions is not None:
            add_caveats.append(f"max_actions:{int(max_actions)}")

        # Attenuate the parent grant to create a run-scoped token
        child_grant = self._wallet.attenuate(
            grant_id=parent_grant_id,
            add_caveats=add_caveats,
            ttl_seconds=ttl_seconds,
        )

        binding = InstrumentCapabilityBinding(
            binding_id=_generate_id(),
            run_id=run_id,
            instrument_id=instrument_id,
            parent_grant_id=parent_grant_id,
            bound_grant_id=child_grant.grant_id,
            status="active",
            caveats=tuple(add_caveats),
            created_at=_now_iso(),
            metadata=metadata or {},
        )
        self._bindings[binding.binding_id] = binding
        return binding

    # ------------------------------------------------------------------
    # Lookup and enforcement
    # ------------------------------------------------------------------

    def get_binding(self, binding_id: str) -> InstrumentCapabilityBinding:
        """
        Retrieve a binding by ID.

        Raises BindingNotFoundError if not found.
        """
        binding = self._bindings.get(binding_id)
        if binding is None:
            raise BindingNotFoundError(binding_id)
        return binding

    def get_active_binding_for_run(self, run_id: str) -> InstrumentCapabilityBinding:
        """
        Return the active binding for the given run ID.

        Raises AmbientAuthorityDeniedError if no active binding exists.
        """
        for binding in self._bindings.values():
            if binding.run_id == run_id and binding.status == "active":
                # Double-check that the bound grant is still active in the wallet
                grant = self._wallet.get(binding.bound_grant_id)
                if grant is None or grant.status != "active":
                    # Mark as expired
                    self._mark_expired(binding)
                    continue
                return binding
        raise AmbientAuthorityDeniedError(run_id)

    def require_active_binding(self, run_id: str) -> InstrumentCapabilityBinding:
        """
        Alias for get_active_binding_for_run, for readability.
        """
        return self.get_active_binding_for_run(run_id)

    def _mark_expired(self, binding: InstrumentCapabilityBinding) -> None:
        """Update the binding status to expired."""
        object.__setattr__(binding, "status", "expired")

    # ------------------------------------------------------------------
    # Revocation
    # ------------------------------------------------------------------

    def revoke_binding(self, binding_id: str) -> InstrumentCapabilityBinding:
        """
        Revoke a binding, which also revokes the underlying bound grant.

        Returns the updated binding with status 'revoked'.

        Raises BindingNotFoundError if the binding does not exist.
        Raises BindingNotActiveError if the binding is already revoked/expired.
        """
        binding = self.get_binding(binding_id)
        if binding.status != "active":
            raise BindingNotActiveError(binding_id, binding.status)

        # Revoke the bound grant in the wallet
        self._wallet.revoke(binding.bound_grant_id, reason="binding_revoked")

        # Update the binding status
        revoked_binding = InstrumentCapabilityBinding(
            binding_id=binding.binding_id,
            run_id=binding.run_id,
            instrument_id=binding.instrument_id,
            parent_grant_id=binding.parent_grant_id,
            bound_grant_id=binding.bound_grant_id,
            status="revoked",
            caveats=binding.caveats,
            created_at=binding.created_at,
            metadata=binding.metadata,
        )
        self._bindings[binding_id] = revoked_binding
        return revoked_binding

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def list_bindings(self, *, run_id: Optional[str] = None, status: Optional[str] = None) -> List[InstrumentCapabilityBinding]:
        """List all bindings, optionally filtered by run_id and/or status."""
        results = list(self._bindings.values())
        if run_id is not None:
            results = [b for b in results if b.run_id == run_id]
        if status is not None:
            results = [b for b in results if b.status == status]
        return sorted(results, key=lambda b: b.created_at)

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def binding_to_dict(self, binding: InstrumentCapabilityBinding) -> Dict[str, Any]:
        """Serialize a binding to a JSON-compatible dict."""
        return {
            "binding_id": binding.binding_id,
            "run_id": binding.run_id,
            "instrument_id": binding.instrument_id,
            "parent_grant_id": binding.parent_grant_id,
            "bound_grant_id": binding.bound_grant_id,
            "status": binding.status,
            "caveats": list(binding.caveats),
            "created_at": binding.created_at,
            "metadata": binding.metadata,
        }

    def binding_from_dict(self, data: Dict[str, Any]) -> InstrumentCapabilityBinding:
        """Deserialize a binding from a dict."""
        return InstrumentCapabilityBinding(
            binding_id=data["binding_id"],
            run_id=data["run_id"],
            instrument_id=data["instrument_id"],
            parent_grant_id=data["parent_grant_id"],
            bound_grant_id=data["bound_grant_id"],
            status=data["status"],
            caveats=tuple(data.get("caveats", [])),
            created_at=data.get("created_at", ""),
            metadata=data.get("metadata", {}),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying wallet (if desired)."""
        self._wallet.close()
