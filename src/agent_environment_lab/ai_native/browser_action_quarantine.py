"""
Browser action quarantine: model browser-like actions as untrusted old-world
affordances with strict quarantine, proof, and no ambient session authority.

Each browser action requires an explicit capability grant and an optional
verifier attestation as proof of authorization. No session state is retained
between actions; every operation stands alone under policy control.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestationStore,
    AttestationNotFoundError,
)
from agent_environment_lab.models import Action

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_BROWSER_ACTION_KINDS = frozenset(
    {"navigate", "click", "input", "screenshot", "evaluate"}
)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class BrowserActionRequest:
    """A request to perform a browser-like action under quarantine."""
    action_kind: str
    target_url: Optional[str] = None
    selector: Optional[str] = None
    input_value: Optional[str] = None
    grant_id: str = ""
    attestation_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BrowserActionRequest:
        """Deserialise from a dict."""
        return cls(
            action_kind=data.get("action_kind", ""),
            target_url=data.get("target_url"),
            selector=data.get("selector"),
            input_value=data.get("input_value"),
            grant_id=data.get("grant_id", ""),
            attestation_id=data.get("attestation_id"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class BrowserActionResult:
    """The result of a quarantined browser action."""
    success: bool
    action_kind: str
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    event_id: Optional[str] = None
    attestation_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BrowserActionResult:
        return cls(
            success=data.get("success", False),
            action_kind=data.get("action_kind", ""),
            data=data.get("data"),
            error=data.get("error"),
            event_id=data.get("event_id"),
            attestation_id=data.get("attestation_id"),
        )


# ---------------------------------------------------------------------------
# Default browser executor (simulated)
# ---------------------------------------------------------------------------


def _default_browser_executor(request: BrowserActionRequest) -> Dict[str, Any]:
    """Simulate browser action execution.

    In a real deployment this would dispatch to a headless browser
    or a sandboxed rendering engine. This implementation returns
    deterministic canned responses for testing and protocol verification.
    """
    if request.action_kind == "navigate":
        return {"status": "navigated", "url": request.target_url}
    elif request.action_kind == "click":
        return {"status": "clicked", "selector": request.selector}
    elif request.action_kind == "input":
        return {"status": "typed", "selector": request.selector, "value": request.input_value}
    elif request.action_kind == "screenshot":
        return {"status": "captured", "format": "png", "size_bytes": 1234}
    elif request.action_kind == "evaluate":
        return {"status": "evaluated", "result": "ok"}
    else:
        return {"status": "unknown_action"}


# ---------------------------------------------------------------------------
# BrowserActionQuarantine
# ---------------------------------------------------------------------------


class BrowserActionQuarantine:
    """Strict quarantine for browser-like actions.

    Enforces:
    - Capability wallet grant check before every action.
    - Optional verifier attestation proof.
    - Causal-ledger event recording.
    - No ambient session state.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        attestation_store: Optional[VerifierAttestationStore] = None,
        require_proof: bool = False,
        browser_executor: Optional[Callable[[BrowserActionRequest], Dict[str, Any]]] = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._attestation_store = attestation_store
        self._require_proof = require_proof
        self._browser_executor = browser_executor or _default_browser_executor

    @property
    def require_proof(self) -> bool:
        return self._require_proof

    def execute(self, request: BrowserActionRequest) -> BrowserActionResult:
        """Execute a browser action under full quarantine.

        Args:
            request: The browser action request.

        Returns:
            BrowserActionResult indicating success or failure.

        Raises:
            ValueError: If the action kind is unknown.
        """
        # Validate action kind
        if request.action_kind not in VALID_BROWSER_ACTION_KINDS:
            raise ValueError(f"Unknown browser action kind: {request.action_kind!r}")

        # 1. Capability grant check
        if not request.grant_id:
            return BrowserActionResult(
                success=False,
                action_kind=request.action_kind,
                error="Missing grant_id",
            )

        try:
            self._check_grant(request)
        except Exception as e:
            self._record_event(request, success=False, error=str(e))
            return BrowserActionResult(
                success=False,
                action_kind=request.action_kind,
                error=str(e),
            )

        # 2. Proof check (attestation verify)
        if self._require_proof:
            if not request.attestation_id:
                err_msg = "Proof required but no attestation_id provided"
                self._record_event(request, success=False, error=err_msg)
                return BrowserActionResult(
                    success=False,
                    action_kind=request.action_kind,
                    error=err_msg,
                )
            try:
                self._check_attestation(request)
            except Exception as e:
                self._record_event(request, success=False, error=str(e))
                return BrowserActionResult(
                    success=False,
                    action_kind=request.action_kind,
                    error=str(e),
                )

        # 3. Execute the browser action
        try:
            data = self._browser_executor(request)
        except Exception as e:
            self._record_event(request, success=False, error=str(e))
            return BrowserActionResult(
                success=False,
                action_kind=request.action_kind,
                error=f"Browser execution failed: {e}",
            )

        # 4. Record success event
        event_id = self._record_event(request, success=True, data=data)

        # 5. Optionally create execution attestation
        exec_attestation_id: Optional[str] = None
        if self._attestation_store is not None:
            exec_attestation_id = self._create_execution_attestation(request, data)

        return BrowserActionResult(
            success=True,
            action_kind=request.action_kind,
            data=data,
            event_id=event_id,
            attestation_id=exec_attestation_id,
        )

    # ------------------------------------------------------------------
    # Grant check
    # ------------------------------------------------------------------

    def _check_grant(self, request: BrowserActionRequest) -> None:
        """Verify that the wallet grant allows this browser action."""
        action = Action(
            kind=f"browser:{request.action_kind}",
            target_id=request.target_url or "",
            params={
                "selector": request.selector,
                "input_value": request.input_value,
                "attestation_id": request.attestation_id,
            },
        )

        decision = self._wallet.authorize_action(
            grant_id=request.grant_id,
            action=action,
            adapter_name="browser_action_quarantine",
        )

        if not decision.allowed:
            raise PermissionError(
                f"Wallet denied {action.kind}: {decision.reason}"
            )

    # ------------------------------------------------------------------
    # Attestation check
    # ------------------------------------------------------------------

    def _check_attestation(self, request: BrowserActionRequest) -> None:
        """Verify that the provided attestation is valid and passed."""
        if self._attestation_store is None:
            raise RuntimeError("Proof required but no attestation store configured")

        attestation = self._attestation_store.require(request.attestation_id)
        if not attestation.passed:
            raise PermissionError(
                f"Attestation {request.attestation_id} is not in passed state"
            )

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_event(
        self,
        request: BrowserActionRequest,
        success: bool,
        data: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Optional[str]:
        """Record a causal event for the quarantined action."""
        try:
            # Use a valid canonical object ref (ai://<kind>/<id> with valid kind)
            object_ref = f"ai://capability/browser_{request.action_kind}"
            authority_ref = f"ai://grant/{request.grant_id}" if request.grant_id else "ai://grant/none"
            event = self._ledger.append(
                event_type=f"browser.quarantine.{request.action_kind}",
                actor_id="browser_action_quarantine",
                intent_id="quarantine",
                object_ref=object_ref,
                authority_ref=authority_ref,
                evidence={
                    "action_kind": request.action_kind,
                    "target_url": request.target_url,
                    "metadata": request.metadata,
                },
                after_state={"result": data} if success else {"error": error},
                metadata={
                    "grant_id": request.grant_id,
                    "attestation_id": request.attestation_id,
                },
            )
            return event.event_id
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Execution attestation creation
    # ------------------------------------------------------------------

    def _create_execution_attestation(
        self,
        request: BrowserActionRequest,
        data: Dict[str, Any],
    ) -> Optional[str]:
        """Create a verifier attestation for the executed action.

        This serves as a proof that the action was performed under quarantine.
        """
        if self._attestation_store is None:
            return None

        from agent_environment_lab.ai_native.verifier_attestation import (
            create_attestation,
            compute_state_hash,
        )

        state = {
            "action_kind": request.action_kind,
            "target_url": request.target_url,
            "result": data,
        }
        state_hash = compute_state_hash(state)

        # Use a valid object ref, same style as the causal event.
        object_ref = f"ai://capability/browser_{request.action_kind}"
        attestation = create_attestation(
            verifier_id="browser_quarantine_executor",
            verifier_name="BrowserActionQuarantine",
            object_ref=object_ref,
            state_hash=state_hash,
            passed=True,
            evidence={"result": data, "request": request.to_dict()},
        )

        self._attestation_store.store(attestation)
        return attestation.attestation_id

    def __repr__(self) -> str:
        return (
            f"BrowserActionQuarantine(require_proof={self._require_proof}, "
            f"wallet={self._wallet!r}, ledger={self._ledger!r})"
        )
