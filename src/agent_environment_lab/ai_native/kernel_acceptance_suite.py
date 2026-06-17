"""
Kernel acceptance suite: end-to-verifier checks for core kernel contracts.

Runs lifecycle, invariant, transition, and event checks against the kernel
primitives (intent, capsule, capability, contract, proof, etc.).  Requires
explicit authority / capability inputs where side‑effects occur.  All
results are structured for later inspection, replay, or verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

from .daemon import AIDaemon
from .causal_ledger import CausalLedger, CausalEvent
from .substrate_object_lifecycle import (
    LifecycleState,
    ObjectLifecycleManager,
    WalletAuthorityChecker,
    AuthorityDeniedError,
    InvalidTransitionError,
)
from .substrate_invariant_engine import InvariantEngine
from .contract import ContractStore, VALID_STATES, TRANSITIONS
from .object_ref import make_object_ref, parse_object_ref


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class AcceptanceCheck:
    """Single acceptance check result."""
    name: str
    passed: bool
    message: str = ""


@dataclass
class AcceptanceReport:
    """Aggregated acceptance results."""
    checks: List[AcceptanceCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checks": [asdict(c) for c in self.checks],
            "passed": self.passed,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AcceptanceReport:
        checks = [AcceptanceCheck(**c) for c in data.get("checks", [])]
        return cls(checks=checks)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ACTOR_REF = "ai://principal/test-actor"
INTENT_ID = "test-intent-acceptance"
CAPSULE_ID = "test-capsule-acceptance"
CONTRACT_ID = "test-contract-acceptance"
PROOF_ID = "test-proof-acceptance"


def _valid_intent_dict() -> Dict[str, Any]:
    return {
        "intent_id": INTENT_ID,
        "owner": ACTOR_REF,
        "goal": "acceptance test",
        "state": LifecycleState.CREATED.value,
        "priority": 1,
        "constraints": [],
        "capsule_refs": [],
    }


def _valid_capsule_dict() -> Dict[str, Any]:
    return {
        "capsule_id": CAPSULE_ID,
        "owner": ACTOR_REF,
        "artifacts": {},
        "provenance": [],
        "constraints": [],
        "export_policy": {},
    }


def _valid_capability_dict() -> Dict[str, Any]:
    return {
        "capability_id": "test-cap-acceptance",
        "issuer": ACTOR_REF,
        "holder": ACTOR_REF,
        "target": "ai://capsule/test-capsule",
        "action": "read",
        "caveats": [],
        "revoked": False,
    }


def _valid_proof_dict() -> Dict[str, Any]:
    return {
        "proof_id": PROOF_ID,
        "claim": "acceptance claim",
        "evidence": {},
        "verifier": "acceptance-verifier",
        "confidence": 0.95,
        "timestamp": "2025-01-01T00:00:00Z",
    }


def _valid_contract_dict() -> Dict[str, Any]:
    return {
        "contract_id": CONTRACT_ID,
        "requester": ACTOR_REF,
        "provider": ACTOR_REF,
        "task": "acceptance task",
        "price": {},
        "deadline": "",
        "state": "draft",
        "proofs": [],
        "verifier_refs": [],
    }


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------

class KernelAcceptanceSuite:
    """Run acceptance checks against the kernel and produce a report."""

    def __init__(self, daemon: AIDaemon) -> None:
        self._daemon = daemon
        self._invariants = InvariantEngine()
        self._lifecycle = ObjectLifecycleManager(
            ledger=daemon.ledger,
            authority_checker=WalletAuthorityChecker(daemon.wallet),
        )

    @property
    def daemon(self) -> AIDaemon:
        return self._daemon

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_intents(self) -> List[AcceptanceCheck]:
        checks: List[AcceptanceCheck] = []
        data = _valid_intent_dict()
        ref = make_object_ref("intent", INTENT_ID)

        # 1. Schema + invariants
        violations = self._invariants.check_object("intent", data)
        checks.append(AcceptanceCheck(
            name="intent_invariants",
            passed=len(violations) == 0,
            message=f"Violations: {len(violations)}" if violations else "all invariants passed",
        ))

        # 2. Allowed lifecycle transitions with proper authority
        # grant authority for all lifecycle actions on this object
        for state in LifecycleState:
            if state == LifecycleState.CREATED:
                continue
            self._daemon.wallet.issue_for_intent(
                intent_id="",
                subject=ACTOR_REF,
                adapter="*",
                allowed_actions=(state.value,),
                metadata={},
            )
        try:
            # create -> active
            ev = self._lifecycle.transition(
                object_ref=ref,
                from_state=LifecycleState.CREATED,
                to_state=LifecycleState.ACTIVE,
                actor_ref=ACTOR_REF,
                authority_ref=make_object_ref("capability", "any"),
            )
            checks.append(AcceptanceCheck(
                "intent_lifecycle_allowed", True,
                "created -> active succeeded",
            ))
            # active -> suspended
            self._lifecycle.transition(
                object_ref=ref,
                from_state=LifecycleState.ACTIVE,
                to_state=LifecycleState.SUSPENDED,
                actor_ref=ACTOR_REF,
                authority_ref=make_object_ref("capability", "any"),
            )
            checks.append(AcceptanceCheck(
                "intent_lifecycle_suspend", True, "active -> suspended succeeded",
            ))
            # suspended -> active (resume)
            self._lifecycle.transition(
                object_ref=ref,
                from_state=LifecycleState.SUSPENDED,
                to_state=LifecycleState.ACTIVE,
                actor_ref=ACTOR_REF,
                authority_ref=make_object_ref("capability", "any"),
            )
            checks.append(AcceptanceCheck(
                "intent_lifecycle_resume", True, "suspended -> active succeeded",
            ))
        except Exception as e:
            checks.append(AcceptanceCheck(
                "intent_lifecycle_allowed", False, f"unexpected error: {e}",
            ))

        # 3. Unauthorized transition should fail
        # revoke all grants for this actor
        for grant in self._daemon.wallet.list():
            if grant.subject == ACTOR_REF:
                self._daemon.wallet.revoke(grant.grant_id)
        try:
            self._lifecycle.transition(
                object_ref=ref,
                from_state=LifecycleState.ACTIVE,
                to_state=LifecycleState.COMPLETED,
                actor_ref=ACTOR_REF,
                authority_ref=make_object_ref("capability", "any"),
            )
            checks.append(AcceptanceCheck(
                "intent_auth_rejected", False,
                "should have raised AuthorityDeniedError",
            ))
        except AuthorityDeniedError:
            checks.append(AcceptanceCheck(
                "intent_auth_rejected", True,
                "authority correctly denied",
            ))
        except Exception as e:
            checks.append(AcceptanceCheck(
                "intent_auth_rejected", False, f"wrong exception: {e}",
            ))

        # 4. Invalid transition
        try:
            self._lifecycle.transition(
                object_ref=ref,
                from_state=LifecycleState.ACTIVE,
                to_state=LifecycleState.CREATED,
                actor_ref=ACTOR_REF,
                authority_ref=make_object_ref("capability", "any"),
            )
            checks.append(AcceptanceCheck(
                "intent_invalid_transition", False,
                "should have raised InvalidTransitionError",
            ))
        except InvalidTransitionError:
            checks.append(AcceptanceCheck(
                "intent_invalid_transition", True,
                "invalid transition correctly rejected",
            ))
        except Exception as e:
            checks.append(AcceptanceCheck(
                "intent_invalid_transition", False, f"wrong exception: {e}",
            ))

        # 5. Ledger events for successful transitions
        events = self._daemon.ledger.events_for_object(ref)
        checks.append(AcceptanceCheck(
            "intent_ledger_events",
            len(events) >= 3,  # created->active, active->suspended, suspended->active
            f"found {len(events)} events for intent object",
        ))
        return checks

    def _check_capsules(self) -> List[AcceptanceCheck]:
        checks = []
        data = _valid_capsule_dict()
        ref = make_object_ref("capsule", CAPSULE_ID)

        # invariants
        violations = self._invariants.check_object("capsule", data)
        checks.append(AcceptanceCheck(
            "capsule_invariants",
            len(violations) == 0,
            f"Violations: {len(violations)}" if violations else "all passed",
        ))

        # lifecycle with authority
        for state in LifecycleState:
            if state == LifecycleState.CREATED:
                continue
            self._daemon.wallet.issue_for_intent(
                intent_id="",
                subject=ACTOR_REF,
                adapter="*",
                allowed_actions=(state.value,),
                metadata={},
            )
        try:
            self._lifecycle.transition(
                object_ref=ref, from_state=LifecycleState.CREATED, to_state=LifecycleState.ACTIVE,
                actor_ref=ACTOR_REF, authority_ref=make_object_ref("capability", "any"),
            )
            self._lifecycle.transition(
                object_ref=ref, from_state=LifecycleState.ACTIVE, to_state=LifecycleState.ARCHIVED,
                actor_ref=ACTOR_REF, authority_ref=make_object_ref("capability", "any"),
            )
            checks.append(AcceptanceCheck("capsule_lifecycle", True, "allowed transitions passed"))
        except Exception as e:
            checks.append(AcceptanceCheck("capsule_lifecycle", False, f"error: {e}"))

        # denials
        for grant in self._daemon.wallet.list():
            if grant.subject == ACTOR_REF:
                self._daemon.wallet.revoke(grant.grant_id)
        try:
            self._lifecycle.transition(
                object_ref=ref, from_state=LifecycleState.ARCHIVED, to_state=LifecycleState.ACTIVE,
                actor_ref=ACTOR_REF, authority_ref=make_object_ref("capability", "any"),
            )
            checks.append(AcceptanceCheck("capsule_auth_rejected", False, "should have been denied"))
        except (AuthorityDeniedError, InvalidTransitionError):
            checks.append(AcceptanceCheck("capsule_auth_rejected", True, "denied as expected"))

        # ledger events
        events = self._daemon.ledger.events_for_object(ref)
        checks.append(AcceptanceCheck(
            "capsule_ledger", len(events) >= 2, f"{len(events)} events recorded",
        ))
        return checks

    def _check_contracts(self) -> List[AcceptanceCheck]:
        checks = []
        data = _valid_contract_dict()
        ref = make_object_ref("contract", CONTRACT_ID)

        # invariants
        violations = self._invariants.check_object("contract", data)
        checks.append(AcceptanceCheck(
            "contract_invariants",
            len(violations) == 0,
            f"Violations: {len(violations)}" if violations else "all passed",
        ))

        # state machine using ContractStore
        store: ContractStore = self._daemon.contracts
        # create draft
        c = store.create_draft(
            requester_id=ACTOR_REF,
            provider_id=ACTOR_REF,
            task="acceptance task",
            price=0,
            contract_id=CONTRACT_ID,
        )
        assert c.state == "draft"
        checks.append(AcceptanceCheck("contract_draft_created", True, "draft created"))

        # valid flow
        c = store.offer(c.contract_id)
        checks.append(AcceptanceCheck("contract_offer", c.state == "offered", f"state={c.state}"))
        c = store.accept(c.contract_id)
        checks.append(AcceptanceCheck("contract_accept", c.state == "accepted", f"state={c.state}"))
        c = store.start(c.contract_id)
        checks.append(AcceptanceCheck("contract_start", c.state == "running", f"state={c.state}"))
        c = store.submit_proof(c.contract_id, {"data": "proof"}, passed=True)
        checks.append(AcceptanceCheck("contract_proof", c.state == "proof_submitted", f"state={c.state}"))
        c = store.mark_verified(c.contract_id)
        checks.append(AcceptanceCheck("contract_verified", c.state == "verified", f"state={c.state}"))
        c = store.settle(c.contract_id)
        checks.append(AcceptanceCheck("contract_settled", c.state == "settled", f"state={c.state}"))

        # invalid transitions
        try:
            store.reject(c.contract_id)
            checks.append(AcceptanceCheck("contract_reject_terminated", False, "should have raised"))
        except ValueError:
            checks.append(AcceptanceCheck("contract_reject_terminated", True, "rejected invalid transition"))

        # recreate and test failure path
        c2 = store.create_draft(
            requester_id=ACTOR_REF, provider_id=ACTOR_REF,
            task="fail task", contract_id="fail-contract",
        )
        c2 = store.offer(c2.contract_id)
        c2 = store.fail(c2.contract_id)
        checks.append(AcceptanceCheck("contract_fail", c2.state == "failed", f"state={c2.state}"))

        # events
        events = store.events(CONTRACT_ID)
        checks.append(AcceptanceCheck(
            "contract_events", len(events) >= 7,  # created, offered, accepted, start, proof, verified, settled
            f"{len(events)} events",
        ))

        return checks

    def _check_proofs(self) -> List[AcceptanceCheck]:
        checks = []
        data = _valid_proof_dict()

        # invariants
        violations = self._invariants.check_object("proof", data)
        checks.append(AcceptanceCheck(
            "proof_invariants",
            len(violations) == 0,
            f"Violations: {len(violations)}" if violations else "all passed",
        ))

        # confidence range edge cases
        data_low = dict(data, confidence=0.0)
        v_low = self._invariants.check_object("proof", data_low)
        checks.append(AcceptanceCheck(
            "proof_confidence_zero", len(v_low) == 0,
            f"violations for 0.0: {len(v_low)}",
        ))

        data_high = dict(data, confidence=1.0)
        v_high = self._invariants.check_object("proof", data_high)
        checks.append(AcceptanceCheck(
            "proof_confidence_one", len(v_high) == 0,
            f"violations for 1.0: {len(v_high)}",
        ))

        data_bad = dict(data, confidence=1.5)
        v_bad = self._invariants.check_object("proof", data_bad)
        checks.append(AcceptanceCheck(
            "proof_confidence_out_of_range", any(v.field == "confidence" for v in v_bad),
            "correctly rejected out-of-range confidence",
        ))

        # proof with missing required fields
        incomplete = {"proof_id": "incomplete", "claim": "test"}
        violations2 = self._invariants.check_object("proof", incomplete)
        checks.append(AcceptanceCheck(
            "proof_schema_required", len(violations2) > 0,
            f"detected {len(violations2)} missing fields",
        ))

        return checks

    def _check_capabilities(self) -> List[AcceptanceCheck]:
        checks = []
        data = _valid_capability_dict()

        violations = self._invariants.check_object("capability", data)
        checks.append(AcceptanceCheck(
            "capability_invariants",
            len(violations) == 0,
            f"Violations: {len(violations)}" if violations else "all passed",
        ))

        # Check that issuing a real grant works and authority check responds
        wallet = self._daemon.wallet
        grant = wallet.issue_for_intent(
            intent_id="", subject=ACTOR_REF, adapter="*", allowed_actions=("activate",),
        )
        checks.append(AcceptanceCheck(
            "capability_issue", grant is not None, "grant issued",
        ))

        # via WalletAuthorityChecker
        checker = WalletAuthorityChecker(wallet)
        # should allow
        ok = checker(ACTOR_REF, "activate", make_object_ref("capsule", "some-object"))
        checks.append(AcceptanceCheck("capability_authorized", ok, "authorized action allowed"))
        # should deny unknown action
        not_ok = checker(ACTOR_REF, "delete", make_object_ref("capsule", "some-object"))
        checks.append(AcceptanceCheck("capability_denied", not not_ok, "unauthorized action denied"))

        return checks

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def run_all(self) -> AcceptanceReport:
        """Run all acceptance checks and return a report."""
        checks: List[AcceptanceCheck] = []
        checks.extend(self._check_intents())
        checks.extend(self._check_capsules())
        checks.extend(self._check_contracts())
        checks.extend(self._check_proofs())
        checks.extend(self._check_capabilities())
        return AcceptanceReport(checks=checks)

    def close(self) -> None:
        """Cleanup resources (close daemon)."""
        self._daemon.stop()
