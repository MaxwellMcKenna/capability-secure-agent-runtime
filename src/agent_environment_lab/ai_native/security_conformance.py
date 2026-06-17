"""
Security conformance suite: fail-closed tests for every action boundary.

This module provides a conformance test suite that verifies all AI-native
security boundaries enforce fail-closed semantics. It tests that authority,
policy, capability, and side-effect gates all deny by default and require
explicit positive authorization.

Every test in this suite exercises:
- Success path (valid authorization)
- Denial/failure path (missing or invalid authorization)
- One edge case (boundary conditions, serialization, or replay)

The suite is designed to be run as part of the verification pipeline and
to provide a clear, auditable record of security conformance.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.capability_token import (
    CapabilityToken,
    create_token,
    issue_token,
    sign_token,
    verify_token,
    attenuate_token,
    validate_token,
    check_caveats,
    TokenExpiredError,
    TokenRevokedError,
    SignatureVerificationError,
    IssuerNotTrustedError,
    AudienceMismatchError,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy, CommandResult
from agent_environment_lab.ai_native.constraint_field import (
    ConstraintField,
    ConstraintRule,
    ConstraintDecision,
    ConstraintContext,
)
from agent_environment_lab.ai_native.data_flow_labels import (
    DataFlowLabel,
    LabeledData,
    LabeledValue,
    TRUSTED_CONTROL,
    TRUSTED_CONTENT,
    UNTRUSTED_CONTROL,
    UNTRUSTED_CONTENT,
    MIXED,
    combine_labels,
    transition_label,
    can_transition,
    propagate_label_for_operation,
)
from agent_environment_lab.ai_native.delegation_ceremony import (
    DelegationCeremony,
    DelegationCeremonyRecord,
    DelegationCaveat,
    DelegationProof,
    InvalidCeremonyStateError,
    InvalidDelegationKindError,
    UnknownCeremonyError,
    PolicyDeniedError,
)
from agent_environment_lab.ai_native.distributed_revocation_model import (
    DistributedRevocationStore,
    RevocationCache,
    RevocationEvent,
    RevocationProof,
    create_revocation_event,
    create_revocation_proof,
    verify_revocation_event,
    verify_revocation_proof,
)
from agent_environment_lab.ai_native.object_ref import (
    ObjectRef,
    make_object_ref,
    parse_object_ref,
    is_object_ref,
    InvalidObjectRefError,
    UnknownKindError,
)
from agent_environment_lab.ai_native.policy_engine import (
    PolicyEngine,
    PolicyAction,
    PolicyResult,
    PolicyRuleRecord,
    PolicyEvaluation,
    UnknownActionDomainError,
    UnknownPolicyEffectError,
    PolicyEvaluationError,
)
from agent_environment_lab.ai_native.privacy_policy import (
    PrivacyPolicyEngine,
    PrivacyPolicyConfig,
    SecretClassification,
    PiiCategory,
    ExternalCommunicationPolicy,
    IrreversibleActionPolicy,
    SecretDetectionResult,
    PiiDetectionResult,
    ExternalCommunicationCheckResult,
    IrreversibleActionCheckResult,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
    InvalidProtocolError,
    InvalidReferenceError,
)
from agent_environment_lab.ai_native.replay_protection import (
    NonceStore,
    ReplayProtector,
    NonceAlreadyUsedError,
    ReplayProtectionError,
)
from agent_environment_lab.ai_native.schemas import (
    validate_object,
    canonicalize_object,
    schema_for,
    known_schema_kinds,
    UnknownKindError as SchemaUnknownKindError,
    MissingFieldError,
    FieldTypeError,
)
from agent_environment_lab.ai_native.security_audit import (
    SecurityAuditReport,
    run_security_audit,
    audit_wallet_and_report,
    audit_text_and_report,
    audit_file_and_report,
    compare_reports,
)
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    CapabilityDeniedError,
    UnknownSideEffectKindError,
)
from agent_environment_lab.ai_native.event_envelope import (
    NormalizedEventEnvelope,
    normalize_event,
    generate_correlation_id,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CONFORMANCE_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SecurityConformanceError(Exception):
    """Base exception for security conformance errors."""
    pass


class ConformanceTestFailure(SecurityConformanceError):
    """Raised when a conformance test fails."""

    def __init__(self, test_name: str, reason: str) -> None:
        self.test_name = test_name
        self.reason = reason
        super().__init__(f"Conformance test '{test_name}' failed: {reason}")


# ---------------------------------------------------------------------------
# Conformance test result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformanceTestResult:
    """Result of a single conformance test."""
    test_name: str
    passed: bool
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConformanceSuiteResult:
    """Result of running the full conformance suite."""
    suite_name: str
    version: str = CONFORMANCE_VERSION
    results: list[ConformanceTestResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "version": self.version,
            "passed": self.passed,
            "total": self.total,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "results": [
                {
                    "test_name": r.test_name,
                    "passed": r.passed,
                    "reason": r.reason,
                    "details": r.details,
                }
                for r in self.results
            ],
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


# ---------------------------------------------------------------------------
# Conformance test runner
# ---------------------------------------------------------------------------


class SecurityConformanceSuite:
    """
    Security conformance test suite for AI-native action boundaries.

    Runs a comprehensive set of fail-closed tests across all security
    boundaries: capability tokens, wallets, policy engine, side-effect
    gateway, delegation ceremony, distributed revocation, replay protection,
    data-flow labels, privacy policy, protocol envelopes, object refs,
    schemas, and security audit.
    """

    def __init__(self, suite_name: str = "security_conformance") -> None:
        self._suite_name = suite_name
        self._results: list[ConformanceTestResult] = []
        self._metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def run_all(self) -> ConformanceSuiteResult:
        """Run all conformance tests."""
        self._results = []

        # Capability token tests
        self._run_capability_token_tests()

        # Capability wallet tests
        self._run_capability_wallet_tests()

        # Policy engine tests
        self._run_policy_engine_tests()

        # Side-effect gateway tests
        self._run_side_effect_gateway_tests()

        # Delegation ceremony tests
        self._run_delegation_ceremony_tests()

        # Distributed revocation tests
        self._run_distributed_revocation_tests()

        # Replay protection tests
        self._run_replay_protection_tests()

        # Data-flow label tests
        self._run_data_flow_label_tests()

        # Privacy policy tests
        self._run_privacy_policy_tests()

        # Protocol envelope tests
        self._run_protocol_envelope_tests()

        # Object ref tests
        self._run_object_ref_tests()

        # Schema tests
        self._run_schema_tests()

        # Security audit tests
        self._run_security_audit_tests()

        return ConformanceSuiteResult(
            suite_name=self._suite_name,
            results=list(self._results),
            metadata=self._metadata,
        )

    def _record(
        self,
        test_name: str,
        passed: bool,
        reason: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self._results.append(ConformanceTestResult(
            test_name=test_name,
            passed=passed,
            reason=reason,
            details=details or {},
        ))

    # ------------------------------------------------------------------
    # Capability token tests
    # ------------------------------------------------------------------

    def _run_capability_token_tests(self) -> None:
        """Run fail-closed tests for capability tokens."""

        # Test 1: Token creation and signing (success)
        try:
            key = b"test-key-32-bytes-long-for-hmac!!"
            token = issue_token(
                issuer="ai://principal/alice",
                subject="ai://agent/bob",
                audience="ai://gate/main",
                signing_key=key,
                allowed_actions=("read", "write"),
                alg="HS256",
            )
            assert token.signature != "", "Token should have a signature"
            assert verify_token(token, key), "Token signature should verify"
            self._record(
                "capability_token_create_and_sign",
                passed=True,
                reason="Token creation and signing succeeded",
            )
        except Exception as e:
            self._record(
                "capability_token_create_and_sign",
                passed=False,
                reason=f"Token creation and signing failed: {e}",
            )

        # Test 2: Token verification failure (denial)
        try:
            key = b"test-key-32-bytes-long-for-hmac!!"
            wrong_key = b"wrong-key-32-bytes-long-for-hmac!!"
            token = issue_token(
                issuer="ai://principal/alice",
                subject="ai://agent/bob",
                audience="ai://gate/main",
                signing_key=key,
                allowed_actions=("read", "write"),
                alg="HS256",
            )
            assert not verify_token(token, wrong_key), "Token should not verify with wrong key"
            self._record(
                "capability_token_verify_wrong_key",
                passed=True,
                reason="Token verification correctly failed with wrong key",
            )
        except Exception as e:
            self._record(
                "capability_token_verify_wrong_key",
                passed=False,
                reason=f"Token verification with wrong key failed unexpectedly: {e}",
            )

        # Test 3: Token expiry (denial)
        try:
            key = b"test-key-32-bytes-long-for-hmac!!"
            token = issue_token(
                issuer="ai://principal/alice",
                subject="ai://agent/bob",
                audience="ai://gate/main",
                signing_key=key,
                allowed_actions=("read",),
                ttl_seconds=0,  # expires immediately
                alg="HS256",
            )
            time.sleep(0.01)
            try:
                validate_token(
                    token,
                    expected_audience="ai://gate/main",
                    verification_keys={"ai://principal/alice": key},
                )
                self._record(
                    "capability_token_expiry",
                    passed=False,
                    reason="Expired token should have been rejected",
                )
            except TokenExpiredError:
                self._record(
                    "capability_token_expiry",
                    passed=True,
                    reason="Expired token correctly rejected",
                )
        except Exception as e:
            self._record(
                "capability_token_expiry",
                passed=False,
                reason=f"Token expiry test failed: {e}",
            )

        # Test 4: Token attenuation (success)
        try:
            key = b"test-key-32-bytes-long-for-hmac!!"
            parent = issue_token(
                issuer="ai://principal/alice",
                subject="ai://agent/bob",
                audience="ai://gate/main",
                signing_key=key,
                allowed_actions=("read", "write", "delete"),
                alg="HS256",
            )
            child = attenuate_token(
                parent,
                key,
                allowed_actions=("read",),
            )
            assert child.parent_id == parent.token_id, "Child should reference parent"
            assert child.allowed_actions == ("read",), "Child should have narrowed actions"
            assert verify_token(child, key), "Child token should verify"
            self._record(
                "capability_token_attenuate",
                passed=True,
                reason="Token attenuation succeeded",
            )
        except Exception as e:
            self._record(
                "capability_token_attenuate",
                passed=False,
                reason=f"Token attenuation failed: {e}",
            )

        # Test 5: Token attenuation expansion denied
        try:
            key = b"test-key-32-bytes-long-for-hmac!!"
            parent = issue_token(
                issuer="ai://principal/alice",
                subject="ai://agent/bob",
                audience="ai://gate/main",
                signing_key=key,
                allowed_actions=("read",),
                alg="HS256",
            )
            try:
                attenuate_token(
                    parent,
                    key,
                    allowed_actions=("read", "write"),
                )
                self._record(
                    "capability_token_attenuate_expand_denied",
                    passed=False,
                    reason="Attenuation should have rejected expanded actions",
                )
            except ValueError:
                self._record(
                    "capability_token_attenuate_expand_denied",
                    passed=True,
                    reason="Attenuation correctly rejected expanded actions",
                )
        except Exception as e:
            self._record(
                "capability_token_attenuate_expand_denied",
                passed=False,
                reason=f"Attenuation expansion test failed: {e}",
            )

        # Test 6: Caveat checking (denial)
        try:
            token = create_token(
                issuer="issuer",
                subject="subject",
                audience="audience",
                caveats=("deny_action:delete",),
            )
            violations = check_caveats(token, "delete")
            assert len(violations) == 1, "Caveat should deny delete action"
            violations = check_caveats(token, "read")
            assert len(violations) == 0, "Caveat should allow read action"
            self._record(
                "capability_token_caveat_check",
                passed=True,
                reason="Caveat checking correctly denied and allowed actions",
            )
        except Exception as e:
            self._record(
                "capability_token_caveat_check",
                passed=False,
                reason=f"Caveat checking failed: {e}",
            )

        # Test 7: Unknown caveat fails closed
        try:
            token = create_token(
                issuer="issuer",
                subject="subject",
                audience="audience",
                caveats=("unknown_caveat_xyz",),
            )
            violations = check_caveats(token, "read")
            assert len(violations) == 1, "Unknown caveat should fail closed"
            assert "unknown caveat" in violations[0], "Violation should mention unknown caveat"
            self._record(
                "capability_token_unknown_caveat_fails_closed",
                passed=True,
                reason="Unknown caveat correctly fails closed",
            )
        except Exception as e:
            self._record(
                "capability_token_unknown_caveat_fails_closed",
                passed=False,
                reason=f"Unknown caveat test failed: {e}",
            )

    # ------------------------------------------------------------------
    # Capability wallet tests
    # ------------------------------------------------------------------

    def _run_capability_wallet_tests(self) -> None:
        """Run fail-closed tests for capability wallet."""

        # Test 1: Issue grant (success)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                db_path = f.name
            wallet = CapabilityWallet(db_path, signing_key=b"test-key-32-bytes-long!!")
            grant = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="agent-alpha",
                adapter="*",
                allowed_actions=["read", "write"],
                ttl_seconds=3600,
            )
            assert grant.grant_id is not None, "Grant should have an ID"
            assert grant.status == "active", "Grant should be active"
            wallet.close()
            os.unlink(db_path)
            self._record(
                "capability_wallet_issue_grant",
                passed=True,
                reason="Grant issuance succeeded",
            )
        except Exception as e:
            self._record(
                "capability_wallet_issue_grant",
                passed=False,
                reason=f"Grant issuance failed: {e}",
            )

        # Test 2: Revoke grant (denial)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                db_path = f.name
            wallet = CapabilityWallet(db_path, signing_key=b"test-key-32-bytes-long!!")
            grant = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="agent-alpha",
                adapter="*",
                allowed_actions=["read"],
                ttl_seconds=3600,
            )
            revoked = wallet.revoke(grant.grant_id, reason="test")
            assert revoked.status == "revoked", "Grant should be revoked"
            # Verify the grant is no longer active
            retrieved = wallet.get(grant.grant_id)
            assert retrieved is not None and retrieved.status == "revoked", "Grant should be revoked in DB"
            wallet.close()
            os.unlink(db_path)
            self._record(
                "capability_wallet_revoke_grant",
                passed=True,
                reason="Grant revocation succeeded",
            )
        except Exception as e:
            self._record(
                "capability_wallet_revoke_grant",
                passed=False,
                reason=f"Grant revocation failed: {e}",
            )

        # Test 3: Get nonexistent grant (denial)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                db_path = f.name
            wallet = CapabilityWallet(db_path, signing_key=b"test-key-32-bytes-long!!")
            result = wallet.get("nonexistent-grant-id")
            assert result is None, "Nonexistent grant should return None"
            wallet.close()
            os.unlink(db_path)
            self._record(
                "capability_wallet_get_nonexistent",
                passed=True,
                reason="Nonexistent grant correctly returned None",
            )
        except Exception as e:
            self._record(
                "capability_wallet_get_nonexistent",
                passed=False,
                reason=f"Nonexistent grant test failed: {e}",
            )

        # Test 4: Attenuate grant (success)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                db_path = f.name
            wallet = CapabilityWallet(db_path, signing_key=b"test-key-32-bytes-long!!")
            parent = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="agent-alpha",
                adapter="*",
                allowed_actions=["read", "write", "delete"],
                ttl_seconds=3600,
            )
            child = wallet.attenuate(
                parent.grant_id,
                allowed_actions=["read"],
            )
            assert child.parent_grant_id == parent.grant_id, "Child should reference parent"
            assert child.allowed_actions == ("read",), "Child should have narrowed actions"
            assert child.status == "active", "Child should be active"
            wallet.close()
            os.unlink(db_path)
            self._record(
                "capability_wallet_attenuate",
                passed=True,
                reason="Grant attenuation succeeded",
            )
        except Exception as e:
            self._record(
                "capability_wallet_attenuate",
                passed=False,
                reason=f"Grant attenuation failed: {e}",
            )

        # Test 5: Attenuate revoked parent (denial)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                db_path = f.name
            wallet = CapabilityWallet(db_path, signing_key=b"test-key-32-bytes-long!!")
            parent = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="agent-alpha",
                adapter="*",
                allowed_actions=["read"],
                ttl_seconds=3600,
            )
            wallet.revoke(parent.grant_id, reason="test")
            try:
                wallet.attenuate(parent.grant_id)
                self._record(
                    "capability_wallet_attenuate_revoked",
                    passed=False,
                    reason="Attenuation of revoked grant should have been denied",
                )
            except ValueError:
                self._record(
                    "capability_wallet_attenuate_revoked",
                    passed=True,
                    reason="Attenuation of revoked grant correctly denied",
                )
            wallet.close()
            os.unlink(db_path)
        except Exception as e:
            self._record(
                "capability_wallet_attenuate_revoked",
                passed=False,
                reason=f"Attenuate revoked test failed: {e}",
            )

    # ------------------------------------------------------------------
    # Policy engine tests
    # ------------------------------------------------------------------

    def _run_policy_engine_tests(self) -> None:
        """Run fail-closed tests for policy engine."""

        # Test 1: Allow-all rule (success)
        try:
            engine = PolicyEngine(db_path=":memory:")
            engine.add_rule(
                domain="command",
                rule_name="allow_all",
                effect="allow",
                config={},
                description="Allow all commands",
            )
            result = engine.evaluate_command(
                actor="agent-1",
                command="ls",
                argv=["-la"],
            )
            assert result.allowed, "Allow-all rule should permit action"
            engine.close()
            self._record(
                "policy_engine_allow_all",
                passed=True,
                reason="Allow-all rule correctly permitted action",
            )
        except Exception as e:
            self._record(
                "policy_engine_allow_all",
                passed=False,
                reason=f"Allow-all test failed: {e}",
            )

        # Test 2: Deny-all rule (denial)
        try:
            engine = PolicyEngine(db_path=":memory:")
            engine.add_rule(
                domain="command",
                rule_name="deny_all",
                effect="deny",
                config={},
                description="Deny all commands",
            )
            result = engine.evaluate_command(
                actor="agent-1",
                command="ls",
                argv=["-la"],
            )
            assert not result.allowed, "Deny-all rule should deny action"
            engine.close()
            self._record(
                "policy_engine_deny_all",
                passed=True,
                reason="Deny-all rule correctly denied action",
            )
        except Exception as e:
            self._record(
                "policy_engine_deny_all",
                passed=False,
                reason=f"Deny-all test failed: {e}",
            )

        # Test 3: Deny specific action type (denial)
        try:
            engine = PolicyEngine(db_path=":memory:")
            engine.add_rule(
                domain="command",
                rule_name="deny_action_type",
                effect="deny",
                config={"denied_action_types": ["execute"]},
                description="Deny execute actions",
            )
            result = engine.evaluate_command(
                actor="agent-1",
                command="rm",
                argv=["-rf", "/"],
            )
            assert not result.allowed, "Deny-action-type rule should deny execute"
            engine.close()
            self._record(
                "policy_engine_deny_action_type",
                passed=True,
                reason="Deny-action-type rule correctly denied execute",
            )
        except Exception as e:
            self._record(
                "policy_engine_deny_action_type",
                passed=False,
                reason=f"Deny-action-type test failed: {e}",
            )

        # Test 4: Unknown domain (denial)
        try:
            engine = PolicyEngine(db_path=":memory:")
            try:
                engine.add_rule(
                    domain="unknown_domain",
                    rule_name="allow_all",
                    effect="allow",
                    config={},
                )
                self._record(
                    "policy_engine_unknown_domain",
                    passed=False,
                    reason="Unknown domain should have been rejected",
                )
            except UnknownActionDomainError:
                self._record(
                    "policy_engine_unknown_domain",
                    passed=True,
                    reason="Unknown domain correctly rejected",
                )
            engine.close()
        except Exception as e:
            self._record(
                "policy_engine_unknown_domain",
                passed=False,
                reason=f"Unknown domain test failed: {e}",
            )

        # Test 5: Unknown evaluator (denial)
        try:
            engine = PolicyEngine(db_path=":memory:")
            try:
                engine.add_rule(
                    domain="command",
                    rule_name="nonexistent_evaluator",
                    effect="deny",
                    config={},
                )
                self._record(
                    "policy_engine_unknown_evaluator",
                    passed=False,
                    reason="Unknown evaluator should have been rejected",
                )
            except PolicyEvaluationError:
                self._record(
                    "policy_engine_unknown_evaluator",
                    passed=True,
                    reason="Unknown evaluator correctly rejected",
                )
            engine.close()
        except Exception as e:
            self._record(
                "policy_engine_unknown_evaluator",
                passed=False,
                reason=f"Unknown evaluator test failed: {e}",
            )

        # Test 6: Require capability (denial when missing)
        try:
            engine = PolicyEngine(db_path=":memory:")
            engine.add_rule(
                domain="command",
                rule_name="require_capability",
                effect="deny",
                config={"required_capabilities": ["admin"]},
                description="Require admin capability",
            )
            context = ConstraintContext(
                capabilities=frozenset(),
                cost=0.0,
                risk_score=0.0,
                human_approval=False,
                verifier_results={},
                metadata={},
            )
            result = engine.evaluate_command(
                actor="agent-1",
                command="rm",
                argv=["-rf", "/"],
                context=context,
            )
            assert not result.allowed, "Missing capability should deny action"
            engine.close()
            self._record(
                "policy_engine_require_capability_denied",
                passed=True,
                reason="Missing capability correctly denied action",
            )
        except Exception as e:
            self._record(
                "policy_engine_require_capability_denied",
                passed=False,
                reason=f"Require capability test failed: {e}",
            )

    # ------------------------------------------------------------------
    # Side-effect gateway tests
    # ------------------------------------------------------------------

    def _run_side_effect_gateway_tests(self) -> None:
        """Run fail-closed tests for side-effect gateway."""

        # Test 1: Execute with valid grant (success)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                wallet_db = f.name
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                ledger_db = f.name
            wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
            ledger = CausalLedger(ledger_db)
            gateway = SideEffectGateway(wallet, ledger)

            grant = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="agent-alpha",
                adapter="*",
                allowed_actions=["filesystem:read"],
                ttl_seconds=3600,
            )

            request = SideEffectRequest(
                kind="filesystem",
                action="exists",
                params={"path": "."},
                grant_id=grant.grant_id,
                actor_id="agent-alpha",
                intent_id="intent-001",
            )
            result = gateway.execute(request)
            assert result.success, "Filesystem exists should succeed with valid grant"

            wallet.close()
            ledger.close()
            os.unlink(wallet_db)
            os.unlink(ledger_db)
            self._record(
                "side_effect_gateway_execute_valid",
                passed=True,
                reason="Execute with valid grant succeeded",
            )
        except Exception as e:
            self._record(
                "side_effect_gateway_execute_valid",
                passed=False,
                reason=f"Execute with valid grant failed: {e}",
            )

        # Test 2: Execute without grant (denial)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                wallet_db = f.name
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                ledger_db = f.name
            wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
            ledger = CausalLedger(ledger_db)
            gateway = SideEffectGateway(wallet, ledger)

            request = SideEffectRequest(
                kind="filesystem",
                action="read",
                params={"path": "/etc/passwd"},
                grant_id="nonexistent-grant",
                actor_id="agent-alpha",
                intent_id="intent-001",
            )
            result = gateway.execute(request)
            assert not result.success, "Execute without valid grant should fail"
            assert result.error is not None, "Error should be reported"

            wallet.close()
            ledger.close()
            os.unlink(wallet_db)
            os.unlink(ledger_db)
            self._record(
                "side_effect_gateway_execute_no_grant",
                passed=True,
                reason="Execute without grant correctly denied",
            )
        except Exception as e:
            self._record(
                "side_effect_gateway_execute_no_grant",
                passed=False,
                reason=f"Execute without grant test failed: {e}",
            )

        # Test 3: Unknown side-effect kind (denial)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                wallet_db = f.name
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                ledger_db = f.name
            wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
            ledger = CausalLedger(ledger_db)
            gateway = SideEffectGateway(wallet, ledger)

            try:
                request = SideEffectRequest(
                    kind="unknown_kind",
                    action="test",
                    params={},
                )
                gateway.execute(request)
                self._record(
                    "side_effect_gateway_unknown_kind",
                    passed=False,
                    reason="Unknown kind should have raised error",
                )
            except UnknownSideEffectKindError:
                self._record(
                    "side_effect_gateway_unknown_kind",
                    passed=True,
                    reason="Unknown kind correctly rejected",
                )

            wallet.close()
            ledger.close()
            os.unlink(wallet_db)
            os.unlink(ledger_db)
        except Exception as e:
            self._record(
                "side_effect_gateway_unknown_kind",
                passed=False,
                reason=f"Unknown kind test failed: {e}",
            )

        # Test 4: Check without executing (success)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                wallet_db = f.name
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                ledger_db = f.name
            wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
            ledger = CausalLedger(ledger_db)
            gateway = SideEffectGateway(wallet, ledger)

            grant = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="agent-alpha",
                adapter="*",
                allowed_actions=["filesystem:read"],
                ttl_seconds=3600,
            )

            request = SideEffectRequest(
                kind="filesystem",
                action="exists",
                params={"path": "."},
                grant_id=grant.grant_id,
                actor_id="agent-alpha",
                intent_id="intent-001",
            )
            result = gateway.check(request)
            assert result.success, "Check should succeed with valid grant"

            wallet.close()
            ledger.close()
            os.unlink(wallet_db)
            os.unlink(ledger_db)
            self._record(
                "side_effect_gateway_check_valid",
                passed=True,
                reason="Check with valid grant succeeded",
            )
        except Exception as e:
            self._record(
                "side_effect_gateway_check_valid",
                passed=False,
                reason=f"Check with valid grant failed: {e}",
            )

        # Test 5: Check without grant (denial)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                wallet_db = f.name
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                ledger_db = f.name
            wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
            ledger = CausalLedger(ledger_db)
            gateway = SideEffectGateway(wallet, ledger)

            request = SideEffectRequest(
                kind="filesystem",
                action="read",
                params={"path": "/etc/passwd"},
                grant_id="nonexistent-grant",
                actor_id="agent-alpha",
                intent_id="intent-001",
            )
            result = gateway.check(request)
            assert not result.success, "Check without valid grant should fail"

            wallet.close()
            ledger.close()
            os.unlink(wallet_db)
            os.unlink(ledger_db)
            self._record(
                "side_effect_gateway_check_no_grant",
                passed=True,
                reason="Check without grant correctly denied",
            )
        except Exception as e:
            self._record(
                "side_effect_gateway_check_no_grant",
                passed=False,
                reason=f"Check without grant test failed: {e}",
            )

    # ------------------------------------------------------------------
    # Delegation ceremony tests
    # ------------------------------------------------------------------

    def _run_delegation_ceremony_tests(self) -> None:
        """Run fail-closed tests for delegation ceremony."""

        # Test 1: Propose and accept (success)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                wallet_db = f.name
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                ledger_db = f.name
            wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
            ledger = CausalLedger(ledger_db)
            ceremony = DelegationCeremony(wallet, ledger)

            grant = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="alice",
                adapter="*",
                allowed_actions=["*"],
                ttl_seconds=3600,
            )
            cap_ref = make_object_ref("capability", grant.token_id)

            proposed = ceremony.propose(
                delegator_id="alice",
                delegatee_id="bob",
                delegation_kind="human_to_agent",
                intent_id="intent-001",
                capability_ref=cap_ref,
            )
            assert proposed.state == "proposed", "Ceremony should be proposed"

            accepted = ceremony.accept(proposed.ceremony_id)
            assert accepted.state == "active", "Ceremony should be active"

            ceremony.close()
            wallet.close()
            ledger.close()
            os.unlink(wallet_db)
            os.unlink(ledger_db)
            self._record(
                "delegation_ceremony_propose_accept",
                passed=True,
                reason="Propose and accept ceremony succeeded",
            )
        except Exception as e:
            self._record(
                "delegation_ceremony_propose_accept",
                passed=False,
                reason=f"Propose and accept ceremony failed: {e}",
            )

        # Test 2: Propose with wrong subject (denial)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                wallet_db = f.name
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                ledger_db = f.name
            wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
            ledger = CausalLedger(ledger_db)
            ceremony = DelegationCeremony(wallet, ledger)

            grant = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="not-alice",
                adapter="*",
                allowed_actions=["*"],
                ttl_seconds=3600,
            )
            cap_ref = make_object_ref("capability", grant.token_id)

            try:
                ceremony.propose(
                    delegator_id="alice",
                    delegatee_id="bob",
                    delegation_kind="human_to_agent",
                    intent_id="intent-001",
                    capability_ref=cap_ref,
                )
                self._record(
                    "delegation_ceremony_wrong_subject",
                    passed=False,
                    reason="Propose with wrong subject should have been denied",
                )
            except PolicyDeniedError:
                self._record(
                    "delegation_ceremony_wrong_subject",
                    passed=True,
                    reason="Propose with wrong subject correctly denied",
                )

            ceremony.close()
            wallet.close()
            ledger.close()
            os.unlink(wallet_db)
            os.unlink(ledger_db)
        except Exception as e:
            self._record(
                "delegation_ceremony_wrong_subject",
                passed=False,
                reason=f"Wrong subject test failed: {e}",
            )

        # Test 3: Revoke active ceremony (success)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                wallet_db = f.name
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                ledger_db = f.name
            wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
            ledger = CausalLedger(ledger_db)
            ceremony = DelegationCeremony(wallet, ledger)

            grant = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="alice",
                adapter="*",
                allowed_actions=["*"],
                ttl_seconds=3600,
            )
            cap_ref = make_object_ref("capability", grant.token_id)

            proposed = ceremony.propose(
                delegator_id="alice",
                delegatee_id="bob",
                delegation_kind="human_to_agent",
                intent_id="intent-001",
                capability_ref=cap_ref,
            )
            accepted = ceremony.accept(proposed.ceremony_id)
            revoked = ceremony.revoke(accepted.ceremony_id, reason="test")
            assert revoked.state == "revoked", "Ceremony should be revoked"

            ceremony.close()
            wallet.close()
            ledger.close()
            os.unlink(wallet_db)
            os.unlink(ledger_db)
            self._record(
                "delegation_ceremony_revoke",
                passed=True,
                reason="Revoke ceremony succeeded",
            )
        except Exception as e:
            self._record(
                "delegation_ceremony_revoke",
                passed=False,
                reason=f"Revoke ceremony failed: {e}",
            )

        # Test 4: Invalid state transition (denial)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                wallet_db = f.name
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                ledger_db = f.name
            wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
            ledger = CausalLedger(ledger_db)
            ceremony = DelegationCeremony(wallet, ledger)

            grant = wallet.issue_for_intent(
                intent_id="intent-001",
                subject="alice",
                adapter="*",
                allowed_actions=["*"],
                ttl_seconds=3600,
            )
            cap_ref = make_object_ref("capability", grant.token_id)

            proposed = ceremony.propose(
                delegator_id="alice",
                delegatee_id="bob",
                delegation_kind="human_to_agent",
                intent_id="intent-001",
                capability_ref=cap_ref,
            )
            # Try to revoke a proposed (not active) ceremony
            try:
                ceremony.revoke(proposed.ceremony_id)
                self._record(
                    "delegation_ceremony_invalid_transition",
                    passed=False,
                    reason="Revoke of proposed ceremony should have been denied",
                )
            except InvalidCeremonyStateError:
                self._record(
                    "delegation_ceremony_invalid_transition",
                    passed=True,
                    reason="Invalid state transition correctly denied",
                )

            ceremony.close()
            wallet.close()
            ledger.close()
            os.unlink(wallet_db)
            os.unlink(ledger_db)
        except Exception as e:
            self._record(
                "delegation_ceremony_invalid_transition",
                passed=False,
                reason=f"Invalid transition test failed: {e}",
            )

    # ------------------------------------------------------------------
    # Distributed revocation tests
    # ------------------------------------------------------------------

    def _run_distributed_revocation_tests(self) -> None:
        """Run fail-closed tests for distributed revocation."""

        # Test 1: Create and verify revocation event (success)
        try:
            secret = b"test-secret-32-bytes-long-for-hmac!!"
            event = create_revocation_event(
                target_id="grant-123",
                target_type="grant",
                issuer="issuer-1",
                reason="compromised_agent",
                secret=secret,
            )
            assert event.event_id is not None, "Event should have an ID"
            assert verify_revocation_event(event, secret), "Event signature should verify"
            self._record(
                "distributed_revocation_create_event",
                passed=True,
                reason="Revocation event creation and verification succeeded",
            )
        except Exception as e:
            self._record(
                "distributed_revocation_create_event",
                passed=False,
                reason=f"Revocation event creation failed: {e}",
            )

        # Test 2: Verify with wrong secret (denial)
        try:
            secret = b"test-secret-32-bytes-long-for-hmac!!"
            wrong_secret = b"wrong-secret-32-bytes-long-for-hmac!!"
            event = create_revocation_event(
                target_id="grant-123",
                target_type="grant",
                issuer="issuer-1",
                reason="compromised_agent",
                secret=secret,
            )
            assert not verify_revocation_event(event, wrong_secret), "Should not verify with wrong secret"
            self._record(
                "distributed_revocation_wrong_secret",
                passed=True,
                reason="Revocation event correctly rejected with wrong secret",
            )
        except Exception as e:
            self._record(
                "distributed_revocation_wrong_secret",
                passed=False,
                reason=f"Wrong secret test failed: {e}",
            )

        # Test 3: Store and check revocation (success)
        try:
            secret = b"test-secret-32-bytes-long-for-hmac!!"
            store = DistributedRevocationStore(db_path=":memory:", secret=secret)

            event = create_revocation_event(
                target_id="grant-123",
                target_type="grant",
                issuer="issuer-1",
                reason="compromised_agent",
                secret=secret,
            )
            store.record_event(event)
            assert store.is_revoked("grant-123", "grant"), "Grant should be revoked"
            assert not store.is_revoked("grant-456", "grant"), "Other grant should not be revoked"

            store.close()
            self._record(
                "distributed_revocation_store_check",
                passed=True,
                reason="Revocation store and check succeeded",
            )
        except Exception as e:
            self._record(
                "distributed_revocation_store_check",
                passed=False,
                reason=f"Revocation store test failed: {e}",
            )

        # Test 4: Revocation cache (success and expiry)
        try:
            cache = RevocationCache(ttl_seconds=0.01, max_size=100)
            cache.set("grant-123", "grant", is_revoked=True)
            entry = cache.get("grant-123", "grant")
            assert entry is not None and entry.is_revoked, "Cache should return revoked"
            time.sleep(0.02)
            entry = cache.get("grant-123", "grant")
            assert entry is None, "Cache entry should have expired"
            self._record(
                "distributed_revocation_cache",
                passed=True,
                reason="Revocation cache correctly handled TTL expiry",
            )
        except Exception as e:
            self._record(
                "distributed_revocation_cache",
                passed=False,
                reason=f"Revocation cache test failed: {e}",
            )

        # Test 5: Invalid reason (denial)
        try:
            secret = b"test-secret-32-bytes-long-for-hmac!!"
            try:
                create_revocation_event(
                    target_id="grant-123",
                    target_type="grant",
                    issuer="issuer-1",
                    reason="invalid_reason",
                    secret=secret,
                )
                self._record(
                    "distributed_revocation_invalid_reason",
                    passed=False,
                    reason="Invalid reason should have been rejected",
                )
            except Exception:
                self._record(
                    "distributed_revocation_invalid_reason",
                    passed=True,
                    reason="Invalid reason correctly rejected",
                )
        except Exception as e:
            self._record(
                "distributed_revocation_invalid_reason",
                passed=False,
                reason=f"Invalid reason test failed: {e}",
            )

    # ------------------------------------------------------------------
    # Replay protection tests
    # ------------------------------------------------------------------

    def _run_replay_protection_tests(self) -> None:
        """Run fail-closed tests for replay protection."""

        # Test 1: Register and check nonce (success)
        try:
            store = NonceStore(db_path=":memory:", nonce_ttl_seconds=3600)
            record = store.check_and_register(
                nonce="test-nonce-1",
                source="envelope",
                source_id="env-001",
            )
            assert record.nonce == "test-nonce-1", "Nonce should be registered"
            assert store.check("test-nonce-1", "envelope"), "Nonce should be found"
            store.close()
            self._record(
                "replay_protection_register_nonce",
                passed=True,
                reason="Nonce registration and check succeeded",
            )
        except Exception as e:
            self._record(
                "replay_protection_register_nonce",
                passed=False,
                reason=f"Nonce registration failed: {e}",
            )

        # Test 2: Duplicate nonce (denial)
        try:
            store = NonceStore(db_path=":memory:", nonce_ttl_seconds=3600)
            store.check_and_register(
                nonce="dup-nonce",
                source="envelope",
                source_id="env-001",
            )
            try:
                store.check_and_register(
                    nonce="dup-nonce",
                    source="envelope",
                    source_id="env-002",
                )
                self._record(
                    "replay_protection_duplicate_nonce",
                    passed=False,
                    reason="Duplicate nonce should have been rejected",
                )
            except NonceAlreadyUsedError:
                self._record(
                    "replay_protection_duplicate_nonce",
                    passed=True,
                    reason="Duplicate nonce correctly rejected",
                )
            store.close()
        except Exception as e:
            self._record(
                "replay_protection_duplicate_nonce",
                passed=False,
                reason=f"Duplicate nonce test failed: {e}",
            )

        # Test 3: ReplayProtector with envelope (success)
        try:
            store = NonceStore(db_path=":memory:", nonce_ttl_seconds=3600)
            protector = ReplayProtector(nonce_store=store)

            env = create_envelope(
                protocol="agent_port",
                message_type="test.message",
                sender_ref="ai://agent/alice",
                recipient_ref="ai://agent/bob",
                body={"action": "transfer"},
                nonce=str(uuid.uuid4()),
            )
            record = protector.check_envelope(env)
            assert record is not None, "Envelope nonce should be registered"
            store.close()
            self._record(
                "replay_protection_envelope",
                passed=True,
                reason="Envelope replay protection succeeded",
            )
        except Exception as e:
            self._record(
                "replay_protection_envelope",
                passed=False,
                reason=f"Envelope replay protection failed: {e}",
            )

        # Test 4: ReplayProtector with duplicate envelope (denial)
        try:
            store = NonceStore(db_path=":memory:", nonce_ttl_seconds=3600)
            protector = ReplayProtector(nonce_store=store)

            env = create_envelope(
                protocol="agent_port",
                message_type="test.message",
                sender_ref="ai://agent/alice",
                recipient_ref="ai://agent/bob",
                body={"action": "transfer"},
                nonce=str(uuid.uuid4()),
            )
            protector.check_envelope(env)
            try:
                protector.check_envelope(env)
                self._record(
                    "replay_protection_envelope_replay",
                    passed=False,
                    reason="Replayed envelope should have been rejected",
                )
            except NonceAlreadyUsedError:
                self._record(
                    "replay_protection_envelope_replay",
                    passed=True,
                    reason="Replayed envelope correctly rejected",
                )
            store.close()
        except Exception as e:
            self._record(
                "replay_protection_envelope_replay",
                passed=False,
                reason=f"Envelope replay test failed: {e}",
            )

        # Test 5: Nonce expiry and cleanup
        try:
            store = NonceStore(db_path=":memory:", nonce_ttl_seconds=0, cleanup_interval_seconds=0)
            store.check_and_register(
                nonce="expired-nonce",
                source="envelope",
                source_id="env-001",
                ttl_seconds=0,
            )
            time.sleep(0.01)
            removed = store.cleanup()
            assert removed >= 1, "Expired nonce should be cleaned up"
            assert not store.check("expired-nonce", "envelope"), "Expired nonce should be gone"
            store.close()
            self._record(
                "replay_protection_nonce_expiry",
                passed=True,
                reason="Nonce expiry and cleanup succeeded",
            )
        except Exception as e:
            self._record(
                "replay_protection_nonce_expiry",
                passed=False,
                reason=f"Nonce expiry test failed: {e}",
            )

    # ------------------------------------------------------------------
    # Data-flow label tests
    # ------------------------------------------------------------------

    def _run_data_flow_label_tests(self) -> None:
        """Run fail-closed tests for data-flow labels."""

        # Test 1: Label creation and properties (success)
        try:
            label = DataFlowLabel("trusted:control")
            assert label.is_trusted, "trusted:control should be trusted"
            assert label.is_control, "trusted:control should be control"
            assert not label.is_untrusted, "trusted:control should not be untrusted"
            assert not label.is_content, "trusted:control should not be content"
            assert not label.is_mixed, "trusted:control should not be mixed"
            self._record(
                "data_flow_label_creation",
                passed=True,
                reason="Label creation and properties succeeded",
            )
        except Exception as e:
            self._record(
                "data_flow_label_creation",
                passed=False,
                reason=f"Label creation failed: {e}",
            )

        # Test 2: Invalid label (denial)
        try:
            try:
                DataFlowLabel("invalid")
                self._record(
                    "data_flow_label_invalid",
                    passed=False,
                    reason="Invalid label should have been rejected",
                )
            except Exception:
                self._record(
                    "data_flow_label_invalid",
                    passed=True,
                    reason="Invalid label correctly rejected",
                )
        except Exception as e:
            self._record(
                "data_flow_label_invalid",
                passed=False,
                reason=f"Invalid label test failed: {e}",
            )

        # Test 3: Combine trusted + untrusted -> mixed
        try:
            result = combine_labels(TRUSTED_CONTROL, UNTRUSTED_CONTENT)
            assert result == MIXED, "Trusted + untrusted should be mixed"
            self._record(
                "data_flow_label_combine_mixed",
                passed=True,
                reason="Label combination to mixed succeeded",
            )
        except Exception as e:
            self._record(
                "data_flow_label_combine_mixed",
                passed=False,
                reason=f"Label combination failed: {e}",
            )

        # Test 4: Transition without policy (denial)
        try:
            try:
                transition_label(TRUSTED_CONTROL, UNTRUSTED_CONTROL)
                self._record(
                    "data_flow_label_transition_denied",
                    passed=False,
                    reason="Transition without policy should have been denied",
                )
            except Exception:
                self._record(
                    "data_flow_label_transition_denied",
                    passed=True,
                    reason="Transition without policy correctly denied",
                )
        except Exception as e:
            self._record(
                "data_flow_label_transition_denied",
                passed=False,
                reason=f"Transition denial test failed: {e}",
            )

        # Test 5: Transition with policy (success)
        try:
            result = transition_label(TRUSTED_CONTROL, UNTRUSTED_CONTROL, policy_approved=True)
            assert result == UNTRUSTED_CONTROL, "Transition with policy should succeed"
            self._record(
                "data_flow_label_transition_with_policy",
                passed=True,
                reason="Transition with policy succeeded",
            )
        except Exception as e:
            self._record(
                "data_flow_label_transition_with_policy",
                passed=False,
                reason=f"Transition with policy failed: {e}",
            )

        # Test 6: Propagate label (mixed inputs)
        try:
            result = propagate_label_for_operation(
                [TRUSTED_CONTROL, UNTRUSTED_CONTENT],
                "test",
            )
            assert result == MIXED, "Mixed inputs should produce mixed output"
            self._record(
                "data_flow_label_propagate",
                passed=True,
                reason="Label propagation succeeded",
            )
        except Exception as e:
            self._record(
                "data_flow_label_propagate",
                passed=False,
                reason=f"Label propagation failed: {e}",
            )

    # ------------------------------------------------------------------
    # Privacy policy tests
    # ------------------------------------------------------------------

    def _run_privacy_policy_tests(self) -> None:
        """Run fail-closed tests for privacy policy."""

        # Test 1: Secret detection (success)
        try:
            engine = PrivacyPolicyEngine(db_path=":memory:")
            result = engine.detect_secrets("My API key is sk-abc123def456ghi789jkl012")
            assert result.has_secrets, "Secret should be detected"
            assert "sk_key" in result.matched_patterns, "sk_key pattern should match"
            engine.close()
            self._record(
                "privacy_policy_secret_detection",
                passed=True,
                reason="Secret detection succeeded",
            )
        except Exception as e:
            self._record(
                "privacy_policy_secret_detection",
                passed=False,
                reason=f"Secret detection failed: {e}",
            )

        # Test 2: No secrets in clean text (success)
        try:
            engine = PrivacyPolicyEngine(db_path=":memory:")
            result = engine.detect_secrets("Hello, this is a normal message.")
            assert not result.has_secrets, "Clean text should have no secrets"
            engine.close()
            self._record(
                "privacy_policy_no_secrets",
                passed=True,
                reason="Clean text correctly had no secrets",
            )
        except Exception as e:
            self._record(
                "privacy_policy_no_secrets",
                passed=False,
                reason=f"No secrets test failed: {e}",
            )

        # Test 3: PII detection (success)
        try:
            engine = PrivacyPolicyEngine(db_path=":memory:")
            result = engine.detect_pii("Contact me at user@example.com")
            assert result.has_pii, "PII should be detected"
            assert "email" in result.matched_categories, "email category should match"
            engine.close()
            self._record(
                "privacy_policy_pii_detection",
                passed=True,
                reason="PII detection succeeded",
            )
        except Exception as e:
            self._record(
                "privacy_policy_pii_detection",
                passed=False,
                reason=f"PII detection failed: {e}",
            )

        # Test 4: External communication blocked (denial)
        try:
            engine = PrivacyPolicyEngine(db_path=":memory:")
            result = engine.check_external_communication(
                direction="outbound",
                url="http://localhost:8080/admin",
                has_encryption=False,
                has_authentication=False,
            )
            assert not result.allowed, "Blocked communication should be denied"
            assert len(result.policy_violations) > 0, "Violations should be reported"
            engine.close()
            self._record(
                "privacy_policy_external_comm_denied",
                passed=True,
                reason="Blocked external communication correctly denied",
            )
        except Exception as e:
            self._record(
                "privacy_policy_external_comm_denied",
                passed=False,
                reason=f"External communication denial test failed: {e}",
            )

        # Test 5: External communication allowed (success)
        try:
            engine = PrivacyPolicyEngine(db_path=":memory:")
            result = engine.check_external_communication(
                direction="outbound",
                url="https://api.example.com/data",
                has_encryption=True,
                has_authentication=True,
            )
            assert result.allowed, "Allowed communication should pass"
            engine.close()
            self._record(
                "privacy_policy_external_comm_allowed",
                passed=True,
                reason="Allowed external communication succeeded",
            )
        except Exception as e:
            self._record(
                "privacy_policy_external_comm_allowed",
                passed=False,
                reason=f"External communication allowed test failed: {e}",
            )

        # Test 6: Irreversible action denied (denial)
        try:
            engine = PrivacyPolicyEngine(db_path=":memory:")
            result = engine.check_irreversible_action(
                category="delete",
                actor="agent-1",
                target="file-123",
            )
            assert not result.allowed, "Delete action should be denied by default"
            engine.close()
            self._record(
                "privacy_policy_irreversible_denied",
                passed=True,
                reason="Irreversible action correctly denied",
            )
        except Exception as e:
            self._record(
                "privacy_policy_irreversible_denied",
                passed=False,
                reason=f"Irreversible action denial test failed: {e}",
            )

        # Test 7: Irreversible action allowed (success)
        try:
            engine = PrivacyPolicyEngine(db_path=":memory:")
            result = engine.check_irreversible_action(
                category="revoke",
                actor="agent-1",
                target="grant-123",
            )
            assert result.allowed, "Revoke action should be allowed by default"
            engine.close()
            self._record(
                "privacy_policy_irreversible_allowed",
                passed=True,
                reason="Irreversible action correctly allowed",
            )
        except Exception as e:
            self._record(
                "privacy_policy_irreversible_allowed",
                passed=False,
                reason=f"Irreversible action allowed test failed: {e}",
            )

        # Test 8: Combined check with violations (denial)
        try:
            engine = PrivacyPolicyEngine(db_path=":memory:")
            result = engine.check_all(
                text="My API key is sk-abc123def456ghi789jkl012",
                communication_direction="outbound",
                communication_url="http://localhost:8080/admin",
                actor="agent-1",
            )
            assert not result["overall_allowed"], "Combined check should deny with violations"
            engine.close()
            self._record(
                "privacy_policy_combined_denied",
                passed=True,
                reason="Combined check correctly denied with violations",
            )
        except Exception as e:
            self._record(
                "privacy_policy_combined_denied",
                passed=False,
                reason=f"Combined check denial test failed: {e}",
            )

    # ------------------------------------------------------------------
    # Protocol envelope tests
    # ------------------------------------------------------------------

    def _run_protocol_envelope_tests(self) -> None:
        """Run fail-closed tests for protocol envelopes."""

        # Test 1: Create and sign envelope (success)
        try:
            secret = b"test-secret-32-bytes-long-for-hmac!!"
            env = create_envelope(
                protocol="agent_port",
                message_type="test.message",
                sender_ref="ai://agent/alice",
                recipient_ref="ai://agent/bob",
                body={"action": "transfer", "amount": 100},
            )
            assert env.envelope_id is not None, "Envelope should have an ID"
            assert env.nonce != "", "Envelope should have a nonce"

            signed = sign_envelope(env, secret)
            assert signed.signature != "", "Envelope should have a signature"
            assert verify_envelope(signed, secret), "Signature should verify"
            self._record(
                "protocol_envelope_create_sign",
                passed=True,
                reason="Envelope creation and signing succeeded",
            )
        except Exception as e:
            self._record(
                "protocol_envelope_create_sign",
                passed=False,
                reason=f"Envelope creation and signing failed: {e}",
            )

        # Test 2: Verify with wrong secret (denial)
        try:
            secret = b"test-secret-32-bytes-long-for-hmac!!"
            wrong_secret = b"wrong-secret-32-bytes-long-for-hmac!!"
            env = create_envelope(
                protocol="agent_port",
                message_type="test.message",
                sender_ref="ai://agent/alice",
                recipient_ref="ai://agent/bob",
                body={"action": "transfer"},
            )
            signed = sign_envelope(env, secret)
            assert not verify_envelope(signed, wrong_secret), "Should not verify with wrong secret"
            self._record(
                "protocol_envelope_wrong_secret",
                passed=True,
                reason="Envelope correctly rejected with wrong secret",
            )
        except Exception as e:
            self._record(
                "protocol_envelope_wrong_secret",
                passed=False,
                reason=f"Wrong secret test failed: {e}",
            )

        # Test 3: Invalid protocol (denial)
        try:
            try:
                create_envelope(
                    protocol="invalid_protocol",
                    message_type="test",
                    sender_ref="ai://agent/alice",
                    recipient_ref="ai://agent/bob",
                    body={},
                )
                self._record(
                    "protocol_envelope_invalid_protocol",
                    passed=False,
                    reason="Invalid protocol should have been rejected",
                )
            except InvalidProtocolError:
                self._record(
                    "protocol_envelope_invalid_protocol",
                    passed=True,
                    reason="Invalid protocol correctly rejected",
                )
        except Exception as e:
            self._record(
                "protocol_envelope_invalid_protocol",
                passed=False,
                reason=f"Invalid protocol test failed: {e}",
            )

        # Test 4: Invalid reference (denial)
        try:
            try:
                create_envelope(
                    protocol="agent_port",
                    message_type="test",
                    sender_ref="invalid://ref",
                    recipient_ref="ai://agent/bob",
                    body={},
                )
                self._record(
                    "protocol_envelope_invalid_ref",
                    passed=False,
                    reason="Invalid reference should have been rejected",
                )
            except InvalidReferenceError:
                self._record(
                    "protocol_envelope_invalid_ref",
                    passed=True,
                    reason="Invalid reference correctly rejected",
                )
        except Exception as e:
            self._record(
                "protocol_envelope_invalid_ref",
                passed=False,
                reason=f"Invalid reference test failed: {e}",
            )

        # Test 5: Serialization round-trip (success)
        try:
            secret = b"test-secret-32-bytes-long-for-hmac!!"
            env = create_envelope(
                protocol="agent_port",
                message_type="test.message",
                sender_ref="ai://agent/alice",
                recipient_ref="ai://agent/bob",
                body={"key": "value"},
            )
            signed = sign_envelope(env, secret)
            data = envelope_to_dict(signed)
            restored = envelope_from_dict(data)
            assert restored.envelope_id == signed.envelope_id, "Envelope ID should match"
            assert restored.signature == signed.signature, "Signature should match"
            assert verify_envelope(restored, secret), "Restored envelope should verify"
            self._record(
                "protocol_envelope_serialization",
                passed=True,
                reason="Envelope serialization round-trip succeeded",
            )
        except Exception as e:
            self._record(
                "protocol_envelope_serialization",
                passed=False,
                reason=f"Envelope serialization failed: {e}",
            )

    # ------------------------------------------------------------------
    # Object ref tests
    # ------------------------------------------------------------------

    def _run_object_ref_tests(self) -> None:
        """Run fail-closed tests for object references."""

        # Test 1: Create valid ref (success)
        try:
            ref = make_object_ref("capability", "token-123")
            assert ref == "ai://capability/token-123", "Ref should be canonical"
            self._record(
                "object_ref_create_valid",
                passed=True,
                reason="Valid object reference creation succeeded",
            )
        except Exception as e:
            self._record(
                "object_ref_create_valid",
                passed=False,
                reason=f"Object reference creation failed: {e}",
            )

        # Test 2: Parse valid ref (success)
        try:
            parsed = parse_object_ref("ai://capability/token-123")
            assert parsed.kind == "capability", "Kind should be capability"
            assert parsed.object_id == "token-123", "ID should be token-123"
            self._record(
                "object_ref_parse_valid",
                passed=True,
                reason="Valid object reference parsing succeeded",
            )
        except Exception as e:
            self._record(
                "object_ref_parse_valid",
                passed=False,
                reason=f"Object reference parsing failed: {e}",
            )

        # Test 3: Invalid ref (denial)
        try:
            try:
                parse_object_ref("invalid://ref")
                self._record(
                    "object_ref_parse_invalid",
                    passed=False,
                    reason="Invalid ref should have been rejected",
                )
            except InvalidObjectRefError:
                self._record(
                    "object_ref_parse_invalid",
                    passed=True,
                    reason="Invalid ref correctly rejected",
                )
        except Exception as e:
            self._record(
                "object_ref_parse_invalid",
                passed=False,
                reason=f"Invalid ref test failed: {e}",
            )

        # Test 4: Unknown kind (denial)
        try:
            try:
                make_object_ref("unknown_kind", "id-1")
                self._record(
                    "object_ref_unknown_kind",
                    passed=False,
                    reason="Unknown kind should have been rejected",
                )
            except UnknownKindError:
                self._record(
                    "object_ref_unknown_kind",
                    passed=True,
                    reason="Unknown kind correctly rejected",
                )
        except Exception as e:
            self._record(
                "object_ref_unknown_kind",
                passed=False,
                reason=f"Unknown kind test failed: {e}",
            )

        # Test 5: is_object_ref (success and denial)
        try:
            assert is_object_ref("ai://capability/token-123"), "Valid ref should be recognized"
            assert not is_object_ref("invalid"), "Invalid ref should not be recognized"
            assert not is_object_ref(""), "Empty string should not be recognized"
            self._record(
                "object_ref_is_object_ref",
                passed=True,
                reason="is_object_ref correctly identified valid and invalid refs",
            )
        except Exception as e:
            self._record(
                "object_ref_is_object_ref",
                passed=False,
                reason=f"is_object_ref test failed: {e}",
            )

    # ------------------------------------------------------------------
    # Schema tests
    # ------------------------------------------------------------------

    def _run_schema_tests(self) -> None:
        """Run fail-closed tests for schemas."""

        # Test 1: Validate valid object (success)
        try:
            data = {
                "intent_id": "intent-001",
                "owner": "alice",
                "goal": "test goal",
                "state": "active",
                "priority": 1.0,
                "constraints": [],
                "capsule_refs": [],
            }
            result = validate_object("intent", data)
            assert result is not None, "Validation should succeed"
            self._record(
                "schema_validate_valid",
                passed=True,
                reason="Valid object validation succeeded",
            )
        except Exception as e:
            self._record(
                "schema_validate_valid",
                passed=False,
                reason=f"Valid object validation failed: {e}",
            )

        # Test 2: Validate missing field (denial)
        try:
            data = {
                "intent_id": "intent-001",
                # missing owner
                "goal": "test goal",
                "state": "active",
                "priority": 1.0,
                "constraints": [],
                "capsule_refs": [],
            }
            try:
                validate_object("intent", data)
                self._record(
                    "schema_validate_missing_field",
                    passed=False,
                    reason="Missing field should have been rejected",
                )
            except MissingFieldError:
                self._record(
                    "schema_validate_missing_field",
                    passed=True,
                    reason="Missing field correctly rejected",
                )
        except Exception as e:
            self._record(
                "schema_validate_missing_field",
                passed=False,
                reason=f"Missing field test failed: {e}",
            )

        # Test 3: Validate wrong type (denial)
        try:
            data = {
                "intent_id": "intent-001",
                "owner": "alice",
                "goal": "test goal",
                "state": "active",
                "priority": "not_a_number",  # should be number
                "constraints": [],
                "capsule_refs": [],
            }
            try:
                validate_object("intent", data)
                self._record(
                    "schema_validate_wrong_type",
                    passed=False,
                    reason="Wrong type should have been rejected",
                )
            except FieldTypeError:
                self._record(
                    "schema_validate_wrong_type",
                    passed=True,
                    reason="Wrong type correctly rejected",
                )
        except Exception as e:
            self._record(
                "schema_validate_wrong_type",
                passed=False,
                reason=f"Wrong type test failed: {e}",
            )

        # Test 4: Unknown kind (denial)
        try:
            try:
                schema_for("unknown_kind")
                self._record(
                    "schema_unknown_kind",
                    passed=False,
                    reason="Unknown kind should have been rejected",
                )
            except SchemaUnknownKindError:
                self._record(
                    "schema_unknown_kind",
                    passed=True,
                    reason="Unknown kind correctly rejected",
                )
        except Exception as e:
            self._record(
                "schema_unknown_kind",
                passed=False,
                reason=f"Unknown kind test failed: {e}",
            )

        # Test 5: Canonicalize adds fields (success)
        try:
            data = {
                "intent_id": "intent-001",
                "owner": "alice",
                "goal": "test goal",
                "state": "active",
                "priority": 1.0,
                "constraints": [],
                "capsule_refs": [],
            }
            result = canonicalize_object("intent", data)
            assert "schema_version" in result, "Canonicalize should add schema_version"
            assert "kind" in result, "Canonicalize should add kind"
            assert result["kind"] == "intent", "Kind should be intent"
            self._record(
                "schema_canonicalize",
                passed=True,
                reason="Object canonicalization succeeded",
            )
        except Exception as e:
            self._record(
                "schema_canonicalize",
                passed=False,
                reason=f"Object canonicalization failed: {e}",
            )

    # ------------------------------------------------------------------
    # Security audit tests
    # ------------------------------------------------------------------

    def _run_security_audit_tests(self) -> None:
        """Run fail-closed tests for security audit."""

        # Test 1: Audit empty wallet (success)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                db_path = f.name
            wallet = CapabilityWallet(db_path, signing_key=b"test-key-32-bytes-long!!")
            report = run_security_audit(wallet)
            assert report.total_findings == 0, "Empty wallet should have no findings"
            assert report.scanned_grants == 0, "Empty wallet should have 0 grants"
            wallet.close()
            os.unlink(db_path)
            self._record(
                "security_audit_empty_wallet",
                passed=True,
                reason="Empty wallet audit succeeded with no findings",
            )
        except Exception as e:
            self._record(
                "security_audit_empty_wallet",
                passed=False,
                reason=f"Empty wallet audit failed: {e}",
            )

        # Test 2: Audit wallet with grants (findings)
        try:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
                db_path = f.name
            wallet = CapabilityWallet(db_path, signing_key=b"test-key-32-bytes-long!!")
            wallet.issue_for_intent(
                intent_id="intent-001",
                subject="agent-alpha",
                adapter="*",
                allowed_actions=["*"],
                ttl_seconds=3600,
            )
            report = run_security_audit(wallet)
            assert report.total_findings >= 1, "Wallet with wildcard should have findings"
            assert report.scanned_grants >= 1, "Wallet should have at least 1 grant"
            wallet.close()
            os.unlink(db_path)
            self._record(
                "security_audit_wallet_with_grants",
                passed=True,
                reason="Wallet audit with grants found issues",
            )
        except Exception as e:
            self._record(
                "security_audit_wallet_with_grants",
                passed=False,
                reason=f"Wallet with grants audit failed: {e}",
            )

        # Test 3: Audit text with secrets (findings)
        try:
            text = "API_KEY = sk-abc123def456ghi789jkl012mno345pqr678stu"
            report = run_security_audit(
                CapabilityWallet(":memory:", signing_key=b"test-key-32-bytes-long!!"),
                text_blocks=[("config.txt", text)],
            )
            secrets = report.findings_by_category("secret_pattern")
            assert len(secrets) >= 1, "Text with secrets should have findings"
            self._record(
                "security_audit_text_secrets",
                passed=True,
                reason="Text audit with secrets found issues",
            )
        except Exception as e:
            self._record(
                "security_audit_text_secrets",
                passed=False,
                reason=f"Text audit with secrets failed: {e}",
            )

        # Test 4: Audit clean text (no findings)
        try:
            text = "LOG_LEVEL=info\nDATABASE_URL=postgres://localhost:5432/mydb"
            report = run_security_audit(
                CapabilityWallet(":memory:", signing_key=b"test-key-32-bytes-long!!"),
                text_blocks=[("clean.txt", text)],
            )
            secrets = report.findings_by_category("secret_pattern")
            assert len(secrets) == 0, "Clean text should have no findings"
            self._record(
                "security_audit_clean_text",
                passed=True,
                reason="Clean text audit correctly had no findings",
            )
        except Exception as e:
            self._record(
                "security_audit_clean_text",
                passed=False,
                reason=f"Clean text audit failed: {e}",
            )

        # Test 5: Report serialization (success)
        try:
            report = SecurityAuditReport(
                report_id="test-report",
                created_at="2025-01-01T00:00:00.000000Z",
            )
            json_str = report.to_json()
            parsed = json.loads(json_str)
            assert parsed["report_id"] == "test-report", "Report ID should match"
            assert parsed["summary"]["total_findings"] == 0, "Should have no findings"
            self._record(
                "security_audit_report_serialization",
                passed=True,
                reason="Report serialization succeeded",
            )
        except Exception as e:
            self._record(
                "security_audit_report_serialization",
                passed=False,
                reason=f"Report serialization failed: {e}",
            )

        # Test 6: Compare reports (success)
        try:
            from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

            before = AuthorityAuditReport()
            before.add_finding(AuditFinding(
                finding_id="f1", category="test", severity="high",
                message="Issue",
            ))

            after = AuthorityAuditReport()
            after.add_finding(AuditFinding(
                finding_id="f1", category="test", severity="high",
                message="Issue",
            ))
            after.add_finding(AuditFinding(
                finding_id="f2", category="test", severity="critical",
                message="New issue",
            ))

            report_before = SecurityAuditReport(
                report_id="r1",
                created_at="2025-01-01T00:00:00.000000Z",
                authority_report=before,
            )
            report_after = SecurityAuditReport(
                report_id="r2",
                created_at="2025-01-01T00:00:00.000000Z",
                authority_report=after,
            )

            diff = compare_reports(report_before, report_after)
            assert len(diff["new_findings"]) == 1, "Should detect 1 new finding"
            assert diff["new_findings"][0]["finding_id"] == "f2", "New finding should be f2"
            self._record(
                "security_audit_compare_reports",
                passed=True,
                reason="Report comparison succeeded",
            )
        except Exception as e:
            self._record(
                "security_audit_compare_reports",
                passed=False,
                reason=f"Report comparison failed: {e}",
            )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def run_conformance_suite() -> ConformanceSuiteResult:
    """Run the full security conformance suite and return the result."""
    suite = SecurityConformanceSuite()
    return suite.run_all()


def run_conformance_suite_json() -> str:
    """Run the full security conformance suite and return JSON."""
    result = run_conformance_suite()
    return result.to_json()


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "SecurityConformanceSuite",
    "SecurityConformanceError",
    "ConformanceTestFailure",
    "ConformanceTestResult",
    "ConformanceSuiteResult",
    "run_conformance_suite",
    "run_conformance_suite_json",
]
