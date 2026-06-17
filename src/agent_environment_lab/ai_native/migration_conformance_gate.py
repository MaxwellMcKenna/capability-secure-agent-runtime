"""
Migration Conformance Gate: verify that migrations preserve object identity,
refs, hashes, authority, proofs, and events.

Models migration state transitions explicitly so later waves can inspect,
replay, or verify migration decisions.

State machine:
    PENDING -> EVALUATING -> PASSED | FAILED
    PASSED -> OVERRIDDEN (requires policy)

Every operation that could allow or deny a migration (evaluate, override)
requires an explicit policy/capability/proof input when global enforcement
is active.
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.object_ref import (
    is_object_ref,
    parse_object_ref,
    ObjectRef,
)
from agent_environment_lab.ai_native.bundle import (
    AINativeBundle,
    bundle_hash,
    validate_bundle,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.ai_native.python_sdk import (
    PolicyRequiredError,
    _POLICY_ENFORCED,
    _require_policy,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIGRATION_GATE_VERSION = "1.0.0"

# Known check identifiers
CHECK_OBJECT_IDENTITY = "object_identity"
CHECK_REF_INTEGRITY = "ref_integrity"
CHECK_HASH_CONSISTENCY = "hash_consistency"
CHECK_AUTHORITY_PRESERVATION = "authority_preservation"
CHECK_PROOF_PRESERVATION = "proof_preservation"
CHECK_EVENT_PRESERVATION = "event_preservation"

ALL_CHECKS = frozenset({
    CHECK_OBJECT_IDENTITY,
    CHECK_REF_INTEGRITY,
    CHECK_HASH_CONSISTENCY,
    CHECK_AUTHORITY_PRESERVATION,
    CHECK_PROOF_PRESERVATION,
    CHECK_EVENT_PRESERVATION,
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MigrationGateError(Exception):
    """Base exception for migration conformance gate."""
    pass


class InvalidStateError(MigrationGateError):
    """Raised when an operation is attempted in an invalid state."""
    pass


class InvalidCheckError(MigrationGateError):
    """Raised when an unknown or invalid check is requested."""
    pass


class MigrationFailedError(MigrationGateError):
    """Raised when migration evaluation fails."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class MigrationState(Enum):
    """States of a migration evaluation."""
    PENDING = "pending"
    EVALUATING = "evaluating"
    PASSED = "passed"
    FAILED = "failed"
    OVERRIDDEN = "overridden"


# Valid state transitions
_VALID_TRANSITIONS: dict[MigrationState, frozenset[MigrationState]] = {
    MigrationState.PENDING: frozenset({MigrationState.EVALUATING}),
    MigrationState.EVALUATING: frozenset({MigrationState.PASSED, MigrationState.FAILED}),
    MigrationState.PASSED: frozenset({MigrationState.OVERRIDDEN}),
    MigrationState.FAILED: frozenset(),
    MigrationState.OVERRIDDEN: frozenset(),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MigrationCheck:
    """Result of a single migration conformance check."""
    check_id: str
    name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MigrationCheck:
        return cls(**data)


@dataclass
class MigrationGateConfig:
    """Configuration for a migration conformance gate."""
    gate_id: str = ""
    required_checks: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.gate_id:
            self.gate_id = _generate_id()
        # Validate required_checks
        for check in self.required_checks:
            if check not in ALL_CHECKS:
                raise InvalidCheckError(
                    f"Unknown check {check!r}. Valid: {sorted(ALL_CHECKS)}"
                )
        self.required_checks = tuple(sorted(set(self.required_checks)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "required_checks": list(self.required_checks),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MigrationGateConfig:
        return cls(
            gate_id=data.get("gate_id", ""),
            required_checks=tuple(data.get("required_checks", [])),
            metadata=data.get("metadata", {}),
        )


@dataclass
class MigrationGateResult:
    """Result of a migration conformance gate evaluation."""
    gate_id: str
    state: str  # MigrationState value
    passed: bool
    checks: List[MigrationCheck] = field(default_factory=list)
    source_bundle_id: str = ""
    target_bundle_id: str = ""
    source_hash: str = ""
    target_hash: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "state": self.state,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "source_bundle_id": self.source_bundle_id,
            "target_bundle_id": self.target_bundle_id,
            "source_hash": self.source_hash,
            "target_hash": self.target_hash,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MigrationGateResult:
        return cls(
            gate_id=data.get("gate_id", ""),
            state=data.get("state", MigrationState.PENDING.value),
            passed=data.get("passed", False),
            checks=[MigrationCheck.from_dict(c) for c in data.get("checks", [])],
            source_bundle_id=data.get("source_bundle_id", ""),
            target_bundle_id=data.get("target_bundle_id", ""),
            source_hash=data.get("source_hash", ""),
            target_hash=data.get("target_hash", ""),
            timestamp=data.get("timestamp", ""),
            metadata=data.get("metadata", {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> MigrationGateResult:
        data = json.loads(json_str)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _collect_refs_in_object(obj: Dict[str, Any]) -> List[str]:
    """Recursively collect all ai:// references from an object dict."""
    refs: List[str] = []
    if isinstance(obj, dict):
        for value in obj.values():
            if isinstance(value, str) and is_object_ref(value):
                refs.append(value)
            elif isinstance(value, (dict, list)):
                refs.extend(_collect_refs_in_object(value))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str) and is_object_ref(item):
                refs.append(item)
            elif isinstance(item, (dict, list)):
                refs.extend(_collect_refs_in_object(item))
    return refs


def _make_mapping_lookup(
    mapping: Optional[Dict[str, str]],
) -> Dict[str, str]:
    """Normalize a ref mapping and add identity mappings for all refs already in canonical form."""
    result: Dict[str, str] = {}
    if mapping:
        for k, v in mapping.items():
            result[k] = v
    return result


# ---------------------------------------------------------------------------
# MigrationConformanceGate
# ---------------------------------------------------------------------------


class MigrationConformanceGate:
    """Verifies that migrations preserve object identity, refs, hashes,
    authority, proofs, and events.

    Usage::

        gate = MigrationConformanceGate(config)
        result = gate.evaluate(source_bundle, target_bundle, policy="allow")
        if result.passed:
            gate.accept(policy="allow")  # transitions to PASSED
        else:
            gate.override_decision(reason="manual override", policy="allow")
    """

    def __init__(
        self,
        config: Optional[MigrationGateConfig] = None,
    ) -> None:
        """Initialize the gate.

        Args:
            config: Configuration specifying which checks to run.
                   If None, runs all checks.
        """
        if config is None:
            config = MigrationGateConfig(
                required_checks=tuple(sorted(ALL_CHECKS)),
            )
        self._config = config
        self._state: MigrationState = MigrationState.PENDING
        self._last_result: Optional[MigrationGateResult] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> str:
        """Current state of the gate."""
        return self._state.value

    @property
    def config(self) -> MigrationGateConfig:
        """Return the current configuration."""
        return self._config

    def evaluate(
        self,
        source_bundle: AINativeBundle,
        target_bundle: AINativeBundle,
        mapping: Optional[Dict[str, str]] = None,
        policy: Any = None,
        events: Optional[List[Dict[str, Any]]] = None,
    ) -> MigrationGateResult:
        """Run all configured checks and return a result.

        The gate transitions from PENDING to EVALUATING, then stays in
        EVALUATING until ``accept()`` or ``reject()`` is called.

        Args:
            source_bundle: The bundle before migration.
            target_bundle: The bundle after migration.
            mapping: Optional ref-to-ref mapping (source_ref -> target_ref).
            policy: Policy/capability/proof input (required when enforcement
                    is active).
            events: Optional list of event dicts (for event preservation check).

        Returns:
            MigrationGateResult with individual check results.

        Raises:
            InvalidStateError: If called from a non-PENDING state.
            PolicyRequiredError: If policy enforcement is active and policy
                                 is None.
        """
        _require_policy(policy, "evaluate_migration")
        self._require_state({MigrationState.PENDING})
        self._state = MigrationState.EVALUATING

        checks: List[MigrationCheck] = []
        source_hash = bundle_hash(source_bundle)
        target_hash = bundle_hash(target_bundle)
        mapping_lookup = _make_mapping_lookup(mapping)

        # Build identity mapping: every source ref maps to itself unless
        # explicitly overridden in mapping.
        for ref in source_bundle.objects:
            if ref not in mapping_lookup:
                mapping_lookup[ref] = ref

        # Run configured checks
        required = set(self._config.required_checks)

        if CHECK_OBJECT_IDENTITY in required:
            checks.append(self._check_object_identity(
                source_bundle, target_bundle, mapping_lookup,
            ))

        if CHECK_REF_INTEGRITY in required:
            checks.append(self._check_ref_integrity(
                target_bundle, source_bundle, mapping_lookup,
            ))

        if CHECK_HASH_CONSISTENCY in required:
            checks.append(self._check_hash_consistency(
                source_hash, target_hash, source_bundle, target_bundle,
            ))

        if CHECK_AUTHORITY_PRESERVATION in required:
            checks.append(self._check_authority_preservation(
                source_bundle, target_bundle, mapping_lookup,
            ))

        if CHECK_PROOF_PRESERVATION in required:
            checks.append(self._check_proof_preservation(
                source_bundle, target_bundle, mapping_lookup,
            ))

        if CHECK_EVENT_PRESERVATION in required:
            checks.append(self._check_event_preservation(
                source_bundle, target_bundle, mapping_lookup, events or [],
            ))

        all_passed = all(c.passed for c in checks)

        self._last_result = MigrationGateResult(
            gate_id=self._config.gate_id,
            state=MigrationState.EVALUATING.value,
            passed=all_passed,
            checks=checks,
            source_bundle_id=source_bundle.bundle_id,
            target_bundle_id=target_bundle.bundle_id,
            source_hash=source_hash,
            target_hash=target_hash,
            timestamp=_now_iso(),
            metadata={
                "mapping": mapping_lookup,
                "required_checks": list(self._config.required_checks),
            },
        )

        return self._last_result

    def accept(self, policy: Any = None) -> MigrationGateResult:
        """Accept the migration and transition to PASSED.

        Requires explicit policy input when enforcement is active.

        Raises:
            InvalidStateError: If called from a non-EVALUATING state.
            PolicyRequiredError: If policy is required but None.
            MigrationFailedError: If the last evaluation did not pass.
        """
        _require_policy(policy, "accept_migration")
        self._require_state({MigrationState.EVALUATING})
        if self._last_result is None:
            raise InvalidStateError("No evaluation result available; call evaluate() first")
        if not self._last_result.passed:
            raise MigrationFailedError(
                "Migration evaluation did not pass; cannot accept. "
                f"Failed checks: {[c.check_id for c in self._last_result.checks if not c.passed]}"
            )
        self._state = MigrationState.PASSED
        self._last_result.state = MigrationState.PASSED.value
        return self._last_result

    def reject(self) -> MigrationGateResult:
        """Reject the migration and transition to FAILED.

        No policy is required for rejection (it's the safe default).

        Raises:
            InvalidStateError: If called from a non-EVALUATING state.
        """
        self._require_state({MigrationState.EVALUATING})
        self._state = MigrationState.FAILED
        if self._last_result is not None:
            self._last_result.state = MigrationState.FAILED.value
            self._last_result.passed = False
        return self._last_result  # type: ignore[return-value]

    def override_decision(
        self,
        reason: str,
        policy: Any = None,
    ) -> MigrationGateResult:
        """Override a decision, transitioning from PASSED to OVERRIDDEN.

        This is a high-authority operation that requires explicit policy
        input.  The gate must be in PASSED state (i.e., the migration
        was accepted but then overridden).

        Args:
            reason: Human-readable reason for the override.
            policy: Required policy input.

        Raises:
            InvalidStateError: If called from a non-PASSED state.
            PolicyRequiredError: If policy is required but None.
        """
        _require_policy(policy, "override_migration_decision")
        self._require_state({MigrationState.PASSED})
        self._state = MigrationState.OVERRIDDEN
        if self._last_result is not None:
            self._last_result.state = MigrationState.OVERRIDDEN.value
            self._last_result.metadata["override_reason"] = reason
            self._last_result.metadata["overridden_at"] = _now_iso()
        return self._last_result  # type: ignore[return-value]

    def get_result(self) -> Optional[MigrationGateResult]:
        """Return the last evaluation result, or None."""
        return self._last_result

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the gate state."""
        return {
            "state": self._state.value,
            "config": self._config.to_dict(),
            "last_result": self._last_result.to_dict() if self._last_result else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MigrationConformanceGate:
        config = MigrationGateConfig.from_dict(data.get("config", {}))
        gate = cls(config=config)
        gate._state = MigrationState(data.get("state", MigrationState.PENDING.value))
        result_data = data.get("last_result")
        if result_data is not None:
            gate._last_result = MigrationGateResult.from_dict(result_data)
        return gate

    def to_json(self) -> str:
        """Serialize gate state to JSON."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> MigrationConformanceGate:
        data = json.loads(json_str)
        return cls.from_dict(data)

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_object_identity(
        self,
        source: AINativeBundle,
        target: AINativeBundle,
        mapping: Dict[str, str],
    ) -> MigrationCheck:
        """Verify every source object ref has a corresponding target object."""
        missing: List[str] = []
        for src_ref in source.objects:
            target_ref = mapping.get(src_ref, src_ref)
            if target_ref not in target.objects:
                missing.append(f"src={src_ref} -> mapped={target_ref}")

        if missing:
            return MigrationCheck(
                check_id=CHECK_OBJECT_IDENTITY,
                name="Object Identity",
                passed=False,
                details={"missing_refs": missing, "mapping": mapping},
                error=f"Missing {len(missing)} object(s) in target",
            )

        return MigrationCheck(
            check_id=CHECK_OBJECT_IDENTITY,
            name="Object Identity",
            passed=True,
            details={"mapped_refs": len(mapping)},
        )

    def _check_ref_integrity(
        self,
        target: AINativeBundle,
        source: AINativeBundle,
        mapping: Dict[str, str],
    ) -> MigrationCheck:
        """Verify all internal ai:// refs in target objects point to valid
        objects (either in target, source, or externally declared)."""
        # Build reverse mapping: target_ref -> source_ref
        reverse_mapping: Dict[str, str] = {v: k for k, v in mapping.items()}

        # Collect all target refs
        target_refs = set(target.objects.keys())

        # Also allow refs to objects in source that are mapped
        allowed_refs = target_refs | set(mapping.keys()) | set(mapping.values())

        dangling: List[Dict[str, str]] = []
        for target_ref, obj_data in target.objects.items():
            refs_in_obj = _collect_refs_in_object(obj_data)
            for ref in refs_in_obj:
                if ref not in allowed_refs:
                    dangling.append({
                        "container": target_ref,
                        "dangling_ref": ref,
                    })

        if dangling:
            return MigrationCheck(
                check_id=CHECK_REF_INTEGRITY,
                name="Ref Integrity",
                passed=False,
                details={"dangling_refs": dangling},
                error=f"{len(dangling)} dangling reference(s) in target objects",
            )

        return MigrationCheck(
            check_id=CHECK_REF_INTEGRITY,
            name="Ref Integrity",
            passed=True,
            details={"checked_refs": len(target.objects)},
        )

    def _check_hash_consistency(
        self,
        source_hash: str,
        target_hash: str,
        source: AINativeBundle,
        target: AINativeBundle,
    ) -> MigrationCheck:
        """Verify that hashes are consistent.

        If the bundles have the same set of object refs (after mapping),
        the hash should be identical.  Otherwise, a hash change must be
        accounted for (simply noted in details).
        """
        # Compare object ref sets
        source_refs = set(source.objects.keys())
        target_refs = set(target.objects.keys())
        # Check if the ref sets are the same (considering that target could
        # have the same refs after mapping)
        if source_refs == target_refs:
            # Same refs: hashes should match
            if source_hash != target_hash:
                return MigrationCheck(
                    check_id=CHECK_HASH_CONSISTENCY,
                    name="Hash Consistency",
                    passed=False,
                    details={
                        "source_hash": source_hash,
                        "target_hash": target_hash,
                        "note": "Same ref set but different hash; data may have changed unexpectedly",
                    },
                    error="Hashes differ for same object ref set",
                )
            return MigrationCheck(
                check_id=CHECK_HASH_CONSISTENCY,
                name="Hash Consistency",
                passed=True,
                details={"hash": source_hash, "note": "Hashes match for identical ref sets"},
            )

        # Different ref sets: hash change is expected, but note it
        return MigrationCheck(
            check_id=CHECK_HASH_CONSISTENCY,
            name="Hash Consistency",
            passed=True,
            details={
                "source_hash": source_hash,
                "target_hash": target_hash,
                "source_refs": sorted(source_refs),
                "target_refs": sorted(target_refs),
                "note": "Ref sets differ; hash change is expected",
            },
        )

    def _check_authority_preservation(
        self,
        source: AINativeBundle,
        target: AINativeBundle,
        mapping: Dict[str, str],
    ) -> MigrationCheck:
        """Verify that capability and principal refs in source are present
        (or mapped) in target."""
        # Collect all capability and principal refs from source
        source_auth_refs: set[str] = set()
        for ref, obj_data in source.objects.items():
            try:
                parsed = parse_object_ref(ref)
            except Exception:
                continue
            if parsed.kind in ("capability", "principal"):
                source_auth_refs.add(ref)
            # Also check within objects for catted authority refs
            obj_refs = _collect_refs_in_object(obj_data)
            for r in obj_refs:
                try:
                    r_parsed = parse_object_ref(r)
                except Exception:
                    continue
                if r_parsed.kind in ("capability", "principal"):
                    source_auth_refs.add(r)

        # Check each is present in target (via mapping)
        missing: List[str] = []
        for auth_ref in source_auth_refs:
            mapped = mapping.get(auth_ref, auth_ref)
            if mapped not in target.objects:
                # Check if the ref itself is in target objects
                found = False
                for t_ref in target.objects:
                    try:
                        t_parsed = parse_object_ref(t_ref)
                    except Exception:
                        continue
                    if t_parsed.kind in ("capability", "principal"):
                        if t_ref == mapped:
                            found = True
                            break
                if not found:
                    missing.append(f"src={auth_ref} mapped={mapped}")

        if missing:
            return MigrationCheck(
                check_id=CHECK_AUTHORITY_PRESERVATION,
                name="Authority Preservation",
                passed=False,
                details={"missing_authority_refs": missing},
                error=f"{len(missing)} authority ref(s) not found in target",
            )

        return MigrationCheck(
            check_id=CHECK_AUTHORITY_PRESERVATION,
            name="Authority Preservation",
            passed=True,
            details={"authority_refs_count": len(source_auth_refs)},
        )

    def _check_proof_preservation(
        self,
        source: AINativeBundle,
        target: AINativeBundle,
        mapping: Dict[str, str],
    ) -> MigrationCheck:
        """Verify that proof objects in source are preserved in target with
        the same claim and state."""
        issues: List[Dict[str, Any]] = []

        for ref, obj_data in source.objects.items():
            try:
                parsed = parse_object_ref(ref)
            except Exception:
                continue
            if parsed.kind != "proof":
                continue

            mapped_ref = mapping.get(ref, ref)
            target_data = target.objects.get(mapped_ref)
            if target_data is None:
                issues.append({
                    "source_ref": ref,
                    "mapped_ref": mapped_ref,
                    "problem": "Proof not found in target",
                })
                continue

            # Compare key fields
            for field in ("claim", "state", "confidence"):
                src_val = obj_data.get(field)
                tgt_val = target_data.get(field)
                if src_val != tgt_val:
                    issues.append({
                        "source_ref": ref,
                        "mapped_ref": mapped_ref,
                        "field": field,
                        "source_value": src_val,
                        "target_value": tgt_val,
                    })

        if issues:
            return MigrationCheck(
                check_id=CHECK_PROOF_PRESERVATION,
                name="Proof Preservation",
                passed=False,
                details={"issues": issues},
                error=f"{len(issues)} proof preservation issue(s)",
            )

        # Count how many proofs were checked
        proof_count = sum(
            1 for ref in source.objects
            if ref.startswith("ai://proof/") or "proof" in ref
        )

        return MigrationCheck(
            check_id=CHECK_PROOF_PRESERVATION,
            name="Proof Preservation",
            passed=True,
            details={"proofs_checked": proof_count},
        )

    def _check_event_preservation(
        self,
        source: AINativeBundle,
        target: AINativeBundle,
        mapping: Dict[str, str],
        events: List[Dict[str, Any]],
    ) -> MigrationCheck:
        """Verify that events referencing migrated objects are preserved.

        If no events are provided, this check passes vacuously.
        Any event with an object_ref matching a source ref should have
        a corresponding event referencing the mapped target ref.
        """
        if not events:
            return MigrationCheck(
                check_id=CHECK_EVENT_PRESERVATION,
                name="Event Preservation",
                passed=True,
                details={"note": "No events provided; vacuously passed"},
            )

        # Collect source object refs
        source_refs = set(source.objects.keys())

        # Find events that reference source objects
        source_events = [
            e for e in events
            if e.get("object_ref", "") in source_refs
        ]

        if not source_events:
            return MigrationCheck(
                check_id=CHECK_EVENT_PRESERVATION,
                name="Event Preservation",
                passed=True,
                details={"note": "No events reference source objects"},
            )

        # For each source event, check there's a corresponding event
        # referencing the mapped target ref
        missing: List[Dict[str, Any]] = []
        for se in source_events:
            src_ref = se.get("object_ref", "")
            mapped_ref = mapping.get(src_ref, src_ref)
            found = any(
                e.get("object_ref") == mapped_ref
                for e in events
            )
            if not found:
                missing.append({
                    "event_id": se.get("event_id", "?"),
                    "source_ref": src_ref,
                    "mapped_ref": mapped_ref,
                })

        if missing:
            return MigrationCheck(
                check_id=CHECK_EVENT_PRESERVATION,
                name="Event Preservation",
                passed=False,
                details={"missing_events": missing},
                error=f"{len(missing)} event(s) not found for mapped refs",
            )

        return MigrationCheck(
            check_id=CHECK_EVENT_PRESERVATION,
            name="Event Preservation",
            passed=True,
            details={"events_checked": len(source_events)},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_state(self, allowed: set[MigrationState]) -> None:
        if self._state not in allowed:
            raise InvalidStateError(
                f"Expected state in {[s.value for s in allowed]}, "
                f"got {self._state.value}"
            )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def verify_migration(
    source_bundle: AINativeBundle,
    target_bundle: AINativeBundle,
    mapping: Optional[Dict[str, str]] = None,
    required_checks: Optional[List[str]] = None,
    policy: Any = None,
    events: Optional[List[Dict[str, Any]]] = None,
    auto_accept: bool = False,
) -> MigrationGateResult:
    """Convenience function to run migration conformance verification.

    Args:
        source_bundle: The bundle before migration.
        target_bundle: The bundle after migration.
        mapping: Optional ref-to-ref mapping (source_ref -> target_ref).
        required_checks: Checks to run (defaults to all).
        policy: Policy/capability/proof input.
        events: Optional events for event preservation check.
        auto_accept: If True, automatically accept if all checks pass.

    Returns:
        MigrationGateResult.
    """
    checks = tuple(required_checks) if required_checks else tuple(sorted(ALL_CHECKS))
    config = MigrationGateConfig(required_checks=checks)
    gate = MigrationConformanceGate(config)
    result = gate.evaluate(source_bundle, target_bundle, mapping=mapping,
                           policy=policy, events=events)
    if auto_accept and result.passed:
        gate.accept(policy=policy)
        return gate.get_result()  # type: ignore[return-value]
    return result

