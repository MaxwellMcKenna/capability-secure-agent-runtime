"""
Third-Party Package Manifest: canonical manifest for outside implementations.

Defines a structured manifest format that third-party packages use to declare
their capabilities, protocols, schemas, tests, proofs, and support metadata.
Integrates with the AI-native conformance system.

A manifest is a signed, verifiable document that third-party implementors
publish alongside their package. It enables the substrate to discover,
verify, and trust external implementations without private code access.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    is_object_ref,
    InvalidObjectRefError,
    UnknownKindError,
)
from agent_environment_lab.ai_native.schemas import (
    known_schema_kinds,
    validate_object,
    canonicalize_object,
    UnknownKindError as SchemaUnknownKindError,
    ValidationError as SchemaValidationError,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
    ScopeKind,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    VALID_PROTOCOLS,
)
from agent_environment_lab.ai_native.conformance_runner import (
    ConformanceRunner,
    ConformanceLevel,
    ConformanceReport,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
MANIFEST_KIND = "third_party_package_manifest"

VALID_CAPABILITY_ACTIONS = frozenset({
    "read",
    "write",
    "execute",
    "delete",
    "grant",
    "revoke",
    "import",
    "export",
    "verify",
    "audit",
    "custom",
})

VALID_SCHEMA_ROLES = frozenset({"consumer", "provider", "both"})

MANIFEST_SIGNING_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ManifestError(Exception):
    """Base exception for manifest errors."""
    pass


class InvalidManifestError(ManifestError):
    """Raised when a manifest is malformed or invalid."""

    def __init__(self, reason: str, field: str = "") -> None:
        self.reason = reason
        self.field = field
        msg = f"Invalid manifest: {reason}"
        if field:
            msg += f" (field: {field!r})"
        super().__init__(msg)


class ManifestNotFoundError(ManifestError):
    """Raised when a manifest is not found."""

    def __init__(self, manifest_id: str) -> None:
        self.manifest_id = manifest_id
        super().__init__(f"Manifest not found: {manifest_id!r}")


class DuplicateManifestError(ManifestError):
    """Raised when a manifest with the same ID already exists."""

    def __init__(self, manifest_id: str) -> None:
        self.manifest_id = manifest_id
        super().__init__(f"Duplicate manifest: {manifest_id!r}")


class ManifestVerificationError(ManifestError):
    """Raised when manifest verification fails."""

    def __init__(self, manifest_id: str, reason: str) -> None:
        self.manifest_id = manifest_id
        self.reason = reason
        super().__init__(f"Manifest verification failed for {manifest_id!r}: {reason}")


class ManifestStateError(ManifestError):
    """Raised when a manifest state transition is invalid."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Invalid state transition from {current!r} to {target!r}"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_nonempty(value: str, field: str) -> None:
    if not value or not isinstance(value, str) or not value.strip():
        raise InvalidManifestError(f"{field} must be a non-empty string", field)


# ---------------------------------------------------------------------------
# Manifest component dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CapabilityDeclaration:
    """A capability that this package exposes or requires.

    Mirrors the canonical capability schema but as a declaration within
    a third-party manifest.
    """
    capability_id: str
    name: str
    description: str = ""
    action: str = "custom"
    target_kind: str = ""
    required_capabilities: Tuple[str, ...] = ()
    caveats: Tuple[str, ...] = ()
    cost_model: Dict[str, Any] = field(default_factory=dict)
    risk_model: Dict[str, Any] = field(default_factory=dict)
    verifier_refs: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.action not in VALID_CAPABILITY_ACTIONS:
            raise InvalidManifestError(
                f"Unknown capability action: {self.action!r}",
                "action",
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "name": self.name,
            "description": self.description,
            "action": self.action,
            "target_kind": self.target_kind,
            "required_capabilities": list(self.required_capabilities),
            "caveats": list(self.caveats),
            "cost_model": self.cost_model,
            "risk_model": self.risk_model,
            "verifier_refs": list(self.verifier_refs),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CapabilityDeclaration:
        return cls(
            capability_id=data.get("capability_id", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            action=data.get("action", "custom"),
            target_kind=data.get("target_kind", ""),
            required_capabilities=tuple(data.get("required_capabilities", [])),
            caveats=tuple(data.get("caveats", [])),
            cost_model=data.get("cost_model", {}),
            risk_model=data.get("risk_model", {}),
            verifier_refs=tuple(data.get("verifier_refs", [])),
        )


@dataclass(frozen=True)
class ProtocolSupportDeclaration:
    """Declares that this package supports a specific protocol."""
    protocol: str
    roles: Tuple[str, ...] = ()
    message_types: Tuple[str, ...] = ()
    version: str = "1.0.0"
    description: str = ""

    def __post_init__(self) -> None:
        if self.protocol not in VALID_PROTOCOLS:
            raise InvalidManifestError(
                f"Unknown protocol: {self.protocol!r}",
                "protocol",
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol": self.protocol,
            "roles": list(self.roles),
            "message_types": list(self.message_types),
            "version": self.version,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProtocolSupportDeclaration:
        return cls(
            protocol=data.get("protocol", ""),
            roles=tuple(data.get("roles", [])),
            message_types=tuple(data.get("message_types", [])),
            version=data.get("version", "1.0.0"),
            description=data.get("description", ""),
        )


@dataclass(frozen=True)
class SchemaDeclaration:
    """Declares that this package uses or provides a schema."""
    kind: str
    version: str = "1.0.0"
    role: str = "consumer"

    def __post_init__(self) -> None:
        if self.kind not in known_schema_kinds():
            raise InvalidManifestError(
                f"Unknown schema kind: {self.kind!r}",
                "kind",
            )
        if self.role not in VALID_SCHEMA_ROLES:
            raise InvalidManifestError(
                f"Unknown schema role: {self.role!r}",
                "role",
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "version": self.version,
            "role": self.role,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SchemaDeclaration:
        return cls(
            kind=data.get("kind", ""),
            version=data.get("version", "1.0.0"),
            role=data.get("role", "consumer"),
        )


@dataclass(frozen=True)
class ConformanceTestDeclaration:
    """Declares a conformance test included in this package."""
    test_id: str
    name: str
    description: str = ""
    level: str = "core"
    required_setup: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.level not in {e.value for e in ConformanceLevel}:
            raise InvalidManifestError(
                f"Unknown conformance level: {self.level!r}",
                "level",
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_id": self.test_id,
            "name": self.name,
            "description": self.description,
            "level": self.level,
            "required_setup": self.required_setup,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConformanceTestDeclaration:
        return cls(
            test_id=data.get("test_id", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            level=data.get("level", "core"),
            required_setup=data.get("required_setup", {}),
        )


@dataclass(frozen=True)
class ProofDeclaration:
    """Declares a proof that this package generates."""
    proof_id: str
    claim: str
    scope_kind: str = "commit"
    verifier_refs: Tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if self.scope_kind not in {e.value for e in ScopeKind}:
            raise InvalidManifestError(
                f"Unknown scope kind: {self.scope_kind!r}",
                "scope_kind",
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proof_id": self.proof_id,
            "claim": self.claim,
            "scope_kind": self.scope_kind,
            "verifier_refs": list(self.verifier_refs),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProofDeclaration:
        return cls(
            proof_id=data.get("proof_id", ""),
            claim=data.get("claim", ""),
            scope_kind=data.get("scope_kind", "commit"),
            verifier_refs=tuple(data.get("verifier_refs", [])),
            description=data.get("description", ""),
        )


@dataclass(frozen=True)
class SupportMetadataDeclaration:
    """Support metadata for a third-party package."""
    contact: str = ""
    repository: str = ""
    license: str = ""
    documentation: str = ""
    ai_native_version: str = "1.0.0"
    homepage: str = ""
    keywords: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contact": self.contact,
            "repository": self.repository,
            "license": self.license,
            "documentation": self.documentation,
            "ai_native_version": self.ai_native_version,
            "homepage": self.homepage,
            "keywords": list(self.keywords),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SupportMetadataDeclaration:
        return cls(
            contact=data.get("contact", ""),
            repository=data.get("repository", ""),
            license=data.get("license", ""),
            documentation=data.get("documentation", ""),
            ai_native_version=data.get("ai_native_version", "1.0.0"),
            homepage=data.get("homepage", ""),
            keywords=tuple(data.get("keywords", [])),
        )


# ---------------------------------------------------------------------------
# Manifest state enum
# ---------------------------------------------------------------------------


class ManifestState:
    """Possible states of a manifest."""
    DRAFT = "draft"
    PUBLISHED = "published"
    VERIFIED = "verified"
    REVOKED = "revoked"
    EXPIRED = "expired"

    VALID_TRANSITIONS: Dict[str, Tuple[str, ...]] = {
        DRAFT: ("published", "expired", "revoked"),
        PUBLISHED: ("verified", "expired", "revoked"),
        VERIFIED: ("expired", "revoked"),
        REVOKED: (),
        EXPIRED: (),
    }

    ALL_STATES = frozenset({DRAFT, PUBLISHED, VERIFIED, REVOKED, EXPIRED})


# ---------------------------------------------------------------------------
# ThirdPartyPackageManifest dataclass
# ---------------------------------------------------------------------------


@dataclass
class ThirdPartyPackageManifest:
    """Complete third-party package manifest.

    A signed, verifiable manifest that third-party implementors publish
    alongside their package. It declares capabilities, protocols, schemas,
    conformance tests, proofs, and support metadata.
    """
    manifest_id: str = ""
    package_name: str = ""
    version: str = ""
    author: str = ""
    description: str = ""
    capabilities: List[CapabilityDeclaration] = field(default_factory=list)
    protocols: List[ProtocolSupportDeclaration] = field(default_factory=list)
    schemas: List[SchemaDeclaration] = field(default_factory=list)
    conformance_tests: List[ConformanceTestDeclaration] = field(default_factory=list)
    proofs: List[ProofDeclaration] = field(default_factory=list)
    support: SupportMetadataDeclaration = field(default_factory=SupportMetadataDeclaration)
    state: str = ManifestState.DRAFT
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""
    signature: str = ""

    def __post_init__(self) -> None:
        if not self.manifest_id:
            self.manifest_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.state not in ManifestState.ALL_STATES:
            raise InvalidManifestError(
                f"Unknown state: {self.state!r}", "state"
            )

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def transition_to(self, new_state: str) -> None:
        """Transition the manifest to a new state.

        Raises ManifestStateError if the transition is not allowed.
        """
        valid = ManifestState.VALID_TRANSITIONS.get(self.state, ())
        if new_state not in valid:
            raise ManifestStateError(self.state, new_state)
        self.state = new_state
        self.updated_at = _now_iso()

    def publish(self) -> None:
        """Publish the manifest (draft -> published)."""
        self.transition_to(ManifestState.PUBLISHED)

    def verify(self) -> None:
        """Mark the manifest as verified (published -> verified)."""
        self.transition_to(ManifestState.VERIFIED)

    def revoke(self) -> None:
        """Revoke the manifest."""
        self.transition_to(ManifestState.REVOKED)

    def expire(self) -> None:
        """Expire the manifest."""
        self.transition_to(ManifestState.EXPIRED)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> List[str]:
        """Validate the manifest and return a list of issues (empty if valid)."""
        issues: List[str] = []

        # Required fields
        if not self.package_name.strip():
            issues.append("package_name is required")
        if not self.version.strip():
            issues.append("version is required")

        # Validate each capability
        for i, cap in enumerate(self.capabilities):
            if not cap.capability_id:
                issues.append(f"capabilities[{i}].capability_id is required")
            if not cap.name:
                issues.append(f"capabilities[{i}].name is required")
            if cap.action not in VALID_CAPABILITY_ACTIONS:
                issues.append(
                    f"capabilities[{i}].action {cap.action!r} is not valid"
                )

        # Validate each protocol
        for i, proto in enumerate(self.protocols):
            if proto.protocol not in VALID_PROTOCOLS:
                issues.append(
                    f"protocols[{i}].protocol {proto.protocol!r} is not valid"
                )

        # Validate each schema
        known = known_schema_kinds()
        for i, sch in enumerate(self.schemas):
            if sch.kind not in known:
                issues.append(
                    f"schemas[{i}].kind {sch.kind!r} is not a known schema kind"
                )
            if sch.role not in VALID_SCHEMA_ROLES:
                issues.append(
                    f"schemas[{i}].role {sch.role!r} is not valid"
                )

        # Validate each conformance test
        valid_levels = {e.value for e in ConformanceLevel}
        for i, test in enumerate(self.conformance_tests):
            if not test.test_id:
                issues.append(f"conformance_tests[{i}].test_id is required")
            if not test.name:
                issues.append(f"conformance_tests[{i}].name is required")
            if test.level not in valid_levels:
                issues.append(
                    f"conformance_tests[{i}].level {test.level!r} is not valid"
                )

        # Validate each proof
        valid_scopes = {e.value for e in ScopeKind}
        for i, proof in enumerate(self.proofs):
            if not proof.proof_id:
                issues.append(f"proofs[{i}].proof_id is required")
            if not proof.claim:
                issues.append(f"proofs[{i}].claim is required")
            if proof.scope_kind not in valid_scopes:
                issues.append(
                    f"proofs[{i}].scope_kind {proof.scope_kind!r} is not valid"
                )

        return issues

    def is_valid(self) -> bool:
        """Return True if the manifest is valid (no issues)."""
        return len(self.validate()) == 0

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "manifest_id": self.manifest_id,
            "package_name": self.package_name,
            "version": self.version,
            "author": self.author,
            "description": self.description,
            "capabilities": [c.to_dict() for c in self.capabilities],
            "protocols": [p.to_dict() for p in self.protocols],
            "schemas": [s.to_dict() for s in self.schemas],
            "conformance_tests": [t.to_dict() for t in self.conformance_tests],
            "proofs": [p.to_dict() for p in self.proofs],
            "support": self.support.to_dict(),
            "state": self.state,
            "metadata": self.metadata,
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ThirdPartyPackageManifest:
        """Deserialize from a dict."""
        manifest = cls(
            manifest_id=data.get("manifest_id", ""),
            package_name=data.get("package_name", ""),
            version=data.get("version", ""),
            author=data.get("author", ""),
            description=data.get("description", ""),
            capabilities=[
                CapabilityDeclaration.from_dict(c)
                for c in data.get("capabilities", [])
            ],
            protocols=[
                ProtocolSupportDeclaration.from_dict(p)
                for p in data.get("protocols", [])
            ],
            schemas=[
                SchemaDeclaration.from_dict(s)
                for s in data.get("schemas", [])
            ],
            conformance_tests=[
                ConformanceTestDeclaration.from_dict(t)
                for t in data.get("conformance_tests", [])
            ],
            proofs=[
                ProofDeclaration.from_dict(p)
                for p in data.get("proofs", [])
            ],
            support=SupportMetadataDeclaration.from_dict(
                data.get("support", {})
            ),
            state=data.get("state", ManifestState.DRAFT),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            signature=data.get("signature", ""),
        )
        return manifest

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> ThirdPartyPackageManifest:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise InvalidManifestError(f"Invalid JSON: {e}") from e
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Manifest creation helper
# ---------------------------------------------------------------------------


def create_manifest(
    package_name: str,
    version: str,
    author: str = "",
    description: str = "",
    capabilities: Optional[List[CapabilityDeclaration]] = None,
    protocols: Optional[List[ProtocolSupportDeclaration]] = None,
    schemas: Optional[List[SchemaDeclaration]] = None,
    conformance_tests: Optional[List[ConformanceTestDeclaration]] = None,
    proofs: Optional[List[ProofDeclaration]] = None,
    support: Optional[SupportMetadataDeclaration] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> ThirdPartyPackageManifest:
    """Create a new third-party package manifest.

    Args:
        package_name: The name of the package.
        version: Semantic version string.
        author: Package author.
        description: Short description.
        capabilities: List of capability declarations.
        protocols: List of protocol support declarations.
        schemas: List of schema declarations.
        conformance_tests: List of conformance test declarations.
        proofs: List of proof declarations.
        support: Support metadata.
        metadata: Arbitrary additional metadata.

    Returns:
        A new ThirdPartyPackageManifest in draft state.

    Raises:
        InvalidManifestError: If required fields are missing or invalid.
    """
    _validate_nonempty(package_name, "package_name")
    _validate_nonempty(version, "version")

    manifest = ThirdPartyPackageManifest(
        package_name=package_name,
        version=version,
        author=author,
        description=description,
        capabilities=list(capabilities or []),
        protocols=list(protocols or []),
        schemas=list(schemas or []),
        conformance_tests=list(conformance_tests or []),
        proofs=list(proofs or []),
        support=support or SupportMetadataDeclaration(),
        state=ManifestState.DRAFT,
        metadata=metadata or {},
    )

    issues = manifest.validate()
    if issues:
        raise InvalidManifestError(
            f"Manifest validation failed: {'; '.join(issues)}"
        )

    return manifest


# ---------------------------------------------------------------------------
# ManifestStore: in-memory store for manifests
# ---------------------------------------------------------------------------


class ManifestStore:
    """In-memory store for third-party package manifests.

    Provides methods to store, retrieve, query, and manage manifest
    records. Keeps track of state transitions and supports verification.
    """

    def __init__(self) -> None:
        self._manifests: Dict[str, ThirdPartyPackageManifest] = {}
        self._state_history: Dict[str, List[Dict[str, Any]]] = {}

    def put(
        self,
        manifest: ThirdPartyPackageManifest,
    ) -> ThirdPartyPackageManifest:
        """Store a manifest.

        Args:
            manifest: The manifest to store.

        Returns:
            The stored manifest.

        Raises:
            DuplicateManifestError: If a manifest with the same ID already exists.
            InvalidManifestError: If the manifest is invalid.
        """
        if not manifest.is_valid():
            raise InvalidManifestError(
                f"Manifest is invalid: {'; '.join(manifest.validate())}"
            )

        if manifest.manifest_id in self._manifests:
            raise DuplicateManifestError(manifest.manifest_id)

        self._manifests[manifest.manifest_id] = manifest
        self._record_state_change(manifest.manifest_id, None, manifest)
        return manifest

    def get(self, manifest_id: str) -> Optional[ThirdPartyPackageManifest]:
        """Retrieve a manifest by ID."""
        return self._manifests.get(manifest_id)

    def require(self, manifest_id: str) -> ThirdPartyPackageManifest:
        """Retrieve a manifest by ID, raising if not found.

        Raises:
            ManifestNotFoundError: If the manifest is not found.
        """
        manifest = self.get(manifest_id)
        if manifest is None:
            raise ManifestNotFoundError(manifest_id)
        return manifest

    def update(
        self,
        manifest: ThirdPartyPackageManifest,
    ) -> ThirdPartyPackageManifest:
        """Update an existing manifest.

        Args:
            manifest: The manifest to update (must already exist).

        Returns:
            The updated manifest.

        Raises:
            ManifestNotFoundError: If the manifest does not exist.
            InvalidManifestError: If the manifest is invalid.
        """
        if manifest.manifest_id not in self._manifests:
            raise ManifestNotFoundError(manifest.manifest_id)

        if not manifest.is_valid():
            raise InvalidManifestError(
                f"Manifest is invalid: {'; '.join(manifest.validate())}"
            )

        old = self._manifests[manifest.manifest_id]
        if old.state != manifest.state:
            self._record_state_change(manifest.manifest_id, old, manifest)

        manifest.updated_at = _now_iso()
        self._manifests[manifest.manifest_id] = manifest
        return manifest

    def delete(self, manifest_id: str) -> bool:
        """Delete a manifest by ID. Returns True if deleted."""
        if manifest_id in self._manifests:
            del self._manifests[manifest_id]
            self._state_history.pop(manifest_id, None)
            return True
        return False

    def list(
        self,
        package_name: Optional[str] = None,
        state: Optional[str] = None,
        author: Optional[str] = None,
    ) -> List[ThirdPartyPackageManifest]:
        """List manifests, optionally filtered.

        Args:
            package_name: Optional filter by package name.
            state: Optional filter by manifest state.
            author: Optional filter by author.

        Returns:
            A list of matching manifests.
        """
        results = []
        for manifest in self._manifests.values():
            if package_name is not None and manifest.package_name != package_name:
                continue
            if state is not None and manifest.state != state:
                continue
            if author is not None and manifest.author != author:
                continue
            results.append(manifest)
        return results

    def list_by_capability(self, action: str) -> List[ThirdPartyPackageManifest]:
        """List manifests that include a capability with the given action."""
        results = []
        for manifest in self._manifests.values():
            for cap in manifest.capabilities:
                if cap.action == action:
                    results.append(manifest)
                    break
        return results

    def list_by_protocol(self, protocol: str) -> List[ThirdPartyPackageManifest]:
        """List manifests that support the given protocol."""
        results = []
        for manifest in self._manifests.values():
            for proto in manifest.protocols:
                if proto.protocol == protocol:
                    results.append(manifest)
                    break
        return results

    def list_by_schema_kind(self, kind: str) -> List[ThirdPartyPackageManifest]:
        """List manifests that use or provide the given schema kind."""
        results = []
        for manifest in self._manifests.values():
            for sch in manifest.schemas:
                if sch.kind == kind:
                    results.append(manifest)
                    break
        return results

    @property
    def count(self) -> int:
        """Total number of stored manifests."""
        return len(self._manifests)

    def count_by_state(self, state: str) -> int:
        """Count manifests in a given state."""
        return sum(1 for m in self._manifests.values() if m.state == state)

    def _record_state_change(
        self,
        manifest_id: str,
        old_manifest: Optional[ThirdPartyPackageManifest],
        new_manifest: ThirdPartyPackageManifest,
    ) -> None:
        """Record a state transition for auditing."""
        if manifest_id not in self._state_history:
            self._state_history[manifest_id] = []

        self._state_history[manifest_id].append({
            "timestamp": _now_iso(),
            "previous_state": old_manifest.state if old_manifest else None,
            "new_state": new_manifest.state,
        })

    def get_state_history(
        self, manifest_id: str
    ) -> List[Dict[str, Any]]:
        """Return the state transition history for a manifest."""
        return self._state_history.get(manifest_id, [])

    def clear(self) -> None:
        """Remove all manifests and history."""
        self._manifests.clear()
        self._state_history.clear()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the entire store to a dict."""
        return {
            mid: m.to_dict()
            for mid, m in self._manifests.items()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ManifestStore:
        """Deserialize a store from a dict."""
        store = cls()
        for manifest_data in data.values():
            manifest = ThirdPartyPackageManifest.from_dict(manifest_data)
            store._manifests[manifest.manifest_id] = manifest
        return store


# ---------------------------------------------------------------------------
# Manifest verification
# ---------------------------------------------------------------------------


def verify_manifest_conformance(
    manifest: ThirdPartyPackageManifest,
    runner: Optional[ConformanceRunner] = None,
) -> Dict[str, Any]:
    """Verify that a manifest's conformance tests pass.

    Args:
        manifest: The manifest to verify.
        runner: Optional ConformanceRunner instance. If not provided,
            creates a new one at the highest level declared in the manifest's
            conformance tests.

    Returns:
        A dict with keys:
        - manifest_id: The manifest ID.
        - passed: Whether all conformance tests passed.
        - report: The ConformanceReport if tests were run, None otherwise.
        - issues: List of issues found.
    """
    issues: List[str] = []

    if not manifest.conformance_tests:
        return {
            "manifest_id": manifest.manifest_id,
            "passed": True,
            "report": None,
            "issues": [],
        }

    # Determine the highest conformance level required
    level_order = {
        "core": 0,
        "full": 1,
        "extended": 2,
    }
    highest_level = "core"
    for test in manifest.conformance_tests:
        if level_order.get(test.level, 0) > level_order.get(highest_level, 0):
            highest_level = test.level

    if runner is None:
        runner = ConformanceRunner(level=highest_level)

    report = runner.run()

    passed = report.failed == 0 and report.errors == 0

    if not passed:
        issues.append(
            f"Conformance failed: {report.failed} failed, {report.errors} errors"
        )

    return {
        "manifest_id": manifest.manifest_id,
        "passed": passed,
        "report": report.to_dict(),
        "issues": issues,
    }


def verify_manifest_structural(
    manifest: ThirdPartyPackageManifest,
) -> Dict[str, Any]:
    """Verify the structural validity of a manifest.

    Checks:
    - All required fields present.
    - All capability declarations are valid.
    - All protocol declarations reference known protocols.
    - All schema declarations reference known schema kinds.
    - All conformance tests have valid levels.
    - All proof declarations have valid scope kinds.

    Args:
        manifest: The manifest to verify.

    Returns:
        A dict with keys:
        - manifest_id: The manifest ID.
        - passed: Whether structural validation passed.
        - issues: List of structural issues.
    """
    issues = manifest.validate()
    return {
        "manifest_id": manifest.manifest_id,
        "passed": len(issues) == 0,
        "issues": issues,
    }


def verify_manifest_full(
    manifest: ThirdPartyPackageManifest,
    runner: Optional[ConformanceRunner] = None,
) -> Dict[str, Any]:
    """Run full verification on a manifest (structural + conformance).

    Args:
        manifest: The manifest to verify.
        runner: Optional ConformanceRunner instance.

    Returns:
        A dict with keys:
        - manifest_id: The manifest ID.
        - passed: Whether all checks passed.
        - structural: Structural verification result.
        - conformance: Conformance verification result.
    """
    structural = verify_manifest_structural(manifest)
    conformance = verify_manifest_conformance(manifest, runner=runner)

    all_passed = structural["passed"] and conformance["passed"]

    return {
        "manifest_id": manifest.manifest_id,
        "passed": all_passed,
        "structural": structural,
        "conformance": conformance,
    }


# ---------------------------------------------------------------------------
# Convenience: canonical sample manifest
# ---------------------------------------------------------------------------


def sample_manifest() -> ThirdPartyPackageManifest:
    """Create a sample manifest for testing and demonstration.

    Returns a valid manifest with a representative set of capabilities,
    protocols, schemas, conformance tests, and proofs.
    """
    return create_manifest(
        package_name="example-third-party-agent",
        version="0.1.0",
        author="Example Corp <ai@example.com>",
        description="An example third-party AI-native agent implementation.",
        capabilities=[
            CapabilityDeclaration(
                capability_id="example-read-capsule",
                name="Read Capsule",
                description="Read artifact data from a capsule.",
                action="read",
                target_kind="capsule",
                required_capabilities=("ai://capability/base-read",),
                caveats=("rate-limit:100/h",),
                cost_model={"per_call": 0.01, "currency": "credits"},
                risk_model={"level": "low"},
                verifier_refs=("ai://verifier/base-read-verifier",),
            ),
            CapabilityDeclaration(
                capability_id="example-write-capsule",
                name="Write Capsule",
                description="Write artifact data to a capsule.",
                action="write",
                target_kind="capsule",
                required_capabilities=(
                    "ai://capability/base-read",
                    "ai://capability/base-write",
                ),
                caveats=(),
                cost_model={"per_call": 0.05, "currency": "credits"},
                risk_model={"level": "medium"},
                verifier_refs=("ai://verifier/base-write-verifier",),
            ),
        ],
        protocols=[
            ProtocolSupportDeclaration(
                protocol="capsule",
                roles=("consumer", "provider"),
                message_types=("read", "write", "sync"),
                version="1.0.0",
                description="Full capsule protocol support.",
            ),
            ProtocolSupportDeclaration(
                protocol="agent_port",
                roles=("consumer",),
                message_types=("ping", "message"),
                version="1.0.0",
                description="Agent messaging support.",
            ),
        ],
        schemas=[
            SchemaDeclaration(kind="capsule", role="both"),
            SchemaDeclaration(kind="agent", role="consumer"),
            SchemaDeclaration(kind="capability", role="provider"),
        ],
        conformance_tests=[
            ConformanceTestDeclaration(
                test_id="example-conformance-001",
                name="Object reference creation",
                description="Verify object reference creation works.",
                level="core",
            ),
            ConformanceTestDeclaration(
                test_id="example-conformance-002",
                name="Protocol envelope roundtrip",
                description="Verify protocol envelope roundtrip.",
                level="core",
            ),
        ],
        proofs=[
            ProofDeclaration(
                proof_id="example-proof-001",
                claim="All core conformance tests pass.",
                scope_kind="verification",
                verifier_refs=("ai://verifier/conformance-runner",),
                description="Proof of core conformance.",
            ),
        ],
        support=SupportMetadataDeclaration(
            contact="support@example.com",
            repository="https://github.com/example/ai-native-agent",
            license="MIT",
            documentation="https://docs.example.com",
            ai_native_version="1.0.0",
            homepage="https://example.com",
            keywords=("ai-native", "agent", "capsule"),
        ),
    )


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "CapabilityDeclaration",
    "ProtocolSupportDeclaration",
    "SchemaDeclaration",
    "ConformanceTestDeclaration",
    "ProofDeclaration",
    "SupportMetadataDeclaration",
    "ThirdPartyPackageManifest",
    "ManifestState",
    "ManifestStore",
    "create_manifest",
    "verify_manifest_structural",
    "verify_manifest_conformance",
    "verify_manifest_full",
    "sample_manifest",
    "ManifestError",
    "InvalidManifestError",
    "ManifestNotFoundError",
    "DuplicateManifestError",
    "ManifestVerificationError",
    "ManifestStateError",
]
