"""
Portable bundles for moving AI-native object sets.

Provides AINativeBundle dataclass and functions to create, serialize,
validate, and hash bundles of AI-native objects.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    ObjectRef,
    InvalidObjectRefError,
    UnknownKindError,
)
from agent_environment_lab.ai_native.schemas import (
    SCHEMA_VERSION,
    canonicalize_object,
    validate_object,
    UnknownKindError as SchemaUnknownKindError,
    ValidationError as SchemaValidationError,
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BundleError(Exception):
    """Base exception for bundle-related errors."""
    pass


class DuplicateObjectError(BundleError):
    """Raised when an object with the same ref already exists in the bundle."""

    def __init__(self, ref: str) -> None:
        self.ref = ref
        super().__init__(f"Duplicate object ref: {ref!r}")


class InvalidObjectError(BundleError):
    """Raised when an object fails schema validation."""

    def __init__(self, ref: str, reason: str) -> None:
        self.ref = ref
        self.reason = reason
        super().__init__(f"Invalid object {ref!r}: {reason}")


class BundleValidationError(BundleError):
    """Raised when bundle validation fails."""

    def __init__(self, message: str, errors: Optional[List[str]] = None) -> None:
        self.errors = errors or []
        super().__init__(message)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_json(data: dict[str, Any], indent: Optional[int] = None) -> str:
    """Deterministic canonical JSON encoding for hashing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), indent=indent)


# ---------------------------------------------------------------------------
# AINativeBundle dataclass
# ---------------------------------------------------------------------------


@dataclass
class AINativeBundle:
    """A portable bundle of AI-native objects.

    Objects are stored by canonical object ref (ai://<kind>/<id>).
    """
    bundle_id: str
    schema_version: str
    created_at: str
    objects: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_bundle(metadata: Optional[Dict[str, Any]] = None) -> AINativeBundle:
    """Create a new empty AINativeBundle.

    Args:
        metadata: Optional metadata dict to attach to the bundle.

    Returns:
        A new AINativeBundle instance.
    """
    return AINativeBundle(
        bundle_id=_generate_id(),
        schema_version=SCHEMA_VERSION,
        created_at=_now_iso(),
        objects={},
        metadata=metadata if metadata is not None else {},
    )


def add_object(
    bundle: AINativeBundle,
    kind: str,
    object_id: str,
    data: Dict[str, Any],
) -> AINativeBundle:
    """Add an object to a bundle, returning a new bundle.

    The original bundle is not mutated.

    Args:
        bundle: The source bundle.
        kind: The object kind (must be a valid schema kind).
        object_id: The object identifier.
        data: The object data dict.

    Returns:
        A new AINativeBundle with the object added.

    Raises:
        DuplicateObjectError: If an object with the same ref already exists.
        InvalidObjectError: If the object fails schema validation.
        UnknownKindError: If kind is not a valid schema kind.
    """
    # Build the canonical ref
    try:
        ref = make_object_ref(kind, object_id)
    except (UnknownKindError, ValueError) as e:
        raise InvalidObjectError(
            f"{kind}://{object_id}",
            str(e),
        ) from e

    # Check for duplicate
    if ref in bundle.objects:
        raise DuplicateObjectError(ref)

    # Validate and canonicalize the object data
    try:
        validated = canonicalize_object(kind, data)
    except (SchemaUnknownKindError, SchemaValidationError) as e:
        raise InvalidObjectError(ref, str(e)) from e

    # Create new bundle with the object added
    new_objects = dict(bundle.objects)
    new_objects[ref] = validated

    return AINativeBundle(
        bundle_id=bundle.bundle_id,
        schema_version=bundle.schema_version,
        created_at=bundle.created_at,
        objects=new_objects,
        metadata=dict(bundle.metadata),
    )


def bundle_to_dict(bundle: AINativeBundle) -> Dict[str, Any]:
    """Convert an AINativeBundle to a JSON-serializable dict.

    Args:
        bundle: The bundle to convert.

    Returns:
        A dict representation of the bundle.
    """
    return asdict(bundle)


def bundle_from_dict(data: Dict[str, Any]) -> AINativeBundle:
    """Create an AINativeBundle from a dict.

    Args:
        data: A dict with keys matching AINativeBundle fields.

    Returns:
        An AINativeBundle instance.

    Raises:
        BundleValidationError: If the dict is malformed.
    """
    bundle_id = data.get("bundle_id", "")
    schema_version = data.get("schema_version", "")
    created_at = data.get("created_at", "")
    objects = data.get("objects", {})
    metadata = data.get("metadata", {})

    if not bundle_id:
        raise BundleValidationError("Missing bundle_id")
    if not schema_version:
        raise BundleValidationError("Missing schema_version")
    if not created_at:
        raise BundleValidationError("Missing created_at")
    if not isinstance(objects, dict):
        raise BundleValidationError("objects must be a dict")
    if not isinstance(metadata, dict):
        raise BundleValidationError("metadata must be a dict")

    # Validate all refs and objects
    for ref, obj_data in objects.items():
        try:
            parsed = parse_object_ref(ref)
        except (InvalidObjectRefError, UnknownKindError) as e:
            raise BundleValidationError(f"Invalid object ref {ref!r}: {e}") from e
        try:
            validate_object(parsed.kind, obj_data)
        except (SchemaUnknownKindError, SchemaValidationError) as e:
            raise BundleValidationError(
                f"Invalid object data for ref {ref!r}: {e}"
            ) from e

    return AINativeBundle(
        bundle_id=bundle_id,
        schema_version=schema_version,
        created_at=created_at,
        objects=objects,
        metadata=metadata,
    )


def bundle_to_json(
    bundle: AINativeBundle,
    indent: Optional[int] = None,
) -> str:
    """Serialize an AINativeBundle to JSON.

    Args:
        bundle: The bundle to serialize.
        indent: Optional indentation level for pretty-printing.

    Returns:
        A JSON string representation of the bundle.
    """
    return _canonical_json(bundle_to_dict(bundle), indent=indent)


def bundle_from_json(text: str) -> AINativeBundle:
    """Deserialize an AINativeBundle from JSON.

    Args:
        text: A JSON string representation of a bundle.

    Returns:
        An AINativeBundle instance.

    Raises:
        BundleValidationError: If the JSON is malformed or validation fails.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise BundleValidationError(f"Invalid JSON: {e}") from e
    if not isinstance(data, dict):
        raise BundleValidationError("JSON root must be a dict")
    return bundle_from_dict(data)


def validate_bundle(bundle: AINativeBundle) -> Dict[str, Any]:
    """Validate an AINativeBundle and return a validation report.

    Args:
        bundle: The bundle to validate.

    Returns:
        A dict with keys:
          - valid: bool
          - errors: list of error messages (empty if valid)
          - object_count: int
          - refs: list of object refs in the bundle
    """
    errors: List[str] = []

    # Check required fields
    if not bundle.bundle_id:
        errors.append("bundle_id is empty")
    if not bundle.schema_version:
        errors.append("schema_version is empty")
    if not bundle.created_at:
        errors.append("created_at is empty")

    # Validate each object
    for ref, obj_data in bundle.objects.items():
        try:
            parsed = parse_object_ref(ref)
        except (InvalidObjectRefError, UnknownKindError) as e:
            errors.append(f"Invalid ref {ref!r}: {e}")
            continue
        try:
            validate_object(parsed.kind, obj_data)
        except (SchemaUnknownKindError, SchemaValidationError) as e:
            errors.append(f"Invalid object {ref!r}: {e}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "object_count": len(bundle.objects),
        "refs": list(bundle.objects.keys()),
    }


def bundle_hash(bundle: AINativeBundle) -> str:
    """Compute a deterministic SHA-256 hash of the bundle.

    The hash is computed over the canonical JSON representation of the
    bundle's objects and metadata (excluding bundle_id and created_at
    to allow for deterministic hashing across equivalent bundles).

    Args:
        bundle: The bundle to hash.

    Returns:
        A hex-encoded SHA-256 hash string.
    """
    # Build a deterministic dict excluding non-deterministic fields
    hash_data = {
        "schema_version": bundle.schema_version,
        "objects": dict(sorted(bundle.objects.items())),
        "metadata": dict(sorted(bundle.metadata.items())),
    }
    canonical = _canonical_json(hash_data)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
