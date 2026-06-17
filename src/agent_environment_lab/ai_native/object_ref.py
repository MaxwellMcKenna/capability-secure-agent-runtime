"""
Canonical AI-native object references.

Defines the ai://<kind>/<id> reference format for all supported kinds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from agent_environment_lab.ai_native.schemas import known_schema_kinds

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEME = "ai"
VALID_KINDS = frozenset(known_schema_kinds())

# Pattern for a valid object reference: ai://<kind>/<id>
# - kind must be one of the valid kinds
# - id must be non-empty and contain no path traversal, query, fragment, or extra segments
_OBJECT_REF_PATTERN = re.compile(
    r"^ai://([a-z]+)/([a-zA-Z0-9_.-]+)$"
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ObjectRefError(Exception):
    """Base exception for object reference errors."""

    pass


class InvalidObjectRefError(ObjectRefError):
    """Raised when an object reference is malformed."""

    def __init__(self, ref: str, reason: str) -> None:
        self.ref = ref
        self.reason = reason
        super().__init__(f"Invalid object reference {ref!r}: {reason}")


class UnknownKindError(ObjectRefError):
    """Raised when an object reference uses an unknown kind."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(f"Unknown object kind: {kind!r}")


# ---------------------------------------------------------------------------
# ObjectRef dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObjectRef:
    """A parsed canonical AI-native object reference."""
    kind: str
    object_id: str

    def __str__(self) -> str:
        return f"ai://{self.kind}/{self.object_id}"

    def __repr__(self) -> str:
        return f"ObjectRef(kind={self.kind!r}, object_id={self.object_id!r})"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def make_object_ref(kind: str, object_id: str) -> str:
    """Create a canonical object reference string.

    Args:
        kind: The object kind (must be one of the valid kinds).
        object_id: The object identifier (must be non-empty).

    Returns:
        A canonical reference string of the form 'ai://<kind>/<id>'.

    Raises:
        UnknownKindError: If kind is not a valid schema kind.
        ValueError: If object_id is empty or contains invalid characters.
    """
    if kind not in VALID_KINDS:
        raise UnknownKindError(kind)
    if not object_id:
        raise ValueError("object_id must be non-empty")
    # Reject IDs with path traversal, query strings, fragments, or extra segments
    if "/" in object_id or "?" in object_id or "#" in object_id or ".." in object_id:
        raise ValueError(f"object_id contains invalid characters: {object_id!r}")
    return f"ai://{kind}/{object_id}"


def parse_object_ref(ref: str) -> ObjectRef:
    """Parse a canonical object reference string.

    Args:
        ref: A reference string of the form 'ai://<kind>/<id>'.

    Returns:
        An ObjectRef dataclass instance.

    Raises:
        InvalidObjectRefError: If the reference is malformed.
        UnknownKindError: If the kind is not a valid schema kind.
    """
    if not ref:
        raise InvalidObjectRefError(ref, "reference is empty")

    # Check scheme
    if not ref.startswith("ai://"):
        raise InvalidObjectRefError(ref, "must start with 'ai://'")

    # Check for extra path segments, query strings, fragments
    if ref.count("/") > 3:
        raise InvalidObjectRefError(ref, "extra path segments not allowed")
    if "?" in ref:
        raise InvalidObjectRefError(ref, "query strings not allowed")
    if "#" in ref:
        raise InvalidObjectRefError(ref, "fragments not allowed")
    if ".." in ref:
        raise InvalidObjectRefError(ref, "path traversal not allowed")

    # Extract kind and id
    remainder = ref[5:]  # strip 'ai://'
    if not remainder:
        raise InvalidObjectRefError(ref, "missing kind and id")

    parts = remainder.split("/", 1)
    if len(parts) != 2:
        raise InvalidObjectRefError(ref, "missing id after kind")

    kind, object_id = parts

    if not kind:
        raise InvalidObjectRefError(ref, "kind is empty")
    if not object_id:
        raise InvalidObjectRefError(ref, "id is empty")

    if kind not in VALID_KINDS:
        raise UnknownKindError(kind)

    # Validate id characters (alphanumeric, underscore, dot, hyphen)
    if not re.match(r"^[a-zA-Z0-9_.-]+$", object_id):
        raise InvalidObjectRefError(ref, "id contains invalid characters")

    return ObjectRef(kind=kind, object_id=object_id)


def is_object_ref(ref: str) -> bool:
    """Check if a string is a valid canonical object reference.

    Args:
        ref: The string to check.

    Returns:
        True if the string is a valid object reference, False otherwise.
    """
    try:
        parse_object_ref(ref)
        return True
    except (InvalidObjectRefError, UnknownKindError):
        return False


def normalize_object_ref(ref: str) -> str:
    """Normalize a canonical object reference string.

    This function parses the reference and returns a canonical form,
    ensuring consistent formatting.

    Args:
        ref: A reference string of the form 'ai://<kind>/<id>'.

    Returns:
        The normalized canonical reference string.

    Raises:
        InvalidObjectRefError: If the reference is malformed.
        UnknownKindError: If the kind is not a valid schema kind.
    """
    parsed = parse_object_ref(ref)
    return str(parsed)
