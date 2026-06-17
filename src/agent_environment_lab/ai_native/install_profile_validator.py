"""
Install Profile Validator: validate deployment profiles for the AI-native substrate.

Provides a narrow validator for local, team, private mesh, enterprise, and verifier
install profiles. Uses explicit typed schemas and raises structured errors for
missing, malformed, or unauthorized profile configurations.

Where authority, side effects, or cross-peer communication appear, explicit
policy/capability/proof inputs are required (this validator is a pure function
over profile data; it does not enforce authority itself—that is the caller's
responsibility).
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PROFILE_TYPES = frozenset({
    "local",
    "team",
    "private_mesh",
    "enterprise",
    "verifier",
})

VALID_LOG_LEVELS = frozenset({"debug", "info", "warning", "error", "critical"})

PORT_RANGE = (1, 65535)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class InstallProfileError(Exception):
    """Base exception for install profile validation errors."""
    pass


class MissingRequiredFieldError(InstallProfileError):
    """Raised when a required field is missing for a given profile type."""

    def __init__(self, profile_type: str, field: str) -> None:
        self.profile_type = profile_type
        self.field = field
        super().__init__(
            f"Profile '{profile_type}' is missing required field: {field!r}"
        )


class InvalidFieldTypeError(InstallProfileError):
    """Raised when a field has an incorrect type or value."""

    def __init__(
        self, profile_type: str, field: str, expected: str, got: str
    ) -> None:
        self.profile_type = profile_type
        self.field = field
        self.expected = expected
        self.got = got
        super().__init__(
            f"Profile '{profile_type}' field {field!r}: expected {expected}, got {got}"
        )


class UnknownProfileTypeError(InstallProfileError):
    """Raised when the profile type is not recognized."""

    def __init__(self, profile_type: str) -> None:
        self.profile_type = profile_type
        super().__init__(f"Unknown profile type: {profile_type!r}")


class InvalidFieldValueError(InstallProfileError):
    """Raised when a field has a value outside allowed range or pattern."""

    def __init__(self, profile_type: str, field: str, value: Any, reason: str) -> None:
        self.profile_type = profile_type
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(
            f"Profile '{profile_type}' field {field!r} has invalid value {value!r}: {reason}"
        )


# ---------------------------------------------------------------------------
# Profile type enum
# ---------------------------------------------------------------------------


class ProfileType(enum.Enum):
    """Enumeration of recognized install profile types."""
    LOCAL = "local"
    TEAM = "team"
    PRIVATE_MESH = "private_mesh"
    ENTERPRISE = "enterprise"
    VERIFIER = "verifier"

    @classmethod
    def from_string(cls, value: str) -> "ProfileType":
        """Convert a string to a ProfileType; raises ValueError if unknown."""
        for p in cls:
            if p.value == value:
                return p
        raise UnknownProfileTypeError(value)


# ---------------------------------------------------------------------------
# Dataclass for a validated install profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstallProfile:
    """A validated installation profile for the AI-native substrate."""
    profile_type: str
    name: str
    version: str
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def type_enum(self) -> ProfileType:
        return ProfileType(self.profile_type)


# ---------------------------------------------------------------------------
# Schema definitions for each profile type
# ---------------------------------------------------------------------------

# Each entry is a tuple: (field_name, type_check_function, required, validator_function_optional)
# The type_check function takes the value and returns True if type is acceptable.
# The validator function can raise InvalidFieldValueError if value is out of range.

_STRING = lambda v: isinstance(v, str)
_NONEMPTY_STRING = lambda v: isinstance(v, str) and len(v) > 0
_INT = lambda v: isinstance(v, int) and not isinstance(v, bool)
_BOOL = lambda v: isinstance(v, bool)
_LIST = lambda v: isinstance(v, list)
_DICT = lambda v: isinstance(v, dict)
_OPTIONAL_STRING = lambda v: v is None or isinstance(v, str)
_OPTIONAL_LIST = lambda v: v is None or isinstance(v, list)
_OPTIONAL_DICT = lambda v: v is None or isinstance(v, dict)


def _is_valid_port(v: int) -> bool:
    return PORT_RANGE[0] <= v <= PORT_RANGE[1]


def _is_valid_log_level(v: str) -> bool:
    return v.lower() in VALID_LOG_LEVELS


def _is_valid_url(v: str) -> bool:
    # Minimal URL check: starts with http:// or https://
    return v.startswith("http://") or v.startswith("https://")


def _is_valid_host(v: str) -> bool:
    # Simple hostname/IP check: non-empty, no whitespace
    return bool(v and not v.isspace())


def _is_valid_peers_list(v: list) -> bool:
    """Each peer entry must have agent_id (str) and endpoint (str)."""
    for item in v:
        if not isinstance(item, dict):
            return False
        if "agent_id" not in item or not isinstance(item["agent_id"], str):
            return False
        if "endpoint" not in item or not isinstance(item["endpoint"], str):
            return False
    return True


def _is_valid_verifiers(v: list) -> bool:
    """Each verifier entry must have verifier_id (str) and verifier_type (str)."""
    for item in v:
        if not isinstance(item, dict):
            return False
        if "verifier_id" not in item or not isinstance(item["verifier_id"], str):
            return False
        if "verifier_type" not in item or not isinstance(item["verifier_type"], str):
            return False
    return True


# Schemas: (field_name, type_check, required, value_validator)
PROFILE_SCHEMAS: Dict[str, List[Tuple[str, Any, bool, Any]]] = {
    "local": [
        ("name", _NONEMPTY_STRING, True, None),
        ("version", _NONEMPTY_STRING, True, None),
        ("port", _INT, False, _is_valid_port),
        ("host", _STRING, False, _is_valid_host),
        ("data_dir", _STRING, False, None),
        ("log_level", _STRING, False, _is_valid_log_level),
        ("db_path", _STRING, False, None),
        ("secret_file", _STRING, False, None),
    ],
    "team": [
        ("name", _NONEMPTY_STRING, True, None),
        ("version", _NONEMPTY_STRING, True, None),
        ("port", _INT, False, _is_valid_port),
        ("host", _STRING, False, _is_valid_host),
        ("data_dir", _STRING, False, None),
        ("log_level", _STRING, False, _is_valid_log_level),
        ("db_path", _STRING, False, None),
        ("shared_secret", _STRING, False, None),
        ("peers", _LIST, False, _is_valid_peers_list),
    ],
    "private_mesh": [
        ("name", _NONEMPTY_STRING, True, None),
        ("version", _NONEMPTY_STRING, True, None),
        ("port", _INT, False, _is_valid_port),
        ("host", _STRING, False, _is_valid_host),
        ("data_dir", _STRING, False, None),
        ("log_level", _STRING, False, _is_valid_log_level),
        ("db_path", _STRING, False, None),
        ("mesh_config", _DICT, False, None),
        ("shared_secret", _STRING, False, None),
    ],
    "enterprise": [
        ("name", _NONEMPTY_STRING, True, None),
        ("version", _NONEMPTY_STRING, True, None),
        ("port", _INT, False, _is_valid_port),
        ("host", _STRING, False, _is_valid_host),
        ("data_dir", _STRING, False, None),
        ("log_level", _STRING, False, _is_valid_log_level),
        ("db_path", _STRING, False, None),
        ("ssl_cert_file", _STRING, False, None),
        ("ssl_key_file", _STRING, False, None),
        ("auth_config", _DICT, False, None),
        ("policy_file", _STRING, False, None),
        ("monitoring_endpoint", _STRING, False, _is_valid_url),
    ],
    "verifier": [
        ("name", _NONEMPTY_STRING, True, None),
        ("version", _NONEMPTY_STRING, True, None),
        ("port", _INT, False, _is_valid_port),
        ("host", _STRING, False, _is_valid_host),
        ("data_dir", _STRING, False, None),
        ("log_level", _STRING, False, _is_valid_log_level),
        ("db_path", _STRING, False, None),
        ("verifiers", _LIST, False, _is_valid_verifiers),
        ("check_interval_seconds", _INT, False, lambda v: v > 0),
    ],
}


# ---------------------------------------------------------------------------
# Validation logic
# ---------------------------------------------------------------------------


def validate_install_profile(raw: Dict[str, Any]) -> InstallProfile:
    """
    Validate a raw install profile dictionary and return a normalized InstallProfile.

    The raw dict must contain at least 'profile_type' (one of VALID_PROFILE_TYPES).
    It may contain a 'config' sub-dict with profile-specific settings; otherwise
    top-level keys are treated as configuration.

    Args:
        raw: Raw dictionary with at least 'profile_type' key.

    Returns:
        An InstallProfile dataclass with profile_type, name, version, and config dict.

    Raises:
        UnknownProfileTypeError: If profile_type is missing or unrecognized.
        MissingRequiredFieldError: If a required field is missing.
        InvalidFieldTypeError: If a field has an incorrect type.
        InvalidFieldValueError: If a field value fails additional constraints.
    """
    # Extract profile type
    profile_type = raw.get("profile_type")
    if not profile_type:
        raise UnknownProfileTypeError("")
    if profile_type not in VALID_PROFILE_TYPES:
        raise UnknownProfileTypeError(profile_type)

    # Configuration can come from a 'config' sub-key or the top level (excluding profile_type)
    config: Dict[str, Any] = {}
    if "config" in raw and isinstance(raw["config"], dict):
        config = dict(raw["config"])
    else:
        # Use all top-level keys except profile_type, name, version (those are separate fields)
        for key, value in raw.items():
            if key not in ("profile_type", "name", "version"):
                config[key] = value

    # Ensure name and version are present for all profiles (they are required)
    name = config.get("name", raw.get("name"))
    version = config.get("version", raw.get("version"))

    # Collect all config fields into the config dict, ensuring name and version are there
    if name is not None:
        config["name"] = name
    if version is not None:
        config["version"] = version

    schema = PROFILE_SCHEMAS[profile_type]

    # Validate required fields
    for field_name, type_check, required, validator in schema:
        if required:
            if field_name not in config:
                raise MissingRequiredFieldError(profile_type, field_name)
            value = config[field_name]
            if not type_check(value):
                raise InvalidFieldTypeError(
                    profile_type,
                    field_name,
                    type_check.__doc__ or "correct type",
                    type(value).__name__,
                )
            if validator is not None:
                try:
                    if not validator(value):
                        raise InvalidFieldValueError(
                            profile_type, field_name, value, "failed validator"
                        )
                except Exception as e:
                    if isinstance(e, InstallProfileError):
                        raise
                    raise InvalidFieldValueError(profile_type, field_name, value, str(e))

    # Validate optional fields (only if present)
    for field_name, type_check, required, validator in schema:
        if not required and field_name in config:
            value = config[field_name]
            if not type_check(value):
                raise InvalidFieldTypeError(
                    profile_type,
                    field_name,
                    type_check.__doc__ or "correct type",
                    type(value).__name__,
                )
            if validator is not None:
                try:
                    if not validator(value):
                        raise InvalidFieldValueError(
                            profile_type, field_name, value, "failed validator"
                        )
                except Exception as e:
                    if isinstance(e, InstallProfileError):
                        raise
                    raise InvalidFieldValueError(profile_type, field_name, value, str(e))

    # name and version are required by all profiles (they are in schema as name, version)
    # Ensure they ended up in config after validation
    name_val = config.get("name")
    version_val = config.get("version")
    if not isinstance(name_val, str) or not name_val:
        # This should not happen because schema requires it
        raise MissingRequiredFieldError(profile_type, "name")
    if not isinstance(version_val, str) or not version_val:
        raise MissingRequiredFieldError(profile_type, "version")

    return InstallProfile(
        profile_type=profile_type,
        name=name_val,
        version=version_val,
        config=config,
    )


def is_valid_install_profile(raw: Dict[str, Any]) -> bool:
    """Return True if the raw dict is a valid install profile, False otherwise."""
    try:
        validate_install_profile(raw)
    except InstallProfileError:
        return False
    return True


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


def normalize_profile_data(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize a raw profile dict into a canonical form with explicit config sub-dict.

    The result will always have keys: profile_type, name, version, config.
    """
    profile = validate_install_profile(raw)
    return {
        "profile_type": profile.profile_type,
        "name": profile.name,
        "version": profile.version,
        "config": profile.config,
    }


def profile_from_string(data: str) -> InstallProfile:
    """
    Parse and validate an install profile from a JSON string.

    Args:
        data: JSON-encoded profile dictionary.

    Returns:
        An InstallProfile.

    Raises:
        ValueError: If the string is not valid JSON.
        InstallProfileError: If validation fails.
    """
    import json
    try:
        raw = json.loads(data)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}") from e
    if not isinstance(raw, dict):
        raise InstallProfileError("Profile must be a JSON object")
    return validate_install_profile(raw)
