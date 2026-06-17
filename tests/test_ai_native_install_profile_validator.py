"""Tests for install_profile_validator module."""

import pytest

from agent_environment_lab.ai_native.install_profile_validator import (
    InstallProfile,
    ProfileType,
    MissingRequiredFieldError,
    InvalidFieldTypeError,
    UnknownProfileTypeError,
    InvalidFieldValueError,
    InstallProfileError,
    validate_install_profile,
    is_valid_install_profile,
    normalize_profile_data,
    profile_from_string,
    VALID_PROFILE_TYPES,
)


# ---------------------------------------------------------------------------
# Helper to build profile dicts
# ---------------------------------------------------------------------------

def _profile(profile_type: str, **overrides) -> dict:
    base = {
        "profile_type": profile_type,
        "name": f"test-{profile_type}",
        "version": "1.0.0",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Success cases for each profile type
# ---------------------------------------------------------------------------

def test_valid_local_profile():
    profile = _profile("local", port=8080, host="localhost")
    result = validate_install_profile(profile)
    assert result.profile_type == "local"
    assert result.name == "test-local"
    assert result.version == "1.0.0"
    assert result.config["port"] == 8080
    assert result.config["host"] == "localhost"


def test_valid_team_profile():
    profile = _profile(
        "team",
        shared_secret="secret123",
        peers=[
            {"agent_id": "agent-1", "endpoint": "http://peer1:8000"},
            {"agent_id": "agent-2", "endpoint": "http://peer2:8000"},
        ],
    )
    result = validate_install_profile(profile)
    assert result.profile_type == "team"


def test_valid_private_mesh_profile():
    profile = _profile(
        "private_mesh",
        mesh_config={"max_routes": 100},
        shared_secret="s3cr3t",
    )
    result = validate_install_profile(profile)
    assert result.config["mesh_config"] == {"max_routes": 100}


def test_valid_enterprise_profile():
    profile = _profile(
        "enterprise",
        ssl_cert_file="/etc/cert.pem",
        ssl_key_file="/etc/key.pem",
        auth_config={"type": "oauth"},
        monitoring_endpoint="https://monitor.example.com",
    )
    result = validate_install_profile(profile)
    assert result.profile_type == "enterprise"


def test_valid_verifier_profile():
    profile = _profile(
        "verifier",
        verifiers=[
            {"verifier_id": "v1", "verifier_type": "command"},
        ],
        check_interval_seconds=60,
    )
    result = validate_install_profile(profile)
    assert result.profile_type == "verifier"


def test_config_in_sub_key():
    """Profile can provide a 'config' key containing the fields."""
    profile = {
        "profile_type": "local",
        "config": {
            "name": "test-config",
            "version": "2.0.0",
            "port": 9090,
        },
    }
    result = validate_install_profile(profile)
    assert result.name == "test-config"
    assert result.version == "2.0.0"
    assert result.config["port"] == 9090


def test_normalize_profile_data():
    raw = _profile("local", port=9090, host="localhost")
    norm = normalize_profile_data(raw)
    assert norm == {
        "profile_type": "local",
        "name": "test-local",
        "version": "1.0.0",
        "config": {
            "name": "test-local",
            "version": "1.0.0",
            "port": 9090,
            "host": "localhost",
        },
    }


def test_profile_from_string():
    import json
    data = json.dumps({
        "profile_type": "team",
        "name": "t",
        "version": "1",
        "peers": [],
    })
    result = profile_from_string(data)
    assert result.profile_type == "team"


# ---------------------------------------------------------------------------
# Failure cases: missing/unknown profile_type
# ---------------------------------------------------------------------------

def test_missing_profile_type():
    with pytest.raises(UnknownProfileTypeError):
        validate_install_profile({})


def test_unknown_profile_type():
    with pytest.raises(UnknownProfileTypeError):
        validate_install_profile({"profile_type": "bogus"})


# ---------------------------------------------------------------------------
# Missing required fields
# ---------------------------------------------------------------------------

def test_missing_name_for_local():
    with pytest.raises(MissingRequiredFieldError):
        validate_install_profile({"profile_type": "local", "version": "1.0"})


def test_missing_version_for_team():
    with pytest.raises(MissingRequiredFieldError):
        validate_install_profile({"profile_type": "team", "name": "a"})


# ---------------------------------------------------------------------------
# Invalid field types
# ---------------------------------------------------------------------------

def test_port_not_int():
    with pytest.raises(InvalidFieldTypeError):
        validate_install_profile(_profile("local", name="l", version="1", port="8080"))


def test_peers_not_list():
    with pytest.raises(InvalidFieldTypeError):
        validate_install_profile(_profile("team", name="t", version="1", peers="notlist"))


def test_verifiers_invalid_entry():
    with pytest.raises(InvalidFieldValueError):
        validate_install_profile(_profile("verifier", verifiers=[{"not_verifier": 1}]))


# ---------------------------------------------------------------------------
# Invalid field values
# ---------------------------------------------------------------------------

def test_port_out_of_range():
    with pytest.raises(InvalidFieldValueError):
        validate_install_profile(_profile("local", port=99999))


def test_log_level_invalid():
    with pytest.raises(InvalidFieldValueError):
        validate_install_profile(_profile("local", log_level="verbose"))


def test_check_interval_not_positive():
    with pytest.raises(InvalidFieldValueError):
        validate_install_profile(_profile("verifier", check_interval_seconds=0))


# ---------------------------------------------------------------------------
# Edge case: is_valid_install_profile
# ---------------------------------------------------------------------------

def test_is_valid_install_profile():
    assert is_valid_install_profile(_profile("local", name="ok", version="1"))
    assert not is_valid_install_profile({})
    assert not is_valid_install_profile({"profile_type": "enterprise"})


def test_profile_type_enum():
    assert ProfileType.from_string("local") == ProfileType.LOCAL
    with pytest.raises(UnknownProfileTypeError):
        ProfileType.from_string("nonexistent")


# ---------------------------------------------------------------------------
# Profile from string with invalid JSON
# ---------------------------------------------------------------------------

def test_profile_from_invalid_json():
    with pytest.raises(ValueError):
        profile_from_string("not json")


def test_profile_from_non_dict():
    with pytest.raises(InstallProfileError):
        profile_from_string('"just a string"')
