"""
Tests for instrument sandbox profile and enforcer.
"""

import pytest
from agent_environment_lab.ai_native.instrument_sandbox_profile import (
    InstrumentSandboxProfile,
    InstrumentSandboxEnforcer,
    SandboxPolicyViolation,
    InvalidProfileError,
)


class TestInstrumentSandboxProfile:
    def test_create_default_denies_all(self):
        profile = InstrumentSandboxProfile(profile_id="test")
        profile.validate()
        # allowed lists are empty
        assert profile.allowed_commands == []
        assert profile.filesystem_read_paths == []

    def test_validation_empty_profile_id_raises(self):
        with pytest.raises(InvalidProfileError, match="profile_id"):
            InstrumentSandboxProfile(profile_id="  ").validate()

    def test_validation_negative_timeout_raises(self):
        with pytest.raises(InvalidProfileError, match="timeout_seconds"):
            InstrumentSandboxProfile(profile_id="t", timeout_seconds=-1).validate()

    def test_serialization_roundtrip(self):
        profile = InstrumentSandboxProfile(
            profile_id="test-profile",
            allowed_commands=["echo", "ls"],
            blocked_commands=["rm"],
            filesystem_read_paths=["/safe/"],
            filesystem_write_paths=["/tmp/"],
            filesystem_delete_paths=[],
            network_allowed_hosts=["api.example.com"],
            network_blocked_hosts=["evil.com"],
            allowed_packages=["os", "json"],
            environment_allowlist=["PATH", "HOME"],
            device_allowed_affordances=["gpu"],
            timeout_seconds=30.0,
            max_memory_bytes=1024,
            max_processes=4,
            allow_shell=False,
        )
        data = profile.to_dict()
        profile2 = InstrumentSandboxProfile.from_dict(data)
        assert profile2.profile_id == profile.profile_id
        assert profile2.allowed_commands == profile.allowed_commands
        assert profile2.blocked_commands == profile.blocked_commands
        assert profile2.filesystem_read_paths == profile.filesystem_read_paths
        assert profile2.network_allowed_hosts == profile.network_allowed_hosts
        assert profile2.timeout_seconds == 30.0
        assert profile2.max_memory_bytes == 1024
        assert profile2.allow_shell is False


class TestInstrumentSandboxEnforcer:

    @pytest.fixture
    def default_profile(self):
        return InstrumentSandboxProfile(profile_id="default")

    @pytest.fixture
    def permissive_profile(self):
        return InstrumentSandboxProfile(
            profile_id="permissive",
            allowed_commands=["*"],
            filesystem_read_paths=["*"],
            filesystem_write_paths=["*"],
            filesystem_delete_paths=["*"],
            network_allowed_hosts=["*"],
            allowed_packages=["*"],
            environment_allowlist=["*"],
            device_allowed_affordances=["*"],
        )

    # ---- Command ----

    def test_command_denied_by_empty_allow_list(self, default_profile):
        enf = InstrumentSandboxEnforcer(default_profile)
        ok, reason = enf.check_command(["echo"])
        assert not ok
        assert "no allowed commands" in reason

    def test_command_allowed_when_in_list(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", allowed_commands=["echo", "ls"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, _ = enf.check_command(["echo", "hello"])
        assert ok

    def test_command_blocked_overrides_allowed(self):
        profile = InstrumentSandboxProfile(
            profile_id="test",
            allowed_commands=["echo", "ls"],
            blocked_commands=["ls"],
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, reason = enf.check_command(["ls"])
        assert not ok
        assert "blocked" in reason

    def test_command_wildcard_allows_any(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", allowed_commands=["*"], blocked_commands=[]
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, _ = enf.check_command(["any_command"])
        assert ok

    def test_empty_argv_denied(self, default_profile):
        enf = InstrumentSandboxEnforcer(default_profile)
        ok, reason = enf.check_command([])
        assert not ok
        assert "empty" in reason

    # ---- Filesystem ----

    def test_filesystem_read_denied_for_no_allowed_prefixes(self, default_profile):
        enf = InstrumentSandboxEnforcer(default_profile)
        ok, reason = enf.check_filesystem_read("/home/user/file")
        assert not ok

    def test_filesystem_read_allowed_when_prefix_match(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", filesystem_read_paths=["/safe/"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, _ = enf.check_filesystem_read("/safe/file.txt")
        assert ok

    def test_filesystem_read_denied_when_no_prefix_match(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", filesystem_read_paths=["/safe/"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, reason = enf.check_filesystem_read("/unsafe/file.txt")
        assert not ok

    def test_filesystem_read_wildcard_allows_any(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", filesystem_read_paths=["*"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, _ = enf.check_filesystem_read("/anything/at/all")
        assert ok

    def test_filesystem_write_similar(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", filesystem_write_paths=["/tmp/"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        assert enf.check_filesystem_write("/tmp/file")[0]
        assert not enf.check_filesystem_write("/home/file")[0]

    def test_filesystem_delete_similar(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", filesystem_delete_paths=["/tmp/"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        assert enf.check_filesystem_delete("/tmp/file")[0]
        assert not enf.check_filesystem_delete("/home/file")[0]

    # ---- Network ----

    def test_network_host_denied_when_no_allowed(self, default_profile):
        enf = InstrumentSandboxEnforcer(default_profile)
        ok, reason = enf.check_network_host("example.com")
        assert not ok

    def test_network_host_allowed_when_in_list(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", network_allowed_hosts=["example.com"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, _ = enf.check_network_host("example.com")
        assert ok

    def test_network_host_blocked_overrides_allowed(self):
        profile = InstrumentSandboxProfile(
            profile_id="test",
            network_allowed_hosts=["example.com"],
            network_blocked_hosts=["example.com"],
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, reason = enf.check_network_host("example.com")
        assert not ok

    def test_network_host_wildcard(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", network_allowed_hosts=["*"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, _ = enf.check_network_host("any.host.io")
        assert ok

    # ---- Packages ----

    def test_package_denied_when_no_allowed(self, default_profile):
        enf = InstrumentSandboxEnforcer(default_profile)
        ok, reason = enf.check_package("os")
        assert not ok

    def test_package_allowed_when_in_list(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", allowed_packages=["os", "sys"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, _ = enf.check_package("os")
        assert ok
        ok2, _ = enf.check_package("json")
        assert not ok2

    def test_package_wildcard(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", allowed_packages=["*"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, _ = enf.check_package("anything")
        assert ok

    # ---- Environment ----

    def test_env_var_denied_when_empty_allowlist(self, default_profile):
        enf = InstrumentSandboxEnforcer(default_profile)
        ok, reason = enf.check_environment_var("PATH")
        assert not ok

    def test_env_var_allowed_when_in_list(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", environment_allowlist=["PATH", "HOME"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        assert enf.check_environment_var("PATH")[0]
        assert not enf.check_environment_var("SECRET")[0]

    def test_env_var_wildcard(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", environment_allowlist=["*"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        assert enf.check_environment_var("ANY_VAR")[0]

    # ---- Device ----

    def test_device_affordance_denied_when_no_allowed(self, default_profile):
        enf = InstrumentSandboxEnforcer(default_profile)
        ok, reason = enf.check_device_affordance("gpu")
        assert not ok

    def test_device_affordance_allowed_when_in_list(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", device_allowed_affordances=["gpu", "camera"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        assert enf.check_device_affordance("gpu")[0]
        assert not enf.check_device_affordance("mic")[0]

    def test_device_affordance_wildcard(self):
        profile = InstrumentSandboxProfile(
            profile_id="test", device_allowed_affordances=["*"]
        )
        enf = InstrumentSandboxEnforcer(profile)
        assert enf.check_device_affordance("any_device")[0]

    # ---- Enforce method ----

    def test_enforce_raises_on_violation(self, default_profile):
        enf = InstrumentSandboxEnforcer(default_profile)
        with pytest.raises(SandboxPolicyViolation, match="no allowed commands"):
            enf.enforce("command", "execute", {"argv": ["ls"]})

    def test_enforce_unknown_kind_raises(self, default_profile):
        enf = InstrumentSandboxEnforcer(default_profile)
        with pytest.raises(InstrumentSandboxError, match="Unknown action kind"):
            enf.enforce("unknown", "action", {})

    # ---- Edge cases ----

    def test_wildcard_in_allowed_overrides_empty_blocked(self):
        # wildcard '*' in allowed list means everything allowed even if blocked list is empty
        profile = InstrumentSandboxProfile(
            profile_id="edge",
            allowed_commands=["*"],
            blocked_commands=[],
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, _ = enf.check_command(["anything"])
        assert ok

    def test_wildcard_in_allowed_with_blocked_still_blocks(self):
        profile = InstrumentSandboxProfile(
            profile_id="edge",
            allowed_commands=["*"],
            blocked_commands=["danger"],
        )
        enf = InstrumentSandboxEnforcer(profile)
        ok, reason = enf.check_command(["danger"])
        assert not ok
        assert "blocked" in reason

    def test_validate_lists_require_non_empty_strings(self):
        with pytest.raises(InvalidProfileError):
            InstrumentSandboxProfile(
                profile_id="bad", allowed_commands=[" ", ""],
            ).validate()

    def test_negative_max_memory_raises(self):
        with pytest.raises(InvalidProfileError):
            InstrumentSandboxProfile(
                profile_id="bad", max_memory_bytes=-100,
            ).validate()

    def test_negative_max_processes_raises(self):
        with pytest.raises(InvalidProfileError):
            InstrumentSandboxProfile(
                profile_id="bad", max_processes=0,
            ).validate()
