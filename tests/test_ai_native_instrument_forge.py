"""
Tests for InstrumentForge, ForgeRequest, ForgeResult, and DeepSeekInstrumentProvider.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Any

from agent_environment_lab.ai_native.instrument import (
    InstrumentManifest,
    InstrumentRegistry,
)
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.instrument_forge import (
    ForgeRequest,
    ForgeResult,
    InstrumentForge,
    DeepSeekInstrumentProvider,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_registry() -> InstrumentRegistry:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    return InstrumentRegistry(tmp.name)


def _make_fake_provider(
    files: dict[str, str] | None = None,
    manifest: dict[str, Any] | None = None,
    test_command: list[str] | None = None,
) -> Any:
    """Return a callable that returns a fixed provider output."""
    def provider(request: ForgeRequest) -> dict:
        return {
            "files": files or {},
            "manifest": manifest or {
                "name": request.name,
                "version": "0.1.0",
                "description": "Test instrument",
                "input_schema": {},
                "output_schema": {},
                "required_capabilities": [],
                "verifier": "echo ok",
                "cost_model": "",
                "risk": "low",
                "provenance": "",
            },
            "test_command": test_command,
        }
    return provider


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestForgeRequest(unittest.TestCase):
    def test_defaults(self) -> None:
        req = ForgeRequest(name="test", needed_capability="do_something")
        assert req.name == "test"
        assert req.needed_capability == "do_something"
        assert req.context == ""
        assert req.constraints == ""
        assert req.verifier_command == []
        assert req.metadata == {}

    def test_all_fields(self) -> None:
        req = ForgeRequest(
            name="a",
            needed_capability="b",
            context="c",
            constraints="d",
            verifier_command=["echo", "ok"],
            metadata={"key": "val"},
        )
        assert req.name == "a"
        assert req.needed_capability == "b"
        assert req.context == "c"
        assert req.constraints == "d"
        assert req.verifier_command == ["echo", "ok"]
        assert req.metadata == {"key": "val"}


class TestForgeResult(unittest.TestCase):
    def test_defaults(self) -> None:
        res = ForgeResult()
        assert res.success is False
        assert res.instrument_id == ""
        assert res.branch_id == ""
        assert res.manifest is None
        assert res.stdout == ""
        assert res.stderr == ""
        assert res.error == ""
        assert res.registered is False


class TestInstrumentForge(unittest.TestCase):
    def test_successful_forge(self) -> None:
        """Successful fake provider writes a python file, verifier passes, instrument registers."""
        registry = _make_registry()
        shadow = ShadowWorld()
        provider = _make_fake_provider(
            files={"hello.py": "print('hello')"},
            manifest={
                "name": "hello_instrument",
                "version": "1.0.0",
                "description": "Prints hello",
                "input_schema": {},
                "output_schema": {},
                "required_capabilities": [],
                "verifier": "echo ok",
                "cost_model": "",
                "risk": "low",
                "provenance": "",
            },
            test_command=["python3", "-c", "print('test ok')"],
        )
        forge = InstrumentForge(registry, shadow, provider)
        request = ForgeRequest(
            name="hello_instrument",
            needed_capability="print_hello",
            verifier_command=["echo", "ok"],
        )
        result = forge.forge(request)
        assert result.success is True
        assert result.registered is True
        assert result.instrument_id != ""
        assert result.manifest is not None
        assert result.manifest.name == "hello_instrument"
        assert result.manifest.verifier == "echo ok"
        # Verify it's in the registry
        fetched = registry.get(result.instrument_id)
        assert fetched is not None
        assert fetched.name == "hello_instrument"

    def test_failed_verifier_does_not_register(self) -> None:
        """Failed verifier does not register."""
        registry = _make_registry()
        shadow = ShadowWorld()
        provider = _make_fake_provider(
            files={"fail.py": "print('fail')"},
            manifest={
                "name": "fail_instrument",
                "version": "0.1.0",
                "description": "Fails verification",
                "verifier": "echo fail",
            },
        )
        forge = InstrumentForge(registry, shadow, provider)
        request = ForgeRequest(
            name="fail_instrument",
            needed_capability="fail",
            verifier_command=["bash", "-c", "exit 1"],
        )
        result = forge.forge(request)
        assert result.success is False
        assert result.registered is False
        assert "Verifier command failed" in result.error

    def test_missing_verifier_does_not_register(self) -> None:
        """Missing verifier in manifest does not register."""
        registry = _make_registry()
        shadow = ShadowWorld()
        provider = _make_fake_provider(
            files={"no_ver.py": "print('no verifier')"},
            manifest={
                "name": "no_verifier",
                "version": "0.1.0",
                "description": "No verifier",
                "verifier": "",
            },
        )
        forge = InstrumentForge(registry, shadow, provider)
        request = ForgeRequest(
            name="no_verifier",
            needed_capability="no_ver",
        )
        result = forge.forge(request)
        assert result.success is False
        assert result.registered is False
        assert "missing non-empty verifier" in result.error

    def test_path_traversal_rejected(self) -> None:
        """Path traversal file name raises or returns failed result and does not write outside branch."""
        registry = _make_registry()
        shadow = ShadowWorld()
        provider = _make_fake_provider(
            files={"../escape.py": "print('escaped')"},
            manifest={
                "name": "traversal",
                "version": "0.1.0",
                "description": "Path traversal test",
                "verifier": "echo ok",
            },
        )
        forge = InstrumentForge(registry, shadow, provider)
        request = ForgeRequest(
            name="traversal",
            needed_capability="traverse",
        )
        result = forge.forge(request)
        assert result.success is False
        assert result.registered is False
        assert "Path traversal detected" in result.error

    def test_provider_test_command_failure_prevents_registration(self) -> None:
        """Provider test_command failure prevents registration."""
        registry = _make_registry()
        shadow = ShadowWorld()
        provider = _make_fake_provider(
            files={"bad.py": "print('bad')"},
            manifest={
                "name": "bad_test",
                "version": "0.1.0",
                "description": "Bad test",
                "verifier": "echo ok",
            },
            test_command=["bash", "-c", "exit 1"],
        )
        forge = InstrumentForge(registry, shadow, provider)
        request = ForgeRequest(
            name="bad_test",
            needed_capability="bad_test",
        )
        result = forge.forge(request)
        assert result.success is False
        assert result.registered is False
        assert "test command failed" in result.error

    def test_no_verifier_command_uses_manifest_verifier(self) -> None:
        """If no verifier_command in request, but manifest has verifier, registration proceeds."""
        registry = _make_registry()
        shadow = ShadowWorld()
        provider = _make_fake_provider(
            files={"simple.py": "print('simple')"},
            manifest={
                "name": "simple",
                "version": "0.1.0",
                "description": "Simple instrument",
                "verifier": "echo ok",
            },
        )
        forge = InstrumentForge(registry, shadow, provider)
        request = ForgeRequest(
            name="simple",
            needed_capability="simple",
            # No verifier_command, so only manifest verifier is checked
        )
        result = forge.forge(request)
        assert result.success is True
        assert result.registered is True


class TestDeepSeekInstrumentProvider(unittest.TestCase):
    def test_missing_api_key_raises_value_error(self) -> None:
        """DeepSeekInstrumentProvider raises ValueError when no API key is available."""
        # Ensure no env vars set
        for env_var in ("DEEPSEEK_API", "DEEPSEEK_API_KEY"):
            if env_var in os.environ:
                del os.environ[env_var]
        provider = DeepSeekInstrumentProvider(api_key=None)
        request = ForgeRequest(name="test", needed_capability="test")
        with self.assertRaisesRegex(ValueError, "DeepSeek API key not provided"):
            provider(request)

    def test_constructor_with_api_key(self) -> None:
        """Constructor stores api_key and model."""
        provider = DeepSeekInstrumentProvider(api_key="sk-test", model="deepseek-chat")
        assert provider._api_key == "sk-test"
        assert provider._model == "deepseek-chat"

    def test_constructor_default_model(self) -> None:
        """Default model is deepseek-chat."""
        provider = DeepSeekInstrumentProvider(api_key="sk-test")
        assert provider._model == "deepseek-chat"

    def test_get_api_key_from_env(self) -> None:
        """_get_api_key reads from DEEPSEEK_API env var."""
        old_api = os.environ.get("DEEPSEEK_API")
        old_api_key = os.environ.get("DEEPSEEK_API_KEY")
        try:
            os.environ["DEEPSEEK_API"] = "sk-env-test"
            os.environ.pop("DEEPSEEK_API_KEY", None)
            provider = DeepSeekInstrumentProvider(api_key=None)
            assert provider._get_api_key() == "sk-env-test"
        finally:
            if old_api is None:
                os.environ.pop("DEEPSEEK_API", None)
            else:
                os.environ["DEEPSEEK_API"] = old_api
            if old_api_key is None:
                os.environ.pop("DEEPSEEK_API_KEY", None)
            else:
                os.environ["DEEPSEEK_API_KEY"] = old_api_key

    def test_get_api_key_from_env_alt(self) -> None:
        """_get_api_key reads from DEEPSEEK_API_KEY env var."""
        old_api = os.environ.get("DEEPSEEK_API")
        old_api_key = os.environ.get("DEEPSEEK_API_KEY")
        try:
            os.environ.pop("DEEPSEEK_API", None)
            os.environ["DEEPSEEK_API_KEY"] = "sk-env-alt"
            provider = DeepSeekInstrumentProvider(api_key=None)
            assert provider._get_api_key() == "sk-env-alt"
        finally:
            if old_api is None:
                os.environ.pop("DEEPSEEK_API", None)
            else:
                os.environ["DEEPSEEK_API"] = old_api
            if old_api_key is None:
                os.environ.pop("DEEPSEEK_API_KEY", None)
            else:
                os.environ["DEEPSEEK_API_KEY"] = old_api_key

    def test_get_api_key_prefers_constructor(self) -> None:
        """Constructor api_key takes precedence over env vars."""
        provider = DeepSeekInstrumentProvider(api_key="sk-ctor")
        assert provider._get_api_key() == "sk-ctor"
