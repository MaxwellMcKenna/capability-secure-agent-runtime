"""
Instrument Forge: synthesize, test, and register instruments.

Provides ForgeRequest, ForgeResult, InstrumentForge, and
DeepSeekInstrumentProvider for creating instruments from
capability descriptions.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .instrument import InstrumentManifest, InstrumentRegistry
from .shadow_world import ShadowWorld


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class ForgeRequest:
    """Request to forge a new instrument."""
    name: str
    needed_capability: str
    context: str = ""
    constraints: str = ""
    verifier_command: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForgeResult:
    """Result of a forge operation."""
    success: bool = False
    instrument_id: str = ""
    branch_id: str = ""
    manifest: InstrumentManifest | None = None
    stdout: str = ""
    stderr: str = ""
    error: str = ""
    registered: bool = False


class InstrumentForge:
    """
    Forge instruments from capability descriptions.

    Uses a provider (e.g., DeepSeek) to generate instrument files and
    manifest, then tests and verifies them in a ShadowWorld branch
    before registering.
    """

    def __init__(
        self,
        registry: InstrumentRegistry,
        shadow_world: ShadowWorld,
        provider: Callable[[ForgeRequest], dict],
    ) -> None:
        self._registry = registry
        self._shadow_world = shadow_world
        self._provider = provider

    def forge(self, request: ForgeRequest) -> ForgeResult:
        """Run the full forge pipeline: branch, write, test, verify, register."""
        result = ForgeResult()

        # 1. Create branch
        try:
            branch = self._shadow_world.create_branch()
        except Exception as e:
            result.error = f"Failed to create branch: {e}"
            return result
        result.branch_id = branch.branch_id

        # 2. Call provider
        try:
            provider_output = self._provider(request)
        except Exception as e:
            result.error = f"Provider call failed: {e}"
            self._shadow_world.abort(branch.branch_id)
            return result

        files = provider_output.get("files", {})
        manifest_data = provider_output.get("manifest", {})
        test_command = provider_output.get("test_command")

        # Validate manifest has verifier
        verifier = manifest_data.get("verifier", "")
        if not verifier.strip():
            result.error = "Provider manifest missing non-empty verifier"
            self._shadow_world.abort(branch.branch_id)
            return result

        # 3. Write provider files into branch
        branch_root = Path(self._shadow_world._get_branch_root(branch.branch_id))
        for file_path, content in files.items():
            # Reject path traversal
            normalized = Path(file_path).as_posix()
            if ".." in normalized.split("/") or normalized.startswith("/"):
                result.error = f"Path traversal detected in file name: {file_path}"
                self._shadow_world.abort(branch.branch_id)
                return result
            full_path = branch_root / normalized
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(content)

        # 4. Run provider test_command if present
        if test_command:
            test_result = self._shadow_world.run(branch.branch_id, test_command)
            result.stdout = test_result.stdout
            result.stderr = test_result.stderr
            if test_result.returncode != 0 or test_result.timed_out:
                result.error = f"Provider test command failed with returncode {test_result.returncode}"
                self._shadow_world.abort(branch.branch_id)
                return result

        # 5. Run verifier_command if present
        if request.verifier_command:
            verify_result = self._shadow_world.verify(branch.branch_id, request.verifier_command)
            result.stdout += verify_result.stdout
            result.stderr += verify_result.stderr
            if verify_result.returncode != 0 or verify_result.timed_out:
                result.error = f"Verifier command failed with returncode {verify_result.returncode}"
                self._shadow_world.abort(branch.branch_id)
                return result

        # 6. Register manifest
        instrument_id = manifest_data.get("instrument_id", _generate_id())
        manifest = InstrumentManifest(
            instrument_id=instrument_id,
            name=manifest_data.get("name", request.name),
            version=manifest_data.get("version", "0.1.0"),
            description=manifest_data.get("description", ""),
            input_schema=manifest_data.get("input_schema", {}),
            output_schema=manifest_data.get("output_schema", {}),
            required_capabilities=tuple(manifest_data.get("required_capabilities", [])),
            verifier=verifier,
            cost_model=manifest_data.get("cost_model", ""),
            risk=manifest_data.get("risk", "low"),
            provenance=manifest_data.get("provenance", ""),
        )
        try:
            self._registry.register(manifest)
            result.registered = True
        except ValueError as e:
            result.error = f"Registration failed: {e}"
            self._shadow_world.abort(branch.branch_id)
            return result

        result.success = True
        result.instrument_id = instrument_id
        result.manifest = manifest
        return result


class DeepSeekInstrumentProvider:
    """
    Provider that calls DeepSeek API to generate instrument code.

    Uses the chat/completions endpoint with strict JSON output.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "deepseek-chat",
    ) -> None:
        self._api_key = api_key
        self._model = model

    def _get_api_key(self) -> str:
        key = self._api_key or os.environ.get("DEEPSEEK_API") or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError(
                "DeepSeek API key not provided. Set DEEPSEEK_API or DEEPSEEK_API_KEY "
                "environment variable, or pass api_key to constructor."
            )
        return key

    def __call__(self, request: ForgeRequest) -> dict:
        """Call DeepSeek API and return parsed JSON response."""
        import urllib.request
        import urllib.error

        api_key = self._get_api_key()

        system_prompt = (
            "You are an instrument generator. Given a capability description, "
            "you must output ONLY valid JSON with no additional text. "
            "The JSON must have the following structure:\n"
            "{\n"
            '  "files": {"relative/path.py": "file content", ...},\n'
            '  "manifest": {\n'
            '    "name": "...",\n'
            '    "version": "0.1.0",\n'
            '    "description": "...",\n'
            '    "input_schema": {},\n'
            '    "output_schema": {},\n'
            '    "required_capabilities": [],\n'
            '    "verifier": "non-empty verifier string",\n'
            '    "cost_model": "",\n'
            '    "risk": "low",\n'
            '    "provenance": ""\n'
            "  },\n"
            '  "test_command": ["python3", "relative/path.py"]\n'
            "}\n"
            "The verifier field must be non-empty."
        )

        user_prompt = (
            f"Name: {request.name}\n"
            f"Needed capability: {request.needed_capability}\n"
            f"Context: {request.context}\n"
            f"Constraints: {request.constraints}\n"
            f"Metadata: {json.dumps(request.metadata)}\n"
        )

        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 4096,
            "temperature": 0.2,
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            "https://api.deepseek.com/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=600) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"DeepSeek API HTTP {e.code}: {error_body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"DeepSeek API connection error: {e}") from e

        try:
            response_data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Invalid JSON response from DeepSeek: {e}") from e

        choices = response_data.get("choices", [])
        if not choices:
            raise RuntimeError("DeepSeek API returned no choices")

        message = choices[0].get("message", {})
        content = message.get("content", "")

        # Try to extract JSON from the response
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Failed to parse DeepSeek response as JSON: {e}\nResponse: {content}") from e
