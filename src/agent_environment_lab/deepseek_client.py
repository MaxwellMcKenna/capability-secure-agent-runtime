"""DeepSeek Anthropic-format client used by the capability coding agent."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-chat",
        base_url: str = "https://api.deepseek.com/anthropic",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        payload = self._payload(messages, tools or [], max_tokens)
        request = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return {"type": "text", "text": f"ERROR: {_http_error_text(exc)}", "stop_reason": "error"}
        except urllib.error.URLError as exc:
            return {"type": "text", "text": f"ERROR: {exc}", "stop_reason": "error"}

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return {"type": "text", "text": f"ERROR: invalid JSON response: {exc}", "stop_reason": "error"}

        self._record_usage(data.get("usage"))
        content = data.get("content")
        stop_reason = data.get("stop_reason", "end_turn")
        if not isinstance(content, list) or not content:
            return {"type": "text", "text": "", "stop_reason": stop_reason}
        tool_use_block = next(
            (b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"),
            None,
        )
        if tool_use_block is not None:
            block = dict(tool_use_block)
            block.setdefault("stop_reason", stop_reason)
            return block
        first = content[0]
        if not isinstance(first, dict):
            return {"type": "text", "text": str(first), "stop_reason": stop_reason}
        block = dict(first)
        if block.get("type") == "text":
            block.setdefault("stop_reason", stop_reason)
        return block

    def _payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        outbound_messages: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                system_parts.append(str(message.get("content", "")))
                continue
            if role in {"user", "assistant"}:
                outbound_messages.append({"role": role, "content": message.get("content", "")})
                continue
            if role == "tool":
                outbound_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": str(message.get("tool_use_id", "toolu_local")),
                                "content": str(message.get("content", "")),
                            }
                        ],
                    }
                )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": outbound_messages,
            "tools": tools,
            "max_tokens": max_tokens,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        return payload

    def _record_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        input_tokens = _int(usage.get("input_tokens"))
        output_tokens = _int(usage.get("output_tokens"))
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += input_tokens + output_tokens


def _http_error_text(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8")
    except Exception:
        body = ""
    if body:
        return f"HTTP {exc.code}: {body}"
    return f"HTTP {exc.code}: {exc.reason}"


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


__all__ = ["DeepSeekClient"]
