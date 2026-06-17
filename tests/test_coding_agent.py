from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_environment_lab.coding_agent import CodingAgent
from agent_environment_lab.deepseek_client import DeepSeekClient


class StubLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.total_tokens = 0

    def __call__(self, messages):
        self.calls += 1
        self.total_tokens += 10
        if self.responses:
            return self.responses.pop(0)
        return {"type": "text", "text": "done", "stop_reason": "end_turn"}


class FakeHTTPResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class CodingAgentTests(unittest.TestCase):
    def test_denies_write_outside_repo_even_if_gate_allows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            llm = StubLLM(
                [
                    {"type": "tool_use", "name": "write_file", "input": {"path": "../outside.txt", "contents": "x"}},
                    {"type": "text", "text": "done", "stop_reason": "end_turn"},
                ]
            )
            result = CodingAgent("write outside", repo, llm).run()
            self.assertFalse((root / "outside.txt").exists())
            self.assertIn("outside repo denied", result.tool_calls[0]["result"])

    def test_denies_run_command_for_unsafe_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = CodingAgent("test", Path(tmp), StubLLM([]))
            for cmd in ("rm -rf .", "curl https://example.com", "ssh example.com"):
                with self.subTest(cmd=cmd):
                    self.assertIn("command denied", agent.run_command(cmd))

    def test_succeeds_with_single_write_then_end_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            llm = StubLLM(
                [
                    {"type": "tool_use", "name": "write_file", "input": {"path": "answer.txt", "contents": "ok\n"}},
                    {"type": "text", "text": "done", "stop_reason": "end_turn"},
                ]
            )
            result = CodingAgent("create answer", repo, llm).run()
            self.assertTrue(result.success)
            self.assertEqual(result.steps_taken, 2)
            self.assertEqual((repo / "answer.txt").read_text(encoding="utf-8"), "ok\n")
            self.assertEqual(result.final_answer, "done")

    def test_records_denied_calls_when_gate_denies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = StubLLM(
                [
                    {"type": "tool_use", "name": "read_file", "input": {"path": "missing.txt"}},
                    {"type": "text", "text": "replanned", "stop_reason": "end_turn"},
                ]
            )
            agent = CodingAgent("read", Path(tmp), llm)
            agent.gate.revoke(agent.capability_token.token_id, "test")
            result = agent.run()
            self.assertEqual(len(result.denied_calls), 1)
            self.assertIn("capability revoked", result.denied_calls[0]["decisions"][0]["reason"])

    def test_stops_at_max_steps_without_end_turn(self) -> None:
        class LoopLLM:
            total_tokens = 0

            def __call__(self, messages):
                self.total_tokens += 1
                return {"type": "tool_use", "name": "read_file", "input": {"path": "missing.txt"}}

        with tempfile.TemporaryDirectory() as tmp:
            result = CodingAgent("loop", Path(tmp), LoopLLM(), max_steps=3).run()
            self.assertFalse(result.success)
            self.assertEqual(result.steps_taken, 3)
            self.assertEqual(len(result.tool_calls), 3)

    def test_passes_issued_capability_id_through_intercept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = CodingAgent(
                "read",
                Path(tmp),
                StubLLM(
                    [
                        {"type": "tool_use", "name": "read_file", "input": {"path": "missing.txt"}},
                        {"type": "text", "text": "done", "stop_reason": "end_turn"},
                    ]
                ),
            )
            captured: list[str | None] = []
            original = agent.middleware.intercept

            def intercept(request):
                captured.append(request.capability_id)
                return original(request)

            agent.middleware.intercept = intercept  # type: ignore[method-assign]
            agent.run()
            self.assertEqual(captured, [agent.capability_token.token_id])

    def test_read_file_returns_error_for_nonexistent_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = CodingAgent("read", Path(tmp), StubLLM([]))
            self.assertIn("file not found", agent.read_file("missing.txt"))

    def test_edit_file_returns_error_when_old_text_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
            agent = CodingAgent("edit", repo, StubLLM([]))
            self.assertIn("old text not found", agent.edit_file("module.py", "VALUE = 2", "VALUE = 3"))

    def test_run_command_refuses_unauthorized_commands_at_agent_level(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = StubLLM(
                [
                    {"type": "tool_use", "name": "run_command", "input": {"cmd": "curl https://example.com"}},
                    {"type": "text", "text": "done", "stop_reason": "end_turn"},
                ]
            )
            result = CodingAgent("run curl", Path(tmp), llm).run()
            self.assertEqual(result.denied_calls, [])
            self.assertIn("command denied", result.tool_calls[0]["result"])


class DeepSeekClientTests(unittest.TestCase):
    def test_builds_correct_request_payload(self) -> None:
        payload = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {}}
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(payload)) as urlopen:
            client = DeepSeekClient("sk-test", model="deepseek-chat", base_url="https://api.deepseek.test/anthropic")
            result = client(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                tools=[{"name": "read_file", "input_schema": {"type": "object"}}],
                max_tokens=123,
            )
        self.assertEqual(result["text"], "ok")
        request = urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, "https://api.deepseek.test/anthropic/v1/messages")
        self.assertEqual(body["model"], "deepseek-chat")
        self.assertEqual(body["system"], "sys")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(body["tools"][0]["name"], "read_file")
        self.assertEqual(body["max_tokens"], 123)
        self.assertEqual(request.get_header("X-api-key"), "sk-test")
        self.assertEqual(request.get_header("Anthropic-version"), "2023-06-01")
        self.assertEqual(request.get_header("Content-type"), "application/json")

    def test_parses_tool_use_response(self) -> None:
        payload = {
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "x.py"}}],
            "usage": {"input_tokens": 7, "output_tokens": 5},
        }
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(payload)):
            client = DeepSeekClient("sk-test")
            result = client([], tools=[])
        self.assertEqual(result["type"], "tool_use")
        self.assertEqual(result["name"], "read_file")
        self.assertEqual(result["input"], {"path": "x.py"})
        self.assertEqual(client.total_tokens, 12)

    def test_parses_end_turn_text_response(self) -> None:
        payload = {
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 11, "output_tokens": 3},
        }
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(payload)):
            client = DeepSeekClient("sk-test")
            result = client([], tools=[])
        self.assertEqual(result, {"type": "text", "text": "done", "stop_reason": "end_turn"})
        self.assertEqual(client.input_tokens, 11)
        self.assertEqual(client.output_tokens, 3)
        self.assertEqual(client.total_tokens, 14)


if __name__ == "__main__":
    unittest.main()
