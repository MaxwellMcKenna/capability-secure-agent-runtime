"""
HTTP Agent Port: networkable Agent Port v0 over HTTP.

Provides server and client classes for agent communication over HTTP
using only stdlib modules (http.server, threading, urllib.request).
"""

from __future__ import annotations

import json
import threading
import urllib.request
import urllib.error
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Any
from .agent_port import AgentPort, InProcessAgentTransport, SignedEnvelope


class _AgentPortHTTPHandler(BaseHTTPRequestHandler):
    """HTTP request handler for AgentPortHTTPServer."""

    server_version = "AgentPortHTTP/0.1"

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            return {}
        raw = self.rfile.read(content_length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"ok": True})
        elif self.path.startswith("/messages/receive"):
            from urllib.parse import urlparse, parse_qs
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            agent_ids = params.get("agent_id")
            if not agent_ids:
                self._send_json(400, {"error": "Missing agent_id parameter"})
                return
            agent_id = agent_ids[0]
            server: AgentPortHTTPServer = self.server._agent_port_server  # type: ignore
            envelopes = server.agent_port.receive_verified(agent_id)
            self._send_json(200, {
                "envelopes": [env.to_dict() for env in envelopes]
            })
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        server: AgentPortHTTPServer = self.server._agent_port_server  # type: ignore
        if self.path == "/agents/register":
            body = self._read_body()
            agent_id = body.get("agent_id")
            secret = body.get("secret")
            if not agent_id or not secret:
                self._send_json(400, {"error": "agent_id and secret required"})
                return
            try:
                server.agent_port.register_agent(agent_id, secret.encode("utf-8"))
                self._send_json(200, {"ok": True, "agent_id": agent_id})
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
        elif self.path == "/messages/send":
            body = self._read_body()
            sender_id = body.get("sender_id")
            recipient_id = body.get("recipient_id")
            message_type = body.get("message_type")
            payload = body.get("payload")
            if not all([sender_id, recipient_id, message_type, payload is not None]):
                self._send_json(400, {"error": "sender_id, recipient_id, message_type, payload required"})
                return
            try:
                envelope = server.agent_port.send(
                    sender_id=sender_id,
                    recipient_id=recipient_id,
                    message_type=message_type,
                    payload=payload,
                )
                self._send_json(200, {"ok": True, "envelope": envelope.to_dict()})
            except KeyError as e:
                self._send_json(400, {"error": str(e)})
        else:
            self._send_json(404, {"error": "Not found"})

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default logging for cleaner test output."""
        pass


class AgentPortHTTPServer:
    """HTTP server wrapping AgentPort/InProcessAgentTransport."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        agent_port: AgentPort | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.agent_port = agent_port or AgentPort(
            transport=InProcessAgentTransport()
        )
        self._httpd: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def server_url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("Server not started")
        return f"http://{self.host}:{self._httpd.server_port}"

    def start(self) -> None:
        if self._httpd is not None:
            return  # Already started

        class Handler(_AgentPortHTTPHandler):
            pass

        self._httpd = HTTPServer((self.host, self.port), Handler)
        self._httpd._agent_port_server = self  # type: ignore
        self.port = self._httpd.server_port

        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None


class AgentPortHTTPClient:
    """HTTP client for AgentPortHTTPServer."""

    def __init__(self, server_url: str) -> None:
        self.server_url = server_url.rstrip("/")

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.server_url}{path}"
        data = json.dumps(body).encode("utf-8") if body else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            try:
                return json.loads(error_body)
            except json.JSONDecodeError:
                return {"error": error_body}

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def register_agent(self, agent_id: str, secret: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/agents/register",
            {"agent_id": agent_id, "secret": secret},
        )

    def send(
        self,
        sender_id: str,
        recipient_id: str,
        message_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/messages/send",
            {
                "sender_id": sender_id,
                "recipient_id": recipient_id,
                "message_type": message_type,
                "payload": payload,
            },
        )

    def receive(self, agent_id: str) -> dict[str, Any]:
        return self._request("GET", f"/messages/receive?agent_id={agent_id}")
