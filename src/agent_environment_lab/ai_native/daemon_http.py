"""
AIDaemon HTTP governance API.

Exposes the AIDaemon through a local HTTP API for machine-native control.
Uses stdlib only (http.server, urllib, json).
"""

from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable
from urllib.request import Request, urlopen
from urllib.error import URLError

from agent_environment_lab.ai_native.daemon import AIDaemon


def _json_response(handler: BaseHTTPRequestHandler, code: int, data: Any) -> None:
    """Send a JSON response."""
    body = json.dumps(data, default=str).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _read_json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    """Read and parse JSON request body."""
    content_length = int(handler.headers.get("Content-Length", 0))
    if content_length == 0:
        return {}
    raw = handler.rfile.read(content_length)
    return json.loads(raw.decode("utf-8"))


class _AIDaemonHTTPRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler that delegates to an AIDaemon instance."""

    daemon: AIDaemon = None  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default logging."""
        pass

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/health":
            self._handle_health()
        elif path == "/status":
            self._handle_status()
        elif path == "/intent/list":
            self._handle_intent_list()
        elif path == "/namespace/list":
            prefix = query.get("prefix", [None])[0]
            self._handle_namespace_list(prefix)
        elif path == "/ledger/replay":
            self._handle_ledger_replay()
        else:
            _json_response(self, 404, {"error": f"Not found: {self.path}"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path == "/intent/create":
            self._handle_intent_create()
        elif path == "/capsule/create":
            self._handle_capsule_create()
        elif path == "/grant/issue":
            self._handle_grant_issue()
        elif path == "/affordances/discover":
            self._handle_affordances_discover()
        elif path == "/tick":
            self._handle_tick()
        else:
            _json_response(self, 404, {"error": f"Not found: {self.path}"})

    def _handle_health(self) -> None:
        _json_response(self, 200, {"status": "ok"})

    def _handle_status(self) -> None:
        try:
            status = self.daemon.status()
            _json_response(self, 200, status)
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_intent_create(self) -> None:
        try:
            body = _read_json_body(self)
            owner = body.get("owner", "")
            goal = body.get("goal", "")
            budget = body.get("budget")
            metadata = body.get("metadata")
            if not owner or not goal:
                _json_response(self, 400, {"error": "owner and goal are required"})
                return
            result = self.daemon.create_intent(
                owner=owner,
                goal=goal,
                budget=budget,
                metadata=metadata,
            )
            _json_response(self, 201, result)
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_intent_list(self) -> None:
        try:
            intents = self.daemon.intents.list()
            data = [
                {
                    "intent_id": c.intent_id,
                    "owner": c.owner,
                    "goal": c.goal,
                    "status": c.status,
                    "budget": c.budget,
                    "created_at": c.created_at,
                }
                for c in intents
            ]
            _json_response(self, 200, {"intents": data, "count": len(data)})
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_capsule_create(self) -> None:
        try:
            body = _read_json_body(self)
            owner = body.get("owner", "")
            title = body.get("title", "")
            intent_id = body.get("intent_id")
            metadata = body.get("metadata")
            if not owner or not title:
                _json_response(self, 400, {"error": "owner and title are required"})
                return
            result = self.daemon.create_capsule(
                owner=owner,
                title=title,
                intent_id=intent_id,
                metadata=metadata,
            )
            _json_response(self, 201, result)
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_grant_issue(self) -> None:
        try:
            body = _read_json_body(self)
            intent_id = body.get("intent_id", "")
            subject = body.get("subject", "")
            adapter = body.get("adapter", "*")
            allowed_actions = tuple(body.get("allowed_actions", ["*"]))
            metadata = body.get("metadata")
            if not intent_id or not subject:
                _json_response(self, 400, {"error": "intent_id and subject are required"})
                return
            result = self.daemon.grant(
                intent_id=intent_id,
                subject=subject,
                adapter=adapter,
                allowed_actions=allowed_actions,
                metadata=metadata,
            )
            _json_response(self, 201, result)
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_affordances_discover(self) -> None:
        try:
            body = _read_json_body(self)
            root = body.get("root")
            affordances = self.daemon.discover_affordances(root=root)
            _json_response(self, 200, {"affordances": affordances, "count": len(affordances)})
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_tick(self) -> None:
        try:
            body = _read_json_body(self)
            intent_id = body.get("intent_id")
            result = self.daemon.tick(intent_id=intent_id)
            _json_response(self, 200, result)
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_namespace_list(self, prefix: str | None) -> None:
        try:
            entries = self.daemon.namespace.list(prefix=prefix)
            data = [
                {
                    "path": e.path,
                    "object_type": e.object_type,
                    "object_id": e.object_id,
                    "title": e.title,
                    "metadata": e.metadata,
                }
                for e in entries
            ]
            _json_response(self, 200, {"entries": data, "count": len(data)})
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})

    def _handle_ledger_replay(self) -> None:
        try:
            events = self.daemon.ledger.replay()
            data = [
                {
                    "event_id": e.event_id,
                    "event_type": e.event_type,
                    "actor_id": e.actor_id,
                    "intent_id": e.intent_id,
                    "object_ref": e.object_ref,
                    "authority_ref": e.authority_ref,
                    "evidence": e.evidence,
                    "metadata": e.metadata,
                    "timestamp": e.created_at,
                }
                for e in events
            ]
            _json_response(self, 200, {"events": data, "count": len(data)})
        except Exception as e:
            _json_response(self, 500, {"error": str(e)})


class AIDaemonHTTPServer:
    """
    HTTP server wrapping an AIDaemon instance.

    Provides a local HTTP API for machine-native control.
    """

    def __init__(
        self,
        daemon: AIDaemon,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self._daemon = daemon
        self._host = host
        self._port = port
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

        # Inject daemon into handler class
        _AIDaemonHTTPRequestHandler.daemon = daemon

    @property
    def server_url(self) -> str:
        """Return the base URL of the running server."""
        if self._server is None:
            raise RuntimeError("Server not started")
        return f"http://{self._host}:{self._server.server_port}"

    def start(self) -> None:
        """Start the HTTP server in a background thread."""
        if self._server is not None:
            return

        self._server = HTTPServer(
            (self._host, self._port),
            _AIDaemonHTTPRequestHandler,
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the HTTP server."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None


class AIDaemonHTTPClient:
    """
    HTTP client for the AIDaemon HTTP API.

    Uses stdlib urllib only.
    """

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Make an HTTP request and return parsed JSON response."""
        url = f"{self._base_url}{path}"
        if params:
            query = urllib.parse.urlencode(params)
            url = f"{url}?{query}"

        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")

        req = Request(url, data=data, method=method)
        req.add_header("Content-Type", "application/json")

        try:
            with urlopen(req) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except URLError as e:
            if hasattr(e, "read"):
                raw = e.read().decode("utf-8")
                return json.loads(raw)
            raise

    def health(self) -> dict[str, Any]:
        """GET /health"""
        return self._request("GET", "/health")

    def status(self) -> dict[str, Any]:
        """GET /status"""
        return self._request("GET", "/status")

    def create_intent(
        self,
        owner: str,
        goal: str,
        budget: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """POST /intent/create"""
        body: dict[str, Any] = {"owner": owner, "goal": goal}
        if budget is not None:
            body["budget"] = budget
        if metadata is not None:
            body["metadata"] = metadata
        return self._request("POST", "/intent/create", body=body)

    def list_intents(self) -> dict[str, Any]:
        """GET /intent/list"""
        return self._request("GET", "/intent/list")

    def create_capsule(
        self,
        owner: str,
        title: str,
        intent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """POST /capsule/create"""
        body: dict[str, Any] = {"owner": owner, "title": title}
        if intent_id is not None:
            body["intent_id"] = intent_id
        if metadata is not None:
            body["metadata"] = metadata
        return self._request("POST", "/capsule/create", body=body)

    def issue_grant(
        self,
        intent_id: str,
        subject: str,
        adapter: str = "*",
        allowed_actions: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """POST /grant/issue"""
        body: dict[str, Any] = {
            "intent_id": intent_id,
            "subject": subject,
            "adapter": adapter,
            "allowed_actions": allowed_actions or ["*"],
        }
        if metadata is not None:
            body["metadata"] = metadata
        return self._request("POST", "/grant/issue", body=body)

    def discover_affordances(self, root: str | None = None) -> dict[str, Any]:
        """POST /affordances/discover"""
        body: dict[str, Any] = {}
        if root is not None:
            body["root"] = root
        return self._request("POST", "/affordances/discover", body=body)

    def tick(self, intent_id: str | None = None) -> dict[str, Any]:
        """POST /tick"""
        body: dict[str, Any] = {}
        if intent_id is not None:
            body["intent_id"] = intent_id
        return self._request("POST", "/tick", body=body)

    def list_namespace(self, prefix: str | None = None) -> dict[str, Any]:
        """GET /namespace/list?prefix=..."""
        params = {}
        if prefix is not None:
            params["prefix"] = prefix
        return self._request("GET", "/namespace/list", params=params)

    def replay_ledger(self) -> dict[str, Any]:
        """GET /ledger/replay"""
        return self._request("GET", "/ledger/replay")
