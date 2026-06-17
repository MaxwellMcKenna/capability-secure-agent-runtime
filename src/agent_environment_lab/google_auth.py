"""
Google OAuth2 token management.

Handles token storage, refresh, and the one-time authorization flow.
No external dependencies — uses urllib + json.

Token file lives at data/google_tokens.json and looks like:
{
    "client_id": "...",
    "client_secret": "...",
    "refresh_token": "...",
    "access_token": "...",
    "expires_at": 1234567890
}

Setup flow (run once):
    PYTHONPATH=src python3 -m agent_environment_lab.google_auth

This opens a browser for Google login, captures the auth code, exchanges
it for tokens, and saves them. After that, the adapters handle refresh
automatically.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

TOKEN_PATH = Path(__file__).resolve().parents[2] / "data" / "google_tokens.json"

# Scopes needed by our adapters
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events",
]

TOKEN_URL = "https://oauth2.googleapis.com/token"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"


def load_tokens(path: Path | None = None) -> dict[str, Any]:
    """Load saved tokens from disk."""
    p = path or TOKEN_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"No token file at {p}. Run the setup flow first:\n"
            f"  PYTHONPATH=src python3 -m agent_environment_lab.google_auth"
        )
    with p.open("r") as f:
        return json.load(f)


def save_tokens(tokens: dict[str, Any], path: Path | None = None) -> None:
    """Save tokens to disk."""
    p = path or TOKEN_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        json.dump(tokens, f, indent=2)


def refresh_access_token(tokens: dict[str, Any], path: Path | None = None) -> str:
    """
    Refresh the access token if expired. Returns a valid access token.
    Saves updated tokens to disk.
    """
    expires_at = tokens.get("expires_at", 0)
    if time.time() < expires_at - 60:
        return tokens["access_token"]

    data = urllib.parse.urlencode({
        "client_id": tokens["client_id"],
        "client_secret": tokens["client_secret"],
        "refresh_token": tokens["refresh_token"],
        "grant_type": "refresh_token",
    }).encode()

    req = urllib.request.Request(TOKEN_URL, data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")

    with urllib.request.urlopen(req, timeout=15) as resp:
        result = json.loads(resp.read())

    tokens["access_token"] = result["access_token"]
    tokens["expires_at"] = int(time.time()) + result.get("expires_in", 3600)
    save_tokens(tokens, path)
    return tokens["access_token"]


def google_api_get(
    url: str,
    tokens: dict[str, Any],
    params: dict[str, str] | None = None,
    token_path: Path | None = None,
) -> Any:
    """Make an authenticated GET request to a Google API."""
    access_token = refresh_access_token(tokens, token_path)

    if params:
        url = url + "?" + urllib.parse.urlencode(params)

    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    })

    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def google_api_post(
    url: str,
    tokens: dict[str, Any],
    body: dict[str, Any] | None = None,
    token_path: Path | None = None,
) -> Any:
    """Make an authenticated POST request to a Google API."""
    access_token = refresh_access_token(tokens, token_path)

    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    })

    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


# --- Setup flow (run as main) ---

def _exchange_code(client_id: str, client_secret: str, code: str, redirect_uri: str) -> dict[str, Any]:
    """Exchange authorization code for tokens."""
    data = urllib.parse.urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "code": code,
        "grant_type": "authorization_code",
        "redirect_uri": redirect_uri,
    }).encode()

    req = urllib.request.Request(TOKEN_URL, data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")

    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def setup_flow(
    token_path: Path | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
) -> None:
    """
    OAuth2 setup. Run once to authorize.

    Uses a temporary localhost server to capture the redirect — no
    deprecated OOB flow.
    """
    import http.server
    import threading
    import webbrowser

    p = token_path or TOKEN_PATH

    if not client_id:
        client_id = os.environ.get("GOOGLE_CLIENT_ID") or input("Client ID: ").strip()
    if not client_secret:
        client_secret = os.environ.get("GOOGLE_CLIENT_SECRET") or input("Client Secret: ").strip()

    if not client_id or not client_secret:
        print("Error: both client_id and client_secret are required.")
        return

    # Spin up a temporary local server to capture the OAuth redirect
    redirect_port = 8085
    redirect_uri = f"http://localhost:{redirect_port}"
    captured_code: list[str] = []  # mutable container for the closure

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = urllib.parse.urlparse(self.path).query
            params = urllib.parse.parse_qs(query)
            code = params.get("code", [None])[0]
            if code:
                captured_code.append(code)
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<h2>Authorization complete. You can close this tab.</h2>")
            else:
                error = params.get("error", ["unknown"])[0]
                self.send_response(400)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(f"<h2>Error: {error}</h2>".encode())

        def log_message(self, *args: Any) -> None:
            pass  # suppress request logs

    server = http.server.HTTPServer(("localhost", redirect_port), _Handler)

    auth_params = urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "consent",
    })
    auth_url = f"{AUTH_URL}?{auth_params}"

    print("Opening browser for Google authorization...")
    print(f"If it doesn't open, visit:\n  {auth_url}")
    webbrowser.open(auth_url)
    print("Waiting for authorization...")

    # Handle one request (the redirect)
    server.handle_request()
    server.server_close()

    if not captured_code:
        print("Error: no authorization code received.")
        return

    code = captured_code[0]
    print("Exchanging code for tokens...")
    result = _exchange_code(client_id, client_secret, code, redirect_uri)

    if "refresh_token" not in result:
        print("Error: no refresh token in response. Try revoking access at")
        print("  https://myaccount.google.com/permissions")
        print("and running setup again.")
        return

    tokens = {
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": result["refresh_token"],
        "access_token": result["access_token"],
        "expires_at": int(time.time()) + result.get("expires_in", 3600),
    }

    save_tokens(tokens, p)
    print(f"\nTokens saved to {p}")
    print("Setup complete. The adapters will refresh automatically.")


if __name__ == "__main__":
    setup_flow()
