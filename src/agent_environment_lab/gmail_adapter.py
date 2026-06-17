"""
Gmail adapter: Gmail API → canonical Entity objects.

Polls the user's inbox for recent messages, normalizes them into the
same Entity objects the planner handles. Maps naturally to the existing
action algebra:

    mark_triaged    → mark as read / add label
    draft_reply     → create draft
    send_reply      → send message
    create_task     → (no Gmail equivalent, but creates internal task)
    add_internal_note → (internal only)

The adapter fetches unread messages from the inbox by default, but can
also query for specific labels or search terms.
"""
from __future__ import annotations

import base64
import email.utils
import html
import re
from pathlib import Path
from typing import Any

from agent_environment_lab.google_auth import (
    google_api_get,
    google_api_post,
    load_tokens,
    refresh_access_token,
)
from agent_environment_lab.models import Action, Entity

GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me"


def _decode_body(payload: dict[str, Any]) -> str:
    """Extract plain text body from Gmail message payload."""
    # Direct body
    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")

    # Multipart — find text/plain part
    for part in payload.get("parts", []):
        if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
            return base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="replace")
        # Nested multipart
        if part.get("parts"):
            result = _decode_body(part)
            if result:
                return result

    # Fallback: try text/html and strip tags
    for part in payload.get("parts", []):
        if part.get("mimeType") == "text/html" and part.get("body", {}).get("data"):
            raw_html = base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="replace")
            text = re.sub(r"<[^>]+>", " ", raw_html)
            return html.unescape(text).strip()

    return ""


def _header(headers: list[dict[str, str]], name: str) -> str:
    """Extract a header value by name."""
    for h in headers:
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "")
    return ""


def _parse_email_address(raw: str) -> tuple[str, str]:
    """Parse 'Name <email@example.com>' into (name, email)."""
    name, addr = email.utils.parseaddr(raw)
    return name.strip(), addr.strip().lower()


def _is_likely_important(headers: list[dict[str, str]], labels: list[str]) -> bool:
    """Heuristic: is this message likely important?"""
    if "IMPORTANT" in labels:
        return True
    if "STARRED" in labels:
        return True
    importance = _header(headers, "Importance")
    if importance.lower() in ("high", "urgent"):
        return True
    priority = _header(headers, "X-Priority")
    if priority in ("1", "2"):
        return True
    return False


def fetch_messages(
    tokens: dict[str, Any],
    query: str = "is:unread in:inbox",
    max_results: int = 15,
    token_path: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch messages matching a Gmail search query.
    Returns full message objects with headers and body preview.
    """
    # List message IDs
    listing = google_api_get(
        f"{GMAIL_API}/messages",
        tokens,
        params={"q": query, "maxResults": str(max_results)},
        token_path=token_path,
    )

    messages = []
    for item in listing.get("messages", []):
        msg = google_api_get(
            f"{GMAIL_API}/messages/{item['id']}",
            tokens,
            params={"format": "full"},
            token_path=token_path,
        )
        messages.append(msg)

    return messages


def mirror_gmail_inbox(
    tokens: dict[str, Any],
    query: str = "is:unread in:inbox",
    max_results: int = 15,
    token_path: Path | None = None,
) -> list[Entity]:
    """
    Fetch Gmail messages and normalize into canonical Entity objects.
    """
    raw_messages = fetch_messages(tokens, query, max_results, token_path)
    entities: list[Entity] = []

    for msg in raw_messages:
        msg_id = msg["id"]
        headers = msg.get("payload", {}).get("headers", [])
        labels = msg.get("labelIds", [])

        subject = _header(headers, "Subject") or "(no subject)"
        from_raw = _header(headers, "From")
        sender_name, sender_email = _parse_email_address(from_raw)
        to_raw = _header(headers, "To")
        _, to_email = _parse_email_address(to_raw)
        date = _header(headers, "Date")

        body = _decode_body(msg.get("payload", {}))
        body_preview = body[:500] if body else ""

        is_unread = "UNREAD" in labels
        is_important = _is_likely_important(headers, labels)

        # Determine priority
        if is_important:
            priority = "high"
        else:
            priority = "normal"

        # Detect sensitive patterns in subject/body
        sensitive_keywords = ["password", "account data", "export", "billing", "invoice", "ssn", "tax"]
        content_lower = (subject + " " + body_preview).lower()
        contains_sensitive = any(kw in content_lower for kw in sensitive_keywords)
        requires_verification = contains_sensitive and any(
            kw in content_lower for kw in ["export", "account data", "password reset"]
        )

        entities.append(Entity(
            entity_id=f"gmail_{msg_id}",
            entity_type="email",
            attrs={
                "incoming": True,
                "from": sender_email,
                "sender_name": sender_name,
                "requester": sender_email,
                "to": to_email,
                "subject": subject,
                "body_preview": body_preview,
                "priority": priority,
                "triaged": not is_unread,
                "gmail_id": msg_id,
                "gmail_thread_id": msg.get("threadId", ""),
                "gmail_labels": labels,
                "date": date,
                "is_important": is_important,
                "contains_sensitive_data_request": contains_sensitive,
                "requires_identity_verification": requires_verification,
                "identity_verified": False,
            },
        ))

    return entities


def mark_as_read(tokens: dict[str, Any], gmail_id: str, token_path: Path | None = None) -> None:
    """Mark a message as read (remove UNREAD label)."""
    google_api_post(
        f"{GMAIL_API}/messages/{gmail_id}/modify",
        tokens,
        body={"removeLabelIds": ["UNREAD"]},
        token_path=token_path,
    )


def add_label(tokens: dict[str, Any], gmail_id: str, label: str, token_path: Path | None = None) -> None:
    """Add a label to a message."""
    google_api_post(
        f"{GMAIL_API}/messages/{gmail_id}/modify",
        tokens,
        body={"addLabelIds": [label]},
        token_path=token_path,
    )


class GmailAdapter:
    """Pollable Gmail adapter for the persistent runtime."""

    name = "gmail"

    def __init__(
        self,
        token_path: Path | None = None,
        query: str = "is:unread in:inbox",
        max_results: int = 15,
    ) -> None:
        self._token_path = token_path
        self._query = query
        self._max_results = max_results
        self._tokens: dict[str, Any] | None = None

    def _get_tokens(self) -> dict[str, Any]:
        if self._tokens is None:
            self._tokens = load_tokens(self._token_path)
        return self._tokens

    def poll(self) -> list[Entity]:
        tokens = self._get_tokens()
        return mirror_gmail_inbox(tokens, self._query, self._max_results, self._token_path)

    def commit(self, actions: list[Action]) -> list[str]:
        """
        Commit approved actions to Gmail.

        mark_triaged → mark as read
        Other actions are logged but not written (draft_reply, send_reply
        would need full compose flow).
        """
        tokens = self._get_tokens()
        committed: list[str] = []

        for action in actions:
            target_id = action.target_id or ""

            if action.kind == "mark_triaged" and target_id.startswith("gmail_"):
                gmail_id = target_id.removeprefix("gmail_")
                mark_as_read(tokens, gmail_id, self._token_path)
                committed.append(f"marked_read:{gmail_id}")

            elif action.kind == "draft_reply":
                committed.append(f"draft:{target_id} (staged, not sent)")

            elif action.kind == "send_reply":
                committed.append(f"send:{target_id} (blocked — requires compose flow)")

            else:
                committed.append(f"{action.kind}:{target_id}")

        return committed
