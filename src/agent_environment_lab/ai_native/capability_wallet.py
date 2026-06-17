"""
Intent-bound capability wallet bridge.

This module provides the first AI-native authority primitive: a wallet layer
that binds capabilities to IntentCell IDs. Authority belongs to a goal, not
an app.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from agent_environment_lab.capabilities import (
    CapabilityGate,
    CapabilityToken,
    Decision,
)
from agent_environment_lab.models import Action


VALID_GRANT_STATUSES = frozenset({"active", "revoked", "expired"})


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class WalletGrant:
    """A persisted grant record linking a capability token to an intent."""
    grant_id: str
    intent_id: str
    token_id: str
    subject: str
    adapter: str
    allowed_actions: tuple[str, ...]
    granted_capabilities: tuple[str, ...]
    target_ids: tuple[str, ...] | None
    caveats: tuple[str, ...]
    expires_at: str
    status: str
    parent_grant_id: str | None
    created_at: str
    metadata: dict[str, Any]


class CapabilityWallet:
    """
    SQLite-backed wallet that binds capabilities to IntentCell IDs.

    Wraps a CapabilityGate and persists grant metadata so that authority
    can survive restarts and be scoped to a goal (intent).
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        signing_key: bytes | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        self._gate = CapabilityGate(signing_key=signing_key)
        self._rehydrate_tokens()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS wallet_grants (
                grant_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                token_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                adapter TEXT NOT NULL,
                allowed_actions TEXT NOT NULL,
                granted_capabilities TEXT NOT NULL,
                target_ids TEXT,
                caveats TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                parent_grant_id TEXT,
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                token_json TEXT
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_wallet_grants_intent_id
            ON wallet_grants(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_wallet_grants_token_id
            ON wallet_grants(token_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_wallet_grants_status
            ON wallet_grants(status)
        """)
        self._conn.commit()

    def _row_to_grant(self, row: sqlite3.Row) -> WalletGrant:
        return WalletGrant(
            grant_id=row["grant_id"],
            intent_id=row["intent_id"],
            token_id=row["token_id"],
            subject=row["subject"],
            adapter=row["adapter"],
            allowed_actions=tuple(json.loads(row["allowed_actions"])),
            granted_capabilities=tuple(json.loads(row["granted_capabilities"])),
            target_ids=tuple(json.loads(row["target_ids"])) if row["target_ids"] else None,
            caveats=tuple(json.loads(row["caveats"])),
            expires_at=row["expires_at"],
            status=row["status"],
            parent_grant_id=row["parent_grant_id"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _rehydrate_tokens(self) -> None:
        """Load known active tokens into the gate's token registry."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM wallet_grants WHERE status = 'active'"
        )
        for row in cur.fetchall():
            token_json = row["token_json"]
            if token_json is not None:
                # Rehydrate from full token material
                token_dict = json.loads(token_json)
                token = CapabilityToken(**token_dict)
                # Assign the token directly into the gate's token registry
                self._gate._tokens[token.token_id] = token
            else:
                # Fallback: reconstruct from grant fields (legacy rows)
                grant = self._row_to_grant(row)
                token = CapabilityToken(
                    token_id=grant.token_id,
                    subject=grant.subject,
                    adapter=grant.adapter,
                    allowed_actions=grant.allowed_actions,
                    granted_capabilities=grant.granted_capabilities,
                    target_ids=grant.target_ids,
                    caveats=grant.caveats,
                    expires_at=grant.expires_at,
                    parent_id=None,
                    signature="",
                )
                # Re-issue the token into the gate with the same token_id
                self._gate.issue(
                    subject=grant.subject,
                    adapter=grant.adapter,
                    allowed_actions=grant.allowed_actions,
                    granted_capabilities=grant.granted_capabilities,
                    target_ids=grant.target_ids,
                    caveats=grant.caveats,
                    expires_at=grant.expires_at,
                    token_id=grant.token_id,
                )

    def issue_for_intent(
        self,
        intent_id: str,
        subject: str,
        adapter: str = "*",
        allowed_actions: Iterable[str] = ("*",),
        granted_capabilities: Iterable[str] = (),
        target_ids: Iterable[str] | None = None,
        caveats: Iterable[str] = (),
        ttl_seconds: int = 3600,
        metadata: dict | None = None,
    ) -> WalletGrant:
        """Issue a new capability token bound to an intent."""
        token = self._gate.issue(
            subject=subject,
            adapter=adapter,
            allowed_actions=allowed_actions,
            granted_capabilities=granted_capabilities,
            target_ids=target_ids,
            caveats=caveats,
            ttl_seconds=ttl_seconds,
        )

        grant_id = _generate_id()
        now = _now_iso()
        allowed_actions_tuple = tuple(allowed_actions)
        granted_capabilities_tuple = tuple(granted_capabilities)
        target_ids_tuple = tuple(target_ids) if target_ids is not None else None
        caveats_tuple = tuple(caveats)

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO wallet_grants
               (grant_id, intent_id, token_id, subject, adapter,
                allowed_actions, granted_capabilities, target_ids, caveats,
                expires_at, status, parent_grant_id, created_at, metadata, token_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)""",
            (
                grant_id,
                intent_id,
                token.token_id,
                subject,
                adapter,
                json.dumps(list(allowed_actions_tuple), sort_keys=True),
                json.dumps(list(granted_capabilities_tuple), sort_keys=True),
                json.dumps(list(target_ids_tuple)) if target_ids_tuple is not None else None,
                json.dumps(list(caveats_tuple), sort_keys=True),
                token.expires_at,
                None,
                now,
                json.dumps(metadata or {}, sort_keys=True),
                json.dumps(token.to_dict(), sort_keys=True),
            ),
        )
        self._conn.commit()

        return WalletGrant(
            grant_id=grant_id,
            intent_id=intent_id,
            token_id=token.token_id,
            subject=subject,
            adapter=adapter,
            allowed_actions=allowed_actions_tuple,
            granted_capabilities=granted_capabilities_tuple,
            target_ids=target_ids_tuple,
            caveats=caveats_tuple,
            expires_at=token.expires_at,
            status="active",
            parent_grant_id=None,
            created_at=now,
            metadata=metadata or {},
        )

    def create_grant(
        self,
        *,
        issuer: str = "",
        holder: str = "",
        action: str | None = None,
        name: str = "",
        allowed_actions: Iterable[str] | None = None,
        caveats: Iterable[str] | dict[str, Any] | None = None,
        metadata: dict | None = None,
        ttl_seconds: int = 3600,
        target_ids: Iterable[str] | None = None,
        subject: str = "",
        adapter: str = "*",
        **extra_metadata: Any,
    ) -> WalletGrant:
        """
        Compatibility helper for newer work-pack code.

        The canonical wallet primitive is ``issue_for_intent``.  Some M2-era
        modules use a lighter ``create_grant`` shape, so this adapter keeps
        those callers intent-bound instead of growing a second authority path.
        """
        grant_metadata = dict(metadata or {})
        grant_metadata.update(extra_metadata)
        if issuer:
            grant_metadata.setdefault("issuer", issuer)
        if name:
            grant_metadata.setdefault("name", name)

        grant_actions: Iterable[str]
        if allowed_actions is not None:
            grant_actions = allowed_actions
        elif action is not None:
            grant_actions = (action,)
        else:
            grant_actions = ("*",)

        if caveats is None:
            grant_caveats: Iterable[str] = ()
        elif isinstance(caveats, dict):
            grant_caveats = tuple(
                f"{key}={value}" for key, value in sorted(caveats.items())
            )
        else:
            grant_caveats = caveats

        intent_id = str(
            grant_metadata.get("intent_id")
            or name
            or issuer
            or "compat-grant"
        )
        return self.issue_for_intent(
            intent_id=intent_id,
            subject=subject or holder or issuer or "compat-subject",
            adapter=adapter,
            allowed_actions=grant_actions,
            target_ids=target_ids,
            caveats=grant_caveats,
            ttl_seconds=ttl_seconds,
            metadata=grant_metadata,
        )

    def issue(
        self,
        *,
        principal: str = "",
        subject: str = "",
        allowed_actions: Iterable[str] = ("*",),
        intent_id: str = "compat-issue",
        ttl_seconds: int = 3600,
        metadata: dict | None = None,
        target_ids: Iterable[str] | None = None,
        caveats: Iterable[str] = (),
        adapter: str = "*",
        **extra_metadata: Any,
    ) -> WalletGrant:
        """Compatibility wrapper for callers that expect a wallet.issue helper."""
        grant_metadata = dict(metadata or {})
        grant_metadata.update(extra_metadata)
        return self.issue_for_intent(
            intent_id=intent_id,
            subject=subject or principal or "compat-subject",
            adapter=adapter,
            allowed_actions=allowed_actions,
            target_ids=target_ids,
            caveats=caveats,
            ttl_seconds=ttl_seconds,
            metadata=grant_metadata,
        )

    def get(self, grant_id: str) -> WalletGrant | None:
        """Retrieve a grant by its ID, or None if not found."""
        return self._get_raw(grant_id)

    def require(self, grant_id: str) -> WalletGrant:
        """Retrieve a grant by its ID, raising KeyError if not found."""
        grant = self._get_raw(grant_id)
        if grant is None:
            raise KeyError(f"Grant with id '{grant_id}' not found")
        return grant

    def _get_raw(self, grant_id: str) -> WalletGrant | None:
        """Internal helper: retrieve a grant without placeholder logic."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM wallet_grants WHERE grant_id = ?", (grant_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_grant(row)

    def get_by_token(self, token_id: str) -> WalletGrant | None:
        """Retrieve a grant by its token ID, or None if not found."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM wallet_grants WHERE token_id = ?", (token_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_grant(row)

    def list(
        self,
        intent_id: str | None = None,
        status: str | None = None,
    ) -> list[WalletGrant]:
        """List grants, optionally filtered by intent_id and/or status."""
        query = "SELECT * FROM wallet_grants"
        conditions: list[str] = []
        params: list[Any] = []
        if intent_id is not None:
            conditions.append("intent_id = ?")
            params.append(intent_id)
        if status is not None:
            conditions.append("status = ?")
            params.append(status)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_grant(row) for row in cur.fetchall()]

    def revoke(
        self,
        grant_id: str,
        reason: str | None = None,
    ) -> WalletGrant:
        """Revoke a grant and its underlying token."""
        grant = self.require(grant_id)
        if grant.status != "active":
            raise ValueError(f"Grant '{grant_id}' is already {grant.status}")

        self._gate.revoke(grant.token_id, reason=reason)
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE wallet_grants SET status = 'revoked' WHERE grant_id = ?",
            (grant_id,),
        )
        self._conn.commit()

        return WalletGrant(
            grant_id=grant.grant_id,
            intent_id=grant.intent_id,
            token_id=grant.token_id,
            subject=grant.subject,
            adapter=grant.adapter,
            allowed_actions=grant.allowed_actions,
            granted_capabilities=grant.granted_capabilities,
            target_ids=grant.target_ids,
            caveats=grant.caveats,
            expires_at=grant.expires_at,
            status="revoked",
            parent_grant_id=grant.parent_grant_id,
            created_at=grant.created_at,
            metadata=grant.metadata,
        )

    def attenuate(
        self,
        grant_id: str,
        allowed_actions: Iterable[str] | None = None,
        granted_capabilities: Iterable[str] | None = None,
        target_ids: Iterable[str] | None = None,
        add_caveats: Iterable[str] = (),
        ttl_seconds: int | None = None,
        metadata: dict | None = None,
    ) -> WalletGrant:
        """Attenuate a grant, producing a child grant with narrower scope."""
        parent = self.require(grant_id)
        if parent.status != "active":
            raise ValueError(f"Parent grant '{grant_id}' is not active (status={parent.status})")

        child_token = self._gate.attenuate(
            parent.token_id,
            allowed_actions=allowed_actions,
            granted_capabilities=granted_capabilities,
            target_ids=target_ids,
            add_caveats=add_caveats,
            ttl_seconds=ttl_seconds,
        )

        child_grant_id = _generate_id()
        now = _now_iso()

        # Determine child fields: inherit from parent unless overridden
        child_allowed_actions = tuple(allowed_actions) if allowed_actions is not None else parent.allowed_actions
        child_granted_capabilities = tuple(granted_capabilities) if granted_capabilities is not None else parent.granted_capabilities
        child_target_ids = tuple(target_ids) if target_ids is not None else parent.target_ids
        child_caveats = tuple(parent.caveats) + tuple(add_caveats)
        child_expires = child_token.expires_at

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO wallet_grants
               (grant_id, intent_id, token_id, subject, adapter,
                allowed_actions, granted_capabilities, target_ids, caveats,
                expires_at, status, parent_grant_id, created_at, metadata, token_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)""",
            (
                child_grant_id,
                parent.intent_id,
                child_token.token_id,
                parent.subject,
                parent.adapter,
                json.dumps(list(child_allowed_actions), sort_keys=True),
                json.dumps(list(child_granted_capabilities), sort_keys=True),
                json.dumps(list(child_target_ids)) if child_target_ids is not None else None,
                json.dumps(list(child_caveats), sort_keys=True),
                child_expires,
                grant_id,
                now,
                json.dumps(metadata or {}, sort_keys=True),
                json.dumps(child_token.to_dict(), sort_keys=True),
            ),
        )
        self._conn.commit()

        return WalletGrant(
            grant_id=child_grant_id,
            intent_id=parent.intent_id,
            token_id=child_token.token_id,
            subject=parent.subject,
            adapter=parent.adapter,
            allowed_actions=child_allowed_actions,
            granted_capabilities=child_granted_capabilities,
            target_ids=child_target_ids,
            caveats=child_caveats,
            expires_at=child_expires,
            status="active",
            parent_grant_id=grant_id,
            created_at=now,
            metadata=metadata or {},
        )

    def authorize_action(
        self,
        grant_id: str,
        action: Action,
        adapter_name: str,
        action_def: Any | None = None,
    ) -> Decision:
        """Authorize an action using the grant's token."""
        grant = self.require(grant_id)

        # Check grant-level status
        if grant.status == "revoked":
            return Decision(
                allowed=False,
                reason="grant revoked",
                action_kind=action.kind,
                action_target=action.target_id,
                token_id=grant.token_id,
            )
        if grant.status == "expired":
            return Decision(
                allowed=False,
                reason="grant expired",
                action_kind=action.kind,
                action_target=action.target_id,
                token_id=grant.token_id,
            )

        # Check token expiry
        try:
            expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                raise ValueError
        except (ValueError, AttributeError):
            return Decision(
                allowed=False,
                reason="grant expiry malformed",
                action_kind=action.kind,
                action_target=action.target_id,
                token_id=grant.token_id,
            )
        if datetime.now(timezone.utc) > expires:
            # Mark as expired in DB
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE wallet_grants SET status = 'expired' WHERE grant_id = ?",
                (grant_id,),
            )
            self._conn.commit()
            return Decision(
                allowed=False,
                reason=f"grant expired at {grant.expires_at}",
                action_kind=action.kind,
                action_target=action.target_id,
                token_id=grant.token_id,
            )

        # Delegate to gate
        return self._gate.authorize_action(
            action=action,
            adapter_name=adapter_name,
            action_def=action_def,
            capability_id=grant.token_id,
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
