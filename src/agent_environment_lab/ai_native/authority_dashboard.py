"""
Authority Dashboard: show who can do what, why, until when, and how to revoke it.

Provides a read-only dashboard view over CapabilityWallet grants, with
explanatory metadata for each grant: the intent that owns it, the subject,
the allowed actions, the expiry, the reason it was issued, and a direct
revocation reference. All state is derived from the wallet and intent store;
no new authority is created.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.intent_cell import IntentCellStore


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DASHBOARD_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AuthorityDashboardError(Exception):
    """Base exception for authority dashboard errors."""
    pass


class GrantNotFoundError(AuthorityDashboardError):
    """Raised when a grant is not found."""

    def __init__(self, grant_id: str) -> None:
        self.grant_id = grant_id
        super().__init__(f"Grant not found: {grant_id!r}")


class IntentNotFoundError(AuthorityDashboardError):
    """Raised when an intent is not found."""

    def __init__(self, intent_id: str) -> None:
        self.intent_id = intent_id
        super().__init__(f"Intent not found: {intent_id!r}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GrantSummary:
    """A human-readable summary of a single grant."""
    grant_id: str
    intent_id: str
    subject: str
    adapter: str
    allowed_actions: tuple[str, ...]
    granted_capabilities: tuple[str, ...]
    target_ids: Optional[tuple[str, ...]]
    caveats: tuple[str, ...]
    expires_at: str
    status: str
    parent_grant_id: Optional[str]
    created_at: str
    is_expired: bool
    is_revokable: bool
    revoke_ref: str  # ai://capability/<grant_id> reference for revocation
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IntentAuthoritySummary:
    """Authority summary for a single intent."""
    intent_id: str
    intent_goal: str
    intent_state: str
    active_grant_count: int
    total_grant_count: int
    grants: list[GrantSummary] = field(default_factory=list)


@dataclass(frozen=True)
class AuthorityDashboard:
    """Complete authority dashboard view."""
    dashboard_id: str
    generated_at: str
    dashboard_version: str = DASHBOARD_VERSION
    total_grants: int = 0
    active_grants: int = 0
    revoked_grants: int = 0
    expired_grants: int = 0
    total_intents: int = 0
    intents: list[IntentAuthoritySummary] = field(default_factory=list)
    all_grants: list[GrantSummary] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _is_expired(expires_at: str) -> bool:
    """Check if an ISO timestamp is in the past."""
    try:
        expires = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) > expires
    except (ValueError, AttributeError):
        return False


def _make_revoke_ref(grant_id: str) -> str:
    """Create a canonical revocation reference string."""
    return f"ai://capability/{grant_id}"


def _grant_to_summary(grant: WalletGrant) -> GrantSummary:
    """Convert a WalletGrant to a GrantSummary with computed fields."""
    return GrantSummary(
        grant_id=grant.grant_id,
        intent_id=grant.intent_id,
        subject=grant.subject,
        adapter=grant.adapter,
        allowed_actions=grant.allowed_actions,
        granted_capabilities=grant.granted_capabilities,
        target_ids=grant.target_ids,
        caveats=grant.caveats,
        expires_at=grant.expires_at,
        status=grant.status,
        parent_grant_id=grant.parent_grant_id,
        created_at=grant.created_at,
        is_expired=_is_expired(grant.expires_at),
        is_revokable=grant.status == "active",
        revoke_ref=_make_revoke_ref(grant.grant_id),
        metadata=grant.metadata,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_authority_dashboard(
    wallet: CapabilityWallet,
    intent_store: Optional[IntentCellStore] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> AuthorityDashboard:
    """
    Build a complete authority dashboard from a CapabilityWallet and
    optional IntentCellStore.

    The dashboard shows:
    - Who (subject) can do what (allowed_actions)
    - Why (intent_id, intent goal if available)
    - Until when (expires_at)
    - How to revoke it (revoke_ref)

    Args:
        wallet: The CapabilityWallet to inspect.
        intent_store: Optional IntentCellStore for enriching intent metadata.
        metadata: Optional metadata to include in the dashboard.

    Returns:
        An AuthorityDashboard with all grants organized by intent.
    """
    dashboard_id = _generate_id()
    generated_at = _now_iso()

    # Get all grants from wallet
    all_grants = wallet.list()
    active_grants_list = wallet.list(status="active")
    revoked_grants_list = wallet.list(status="revoked")

    # Count expired grants (status == 'expired' or expired by time)
    expired_grants_list = wallet.list(status="expired")
    # Also check active grants that are time-expired
    for grant in active_grants_list:
        if _is_expired(grant.expires_at):
            expired_grants_list.append(grant)

    # Deduplicate expired list by grant_id
    seen_expired: set[str] = set()
    unique_expired: list[WalletGrant] = []
    for g in expired_grants_list:
        if g.grant_id not in seen_expired:
            seen_expired.add(g.grant_id)
            unique_expired.append(g)
    expired_grants_list = unique_expired

    # Build grant summaries
    grant_summaries = [_grant_to_summary(g) for g in all_grants]

    # Group by intent_id
    intents_map: dict[str, list[GrantSummary]] = {}
    for gs in grant_summaries:
        intents_map.setdefault(gs.intent_id, []).append(gs)

    # Build intent summaries
    intent_summaries: list[IntentAuthoritySummary] = []
    for intent_id, grants in intents_map.items():
        active_count = sum(1 for g in grants if g.status == "active" and not g.is_expired)
        total_count = len(grants)

        # Try to get intent goal from store
        intent_goal = ""
        intent_state = ""
        if intent_store is not None:
            try:
                intent = intent_store.get(intent_id)
                if intent is not None:
                    intent_goal = intent.goal if hasattr(intent, "goal") else ""
                    intent_state = intent.state if hasattr(intent, "state") else ""
            except Exception:
                pass

        intent_summaries.append(IntentAuthoritySummary(
            intent_id=intent_id,
            intent_goal=intent_goal,
            intent_state=intent_state,
            active_grant_count=active_count,
            total_grant_count=total_count,
            grants=grants,
        ))

    # Sort intents by active grant count descending, then intent_id
    intent_summaries.sort(key=lambda x: (-x.active_grant_count, x.intent_id))

    return AuthorityDashboard(
        dashboard_id=dashboard_id,
        generated_at=generated_at,
        total_grants=len(all_grants),
        active_grants=len(active_grants_list),
        revoked_grants=len(revoked_grants_list),
        expired_grants=len(expired_grants_list),
        total_intents=len(intent_summaries),
        intents=intent_summaries,
        all_grants=grant_summaries,
        metadata=metadata or {},
    )


def get_grant_detail(
    wallet: CapabilityWallet,
    grant_id: str,
    intent_store: Optional[IntentCellStore] = None,
) -> GrantSummary:
    """
    Get a detailed summary for a single grant.

    Args:
        wallet: The CapabilityWallet containing the grant.
        grant_id: The ID of the grant to retrieve.
        intent_store: Optional IntentCellStore for enriching intent metadata.

    Returns:
        A GrantSummary with computed fields.

    Raises:
        GrantNotFoundError: If the grant is not found.
    """
    grant = wallet.get(grant_id)
    if grant is None:
        raise GrantNotFoundError(grant_id)
    return _grant_to_summary(grant)


def get_intent_authority(
    wallet: CapabilityWallet,
    intent_id: str,
    intent_store: Optional[IntentCellStore] = None,
) -> IntentAuthoritySummary:
    """
    Get the authority summary for a single intent.

    Args:
        wallet: The CapabilityWallet to inspect.
        intent_id: The ID of the intent.
        intent_store: Optional IntentCellStore for enriching intent metadata.

    Returns:
        An IntentAuthoritySummary with all grants for that intent.

    Raises:
        IntentNotFoundError: If no grants exist for the intent.
    """
    grants = wallet.list(intent_id=intent_id)
    if not grants:
        raise IntentNotFoundError(intent_id)

    grant_summaries = [_grant_to_summary(g) for g in grants]
    active_count = sum(1 for g in grant_summaries if g.status == "active" and not g.is_expired)
    total_count = len(grant_summaries)

    intent_goal = ""
    intent_state = ""
    if intent_store is not None:
        try:
            intent = intent_store.get(intent_id)
            if intent is not None:
                intent_goal = intent.goal if hasattr(intent, "goal") else ""
                intent_state = intent.state if hasattr(intent, "state") else ""
        except Exception:
            pass

    return IntentAuthoritySummary(
        intent_id=intent_id,
        intent_goal=intent_goal,
        intent_state=intent_state,
        active_grant_count=active_count,
        total_grant_count=total_count,
        grants=grant_summaries,
    )


def get_revokable_grants(
    wallet: CapabilityWallet,
    intent_id: Optional[str] = None,
) -> list[GrantSummary]:
    """
    Get all grants that are currently revokable (active and not expired).

    Args:
        wallet: The CapabilityWallet to inspect.
        intent_id: Optional intent ID to filter by.

    Returns:
        A list of GrantSummary for revokable grants.
    """
    if intent_id is not None:
        grants = wallet.list(intent_id=intent_id, status="active")
    else:
        grants = wallet.list(status="active")

    result: list[GrantSummary] = []
    for g in grants:
        if not _is_expired(g.expires_at):
            result.append(_grant_to_summary(g))
    return result


def dashboard_to_dict(dashboard: AuthorityDashboard) -> dict[str, Any]:
    """Serialize an AuthorityDashboard to a JSON-serializable dict."""
    return {
        "dashboard_id": dashboard.dashboard_id,
        "generated_at": dashboard.generated_at,
        "dashboard_version": dashboard.dashboard_version,
        "total_grants": dashboard.total_grants,
        "active_grants": dashboard.active_grants,
        "revoked_grants": dashboard.revoked_grants,
        "expired_grants": dashboard.expired_grants,
        "total_intents": dashboard.total_intents,
        "intents": [
            {
                "intent_id": intent.intent_id,
                "intent_goal": intent.intent_goal,
                "intent_state": intent.intent_state,
                "active_grant_count": intent.active_grant_count,
                "total_grant_count": intent.total_grant_count,
                "grants": [asdict(g) for g in intent.grants],
            }
            for intent in dashboard.intents
        ],
        "all_grants": [asdict(g) for g in dashboard.all_grants],
        "metadata": dashboard.metadata,
    }


def dashboard_to_json(dashboard: AuthorityDashboard, indent: int = 2) -> str:
    """Serialize an AuthorityDashboard to a JSON string."""
    return json.dumps(dashboard_to_dict(dashboard), indent=indent, sort_keys=True, default=str)


def dashboard_to_markdown(dashboard: AuthorityDashboard) -> str:
    """Serialize an AuthorityDashboard to a human-readable Markdown string."""
    lines: list[str] = []
    lines.append(f"# Authority Dashboard: {dashboard.dashboard_id}")
    lines.append("")
    lines.append(f"- **Generated at**: {dashboard.generated_at}")
    lines.append(f"- **Dashboard version**: {dashboard.dashboard_version}")
    lines.append("")

    # Summary
    lines.append("## Summary")
    lines.append("")
    lines.append(f"| Metric | Count |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Total grants | {dashboard.total_grants} |")
    lines.append(f"| Active grants | {dashboard.active_grants} |")
    lines.append(f"| Revoked grants | {dashboard.revoked_grants} |")
    lines.append(f"| Expired grants | {dashboard.expired_grants} |")
    lines.append(f"| Total intents | {dashboard.total_intents} |")
    lines.append("")

    # Per-intent breakdown
    for intent in dashboard.intents:
        lines.append(f"## Intent: {intent.intent_id}")
        lines.append("")
        if intent.intent_goal:
            lines.append(f"- **Goal**: {intent.intent_goal}")
        if intent.intent_state:
            lines.append(f"- **State**: {intent.intent_state}")
        lines.append(f"- **Active grants**: {intent.active_grant_count}")
        lines.append(f"- **Total grants**: {intent.total_grant_count}")
        lines.append("")

        if intent.grants:
            lines.append("### Grants")
            lines.append("")
            lines.append("| Grant ID | Subject | Adapter | Actions | Status | Expires | Revoke Ref |")
            lines.append("|----------|---------|---------|---------|--------|---------|------------|")
            for g in intent.grants:
                actions = ", ".join(g.allowed_actions[:3])
                if len(g.allowed_actions) > 3:
                    actions += f" (+{len(g.allowed_actions) - 3} more)"
                status = g.status
                if g.is_expired and status == "active":
                    status = "expired (time)"
                lines.append(
                    f"| {g.grant_id[:8]}... | {g.subject} | {g.adapter} | {actions} | "
                    f"{status} | {g.expires_at} | `{g.revoke_ref}` |"
                )
            lines.append("")

    if not dashboard.intents:
        lines.append("## No Intents")
        lines.append("")
        lines.append("No authority grants found.")
        lines.append("")

    return "\n".join(lines)
