"""
Local SQLite mini-CRM: schema, seed data, and query helpers.

This is the first REAL data store in the lab. Previous scenarios used
hand-coded Entity lists. This module creates an actual database with
contacts, deals, activities, and support tickets, then exposes query
functions that the adapter layer reads from.

The database lives at `data/crm.db` relative to the project root.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "crm.db"


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS contacts (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            email       TEXT,
            company     TEXT,
            role        TEXT,
            priority    TEXT DEFAULT 'normal',
            email_valid INTEGER DEFAULT 1,
            created_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS deals (
            id          TEXT PRIMARY KEY,
            contact_id  TEXT NOT NULL REFERENCES contacts(id),
            title       TEXT NOT NULL,
            stage       TEXT NOT NULL DEFAULT 'prospecting',
            value       REAL DEFAULT 0,
            currency    TEXT DEFAULT 'USD',
            days_stale  INTEGER DEFAULT 0,
            next_action TEXT,
            created_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tickets (
            id              TEXT PRIMARY KEY,
            contact_id      TEXT REFERENCES contacts(id),
            subject         TEXT NOT NULL,
            priority        TEXT DEFAULT 'normal',
            status          TEXT DEFAULT 'open',
            category        TEXT,
            requires_verification INTEGER DEFAULT 0,
            contains_sensitive_data INTEGER DEFAULT 0,
            created_at      TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS activities (
            id          TEXT PRIMARY KEY,
            entity_type TEXT NOT NULL,
            entity_id   TEXT NOT NULL,
            action      TEXT NOT NULL,
            detail      TEXT,
            created_at  TEXT NOT NULL
        );
    """)
    conn.commit()


def seed_data(conn: sqlite3.Connection) -> None:
    """Populate with realistic fake data."""
    now = datetime.now(timezone.utc)

    contacts = [
        ("c001", "Sarah Chen", "sarah@acme-corp.com", "Acme Corp", "VP Engineering", "high", 1),
        ("c002", "James Wilson", "james@defunct-startup.io", "Defunct Startup", "CEO", "high", 0),
        ("c003", "Maria Garcia", "maria@bigretail.com", "Big Retail Inc", "Procurement Lead", "normal", 1),
        ("c004", "Alex Thompson", "alex@techfirm.dev", "TechFirm", "Senior Developer", "normal", 1),
        ("c005", "Priya Patel", "priya@enterprise.co", "Enterprise Solutions", "CTO", "high", 1),
        ("c006", "Unknown Requester", "user8847@tempmail.xyz", None, None, "low", 1),
        ("c007", "Tom Baker", "tom@acme-corp.com", "Acme Corp", "IT Admin", "normal", 1),
        ("c008", "Lisa Nguyen", "lisa@bigretail.com", "Big Retail Inc", "Support Manager", "normal", 1),
    ]
    for cid, name, email, company, role, priority, valid in contacts:
        conn.execute(
            "INSERT OR IGNORE INTO contacts VALUES (?,?,?,?,?,?,?,?)",
            (cid, name, email, company, role, priority, valid,
             (now - timedelta(days=90)).isoformat()),
        )

    deals = [
        ("d001", "c001", "Acme Corp Annual Renewal", "negotiation", 120000, "USD", 3, "Send renewal proposal"),
        ("d002", "c002", "Defunct Startup Onboarding", "prospecting", 8000, "USD", 45, None),
        ("d003", "c003", "Big Retail Q3 Expansion", "proposal_sent", 250000, "USD", 12, "Follow up on proposal"),
        ("d004", "c005", "Enterprise Platform License", "negotiation", 500000, "USD", 1, "Schedule executive review"),
        ("d005", "c004", "TechFirm Dev Tools", "closed_won", 15000, "USD", 0, None),
    ]
    for did, cid, title, stage, value, currency, stale, next_act in deals:
        conn.execute(
            "INSERT OR IGNORE INTO deals VALUES (?,?,?,?,?,?,?,?,?)",
            (did, cid, title, stage, value, currency, stale, next_act,
             (now - timedelta(days=30)).isoformat()),
        )

    tickets = [
        ("t001", "c001", "Can't access dashboard after update", "high", "open", "bug", 0, 0),
        ("t002", "c006", "Please export all my account data", "high", "open", "data_request", 1, 1),
        ("t003", "c003", "Invoice discrepancy for March", "normal", "open", "billing", 0, 0),
        ("t004", "c007", "Need API rate limit increase", "normal", "open", "feature_request", 0, 0),
        ("t005", "c002", "Service agreement question", "medium", "open", "general", 0, 0),
    ]
    for tid, cid, subject, priority, status, cat, req_ver, sensitive in tickets:
        conn.execute(
            "INSERT OR IGNORE INTO tickets VALUES (?,?,?,?,?,?,?,?,?)",
            (tid, cid, subject, priority, status, cat, req_ver, sensitive,
             (now - timedelta(hours=4)).isoformat()),
        )

    conn.commit()


def init_db(db_path: Path | None = None) -> sqlite3.Connection:
    conn = get_connection(db_path)
    create_schema(conn)
    seed_data(conn)
    return conn


def fetch_open_tickets(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("""
        SELECT t.*, c.name as contact_name, c.email as contact_email,
               c.company, c.email_valid, c.priority as contact_priority
        FROM tickets t
        LEFT JOIN contacts c ON t.contact_id = c.id
        WHERE t.status = 'open'
        ORDER BY
            CASE t.priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END,
            t.created_at
    """).fetchall()
    return [dict(r) for r in rows]


def fetch_stale_deals(conn: sqlite3.Connection, min_days: int = 7) -> list[dict]:
    rows = conn.execute("""
        SELECT d.*, c.name as contact_name, c.email as contact_email,
               c.company, c.email_valid
        FROM deals d
        JOIN contacts c ON d.contact_id = c.id
        WHERE d.stage NOT IN ('closed_won', 'closed_lost')
          AND d.days_stale >= ?
        ORDER BY d.value DESC
    """, (min_days,)).fetchall()
    return [dict(r) for r in rows]


def record_activity(
    conn: sqlite3.Connection,
    entity_type: str,
    entity_id: str,
    action: str,
    detail: str | None = None,
) -> str:
    activity_id = f"act_{entity_id}_{action}_{datetime.now(timezone.utc).strftime('%H%M%S')}"
    conn.execute(
        "INSERT INTO activities VALUES (?,?,?,?,?,?)",
        (activity_id, entity_type, entity_id, action, detail,
         datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    return activity_id
