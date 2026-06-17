"""
Contract Runtime: work between agents as a first-class state machine.

SQLite-backed store with legal state transitions and event logging.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


VALID_STATES = frozenset({
    "draft",
    "offered",
    "accepted",
    "running",
    "proof_submitted",
    "verified",
    "settled",
    "rejected",
    "failed",
    "revoked",
    "disputed",
})

# Legal transitions: current_state -> set of allowed next states
TRANSITIONS: dict[str, set[str]] = {
    "draft": {"offered", "rejected", "revoked"},
    "offered": {"accepted", "rejected", "revoked"},
    "accepted": {"running", "rejected", "revoked"},
    "running": {"proof_submitted", "failed", "revoked", "disputed"},
    "proof_submitted": {"verified", "failed", "revoked", "disputed"},
    "verified": {"settled", "disputed"},
    "settled": set(),
    "rejected": set(),
    "failed": set(),
    "revoked": set(),
    "disputed": {"verified", "failed", "revoked"},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class ContractProof:
    proof_id: str
    contract_id: str
    proof: dict[str, Any]
    passed: bool | None = None
    submitted_at: str = ""


@dataclass
class ContractEvent:
    kind: str
    ts: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class Contract:
    contract_id: str
    requester_id: str
    provider_id: str
    task: str
    price: float = 0.0
    currency: str = "USD"
    authority_grant_id: str = ""
    verifier: str = ""
    deadline: str = ""
    state: str = "draft"
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class ContractStore:
    """SQLite-backed store for Contract objects with state machine enforcement."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS contracts (
                contract_id TEXT PRIMARY KEY,
                requester_id TEXT NOT NULL,
                provider_id TEXT NOT NULL,
                task TEXT NOT NULL,
                price REAL NOT NULL DEFAULT 0.0,
                currency TEXT NOT NULL DEFAULT 'USD',
                authority_grant_id TEXT NOT NULL DEFAULT '',
                verifier TEXT NOT NULL DEFAULT '',
                deadline TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'draft',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS contract_events (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                contract_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                ts TEXT NOT NULL,
                data TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (contract_id) REFERENCES contracts(contract_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_contract_events_contract_id
            ON contract_events(contract_id)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS contract_proofs (
                proof_id TEXT PRIMARY KEY,
                contract_id TEXT NOT NULL,
                proof TEXT NOT NULL DEFAULT '{}',
                passed INTEGER,
                submitted_at TEXT NOT NULL,
                FOREIGN KEY (contract_id) REFERENCES contracts(contract_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_contract_proofs_contract_id
            ON contract_proofs(contract_id)
        """)
        self._conn.commit()

    def _row_to_contract(self, row: sqlite3.Row) -> Contract:
        return Contract(
            contract_id=row["contract_id"],
            requester_id=row["requester_id"],
            provider_id=row["provider_id"],
            task=row["task"],
            price=row["price"],
            currency=row["currency"],
            authority_grant_id=row["authority_grant_id"],
            verifier=row["verifier"],
            deadline=row["deadline"],
            state=row["state"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _transition(self, contract_id: str, new_state: str, reason: str | None = None) -> Contract:
        contract = self.require(contract_id)
        allowed = TRANSITIONS.get(contract.state, set())
        if new_state not in allowed:
            raise ValueError(
                f"Invalid transition from '{contract.state}' to '{new_state}'. "
                f"Allowed: {sorted(allowed)}"
            )
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE contracts SET state = ?, updated_at = ? WHERE contract_id = ?",
            (new_state, now, contract_id),
        )
        self._conn.commit()

        event_data: dict[str, Any] = {
            "from": contract.state,
            "to": new_state,
        }
        if reason is not None:
            event_data["reason"] = reason
        self.append_event(contract_id, f"contract.{new_state}", event_data)

        contract.state = new_state
        contract.updated_at = now
        return contract

    def create_draft(
        self,
        requester_id: str,
        provider_id: str,
        task: str,
        price: float = 0.0,
        currency: str = "USD",
        authority_grant_id: str = "",
        verifier: str = "",
        deadline: str = "",
        metadata: dict | None = None,
        contract_id: str | None = None,
    ) -> Contract:
        if contract_id is None:
            contract_id = _generate_id()
        else:
            cur = self._conn.cursor()
            cur.execute("SELECT 1 FROM contracts WHERE contract_id = ?", (contract_id,))
            if cur.fetchone() is not None:
                raise ValueError(f"Contract with id '{contract_id}' already exists")

        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO contracts
               (contract_id, requester_id, provider_id, task, price, currency,
                authority_grant_id, verifier, deadline, state, created_at, updated_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?, ?)""",
            (
                contract_id,
                requester_id,
                provider_id,
                task,
                price,
                currency,
                authority_grant_id,
                verifier,
                deadline,
                now,
                now,
                meta_json,
            ),
        )
        self._conn.commit()

        contract = Contract(
            contract_id=contract_id,
            requester_id=requester_id,
            provider_id=provider_id,
            task=task,
            price=price,
            currency=currency,
            authority_grant_id=authority_grant_id,
            verifier=verifier,
            deadline=deadline,
            state="draft",
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        self.append_event(contract_id, "contract.created", {
            "requester_id": requester_id,
            "provider_id": provider_id,
            "task": task,
        })
        return contract

    def get(self, contract_id: str) -> Contract | None:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM contracts WHERE contract_id = ?", (contract_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_contract(row)

    def require(self, contract_id: str) -> Contract:
        contract = self.get(contract_id)
        if contract is None:
            raise KeyError(f"Contract with id '{contract_id}' not found")
        return contract

    def list(self, state: str | None = None) -> list[Contract]:
        cur = self._conn.cursor()
        if state is not None:
            cur.execute(
                "SELECT * FROM contracts WHERE state = ? ORDER BY created_at",
                (state,),
            )
        else:
            cur.execute("SELECT * FROM contracts ORDER BY created_at")
        return [self._row_to_contract(row) for row in cur.fetchall()]

    def offer(self, contract_id: str) -> Contract:
        return self._transition(contract_id, "offered")

    def accept(self, contract_id: str) -> Contract:
        return self._transition(contract_id, "accepted")

    def start(self, contract_id: str) -> Contract:
        return self._transition(contract_id, "running")

    def submit_proof(
        self,
        contract_id: str,
        proof: dict[str, Any],
        passed: bool | None = None,
    ) -> Contract:
        contract = self.require(contract_id)
        allowed = TRANSITIONS.get(contract.state, set())
        if "proof_submitted" not in allowed:
            raise ValueError(
                f"Invalid transition from '{contract.state}' to 'proof_submitted'. "
                f"Allowed: {sorted(allowed)}"
            )
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE contracts SET state = 'proof_submitted', updated_at = ? WHERE contract_id = ?",
            (now, contract_id),
        )
        self._conn.commit()

        proof_id = _generate_id()
        passed_int: int | None = None
        if passed is not None:
            passed_int = 1 if passed else 0
        cur.execute(
            "INSERT INTO contract_proofs (proof_id, contract_id, proof, passed, submitted_at) VALUES (?, ?, ?, ?, ?)",
            (proof_id, contract_id, json.dumps(proof, sort_keys=True), passed_int, now),
        )
        self._conn.commit()

        event_data: dict[str, Any] = {
            "from": contract.state,
            "to": "proof_submitted",
            "proof_id": proof_id,
        }
        if passed is not None:
            event_data["passed"] = passed
        self.append_event(contract_id, "contract.proof_submitted", event_data)

        contract.state = "proof_submitted"
        contract.updated_at = now
        return contract

    def mark_verified(self, contract_id: str) -> Contract:
        return self._transition(contract_id, "verified")

    def settle(self, contract_id: str) -> Contract:
        return self._transition(contract_id, "settled")

    def reject(self, contract_id: str, reason: str | None = None) -> Contract:
        return self._transition(contract_id, "rejected", reason=reason)

    def fail(self, contract_id: str, reason: str | None = None) -> Contract:
        return self._transition(contract_id, "failed", reason=reason)

    def revoke(self, contract_id: str, reason: str | None = None) -> Contract:
        return self._transition(contract_id, "revoked", reason=reason)

    def dispute(self, contract_id: str, reason: str | None = None) -> Contract:
        return self._transition(contract_id, "disputed", reason=reason)

    def append_event(
        self, contract_id: str, kind: str, data: dict | None = None
    ) -> ContractEvent:
        now = _now_iso()
        data_json = json.dumps(data or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO contract_events (contract_id, kind, ts, data) VALUES (?, ?, ?, ?)",
            (contract_id, kind, now, data_json),
        )
        self._conn.commit()
        return ContractEvent(kind=kind, ts=now, data=data or {})

    def events(self, contract_id: str) -> list[ContractEvent]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT kind, ts, data FROM contract_events WHERE contract_id = ? ORDER BY row_id",
            (contract_id,),
        )
        result: list[ContractEvent] = []
        for row in cur.fetchall():
            result.append(
                ContractEvent(
                    kind=row["kind"],
                    ts=row["ts"],
                    data=json.loads(row["data"]),
                )
            )
        return result

    def proofs(self, contract_id: str) -> list[ContractProof]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM contract_proofs WHERE contract_id = ? ORDER BY submitted_at",
            (contract_id,),
        )
        result: list[ContractProof] = []
        for row in cur.fetchall():
            passed_val: bool | None = None
            if row["passed"] is not None:
                passed_val = bool(row["passed"])
            result.append(
                ContractProof(
                    proof_id=row["proof_id"],
                    contract_id=row["contract_id"],
                    proof=json.loads(row["proof"]),
                    passed=passed_val,
                    submitted_at=row["submitted_at"],
                )
            )
        return result

    def close(self) -> None:
        self._conn.close()
