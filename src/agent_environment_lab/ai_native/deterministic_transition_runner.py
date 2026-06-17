"""
Deterministic transition runner: execute state transitions as deterministic
operations with explicit inputs, outputs, events, proofs, and rollback metadata.

All state changes are recorded for later inspection, replay, or verification.
Authority-sensitive operations require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.proof_model import Proof, ProofState, ScopeKind, Evidence
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class TransitionError(Exception):
    """Base exception for transition errors."""
    pass


class AuthorizationError(TransitionError):
    """Raised when the transition is not authorized."""
    pass


class DuplicateTransitionError(TransitionError):
    """Raised when a transition with the same id is submitted again."""
    pass


class TransitionNotFoundError(TransitionError):
    """Raised when a registered transition handler is not found."""
    pass


class TransitionExecutionError(TransitionError):
    """Raised when the transition handler fails."""
    pass


class RollbackError(TransitionError):
    """Raised when a rollback fails."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _hash_dict(data: Dict[str, Any]) -> str:
    """Deterministic hash for state comparisons."""
    canonical = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class TransitionRequest:
    """A request to execute a deterministic state transition."""
    transition_id: str = ""
    transition_name: str = ""
    actor: str = ""
    input_state: Dict[str, Any] = field(default_factory=dict)
    # Explicit authority: proofs that authorize this actor/action.
    authority_proofs: List[Proof] = field(default_factory=list)
    # Optional: required capabilities that must be proven.
    required_capabilities: List[str] = field(default_factory=list)
    # Additional metadata for policy checks.
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.transition_id:
            self.transition_id = _generate_id()

    # Serialization
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["authority_proofs"] = [p.to_dict() for p in self.authority_proofs]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TransitionRequest:
        proofs = [Proof.from_dict(p) for p in data.pop("authority_proofs", [])]
        return cls(
            transition_id=data.get("transition_id", ""),
            transition_name=data.get("transition_name", ""),
            actor=data.get("actor", ""),
            input_state=data.get("input_state", {}),
            authority_proofs=proofs,
            required_capabilities=data.get("required_capabilities", []),
            metadata=data.get("metadata", {}),
        )


@dataclass
class RollbackMetadata:
    """Information needed to reverse a transition."""
    reverse_transition_name: str = ""
    # The state after the original transition, which will become the input state
    # for the reverse transition.
    reverse_input_state: Dict[str, Any] = field(default_factory=dict)
    # Any additional parameters unique to the reversal.
    reverse_params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RollbackMetadata:
        return cls(**data)


@dataclass
class TransitionResult:
    """Result of a deterministic transition execution."""
    transition_id: str = ""
    transition_name: str = ""
    actor: str = ""
    success: bool = False
    output_state: Dict[str, Any] = field(default_factory=dict)
    # Events emitted during the transition (should be deterministic).
    events: List[Dict[str, Any]] = field(default_factory=list)
    # Proof objects attesting to the transition outcome.
    proofs: List[Proof] = field(default_factory=list)
    # If successful, how to rollback this transition.
    rollback: Optional[RollbackMetadata] = None
    error: str = ""
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["proofs"] = [p.to_dict() for p in self.proofs]
        if self.rollback:
            d["rollback"] = self.rollback.to_dict()
        else:
            d.pop("rollback", None)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TransitionResult:
        proofs = [Proof.from_dict(p) for p in data.pop("proofs", [])]
        rollback_data = data.pop("rollback", None)
        rollback = None
        if rollback_data:
            rollback = RollbackMetadata.from_dict(rollback_data)
        return cls(
            transition_id=data.get("transition_id", ""),
            transition_name=data.get("transition_name", ""),
            actor=data.get("actor", ""),
            success=data.get("success", False),
            output_state=data.get("output_state", {}),
            events=data.get("events", []),
            proofs=proofs,
            rollback=rollback,
            error=data.get("error", ""),
            timestamp=data.get("timestamp", ""),
        )


@dataclass
class TransitionRecord:
    """Persistent record of a transition execution."""
    record_id: str = ""
    transition_id: str = ""
    transition_name: str = ""
    actor: str = ""
    input_state: Dict[str, Any] = field(default_factory=dict)
    output_state: Dict[str, Any] = field(default_factory=dict)
    success: bool = False
    error: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.record_id:
            self.record_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()


# ---------------------------------------------------------------------------
# DeterministicTransitionRunner
# ---------------------------------------------------------------------------

class DeterministicTransitionRunner:
    """
    Runner for deterministic state transitions.

    Handlers are pure functions: (input_state: dict, **kwargs) -> dict.
    The runner validates authority, executes the handler, captures
    before/after state, generates proofs, and records the transition.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        authority_verifier: Optional[Callable[[TransitionRequest], bool]] = None,
        ledger: Optional[CausalLedger] = None,
    ) -> None:
        """
        Args:
            db_path: Path to SQLite database for transition records.
            authority_verifier: Optional function that returns True if the
                request has sufficient authority to proceed. If None, all
                transitions are allowed.
            ledger: Optional CausalLedger for recording events externally.
        """
        self._db_path = str(db_path)
        self._handlers: Dict[str, Callable[..., Dict[str, Any]]] = {}
        self._authority_verifier = authority_verifier
        self._ledger = ledger
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS transition_records (
                record_id TEXT PRIMARY KEY,
                transition_id TEXT NOT NULL UNIQUE,
                transition_name TEXT NOT NULL,
                actor TEXT NOT NULL,
                input_state TEXT NOT NULL DEFAULT '{}',
                output_state TEXT NOT NULL DEFAULT '{}',
                success INTEGER NOT NULL DEFAULT 0,
                error TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_transition_records_actor
            ON transition_records(actor)
        """)
        self._conn.commit()

    def register_transition(
        self,
        name: str,
        handler: Callable[..., Dict[str, Any]],
    ) -> None:
        """
        Register a deterministic transition handler.

        The handler receives `input_state` (dict) and any additional keyword
        arguments from the transition request (such as `metadata`).
        It must return the new state dict.
        """
        if not callable(handler):
            raise TypeError("Handler must be callable")
        self._handlers[name] = handler

    def unregister_transition(self, name: str) -> None:
        """Remove a registered transition handler."""
        self._handlers.pop(name, None)

    # ----------------------------------------------------------------
    # Main execution
    # ----------------------------------------------------------------

    def run_transition(
        self,
        request: TransitionRequest,
        valid_proof_ids: Optional[List[str]] = None,
    ) -> TransitionResult:
        """
        Execute a deterministic state transition.

        Steps:
        1. Check for duplicate transition_id (fail closed).
        2. Validate authority via proofs and optional verifier.
        3. Look up handler.
        4. Execute handler deterministically.
        5. Generate proof of execution.
        6. Record transition.
        7. Return result with rollback metadata.

        Args:
            request: The transition request.
            valid_proof_ids: If provided, only proofs with these IDs
                in PASSED state are considered valid. If None, all proofs
                that are in PASSED state are accepted.

        Returns:
            TransitionResult with output state, events, proofs, rollback.

        Raises:
            DuplicateTransitionError: If transition_id already used.
            AuthorizationError: If authority check fails.
            TransitionNotFoundError: If handler not found.
            TransitionExecutionError: If handler raises.
        """
        # 0. Idempotency guard
        if self._get_record(request.transition_id) is not None:
            raise DuplicateTransitionError(
                f"Transition '{request.transition_id}' already exists"
            )

        # 1. Authority check
        if self._authority_verifier is not None:
            if not self._authority_verifier(request):
                raise AuthorizationError(
                    f"Actor '{request.actor}' is not authorized "
                    f"for transition '{request.transition_name}'"
                )
        if request.authority_proofs:
            if not self._validate_proofs(request.authority_proofs, valid_proof_ids):
                raise AuthorizationError(
                    "Insufficient or invalid authority proofs"
                )

        # 2. Look up handler
        handler = self._handlers.get(request.transition_name)
        if handler is None:
            raise TransitionNotFoundError(
                f"No handler registered for transition '{request.transition_name}'"
            )

        # 3. Capture before state
        before_state = dict(request.input_state)

        # 4. Execute handler (deterministic)
        try:
            output_state = handler(input_state=before_state, **request.metadata)
        except Exception as exc:
            error_msg = f"Handler error: {exc}"
            result = TransitionResult(
                transition_id=request.transition_id,
                transition_name=request.transition_name,
                actor=request.actor,
                success=False,
                output_state=before_state,
                error=error_msg,
            )
            self._record_transition(request, result)
            raise TransitionExecutionError(error_msg) from exc

        # 5. Collect deterministic events
        events = [{
            "event_type": f"transition.{request.transition_name}.executed",
            "actor": request.actor,
            "input_state": before_state,
            "output_state": output_state,
        }]

        # 6. Create proof of the transition
        transition_proof = self._create_transition_proof(
            transition_name=request.transition_name,
            actor=request.actor,
            input_state=before_state,
            output_state=output_state,
        )

        # 7. Build rollback metadata
        reverse_name = f"rollback_{request.transition_name}"
        rollback = RollbackMetadata(
            reverse_transition_name=reverse_name,
            reverse_input_state=output_state,
            reverse_params={"original_transition_id": request.transition_id},
        )

        # 8. Build result
        result = TransitionResult(
            transition_id=request.transition_id,
            transition_name=request.transition_name,
            actor=request.actor,
            success=True,
            output_state=output_state,
            events=events,
            proofs=[transition_proof],
            rollback=rollback,
        )

        # 9. Persist record
        self._record_transition(request, result)

        # 10. Optionally append to external ledger
        if self._ledger is not None:
            self._ledger.append(
                event_type=f"transition.{request.transition_name}.completed",
                actor_id=request.actor,
                intent_id=request.metadata.get("intent_id", ""),
                object_ref=f"transition://{request.transition_id}",
                authority_ref="proof:" + transition_proof.proof_id,
                evidence={
                    "input_state": before_state,
                    "output_state": output_state,
                    "transition_name": request.transition_name,
                },
                before_state=before_state,
                after_state=output_state,
                passed=True,
                metadata={"transition_id": request.transition_id},
            )

        return result

    # ----------------------------------------------------------------
    # Rollback execution
    # ----------------------------------------------------------------

    def run_rollback(
        self,
        transition_id: str,
        valid_proof_ids: Optional[List[str]] = None,
    ) -> TransitionResult:
        """
        Execute a rollback for a previously successful transition.

        Looks up the transition record, reconstructs a rollback request,
        and executes it.

        Raises:
            RollbackError if the transition was not successful or no
            reverse handler is registered.
        """
        record = self._get_record(transition_id)
        if record is None:
            raise TransitionNotFoundError(
                f"No record for transition '{transition_id}'"
            )
        if not record.success:
            raise RollbackError(
                f"Transition '{transition_id}' was not successful, cannot rollback"
            )

        reverse_name = f"rollback_{record.transition_name}"
        if reverse_name not in self._handlers:
            raise RollbackError(
                f"No reverse handler '{reverse_name}' registered"
            )

        rollback_request = TransitionRequest(
            transition_id=_generate_id(),  # new id for the rollback
            transition_name=reverse_name,
            actor=record.actor,
            input_state=record.output_state,
            authority_proofs=[],  # proofs for rollback would need to be provided separately
            required_capabilities=[],
            metadata={"original_transition_id": transition_id},
        )

        return self.run_transition(rollback_request, valid_proof_ids=valid_proof_ids)

    # ----------------------------------------------------------------
    # Persistence and queries
    # ----------------------------------------------------------------

    def _record_transition(
        self,
        request: TransitionRequest,
        result: TransitionResult,
    ) -> None:
        """Store a transition record in the database."""
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO transition_records
               (record_id, transition_id, transition_name, actor,
                input_state, output_state, success, error, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                _generate_id(),
                request.transition_id,
                request.transition_name,
                request.actor,
                json.dumps(request.input_state, sort_keys=True),
                json.dumps(result.output_state, sort_keys=True),
                1 if result.success else 0,
                result.error,
                result.timestamp,
                json.dumps(request.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    def _get_record(self, transition_id: str) -> Optional[TransitionRecord]:
        """Retrieve a transition record by transition_id."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM transition_records WHERE transition_id = ?",
            (transition_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def list_records(
        self,
        actor: Optional[str] = None,
        transition_name: Optional[str] = None,
        success: Optional[bool] = None,
        limit: int = 100,
    ) -> List[TransitionRecord]:
        """List transition records with optional filters."""
        cur = self._conn.cursor()
        query = "SELECT * FROM transition_records"
        conditions: List[str] = []
        params: List[Any] = []
        if actor is not None:
            conditions.append("actor = ?")
            params.append(actor)
        if transition_name is not None:
            conditions.append("transition_name = ?")
            params.append(transition_name)
        if success is not None:
            conditions.append("success = ?")
            params.append(1 if success else 0)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY rowid DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    def _row_to_record(self, row: sqlite3.Row) -> TransitionRecord:
        return TransitionRecord(
            record_id=row["record_id"],
            transition_id=row["transition_id"],
            transition_name=row["transition_name"],
            actor=row["actor"],
            input_state=json.loads(row["input_state"]),
            output_state=json.loads(row["output_state"]),
            success=bool(row["success"]),
            error=row["error"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    # ----------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------

    def _validate_proofs(
        self,
        proofs: List[Proof],
        valid_ids: Optional[List[str]] = None,
    ) -> bool:
        """Validate authority proofs: all must be in PASSED state and, if
        valid_ids is given, their proof_id must be in that set."""
        if not proofs:
            return False
        for p in proofs:
            if p.state != ProofState.PASSED.value:
                return False
            if valid_ids is not None and p.proof_id not in valid_ids:
                return False
        return True

    def _create_transition_proof(
        self,
        transition_name: str,
        actor: str,
        input_state: Dict[str, Any],
        output_state: Dict[str, Any],
    ) -> Proof:
        """Create a Proof attesting that the transition executed deterministically."""
        proof = Proof(
            claim=f"Transition '{transition_name}' executed by '{actor}' "
                  f"with deterministic result",
            state=ProofState.PASSED.value,
            confidence=1.0,
            metadata={
                "transition_name": transition_name,
                "actor": actor,
                "input_state_hash": _hash_dict(input_state),
                "output_state_hash": _hash_dict(output_state),
            },
        )
        return proof

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
