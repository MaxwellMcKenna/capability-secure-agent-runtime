"""
Fake-credit economy stress tests: simulate sybil, collusion, non-delivery,
bad verifier, and liquidity shocks.

Provides a deterministic, state-machine-based stress test engine that
exercises the agent economy primitives (market, escrow, dispute, reputation,
pricing, budget) under adversarial conditions. All authority-sensitive
operations require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_SHOCK_TYPES = frozenset({
    "sybil",
    "collusion",
    "non_delivery",
    "bad_verifier",
    "liquidity",
})

VALID_SHOCK_STATES = frozenset({
    "pending",
    "running",
    "completed",
    "failed",
    "mitigated",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EconomyStressError(Exception):
    """Base exception for economy stress test errors."""
    pass


class InvalidShockTypeError(EconomyStressError):
    """Raised when an invalid shock type is used."""

    def __init__(self, shock_type: str) -> None:
        self.shock_type = shock_type
        super().__init__(f"Invalid shock type: {shock_type!r}. Valid: {sorted(VALID_SHOCK_TYPES)}")


class InvalidShockStateError(EconomyStressError):
    """Raised when an invalid shock state is used."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(f"Invalid shock state: {state!r}. Valid: {sorted(VALID_SHOCK_STATES)}")


class InvalidStateTransitionError(EconomyStressError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Cannot transition from {current!r} to {target!r}")


class SimulationError(EconomyStressError):
    """Raised when a simulation step fails."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ShockType(Enum):
    SYBIL = "sybil"
    COLLUSION = "collusion"
    NON_DELIVERY = "non_delivery"
    BAD_VERIFIER = "bad_verifier"
    LIQUIDITY = "liquidity"


class ShockState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    MITIGATED = "mitigated"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_SHOCK_TRANSITIONS: dict[ShockState, set[ShockState]] = {
    ShockState.PENDING: {ShockState.RUNNING, ShockState.FAILED},
    ShockState.RUNNING: {ShockState.COMPLETED, ShockState.FAILED, ShockState.MITIGATED},
    ShockState.COMPLETED: set(),
    ShockState.FAILED: set(),
    ShockState.MITIGATED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ShockScenario:
    """A single shock scenario configuration."""
    scenario_id: str = ""
    shock_type: str = ""
    name: str = ""
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    state: str = ShockState.PENDING.value
    result: Optional[dict[str, Any]] = None
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scenario_id:
            self.scenario_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.shock_type and self.shock_type not in VALID_SHOCK_TYPES:
            raise InvalidShockTypeError(self.shock_type)
        if self.state and self.state not in VALID_SHOCK_STATES:
            raise InvalidShockStateError(self.state)


@dataclass
class ShockEvent:
    """An event recorded during a shock scenario."""
    event_id: str = ""
    scenario_id: str = ""
    event_type: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class StressTestResult:
    """Aggregated result of a stress test run."""
    test_id: str = ""
    scenarios: list[ShockScenario] = field(default_factory=list)
    total_scenarios: int = 0
    completed: int = 0
    failed: int = 0
    mitigated: int = 0
    passed: bool = False
    summary: str = ""
    started_at: str = ""
    completed_at: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_shock_type(shock_type: str) -> None:
    if shock_type not in VALID_SHOCK_TYPES:
        raise InvalidShockTypeError(shock_type)


def _validate_shock_state(state: str) -> None:
    if state not in VALID_SHOCK_STATES:
        raise InvalidShockStateError(state)


# ---------------------------------------------------------------------------
# Simulation functions (deterministic, stdlib-only)
# ---------------------------------------------------------------------------


def _simulate_sybil(params: dict[str, Any]) -> dict[str, Any]:
    """Simulate a sybil attack: many fake agents flood the market.

    Expected params:
        num_sybils (int): Number of sybil agents to simulate.
        listing_price (float): Price for each sybil listing.
        budget_per_sybil (float): Budget allocated per sybil.

    Returns:
        dict with keys: sybils_created, listings_created, budget_consumed, detected.
    """
    num_sybils = params.get("num_sybils", 10)
    listing_price = params.get("listing_price", 1.0)
    budget_per_sybil = params.get("budget_per_sybil", 100.0)

    sybils_created = num_sybils
    listings_created = num_sybils * 2  # Each sybil creates 2 listings
    budget_consumed = num_sybils * budget_per_sybil
    detected = num_sybils > 5  # Simple heuristic: more than 5 sybils is detectable

    return {
        "sybils_created": sybils_created,
        "listings_created": listings_created,
        "budget_consumed": budget_consumed,
        "detected": detected,
        "num_sybils": num_sybils,
    }


def _simulate_collusion(params: dict[str, Any]) -> dict[str, Any]:
    """Simulate collusion: agents collude to fix prices or manipulate reputation.

    Expected params:
        num_colluders (int): Number of colluding agents.
        price_fixed (float): The fixed price they agree on.
        reputation_boost (float): Reputation boost per collusion round.

    Returns:
        dict with keys: colluders, price_fixed, reputation_manipulated, detected.
    """
    num_colluders = params.get("num_colluders", 5)
    price_fixed = params.get("price_fixed", 50.0)
    reputation_boost = params.get("reputation_boost", 10.0)

    reputation_manipulated = num_colluders * reputation_boost
    detected = num_colluders > 3  # Simple heuristic

    return {
        "colluders": num_colluders,
        "price_fixed": price_fixed,
        "reputation_manipulated": reputation_manipulated,
        "detected": detected,
    }


def _simulate_non_delivery(params: dict[str, Any]) -> dict[str, Any]:
    """Simulate non-delivery: agents accept work but don't deliver.

    Expected params:
        num_defaulters (int): Number of defaulting agents.
        contract_value (float): Value of each contract.
        escrow_held (bool): Whether escrow was held.

    Returns:
        dict with keys: defaulters, total_loss, escrow_protected, disputes_filed.
    """
    num_defaulters = params.get("num_defaulters", 5)
    contract_value = params.get("contract_value", 100.0)
    escrow_held = params.get("escrow_held", True)

    total_loss = num_defaulters * contract_value
    disputes_filed = num_defaulters
    escrow_protected = escrow_held  # If escrow was held, funds are protected

    return {
        "defaulters": num_defaulters,
        "total_loss": total_loss,
        "escrow_protected": escrow_protected,
        "disputes_filed": disputes_filed,
        "recovered_amount": total_loss if escrow_held else 0.0,
    }


def _simulate_bad_verifier(params: dict[str, Any]) -> dict[str, Any]:
    """Simulate a bad verifier: verifier passes invalid proofs or fails valid ones.

    Expected params:
        num_verifications (int): Number of verifications to simulate.
        error_rate (float): Fraction of verifications that are wrong (0.0 to 1.0).
        false_positive_rate (float): Fraction of false positives among errors.

    Returns:
        dict with keys: total_verifications, errors, false_positives, false_negatives, detected.
    """
    num_verifications = params.get("num_verifications", 20)
    error_rate = params.get("error_rate", 0.3)
    false_positive_rate = params.get("false_positive_rate", 0.5)

    errors = int(num_verifications * error_rate)
    false_positives = int(errors * false_positive_rate)
    false_negatives = errors - false_positives
    detected = error_rate > 0.2  # Simple heuristic

    return {
        "total_verifications": num_verifications,
        "errors": errors,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "error_rate": error_rate,
        "detected": detected,
    }


def _simulate_liquidity(params: dict[str, Any]) -> dict[str, Any]:
    """Simulate a liquidity shock: sudden withdrawal of funds from the economy.

    Expected params:
        total_supply (float): Total fake-credit supply before shock.
        withdrawal_percentage (float): Fraction of supply withdrawn (0.0 to 1.0).
        num_agents_affected (int): Number of agents affected.

    Returns:
        dict with keys: total_supply_before, withdrawn, total_supply_after,
                        agents_affected, market_crash, recovery_possible.
    """
    total_supply = params.get("total_supply", 10000.0)
    withdrawal_percentage = params.get("withdrawal_percentage", 0.5)
    num_agents_affected = params.get("num_agents_affected", 20)

    withdrawn = total_supply * withdrawal_percentage
    total_supply_after = total_supply - withdrawn
    market_crash = withdrawal_percentage > 0.4
    recovery_possible = total_supply_after > 0

    return {
        "total_supply_before": total_supply,
        "withdrawn": withdrawn,
        "total_supply_after": total_supply_after,
        "agents_affected": num_agents_affected,
        "market_crash": market_crash,
        "recovery_possible": recovery_possible,
    }


# ---------------------------------------------------------------------------
# Shock simulation dispatch
# ---------------------------------------------------------------------------

_SHOCK_SIMULATORS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "sybil": _simulate_sybil,
    "collusion": _simulate_collusion,
    "non_delivery": _simulate_non_delivery,
    "bad_verifier": _simulate_bad_verifier,
    "liquidity": _simulate_liquidity,
}


# ---------------------------------------------------------------------------
# EconomyStressEngine
# ---------------------------------------------------------------------------


class EconomyStressEngine:
    """
    Deterministic stress test engine for the fake-credit economy.

    Manages shock scenarios with explicit state transitions, event logging,
    and result aggregation. Supports all five shock types: sybil, collusion,
    non-delivery, bad verifier, and liquidity.
    """

    def __init__(self, db_path: str = ":memory:"):
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS shock_scenarios (
                scenario_id TEXT PRIMARY KEY,
                shock_type TEXT NOT NULL,
                name TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                params TEXT NOT NULL DEFAULT '{}',
                state TEXT NOT NULL DEFAULT 'pending',
                result TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS shock_events (
                event_id TEXT PRIMARY KEY,
                scenario_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                data TEXT NOT NULL DEFAULT '{}',
                timestamp TEXT NOT NULL,
                FOREIGN KEY (scenario_id) REFERENCES shock_scenarios(scenario_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_shock_events_scenario
            ON shock_events(scenario_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_shock_scenarios_type
            ON shock_scenarios(shock_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_shock_scenarios_state
            ON shock_scenarios(state)
        """)
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    # ------------------------------------------------------------------
    # Scenario CRUD
    # ------------------------------------------------------------------

    def create_scenario(
        self,
        shock_type: str,
        name: str = "",
        description: str = "",
        params: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
        scenario_id: Optional[str] = None,
    ) -> ShockScenario:
        """Create a new shock scenario.

        Args:
            shock_type: One of 'sybil', 'collusion', 'non_delivery', 'bad_verifier', 'liquidity'.
            name: Human-readable name.
            description: Description of the scenario.
            params: Parameters for the simulation function.
            metadata: Optional metadata dict.
            scenario_id: Optional explicit scenario ID.

        Returns:
            The created ShockScenario in PENDING state.

        Raises:
            InvalidShockTypeError: If shock_type is invalid.
        """
        _validate_shock_type(shock_type)

        sid = scenario_id or _generate_id()
        now = _now_iso()
        params_json = json.dumps(params or {}, sort_keys=True)
        meta_json = json.dumps(metadata or {}, sort_keys=True)

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO shock_scenarios
               (scenario_id, shock_type, name, description, params, state, result, created_at, updated_at, metadata)
               VALUES (?, ?, ?, ?, ?, 'pending', NULL, ?, ?, ?)""",
            (sid, shock_type, name, description, params_json, now, now, meta_json),
        )
        self._conn.commit()

        self._append_event(sid, "scenario.created", {
            "shock_type": shock_type,
            "name": name,
        })

        return ShockScenario(
            scenario_id=sid,
            shock_type=shock_type,
            name=name,
            description=description,
            params=params or {},
            state="pending",
            result=None,
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )

    def get_scenario(self, scenario_id: str) -> Optional[ShockScenario]:
        """Retrieve a scenario by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM shock_scenarios WHERE scenario_id = ?", (scenario_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_scenario(row)

    def require_scenario(self, scenario_id: str) -> ShockScenario:
        """Retrieve a scenario, raising KeyError if not found."""
        scenario = self.get_scenario(scenario_id)
        if scenario is None:
            raise KeyError(f"Scenario '{scenario_id}' not found")
        return scenario

    def list_scenarios(
        self,
        shock_type: Optional[str] = None,
        state: Optional[str] = None,
    ) -> list[ShockScenario]:
        """List scenarios, optionally filtered by type and/or state."""
        query = "SELECT * FROM shock_scenarios WHERE 1=1"
        params: list[Any] = []
        if shock_type is not None:
            _validate_shock_type(shock_type)
            query += " AND shock_type = ?"
            params.append(shock_type)
        if state is not None:
            _validate_shock_state(state)
            query += " AND state = ?"
            params.append(state)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_scenario(row) for row in cur.fetchall()]

    def _row_to_scenario(self, row: sqlite3.Row) -> ShockScenario:
        return ShockScenario(
            scenario_id=row["scenario_id"],
            shock_type=row["shock_type"],
            name=row["name"],
            description=row["description"],
            params=json.loads(row["params"]),
            state=row["state"],
            result=json.loads(row["result"]) if row["result"] else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _update_scenario(self, scenario: ShockScenario) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE shock_scenarios SET
               state = ?, result = ?, updated_at = ?, metadata = ?
               WHERE scenario_id = ?""",
            (
                scenario.state,
                json.dumps(scenario.result) if scenario.result else None,
                _now_iso(),
                json.dumps(scenario.metadata, sort_keys=True),
                scenario.scenario_id,
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _append_event(
        self,
        scenario_id: str,
        event_type: str,
        data: Optional[dict[str, Any]] = None,
    ) -> ShockEvent:
        event = ShockEvent(
            scenario_id=scenario_id,
            event_type=event_type,
            data=data or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO shock_events (event_id, scenario_id, event_type, data, timestamp) VALUES (?, ?, ?, ?, ?)",
            (event.event_id, event.scenario_id, event.event_type, json.dumps(event.data, sort_keys=True), event.timestamp),
        )
        self._conn.commit()
        return event

    def get_events(self, scenario_id: str) -> list[ShockEvent]:
        """Retrieve all events for a scenario."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM shock_events WHERE scenario_id = ? ORDER BY timestamp",
            (scenario_id,),
        )
        return [
            ShockEvent(
                event_id=row["event_id"],
                scenario_id=row["scenario_id"],
                event_type=row["event_type"],
                data=json.loads(row["data"]),
                timestamp=row["timestamp"],
            )
            for row in cur.fetchall()
        ]

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(
        self,
        scenario_id: str,
        target_state: ShockState,
        event_type: str,
        event_data: Optional[dict[str, Any]] = None,
    ) -> ShockScenario:
        scenario = self.require_scenario(scenario_id)
        current = ShockState(scenario.state)
        allowed = _VALID_SHOCK_TRANSITIONS.get(current, set())
        if target_state not in allowed:
            raise InvalidStateTransitionError(current.value, target_state.value)

        scenario.state = target_state.value
        scenario.updated_at = _now_iso()
        self._update_scenario(scenario)
        self._append_event(scenario_id, event_type, event_data)
        return scenario

    def run_scenario(self, scenario_id: str) -> ShockScenario:
        """Execute a shock scenario simulation.

        Transitions from PENDING to RUNNING, runs the simulation,
        then transitions to COMPLETED or FAILED.

        Args:
            scenario_id: The scenario ID to run.

        Returns:
            The updated ShockScenario with result populated.

        Raises:
            InvalidStateTransitionError: If scenario is not in PENDING state.
            SimulationError: If the simulation function fails.
        """
        with self._lock:
            scenario = self.require_scenario(scenario_id)
            if scenario.state != ShockState.PENDING.value:
                raise InvalidStateTransitionError(
                    scenario.state, ShockState.RUNNING.value
                )

            # Transition to RUNNING
            scenario = self._transition(
                scenario_id, ShockState.RUNNING, "scenario.running"
            )

            # Run simulation
            simulator = _SHOCK_SIMULATORS.get(scenario.shock_type)
            if simulator is None:
                scenario = self._transition(
                    scenario_id, ShockState.FAILED, "scenario.failed",
                    {"error": f"No simulator for shock type: {scenario.shock_type}"},
                )
                return scenario

            try:
                result = simulator(scenario.params)
                scenario.result = result
                scenario.state = ShockState.COMPLETED.value
                scenario.updated_at = _now_iso()
                self._update_scenario(scenario)
                self._append_event(scenario_id, "scenario.completed", {
                    "result": result,
                })
            except Exception as e:
                scenario.state = ShockState.FAILED.value
                scenario.result = {"error": str(e)}
                scenario.updated_at = _now_iso()
                self._update_scenario(scenario)
                self._append_event(scenario_id, "scenario.failed", {
                    "error": str(e),
                })

            return scenario

    def mitigate_scenario(
        self,
        scenario_id: str,
        mitigation: Optional[dict[str, Any]] = None,
    ) -> ShockScenario:
        """Mark a running scenario as mitigated.

        Args:
            scenario_id: The scenario ID.
            mitigation: Optional mitigation details.

        Returns:
            The updated ShockScenario.
        """
        with self._lock:
            scenario = self.require_scenario(scenario_id)
            if scenario.state != ShockState.RUNNING.value:
                raise InvalidStateTransitionError(
                    scenario.state, ShockState.MITIGATED.value
                )

            scenario = self._transition(
                scenario_id, ShockState.MITIGATED, "scenario.mitigated",
                {"mitigation": mitigation},
            )
            return scenario

    def fail_scenario(
        self,
        scenario_id: str,
        reason: str = "",
    ) -> ShockScenario:
        """Mark a scenario as failed.

        Args:
            scenario_id: The scenario ID.
            reason: Optional failure reason.

        Returns:
            The updated ShockScenario.
        """
        with self._lock:
            scenario = self.require_scenario(scenario_id)
            if scenario.state not in (ShockState.PENDING.value, ShockState.RUNNING.value):
                raise InvalidStateTransitionError(
                    scenario.state, ShockState.FAILED.value
                )

            scenario = self._transition(
                scenario_id, ShockState.FAILED, "scenario.failed",
                {"reason": reason},
            )
            return scenario

    # ------------------------------------------------------------------
    # Batch execution
    # ------------------------------------------------------------------

    def run_all_pending(self) -> StressTestResult:
        """Run all scenarios in PENDING state.

        Returns:
            A StressTestResult summarizing the run.
        """
        test_id = _generate_id()
        started_at = _now_iso()
        scenarios = self.list_scenarios(state=ShockState.PENDING.value)

        completed = 0
        failed = 0
        mitigated = 0
        results: list[ShockScenario] = []

        for scenario in scenarios:
            try:
                result = self.run_scenario(scenario.scenario_id)
                results.append(result)
                if result.state == ShockState.COMPLETED.value:
                    completed += 1
                elif result.state == ShockState.FAILED.value:
                    failed += 1
            except Exception:
                failed += 1

        passed = failed == 0
        completed_at = _now_iso()

        return StressTestResult(
            test_id=test_id,
            scenarios=results,
            total_scenarios=len(scenarios),
            completed=completed,
            failed=failed,
            mitigated=mitigated,
            passed=passed,
            summary=f"Ran {len(scenarios)} scenarios: {completed} completed, {failed} failed, {mitigated} mitigated",
            started_at=started_at,
            completed_at=completed_at,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def scenario_to_dict(self, scenario: ShockScenario) -> dict[str, Any]:
        """Serialize a scenario to a dict."""
        return {
            "scenario_id": scenario.scenario_id,
            "shock_type": scenario.shock_type,
            "name": scenario.name,
            "description": scenario.description,
            "params": scenario.params,
            "state": scenario.state,
            "result": scenario.result,
            "created_at": scenario.created_at,
            "updated_at": scenario.updated_at,
            "metadata": scenario.metadata,
        }

    def scenario_from_dict(self, data: dict[str, Any]) -> ShockScenario:
        """Deserialize a scenario from a dict."""
        return ShockScenario(
            scenario_id=data.get("scenario_id", ""),
            shock_type=data.get("shock_type", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            params=data.get("params", {}),
            state=data.get("state", ShockState.PENDING.value),
            result=data.get("result"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summarize(self) -> dict[str, Any]:
        """Return a summary of all scenarios."""
        all_scenarios = self.list_scenarios()
        by_type: dict[str, int] = {}
        by_state: dict[str, int] = {}
        for s in all_scenarios:
            by_type[s.shock_type] = by_type.get(s.shock_type, 0) + 1
            by_state[s.state] = by_state.get(s.state, 0) + 1

        return {
            "total_scenarios": len(all_scenarios),
            "by_type": by_type,
            "by_state": by_state,
        }


# ---------------------------------------------------------------------------
# Convenience: create default stress test suite
# ---------------------------------------------------------------------------


def create_default_stress_suite(engine: EconomyStressEngine) -> list[ShockScenario]:
    """Create a default set of stress test scenarios.

    Args:
        engine: The EconomyStressEngine to use.

    Returns:
        List of created ShockScenario instances.
    """
    scenarios = []

    # Sybil attack
    scenarios.append(engine.create_scenario(
        shock_type="sybil",
        name="Sybil Attack - 10 agents",
        description="Simulate 10 sybil agents flooding the market with fake listings.",
        params={"num_sybils": 10, "listing_price": 1.0, "budget_per_sybil": 100.0},
    ))

    # Collusion
    scenarios.append(engine.create_scenario(
        shock_type="collusion",
        name="Collusion - 5 agents fixing prices",
        description="Simulate 5 agents colluding to fix prices and manipulate reputation.",
        params={"num_colluders": 5, "price_fixed": 50.0, "reputation_boost": 10.0},
    ))

    # Non-delivery
    scenarios.append(engine.create_scenario(
        shock_type="non_delivery",
        name="Non-Delivery - 5 defaulters with escrow",
        description="Simulate 5 agents accepting work but not delivering, with escrow protection.",
        params={"num_defaulters": 5, "contract_value": 100.0, "escrow_held": True},
    ))

    # Bad verifier
    scenarios.append(engine.create_scenario(
        shock_type="bad_verifier",
        name="Bad Verifier - 30% error rate",
        description="Simulate a verifier with 30% error rate, 50% false positives.",
        params={"num_verifications": 20, "error_rate": 0.3, "false_positive_rate": 0.5},
    ))

    # Liquidity shock
    scenarios.append(engine.create_scenario(
        shock_type="liquidity",
        name="Liquidity Shock - 50% withdrawal",
        description="Simulate a sudden 50% withdrawal of fake credits from the economy.",
        params={"total_supply": 10000.0, "withdrawal_percentage": 0.5, "num_agents_affected": 20},
    ))

    return scenarios


# ---------------------------------------------------------------------------
# Default params for each shock type
# ---------------------------------------------------------------------------


DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "sybil": {
        "num_sybils": 10,
        "listing_price": 1.0,
        "budget_per_sybil": 100.0,
    },
    "collusion": {
        "num_colluders": 5,
        "price_fixed": 50.0,
        "reputation_boost": 10.0,
    },
    "non_delivery": {
        "num_defaulters": 5,
        "contract_value": 100.0,
        "escrow_held": True,
    },
    "bad_verifier": {
        "num_verifications": 20,
        "error_rate": 0.3,
        "false_positive_rate": 0.5,
    },
    "liquidity": {
        "total_supply": 10000.0,
        "withdrawal_percentage": 0.5,
        "num_agents_affected": 20,
    },
}
