"""
Local dogfood CLI: create an intent, allocate resources, run an agent,
inspect proof, and commit result.

This module provides a narrow CLI that exercises the AI-native kernel
facade by composing existing primitives (IntentCellStore, CapabilityWallet,
CausalLedger, ResourceAllocator, IntentScheduler, Supervisor, VerifierMesh,
ConstraintField, CommitProtocol, ShadowWorld, SideEffectGateway, etc.)
into a deterministic, inspectable workflow.

State transitions are explicitly modeled so that later waves can inspect,
replay, or verify them. Where authority, money, side effects, memory, or
cross-peer communication appear, explicit policy/capability/proof inputs
are required.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler, RetryStrategy
from agent_environment_lab.ai_native.supervisor import Supervisor, WorkerSpec, RestartPolicy
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.constraint_field import ConstraintField, ConstraintContext
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
)
from agent_environment_lab.ai_native.daemon_inspection import (
    DaemonInspector,
    InspectionRequest,
    InspectionResult,
    create_daemon_inspector,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DB_DIR = "./.aid_dogfood"
DEFAULT_AGENT_ID = "dogfood_agent"
DEFAULT_INTENT_OWNER = "dogfood_user"
DEFAULT_INTENT_GOAL = "dogfood test: create, allocate, run, inspect, commit"
DEFAULT_BUDGET = 100.0
DEFAULT_RESOURCE_LIMIT = 50
DEFAULT_VERIFIER_TIMEOUT = 10


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DogfoodCLIError(Exception):
    """Base exception for dogfood CLI errors."""
    pass


class DogfoodStepError(DogfoodCLIError):
    """Raised when a step in the dogfood workflow fails."""
    def __init__(self, step: str, message: str) -> None:
        self.step = step
        super().__init__(f"Step '{step}' failed: {message}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DogfoodState:
    """Serializable state of the dogfood workflow."""
    db_dir: str
    intent_id: str = ""
    grant_id: str = ""
    allocation_id: str = ""
    branch_id: str = ""
    proposal_id: str = ""
    commit_record_id: str = ""
    agent_run_id: str = ""
    verifier_run_id: str = ""
    proof_event_id: str = ""
    status: str = "initialized"
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DogfoodState":
        return cls(**data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _ensure_dir(path: str) -> str:
    """Ensure a directory exists and return its path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return str(p.resolve())


def _db_path(db_dir: str, name: str) -> str:
    """Return a path for a SQLite database file."""
    return str(Path(db_dir) / f"{name}.sqlite")


# ---------------------------------------------------------------------------
# DogfoodRunner
# ---------------------------------------------------------------------------


class DogfoodRunner:
    """
    Orchestrates the dogfood workflow: create intent, allocate resources,
    run agent, inspect proof, commit result.

    All state transitions are recorded in the causal ledger and can be
    inspected, replayed, or verified by later waves.
    """

    def __init__(self, db_dir: str) -> None:
        self._db_dir = _ensure_dir(db_dir)
        self._state = DogfoodState(
            db_dir=self._db_dir,
            created_at=_now_iso(),
            updated_at=_now_iso(),
        )

        # Initialize stores
        self._intent_store = IntentCellStore(_db_path(self._db_dir, "intents"))
        self._wallet = CapabilityWallet(
            _db_path(self._db_dir, "wallet"),
            signing_key=b"dogfood-secret-32-bytes!!",
        )
        self._ledger = CausalLedger(_db_path(self._db_dir, "ledger"))
        self._resource_allocator = ResourceAllocator(_db_path(self._db_dir, "resources"))
        self._scheduler = IntentScheduler(_db_path(self._db_dir, "scheduler"))
        self._supervisor = Supervisor(db_path=_db_path(self._db_dir, "supervisor"))
        self._verifier_mesh = VerifierMesh(db_path=_db_path(self._db_dir, "verifiers"))
        self._constraint_field = ConstraintField(_db_path(self._db_dir, "constraints"))
        self._shadow_world = ShadowWorld(root=Path(self._db_dir) / "shadow")
        self._commit_protocol = CommitProtocol(
            db_path=_db_path(self._db_dir, "commits"),
            shadow_world=self._shadow_world,
            verifier_mesh=self._verifier_mesh,
            constraint_field=self._constraint_field,
        )
        self._side_effect_gateway = SideEffectGateway(
            wallet=self._wallet,
            ledger=self._ledger,
        )
        self._inspector = create_daemon_inspector(
            intent_store=self._intent_store,
            causal_ledger=self._ledger,
            wallet=self._wallet,
            scheduler=self._scheduler,
            resource_allocator=self._resource_allocator,
            supervisor=self._supervisor,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> DogfoodState:
        return self._state

    @property
    def intent_store(self) -> IntentCellStore:
        return self._intent_store

    @property
    def wallet(self) -> CapabilityWallet:
        return self._wallet

    @property
    def ledger(self) -> CausalLedger:
        return self._ledger

    @property
    def resource_allocator(self) -> ResourceAllocator:
        return self._resource_allocator

    @property
    def scheduler(self) -> IntentScheduler:
        return self._scheduler

    @property
    def supervisor(self) -> Supervisor:
        return self._supervisor

    @property
    def verifier_mesh(self) -> VerifierMesh:
        return self._verifier_mesh

    @property
    def constraint_field(self) -> ConstraintField:
        return self._constraint_field

    @property
    def shadow_world(self) -> ShadowWorld:
        return self._shadow_world

    @property
    def commit_protocol(self) -> CommitProtocol:
        return self._commit_protocol

    @property
    def side_effect_gateway(self) -> SideEffectGateway:
        return self._side_effect_gateway

    @property
    def inspector(self) -> DaemonInspector:
        return self._inspector

    # ------------------------------------------------------------------
    # Step 1: Create intent
    # ------------------------------------------------------------------

    def step_create_intent(
        self,
        owner: str = DEFAULT_INTENT_OWNER,
        goal: str = DEFAULT_INTENT_GOAL,
        budget: float = DEFAULT_BUDGET,
    ) -> str:
        """Create an intent and register it with the scheduler.

        Returns the intent_id.
        """
        # Create the intent cell
        cell = self._intent_store.create(
            owner=owner,
            goal=goal,
            budget=budget,
        )
        intent_id = cell.intent_id

        # Register with scheduler
        self._scheduler.register(
            intent_id=intent_id,
            priority=50,
            retry_strategy=RetryStrategy.FIXED,
            max_retries=2,
            retry_delay_seconds=0.5,
            metadata={"source": "dogfood_cli"},
        )

        # Record in causal ledger
        self._ledger.append(
            event_type="dogfood.intent_created",
            actor_id=owner,
            intent_id=intent_id,
            object_ref=make_object_ref("intent", intent_id),
            authority_ref="self",
            evidence={
                "owner": owner,
                "goal": goal,
                "budget": budget,
            },
            after_state={"status": "active", "intent_id": intent_id},
            metadata={"source": "dogfood_cli"},
        )

        self._state.intent_id = intent_id
        self._state.status = "intent_created"
        self._state.updated_at = _now_iso()
        return intent_id

    # ------------------------------------------------------------------
    # Step 2: Allocate resources
    # ------------------------------------------------------------------

    def step_allocate_resources(
        self,
        resource_type: str = "model_calls",
        limit: float = DEFAULT_RESOURCE_LIMIT,
        amount: float = 10.0,
    ) -> str:
        """Set a budget and allocate resources for the intent.

        Returns the allocation_id.
        """
        intent_id = self._state.intent_id
        if not intent_id:
            raise DogfoodStepError("allocate_resources", "No intent_id in state")

        # Set budget
        self._resource_allocator.set_budget(
            intent_id=intent_id,
            resource_type=resource_type,
            limit=limit,
            unit="calls",
            description="Dogfood test budget",
        )

        # Allocate
        allocation = self._resource_allocator.allocate(
            intent_id=intent_id,
            resource_type=resource_type,
            amount=amount,
            unit="calls",
            metadata={"source": "dogfood_cli"},
        )

        # Record in causal ledger
        self._ledger.append(
            event_type="dogfood.resources_allocated",
            actor_id=DEFAULT_INTENT_OWNER,
            intent_id=intent_id,
            object_ref=make_object_ref("resource", allocation.allocation_id),
            authority_ref="self",
            evidence={
                "resource_type": resource_type,
                "limit": limit,
                "amount": amount,
                "allocation_id": allocation.allocation_id,
            },
            after_state={
                "budget_limit": limit,
                "allocated": amount,
                "remaining": limit - amount,
            },
            metadata={"source": "dogfood_cli"},
        )

        self._state.allocation_id = allocation.allocation_id
        self._state.status = "resources_allocated"
        self._state.updated_at = _now_iso()
        return allocation.allocation_id

    # ------------------------------------------------------------------
    # Step 3: Issue capability grant
    # ------------------------------------------------------------------

    def step_issue_grant(
        self,
        subject: str = DEFAULT_AGENT_ID,
        allowed_actions: Optional[list[str]] = None,
        ttl_seconds: int = 3600,
    ) -> str:
        """Issue a capability grant for the intent.

        Returns the grant_id.
        """
        intent_id = self._state.intent_id
        if not intent_id:
            raise DogfoodStepError("issue_grant", "No intent_id in state")

        if allowed_actions is None:
            allowed_actions = ["filesystem:read", "filesystem:write", "command:execute"]

        grant = self._wallet.issue_for_intent(
            intent_id=intent_id,
            subject=subject,
            adapter="side_effect_gateway",
            allowed_actions=allowed_actions,
            granted_capabilities=["dogfood:test"],
            ttl_seconds=ttl_seconds,
            metadata={"source": "dogfood_cli"},
        )

        # Record in causal ledger
        self._ledger.append(
            event_type="dogfood.grant_issued",
            actor_id=DEFAULT_INTENT_OWNER,
            intent_id=intent_id,
            object_ref=make_object_ref("capability", grant.grant_id),
            authority_ref="self",
            evidence={
                "subject": subject,
                "allowed_actions": allowed_actions,
                "ttl_seconds": ttl_seconds,
                "grant_id": grant.grant_id,
            },
            after_state={"status": "active", "grant_id": grant.grant_id},
            metadata={"source": "dogfood_cli"},
        )

        self._state.grant_id = grant.grant_id
        self._state.status = "grant_issued"
        self._state.updated_at = _now_iso()
        return grant.grant_id

    # ------------------------------------------------------------------
    # Step 4: Run agent (via supervisor)
    # ------------------------------------------------------------------

    def step_run_agent(
        self,
        agent_id: str = DEFAULT_AGENT_ID,
    ) -> str:
        """Register and run an agent worker via the supervisor.

        Returns the worker run identifier.
        """
        intent_id = self._state.intent_id
        grant_id = self._state.grant_id
        if not intent_id:
            raise DogfoodStepError("run_agent", "No intent_id in state")
        if not grant_id:
            raise DogfoodStepError("run_agent", "No grant_id in state")

        # Define a simple agent worker function
        def agent_worker(state: dict[str, Any]) -> dict[str, Any]:
            """Simulate an agent that performs a side-effect operation."""
            # Use the side-effect gateway to read a file
            request = SideEffectRequest(
                kind="filesystem",
                action="read",
                params={"path": "/etc/hostname"},
                grant_id=grant_id,
                intent_id=intent_id,
                actor_id=agent_id,
                metadata={"source": "dogfood_cli"},
            )
            result = self._side_effect_gateway.execute(request)
            return {
                "agent_id": agent_id,
                "intent_id": intent_id,
                "side_effect_result": {
                    "success": result.success,
                    "data": result.data,
                    "error": result.error,
                },
                "timestamp": _now_iso(),
            }

        # Register the worker
        spec = WorkerSpec(
            name=agent_id,
            fn=agent_worker,
            metadata={"intent_id": intent_id, "grant_id": grant_id},
        )
        self._supervisor.register_worker(spec)

        # Run the worker
        run = self._supervisor.run_with_restart(
            worker_name=agent_id,
            policy=RestartPolicy(
                strategy="one_for_one",
                max_restarts=2,
                backoff_seconds=0.5,
            ),
            state={
                "intent_id": intent_id,
                "grant_id": grant_id,
            },
        )

        # Record in causal ledger
        self._ledger.append(
            event_type="dogfood.agent_run",
            actor_id=agent_id,
            intent_id=intent_id,
            object_ref=make_object_ref("agent", agent_id),
            authority_ref=make_object_ref("capability", grant_id),
            evidence={
                "agent_id": agent_id,
                "run_status": run.status,
                "run_output": run.output,
                "run_error": run.error,
            },
            after_state={"status": run.status, "output": run.output},
            metadata={"source": "dogfood_cli"},
        )

        run_id = f"{agent_id}_{run.timestamp}"
        self._state.agent_run_id = run_id
        self._state.status = "agent_run"
        self._state.updated_at = _now_iso()
        return run_id

    # ------------------------------------------------------------------
    # Step 5: Inspect proof
    # ------------------------------------------------------------------

    def step_inspect_proof(self) -> InspectionResult:
        """Inspect the causal ledger for proof of the workflow.

        Returns an InspectionResult with events for the intent.
        """
        intent_id = self._state.intent_id
        if not intent_id:
            raise DogfoodStepError("inspect_proof", "No intent_id in state")

        # Use the daemon inspector to get all events for this intent
        result = self._inspector.replay_intent_lifecycle(
            intent_id=intent_id,
            actor=DEFAULT_INTENT_OWNER,
        )

        # Record the inspection in the ledger
        self._ledger.append(
            event_type="dogfood.proof_inspected",
            actor_id=DEFAULT_INTENT_OWNER,
            intent_id=intent_id,
            object_ref=make_object_ref("intent", intent_id),
            authority_ref="self",
            evidence={
                "total_events": result.total_count,
                "allowed": result.allowed,
                "reason": result.reason,
            },
            after_state={"inspected": True, "event_count": result.total_count},
            metadata={"source": "dogfood_cli"},
        )

        self._state.status = "proof_inspected"
        self._state.updated_at = _now_iso()
        return result

    # ------------------------------------------------------------------
    # Step 6: Commit result
    # ------------------------------------------------------------------

    def step_commit_result(
        self,
        destination: Optional[str] = None,
    ) -> str:
        """Create a shadow branch, verify, and commit the result.

        Returns the commit record_id.
        """
        intent_id = self._state.intent_id
        if not intent_id:
            raise DogfoodStepError("commit_result", "No intent_id in state")

        # Create a shadow branch
        branch_id = f"dogfood_branch_{uuid.uuid4().hex[:8]}"
        branch = self._shadow_world.create_branch(
            name=branch_id,
            source_dir=self._db_dir,
        )

        # Run a verification command in the branch
        verify_result = self._shadow_world.verify(
            branch_id=branch_id,
            command=["python3", "-c", "print('dogfood verify ok')"],
            timeout=DEFAULT_VERIFIER_TIMEOUT,
        )

        # Create a commit proposal
        dest = destination or str(Path(self._db_dir) / "committed")
        proposal = self._commit_protocol.propose(
            intent_id=intent_id,
            branch_id=branch_id,
            destination=dest,
            summary="Dogfood test commit",
            required_verifiers=[],
            metadata={"source": "dogfood_cli"},
        )

        # Evaluate the proposal
        decision = self._commit_protocol.evaluate(proposal.proposal_id)

        if not decision.allowed:
            raise DogfoodStepError(
                "commit_result",
                f"Commit evaluation failed: {decision.reason}",
            )

        # Execute the commit
        record = self._commit_protocol.commit(proposal.proposal_id)

        # Record in causal ledger
        self._ledger.append(
            event_type="dogfood.result_committed",
            actor_id=DEFAULT_INTENT_OWNER,
            intent_id=intent_id,
            object_ref=make_object_ref("commit", record.record_id),
            authority_ref="self",
            evidence={
                "branch_id": branch_id,
                "proposal_id": proposal.proposal_id,
                "destination": dest,
                "verify_passed": verify_result.returncode == 0,
                "decision_allowed": decision.allowed,
            },
            after_state={
                "status": "committed",
                "commit_record_id": record.record_id,
                "destination": dest,
            },
            metadata={"source": "dogfood_cli"},
        )

        self._state.branch_id = branch_id
        self._state.proposal_id = proposal.proposal_id
        self._state.commit_record_id = record.record_id
        self._state.status = "committed"
        self._state.updated_at = _now_iso()
        return record.record_id

    # ------------------------------------------------------------------
    # Run full workflow
    # ------------------------------------------------------------------

    def run_full_workflow(
        self,
        owner: str = DEFAULT_INTENT_OWNER,
        goal: str = DEFAULT_INTENT_GOAL,
        budget: float = DEFAULT_BUDGET,
        resource_type: str = "model_calls",
        resource_limit: float = DEFAULT_RESOURCE_LIMIT,
        resource_amount: float = 10.0,
        agent_id: str = DEFAULT_AGENT_ID,
        grant_actions: Optional[list[str]] = None,
        commit_destination: Optional[str] = None,
    ) -> DogfoodState:
        """Run the full dogfood workflow end-to-end.

        Returns the final DogfoodState.
        """
        steps = [
            ("create_intent", lambda: self.step_create_intent(
                owner=owner, goal=goal, budget=budget,
            )),
            ("allocate_resources", lambda: self.step_allocate_resources(
                resource_type=resource_type,
                limit=resource_limit,
                amount=resource_amount,
            )),
            ("issue_grant", lambda: self.step_issue_grant(
                subject=agent_id,
                allowed_actions=grant_actions,
            )),
            ("run_agent", lambda: self.step_run_agent(
                agent_id=agent_id,
            )),
            ("inspect_proof", lambda: self.step_inspect_proof()),
            ("commit_result", lambda: self.step_commit_result(
                destination=commit_destination,
            )),
        ]

        for step_name, step_fn in steps:
            try:
                step_fn()
            except DogfoodStepError:
                raise
            except Exception as e:
                raise DogfoodStepError(step_name, str(e)) from e

        self._state.status = "completed"
        self._state.updated_at = _now_iso()
        return self._state

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close all database connections."""
        self._intent_store.close()
        self._wallet.close()
        self._ledger.close()
        self._resource_allocator.close()
        self._scheduler.close()
        self._constraint_field.close()
        self._commit_protocol.close()
        # Supervisor has no close method; skip
        # VerifierMesh has no close method; skip
        # ShadowWorld has no close method; skip


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local dogfood CLI for the AI-native kernel",
    )
    parser.add_argument(
        "--db-dir",
        default=DEFAULT_DB_DIR,
        help=f"Directory for SQLite databases (default: {DEFAULT_DB_DIR})",
    )
    parser.add_argument(
        "--owner",
        default=DEFAULT_INTENT_OWNER,
        help=f"Intent owner (default: {DEFAULT_INTENT_OWNER})",
    )
    parser.add_argument(
        "--goal",
        default=DEFAULT_INTENT_GOAL,
        help=f"Intent goal (default: {DEFAULT_INTENT_GOAL})",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=DEFAULT_BUDGET,
        help=f"Intent budget (default: {DEFAULT_BUDGET})",
    )
    parser.add_argument(
        "--resource-type",
        default="model_calls",
        help="Resource type to allocate (default: model_calls)",
    )
    parser.add_argument(
        "--resource-limit",
        type=float,
        default=DEFAULT_RESOURCE_LIMIT,
        help=f"Resource budget limit (default: {DEFAULT_RESOURCE_LIMIT})",
    )
    parser.add_argument(
        "--resource-amount",
        type=float,
        default=10.0,
        help="Resource allocation amount (default: 10.0)",
    )
    parser.add_argument(
        "--agent-id",
        default=DEFAULT_AGENT_ID,
        help=f"Agent ID (default: {DEFAULT_AGENT_ID})",
    )
    parser.add_argument(
        "--commit-destination",
        default=None,
        help="Destination directory for commit (default: <db_dir>/committed)",
    )
    parser.add_argument(
        "--state-file",
        default=None,
        help="Path to save/load state JSON (default: <db_dir>/state.json)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output result as JSON",
    )

    subparsers = parser.add_subparsers(dest="command", help="Subcommand")

    # run (default)
    run_parser = subparsers.add_parser("run", help="Run the full dogfood workflow")
    run_parser.add_argument("--step", default=None, choices=[
        "create_intent",
        "allocate_resources",
        "issue_grant",
        "run_agent",
        "inspect_proof",
        "commit_result",
    ], help="Run a single step instead of the full workflow")

    # inspect
    inspect_parser = subparsers.add_parser("inspect", help="Inspect the daemon state")
    inspect_parser.add_argument("--scope", default="intents", choices=[
        "intents", "actors", "resources", "events", "authority", "pending_approvals",
    ], help="Inspection scope (default: intents)")
    inspect_parser.add_argument("--intent-id", default=None, help="Filter by intent ID")
    inspect_parser.add_argument("--limit", type=int, default=100, help="Max results")

    # status
    status_parser = subparsers.add_parser("status", help="Show dogfood state")
    status_parser.add_argument("--state-file", default=None, help="Path to state JSON file")

    return parser


def _load_state(state_file: str) -> Optional[DogfoodState]:
    """Load state from a JSON file."""
    path = Path(state_file)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return DogfoodState.from_dict(data)
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def _save_state(state: DogfoodState, state_file: str) -> None:
    """Save state to a JSON file."""
    path = Path(state_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(state.to_dict(), indent=2, default=str),
        encoding="utf-8",
    )


def cmd_run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the run command."""
    runner = DogfoodRunner(args.db_dir)
    try:
        if args.step:
            # Run a single step
            step_map = {
                "create_intent": lambda: runner.step_create_intent(
                    owner=args.owner, goal=args.goal, budget=args.budget,
                ),
                "allocate_resources": lambda: runner.step_allocate_resources(
                    resource_type=args.resource_type,
                    limit=args.resource_limit,
                    amount=args.resource_amount,
                ),
                "issue_grant": lambda: runner.step_issue_grant(
                    subject=args.agent_id,
                ),
                "run_agent": lambda: runner.step_run_agent(
                    agent_id=args.agent_id,
                ),
                "inspect_proof": lambda: runner.step_inspect_proof(),
                "commit_result": lambda: runner.step_commit_result(
                    destination=args.commit_destination,
                ),
            }
            fn = step_map.get(args.step)
            if fn is None:
                return {"error": f"Unknown step: {args.step}"}
            result = fn()
            state_dict = runner.state.to_dict()
            if args.state_file:
                _save_state(runner.state, args.state_file)
            return {
                "status": "ok",
                "step": args.step,
                "result": result if not isinstance(result, InspectionResult) else {
                    "allowed": result.allowed,
                    "reason": result.reason,
                    "total_count": result.total_count,
                    "data": result.data,
                },
                "state": state_dict,
            }
        else:
            # Run full workflow
            state = runner.run_full_workflow(
                owner=args.owner,
                goal=args.goal,
                budget=args.budget,
                resource_type=args.resource_type,
                resource_limit=args.resource_limit,
                resource_amount=args.resource_amount,
                agent_id=args.agent_id,
                commit_destination=args.commit_destination,
            )
            if args.state_file:
                _save_state(state, args.state_file)
            return {
                "status": "ok",
                "state": state.to_dict(),
            }
    except DogfoodStepError as e:
        return {"error": str(e), "step": e.step}
    except Exception as e:
        return {"error": str(e)}
    finally:
        runner.close()


def cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the inspect command."""
    runner = DogfoodRunner(args.db_dir)
    try:
        request = InspectionRequest(
            scope=args.scope,
            actor=DEFAULT_INTENT_OWNER,
            intent_id=args.intent_id,
            limit=args.limit,
        )
        result = runner.inspector.inspect(request)
        return {
            "status": "ok",
            "scope": args.scope,
            "allowed": result.allowed,
            "reason": result.reason,
            "total_count": result.total_count,
            "data": result.data,
        }
    except Exception as e:
        return {"error": str(e)}
    finally:
        runner.close()


def cmd_status(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the status command."""
    state_file = args.state_file or str(Path(args.db_dir) / "state.json")
    state = _load_state(state_file)
    if state is None:
        return {
            "status": "error",
            "error": f"No state found at {state_file}",
        }
    return {
        "status": "ok",
        "state": state.to_dict(),
    }


def main(argv: Optional[list[str]] = None) -> int:
    """Main entry point for the dogfood CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Default to 'run' if no subcommand given
    if args.command is None:
        args.command = "run"

    try:
        if args.command == "run":
            result = cmd_run(args)
        elif args.command == "inspect":
            result = cmd_inspect(args)
        elif args.command == "status":
            result = cmd_status(args)
        else:
            result = {"error": f"Unknown command: {args.command}"}

        if args.json or args.command != "run":
            print(json.dumps(result, indent=2, default=str))
        else:
            # Human-readable output for run
            if "error" in result:
                print(f"ERROR: {result['error']}")
                if "step" in result:
                    print(f"  Failed at step: {result['step']}")
                return 1
            state = result.get("state", {})
            print(f"Dogfood workflow completed successfully.")
            print(f"  Status: {state.get('status', 'unknown')}")
            print(f"  Intent ID: {state.get('intent_id', 'N/A')}")
            print(f"  Grant ID: {state.get('grant_id', 'N/A')}")
            print(f"  Allocation ID: {state.get('allocation_id', 'N/A')}")
            print(f"  Agent Run ID: {state.get('agent_run_id', 'N/A')}")
            print(f"  Commit Record ID: {state.get('commit_record_id', 'N/A')}")
            print(f"  DB Dir: {state.get('db_dir', 'N/A')}")

        return 0 if "error" not in result else 1

    except Exception as e:
        print(json.dumps({"error": str(e)}, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
