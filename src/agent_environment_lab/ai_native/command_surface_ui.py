"""
Command Surface UI: minimal local UI over AI-native APIs for dogfooding.

Provides a simple terminal-based UI that lets humans inspect and control:
- Missions and intents
- Authority grants
- Proofs and risk reviews
- Resource budgets and spend
- Market listings and bids
- Memory writes and reviews
- Emergency stops
- Human preferences

All state transitions are explicit and recorded for later inspection,
replay, or verification. Where authority, money, side effects, memory,
or cross-peer communication appear, explicit policy/capability/proof
inputs are required.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.command_model import (
    CommandModel,
    Mission,
    MissionStatus,
    IntentGraph,
    IntentGraphEdgeType,
    AuthorityCheck,
    ResourceCheck,
    RiskAssessment,
    MissionNotFoundError,
    IntentNotFoundError,
    AuthorityDeniedError,
    ProofFailedError,
    ResourceExhaustedError,
    MarketError,
    RiskThresholdExceededError,
)
from agent_environment_lab.ai_native.approval_queue import (
    ApprovalQueue,
    ApprovalRequest,
    ConsequenceSummary,
)
from agent_environment_lab.ai_native.authority_dashboard import (
    AuthorityDashboard,
    GrantSummary,
    IntentAuthoritySummary,
    build_authority_dashboard,
    get_grant_detail,
    get_intent_authority,
    get_revokable_grants,
    dashboard_to_dict,
    dashboard_to_json,
    dashboard_to_markdown,
)
from agent_environment_lab.ai_native.emergency_stop import (
    EmergencyStop,
    EmergencyStopRecord,
    STOP_SCOPE_GLOBAL,
    STOP_SCOPE_AGENT,
    STOP_SCOPE_INTENT,
    STOP_SCOPE_CAPABILITY,
)
from agent_environment_lab.ai_native.human_preferences import (
    HumanPreference,
    HumanPreferenceStore,
    PreferencePriority,
    PreferenceState,
)
from agent_environment_lab.ai_native.market_dashboard import (
    DashboardFilter,
    DashboardSnapshot,
    MarketDashboard,
)
from agent_environment_lab.ai_native.memory_review import (
    MemoryReview,
    MemoryWrite,
)
from agent_environment_lab.ai_native.proof_risk_review import (
    ProofRiskReview,
    ProofRiskReviewStore,
    ReviewState,
    RiskLevel,
    VerifierConfidence,
    RiskAssessment as PRRiskAssessment,
    RollbackPlan,
    create_review,
    default_rollback_plan,
    default_risk_assessment,
    review_summary,
    can_commit,
)
from agent_environment_lab.ai_native.resource_dashboard import (
    ResourceDashboard,
    DashboardRecord,
    DashboardSnapshot as ResourceSnapshot,
    SpendEntry,
    Bottleneck,
    CostProjection,
)
from agent_environment_lab.ai_native.schemas import (
    known_schema_kinds,
    validate_object,
    canonicalize_object,
)
from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    is_object_ref,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
    verify_envelope,
    VALID_PROTOCOLS,
)
from agent_environment_lab.ai_native.event_envelope import (
    NormalizedEventEnvelope,
    normalize_event,
    generate_correlation_id,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UI_VERSION = "1.0.0"

# ANSI color codes for terminal output
class Color:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CommandSurfaceUIError(Exception):
    """Base exception for command surface UI errors."""
    pass


class UnknownCommandError(CommandSurfaceUIError):
    """Raised when an unknown command is entered."""
    pass


class InvalidArgumentError(CommandSurfaceUIError):
    """Raised when command arguments are invalid."""
    pass


# ---------------------------------------------------------------------------
# UI State
# ---------------------------------------------------------------------------


@dataclass
class UISession:
    """Session state for the command surface UI."""
    session_id: str
    started_at: float
    command_count: int = 0
    last_command: str = ""
    last_result: str = ""
    current_mission_id: str = ""
    current_intent_id: str = ""
    current_grant_id: str = ""
    current_review_id: str = ""
    current_listing_id: str = ""
    current_memory_id: str = ""
    current_preference_id: str = ""
    verbose: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


def _print_header(text: str) -> None:
    """Print a section header."""
    print(f"\n{Color.BOLD}{Color.CYAN}{'=' * 60}{Color.RESET}")
    print(f"{Color.BOLD}{Color.CYAN}  {text}{Color.RESET}")
    print(f"{Color.BOLD}{Color.CYAN}{'=' * 60}{Color.RESET}")


def _print_subheader(text: str) -> None:
    """Print a sub-section header."""
    print(f"\n{Color.BOLD}{Color.YELLOW}--- {text} ---{Color.RESET}")


def _print_success(text: str) -> None:
    """Print a success message."""
    print(f"{Color.GREEN}[OK] {text}{Color.RESET}")


def _print_error(text: str) -> None:
    """Print an error message."""
    print(f"{Color.RED}[ERROR] {text}{Color.RESET}")


def _print_warning(text: str) -> None:
    """Print a warning message."""
    print(f"{Color.YELLOW}[WARN] {text}{Color.RESET}")


def _print_info(text: str) -> None:
    """Print an info message."""
    print(f"{Color.BLUE}[INFO] {text}{Color.RESET}")


def _print_key_value(key: str, value: Any, indent: int = 0) -> None:
    """Print a key-value pair with optional indentation."""
    prefix = "  " * indent
    print(f"{prefix}{Color.BOLD}{key}:{Color.RESET} {value}")


def _print_json(data: Any) -> None:
    """Print data as formatted JSON."""
    print(json.dumps(data, indent=2, sort_keys=True, default=str))


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Print a simple table with headers and rows."""
    if not rows:
        print("  (empty)")
        return

    # Calculate column widths
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(col_widths):
                col_widths[i] = max(col_widths[i], len(cell))

    # Print header
    header_line = "  "
    for i, h in enumerate(headers):
        header_line += h.ljust(col_widths[i] + 2)
    print(f"{Color.BOLD}{header_line}{Color.RESET}")
    print(f"  {'-' * (sum(col_widths) + 2 * len(col_widths))}")

    # Print rows
    for row in rows:
        line = "  "
        for i, cell in enumerate(row):
            if i < len(col_widths):
                line += cell.ljust(col_widths[i] + 2)
        print(line)


def _confirm(prompt: str) -> bool:
    """Ask for confirmation and return True if confirmed."""
    response = input(f"{Color.YELLOW}{prompt} (y/N): {Color.RESET}").strip().lower()
    return response in ("y", "yes")


def _read_input(prompt: str, default: str = "") -> str:
    """Read input with an optional default value."""
    if default:
        result = input(f"{Color.CYAN}{prompt} [{default}]: {Color.RESET}").strip()
        return result if result else default
    return input(f"{Color.CYAN}{prompt}: {Color.RESET}").strip()


def _read_int(prompt: str, default: int = 0) -> int:
    """Read an integer input with an optional default."""
    result = _read_input(prompt, str(default) if default else "")
    try:
        return int(result) if result else default
    except ValueError:
        _print_error(f"Invalid integer: {result}")
        return default


def _read_float(prompt: str, default: float = 0.0) -> float:
    """Read a float input with an optional default."""
    result = _read_input(prompt, str(default) if default else "")
    try:
        return float(result) if result else default
    except ValueError:
        _print_error(f"Invalid number: {result}")
        return default


def _read_choice(prompt: str, choices: list[str], default: str = "") -> str:
    """Read a choice from a list of options."""
    print(f"{Color.CYAN}{prompt}{Color.RESET}")
    for i, choice in enumerate(choices, 1):
        print(f"  {i}. {choice}")
    if default:
        print(f"  (default: {default})")
    result = input(f"{Color.CYAN}Enter number or value: {Color.RESET}").strip()
    if not result and default:
        return default
    try:
        idx = int(result) - 1
        if 0 <= idx < len(choices):
            return choices[idx]
    except ValueError:
        pass
    if result in choices:
        return result
    _print_error(f"Invalid choice: {result}")
    return default


# ---------------------------------------------------------------------------
# Command Surface UI
# ---------------------------------------------------------------------------


class CommandSurfaceUI:
    """
    Minimal local UI over AI-native APIs for dogfooding.

    Provides a terminal-based command interface for inspecting and controlling
    the AI-native substrate. All state transitions are explicit and recorded.
    """

    def __init__(
        self,
        model: CommandModel,
        approval_queue: ApprovalQueue,
        authority_dashboard: Callable[[], AuthorityDashboard],
        emergency_stop: EmergencyStop,
        human_preferences: HumanPreferenceStore,
        market_dashboard: MarketDashboard,
        memory_review: MemoryReview,
        proof_risk_review_store: ProofRiskReviewStore,
        resource_dashboard: ResourceDashboard,
    ) -> None:
        self._model = model
        self._approval_queue = approval_queue
        self._authority_dashboard_fn = authority_dashboard
        self._emergency_stop = emergency_stop
        self._human_preferences = human_preferences
        self._market_dashboard = market_dashboard
        self._memory_review = memory_review
        self._proof_risk_review_store = proof_risk_review_store
        self._resource_dashboard = resource_dashboard

        self._session = UISession(
            session_id=_generate_id(),
            started_at=_now_timestamp(),
        )

        # Command registry: name -> (handler, help_text)
        self._commands: dict[str, tuple[Callable[[list[str]], None], str]] = {
            # Help
            "help": (self._cmd_help, "Show this help message"),
            "exit": (self._cmd_exit, "Exit the command surface UI"),
            "quit": (self._cmd_exit, "Exit the command surface UI"),

            # Session
            "session": (self._cmd_session, "Show current session info"),

            # Missions
            "mission_create": (self._cmd_mission_create, "Create a new mission"),
            "mission_list": (self._cmd_mission_list, "List missions"),
            "mission_get": (self._cmd_mission_get, "Get mission details"),
            "mission_transition": (self._cmd_mission_transition, "Transition mission status"),
            "mission_add_intent": (self._cmd_mission_add_intent, "Add intent to mission"),

            # Intents
            "intent_create": (self._cmd_intent_create, "Create an intent cell"),
            "intent_get": (self._cmd_intent_get, "Get intent cell details"),
            "intent_register": (self._cmd_intent_register, "Register intent in scheduler"),
            "intent_start": (self._cmd_intent_start, "Start an intent"),
            "intent_complete": (self._cmd_intent_complete, "Complete an intent"),
            "intent_fail": (self._cmd_intent_fail, "Fail an intent"),
            "intent_events": (self._cmd_intent_events, "Show intent events"),

            # Authority
            "grant_issue": (self._cmd_grant_issue, "Issue a new capability grant"),
            "grant_revoke": (self._cmd_grant_revoke, "Revoke a capability grant"),
            "grant_check": (self._cmd_grant_check, "Check authority for an action"),
            "grant_list": (self._cmd_grant_list, "List grants for an intent"),
            "dashboard_authority": (self._cmd_dashboard_authority, "Show authority dashboard"),

            # Proofs
            "proof_create": (self._cmd_proof_create, "Create a new proof"),
            "proof_verify": (self._cmd_proof_verify, "Verify a proof"),
            "proof_add_evidence": (self._cmd_proof_add_evidence, "Add evidence to a proof"),

            # Risk Reviews
            "review_create": (self._cmd_review_create, "Create a proof risk review"),
            "review_start": (self._cmd_review_start, "Start review (PENDING -> IN_REVIEW)"),
            "review_approve": (self._cmd_review_approve, "Approve a review"),
            "review_reject": (self._cmd_review_reject, "Reject a review"),
            "review_rollback": (self._cmd_review_rollback, "Rollback a review"),
            "review_get": (self._cmd_review_get, "Get review details"),
            "review_list": (self._cmd_review_list, "List reviews"),
            "review_can_commit": (self._cmd_review_can_commit, "Check if review allows commit"),

            # Resources
            "budget_set": (self._cmd_budget_set, "Set a resource budget"),
            "budget_get": (self._cmd_budget_get, "Get resource budget"),
            "resource_allocate": (self._cmd_resource_allocate, "Allocate a resource"),
            "resource_usage": (self._cmd_resource_usage, "Show resource usage"),
            "resource_check": (self._cmd_resource_check, "Check resource availability"),
            "dashboard_resource": (self._cmd_dashboard_resource, "Show resource dashboard"),

            # Market
            "listing_create": (self._cmd_listing_create, "Create a market listing"),
            "listing_list": (self._cmd_listing_list, "List market listings"),
            "listing_get": (self._cmd_listing_get, "Get listing details"),
            "bid_place": (self._cmd_bid_place, "Place a bid on a listing"),
            "bid_accept": (self._cmd_bid_accept, "Accept a bid"),
            "bid_reject": (self._cmd_bid_reject, "Reject a bid"),
            "dashboard_market": (self._cmd_dashboard_market, "Show market dashboard"),

            # Memory
            "memory_write": (self._cmd_memory_write, "Write a memory entry"),
            "memory_get": (self._cmd_memory_get, "Get memory entry"),
            "memory_list": (self._cmd_memory_list, "List memory entries"),
            "memory_approve": (self._cmd_memory_approve, "Approve a memory entry"),
            "memory_reject": (self._cmd_memory_reject, "Reject a memory entry"),
            "memory_flag": (self._cmd_memory_flag, "Flag a memory entry"),
            "memory_delete": (self._cmd_memory_delete, "Delete a memory entry"),
            "memory_summary": (self._cmd_memory_summary, "Show memory review summary"),

            # Emergency Stop
            "stop_activate": (self._cmd_stop_activate, "Activate an emergency stop"),
            "stop_release": (self._cmd_stop_release, "Release an emergency stop"),
            "stop_check": (self._cmd_stop_check, "Check if an agent/intent is stopped"),
            "stop_list": (self._cmd_stop_list, "List emergency stops"),
            "stop_events": (self._cmd_stop_events, "Show stop events"),

            # Human Preferences
            "pref_create": (self._cmd_pref_create, "Create a human preference"),
            "pref_get": (self._cmd_pref_get, "Get preference details"),
            "pref_list": (self._cmd_pref_list, "List preferences"),
            "pref_activate": (self._cmd_pref_activate, "Activate a preference"),
            "pref_review": (self._cmd_pref_review, "Add a review to a preference"),
            "pref_evaluate": (self._cmd_pref_evaluate, "Evaluate preferences against context"),
            "pref_stats": (self._cmd_pref_stats, "Show preference statistics"),

            # Approval Queue
            "approval_submit": (self._cmd_approval_submit, "Submit an approval request"),
            "approval_list": (self._cmd_approval_list, "List approval requests"),
            "approval_approve": (self._cmd_approval_approve, "Approve a request"),
            "approval_deny": (self._cmd_approval_deny, "Deny a request"),
            "approval_get": (self._cmd_approval_get, "Get approval request details"),
            "approval_stats": (self._cmd_approval_stats, "Show approval queue stats"),

            # Schema
            "schema_kinds": (self._cmd_schema_kinds, "List known schema kinds"),
            "schema_validate": (self._cmd_schema_validate, "Validate data against a schema"),
            "object_ref": (self._cmd_object_ref, "Create or parse an object reference"),

            # Envelope
            "envelope_create": (self._cmd_envelope_create, "Create a protocol envelope"),
            "envelope_sign": (self._cmd_envelope_sign, "Sign a protocol envelope"),
            "envelope_verify": (self._cmd_envelope_verify, "Verify a protocol envelope signature"),

            # Cost
            "cost_compute": (self._cmd_cost_compute, "Estimate compute cost"),
            "cost_model": (self._cmd_cost_model, "Estimate model cost"),
            "cost_risk": (self._cmd_cost_risk, "Estimate risk"),

            # Reputation
            "reputation_get": (self._cmd_reputation_get, "Get reputation score"),
            "reputation_record": (self._cmd_reputation_record, "Record a reputation event"),

            # Security
            "security_audit": (self._cmd_security_audit, "Run a security audit"),

            # Policy
            "policy_add": (self._cmd_policy_add, "Add a policy rule"),
            "policy_evaluate": (self._cmd_policy_evaluate, "Evaluate a policy action"),

            # Commit
            "commit_propose": (self._cmd_commit_propose, "Propose a commit"),
            "commit_evaluate": (self._cmd_commit_evaluate, "Evaluate a commit proposal"),
        }

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Run the command surface UI main loop."""
        _print_header(f"Command Surface UI v{UI_VERSION}")
        _print_info(f"Session: {self._session.session_id}")
        _print_info(f"Started: {datetime.fromtimestamp(self._session.started_at, tz=timezone.utc).isoformat()}")
        print()
        _print_info("Type 'help' for available commands, 'exit' to quit.")
        print()

        while True:
            try:
                line = input(f"{Color.BOLD}{Color.GREEN}cmd> {Color.RESET}").strip()
                if not line:
                    continue

                parts = line.split()
                command = parts[0].lower()
                args = parts[1:]

                self._session.command_count += 1
                self._session.last_command = command

                if command in self._commands:
                    handler, _ = self._commands[command]
                    handler(args)
                else:
                    _print_error(f"Unknown command: {command}")
                    _print_info("Type 'help' for available commands.")

            except KeyboardInterrupt:
                print()
                _print_info("Use 'exit' or 'quit' to exit.")
            except EOFError:
                print()
                break
            except Exception as e:
                _print_error(f"Unexpected error: {e}")
                if self._session.verbose:
                    import traceback
                    traceback.print_exc()

        _print_info("Goodbye!")

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------

    def _cmd_help(self, args: list[str]) -> None:
        """Show help message."""
        _print_header("Available Commands")
        print()
        print(f"{Color.BOLD}Usage:{Color.RESET} cmd> <command> [args...]")
        print()

        # Group commands by category
        categories: dict[str, list[tuple[str, str]]] = {
            "General": [],
            "Session": [],
            "Missions": [],
            "Intents": [],
            "Authority": [],
            "Proofs & Reviews": [],
            "Resources": [],
            "Market": [],
            "Memory": [],
            "Emergency Stop": [],
            "Human Preferences": [],
            "Approval Queue": [],
            "Schema & Objects": [],
            "Envelopes": [],
            "Cost": [],
            "Reputation": [],
            "Security": [],
            "Policy": [],
            "Commit": [],
        }

        for cmd, (_, help_text) in sorted(self._commands.items()):
            if cmd in ("help", "exit", "quit"):
                categories["General"].append((cmd, help_text))
            elif cmd == "session":
                categories["Session"].append((cmd, help_text))
            elif cmd.startswith("mission_"):
                categories["Missions"].append((cmd, help_text))
            elif cmd.startswith("intent_"):
                categories["Intents"].append((cmd, help_text))
            elif cmd.startswith("grant_") or cmd.startswith("dashboard_authority"):
                categories["Authority"].append((cmd, help_text))
            elif cmd.startswith("proof_") or cmd.startswith("review_"):
                categories["Proofs & Reviews"].append((cmd, help_text))
            elif cmd.startswith("budget_") or cmd.startswith("resource_") or cmd.startswith("dashboard_resource"):
                categories["Resources"].append((cmd, help_text))
            elif cmd.startswith("listing_") or cmd.startswith("bid_") or cmd.startswith("dashboard_market"):
                categories["Market"].append((cmd, help_text))
            elif cmd.startswith("memory_"):
                categories["Memory"].append((cmd, help_text))
            elif cmd.startswith("stop_"):
                categories["Emergency Stop"].append((cmd, help_text))
            elif cmd.startswith("pref_"):
                categories["Human Preferences"].append((cmd, help_text))
            elif cmd.startswith("approval_"):
                categories["Approval Queue"].append((cmd, help_text))
            elif cmd.startswith("schema_") or cmd == "object_ref":
                categories["Schema & Objects"].append((cmd, help_text))
            elif cmd.startswith("envelope_"):
                categories["Envelopes"].append((cmd, help_text))
            elif cmd.startswith("cost_"):
                categories["Cost"].append((cmd, help_text))
            elif cmd.startswith("reputation_"):
                categories["Reputation"].append((cmd, help_text))
            elif cmd == "security_audit":
                categories["Security"].append((cmd, help_text))
            elif cmd.startswith("policy_"):
                categories["Policy"].append((cmd, help_text))
            elif cmd.startswith("commit_"):
                categories["Commit"].append((cmd, help_text))

        for category, cmds in categories.items():
            if cmds:
                _print_subheader(category)
                for cmd, help_text in cmds:
                    print(f"  {Color.BOLD}{cmd:<25}{Color.RESET} {help_text}")
                print()

    def _cmd_exit(self, args: list[str]) -> None:
        """Exit the command surface UI."""
        _print_info("Exiting...")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Session
    # ------------------------------------------------------------------

    def _cmd_session(self, args: list[str]) -> None:
        """Show current session info."""
        _print_header("Session Info")
        _print_key_value("Session ID", self._session.session_id)
        _print_key_value("Started at", datetime.fromtimestamp(self._session.started_at, tz=timezone.utc).isoformat())
        _print_key_value("Command count", self._session.command_count)
        _print_key_value("Last command", self._session.last_command)
        _print_key_value("Verbose mode", self._session.verbose)
        if self._session.current_mission_id:
            _print_key_value("Current mission", self._session.current_mission_id)
        if self._session.current_intent_id:
            _print_key_value("Current intent", self._session.current_intent_id)
        if self._session.current_grant_id:
            _print_key_value("Current grant", self._session.current_grant_id)
        if self._session.current_review_id:
            _print_key_value("Current review", self._session.current_review_id)
        if self._session.current_listing_id:
            _print_key_value("Current listing", self._session.current_listing_id)
        if self._session.current_memory_id:
            _print_key_value("Current memory", self._session.current_memory_id)
        if self._session.current_preference_id:
            _print_key_value("Current preference", self._session.current_preference_id)

    # ------------------------------------------------------------------
    # Missions
    # ------------------------------------------------------------------

    def _cmd_mission_create(self, args: list[str]) -> None:
        """Create a new mission."""
        _print_header("Create Mission")
        name = _read_input("Mission name")
        if not name:
            _print_error("Mission name is required")
            return
        description = _read_input("Description")
        owner = _read_input("Owner")
        if not owner:
            _print_error("Owner is required")
            return

        mission = self._model.create_mission(
            name=name,
            description=description,
            owner=owner,
        )
        self._session.current_mission_id = mission.mission_id
        _print_success(f"Mission created: {mission.mission_id}")
        _print_key_value("Name", mission.name)
        _print_key_value("Owner", mission.owner)
        _print_key_value("Status", mission.status.value)

    def _cmd_mission_list(self, args: list[str]) -> None:
        """List missions."""
        _print_header("Missions")
        status_filter = _read_input("Filter by status (optional)", "")
        owner_filter = _read_input("Filter by owner (optional)", "")

        status = None
        if status_filter:
            try:
                status = MissionStatus(status_filter)
            except ValueError:
                _print_error(f"Invalid status: {status_filter}")
                return

        missions = self._model.list_missions(status=status, owner=owner_filter or None)
        if not missions:
            _print_info("No missions found.")
            return

        headers = ["ID", "Name", "Owner", "Status", "Intents"]
        rows = []
        for m in missions:
            rows.append([
                m.mission_id[:12] + "...",
                m.name[:20],
                m.owner[:15],
                m.status.value,
                str(len(m.intents)),
            ])
        _print_table(headers, rows)

    def _cmd_mission_get(self, args: list[str]) -> None:
        """Get mission details."""
        mission_id = _read_input("Mission ID", self._session.current_mission_id)
        if not mission_id:
            _print_error("Mission ID is required")
            return

        try:
            mission = self._model.get_mission(mission_id)
            self._session.current_mission_id = mission_id
            _print_header(f"Mission: {mission.name}")
            _print_key_value("ID", mission.mission_id)
            _print_key_value("Name", mission.name)
            _print_key_value("Description", mission.description)
            _print_key_value("Owner", mission.owner)
            _print_key_value("Status", mission.status.value)
            _print_key_value("Created", mission.created_at)
            _print_key_value("Updated", mission.updated_at)
            if mission.intents:
                _print_subheader("Intents")
                for intent_id in mission.intents:
                    print(f"  - {intent_id}")
            if mission.metadata:
                _print_subheader("Metadata")
                _print_json(mission.metadata)
        except MissionNotFoundError as e:
            _print_error(str(e))

    def _cmd_mission_transition(self, args: list[str]) -> None:
        """Transition mission status."""
        mission_id = _read_input("Mission ID", self._session.current_mission_id)
        if not mission_id:
            _print_error("Mission ID is required")
            return

        try:
            mission = self._model.get_mission(mission_id)
        except MissionNotFoundError as e:
            _print_error(str(e))
            return

        valid_statuses = [s.value for s in MissionStatus]
        new_status = _read_choice(
            f"New status (current: {mission.status.value})",
            valid_statuses,
            mission.status.value,
        )
        if not new_status:
            return

        reason = _read_input("Reason (optional)")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        try:
            updated = self._model.transition_mission(
                mission_id=mission_id,
                new_status=MissionStatus(new_status),
                reason=reason,
                grant_id=grant_id or None,
            )
            _print_success(f"Mission '{mission_id}' transitioned to '{new_status}'")
        except (MissionNotFoundError, AuthorityDeniedError, ValueError) as e:
            _print_error(str(e))

    def _cmd_mission_add_intent(self, args: list[str]) -> None:
        """Add intent to mission."""
        mission_id = _read_input("Mission ID", self._session.current_mission_id)
        if not mission_id:
            _print_error("Mission ID is required")
            return

        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        try:
            updated = self._model.add_intent_to_mission(
                mission_id=mission_id,
                intent_id=intent_id,
                grant_id=grant_id or None,
            )
            _print_success(f"Intent '{intent_id}' added to mission '{mission_id}'")
        except (MissionNotFoundError, AuthorityDeniedError) as e:
            _print_error(str(e))

    # ------------------------------------------------------------------
    # Intents
    # ------------------------------------------------------------------

    def _cmd_intent_create(self, args: list[str]) -> None:
        """Create an intent cell."""
        _print_header("Create Intent Cell")
        owner = _read_input("Owner")
        if not owner:
            _print_error("Owner is required")
            return
        goal = _read_input("Goal")
        if not goal:
            _print_error("Goal is required")
            return
        budget = _read_float("Budget (optional)")
        metadata_str = _read_input("Metadata JSON (optional)")

        metadata = None
        if metadata_str:
            try:
                metadata = json.loads(metadata_str)
            except json.JSONDecodeError:
                _print_error("Invalid JSON metadata")
                return

        cell = self._model.create_intent_cell(
            owner=owner,
            goal=goal,
            budget=budget if budget > 0 else None,
            metadata=metadata,
        )
        self._session.current_intent_id = cell.intent_id
        _print_success(f"Intent cell created: {cell.intent_id}")
        _print_key_value("Owner", cell.owner)
        _print_key_value("Goal", cell.goal)
        _print_key_value("Status", cell.status)

    def _cmd_intent_get(self, args: list[str]) -> None:
        """Get intent cell details."""
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        cell = self._model.get_intent_cell(intent_id)
        if cell is None:
            _print_error(f"Intent cell not found: {intent_id}")
            return

        self._session.current_intent_id = intent_id
        _print_header(f"Intent Cell: {intent_id}")
        _print_key_value("Owner", cell.owner)
        _print_key_value("Goal", cell.goal)
        _print_key_value("Status", cell.status)
        _print_key_value("Budget", cell.budget)
        if cell.metadata:
            _print_subheader("Metadata")
            _print_json(cell.metadata)

    def _cmd_intent_register(self, args: list[str]) -> None:
        """Register intent in scheduler."""
        _print_header("Register Intent in Scheduler")
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        priority = _read_int("Priority (-100 to 100)", 0)
        deadline_str = _read_input("Deadline (unix timestamp, optional)")
        deps_str = _read_input("Dependencies (comma-separated intent IDs, optional)")

        deadline = None
        if deadline_str:
            try:
                deadline = float(deadline_str)
            except ValueError:
                _print_error("Invalid deadline timestamp")
                return

        dependencies = None
        if deps_str:
            dependencies = [d.strip() for d in deps_str.split(",") if d.strip()]

        try:
            entry = self._model.register_intent(
                intent_id=intent_id,
                priority=priority,
                deadline=deadline,
                dependencies=dependencies,
            )
            self._session.current_intent_id = intent_id
            _print_success(f"Intent '{intent_id}' registered in scheduler")
            _print_key_value("Priority", entry.priority)
            _print_key_value("Status", entry.status)
        except Exception as e:
            _print_error(str(e))

    def _cmd_intent_start(self, args: list[str]) -> None:
        """Start an intent."""
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        reason = _read_input("Reason (optional)")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        try:
            entry = self._model.start_intent(
                intent_id=intent_id,
                reason=reason,
                grant_id=grant_id or None,
            )
            _print_success(f"Intent '{intent_id}' started (status: {entry.status})")
        except Exception as e:
            _print_error(str(e))

    def _cmd_intent_complete(self, args: list[str]) -> None:
        """Complete an intent."""
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        reason = _read_input("Reason (optional)")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        try:
            entry = self._model.complete_intent(
                intent_id=intent_id,
                reason=reason,
                grant_id=grant_id or None,
            )
            _print_success(f"Intent '{intent_id}' completed (status: {entry.status})")
        except Exception as e:
            _print_error(str(e))

    def _cmd_intent_fail(self, args: list[str]) -> None:
        """Fail an intent."""
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        reason = _read_input("Reason (optional)")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        try:
            entry = self._model.fail_intent(
                intent_id=intent_id,
                reason=reason,
                grant_id=grant_id or None,
            )
            _print_success(f"Intent '{intent_id}' failed (status: {entry.status})")
        except Exception as e:
            _print_error(str(e))

    def _cmd_intent_events(self, args: list[str]) -> None:
        """Show intent events."""
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        events = self._model.get_scheduler_events(intent_id=intent_id)
        if not events:
            _print_info("No events found.")
            return

        _print_header(f"Events for Intent: {intent_id}")
        for event in events:
            print(f"  [{event.timestamp:.3f}] {event.from_status} -> {event.to_status}: {event.reason}")

    # ------------------------------------------------------------------
    # Authority
    # ------------------------------------------------------------------

    def _cmd_grant_issue(self, args: list[str]) -> None:
        """Issue a new capability grant."""
        _print_header("Issue Capability Grant")
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        subject = _read_input("Subject")
        if not subject:
            _print_error("Subject is required")
            return

        actions_str = _read_input("Allowed actions (comma-separated)")
        if not actions_str:
            _print_error("At least one action is required")
            return
        allowed_actions = [a.strip() for a in actions_str.split(",") if a.strip()]

        ttl = _read_int("TTL (seconds)", 3600)
        metadata_str = _read_input("Metadata JSON (optional)")

        metadata = None
        if metadata_str:
            try:
                metadata = json.loads(metadata_str)
            except json.JSONDecodeError:
                _print_error("Invalid JSON metadata")
                return

        try:
            grant = self._model.issue_grant(
                intent_id=intent_id,
                subject=subject,
                allowed_actions=allowed_actions,
                ttl_seconds=ttl,
                metadata=metadata,
            )
            self._session.current_grant_id = grant.grant_id
            _print_success(f"Grant issued: {grant.grant_id}")
            _print_key_value("Subject", grant.subject)
            _print_key_value("Actions", ", ".join(grant.allowed_actions))
            _print_key_value("Expires", grant.expires_at)
        except Exception as e:
            _print_error(str(e))

    def _cmd_grant_revoke(self, args: list[str]) -> None:
        """Revoke a capability grant."""
        grant_id = _read_input("Grant ID", self._session.current_grant_id)
        if not grant_id:
            _print_error("Grant ID is required")
            return

        reason = _read_input("Reason (optional)")

        try:
            grant = self._model.revoke_grant(grant_id, reason=reason or None)
            _print_success(f"Grant '{grant_id}' revoked")
        except Exception as e:
            _print_error(str(e))

    def _cmd_grant_check(self, args: list[str]) -> None:
        """Check authority for an action."""
        _print_header("Check Authority")
        grant_id = _read_input("Grant ID", self._session.current_grant_id)
        if not grant_id:
            _print_error("Grant ID is required")
            return

        action_kind = _read_input("Action kind (e.g., 'mission:transition')")
        if not action_kind:
            _print_error("Action kind is required")
            return

        target = _read_input("Target")
        if not target:
            _print_error("Target is required")
            return

        actor = _read_input("Actor")
        if not actor:
            _print_error("Actor is required")
            return

        result = self._model.check_authority(
            grant_id=grant_id,
            action_kind=action_kind,
            target=target,
            actor=actor,
        )
        if result.allowed:
            _print_success(f"Authority granted: {result.reason}")
        else:
            _print_error(f"Authority denied: {result.reason}")

    def _cmd_grant_list(self, args: list[str]) -> None:
        """List grants for an intent."""
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        try:
            summary = get_intent_authority(self._model._wallet, intent_id)
            _print_header(f"Grants for Intent: {intent_id}")
            _print_key_value("Active grants", summary.active_grant_count)
            _print_key_value("Total grants", summary.total_grant_count)
            if summary.grants:
                headers = ["Grant ID", "Subject", "Actions", "Status", "Expires"]
                rows = []
                for g in summary.grants:
                    actions = ", ".join(g.allowed_actions[:3])
                    if len(g.allowed_actions) > 3:
                        actions += f" (+{len(g.allowed_actions) - 3})"
                    rows.append([
                        g.grant_id[:12] + "...",
                        g.subject[:15],
                        actions[:20],
                        g.status,
                        g.expires_at[:19],
                    ])
                _print_table(headers, rows)
        except Exception as e:
            _print_error(str(e))

    def _cmd_dashboard_authority(self, args: list[str]) -> None:
        """Show authority dashboard."""
        _print_header("Authority Dashboard")
        dashboard = self._authority_dashboard_fn()
        _print_key_value("Total grants", dashboard.total_grants)
        _print_key_value("Active grants", dashboard.active_grants)
        _print_key_value("Revoked grants", dashboard.revoked_grants)
        _print_key_value("Expired grants", dashboard.expired_grants)
        _print_key_value("Total intents", dashboard.total_intents)
        print()

        if dashboard.intents:
            for intent in dashboard.intents:
                _print_subheader(f"Intent: {intent.intent_id}")
                if intent.intent_goal:
                    _print_key_value("Goal", intent.intent_goal, indent=1)
                _print_key_value("Active grants", intent.active_grant_count, indent=1)
                _print_key_value("Total grants", intent.total_grant_count, indent=1)
                if intent.grants:
                    for g in intent.grants[:5]:
                        status = g.status
                        if g.is_expired and status == "active":
                            status = "expired (time)"
                        print(f"    - {g.grant_id[:12]}... | {g.subject} | {', '.join(g.allowed_actions[:2])} | {status}")
                    if len(intent.grants) > 5:
                        print(f"    ... and {len(intent.grants) - 5} more")
                print()

    # ------------------------------------------------------------------
    # Proofs
    # ------------------------------------------------------------------

    def _cmd_proof_create(self, args: list[str]) -> None:
        """Create a new proof."""
        _print_header("Create Proof")
        claim = _read_input("Claim")
        if not claim:
            _print_error("Claim is required")
            return

        scope_kind = _read_choice("Scope kind", ["commit", "settlement", "rollback", "human_approval", "verification", "audit"], "commit")
        metadata_str = _read_input("Metadata JSON (optional)")

        metadata = None
        if metadata_str:
            try:
                metadata = json.loads(metadata_str)
            except json.JSONDecodeError:
                _print_error("Invalid JSON metadata")
                return

        proof = self._model.create_proof(
            claim=claim,
            scope_kind=scope_kind,
            metadata=metadata,
        )
        _print_success(f"Proof created: {proof.proof_id}")
        _print_key_value("Claim", proof.claim)
        _print_key_value("State", proof.state)

    def _cmd_proof_verify(self, args: list[str]) -> None:
        """Verify a proof."""
        _print_header("Verify Proof")
        proof_id = _read_input("Proof ID")
        if not proof_id:
            _print_error("Proof ID is required")
            return

        verifier_id = _read_input("Verifier ID")
        if not verifier_id:
            _print_error("Verifier ID is required")
            return

        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        # We need to get the proof object; for now, create a new one with the given ID
        # In a real implementation, we'd look up the proof from a store
        proof = self._model.create_proof(claim="Verification proof")
        # Override the proof_id
        proof.proof_id = proof_id

        try:
            verified = self._model.verify_proof(
                proof=proof,
                verifier_id=verifier_id,
                grant_id=grant_id or None,
            )
            _print_success(f"Proof verified: state={verified.state}, confidence={verified.confidence:.4f}")
        except (ProofFailedError, AuthorityDeniedError) as e:
            _print_error(str(e))

    def _cmd_proof_add_evidence(self, args: list[str]) -> None:
        """Add evidence to a proof."""
        _print_header("Add Evidence to Proof")
        proof_id = _read_input("Proof ID")
        if not proof_id:
            _print_error("Proof ID is required")
            return

        description = _read_input("Evidence description")
        if not description:
            _print_error("Description is required")
            return

        data_str = _read_input("Evidence data JSON (optional)")
        source = _read_input("Source (optional)")

        data = None
        if data_str:
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                _print_error("Invalid JSON data")
                return

        proof = self._model.create_proof(claim="Evidence proof")
        proof.proof_id = proof_id

        updated = self._model.add_evidence_to_proof(
            proof=proof,
            description=description,
            data=data,
            source=source,
        )
        _print_success(f"Evidence added to proof '{proof_id}'")
        _print_key_value("Evidence count", len(updated.evidence))

    # ------------------------------------------------------------------
    # Risk Reviews
    # ------------------------------------------------------------------

    def _cmd_review_create(self, args: list[str]) -> None:
        """Create a proof risk review."""
        _print_header("Create Proof Risk Review")
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        claim = _read_input("Claim")
        if not claim:
            _print_error("Claim is required")
            return

        metadata_str = _read_input("Metadata JSON (optional)")
        metadata = None
        if metadata_str:
            try:
                metadata = json.loads(metadata_str)
            except json.JSONDecodeError:
                _print_error("Invalid JSON metadata")
                return

        review = create_review(
            intent_id=intent_id,
            claim=claim,
            metadata=metadata,
        )
        self._proof_risk_review_store.save(review)
        self._session.current_review_id = review.review_id
        _print_success(f"Review created: {review.review_id}")
        _print_key_value("Intent", review.intent_id)
        _print_key_value("Claim", review.claim)
        _print_key_value("State", review.state)

    def _cmd_review_start(self, args: list[str]) -> None:
        """Start review (PENDING -> IN_REVIEW)."""
        review_id = _read_input("Review ID", self._session.current_review_id)
        if not review_id:
            _print_error("Review ID is required")
            return

        try:
            review = self._proof_risk_review_store.require(review_id)
            review.start_review()
            self._proof_risk_review_store.save(review)
            _print_success(f"Review '{review_id}' started (state: {review.state})")
        except Exception as e:
            _print_error(str(e))

    def _cmd_review_approve(self, args: list[str]) -> None:
        """Approve a review."""
        review_id = _read_input("Review ID", self._session.current_review_id)
        if not review_id:
            _print_error("Review ID is required")
            return

        reviewer = _read_input("Reviewer")
        notes = _read_input("Notes (optional)")

        try:
            review = self._proof_risk_review_store.require(review_id)
            review.approve(reviewer=reviewer, notes=notes)
            self._proof_risk_review_store.save(review)
            _print_success(f"Review '{review_id}' approved by {reviewer}")
        except Exception as e:
            _print_error(str(e))

    def _cmd_review_reject(self, args: list[str]) -> None:
        """Reject a review."""
        review_id = _read_input("Review ID", self._session.current_review_id)
        if not review_id:
            _print_error("Review ID is required")
            return

        reviewer = _read_input("Reviewer")
        notes = _read_input("Notes (optional)")

        try:
            review = self._proof_risk_review_store.require(review_id)
            review.reject(reviewer=reviewer, notes=notes)
            self._proof_risk_review_store.save(review)
            _print_success(f"Review '{review_id}' rejected by {reviewer}")
        except Exception as e:
            _print_error(str(e))

    def _cmd_review_rollback(self, args: list[str]) -> None:
        """Rollback a review."""
        review_id = _read_input("Review ID", self._session.current_review_id)
        if not review_id:
            _print_error("Review ID is required")
            return

        reviewer = _read_input("Reviewer")
        notes = _read_input("Notes (optional)")

        try:
            review = self._proof_risk_review_store.require(review_id)
            review.rollback(reviewer=reviewer, notes=notes)
            self._proof_risk_review_store.save(review)
            _print_success(f"Review '{review_id}' rolled back by {reviewer}")
        except Exception as e:
            _print_error(str(e))

    def _cmd_review_get(self, args: list[str]) -> None:
        """Get review details."""
        review_id = _read_input("Review ID", self._session.current_review_id)
        if not review_id:
            _print_error("Review ID is required")
            return

        try:
            review = self._proof_risk_review_store.require(review_id)
            self._session.current_review_id = review_id
            _print_header(f"Review: {review_id}")
            _print_key_value("Intent", review.intent_id)
            _print_key_value("Claim", review.claim)
            _print_key_value("State", review.state)
            _print_key_value("Reviewer", review.reviewer)
            _print_key_value("Notes", review.review_notes)
            _print_key_value("Aggregate confidence", f"{review.aggregate_confidence:.4f}")
            _print_key_value("All proofs passed", review.all_proofs_passed)
            _print_key_value("Any proof failed", review.any_proof_failed)
            _print_key_value("Avg verifier confidence", f"{review.average_verifier_confidence:.4f}")
            _print_key_value("All verifiers passed", review.all_verifiers_passed)
            if review.risk_assessment:
                _print_subheader("Risk Assessment")
                _print_key_value("Level", review.risk_assessment.get("overall_risk_level", "unknown"), indent=1)
                _print_key_value("Score", review.risk_assessment.get("overall_risk_score", 0.0), indent=1)
            if review.rollback_plan:
                _print_subheader("Rollback Plan")
                _print_key_value("Steps", len(review.rollback_plan.get("steps", [])), indent=1)
                _print_key_value("Requires human", review.rollback_plan.get("requires_human_approval", False), indent=1)
            summary = review_summary(review)
            _print_subheader("Summary")
            _print_json(summary)
        except Exception as e:
            _print_error(str(e))

    def _cmd_review_list(self, args: list[str]) -> None:
        """List reviews."""
        _print_header("Reviews")
        state_filter = _read_input("Filter by state (optional)", "")
        intent_filter = _read_input("Filter by intent ID (optional)", "")

        reviews = self._proof_risk_review_store.list(
            state=state_filter or None,
            intent_id=intent_filter or None,
        )
        if not reviews:
            _print_info("No reviews found.")
            return

        headers = ["Review ID", "Intent", "State", "Confidence", "Reviewer"]
        rows = []
        for r in reviews:
            rows.append([
                r.review_id[:12] + "...",
                r.intent_id[:15],
                r.state,
                f"{r.aggregate_confidence:.2f}",
                r.reviewer[:12] if r.reviewer else "-",
            ])
        _print_table(headers, rows)

    def _cmd_review_can_commit(self, args: list[str]) -> None:
        """Check if review allows commit."""
        review_id = _read_input("Review ID", self._session.current_review_id)
        if not review_id:
            _print_error("Review ID is required")
            return

        max_risk = _read_float("Max risk score (0.0-1.0)", 0.7)

        try:
            review = self._proof_risk_review_store.require(review_id)
            allowed, reason = can_commit(review, max_risk_score=max_risk)
            if allowed:
                _print_success(f"Can commit: {reason}")
            else:
                _print_error(f"Cannot commit: {reason}")
        except Exception as e:
            _print_error(str(e))

    # ------------------------------------------------------------------
    # Resources
    # ------------------------------------------------------------------

    def _cmd_budget_set(self, args: list[str]) -> None:
        """Set a resource budget."""
        _print_header("Set Resource Budget")
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        resource_type = _read_choice(
            "Resource type",
            ["model_calls", "cpu_time", "wall_time", "storage", "money_credits", "human_attention"],
            "model_calls",
        )
        limit = _read_float("Limit")
        if limit <= 0:
            _print_error("Limit must be positive")
            return

        unit = _read_input("Unit (e.g., 'calls', 'seconds', 'bytes')")
        description = _read_input("Description (optional)")

        try:
            budget = self._model.set_resource_budget(
                intent_id=intent_id,
                resource_type=resource_type,
                limit=limit,
                unit=unit,
                description=description,
            )
            _print_success(f"Budget set: {resource_type} = {limit} {unit}")
        except Exception as e:
            _print_error(str(e))

    def _cmd_budget_get(self, args: list[str]) -> None:
        """Get resource budget."""
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        resource_type = _read_choice(
            "Resource type",
            ["model_calls", "cpu_time", "wall_time", "storage", "money_credits", "human_attention"],
            "model_calls",
        )

        budget = self._model._resource_allocator.get_budget(intent_id, resource_type)
        if budget is None:
            _print_info(f"No budget set for {resource_type}")
            return

        _print_header(f"Budget: {resource_type}")
        _print_key_value("Limit", budget.limit)
        _print_key_value("Unit", budget.unit)
        _print_key_value("Description", budget.description)

    def _cmd_resource_allocate(self, args: list[str]) -> None:
        """Allocate a resource."""
        _print_header("Allocate Resource")
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        resource_type = _read_choice(
            "Resource type",
            ["model_calls", "cpu_time", "wall_time", "storage", "money_credits", "human_attention"],
            "model_calls",
        )
        amount = _read_float("Amount")
        if amount <= 0:
            _print_error("Amount must be positive")
            return

        unit = _read_input("Unit")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        try:
            allocation = self._model.allocate_resource(
                intent_id=intent_id,
                resource_type=resource_type,
                amount=amount,
                unit=unit,
                grant_id=grant_id or None,
            )
            _print_success(f"Allocated {amount} {unit} of {resource_type}")
            _print_key_value("Allocation ID", allocation.allocation_id)
            _print_key_value("Status", allocation.status)
        except (ResourceExhaustedError, AuthorityDeniedError) as e:
            _print_error(str(e))

    def _cmd_resource_usage(self, args: list[str]) -> None:
        """Show resource usage."""
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        resource_type = _read_choice(
            "Resource type",
            ["model_calls", "cpu_time", "wall_time", "storage", "money_credits", "human_attention", "all"],
            "all",
        )

        if resource_type == "all":
            usage_dict = self._model._resource_allocator.get_all_usage(intent_id)
            _print_header(f"Resource Usage for Intent: {intent_id}")
            headers = ["Type", "Used", "Budget", "Remaining", "Ratio", "Allocations"]
            rows = []
            for rt, usage in usage_dict.items():
                ratio = f"{usage.total_used / usage.budget_limit:.1%}" if usage.budget_limit > 0 else "N/A"
                rows.append([
                    rt,
                    f"{usage.total_used:.2f}",
                    f"{usage.budget_limit:.2f}",
                    f"{usage.remaining:.2f}",
                    ratio,
                    str(usage.allocation_count),
                ])
            _print_table(headers, rows)
        else:
            usage = self._model.get_resource_usage(intent_id, resource_type)
            _print_header(f"Resource Usage: {resource_type}")
            _print_key_value("Total used", f"{usage.total_used:.4f} {usage.unit}")
            _print_key_value("Budget limit", f"{usage.budget_limit:.4f} {usage.unit}")
            _print_key_value("Remaining", f"{usage.remaining:.4f} {usage.unit}")
            _print_key_value("Allocation count", usage.allocation_count)

    def _cmd_resource_check(self, args: list[str]) -> None:
        """Check resource availability."""
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        resource_type = _read_choice(
            "Resource type",
            ["model_calls", "cpu_time", "wall_time", "storage", "money_credits", "human_attention"],
            "model_calls",
        )
        required = _read_float("Required amount")
        if required <= 0:
            _print_error("Required amount must be positive")
            return

        check = self._model.check_resource_availability(intent_id, resource_type, required)
        if check.available:
            _print_success(f"Resource available: {check.reason}")
        else:
            _print_error(f"Resource unavailable: {check.reason}")

    def _cmd_dashboard_resource(self, args: list[str]) -> None:
        """Show resource dashboard."""
        _print_header("Resource Dashboard")
        intent_ids_str = _read_input("Intent IDs (comma-separated)", self._session.current_intent_id)
        if not intent_ids_str:
            _print_error("At least one intent ID is required")
            return

        intent_ids = [i.strip() for i in intent_ids_str.split(",") if i.strip()]

        summary = self._resource_dashboard.summary(intent_ids)
        _print_key_value("Total spend", f"{summary['total_spend']:.4f}")
        _print_key_value("Total budget", f"{summary['total_budget']:.4f}")
        _print_key_value("Bottleneck count", summary['bottleneck_count'])
        _print_key_value("Projected cost", f"{summary['projected_cost']:.4f}")
        print()

        if summary['resource_summaries']:
            _print_subheader("Per-Resource Summary")
            headers = ["Type", "Spent", "Budget", "Remaining", "Ratio"]
            rows = []
            for rt, data in summary['resource_summaries'].items():
                ratio = f"{data['usage_ratio']:.1%}" if data['budget_limit'] > 0 else "N/A"
                rows.append([
                    rt,
                    f"{data['total_spent']:.2f}",
                    f"{data['budget_limit']:.2f}",
                    f"{data['budget_remaining']:.2f}",
                    ratio,
                ])
            _print_table(headers, rows)

        # Show bottlenecks
        bottlenecks = self._resource_dashboard.detect_bottlenecks(intent_ids)
        if bottlenecks:
            _print_subheader("Bottlenecks")
            for b in bottlenecks:
                _print_warning(f"{b.resource_type}: {b.message}")

        # Show projections
        projections = self._resource_dashboard.project_costs(intent_ids)
        if projections:
            _print_subheader("Cost Projections")
            for p in projections:
                if p.current_burn_rate > 0:
                    exhaustion = f" (~{p.projected_exhaustion_hours:.1f}h until exhaustion)" if p.projected_exhaustion_hours else ""
                    print(f"  {p.resource_type}: {p.projected_cost:.2f} {p.unit} projected ({p.current_burn_rate:.4f}/h){exhaustion}")

    # ------------------------------------------------------------------
    # Market
    # ------------------------------------------------------------------

    def _cmd_listing_create(self, args: list[str]) -> None:
        """Create a market listing."""
        _print_header("Create Market Listing")
        seller_id = _read_input("Seller ID")
        if not seller_id:
            _print_error("Seller ID is required")
            return

        affordance_name = _read_input("Affordance name")
        if not affordance_name:
            _print_error("Affordance name is required")
            return

        description = _read_input("Description (optional)")
        price = _read_float("Price")
        if price < 0:
            _print_error("Price must be non-negative")
            return

        currency = _read_input("Currency", "FCT")
        caps_str = _read_input("Required capabilities (comma-separated, optional)")
        verifier = _read_input("Verifier ID (optional)")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        required_capabilities = None
        if caps_str:
            required_capabilities = [c.strip() for c in caps_str.split(",") if c.strip()]

        try:
            listing = self._model.create_market_listing(
                seller_id=seller_id,
                affordance_name=affordance_name,
                description=description,
                price=price,
                currency=currency,
                required_capabilities=required_capabilities,
                verifier=verifier or None,
                grant_id=grant_id or None,
            )
            self._session.current_listing_id = listing.listing_id
            _print_success(f"Listing created: {listing.listing_id}")
            _print_key_value("Affordance", listing.affordance_name)
            _print_key_value("Price", f"{listing.price} {listing.currency}")
            _print_key_value("Status", listing.status)
        except (AuthorityDeniedError, MarketError) as e:
            _print_error(str(e))

    def _cmd_listing_list(self, args: list[str]) -> None:
        """List market listings."""
        _print_header("Market Listings")
        status_filter = _read_input("Filter by status (optional)", "")
        seller_filter = _read_input("Filter by seller (optional)", "")

        listings = self._model._market.list_listings(
            status=status_filter or None,
            seller_id=seller_filter or None,
        )
        if not listings:
            _print_info("No listings found.")
            return

        headers = ["ID", "Seller", "Affordance", "Price", "Status"]
        rows = []
        for l in listings:
            rows.append([
                l.listing_id[:12] + "...",
                l.seller_id[:12],
                l.affordance_name[:15],
                f"{l.price:.2f} {l.currency}",
                l.status,
            ])
        _print_table(headers, rows)

    def _cmd_listing_get(self, args: list[str]) -> None:
        """Get listing details."""
        listing_id = _read_input("Listing ID", self._session.current_listing_id)
        if not listing_id:
            _print_error("Listing ID is required")
            return

        listing = self._model._market.get_listing(listing_id)
        if listing is None:
            _print_error(f"Listing not found: {listing_id}")
            return

        self._session.current_listing_id = listing_id
        _print_header(f"Listing: {listing_id}")
        _print_key_value("Seller", listing.seller_id)
        _print_key_value("Affordance", listing.affordance_name)
        _print_key_value("Description", listing.description)
        _print_key_value("Price", f"{listing.price} {listing.currency}")
        _print_key_value("Status", listing.status)
        _print_key_value("Verifier", listing.verifier)
        if listing.required_capabilities:
            _print_key_value("Required capabilities", ", ".join(listing.required_capabilities))
        if listing.metadata:
            _print_subheader("Metadata")
            _print_json(listing.metadata)

    def _cmd_bid_place(self, args: list[str]) -> None:
        """Place a bid on a listing."""
        _print_header("Place Bid")
        listing_id = _read_input("Listing ID", self._session.current_listing_id)
        if not listing_id:
            _print_error("Listing ID is required")
            return

        buyer_id = _read_input("Buyer ID")
        if not buyer_id:
            _print_error("Buyer ID is required")
            return

        price = _read_float("Bid price (optional)")
        currency = _read_input("Currency (optional)")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        try:
            bid = self._model.place_market_bid(
                listing_id=listing_id,
                buyer_id=buyer_id,
                price=price if price > 0 else None,
                currency=currency or None,
                grant_id=grant_id or None,
            )
            _print_success(f"Bid placed: {bid.bid_id}")
            _print_key_value("Price", f"{bid.price} {bid.currency}")
            _print_key_value("Status", bid.status)
        except (MarketError, AuthorityDeniedError) as e:
            _print_error(str(e))

    def _cmd_bid_accept(self, args: list[str]) -> None:
        """Accept a bid."""
        bid_id = _read_input("Bid ID")
        if not bid_id:
            _print_error("Bid ID is required")
            return

        try:
            bid = self._model._market.accept_bid(bid_id)
            _print_success(f"Bid '{bid_id}' accepted")
        except Exception as e:
            _print_error(str(e))

    def _cmd_bid_reject(self, args: list[str]) -> None:
        """Reject a bid."""
        bid_id = _read_input("Bid ID")
        if not bid_id:
            _print_error("Bid ID is required")
            return

        reason = _read_input("Reason (optional)")

        try:
            bid = self._model._market.reject_bid(bid_id, reason=reason)
            _print_success(f"Bid '{bid_id}' rejected")
        except Exception as e:
            _print_error(str(e))

    def _cmd_dashboard_market(self, args: list[str]) -> None:
        """Show market dashboard."""
        _print_header("Market Dashboard")
        snapshot = self._market_dashboard.snapshot()
        _print_key_value("Total listings", snapshot.summary["total_listings"])
        _print_key_value("Active listings", snapshot.summary["active_listings"])
        _print_key_value("Total contracts", snapshot.summary["total_contracts"])
        _print_key_value("Active contracts", snapshot.summary["active_contracts"])
        _print_key_value("Total disputes", snapshot.summary["total_disputes"])
        _print_key_value("Unresolved disputes", snapshot.summary["unresolved_disputes"])
        _print_key_value("Agents tracked", snapshot.summary["agents_tracked"])
        print()

        if snapshot.listings:
            _print_subheader("Recent Listings")
            for l in snapshot.listings[:5]:
                print(f"  {l['listing_id'][:12]}... | {l['seller_id']} | {l['affordance_name']} | {l['price']} {l['currency']} | {l['status']}")

        if snapshot.reputation_scores:
            _print_subheader("Reputation Scores")
            for agent_id, score in sorted(snapshot.reputation_scores.items(), key=lambda x: -x[1])[:5]:
                print(f"  {agent_id}: {score:.2f}")

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def _cmd_memory_write(self, args: list[str]) -> None:
        """Write a memory entry."""
        _print_header("Write Memory Entry")
        content_str = _read_input("Content JSON")
        if not content_str:
            _print_error("Content is required")
            return

        try:
            content = json.loads(content_str)
        except json.JSONDecodeError:
            _print_error("Invalid JSON content")
            return

        source = _read_input("Source")
        if not source:
            _print_error("Source is required")
            return

        confidence = _read_float("Confidence (0.0-1.0)", 0.5)
        scope = _read_choice("Scope", ["global", "intent", "agent", "session", "user", "ephemeral"], "global")
        metadata_str = _read_input("Metadata JSON (optional)")

        metadata = None
        if metadata_str:
            try:
                metadata = json.loads(metadata_str)
            except json.JSONDecodeError:
                _print_error("Invalid JSON metadata")
                return

        try:
            write = self._memory_review.write(
                content=content,
                source=source,
                confidence=confidence,
                scope=scope,
                metadata=metadata,
            )
            self._session.current_memory_id = write.memory_id
            _print_success(f"Memory written: {write.memory_id}")
            _print_key_value("Source", write.source)
            _print_key_value("Confidence", write.confidence)
            _print_key_value("Scope", write.scope)
            _print_key_value("Status", write.status)
        except Exception as e:
            _print_error(str(e))

    def _cmd_memory_get(self, args: list[str]) -> None:
        """Get memory entry."""
        memory_id = _read_input("Memory ID", self._session.current_memory_id)
        if not memory_id:
            _print_error("Memory ID is required")
            return

        write = self._memory_review.get(memory_id)
        if write is None:
            _print_error(f"Memory not found: {memory_id}")
            return

        self._session.current_memory_id = memory_id
        _print_header(f"Memory: {memory_id}")
        _print_key_value("Source", write.source)
        _print_key_value("Confidence", write.confidence)
        _print_key_value("Scope", write.scope)
        _print_key_value("Status", write.status)
        _print_subheader("Content")
        _print_json(write.content)
        if write.metadata:
            _print_subheader("Metadata")
            _print_json(write.metadata)

    def _cmd_memory_list(self, args: list[str]) -> None:
        """List memory entries."""
        _print_header("Memory Entries")
        scope_filter = _read_input("Filter by scope (optional)", "")
        source_filter = _read_input("Filter by source (optional)", "")
        status_filter = _read_input("Filter by status (optional)", "")

        entries = self._memory_review.list(
            scope=scope_filter or None,
            source=source_filter or None,
            status=status_filter or None,
        )
        if not entries:
            _print_info("No memory entries found.")
            return

        headers = ["ID", "Source", "Scope", "Confidence", "Status"]
        rows = []
        for e in entries:
            rows.append([
                e.memory_id[:12] + "...",
                e.source[:12],
                e.scope,
                f"{e.confidence:.2f}",
                e.status,
            ])
        _print_table(headers, rows)

    def _cmd_memory_approve(self, args: list[str]) -> None:
        """Approve a memory entry."""
        memory_id = _read_input("Memory ID", self._session.current_memory_id)
        if not memory_id:
            _print_error("Memory ID is required")
            return

        reason = _read_input("Reason (optional)")
        actor_id = _read_input("Actor ID (optional)")

        try:
            write = self._memory_review.approve(
                memory_id=memory_id,
                reason=reason,
                actor_id=actor_id,
            )
            _print_success(f"Memory '{memory_id}' approved")
        except Exception as e:
            _print_error(str(e))

    def _cmd_memory_reject(self, args: list[str]) -> None:
        """Reject a memory entry."""
        memory_id = _read_input("Memory ID", self._session.current_memory_id)
        if not memory_id:
            _print_error("Memory ID is required")
            return

        reason = _read_input("Reason (optional)")
        actor_id = _read_input("Actor ID (optional)")

        try:
            write = self._memory_review.reject(
                memory_id=memory_id,
                reason=reason,
                actor_id=actor_id,
            )
            _print_success(f"Memory '{memory_id}' rejected")
        except Exception as e:
            _print_error(str(e))

    def _cmd_memory_flag(self, args: list[str]) -> None:
        """Flag a memory entry."""
        memory_id = _read_input("Memory ID", self._session.current_memory_id)
        if not memory_id:
            _print_error("Memory ID is required")
            return

        reason = _read_input("Reason (optional)")
        actor_id = _read_input("Actor ID (optional)")

        try:
            write = self._memory_review.flag(
                memory_id=memory_id,
                reason=reason,
                actor_id=actor_id,
            )
            _print_success(f"Memory '{memory_id}' flagged")
        except Exception as e:
            _print_error(str(e))

    def _cmd_memory_delete(self, args: list[str]) -> None:
        """Delete a memory entry."""
        memory_id = _read_input("Memory ID", self._session.current_memory_id)
        if not memory_id:
            _print_error("Memory ID is required")
            return

        if not _confirm("Are you sure you want to delete this memory entry?"):
            _print_info("Delete cancelled.")
            return

        reason = _read_input("Reason (optional)")
        actor_id = _read_input("Actor ID (optional)")

        try:
            write = self._memory_review.delete(
                memory_id=memory_id,
                reason=reason,
                actor_id=actor_id,
            )
            _print_success(f"Memory '{memory_id}' deleted")
        except Exception as e:
            _print_error(str(e))

    def _cmd_memory_summary(self, args: list[str]) -> None:
        """Show memory review summary."""
        _print_header("Memory Review Summary")
        summary = self._memory_review.summary()
        _print_key_value("Total memories", summary["total_memories"])
        _print_key_value("Total events", summary["total_events"])
        print()
        _print_subheader("By Status")
        for status, count in sorted(summary["by_status"].items()):
            print(f"  {status}: {count}")
        print()
        _print_subheader("By Scope")
        for scope, count in sorted(summary["by_scope"].items()):
            print(f"  {scope}: {count}")
        print()
        _print_subheader("By Source")
        for source, count in sorted(summary["by_source"].items()):
            print(f"  {source}: {count}")

    # ------------------------------------------------------------------
    # Emergency Stop
    # ------------------------------------------------------------------

    def _cmd_stop_activate(self, args: list[str]) -> None:
        """Activate an emergency stop."""
        _print_header("Activate Emergency Stop")
        scope = _read_choice(
            "Scope",
            ["global", "agent", "intent", "capability"],
            "global",
        )
        target_id = ""
        if scope != "global":
            target_id = _read_input(f"Target {scope} ID")
            if not target_id:
                _print_error(f"Target {scope} ID is required")
                return

        reason = _read_input("Reason")
        if not reason:
            _print_error("Reason is required")
            return

        ttl = _read_float("TTL (seconds, optional)")

        try:
            record = self._emergency_stop.activate(
                scope=scope,
                target_id=target_id,
                reason=reason,
                ttl_seconds=ttl if ttl > 0 else None,
            )
            _print_success(f"Emergency stop activated: {record.stop_id}")
            _print_key_value("Scope", record.scope)
            _print_key_value("Target", record.target_id or "(global)")
            _print_key_value("Status", record.status)
        except Exception as e:
            _print_error(str(e))

    def _cmd_stop_release(self, args: list[str]) -> None:
        """Release an emergency stop."""
        stop_id = _read_input("Stop ID")
        if not stop_id:
            _print_error("Stop ID is required")
            return

        reason = _read_input("Reason (optional)")

        try:
            record = self._emergency_stop.release(stop_id, reason=reason)
            _print_success(f"Emergency stop '{stop_id}' released")
        except Exception as e:
            _print_error(str(e))

    def _cmd_stop_check(self, args: list[str]) -> None:
        """Check if an agent/intent is stopped."""
        _print_header("Check Emergency Stop Status")
        agent_id = _read_input("Agent ID")
        intent_id = _read_input("Intent ID")
        capability_id = _read_input("Capability ID")

        try:
            stopped, record = self._emergency_stop.is_stopped(
                agent_id=agent_id,
                intent_id=intent_id,
                capability_id=capability_id,
            )
            if stopped and record:
                _print_error(f"STOPPED by: {record.scope}/{record.target_id} - {record.reason}")
            else:
                _print_success("Not stopped")
        except Exception as e:
            _print_error(str(e))

    def _cmd_stop_list(self, args: list[str]) -> None:
        """List emergency stops."""
        _print_header("Emergency Stops")
        scope_filter = _read_input("Filter by scope (optional)", "")
        status_filter = _read_input("Filter by status (optional)", "")

        records = self._emergency_stop.list(
            scope=scope_filter or None,
            status=status_filter or None,
        )
        if not records:
            _print_info("No emergency stops found.")
            return

        headers = ["Stop ID", "Scope", "Target", "Status", "Reason"]
        rows = []
        for r in records:
            rows.append([
                r.stop_id[:12] + "...",
                r.scope,
                r.target_id[:12] if r.target_id else "(global)",
                r.status,
                r.reason[:20],
            ])
        _print_table(headers, rows)

    def _cmd_stop_events(self, args: list[str]) -> None:
        """Show stop events."""
        stop_id = _read_input("Stop ID (optional)")
        events = self._emergency_stop.events(stop_id=stop_id or None)
        if not events:
            _print_info("No events found.")
            return

        _print_header("Stop Events")
        for e in events:
            print(f"  [{e.timestamp:.3f}] {e.scope}/{e.target_id}: {e.from_status} -> {e.to_status} ({e.reason})")

    # ------------------------------------------------------------------
    # Human Preferences
    # ------------------------------------------------------------------

    def _cmd_pref_create(self, args: list[str]) -> None:
        """Create a human preference."""
        _print_header("Create Human Preference")
        domain = _read_choice(
            "Domain",
            ["command", "market", "mesh", "memory", "commit", "general"],
            "general",
        )
        name = _read_input("Name")
        if not name:
            _print_error("Name is required")
            return

        policy_type = _read_choice(
            "Policy type",
            ["allow", "deny", "require_fields", "deny_fields", "max_value", "match_value"],
            "allow",
        )
        policy = {"type": policy_type}

        if policy_type in ("require_fields", "deny_fields"):
            fields_str = _read_input("Fields (comma-separated)")
            if fields_str:
                policy["fields"] = [f.strip() for f in fields_str.split(",") if f.strip()]
        elif policy_type == "max_value":
            policy["field"] = _read_input("Field name")
            policy["max"] = _read_float("Max value")
        elif policy_type == "match_value":
            policy["field"] = _read_input("Field name")
            policy["value"] = _read_input("Expected value")

        description = _read_input("Description (optional)")
        priority = _read_int("Priority (0=low, 1=normal, 2=high, 3=critical)", 1)
        created_by = _read_input("Created by (optional)")

        try:
            pref = self._human_preferences.create(
                domain=domain,
                name=name,
                policy=policy,
                description=description,
                priority=priority,
                created_by=created_by,
            )
            self._session.current_preference_id = pref.preference_id
            _print_success(f"Preference created: {pref.preference_id}")
            _print_key_value("Domain", pref.domain)
            _print_key_value("Name", pref.name)
            _print_key_value("State", pref.state)
        except Exception as e:
            _print_error(str(e))

    def _cmd_pref_get(self, args: list[str]) -> None:
        """Get preference details."""
        pref_id = _read_input("Preference ID", self._session.current_preference_id)
        if not pref_id:
            _print_error("Preference ID is required")
            return

        pref = self._human_preferences.get(pref_id)
        if pref is None:
            _print_error(f"Preference not found: {pref_id}")
            return

        self._session.current_preference_id = pref_id
        _print_header(f"Preference: {pref.name}")
        _print_key_value("ID", pref.preference_id)
        _print_key_value("Domain", pref.domain)
        _print_key_value("Description", pref.description)
        _print_key_value("State", pref.state)
        _print_key_value("Priority", pref.priority)
        _print_key_value("Version", pref.version)
        _print_key_value("Created by", pref.created_by)
        _print_subheader("Policy")
        _print_json(pref.policy)
        if pref.metadata:
            _print_subheader("Metadata")
            _print_json(pref.metadata)

        # Show reviews
        reviews = self._human_preferences.get_reviews(pref_id)
        if reviews:
            _print_subheader("Reviews")
            for r in reviews:
                print(f"  {r.reviewer_id}: {r.decision} ({r.reason})")

    def _cmd_pref_list(self, args: list[str]) -> None:
        """List preferences."""
        _print_header("Preferences")
        domain_filter = _read_input("Filter by domain (optional)", "")
        state_filter = _read_input("Filter by state (optional)", "")

        prefs = self._human_preferences.list(
            domain=domain_filter or None,
            state=state_filter or None,
        )
        if not prefs:
            _print_info("No preferences found.")
            return

        headers = ["ID", "Name", "Domain", "State", "Priority", "Version"]
        rows = []
        for p in prefs:
            rows.append([
                p.preference_id[:12] + "...",
                p.name[:15],
                p.domain,
                p.state,
                str(p.priority),
                str(p.version),
            ])
        _print_table(headers, rows)

    def _cmd_pref_activate(self, args: list[str]) -> None:
        """Activate a preference."""
        pref_id = _read_input("Preference ID", self._session.current_preference_id)
        if not pref_id:
            _print_error("Preference ID is required")
            return

        try:
            pref = self._human_preferences.activate(pref_id)
            _print_success(f"Preference '{pref_id}' activated")
        except Exception as e:
            _print_error(str(e))

    def _cmd_pref_review(self, args: list[str]) -> None:
        """Add a review to a preference."""
        pref_id = _read_input("Preference ID", self._session.current_preference_id)
        if not pref_id:
            _print_error("Preference ID is required")
            return

        reviewer_id = _read_input("Reviewer ID")
        if not reviewer_id:
            _print_error("Reviewer ID is required")
            return

        decision = _read_choice("Decision", ["approved", "denied", "changes_requested"], "approved")
        reason = _read_input("Reason (optional)")

        try:
            review = self._human_preferences.add_review(
                preference_id=pref_id,
                reviewer_id=reviewer_id,
                decision=decision,
                reason=reason,
            )
            _print_success(f"Review added: {review.review_id}")
        except Exception as e:
            _print_error(str(e))

    def _cmd_pref_evaluate(self, args: list[str]) -> None:
        """Evaluate preferences against context."""
        _print_header("Evaluate Preferences")
        domain = _read_choice(
            "Domain",
            ["command", "market", "mesh", "memory", "commit", "general"],
            "general",
        )
        context_str = _read_input("Context JSON")
        if not context_str:
            _print_error("Context is required")
            return

        try:
            context = json.loads(context_str)
        except json.JSONDecodeError:
            _print_error("Invalid JSON context")
            return

        results = self._human_preferences.evaluate(domain, context)
        if not results:
            _print_info("No active preferences for this domain.")
            return

        _print_subheader("Evaluation Results")
        for r in results:
            status = f"{Color.GREEN}ALLOW{Color.RESET}" if r.allowed else f"{Color.RED}DENY{Color.RESET}"
            print(f"  {status} | {r.preference_name} ({r.preference_id[:12]}...): {r.reason}")

    def _cmd_pref_stats(self, args: list[str]) -> None:
        """Show preference statistics."""
        _print_header("Preference Statistics")
        stats = self._human_preferences.stats()
        _print_key_value("Total preferences", stats["total"])
        print()
        _print_subheader("By State")
        for state, count in sorted(stats["by_state"].items()):
            print(f"  {state}: {count}")
        print()
        _print_subheader("By Domain")
        for domain, count in sorted(stats["by_domain"].items()):
            print(f"  {domain}: {count}")
        print()
        _print_subheader("By Priority")
        for priority, count in sorted(stats["by_priority"].items()):
            print(f"  {priority}: {count}")

    # ------------------------------------------------------------------
    # Approval Queue
    # ------------------------------------------------------------------

    def _cmd_approval_submit(self, args: list[str]) -> None:
        """Submit an approval request."""
        _print_header("Submit Approval Request")
        title = _read_input("Title")
        if not title:
            _print_error("Title is required")
            return

        description = _read_input("Description")
        requester = _read_input("Requester")
        if not requester:
            _print_error("Requester is required")
            return

        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        action_type = _read_choice(
            "Action type",
            ["command", "market", "mesh", "memory", "commit"],
            "command",
        )
        target = _read_input("Target")
        if not target:
            _print_error("Target is required")
            return

        risk_level = _read_choice(
            "Risk level",
            ["low", "medium", "high", "critical"],
            "medium",
        )
        consequence_desc = _read_input("Consequence description (optional)")

        consequence = ConsequenceSummary(
            description=consequence_desc,
            risk_level=risk_level,
        )

        priority = _read_choice(
            "Priority",
            ["low", "normal", "high", "critical"],
            "normal",
        )

        try:
            request = self._approval_queue.submit(
                title=title,
                description=description,
                requester=requester,
                intent_id=intent_id,
                action_type=action_type,
                target=target,
                consequence_summary=consequence,
                priority=priority,
            )
            _print_success(f"Approval request submitted: {request.request_id}")
            _print_key_value("Status", request.status)
            _print_key_value("Expires", datetime.fromtimestamp(request.expires_at, tz=timezone.utc).isoformat() if request.expires_at else "never")
        except Exception as e:
            _print_error(str(e))

    def _cmd_approval_list(self, args: list[str]) -> None:
        """List approval requests."""
        _print_header("Approval Requests")
        status_filter = _read_input("Filter by status (optional)", "")
        requester_filter = _read_input("Filter by requester (optional)", "")

        requests = self._approval_queue.list(
            status=status_filter or None,
            requester=requester_filter or None,
        )
        if not requests:
            _print_info("No approval requests found.")
            return

        headers = ["ID", "Title", "Requester", "Status", "Priority", "Action"]
        rows = []
        for r in requests:
            rows.append([
                r.request_id[:12] + "...",
                r.title[:15],
                r.requester[:12],
                r.status,
                r.priority,
                r.action_type,
            ])
        _print_table(headers, rows)

    def _cmd_approval_approve(self, args: list[str]) -> None:
        """Approve a request."""
        request_id = _read_input("Request ID")
        if not request_id:
            _print_error("Request ID is required")
            return

        approver = _read_input("Approver")
        if not approver:
            _print_error("Approver is required")
            return

        reason = _read_input("Reason (optional)")

        try:
            request = self._approval_queue.approve(
                request_id=request_id,
                approver=approver,
                reason=reason,
            )
            _print_success(f"Request '{request_id}' approved by {approver}")
        except Exception as e:
            _print_error(str(e))

    def _cmd_approval_deny(self, args: list[str]) -> None:
        """Deny a request."""
        request_id = _read_input("Request ID")
        if not request_id:
            _print_error("Request ID is required")
            return

        denier = _read_input("Denier")
        if not denier:
            _print_error("Denier is required")
            return

        reason = _read_input("Reason (optional)")

        try:
            request = self._approval_queue.deny(
                request_id=request_id,
                denier=denier,
                reason=reason,
            )
            _print_success(f"Request '{request_id}' denied by {denier}")
        except Exception as e:
            _print_error(str(e))

    def _cmd_approval_get(self, args: list[str]) -> None:
        """Get approval request details."""
        request_id = _read_input("Request ID")
        if not request_id:
            _print_error("Request ID is required")
            return

        request = self._approval_queue.get(request_id)
        if request is None:
            _print_error(f"Request not found: {request_id}")
            return

        _print_header(f"Approval Request: {request.title}")
        _print_key_value("ID", request.request_id)
        _print_key_value("Description", request.description)
        _print_key_value("Requester", request.requester)
        _print_key_value("Intent", request.intent_id)
        _print_key_value("Action", f"{request.action_type}: {request.target}")
        _print_key_value("Status", request.status)
        _print_key_value("Priority", request.priority)
        _print_key_value("Approved by", request.approved_by or "-")
        _print_key_value("Denied by", request.denied_by or "-")
        _print_key_value("Reason", request.reason)
        if request.expires_at:
            _print_key_value("Expires", datetime.fromtimestamp(request.expires_at, tz=timezone.utc).isoformat())
        _print_subheader("Consequence Summary")
        _print_key_value("Risk level", request.consequence_summary.risk_level, indent=1)
        _print_key_value("Description", request.consequence_summary.description, indent=1)
        _print_key_value("Irreversibility", request.consequence_summary.irreversibility, indent=1)

        # Show events
        events = self._approval_queue.events(request_id)
        if events:
            _print_subheader("Events")
            for e in events:
                print(f"  [{e.timestamp:.3f}] {e.from_status} -> {e.to_status} by {e.actor}: {e.reason}")

    def _cmd_approval_stats(self, args: list[str]) -> None:
        """Show approval queue stats."""
        _print_header("Approval Queue Statistics")
        stats = self._approval_queue.stats()
        _print_key_value("Total requests", stats["total_requests"])
        _print_key_value("Total events", stats["total_events"])
        print()
        _print_subheader("By Status")
        for status, count in sorted(stats["by_status"].items()):
            print(f"  {status}: {count}")

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _cmd_schema_kinds(self, args: list[str]) -> None:
        """List known schema kinds."""
        _print_header("Known Schema Kinds")
        kinds = known_schema_kinds()
        for kind in kinds:
            print(f"  - {kind}")

    def _cmd_schema_validate(self, args: list[str]) -> None:
        """Validate data against a schema."""
        _print_header("Validate Object")
        kind = _read_input("Schema kind")
        if not kind:
            _print_error("Schema kind is required")
            return

        data_str = _read_input("Data JSON")
        if not data_str:
            _print_error("Data is required")
            return

        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            _print_error("Invalid JSON data")
            return

        try:
            validated = self._model.validate_object(kind, data)
            _print_success("Validation passed")
            _print_json(validated)
        except Exception as e:
            _print_error(f"Validation failed: {e}")

    def _cmd_object_ref(self, args: list[str]) -> None:
        """Create or parse an object reference."""
        _print_header("Object Reference")
        action = _read_choice("Action", ["create", "parse", "check"], "create")

        if action == "create":
            kind = _read_input("Kind")
            if not kind:
                _print_error("Kind is required")
                return
            object_id = _read_input("Object ID")
            if not object_id:
                _print_error("Object ID is required")
                return
            try:
                ref = self._model.make_object_ref(kind, object_id)
                _print_success(f"Reference: {ref}")
            except Exception as e:
                _print_error(str(e))

        elif action == "parse":
            ref = _read_input("Reference (ai://<kind>/<id>)")
            if not ref:
                _print_error("Reference is required")
                return
            try:
                parsed = parse_object_ref(ref)
                _print_success(f"Kind: {parsed.kind}, ID: {parsed.object_id}")
            except Exception as e:
                _print_error(str(e))

        elif action == "check":
            ref = _read_input("Reference")
            if not ref:
                _print_error("Reference is required")
                return
            valid = is_object_ref(ref)
            if valid:
                _print_success(f"'{ref}' is a valid object reference")
            else:
                _print_error(f"'{ref}' is NOT a valid object reference")

    # ------------------------------------------------------------------
    # Envelopes
    # ------------------------------------------------------------------

    def _cmd_envelope_create(self, args: list[str]) -> None:
        """Create a protocol envelope."""
        _print_header("Create Protocol Envelope")
        protocol = _read_choice("Protocol", sorted(VALID_PROTOCOLS), "intent")
        message_type = _read_input("Message type")
        if not message_type:
            _print_error("Message type is required")
            return

        sender_ref = _read_input("Sender ref (ai://...)")
        if not sender_ref:
            _print_error("Sender ref is required")
            return

        recipient_ref = _read_input("Recipient ref (ai://...)")
        if not recipient_ref:
            _print_error("Recipient ref is required")
            return

        body_str = _read_input("Body JSON")
        if not body_str:
            _print_error("Body is required")
            return

        try:
            body = json.loads(body_str)
        except json.JSONDecodeError:
            _print_error("Invalid JSON body")
            return

        refs_str = _read_input("Object refs (comma-separated, optional)")
        object_refs = None
        if refs_str:
            object_refs = [r.strip() for r in refs_str.split(",") if r.strip()]

        try:
            envelope = self._model.create_envelope(
                protocol=protocol,
                message_type=message_type,
                sender_ref=sender_ref,
                recipient_ref=recipient_ref,
                body=body,
                object_refs=object_refs,
            )
            _print_success(f"Envelope created: {envelope.envelope_id}")
            _print_key_value("Protocol", envelope.protocol)
            _print_key_value("Message type", envelope.message_type)
            _print_key_value("Sender", envelope.sender_ref)
            _print_key_value("Recipient", envelope.recipient_ref)
        except Exception as e:
            _print_error(str(e))

    def _cmd_envelope_sign(self, args: list[str]) -> None:
        """Sign a protocol envelope."""
        _print_header("Sign Envelope")
        envelope_id = _read_input("Envelope ID")
        if not envelope_id:
            _print_error("Envelope ID is required")
            return

        secret = _read_input("Secret key")
        if not secret:
            _print_error("Secret key is required")
            return

        # We need to reconstruct the envelope; for now, create a new one
        # In a real implementation, we'd look up the envelope from a store
        envelope = self._model.create_envelope(
            protocol="intent",
            message_type="sign_test",
            sender_ref="ai://agent/test",
            recipient_ref="ai://agent/test",
            body={"test": True},
        )
        envelope.envelope_id = envelope_id

        try:
            signed = self._model.sign_envelope(envelope, secret.encode("utf-8"))
            _print_success(f"Envelope signed: signature={signed.signature[:16]}...")
        except Exception as e:
            _print_error(str(e))

    def _cmd_envelope_verify(self, args: list[str]) -> None:
        """Verify a protocol envelope signature."""
        _print_header("Verify Envelope")
        envelope_id = _read_input("Envelope ID")
        if not envelope_id:
            _print_error("Envelope ID is required")
            return

        secret = _read_input("Secret key")
        if not secret:
            _print_error("Secret key is required")
            return

        signature = _read_input("Signature")
        if not signature:
            _print_error("Signature is required")
            return

        # Reconstruct envelope with the given signature
        envelope = self._model.create_envelope(
            protocol="intent",
            message_type="verify_test",
            sender_ref="ai://agent/test",
            recipient_ref="ai://agent/test",
            body={"test": True},
        )
        envelope.envelope_id = envelope_id
        envelope.signature = signature

        try:
            valid = self._model.verify_envelope(envelope, secret.encode("utf-8"))
            if valid:
                _print_success("Signature is VALID")
            else:
                _print_error("Signature is INVALID")
        except Exception as e:
            _print_error(str(e))

    # ------------------------------------------------------------------
    # Cost
    # ------------------------------------------------------------------

    def _cmd_cost_compute(self, args: list[str]) -> None:
        """Estimate compute cost."""
        _print_header("Estimate Compute Cost")
        seconds = _read_float("Execution time (seconds)", 60.0)
        cpu_units = _read_float("CPU units", 1.0)

        estimate = self._model.estimate_compute_cost(seconds=seconds, cpu_units=cpu_units)
        _print_key_value("Compute cost", f"{estimate.compute_cost:.6f}")
        _print_key_value("Total cost", f"{estimate.total_cost:.6f}")

    def _cmd_cost_model(self, args: list[str]) -> None:
        """Estimate model cost."""
        _print_header("Estimate Model Cost")
        tokens_in = _read_int("Input tokens", 500)
        tokens_out = _read_int("Output tokens", 500)
        rate = _read_float("Rate per 1000 tokens", 0.002)

        estimate = self._model.estimate_model_cost(
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            rate=rate,
        )
        _print_key_value("Model cost", f"{estimate.model_cost:.6f}")
        _print_key_value("Total cost", f"{estimate.total_cost:.6f}")

    def _cmd_cost_risk(self, args: list[str]) -> None:
        """Estimate risk."""
        _print_header("Estimate Risk")
        reversibility = _read_float("Reversibility (0.0-1.0)", 0.0)
        external_side_effects = _read_float("External side effects (0.0-1.0)", 0.0)
        money_at_risk = _read_float("Money at risk (0.0-1.0)", 0.0)
        sensitive_data = _read_float("Sensitive data (0.0-1.0)", 0.0)

        risk = self._model.estimate_risk(
            reversibility=reversibility,
            external_side_effects=external_side_effects,
            money_at_risk=money_at_risk,
            sensitive_data=sensitive_data,
        )
        _print_key_value("Overall risk", risk.overall_risk)
        _print_key_value("Reversibility", risk.reversibility)
        _print_key_value("External side effects", risk.external_side_effects)
        _print_key_value("Money at risk", risk.money_at_risk)
        _print_key_value("Sensitive data", risk.sensitive_data)

    # ------------------------------------------------------------------
    # Reputation
    # ------------------------------------------------------------------

    def _cmd_reputation_get(self, args: list[str]) -> None:
        """Get reputation score."""
        agent_id = _read_input("Agent ID")
        if not agent_id:
            _print_error("Agent ID is required")
            return

        score = self._model.get_reputation(agent_id)
        _print_key_value("Reputation score", f"{score:.2f}")

    def _cmd_reputation_record(self, args: list[str]) -> None:
        """Record a reputation event."""
        _print_header("Record Reputation Event")
        agent_id = _read_input("Agent ID")
        if not agent_id:
            _print_error("Agent ID is required")
            return

        event_type = _read_input("Event type")
        if not event_type:
            _print_error("Event type is required")
            return

        score_delta = _read_float("Score delta")
        evidence = _read_input("Evidence (optional)")
        subject_ref = _read_input("Subject ref (optional)")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        try:
            record = self._model.record_reputation_event(
                agent_id=agent_id,
                event_type=event_type,
                score_delta=score_delta,
                evidence=evidence or None,
                subject_ref=subject_ref,
                grant_id=grant_id or None,
            )
            _print_success(f"Reputation event recorded: {record.record_id}")
            _print_key_value("New score", f"{self._model.get_reputation(agent_id):.2f}")
        except (AuthorityDeniedError, Exception) as e:
            _print_error(str(e))

    # ------------------------------------------------------------------
    # Security
    # ------------------------------------------------------------------

    def _cmd_security_audit(self, args: list[str]) -> None:
        """Run a security audit."""
        _print_header("Security Audit")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)
        text_blocks_str = _read_input("Text blocks to scan (JSON list of [source, text] pairs, optional)")

        text_blocks = None
        if text_blocks_str:
            try:
                text_blocks = json.loads(text_blocks_str)
            except json.JSONDecodeError:
                _print_error("Invalid JSON")
                return

        try:
            report = self._model.run_security_audit(
                text_blocks=text_blocks,
                grant_id=grant_id or None,
            )
            _print_success(f"Security audit complete: {report.report_id}")
            _print_key_value("Total findings", report.total_findings)
            _print_key_value("Critical", report.critical_count)
            _print_key_value("High", report.high_count)
            _print_key_value("Warn", report.warn_count)
            _print_key_value("Info", report.info_count)
            _print_key_value("Scanned grants", report.scanned_grants)
            _print_key_value("Scanned files", report.scanned_files)
            _print_key_value("Scanned text blocks", report.scanned_text_blocks)

            if report.authority_report.findings:
                _print_subheader("Findings")
                for finding in report.authority_report.findings[:10]:
                    print(f"  [{finding.severity.upper()}] {finding.finding_id}: {finding.message}")
                if len(report.authority_report.findings) > 10:
                    print(f"  ... and {len(report.authority_report.findings) - 10} more")
        except Exception as e:
            _print_error(str(e))

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------

    def _cmd_policy_add(self, args: list[str]) -> None:
        """Add a policy rule."""
        _print_header("Add Policy Rule")
        domain = _read_choice("Domain", ["command", "market", "mesh", "memory", "commit"], "command")
        rule_name = _read_input("Rule name")
        if not rule_name:
            _print_error("Rule name is required")
            return

        effect = _read_choice("Effect", ["allow", "deny", "audit", "require_human_approval"], "deny")
        config_str = _read_input("Config JSON (optional)")
        description = _read_input("Description (optional)")

        config = {}
        if config_str:
            try:
                config = json.loads(config_str)
            except json.JSONDecodeError:
                _print_error("Invalid JSON config")
                return

        try:
            rule = self._model.add_policy_rule(
                domain=domain,
                rule_name=rule_name,
                effect=effect,
                config=config,
                description=description,
            )
            _print_success(f"Policy rule added: {rule.rule_id}")
        except Exception as e:
            _print_error(str(e))

    def _cmd_policy_evaluate(self, args: list[str]) -> None:
        """Evaluate a policy action."""
        _print_header("Evaluate Policy Action")
        domain = _read_choice("Domain", ["command", "market", "mesh", "memory", "commit"], "command")
        action_type = _read_input("Action type")
        if not action_type:
            _print_error("Action type is required")
            return

        actor = _read_input("Actor")
        target = _read_input("Target")
        payload_str = _read_input("Payload JSON (optional)")

        payload = {}
        if payload_str:
            try:
                payload = json.loads(payload_str)
            except json.JSONDecodeError:
                _print_error("Invalid JSON payload")
                return

        from agent_environment_lab.ai_native.policy_engine import PolicyAction

        action = PolicyAction(
            action_id=_generate_id(),
            domain=domain,
            action_type=action_type,
            actor=actor,
            target=target,
            payload=payload,
        )

        result = self._model.evaluate_policy(action)
        if result.allowed:
            _print_success(f"Action ALLOWED: {result.reason}")
        else:
            _print_error(f"Action DENIED: {result.reason}")

    # ------------------------------------------------------------------
    # Commit
    # ------------------------------------------------------------------

    def _cmd_commit_propose(self, args: list[str]) -> None:
        """Propose a commit."""
        _print_header("Propose Commit")
        intent_id = _read_input("Intent ID", self._session.current_intent_id)
        if not intent_id:
            _print_error("Intent ID is required")
            return

        branch_id = _read_input("Branch ID")
        if not branch_id:
            _print_error("Branch ID is required")
            return

        destination = _read_input("Destination")
        if not destination:
            _print_error("Destination is required")
            return

        summary = _read_input("Summary")
        if not summary:
            _print_error("Summary is required")
            return

        verifiers_str = _read_input("Required verifiers (comma-separated, optional)")
        grant_id = _read_input("Grant ID (optional)", self._session.current_grant_id)

        required_verifiers = None
        if verifiers_str:
            required_verifiers = [v.strip() for v in verifiers_str.split(",") if v.strip()]

        try:
            proposal = self._model.propose_commit(
                intent_id=intent_id,
                branch_id=branch_id,
                destination=destination,
                summary=summary,
                required_verifiers=required_verifiers,
                grant_id=grant_id or None,
            )
            _print_success(f"Commit proposal created: {proposal.proposal_id}")
            _print_key_value("Status", proposal.status)
        except (AuthorityDeniedError, Exception) as e:
            _print_error(str(e))

    def _cmd_commit_evaluate(self, args: list[str]) -> None:
        """Evaluate a commit proposal."""
        proposal_id = _read_input("Proposal ID")
        if not proposal_id:
            _print_error("Proposal ID is required")
            return

        try:
            decision = self._model.evaluate_commit(proposal_id)
            if decision.allowed:
                _print_success(f"Commit ALLOWED: {decision.reason}")
            else:
                _print_error(f"Commit DENIED: {decision.reason}")
        except Exception as e:
            _print_error(str(e))


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


def create_command_surface_ui(
    model: CommandModel,
    approval_queue: ApprovalQueue,
    emergency_stop: EmergencyStop,
    human_preferences: HumanPreferenceStore,
    market_dashboard: MarketDashboard,
    memory_review: MemoryReview,
    proof_risk_review_store: ProofRiskReviewStore,
    resource_dashboard: ResourceDashboard,
) -> CommandSurfaceUI:
    """Create a CommandSurfaceUI with all dependencies.

    Args:
        model: The CommandModel instance.
        approval_queue: The ApprovalQueue instance.
        emergency_stop: The EmergencyStop instance.
        human_preferences: The HumanPreferenceStore instance.
        market_dashboard: The MarketDashboard instance.
        memory_review: The MemoryReview instance.
        proof_risk_review_store: The ProofRiskReviewStore instance.
        resource_dashboard: The ResourceDashboard instance.

    Returns:
        A configured CommandSurfaceUI instance.
    """

    def build_authority_dashboard() -> AuthorityDashboard:
        return build_authority_dashboard(model._wallet, intent_store=model._intent_store)

    return CommandSurfaceUI(
        model=model,
        approval_queue=approval_queue,
        authority_dashboard=build_authority_dashboard,
        emergency_stop=emergency_stop,
        human_preferences=human_preferences,
        market_dashboard=market_dashboard,
        memory_review=memory_review,
        proof_risk_review_store=proof_risk_review_store,
        resource_dashboard=resource_dashboard,
    )
