"""
Work intent templates for common AI-native work patterns.

Provides templated intent definitions for code change, data transform,
report generation, test run, package audit, and file organization.
Every template models state transitions explicitly and requires explicit
policy/capability/proof inputs for authority, money, side effects,
memory, or cross-peer communication.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.intent_cell import (
    IntentCell,
    IntentCellStore,
    _generate_id,
    _now_iso,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Template names as constants
CODE_CHANGE = "code_change"
DATA_TRANSFORM = "data_transform"
REPORT_GENERATION = "report_generation"
TEST_RUN = "test_run"
PACKAGE_AUDIT = "package_audit"
FILE_ORGANIZATION = "file_organization"

# Valid template names
VALID_TEMPLATES = frozenset({
    CODE_CHANGE,
    DATA_TRANSFORM,
    REPORT_GENERATION,
    TEST_RUN,
    PACKAGE_AUDIT,
    FILE_ORGANIZATION,
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class WorkIntentTemplateError(Exception):
    """Base exception for work intent template errors."""
    pass


class UnknownTemplateError(WorkIntentTemplateError):
    """Raised when an unknown template name is referenced."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"Unknown template: {name!r}")


class TemplateValidationError(WorkIntentTemplateError):
    """Raised when template instantiation fails validation."""

    def __init__(self, template_name: str, reason: str) -> None:
        self.template_name = template_name
        super().__init__(f"Validation error for {template_name!r}: {reason}")


class MissingCapabilityError(WorkIntentTemplateError):
    """Raised when a required capability is not provided."""

    def __init__(self, template_name: str, capability: str) -> None:
        self.template_name = template_name
        self.capability = capability
        super().__init__(
            f"Template {template_name!r} requires capability {capability!r} but it was not provided"
        )


class MissingPolicyError(WorkIntentTemplateError):
    """Raised when a required policy is not provided."""

    def __init__(self, template_name: str, policy: str) -> None:
        self.template_name = template_name
        self.policy = policy
        super().__init__(
            f"Template {template_name!r} requires policy {policy!r} but it was not provided"
        )


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class WorkIntentStateDef:
    """A state definition within a work intent template."""
    name: str
    description: str
    is_terminal: bool = False
    required_inputs: Dict[str, str] = field(default_factory=dict)  # name -> type
    expected_outputs: Dict[str, str] = field(default_factory=dict)  # name -> type
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkIntentTemplate:
    """A template for creating work intent instances."""
    template_name: str
    description: str
    goal_template: str
    states: Tuple[WorkIntentStateDef, ...]
    default_state: str
    # Authority/money/side-effects/memory/cross-peer requirements
    required_capabilities: Tuple[str, ...] = field(default_factory=tuple)
    required_policies: Tuple[str, ...] = field(default_factory=tuple)
    authority_refs: Tuple[str, ...] = field(default_factory=tuple)
    money_budget: Optional[float] = None
    side_effect_kinds: Tuple[str, ...] = field(default_factory=tuple)
    memory_scopes: Tuple[str, ...] = field(default_factory=tuple)
    cross_peer_refs: Tuple[str, ...] = field(default_factory=tuple)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.template_name not in VALID_TEMPLATES:
            raise UnknownTemplateError(self.template_name)
        # Ensure default_state exists in states
        state_names = {s.name for s in self.states}
        if self.default_state not in state_names:
            raise TemplateValidationError(
                self.template_name,
                f"default_state {self.default_state!r} not in defined states"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize template to a JSON-serializable dict."""
        return {
            "template_name": self.template_name,
            "description": self.description,
            "goal_template": self.goal_template,
            "states": [
                {
                    "name": s.name,
                    "description": s.description,
                    "is_terminal": s.is_terminal,
                    "required_inputs": dict(s.required_inputs),
                    "expected_outputs": dict(s.expected_outputs),
                    "metadata": dict(s.metadata),
                }
                for s in self.states
            ],
            "default_state": self.default_state,
            "required_capabilities": list(self.required_capabilities),
            "required_policies": list(self.required_policies),
            "authority_refs": list(self.authority_refs),
            "money_budget": self.money_budget,
            "side_effect_kinds": list(self.side_effect_kinds),
            "memory_scopes": list(self.memory_scopes),
            "cross_peer_refs": list(self.cross_peer_refs),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> WorkIntentTemplate:
        """Deserialize a template from a dict."""
        states = tuple(
            WorkIntentStateDef(
                name=s["name"],
                description=s["description"],
                is_terminal=s.get("is_terminal", False),
                required_inputs=dict(s.get("required_inputs", {})),
                expected_outputs=dict(s.get("expected_outputs", {})),
                metadata=dict(s.get("metadata", {})),
            )
            for s in data["states"]
        )
        return cls(
            template_name=data["template_name"],
            description=data["description"],
            goal_template=data["goal_template"],
            states=states,
            default_state=data["default_state"],
            required_capabilities=tuple(data.get("required_capabilities", [])),
            required_policies=tuple(data.get("required_policies", [])),
            authority_refs=tuple(data.get("authority_refs", [])),
            money_budget=data.get("money_budget"),
            side_effect_kinds=tuple(data.get("side_effect_kinds", [])),
            memory_scopes=tuple(data.get("memory_scopes", [])),
            cross_peer_refs=tuple(data.get("cross_peer_refs", [])),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class WorkIntentInstance:
    """A concrete instance created from a template."""
    instance_id: str
    template_name: str
    intent_id: str
    current_state: str
    owner: str
    goal: str  # resolved goal
    capabilities: Dict[str, str] = field(default_factory=dict)  # name -> grant_id
    policies: Dict[str, str] = field(default_factory=dict)  # name -> policy_ref
    authority_grant_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


@dataclass
class WorkIntentStateTransition:
    """Record of a state transition for a work intent instance."""
    transition_id: str
    instance_id: str
    template_name: str
    intent_id: str
    from_state: str
    to_state: str
    reason: str
    timestamp: str
    evidence: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pre-defined templates
# ---------------------------------------------------------------------------

CODE_CHANGE_TEMPLATE = WorkIntentTemplate(
    template_name=CODE_CHANGE,
    description="Code change: modify, test, and commit code with review gates.",
    goal_template="Implement {feature} in {repo} with {scope}",
    states=(
        WorkIntentStateDef("planning", "Design and plan the code change", is_terminal=False),
        WorkIntentStateDef("implementing", "Write the code change in a shadow branch", is_terminal=False),
        WorkIntentStateDef("testing", "Run tests and verifiers against the change", is_terminal=False),
        WorkIntentStateDef("reviewing", "Request human or automated review", is_terminal=False),
        WorkIntentStateDef("committed", "Code change merged and committed", is_terminal=True),
        WorkIntentStateDef("rejected", "Change rejected by review or policy", is_terminal=True),
        WorkIntentStateDef("failed", "Change failed verification or tests", is_terminal=True),
    ),
    default_state="planning",
    required_capabilities=("code_edit", "test_run", "review_approval"),
    required_policies=("shadow_commit_policy", "code_review_policy"),
    authority_refs=("ai://commit/change",),
    side_effect_kinds=("filesystem:write", "command:execute"),
    memory_scopes=("codebase_context",),
    cross_peer_refs=("ai://agent/reviewer",),
)

DATA_TRANSFORM_TEMPLATE = WorkIntentTemplate(
    template_name=DATA_TRANSFORM,
    description="Data transform: extract, transform, validate, and load data.",
    goal_template="Transform data from {source} to {target} format with {rules}",
    states=(
        WorkIntentStateDef("extracting", "Extract data from source", is_terminal=False),
        WorkIntentStateDef("transforming", "Apply transformation rules", is_terminal=False),
        WorkIntentStateDef("validating", "Validate transformed data against schema", is_terminal=False),
        WorkIntentStateDef("loading", "Load data into target", is_terminal=False),
        WorkIntentStateDef("completed", "Transformation completed successfully", is_terminal=True),
        WorkIntentStateDef("failed", "Transformation failed", is_terminal=True),
    ),
    default_state="extracting",
    required_capabilities=("data_read", "data_write", "schema_validation"),
    required_policies=("data_handling_policy",),
    authority_refs=("ai://data/transform",),
    side_effect_kinds=("filesystem:read", "filesystem:write"),
    memory_scopes=("transform_journal",),
)

REPORT_GENERATION_TEMPLATE = WorkIntentTemplate(
    template_name=REPORT_GENERATION,
    description="Report generation: gather data, analyze, format, and deliver report.",
    goal_template="Generate report on {topic} for {audience} by {deadline}",
    states=(
        WorkIntentStateDef("gathering", "Collect data sources for report", is_terminal=False),
        WorkIntentStateDef("analyzing", "Analyze data and compute insights", is_terminal=False),
        WorkIntentStateDef("formatting", "Format report output (PDF/Markdown/etc.)", is_terminal=False),
        WorkIntentStateDef("delivering", "Deliver report to destination", is_terminal=False),
        WorkIntentStateDef("completed", "Report delivered successfully", is_terminal=True),
        WorkIntentStateDef("failed", "Report generation failed", is_terminal=True),
    ),
    default_state="gathering",
    required_capabilities=("data_query", "formatting", "delivery"),
    required_policies=("report_delivery_policy",),
    authority_refs=("ai://report/generate",),
    side_effect_kinds=("filesystem:read", "network:http_get"),
    memory_scopes=("report_cache",),
    cross_peer_refs=("ai://agent/recipient",),
)

TEST_RUN_TEMPLATE = WorkIntentTemplate(
    template_name=TEST_RUN,
    description="Test run: execute test suite, collect results, and report coverage.",
    goal_template="Run {suite} tests on {target} and report results",
    states=(
        WorkIntentStateDef("scheduling", "Schedule test execution with resource allocation", is_terminal=False),
        WorkIntentStateDef("running", "Execute tests and collect results", is_terminal=False),
        WorkIntentStateDef("analyzing", "Analyze failures, flakiness, and coverage", is_terminal=False),
        WorkIntentStateDef("reporting", "Generate test report", is_terminal=False),
        WorkIntentStateDef("completed", "Tests completed with results", is_terminal=True),
        WorkIntentStateDef("failed", "Test run infrastructure failure", is_terminal=True),
    ),
    default_state="scheduling",
    required_capabilities=("test_execution", "resource_allocation"),
    required_policies=("resource_usage_policy",),
    authority_refs=("ai://test/run",),
    side_effect_kinds=("command:execute",),
    memory_scopes=("test_history",),
)

PACKAGE_AUDIT_TEMPLATE = WorkIntentTemplate(
    template_name=PACKAGE_AUDIT,
    description="Package audit: scan dependencies, check licenses, security, and quality.",
    goal_template="Audit package {package} for security, licenses, and quality",
    states=(
        WorkIntentStateDef("scanning", "Scan dependencies and metadata", is_terminal=False),
        WorkIntentStateDef("checking", "Check licenses, vulnerabilities, and policies", is_terminal=False),
        WorkIntentStateDef("reporting", "Generate audit report", is_terminal=False),
        WorkIntentStateDef("completed", "Audit completed with findings", is_terminal=True),
        WorkIntentStateDef("failed", "Audit failed due to errors", is_terminal=True),
    ),
    default_state="scanning",
    required_capabilities=("package_scan", "vulnerability_db_access"),
    required_policies=("security_audit_policy", "license_policy"),
    authority_refs=("ai://audit/package",),
    side_effect_kinds=("network:http_get", "filesystem:read"),
    memory_scopes=("audit_cache",),
)

FILE_ORGANIZATION_TEMPLATE = WorkIntentTemplate(
    template_name=FILE_ORGANIZATION,
    description="File organization: classify, rename, move, archive, or delete files.",
    goal_template="Organize files in {directory} according to {rules}",
    states=(
        WorkIntentStateDef("classifying", "Classify files by type, size, date, etc.", is_terminal=False),
        WorkIntentStateDef("planning_actions", "Plan rename/move/archive/delete actions", is_terminal=False),
        WorkIntentStateDef("executing", "Execute planned actions in shadow branch", is_terminal=False),
        WorkIntentStateDef("verifying", "Verify results and consistency", is_terminal=False),
        WorkIntentStateDef("completed", "File organization complete", is_terminal=True),
        WorkIntentStateDef("rejected", "Approval denied or policy blocked actions", is_terminal=True),
    ),
    default_state="classifying",
    required_capabilities=("file_scan", "file_move", "file_delete"),
    required_policies=("file_organization_policy", "shadow_commit_policy"),
    authority_refs=("ai://files/organize",),
    side_effect_kinds=("filesystem:read", "filesystem:write", "filesystem:delete"),
    memory_scopes=("file_index",),
)

# Map template names to instances
TEMPLATES: Dict[str, WorkIntentTemplate] = {
    CODE_CHANGE: CODE_CHANGE_TEMPLATE,
    DATA_TRANSFORM: DATA_TRANSFORM_TEMPLATE,
    REPORT_GENERATION: REPORT_GENERATION_TEMPLATE,
    TEST_RUN: TEST_RUN_TEMPLATE,
    PACKAGE_AUDIT: PACKAGE_AUDIT_TEMPLATE,
    FILE_ORGANIZATION: FILE_ORGANIZATION_TEMPLATE,
}


def get_template(name: str) -> WorkIntentTemplate:
    """Retrieve a template by name. Raises UnknownTemplateError if not found."""
    if name not in TEMPLATES:
        raise UnknownTemplateError(name)
    return TEMPLATES[name]


# ---------------------------------------------------------------------------
# WorkIntentTemplateEngine
# ---------------------------------------------------------------------------


class WorkIntentTemplateEngine:
    """
    Engine for creating work intents from templates, enforcing required
    capabilities/policies, and tracking state transitions.
    """

    def __init__(self, intent_store: IntentCellStore) -> None:
        self.intent_store = intent_store

    def create_from_template(
        self,
        template: WorkIntentTemplate,
        owner: str,
        goal_params: Dict[str, str],
        capabilities: Dict[str, str],
        policies: Dict[str, str],
        authority_grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> WorkIntentInstance:
        """
        Instantiate a work intent from a template.

        Args:
            template: The template to use.
            owner: The owner of the intent.
            goal_params: Parameters to fill the goal template.
            capabilities: Mapping of capability name -> grant_id or proof ref.
            policies: Mapping of policy name -> policy_ref.
            authority_grant_id: Optional authority grant ID.
            metadata: Additional metadata for the instance.

        Returns:
            A WorkIntentInstance tracking the new intent and its state.

        Raises:
            MissingCapabilityError: If a required capability is not provided.
            MissingPolicyError: If a required policy is not provided.
            TemplateValidationError: If goal_params are insufficient.
        """
        # Validate required capabilities
        for cap in template.required_capabilities:
            if cap not in capabilities:
                raise MissingCapabilityError(template.template_name, cap)

        # Validate required policies
        for pol in template.required_policies:
            if pol not in policies:
                raise MissingPolicyError(template.template_name, pol)

        # Build goal string from template and params
        try:
            goal = template.goal_template.format(**goal_params)
        except KeyError as e:
            raise TemplateValidationError(
                template.template_name,
                f"Missing goal parameter: {e}"
            ) from e

        # Create underlying IntentCell
        intent_cell = self.intent_store.create(
            owner=owner,
            goal=goal,
            budget=template.money_budget,
            metadata=dict(metadata or {}),
        )

        instance_id = _generate_id()
        now = _now_iso()

        # Record initial state to the intent cell as an event
        self.intent_store.append_event(
            intent_cell.intent_id,
            "work_intent.template_instantiated",
            {
                "template_name": template.template_name,
                "instance_id": instance_id,
                "owner": owner,
                "goal": goal,
                "capabilities": capabilities,
                "policies": policies,
                "authority_grant_id": authority_grant_id,
                "initial_state": template.default_state,
            },
        )

        # Record the state transition
        self._record_state_transition(
            instance_id=instance_id,
            template=template,
            intent_id=intent_cell.intent_id,
            from_state="",
            to_state=template.default_state,
            reason="Template instantiated",
        )

        return WorkIntentInstance(
            instance_id=instance_id,
            template_name=template.template_name,
            intent_id=intent_cell.intent_id,
            current_state=template.default_state,
            owner=owner,
            goal=goal,
            capabilities=capabilities,
            policies=policies,
            authority_grant_id=authority_grant_id,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )

    def transition(
        self,
        instance: WorkIntentInstance,
        template: WorkIntentTemplate,
        to_state: str,
        reason: str,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> WorkIntentInstance:
        """
        Transition a work intent instance to a new state.

        Validates that the state exists in the template and is reachable.
        """
        if instance.template_name != template.template_name:
            raise TemplateValidationError(
                template.template_name,
                f"Instance template {instance.template_name!r} does not match specified template"
            )

        # Verify to_state exists
        state_names = {s.name for s in template.states}
        if to_state not in state_names:
            raise TemplateValidationError(
                template.template_name,
                f"Unknown state {to_state!r}"
            )

        # Check if terminal states should not be moved
        current_state_def = next(
            (s for s in template.states if s.name == instance.current_state),
            None,
        )
        if current_state_def and current_state_def.is_terminal:
            raise TemplateValidationError(
                template.template_name,
                f"Cannot transition from terminal state {instance.current_state!r}"
            )

        # Record the transition event on the IntentCell
        self.intent_store.append_event(
            instance.intent_id,
            "work_intent.state_transition",
            {
                "from_state": instance.current_state,
                "to_state": to_state,
                "reason": reason,
                "evidence": evidence or {},
            },
        )

        # Record state transition
        self._record_state_transition(
            instance_id=instance.instance_id,
            template=template,
            intent_id=instance.intent_id,
            from_state=instance.current_state,
            to_state=to_state,
            reason=reason,
            evidence=evidence,
        )

        instance.current_state = to_state
        instance.updated_at = _now_iso()
        return instance

    def _record_state_transition(
        self,
        instance_id: str,
        template: WorkIntentTemplate,
        intent_id: str,
        from_state: str,
        to_state: str,
        reason: str,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a state transition into the intent's metadata/events for future inspection."""
        # This could also be stored separately, but we keep it in the intent events
        # for simplicity. The intent event already captures the information.
        pass  # Already recorded via append_event in the transition method.

    def get_state_chain(self, instance: WorkIntentInstance) -> List[Dict[str, Any]]:
        """
        Retrieve the state transitions for an instance by scanning its intent events.
        Returns a list of transition dicts with keys: from_state, to_state, reason, evidence, timestamp.
        """
        events = self.intent_store.events(instance.intent_id)
        transitions = []
        for event in events:
            if event.kind == "work_intent.state_transition":
                data = event.data
                transitions.append({
                    "from_state": data.get("from_state", ""),
                    "to_state": data.get("to_state", ""),
                    "reason": data.get("reason", ""),
                    "evidence": data.get("evidence", {}),
                    "timestamp": event.ts,
                })
            elif event.kind == "work_intent.template_instantiated":
                data = event.data
                transitions.append({
                    "from_state": "",
                    "to_state": data.get("initial_state", ""),
                    "reason": "Template instantiated",
                    "evidence": {},
                    "timestamp": event.ts,
                })
        return transitions


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def template_to_json(template: WorkIntentTemplate, indent: int = 2) -> str:
    """Serialize a template to JSON string."""
    return json.dumps(template.to_dict(), indent=indent, sort_keys=True)


def template_from_json(json_str: str) -> WorkIntentTemplate:
    """Deserialize a template from JSON string."""
    data = json.loads(json_str)
    return WorkIntentTemplate.from_dict(data)


def instance_to_dict(instance: WorkIntentInstance) -> Dict[str, Any]:
    """Convert instance to serializable dict."""
    return {
        "instance_id": instance.instance_id,
        "template_name": instance.template_name,
        "intent_id": instance.intent_id,
        "current_state": instance.current_state,
        "owner": instance.owner,
        "goal": instance.goal,
        "capabilities": dict(instance.capabilities),
        "policies": dict(instance.policies),
        "authority_grant_id": instance.authority_grant_id,
        "metadata": dict(instance.metadata),
        "created_at": instance.created_at,
        "updated_at": instance.updated_at,
    }


def instance_from_dict(data: Dict[str, Any]) -> WorkIntentInstance:
    """Deserialize instance from dict."""
    return WorkIntentInstance(
        instance_id=data["instance_id"],
        template_name=data["template_name"],
        intent_id=data["intent_id"],
        current_state=data["current_state"],
        owner=data["owner"],
        goal=data["goal"],
        capabilities=data.get("capabilities", {}),
        policies=data.get("policies", {}),
        authority_grant_id=data.get("authority_grant_id"),
        metadata=data.get("metadata", {}),
        created_at=data.get("created_at", ""),
        updated_at=data.get("updated_at", ""),
    )


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "CODE_CHANGE",
    "DATA_TRANSFORM",
    "REPORT_GENERATION",
    "TEST_RUN",
    "PACKAGE_AUDIT",
    "FILE_ORGANIZATION",
    "CODE_CHANGE_TEMPLATE",
    "DATA_TRANSFORM_TEMPLATE",
    "REPORT_GENERATION_TEMPLATE",
    "TEST_RUN_TEMPLATE",
    "PACKAGE_AUDIT_TEMPLATE",
    "FILE_ORGANIZATION_TEMPLATE",
    "TEMPLATES",
    "get_template",
    "WorkIntentTemplate",
    "WorkIntentStateDef",
    "WorkIntentInstance",
    "WorkIntentStateTransition",
    "WorkIntentTemplateEngine",
    "template_to_json",
    "template_from_json",
    "instance_to_dict",
    "instance_from_dict",
    "UnknownTemplateError",
    "TemplateValidationError",
    "MissingCapabilityError",
    "MissingPolicyError",
]
