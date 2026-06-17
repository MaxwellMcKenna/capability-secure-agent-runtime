"""
Action definitions and registry.

This is the core generalization: instead of hardcoding action schemas in
planner.py and effects in simulator.py, adapters define ActionDefinitions
that bundle schema (when to generate), effect (what it does to state),
and metadata (reversibility, capabilities required).

The ActionRegistry collects definitions from all adapters and provides
the interface the planner and simulator use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from agent_environment_lab.models import Action, Entity
    from agent_environment_lab.simulator import WorldState


# Type aliases for the two key callables
SchemaFn = Callable[["WorldState", "Entity"], list["Action"]]
EffectFn = Callable[["WorldState", "Action"], None]
SelectorFn = Callable[["Entity"], bool]


@dataclass
class ActionDefinition:
    """
    A complete action definition: when to generate it, what it does,
    and metadata for the policy and capability layers.

    Adapters create these and register them with the ActionRegistry.
    The planner calls `schema` to generate candidate actions.
    The simulator calls `effect` to apply them to world state.
    The capability gate consults `required_capabilities`, `reversible`,
    and `metadata["tags"]` to decide whether a presented token authorizes
    this action.
    """
    kind: str
    schema: SchemaFn
    effect: EffectFn
    reversible: bool = True
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    required_capabilities: list[str] = field(default_factory=list)


class ActionRegistry:
    """
    Collects ActionDefinitions from adapters and provides the interface
    the planner and simulator use.

    Replaces the hardcoded _ACTION_SCHEMAS tuple in planner.py and the
    if/elif chain in simulator.py.
    """

    def __init__(self) -> None:
        self._definitions: dict[str, ActionDefinition] = {}
        self._entity_selectors: list[SelectorFn] = []

    def register(self, defn: ActionDefinition) -> None:
        """Register an action definition. Overwrites if kind already exists."""
        self._definitions[defn.kind] = defn

    def register_all(self, defns: list[ActionDefinition]) -> None:
        for defn in defns:
            self.register(defn)

    def add_entity_selector(self, selector: SelectorFn) -> None:
        """Add a predicate for which entities the planner should consider."""
        self._entity_selectors.append(selector)

    def get(self, kind: str) -> ActionDefinition | None:
        return self._definitions.get(kind)

    def enumerate_actions(self, state: "WorldState", entity: "Entity") -> list["Action"]:
        """Generate all candidate actions for an entity from all registered schemas."""
        actions: list["Action"] = []
        for defn in self._definitions.values():
            actions.extend(defn.schema(state, entity))
        return actions

    def apply(self, state: "WorldState", action: "Action") -> None:
        """Apply an action's effect to world state."""
        defn = self._definitions.get(action.kind)
        if defn is None:
            raise ValueError(f"No ActionDefinition registered for kind: {action.kind}")
        defn.effect(state, action)

    def is_actionable(self, entity: "Entity") -> bool:
        """Check if any selector matches this entity."""
        if not self._entity_selectors:
            # Default: incoming entities are actionable
            return bool(entity.attrs.get("incoming"))
        return any(sel(entity) for sel in self._entity_selectors)

    @property
    def kinds(self) -> list[str]:
        return list(self._definitions.keys())

    @property
    def definitions(self) -> dict[str, ActionDefinition]:
        return dict(self._definitions)

    def __len__(self) -> int:
        return len(self._definitions)
