"""
Triage domain: the original 9 action schemas + effects as ActionDefinitions.

This is the lab's triage workflow extracted into a pluggable domain.
It proves the architecture: the entire existing test suite should pass
with this domain loaded, and the core framework has zero references
to triage-specific concepts.

Usage:
    from agent_environment_lab.domains.triage import triage_definitions
    registry = ActionRegistry()
    registry.register_all(triage_definitions())
"""
from agent_environment_lab.domains.triage.actions import triage_definitions

__all__ = ["triage_definitions"]
