"""
Sales pipeline domain.

A completely different workflow from triage: instead of handling incoming
items, this domain progresses deals through stages, schedules follow-ups,
flags stale deals, and stages proposals for review.

This is the proof that the architecture is general: same framework,
different domain, different actions, different policies, zero framework
changes.
"""
from agent_environment_lab.domains.sales.actions import sales_definitions

__all__ = ["sales_definitions"]
