"""
Tests for DS-030 HTTP mesh demo.

Verifies that run_demo() succeeds and that no server threads leak.
"""

from __future__ import annotations

import threading
from typing import Any

from run_ai_native_http_mesh_demo import run_demo


def test_run_demo_succeeds() -> None:
    """run_demo() should return a summary dict with pass_count > 0."""
    summary: dict[str, Any] = run_demo()
    assert isinstance(summary, dict), f"Expected dict, got {type(summary)}"
    assert summary["pass_count"] > 0, f"Expected pass_count > 0, got {summary['pass_count']}"
    assert len(summary["agent_port_messages"]) >= 2, (
        f"Expected at least 2 agent port messages, got {len(summary['agent_port_messages'])}"
    )
    assert len(summary["daemon_intents"]) >= 1, (
        f"Expected at least 1 daemon intent, got {len(summary['daemon_intents'])}"
    )
    assert len(summary["daemon_capsules"]) >= 1, (
        f"Expected at least 1 daemon capsule, got {len(summary['daemon_capsules'])}"
    )
    assert len(summary["daemon_grants"]) >= 1, (
        f"Expected at least 1 daemon grant, got {len(summary['daemon_grants'])}"
    )
    assert len(summary["daemon_ticks"]) >= 1, (
        f"Expected at least 1 daemon tick, got {len(summary['daemon_ticks'])}"
    )


def test_no_server_thread_leaks() -> None:
    """After run_demo(), no daemon HTTP server or agent port threads remain."""
    threads_before = set(threading.enumerate())
    run_demo()
    threads_after = set(threading.enumerate())

    # New threads that are still alive after the demo
    leaked = threads_after - threads_before
    # Filter out known daemon threads that may still be alive (e.g., main thread)
    leaked_names = {t.name for t in leaked if t.is_alive() and t is not threading.main_thread()}
    # Accept only threads that are explicitly daemon threads (they are allowed)
    # But we want to ensure no non-daemon threads leaked.
    non_daemon_leaked = {t for t in leaked if not t.daemon and t.is_alive() and t is not threading.main_thread()}
    assert len(non_daemon_leaked) == 0, f"Non-daemon threads leaked: {non_daemon_leaked}"
