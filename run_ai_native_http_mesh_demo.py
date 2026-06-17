#!/usr/bin/env python3
"""
DS-030: HTTP mesh demo.

Demonstrates HTTP Agent Port and AIDaemon HTTP integration.
Starts two local HTTP AgentPort servers, registers agents,
sends a contract.proposed message, receives a verified response,
and exercises the AIDaemon HTTP API (intent, capsule, grant, tick).
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.agent_port_http import AgentPortHTTPServer, AgentPortHTTPClient
from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.daemon_http import AIDaemonHTTPServer, AIDaemonHTTPClient


def run_demo() -> dict[str, Any]:
    """
    Run the HTTP mesh demo.

    Returns a summary dict with keys:
      - agent_port_messages: list of sent/received envelope dicts
      - daemon_intents: list of created intents
      - daemon_capsules: list of created capsules
      - daemon_grants: list of issued grants
      - daemon_ticks: list of tick results
      - pass_count: number of PASS lines printed
    """
    summary: dict[str, Any] = {
        "agent_port_messages": [],
        "daemon_intents": [],
        "daemon_capsules": [],
        "daemon_grants": [],
        "daemon_ticks": [],
        "pass_count": 0,
    }

    pass_count = 0

    def _pass(msg: str) -> None:
        nonlocal pass_count
        pass_count += 1
        print(f"PASS: {msg}")

    # ------------------------------------------------------------------
    # 1. Start two HTTP AgentPort servers
    # ------------------------------------------------------------------
    print("--- Starting HTTP AgentPort servers ---")

    server1 = AgentPortHTTPServer(host="127.0.0.1", port=0)
    server1.start()
    url1 = server1.server_url
    print(f"  Server 1 URL: {url1}")

    server2 = AgentPortHTTPServer(host="127.0.0.1", port=0)
    server2.start()
    url2 = server2.server_url
    print(f"  Server 2 URL: {url2}")

    _pass("Two HTTP AgentPort servers started")

    # ------------------------------------------------------------------
    # 2. Register agents on each server
    # ------------------------------------------------------------------
    print("--- Registering agents ---")

    client1 = AgentPortHTTPClient(url1)
    client2 = AgentPortHTTPClient(url2)

    reg1 = client1.register_agent("agent-alpha", "secret-alpha")
    assert reg1.get("ok") is True, f"Register agent-alpha failed: {reg1}"
    _pass(f"Registered agent-alpha on server1: {reg1}")

    reg2 = client2.register_agent("agent-beta", "secret-beta")
    assert reg2.get("ok") is True, f"Register agent-beta failed: {reg2}"
    _pass(f"Registered agent-beta on server2: {reg2}")

    # ------------------------------------------------------------------
    # 3. Send contract.proposed from agent-alpha to agent-beta
    # ------------------------------------------------------------------
    print("--- Sending contract.proposed ---")

    contract_payload = {
        "contract_id": "ct-001",
        "proposer": "agent-alpha",
        "terms": {"deliverable": "report", "deadline": "2025-12-31"},
    }

    send_result = client1.send(
        sender_id="agent-alpha",
        recipient_id="agent-beta",
        message_type="contract.proposed",
        payload=contract_payload,
    )
    assert send_result.get("ok") is True, f"Send failed: {send_result}"
    envelope_sent = send_result["envelope"]
    summary["agent_port_messages"].append(envelope_sent)
    _pass(f"Sent contract.proposed: envelope_id={envelope_sent.get('envelope_id')}")

    # ------------------------------------------------------------------
    # 4. Receive on agent-beta (server2) and verify
    # ------------------------------------------------------------------
    print("--- Receiving messages on agent-beta ---")

    time.sleep(0.1)  # allow async delivery
    recv_result = client2.receive("agent-beta")
    envelopes = recv_result.get("envelopes", [])
    assert len(envelopes) == 1, f"Expected 1 envelope, got {len(envelopes)}"
    envelope_recv = envelopes[0]
    summary["agent_port_messages"].append(envelope_recv)
    assert envelope_recv["message_type"] == "contract.proposed"
    assert envelope_recv["sender_id"] == "agent-alpha"
    assert envelope_recv["payload"]["contract_id"] == "ct-001"
    _pass(f"Received contract.proposed on agent-beta: envelope_id={envelope_recv.get('envelope_id')}")

    # ------------------------------------------------------------------
    # 5. Start AIDaemon and its HTTP server
    # ------------------------------------------------------------------
    print("--- Starting AIDaemon HTTP server ---")

    daemon = AIDaemon()
    daemon_http_server = AIDaemonHTTPServer(daemon=daemon, host="127.0.0.1", port=0)
    daemon_http_server.start()
    daemon_url = daemon_http_server.server_url
    print(f"  AIDaemon HTTP URL: {daemon_url}")

    daemon_client = AIDaemonHTTPClient(daemon_url)

    # Health check
    health = daemon_client.health()
    assert health.get("status") == "ok", f"Health check failed: {health}"
    _pass("AIDaemon HTTP health check passed")

    # ------------------------------------------------------------------
    # 6. Create intent over HTTP
    # ------------------------------------------------------------------
    print("--- Creating intent ---")

    intent_result = daemon_client.create_intent(
        owner="agent-alpha",
        goal="Complete the report deliverable",
        budget=100.0,
        metadata={"source": "http-mesh-demo"},
    )
    assert "intent_id" in intent_result, f"Intent creation failed: {intent_result}"
    intent_id = intent_result["intent_id"]
    summary["daemon_intents"].append(intent_result)
    _pass(f"Created intent: {intent_id}")

    # List intents
    list_intents = daemon_client.list_intents()
    assert list_intents.get("count", 0) >= 1, f"List intents failed: {list_intents}"
    _pass(f"Listed intents: count={list_intents.get('count')}")

    # ------------------------------------------------------------------
    # 7. Create capsule over HTTP
    # ------------------------------------------------------------------
    print("--- Creating capsule ---")

    capsule_result = daemon_client.create_capsule(
        owner="agent-alpha",
        title="Report draft v1",
        intent_id=intent_id,
        metadata={"format": "markdown"},
    )
    assert "capsule_id" in capsule_result, f"Capsule creation failed: {capsule_result}"
    summary["daemon_capsules"].append(capsule_result)
    _pass(f"Created capsule: {capsule_result.get('capsule_id')}")

    # ------------------------------------------------------------------
    # 8. Issue grant over HTTP
    # ------------------------------------------------------------------
    print("--- Issuing grant ---")

    grant_result = daemon_client.issue_grant(
        intent_id=intent_id,
        subject="agent-beta",
        adapter="filesystem",
        allowed_actions=["read", "write"],
    )
    assert "grant_id" in grant_result, f"Grant issuance failed: {grant_result}"
    summary["daemon_grants"].append(grant_result)
    _pass(f"Issued grant: {grant_result.get('grant_id')}")

    # ------------------------------------------------------------------
    # 9. Tick over HTTP
    # ------------------------------------------------------------------
    print("--- Ticking ---")

    tick_result = daemon_client.tick(intent_id=intent_id)
    summary["daemon_ticks"].append(tick_result)
    _pass(f"Tick result: {tick_result}")

    # ------------------------------------------------------------------
    # 10. Cleanup: stop servers
    # ------------------------------------------------------------------
    print("--- Stopping servers ---")

    daemon_http_server.stop()
    server2.stop()
    server1.stop()

    _pass("All servers stopped cleanly")

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    summary["pass_count"] = pass_count
    print("\n=== Demo Summary ===")
    print(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> int:
    """Entry point. Returns 0 on success, 1 on failure."""
    try:
        result = run_demo()
        print(f"\nDemo completed with {result['pass_count']} PASS lines.")
        return 0
    except Exception as e:
        print(f"Demo failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
