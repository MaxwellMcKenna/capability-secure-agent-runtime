"""
Private mesh customer scenario for AI-native substrate.

Simulates a private team or enterprise using the substrate without exposing
data to a central service. Nodes form a private mesh via signed agent cards,
exchange work capsules through encrypted agent ports, and enforce privacy
policies (secret/PII detection, data flow labels) before sending.

State transitions are explicit and recorded in the causal ledger.
All cross-peer operations require capability wallet grants.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple

from .agent_port import AgentPort, InProcessAgentTransport, SignedEnvelope
from .capability_wallet import CapabilityWallet
from .causal_ledger import CausalEvent, CausalLedger
from .data_flow_labels import (
    UNTRUSTED_CONTENT,
    DataFlowLabel,
    LabeledData,
    combine_labels,
)
from .peer_discovery import (
    AgentCard,
    PeerRegistry,
    create_card,
    verify_card,
)
from .privacy_policy import (
    PrivacyPolicyEngine,
    PolicyViolationError,
)
from .object_ref import make_object_ref

# ---------------------------------------------------------------------------
# State enums
# ---------------------------------------------------------------------------


class MeshNodeState(Enum):
    OFFLINE = "offline"
    ONLINE = "online"
    DISCOVERING = "discovering"
    READY = "ready"
    WORKING = "working"


class CapsuleWorkState(Enum):
    CREATED = "created"
    PRIVACY_CHECK_PASSED = "privacy_passed"
    PRIVACY_CHECK_FAILED = "privacy_failed"
    CAPABILITY_CHECK_PASSED = "capability_passed"
    CAPABILITY_CHECK_FAILED = "capability_failed"
    SENT = "sent"
    RECEIVED = "received"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Domain dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MeshCapsuleWorkRequest:
    """A single request to perform work on a private mesh."""
    request_id: str
    requester: str                     # node_id
    provider: str                      # node_id
    capsule_data: Dict[str, Any]
    label: Optional[DataFlowLabel] = field(default=None)
    grant_id: Optional[str] = None     # capability grant held by requester
    state: str = field(default=CapsuleWorkState.CREATED.value)
    policy_evidence: Dict[str, Any] = field(default_factory=dict)
    capability_evidence: Dict[str, Any] = field(default_factory=dict)
    work_result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@dataclass
class MeshScenarioResult:
    """Outcome of running a private mesh scenario."""
    scenario_id: str
    steps: List[Dict[str, Any]] = field(default_factory=list)
    final_states: Dict[str, MeshNodeState] = field(default_factory=dict)
    ledger_entries: List[CausalEvent] = field(default_factory=list)
    success: bool = False
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _json_safe(value: Any) -> Any:
    """Convert policy evidence into causal-ledger-safe primitives."""
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# MeshNode
# ---------------------------------------------------------------------------


class MeshNode:
    """
    A single node in a private AI-native mesh.

    Wraps a local agent port, capability wallet, causal ledger,
    privacy policy engine, and peer registry to form a secure,
    data-conscious participant in a private mesh.
    """

    def __init__(
        self,
        node_id: str,
        *,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        agent_port: AgentPort,
        peer_registry: PeerRegistry,
        privacy_policy: PrivacyPolicyEngine,
        mesh_secret: bytes,
    ) -> None:
        self.node_id = node_id
        self._wallet = wallet
        self._ledger = ledger
        self._agent_port = agent_port
        self._peer_registry = peer_registry
        self._privacy = privacy_policy
        self._mesh_secret = mesh_secret
        self._state = MeshNodeState.OFFLINE
        self._processed_requests: Set[str] = set()

        # Register this node's own identity in the agent port
        self._agent_port.register_agent(self.node_id, self._mesh_secret)

        # Publish own card into the registry (the registry must accept the card)
        card = create_card(
            agent_id=self.node_id,
            display_name=self.node_id,
            endpoint=f"local://{self.node_id}",
            capabilities=["mesh:private_work"],
            secret=self._mesh_secret,
        )
        self._peer_registry.publish_card(card)
        self._state = MeshNodeState.ONLINE

    @property
    def state(self) -> MeshNodeState:
        return self._state

    def discover_peers(self) -> List[str]:
        """Return ids of known peers in the mesh (excluding self)."""
        cards = self._peer_registry.list_cards()
        peers = [c.agent_id for c in cards if c.agent_id != self.node_id]
        self._state = MeshNodeState.READY
        return peers

    def request_work(
        self,
        provider_node_id: str,
        capsule_data: Dict[str, Any],
        grant_id: str,
    ) -> MeshCapsuleWorkRequest:
        """
        Initiate a work request for another node in the mesh.

        Steps:
        1. Assign data flow label to content.
        2. Run privacy policy checks (secrets/PII) and deny if unsafe.
        3. Authorize the action via wallet capability.
        4. Sign and send a work envelope.
        5. Record events in causal ledger.

        Returns a MeshCapsuleWorkRequest capturing the state.
        """
        request_id = _generate_id()
        state = CapsuleWorkState.CREATED
        evidence: Dict[str, Any] = {}

        # 1. Label content as untrusted (we treat all capsule content as untrusted by default)
        labeled = LabeledData(data=capsule_data, label=UNTRUSTED_CONTENT)

        # 2. Privacy checks
        privacy_result = self._privacy.check_all(
            text=str(capsule_data),
            actor=self.node_id,
        )
        privacy_evidence = _json_safe(privacy_result)
        if not privacy_result["overall_allowed"]:
            evidence["privacy"] = privacy_evidence
            state = CapsuleWorkState.PRIVACY_CHECK_FAILED
            error = f"Privacy policy blocked: {privacy_result['overall_reason']}"
            self._record_transition(
                request_id=request_id,
                from_state=CapsuleWorkState.CREATED.value,
                to_state=state.value,
                actor=self.node_id,
                error=error,
            )
            return MeshCapsuleWorkRequest(
                request_id=request_id,
                requester=self.node_id,
                provider=provider_node_id,
                capsule_data=capsule_data,
                label=labeled.label,
                grant_id=grant_id,
                state=state.value,
                policy_evidence=evidence,
                error=error,
            )
        evidence["privacy"] = privacy_evidence
        state = CapsuleWorkState.PRIVACY_CHECK_PASSED

        # 3. Capability check
        try:
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=AgentAction(kind="capsule:transfer", target_id=provider_node_id),
                adapter_name="mesh_node",
            )
            if not decision.allowed:
                evidence["capability"] = {"allowed": False, "reason": decision.reason}
                state = CapsuleWorkState.CAPABILITY_CHECK_FAILED
                error = f"Capability denied: {decision.reason}"
                self._record_transition(
                    request_id=request_id,
                    from_state=CapsuleWorkState.PRIVACY_CHECK_PASSED.value,
                    to_state=state.value,
                    actor=self.node_id,
                    error=error,
                )
                return MeshCapsuleWorkRequest(
                    request_id=request_id,
                    requester=self.node_id,
                    provider=provider_node_id,
                    capsule_data=capsule_data,
                    label=labeled.label,
                    grant_id=grant_id,
                    state=state.value,
                    policy_evidence=evidence,
                    error=error,
                )
            evidence["capability"] = {"grant_id": grant_id, "allowed": True}
        except Exception as e:
            evidence["capability"] = {"error": str(e)}
            state = CapsuleWorkState.CAPABILITY_CHECK_FAILED
            error = f"Capability check error: {e}"
            self._record_transition(
                request_id=request_id,
                from_state=CapsuleWorkState.PRIVACY_CHECK_PASSED.value,
                to_state=state.value,
                actor=self.node_id,
                error=error,
            )
            return MeshCapsuleWorkRequest(
                request_id=request_id,
                requester=self.node_id,
                provider=provider_node_id,
                capsule_data=capsule_data,
                label=labeled.label,
                grant_id=grant_id,
                state=state.value,
                policy_evidence=evidence,
                error=error,
            )

        state = CapsuleWorkState.CAPABILITY_CHECK_PASSED

        # 4. Send envelope
        try:
            envelope = self._agent_port.send(
                sender_id=self.node_id,
                recipient_id=provider_node_id,
                message_type="mesh.work_request",
                payload={
                    "request_id": request_id,
                    "capsule_data": capsule_data,
                    "label": labeled.label.value,
                    "grant_id": grant_id,
                },
            )
            evidence["envelope_id"] = envelope.envelope_id
            state = CapsuleWorkState.SENT
        except Exception as e:
            state = CapsuleWorkState.FAILED
            error = f"Failed to send envelope: {e}"
            self._record_transition(
                request_id=request_id,
                from_state=CapsuleWorkState.CAPABILITY_CHECK_PASSED.value,
                to_state=state.value,
                actor=self.node_id,
                error=error,
            )
            return MeshCapsuleWorkRequest(
                request_id=request_id,
                requester=self.node_id,
                provider=provider_node_id,
                capsule_data=capsule_data,
                label=labeled.label,
                grant_id=grant_id,
                state=state.value,
                policy_evidence=evidence,
                error=error,
            )

        # 5. Record success in ledger
        self._record_transition(
            request_id=request_id,
            from_state=CapsuleWorkState.CAPABILITY_CHECK_PASSED.value,
            to_state=state.value,
            actor=self.node_id,
            evidence=evidence,
        )

        return MeshCapsuleWorkRequest(
            request_id=request_id,
            requester=self.node_id,
            provider=provider_node_id,
            capsule_data=capsule_data,
            label=labeled.label,
            grant_id=grant_id,
            state=state.value,
            policy_evidence=evidence,
        )

    def handle_work_request(
        self,
    ) -> Optional[MeshCapsuleWorkRequest]:
        """
        Receive and process a pending work request envelope.

        Steps:
        1. Verify envelope signature from sender.
        2. Deduplicate already processed request IDs.
        3. (Optional) receiver privacy/capability checks.
        4. Simulate work (just echo content with status).
        5. Send response envelope.
        6. Record in ledger.

        Returns a MeshCapsuleWorkRequest reflecting the outcome, or None.
        """
        # Only process if state allows (READY/WORKING)
        if self._state not in (MeshNodeState.READY, MeshNodeState.WORKING):
            return None

        # Receive verified envelopes
        envelopes = self._agent_port.receive_verified(self.node_id)
        for env in envelopes:
            if env.message_type != "mesh.work_request":
                continue

            payload = env.payload
            request_id = payload.get("request_id", "")
            requester = env.sender_id
            capsule_data = payload.get("capsule_data", {})
            label_str = payload.get("label", UNTRUSTED_CONTENT.value)
            label = DataFlowLabel(label_str)

            # 2. Deduplication
            if request_id in self._processed_requests:
                continue  # already handled

            self._processed_requests.add(request_id)

            # 3. Optional: receiver privacy policy check on incoming data
            privacy_result = self._privacy.check_all(
                text=str(capsule_data),
                actor=self.node_id,
            )
            privacy_evidence = _json_safe(privacy_result)
            if not privacy_result["overall_allowed"]:
                state = CapsuleWorkState.REJECTED
                error = f"Receiver privacy policy rejected: {privacy_result['overall_reason']}"
                self._record_transition(
                    request_id=request_id,
                    from_state=CapsuleWorkState.RECEIVED.value,
                    to_state=state.value,
                    actor=self.node_id,
                    error=error,
                )
                # Send rejection response
                self._agent_port.send(
                    sender_id=self.node_id,
                    recipient_id=requester,
                    message_type="mesh.work_response",
                    payload={
                        "request_id": request_id,
                        "accepted": False,
                        "reason": error,
                    },
                )
                return MeshCapsuleWorkRequest(
                    request_id=request_id,
                    requester=requester,
                    provider=self.node_id,
                    capsule_data=capsule_data,
                    label=label,
                    state=state.value,
                    error=error,
                    policy_evidence={"privacy": privacy_evidence},
                )

            # 4. Simulate work: compute a simple result
            work_result = {"status": "completed", "content": capsule_data}
            # Combine incoming label with our own trusted control
            combined_label = combine_labels(label, DataFlowLabel("trusted:control"))

            # Mark as accepted
            state = CapsuleWorkState.ACCEPTED

            # 5. Record in ledger
            self._record_transition(
                request_id=request_id,
                from_state=CapsuleWorkState.RECEIVED.value,
                to_state=state.value,
                actor=self.node_id,
                evidence={"combined_label": combined_label.value},
            )

            # 6. Send acceptance/response
            self._agent_port.send(
                sender_id=self.node_id,
                recipient_id=requester,
                message_type="mesh.work_response",
                payload={
                    "request_id": request_id,
                    "accepted": True,
                    "result": work_result,
                    "label": combined_label.value,
                },
            )

            return MeshCapsuleWorkRequest(
                request_id=request_id,
                requester=requester,
                provider=self.node_id,
                capsule_data=capsule_data,
                label=label,
                state=state.value,
                work_result=work_result,
                policy_evidence={"privacy": privacy_evidence},
            )

        return None

    def _record_transition(
        self,
        request_id: str,
        from_state: str,
        to_state: str,
        actor: str,
        error: Optional[str] = None,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append a state transition event to the causal ledger."""
        event_data = {
            "request_id": request_id,
            "from_state": from_state,
            "to_state": to_state,
            "error": error,
            "actor": actor,
        }
        self._ledger.append(
            event_type="private_mesh.work_request.transition",
            actor_id=actor,
            intent_id=request_id,
            object_ref=make_object_ref("capsule", request_id),
            authority_ref=make_object_ref("capability", f"grant-{request_id}"),
            evidence=evidence or {},
            before_state={"state": from_state},
            after_state={"state": to_state},
            verifier="",
            passed=True,
            metadata=event_data,
        )


# ---------------------------------------------------------------------------
# Minimal Action stub (to avoid importing agent_action)
# ---------------------------------------------------------------------------


@dataclass
class AgentAction:
    kind: str
    target_id: str
    payload: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------


class PrivateMeshScenario:
    """
    Sets up and runs an end-to-end private mesh work exchange.
    """

    def __init__(
        self,
        *,
        transport_for_ports: Optional[InProcessAgentTransport] = None,
        db_path: str = ":memory:",
    ) -> None:
        self._transport = transport_for_ports or InProcessAgentTransport()
        self._db_path = db_path

    def run(
        self,
        requester_id: str = "alice",
        provider_id: str = "bob",
    ) -> MeshScenarioResult:
        """Execute the private mesh capsule transfer scenario."""
        scenario_id = _generate_id()
        steps: List[Dict[str, Any]] = []
        mesh_secret = b"private-mesh-secret-32-bytes-ok!"[:32]

        # Build shared infrastructure
        peer_registry = PeerRegistry(db_path=self._db_path, secret=mesh_secret)
        shared_transport = self._transport
        shared_port = AgentPort(transport=shared_transport)

        # Create nodes
        alice = self._build_node(
            node_id=requester_id,
            mesh_secret=mesh_secret,
            agent_port=shared_port,
            peer_registry=peer_registry,
        )
        bob = self._build_node(
            node_id=provider_id,
            mesh_secret=mesh_secret,
            agent_port=shared_port,
            peer_registry=peer_registry,
        )

        steps.append({"step": "nodes_created", "nodes": [requester_id, provider_id]})

        # Discover peers (both see each other)
        alice_peers = alice.discover_peers()
        bob_peers = bob.discover_peers()
        if provider_id not in alice_peers:
            return MeshScenarioResult(
                scenario_id=scenario_id,
                steps=steps,
                final_states={requester_id: alice.state, provider_id: bob.state},
                success=False,
                error="Alice could not discover Bob",
            )
        steps.append({"step": "peers_discovered", "alice_peers": alice_peers, "bob_peers": bob_peers})

        # Issue a capability grant for Alice to transfer a capsule
        grant = alice._wallet.issue_for_intent(
            intent_id="scenario",
            subject=requester_id,
            allowed_actions=["capsule:transfer"],
            ttl_seconds=600,
        )
        steps.append({"step": "grant_issued", "grant_id": grant.grant_id})

        # Prepare capsule data (fake work payload)
        capsule_data = {"doc": "hello from alice", "value": 42}
        steps.append({"step": "capsule_prepared", "data": capsule_data})

        # Alice requests work from Bob
        request = alice.request_work(
            provider_node_id=provider_id,
            capsule_data=capsule_data,
            grant_id=grant.grant_id,
        )
        steps.append({
            "step": "work_requested",
            "request_state": request.state,
            "error": request.error,
        })

        if request.state != CapsuleWorkState.SENT.value:
            return MeshScenarioResult(
                scenario_id=scenario_id,
                steps=steps,
                final_states={requester_id: alice.state, provider_id: bob.state},
                success=False,
                error=f"Work request did not reach SENT: {request.state}",
            )

        # Bob handles the work
        bob._state = MeshNodeState.WORKING
        result = bob.handle_work_request()
        bob._state = MeshNodeState.READY

        if result is None:
            return MeshScenarioResult(
                scenario_id=scenario_id,
                steps=steps,
                final_states={requester_id: alice.state, provider_id: bob.state},
                success=False,
                error="Bob did not produce a work result",
            )

        steps.append({
            "step": "work_handled",
            "result_state": result.state,
            "work_result": result.work_result,
        })

        if result.state != CapsuleWorkState.ACCEPTED.value:
            return MeshScenarioResult(
                scenario_id=scenario_id,
                steps=steps,
                final_states={requester_id: alice.state, provider_id: bob.state},
                success=False,
                error=f"Work rejected: {result.error}",
            )

        # Collect ledger entries from both nodes
        ledger_entries = list(alice._ledger.replay()) + list(bob._ledger.replay())
        steps.append({"step": "ledger_entries_collected", "count": len(ledger_entries)})

        return MeshScenarioResult(
            scenario_id=scenario_id,
            steps=steps,
            final_states={requester_id: alice.state, provider_id: bob.state},
            ledger_entries=ledger_entries,
            success=True,
        )

    def _build_node(
        self,
        node_id: str,
        mesh_secret: bytes,
        agent_port: AgentPort,
        peer_registry: PeerRegistry,
    ) -> MeshNode:
        wallet = CapabilityWallet(db_path=self._db_path)
        ledger = CausalLedger(db_path=self._db_path)
        privacy = PrivacyPolicyEngine(db_path=self._db_path)
        return MeshNode(
            node_id=node_id,
            wallet=wallet,
            ledger=ledger,
            agent_port=agent_port,
            peer_registry=peer_registry,
            privacy_policy=privacy,
            mesh_secret=mesh_secret,
        )
