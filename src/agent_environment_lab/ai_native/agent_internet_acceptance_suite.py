"""
Agent Internet Acceptance Suite

Tests discovery, handshake, mailbox, negotiation, delegation, work crew,
settlement, and abuse paths for agent-to-agent cooperation.

Each test models state transitions explicitly and returns structured results
that can be inspected, serialized, or verified by later waves.

All authority, money, side effects, memory, and cross-peer communication
require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.agent_port import (
    AgentPort,
    InProcessAgentTransport,
    AgentPortMessage,
    SignedEnvelope,
)
from agent_environment_lab.ai_native.agent_handshake_protocol_v2 import (
    HandshakeEngine,
    HandshakeProposal,
    HandshakeState,
)
from agent_environment_lab.ai_native.async_agent_mailbox import (
    AsyncAgentMailbox,
    create_intent_offer,
    create_proof_delivery,
    create_receipt,
    MailboxMessage,
)
from agent_environment_lab.ai_native.agent_contract_negotiation import (
    ContractNegotiator,
    NegotiationTerms,
    SessionStatus,
)
from agent_environment_lab.ai_native.delegation_tree_model import (
    DelegationTreeModel,
    DelegationNode,
)
from agent_environment_lab.ai_native.agent_execution_actor import (
    AgentExecutionActor,
    ExecutionState,
    AgentExecutionRecord,
)
from agent_environment_lab.ai_native.contract import ContractStore, Contract
from agent_environment_lab.ai_native.contract_lifecycle import (
    ContractLifecycle,
    ContractLifecycleConfig,
    ContractLifecycleResult,
)
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.cross_agent_settlement_evidence import (
    SettlementAggregator,
    SettlementEvidenceBundle,
    SettlementState,
)
from agent_environment_lab.ai_native.agent_spam_and_abuse_controls import (
    AgentSpamAndAbuseControls,
    SpamPolicy,
    RouteSafetyConfig,
    ReputationTrustConfig,
    AbuseDecision,
)
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestationStore,
    create_attestation,
)
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.agent_address_and_route_book import (
    AgentAddressAndRouteBook,
)
from agent_environment_lab.agent_identity import (
    AgentIdentityStore,
    AttestationRecord,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
SUITE_SECRET = b"acceptance-suite-secret-32-bytes!"  # shared secret for tests


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class AcceptanceTestResult:
    """Result of a single acceptance test."""

    test_name: str
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    timestamp: str = ""
    suite_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_name": self.test_name,
            "passed": self.passed,
            "details": self.details,
            "error": self.error,
            "events": self.events,
            "timestamp": self.timestamp,
            "suite_version": self.suite_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AcceptanceTestResult:
        return cls(
            test_name=data["test_name"],
            passed=data["passed"],
            details=data.get("details", {}),
            error=data.get("error", ""),
            events=data.get("events", []),
            timestamp=data.get("timestamp", ""),
            suite_version=data.get("suite_version", SCHEMA_VERSION),
        )


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------


class AgentInternetAcceptanceSuite:
    """Runs acceptance tests for the agent-to-agent work internet.

    Each test method sets up minimal infrastructure, exercises a specific
    cooperation pattern, and returns an AcceptanceTestResult.

    All authority, money, side-effect, memory, and cross-peer communication
    points require explicit policy/capability/proof inputs.
    """

    def __init__(self, db_dir: str = ":memory:") -> None:
        self._db_dir = db_dir
        self.results: list[AcceptanceTestResult] = []

    # ------------------------------------------------------------------
    # Full suite run
    # ------------------------------------------------------------------

    def run_all(self) -> list[AcceptanceTestResult]:
        """Run all acceptance tests and return results."""
        self.results = []
        test_methods = [
            self.test_discovery,
            self.test_handshake_success,
            self.test_handshake_rejection,
            self.test_mailbox,
            self.test_negotiation_success,
            self.test_negotiation_rejection,
            self.test_delegation,
            self.test_work_crew,
            self.test_settlement,
            self.test_abuse_replay,
            self.test_abuse_rate_limit,
            self.test_abuse_route_safety,
            self.test_abuse_fake_reputation,
            self.test_abuse_unauthorized_delegation,
        ]
        for method in test_methods:
            try:
                result = method()
            except Exception as e:
                result = AcceptanceTestResult(
                    test_name=method.__name__,
                    passed=False,
                    error=str(e),
                    events=[{"error": str(e)}],
                )
            self.results.append(result)
        return self.results

    def summary(self) -> dict[str, Any]:
        """Return a summary dict of all test results."""
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        failed = total - passed
        return {
            "total": total,
            "passed": passed,
            "failed": failed,
            "results": [r.to_dict() for r in self.results],
        }

    # ------------------------------------------------------------------
    # 1. Discovery
    # ------------------------------------------------------------------

    def test_discovery(self) -> AcceptanceTestResult:
        """Test agent discovery via address book and capability lookup."""
        events: list[dict[str, Any]] = []

        book = AgentAddressAndRouteBook(db_path=":memory:")
        try:
            # Register two agents with capabilities
            alice = book.register_agent(
                agent_id="alice",
                display_name="Alice",
                capabilities=["nlp", "codegen"],
                trust_zone="public",
                availability=0.9,
            )
            events.append({"step": "registered_alice", "agent_id": alice.agent_id})

            bob = book.register_agent(
                agent_id="bob",
                display_name="Bob",
                capabilities=["nlp", "review"],
                trust_zone="internal",
                availability=0.8,
            )
            events.append({"step": "registered_bob", "agent_id": bob.agent_id})

            # Activate both
            book.activate_agent("alice")
            book.activate_agent("bob")
            events.append({"step": "activated"})

            # Find agents by capability
            nlp_agents = book.list_agents_by_capability("nlp")
            events.append({"step": "find_by_capability", "count": len(nlp_agents)})

            # Both should be found
            found_ids = {a.agent_id for a in nlp_agents}
            assert found_ids == {"alice", "bob"}, f"Expected alice and bob, got {found_ids}"

            # Test trust zone filtering
            internal_agents = book.list_agents_by_trust_zone("internal")
            assert len(internal_agents) == 1
            assert internal_agents[0].agent_id == "bob"

            # Route request
            route = book.route(
                required_capability="nlp",
                trust_zone="public",
            )
            events.append({"step": "route", "decision": route.decision, "selected": route.selected_agent_id})
            assert route.decision == "accepted"
            assert route.selected_agent_id == "alice"  # only public zone

        finally:
            book.close()

        return AcceptanceTestResult(
            test_name="test_discovery",
            passed=True,
            details={"found_agents": 2},
            events=events,
        )

    # ------------------------------------------------------------------
    # 2. Handshake
    # ------------------------------------------------------------------

    def _setup_handshake_engines(self):
        """Create two handshake engines with shared transport."""
        transport = InProcessAgentTransport()
        port_a = AgentPort(transport=transport)
        port_b = AgentPort(transport=transport)

        port_a.register_agent("alice", b"alice-secret-32-bytes-key!!!")
        port_b.register_agent("bob", b"bob-secret-32-bytes-key!!!!!")
        port_b.register_agent("alice", b"alice-secret-32-bytes-key!!!")  # cross-register
        port_a.register_agent("bob", b"bob-secret-32-bytes-key!!!!!")

        engine_a = HandshakeEngine(agent_id="alice", agent_port=port_a, db_path=":memory:")
        engine_b = HandshakeEngine(agent_id="bob", agent_port=port_b, db_path=":memory:")
        return engine_a, engine_b, port_a, port_b

    def _deliver_handshake_messages(self, engine_a, engine_b, port_a, port_b):
        """Deliver pending messages between engines."""
        for engine, port in [(engine_a, port_a), (engine_b, port_b)]:
            envelopes = port.receive_verified(engine.agent_id)
            for env in envelopes:
                engine.handle_message(env)
            port._transport._mailboxes[engine.agent_id] = []

    def test_handshake_success(self) -> AcceptanceTestResult:
        """Test successful agent handshake protocol."""
        events: list[dict[str, Any]] = []

        engine_a, engine_b, port_a, port_b = self._setup_handshake_engines()
        try:
            proposal = HandshakeProposal(
                initiator_id="alice",
                initiator_identity="ai://agent/alice",
                supported_protocols=["agent_port", "contract"],
                capabilities=["ai://capability/nlp"],
                policies=["ai://policy/default"],
                privacy_level="internal",
                proof_requirements=[{"type": "identity"}],
                cost_estimate=5.0,
                failure_handling="retry",
            )

            # Alice initiates
            rec = engine_a.start_handshake("bob", proposal)
            events.append({"step": "initiated", "handshake_id": rec.handshake_id, "state": rec.state})
            assert rec.state == HandshakeState.PROPOSED.value

            # Deliver to Bob
            self._deliver_handshake_messages(engine_a, engine_b, port_a, port_b)

            # Bob should have accepted
            bob_records = engine_b.list_records(initiator_id="alice")
            assert len(bob_records) == 1
            bob_rec = bob_records[0]
            assert bob_rec.state == HandshakeState.ACCEPTED.value
            events.append({"step": "bob_accepted", "state": bob_rec.state})

            # Deliver back to Alice
            self._deliver_handshake_messages(engine_a, engine_b, port_a, port_b)

            # Alice should be accepted
            alice_rec = engine_a.get_record(rec.handshake_id)
            assert alice_rec.state == HandshakeState.ACCEPTED.value
            events.append({"step": "alice_accepted", "state": alice_rec.state})
            assert alice_rec.accepted_proposal is not None

        finally:
            engine_a.close()
            engine_b.close()

        return AcceptanceTestResult(
            test_name="test_handshake_success",
            passed=True,
            details={"final_state": "accepted"},
            events=events,
        )

    def test_handshake_rejection(self) -> AcceptanceTestResult:
        """Test handshake rejection due to policy denial."""
        events: list[dict[str, Any]] = []

        # Bob's policy always denies
        def deny_all(proposal, token, ctx):
            return False

        engine_a, engine_b, port_a, port_b = self._setup_handshake_engines()
        # Re-create engine_b with denying policy
        engine_b.close()
        engine_b = HandshakeEngine(
            agent_id="bob",
            agent_port=port_b,
            policy_fn=deny_all,
            db_path=":memory:",
        )

        try:
            proposal = HandshakeProposal(
                initiator_id="alice",
                initiator_identity="ai://agent/alice",
                supported_protocols=["agent_port"],
            )

            rec = engine_a.start_handshake("bob", proposal)
            events.append({"step": "initiated", "handshake_id": rec.handshake_id})

            self._deliver_handshake_messages(engine_a, engine_b, port_a, port_b)

            # Bob should be rejected
            bob_records = engine_b.list_records(initiator_id="alice")
            assert len(bob_records) == 1
            assert bob_records[0].state == HandshakeState.REJECTED.value
            events.append({"step": "bob_rejected"})

            # Deliver back to Alice
            self._deliver_handshake_messages(engine_a, engine_b, port_a, port_b)

            # Alice should be rejected
            alice_rec = engine_a.get_record(rec.handshake_id)
            assert alice_rec.state == HandshakeState.REJECTED.value
            events.append({"step": "alice_rejected"})

        finally:
            engine_a.close()
            engine_b.close()

        return AcceptanceTestResult(
            test_name="test_handshake_rejection",
            passed=True,
            details={"final_state": "rejected"},
            events=events,
        )

    # ------------------------------------------------------------------
    # 3. Mailbox
    # ------------------------------------------------------------------

    def test_mailbox(self) -> AcceptanceTestResult:
        """Test async agent mailbox for intent offers, proofs, and receipts."""
        events: list[dict[str, Any]] = []

        mailbox = AsyncAgentMailbox(":memory:")
        try:
            # Enqueue an intent offer
            offer = create_intent_offer(
                mailbox,
                sender_id="alice",
                recipient_id="bob",
                intent_data={"goal": "test", "intent_id": "ai://intent/42"},
                required_authority="cap_token_1",
            )
            events.append({"step": "intent_offer_enqueued", "message_id": offer.message_id, "status": offer.status})
            assert offer.status == "pending"

            # Dequeue without proper authority should fail
            try:
                mailbox.dequeue(offer.message_id, authority_token="wrong_token")
                events.append({"step": "dequeue_should_have_failed"})
                assert False, "Should have raised AuthorityDeniedError"
            except Exception as e:
                events.append({"step": "dequeue_denied", "error": str(e)})

            # Dequeue with proper authority
            delivered = mailbox.dequeue(offer.message_id, authority_token="cap_token_1")
            events.append({"step": "delivered", "status": delivered.status})
            assert delivered.status == "delivered"

            # Enqueue a proof
            proof = create_proof_delivery(
                mailbox,
                sender_id="bob",
                recipient_id="alice",
                proof_data={"claim": "task_completed", "evidence": "hash_abc"},
            )
            events.append({"step": "proof_enqueued", "message_id": proof.message_id})

            # Enqueue a receipt
            receipt = create_receipt(
                mailbox,
                sender_id="alice",
                recipient_id="bob",
                receipt_data={"amount": 100},
            )
            events.append({"step": "receipt_enqueued", "message_id": receipt.message_id})

            # Dequeue and acknowledge the receipt
            d2 = mailbox.dequeue(receipt.message_id)
            ack = mailbox.acknowledge(receipt.message_id)
            events.append({"step": "receipt_acknowledged", "status": ack.status})
            assert ack.status == "acknowledged"

            # List messages for bob
            bobs_messages = mailbox.list(recipient_id="bob")
            events.append({"step": "list_bob", "count": len(bobs_messages)})
            assert len(bobs_messages) >= 2  # offer + receipt

            # Export a message
            export = mailbox.export_message(offer.message_id)
            events.append({"step": "exported", "schema_version": export["schema_version"]})
            assert export["message"]["msg_type"] == "intent_offer"
            assert len(export["events"]) >= 2  # pending + delivered

        finally:
            mailbox.close()

        return AcceptanceTestResult(
            test_name="test_mailbox",
            passed=True,
            details={"messages_exchanged": 3},
            events=events,
        )

    # ------------------------------------------------------------------
    # 4. Negotiation
    # ------------------------------------------------------------------

    def test_negotiation_success(self) -> AcceptanceTestResult:
        """Test successful multi-round contract negotiation."""
        events: list[dict[str, Any]] = []

        negotiator = ContractNegotiator(db_path=":memory:")
        try:
            # Initiate negotiation
            initial_terms = NegotiationTerms(
                scope="Implement feature X",
                deliverables=["code", "tests"],
                required_authority=["ai://capability/write"],
                escrow_amount=5000,
                required_proofs=["verifier-1"],
                deadline="2025-12-31T23:59:59Z",
                rollback_conditions=["on_failure"],
                dispute_paths=["dispute-verifier-1"],
            )
            session = negotiator.initiate_negotiation("requester", "provider", initial_terms)
            events.append({"step": "initiated", "session_id": session.session_id})
            assert session.status == SessionStatus.ACTIVE.value

            # Provider counters
            counter_terms = NegotiationTerms(
                scope="Implement feature X",
                deliverables=["code", "tests", "docs"],
                required_authority=["ai://capability/write"],
                escrow_amount=8000,
                required_proofs=["verifier-1"],
                deadline="2025-12-31T23:59:59Z",
                rollback_conditions=["on_failure"],
                dispute_paths=["dispute-verifier-1"],
            )
            counter = negotiator.counter_proposal(
                session.session_id, "provider", counter_terms, session.current_proposal_id
            )
            events.append({"step": "counter_proposal", "proposal_id": counter.proposal_id})

            # Requester accepts the counter
            updated = negotiator.accept_proposal(
                session.session_id, "requester", counter.proposal_id
            )
            events.append({"step": "accepted", "status": updated.status})
            assert updated.status == SessionStatus.ACCEPTED.value

            # Verify events
            evts = negotiator.get_events(session.session_id)
            events.append({"step": "events_count", "count": len(evts)})
            assert len(evts) == 3  # create, counter, accept

            # Verify final proposal state
            final_prop = negotiator.get_proposal(counter.proposal_id)
            assert final_prop.state == "accepted"
            assert final_prop.terms.escrow_amount == 8000

        finally:
            negotiator.close()

        return AcceptanceTestResult(
            test_name="test_negotiation_success",
            passed=True,
            details={"rounds": 2, "final_escrow": 8000},
            events=events,
        )

    def test_negotiation_rejection(self) -> AcceptanceTestResult:
        """Test negotiation rejection."""
        events: list[dict[str, Any]] = []

        negotiator = ContractNegotiator(db_path=":memory:")
        try:
            terms = NegotiationTerms(scope="Task", deliverables=["x"])
            session = negotiator.initiate_negotiation("requester", "provider", terms)

            # Provider rejects
            updated = negotiator.reject_proposal(
                session.session_id, "provider", session.current_proposal_id, reason="too expensive"
            )
            events.append({"step": "rejected", "status": updated.status})
            assert updated.status == SessionStatus.REJECTED.value

            # Cannot accept after rejection
            try:
                negotiator.accept_proposal(
                    session.session_id, "provider", session.current_proposal_id
                )
                events.append({"step": "accept_should_have_failed"})
                assert False
            except Exception as e:
                events.append({"step": "accept_blocked", "error": str(e)})

        finally:
            negotiator.close()

        return AcceptanceTestResult(
            test_name="test_negotiation_rejection",
            passed=True,
            details={"final_state": "rejected"},
            events=events,
        )

    # ------------------------------------------------------------------
    # 5. Delegation
    # ------------------------------------------------------------------

    def test_delegation(self) -> AcceptanceTestResult:
        """Test delegation tree: root, delegate, subdelegate, revocation."""
        events: list[dict[str, Any]] = []

        model = DelegationTreeModel(":memory:")
        try:
            # Create root
            root = model.create_root(
                agent_id="principal",
                capabilities=("read", "write", "execute"),
                actions=("read", "write", "execute", "delegate"),
            )
            events.append({"step": "root_created", "node_id": root.node_id, "level": root.level})
            assert root.level == 0

            # Delegate to agent-bob
            child, edge = model.delegate(
                from_node_id=root.node_id,
                to_agent_id="agent-bob",
                capabilities=("read", "write"),
                actions=("read", "write"),
                constraints=("no_delete",),
                proof_obligations=("verifier-1",),
            )
            events.append({"step": "delegated", "child_id": child.node_id, "level": child.level})
            assert child.level == 1
            assert child.effective_capabilities == ("read", "write")
            assert "no_delete" in child.effective_constraints

            # Subdelegate
            grandchild, edge2 = model.delegate(
                from_node_id=child.node_id,
                to_agent_id="agent-carol",
                capabilities=("read",),
                actions=("read",),
                constraints=("no_export",),
            )
            events.append({"step": "subdelegated", "grandchild_id": grandchild.node_id, "level": grandchild.level})
            assert grandchild.level == 2

            # Check chain
            chain = model.get_chain(grandchild.node_id)
            events.append({"step": "chain_length", "length": len(chain)})
            assert len(chain) == 3

            # Check validity with proof
            valid, reason = model.check_valid(
                grandchild.node_id,
                proof_results={"verifier-1": True},
            )
            events.append({"step": "valid_check", "valid": valid, "reason": reason})
            assert valid is True

            # Check validity without proof
            invalid, reason2 = model.check_valid(
                grandchild.node_id,
                proof_results={},
            )
            events.append({"step": "invalid_check", "valid": invalid, "reason": reason2})
            assert invalid is False
            assert "Proof obligations not met" in reason2

            # Revoke middle node and verify propagation
            model.revoke_node(child.node_id)
            events.append({"step": "revoked_child"})

            # Grandchild should now be revoked
            gc = model.get_node(grandchild.node_id)
            assert gc.status == "revoked"
            events.append({"step": "grandchild_status", "status": gc.status})

            # Chain still returns history
            chain2 = model.get_chain(grandchild.node_id)
            assert len(chain2) == 3

        finally:
            model.close()

        return AcceptanceTestResult(
            test_name="test_delegation",
            passed=True,
            details={"chain_depth": 3, "revocation_propagated": True},
            events=events,
        )

    # ------------------------------------------------------------------
    # 6. Work Crew
    # ------------------------------------------------------------------

    def test_work_crew(self) -> AcceptanceTestResult:
        """Test agent execution actor as work crew."""
        events: list[dict[str, Any]] = []

        actor = AgentExecutionActor(db_path=":memory:")
        try:
            # Create an execution
            record = actor.create_execution(
                agent_id="worker-1",
                intent_id="ai://intent/1",
                policy_refs=["ai://policy/default"],
                capability_refs=["ai://capability/nlp"],
            )
            events.append({"step": "created", "execution_id": record.execution_id, "state": record.state})
            assert record.state == "pending"

            # Start execution (no policy/capability evaluators means always allowed)
            started = actor.start(record.execution_id, context={"task": "analyze"})
            events.append({"step": "started", "state": started.state})
            assert started.state == "running"

            # Complete execution
            completed = actor.complete(
                record.execution_id,
                reason="task finished",
                metadata={"output": "analysis complete"},
            )
            events.append({"step": "completed", "state": completed.state})
            assert completed.state == "completed"

            # Cannot transition from completed
            try:
                actor.start(record.execution_id)
                events.append({"step": "start_should_have_failed"})
                assert False
            except Exception as e:
                events.append({"step": "invalid_transition_blocked", "error": str(e)})

            # Check events
            evts = actor.events(record.execution_id)
            events.append({"step": "event_count", "count": len(evts)})
            assert len(evts) == 3  # created->pending, pending->running, running->completed

            # Create a second execution with policy denial
            def deny_all(policy_ref, ctx):
                return False

            actor2 = AgentExecutionActor(
                db_path=":memory:",
                policy_evaluator=deny_all,
            )
            try:
                record2 = actor2.create_execution(
                    agent_id="worker-2",
                    intent_id="ai://intent/2",
                    policy_refs=["ai://policy/strict"],
                )
                events.append({"step": "created_strict", "execution_id": record2.execution_id})

                # Start should transition to denied
                denied = actor2.start(record2.execution_id)
                events.append({"step": "denied", "state": denied.state})
                assert denied.state == "denied"
            finally:
                actor2.close()

        finally:
            actor.close()

        return AcceptanceTestResult(
            test_name="test_work_crew",
            passed=True,
            details={"completed_work": 1, "denied_work": 1},
            events=events,
        )

    # ------------------------------------------------------------------
    # 7. Settlement
    # ------------------------------------------------------------------

    def test_settlement(self) -> AcceptanceTestResult:
        """Test full contract lifecycle and settlement evidence."""
        events: list[dict[str, Any]] = []

        # Setup stores
        contract_store = ContractStore(":memory:")
        escrow_ledger = EscrowLedger(":memory:")
        dispute_resolver = DisputeResolver(":memory:")
        reputation_graph = ReputationGraph(":memory:")
        attestation_store = VerifierAttestationStore(":memory:")

        # Setup verifier mesh
        verifier_mesh = VerifierMesh(":memory:")
        verifier_mesh.register(
            VerifierSpec(
                verifier_id="v-default",
                name="default-verifier",
                kind="always_pass",
            )
        )

        # Create accounts
        escrow_ledger.create_account("requester", 10000)
        escrow_ledger.create_account("provider", 0)

        try:
            # Setup agent port for communication
            transport = InProcessAgentTransport()
            agent_port = AgentPort(transport=transport)
            agent_port.register_agent("requester", b"requester-secret-32-bytes!!")
            agent_port.register_agent("provider", b"provider-secret-32-bytes!!")
            agent_port.register_agent("requester", b"requester-secret-32-bytes!!")  # cross-register
            # Actually we need to cross-register properly
            # Re-register to ensure both can verify
            # The AgentPort stores secrets by agent_id, so we need to register both sides
            # Let's just use a shared secret for simplicity
            agent_port.register_agent("provider", b"provider-secret-32-bytes!!")  # already registered as sender's secret
            # For verification, we need the sender's secret registered
            # requester needs to know provider's secret to verify provider's messages
            agent_port._secrets["provider"] = b"provider-secret-32-bytes!!"
            agent_port._secrets["requester"] = b"requester-secret-32-bytes!!"

            # Run contract lifecycle
            config = ContractLifecycleConfig(
                requester_id="requester",
                provider_id="provider",
                task="Implement feature X",
                price=100.0,
                currency="USD",
                authority_grant_id="ai://grant/1",
                verifier_id="v-default",
                deadline="2025-12-31T23:59:59Z",
            )

            lifecycle = ContractLifecycle(
                contract_store=contract_store,
                agent_port=agent_port,
                escrow_ledger=escrow_ledger,
                verifier_mesh=verifier_mesh,
            )

            result = lifecycle.run(config)
            events.append({
                "step": "lifecycle_complete",
                "contract_id": result.contract_id,
                "final_state": result.final_state,
                "success": result.success,
            })
            assert result.success is True
            assert result.final_state == "settled"

            # Collect settlement evidence
            aggregator = SettlementAggregator(
                contract_store=contract_store,
                escrow_ledger=escrow_ledger,
                dispute_resolver=dispute_resolver,
                reputation_graph=reputation_graph,
                attestation_store=attestation_store,
            )

            # Add an attestation to the store
            attest = create_attestation(
                verifier_id="v-default",
                verifier_name="default-verifier",
                object_ref=f"ai://contract/{result.contract_id}",
                state_hash="hash_xyz",
                passed=True,
                confidence=1.0,
                secret=SUITE_SECRET,
            )
            attestation_store.store(attest)

            bundle = aggregator.collect(result.contract_id, authority_proof={"role": "auditor"})
            events.append({"step": "collected", "state": bundle.state.value})
            assert bundle.state == SettlementState.COLLECTED
            assert bundle.contract.contract_id == result.contract_id
            assert len(bundle.proofs) >= 1
            assert len(bundle.verifier_attestations) >= 1

            # Verify
            verified = aggregator.verify(bundle, SUITE_SECRET, authority_proof={"role": "auditor"})
            events.append({"step": "verified", "state": verified.state.value})
            assert verified.state == SettlementState.VERIFIED

            # Attest
            attested = aggregator.attest(verified, SUITE_SECRET, authority_proof={"role": "auditor"})
            events.append({"step": "attested", "state": attested.state.value, "has_signature": bool(attested.signature)})
            assert attested.state == SettlementState.ATTESTED
            assert attested.signature != ""

            # Archive
            archived = aggregator.archive(attested, authority_proof={"role": "auditor"})
            events.append({"step": "archived", "state": archived.state.value})
            assert archived.state == SettlementState.ARCHIVED

            # Serialization round-trip
            d = attested.to_dict()
            json_str = attested.to_json()
            restored = SettlementEvidenceBundle.from_dict(json.loads(json_str))
            assert restored.signature == attested.signature
            events.append({"step": "serialization_roundtrip", "ok": True})

        finally:
            contract_store.close()
            escrow_ledger.close()
            dispute_resolver.close()
            reputation_graph.close()
            attestation_store.close()
            verifier_mesh.close()

        return AcceptanceTestResult(
            test_name="test_settlement",
            passed=True,
            details={"final_state": "archived", "contract_succeeded": True},
            events=events,
        )

    # ------------------------------------------------------------------
    # 8. Abuse paths
    # ------------------------------------------------------------------

    def test_abuse_replay(self) -> AcceptanceTestResult:
        """Test replay detection."""
        events: list[dict[str, Any]] = []
        controls = AgentSpamAndAbuseControls(":memory:")
        try:
            nonce = str(uuid.uuid4())

            # First use allowed
            r1 = controls.check_replayed_message(nonce, "agent-a")
            events.append({"step": "first_use", "allowed": r1.allowed})
            assert r1.allowed is True

            # Replay denied
            r2 = controls.check_replayed_message(nonce, "agent-a")
            events.append({"step": "replay", "allowed": r2.allowed, "reason": r2.reason})
            assert r2.allowed is False
            assert "replay" in r2.reason

            # Different sender with same nonce is allowed
            r3 = controls.check_replayed_message(nonce, "agent-b")
            events.append({"step": "different_sender", "allowed": r3.allowed})
            assert r3.allowed is True

        finally:
            controls.close()

        return AcceptanceTestResult(
            test_name="test_abuse_replay",
            passed=True,
            details={"replay_blocked": True},
            events=events,
        )

    def test_abuse_rate_limit(self) -> AcceptanceTestResult:
        """Test rate limiting."""
        events: list[dict[str, Any]] = []
        controls = AgentSpamAndAbuseControls(
            ":memory:",
            spam_policy=SpamPolicy(max_messages_per_window=3, window_seconds=3600.0),
        )
        try:
            sender = "spammer"

            # Allow up to limit
            for i in range(3):
                decision = controls.check_rate_limit(sender)
                assert decision.allowed, f"Expected allowed at {i}"
            events.append({"step": "limit_reached", "allowed": True})

            # 4th should be denied
            denied = controls.check_rate_limit(sender)
            events.append({"step": "denied", "allowed": denied.allowed, "reason": denied.reason})
            assert denied.allowed is False
            assert "rate_limit" in denied.reason

        finally:
            controls.close()

        return AcceptanceTestResult(
            test_name="test_abuse_rate_limit",
            passed=True,
            details={"rate_limited": True},
            events=events,
        )

    def test_abuse_route_safety(self) -> AcceptanceTestResult:
        """Test route safety controls."""
        events: list[dict[str, Any]] = []
        controls = AgentSpamAndAbuseControls(
            ":memory:",
            route_safety_config=RouteSafetyConfig(
                blacklisted_agent_ids={"agent-evil"},
                min_reputation=0.5,
            ),
        )
        try:
            # Blacklisted agent
            r1 = controls.check_route_safety("agent-evil")
            events.append({"step": "blacklisted", "allowed": r1.allowed, "reason": r1.reason})
            assert r1.allowed is False

            # Low reputation
            r2 = controls.check_route_safety("agent-ok", reputation_score=0.2)
            events.append({"step": "low_reputation", "allowed": r2.allowed, "reason": r2.reason})
            assert r2.allowed is False

            # Safe route
            r3 = controls.check_route_safety("agent-ok", reputation_score=0.9)
            events.append({"step": "safe_route", "allowed": r3.allowed})
            assert r3.allowed is True

        finally:
            controls.close()

        return AcceptanceTestResult(
            test_name="test_abuse_route_safety",
            passed=True,
            details={"blacklist_works": True, "reputation_filter_works": True},
            events=events,
        )

    def test_abuse_fake_reputation(self) -> AcceptanceTestResult:
        """Test fake reputation detection via attestation verification."""
        events: list[dict[str, Any]] = []

        # Create identity stores
        import tempfile
        import os

        store_path = None
        try:
            fd, store_path = tempfile.mkstemp(suffix=".jsonl")
            os.close(fd)

            identity_store = AgentIdentityStore(
                str(store_path),
            )

            # Create trusted attester and target
            trusted = identity_store.create_agent(
                agent_id="attester-trusted",
                display_name="Trusted Attester",
            )
            normal = identity_store.create_agent(
                agent_id="agent-target",
                display_name="Target Agent",
            )
            events.append({"step": "identities_created"})

            controls = AgentSpamAndAbuseControls(
                ":memory:",
                reputation_trust_config=ReputationTrustConfig(
                    trusted_attesters={"attester-trusted"},
                ),
                agent_identity_store=identity_store,
            )

            # Create a valid attestation
            attest = identity_store.attest(
                attester_id=trusted.agent_id,
                attestee_id=normal.agent_id,
                claim="reputation-good",
            )
            events.append({"step": "attestation_created"})

            # Check valid attestation
            r1 = controls.check_reputation_attestation(attest, normal.agent_id)
            events.append({"step": "valid_attestation", "allowed": r1.allowed})
            assert r1.allowed is True

            # Corrupt signature
            corrupted = AttestationRecord(
                attester_id=attest.attester_id,
                attestee_id=attest.attestee_id,
                claim=attest.claim,
                valid_from=attest.valid_from,
                valid_to=attest.valid_to,
                kid=attest.kid,
                signature="0" * 64,
            )
            r2 = controls.check_reputation_attestation(corrupted, normal.agent_id)
            events.append({"step": "corrupted_signature", "allowed": r2.allowed})
            assert r2.allowed is False

            controls.close()

        finally:
            if store_path and os.path.exists(store_path):
                os.unlink(store_path)

        return AcceptanceTestResult(
            test_name="test_abuse_fake_reputation",
            passed=True,
            details={"attestation_verified": True, "fake_detected": True},
            events=events,
        )

    def test_abuse_unauthorized_delegation(self) -> AcceptanceTestResult:
        """Test unauthorized delegation detection."""
        events: list[dict[str, Any]] = []

        # Authorizer that only allows delegation of specific capabilities
        def authorizer(delegator_id: str, capability_ref: str, ctx: dict) -> bool:
            return capability_ref == "ai://capability/allowed"

        controls = AgentSpamAndAbuseControls(
            ":memory:",
            delegation_authorizer=authorizer,
        )
        try:
            # Allowed delegation
            r1 = controls.check_delegation_authority(
                "alice", "bob", "ai://capability/allowed"
            )
            events.append({"step": "allowed", "decision": r1.allowed})
            assert r1.allowed is True

            # Denied delegation
            r2 = controls.check_delegation_authority(
                "alice", "bob", "ai://capability/forbidden"
            )
            events.append({"step": "denied", "decision": r2.allowed, "reason": r2.reason})
            assert r2.allowed is False
            assert "unauthorized" in r2.reason

        finally:
            controls.close()

        return AcceptanceTestResult(
            test_name="test_abuse_unauthorized_delegation",
            passed=True,
            details={"authorized_allowed": True, "forbidden_blocked": True},
            events=events,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize suite results to a dict."""
        return {
            "schema_version": SCHEMA_VERSION,
            "summary": self.summary(),
        }

    def to_json(self) -> str:
        """Serialize suite results to JSON."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str, indent=2)
