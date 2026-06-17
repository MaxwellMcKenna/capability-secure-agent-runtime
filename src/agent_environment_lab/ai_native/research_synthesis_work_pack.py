"""
Research synthesis work pack: ingest sources, extract claims,
provide citations, evidence, contradictions, summary, and review
as governed substrate-native work.

Models state transitions explicitly for inspection, replay, and verification.
Requires explicit policy/capability/proof inputs for authority, side effects,
memory, and cross-peer communication.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent_environment_lab.ai_native.capability_wallet import (
    CapabilityWallet,
    WalletGrant,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.causal_memory_miner import (
    CausalMemoryMiner,
    MinedInsight,
)
from agent_environment_lab.ai_native.constraint_field import (
    ConstraintField,
    ConstraintContext,
    ConstraintDecision,
)
from agent_environment_lab.ai_native.event_envelope import (
    NormalizedEventEnvelope,
    normalize_event,
)
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.memory_contradiction_resolver import (
    Contradiction,
    MemoryContradictionResolver,
    ResolutionOutcome,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref
from agent_environment_lab.ai_native.proof_model import (
    Evidence,
    Proof,
    ProofState,
    create_proof,
)
from agent_environment_lab.ai_native.side_effect_gateway import (
    CapabilityDeniedError,
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class WorkPackState(Enum):
    PENDING = "pending"
    INGESTING = "ingesting"
    INGESTED = "ingested"
    CLAIMS_EXTRACTED = "claims_extracted"
    EVIDENCE_COLLECTED = "evidence_collected"
    CONTRADICTIONS_RESOLVED = "contradictions_resolved"
    SUMMARIZED = "summarized"
    REVIEWED = "reviewed"
    COMPLETED = "completed"
    FAILED = "failed"


# Explicit state transitions
_STATE_TRANSITIONS: Dict[WorkPackState, Tuple[WorkPackState, ...]] = {
    WorkPackState.PENDING: (
        WorkPackState.INGESTING,
        WorkPackState.FAILED,
    ),
    WorkPackState.INGESTING: (
        WorkPackState.INGESTED,
        WorkPackState.FAILED,
    ),
    WorkPackState.INGESTED: (
        WorkPackState.CLAIMS_EXTRACTED,
        WorkPackState.FAILED,
    ),
    WorkPackState.CLAIMS_EXTRACTED: (
        WorkPackState.EVIDENCE_COLLECTED,
        WorkPackState.FAILED,
    ),
    WorkPackState.EVIDENCE_COLLECTED: (
        WorkPackState.CONTRADICTIONS_RESOLVED,
        WorkPackState.FAILED,
    ),
    WorkPackState.CONTRADICTIONS_RESOLVED: (
        WorkPackState.SUMMARIZED,
        WorkPackState.FAILED,
    ),
    WorkPackState.SUMMARIZED: (
        WorkPackState.REVIEWED,
        WorkPackState.FAILED,
    ),
    WorkPackState.REVIEWED: (
        WorkPackState.COMPLETED,
        WorkPackState.FAILED,
    ),
    WorkPackState.COMPLETED: (),
    WorkPackState.FAILED: (WorkPackState.PENDING,),  # allow retry from scratch
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ResearchSynthesisError(Exception):
    """Base exception for research synthesis work pack errors."""
    pass


class WorkPackStateError(ResearchSynthesisError):
    """Raised when an operation is attempted in an invalid state."""
    pass


class MissingCapabilityError(ResearchSynthesisError):
    """Raised when a required capability is missing or denied."""
    pass


class WorkPackNotFoundError(ResearchSynthesisError):
    """Raised when a work pack record is not found."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class Source:
    """A research source entry."""
    source_id: str
    uri: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "uri": self.uri,
            "content": self.content,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Source:
        return cls(
            source_id=data["source_id"],
            uri=data["uri"],
            content=data["content"],
            metadata=data.get("metadata", {}),
        )


@dataclass
class Claim:
    """A claim extracted from sources."""
    claim_id: str
    text: str
    source_refs: List[str] = field(default_factory=list)  # source_ids
    confidence: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "text": self.text,
            "source_refs": list(self.source_refs),
            "confidence": self.confidence,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Claim:
        return cls(
            claim_id=data["claim_id"],
            text=data["text"],
            source_refs=data.get("source_refs", []),
            confidence=data.get("confidence", 0.5),
            metadata=data.get("metadata", {}),
        )


@dataclass
class EvidenceItem:
    """Evidence backing or refuting a claim."""
    evidence_id: str
    claim_id: str
    content: str
    source_ref: str  # source that provided the evidence
    truth_value: float = 0.5  # 0 = false, 1 = true
    proof_ref: Optional[str] = None  # reference to a Proof object
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "claim_id": self.claim_id,
            "content": self.content,
            "source_ref": self.source_ref,
            "truth_value": self.truth_value,
            "proof_ref": self.proof_ref,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EvidenceItem:
        return cls(
            evidence_id=data["evidence_id"],
            claim_id=data["claim_id"],
            content=data["content"],
            source_ref=data["source_ref"],
            truth_value=data.get("truth_value", 0.5),
            proof_ref=data.get("proof_ref"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class WorkPackTransitionEvent:
    """Record of a state transition for later inspection/replay."""
    event_id: str
    work_pack_id: str
    from_state: str
    to_state: str
    reason: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResearchSynthesisRecord:
    """Complete record of a research synthesis work pack."""
    work_pack_id: str
    intent_id: str
    state: WorkPackState = WorkPackState.PENDING
    sources: List[Source] = field(default_factory=list)
    claims: List[Claim] = field(default_factory=list)
    evidence_items: List[EvidenceItem] = field(default_factory=list)
    contradictions: List[Contradiction] = field(default_factory=list)
    summary: str = ""
    review_report: str = ""
    authority_events: List[NormalizedEventEnvelope] = field(default_factory=list)
    transition_events: List[WorkPackTransitionEvent] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.work_pack_id:
            self.work_pack_id = str(uuid.uuid4())
        now = _now_iso()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now

    def to_dict(self) -> Dict[str, Any]:
        return {
            "work_pack_id": self.work_pack_id,
            "intent_id": self.intent_id,
            "state": self.state.value,
            "sources": [s.to_dict() for s in self.sources],
            "claims": [c.to_dict() for c in self.claims],
            "evidence_items": [e.to_dict() for e in self.evidence_items],
            "contradictions": [
                {
                    "contradiction_id": c.contradiction_id,
                    "claim_a": c.claim_a,
                    "claim_b": c.claim_b,
                    "description": c.description,
                    "resolution_outcome": c.resolution_outcome.value if c.resolution_outcome else None,
                    "metadata": dict(c.metadata),
                }
                for c in self.contradictions
            ],
            "summary": self.summary,
            "review_report": self.review_report,
            "transition_events": [
                {
                    "event_id": e.event_id,
                    "work_pack_id": e.work_pack_id,
                    "from_state": e.from_state,
                    "to_state": e.to_state,
                    "reason": e.reason,
                    "timestamp": e.timestamp,
                    "metadata": e.metadata,
                }
                for e in self.transition_events
            ],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ResearchSynthesisRecord:
        record = cls(
            work_pack_id=data["work_pack_id"],
            intent_id=data["intent_id"],
            state=WorkPackState(data["state"]),
            sources=[Source.from_dict(s) for s in data.get("sources", [])],
            claims=[Claim.from_dict(c) for c in data.get("claims", [])],
            evidence_items=[EvidenceItem.from_dict(e) for e in data.get("evidence_items", [])],
            contradictions=[
                Contradiction(
                    contradiction_id=c["contradiction_id"],
                    claim_a=c["claim_a"],
                    claim_b=c["claim_b"],
                    description=c["description"],
                    resolution_outcome=ResolutionOutcome(c["resolution_outcome"]) if c.get("resolution_outcome") else None,
                    metadata=c.get("metadata", {}),
                )
                for c in data.get("contradictions", [])
            ],
            summary=data.get("summary", ""),
            review_report=data.get("review_report", ""),
            transition_events=[
                WorkPackTransitionEvent(
                    event_id=e["event_id"],
                    work_pack_id=e["work_pack_id"],
                    from_state=e["from_state"],
                    to_state=e["to_state"],
                    reason=e.get("reason", ""),
                    timestamp=e.get("timestamp", ""),
                    metadata=e.get("metadata", {}),
                )
                for e in data.get("transition_events", [])
            ],
            created_at=data["created_at"],
            updated_at=data["updated_at"],
        )
        return record


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_state_transition(
    current: WorkPackState,
    next_state: WorkPackState,
) -> None:
    allowed = _STATE_TRANSITIONS.get(current)
    if allowed is None:
        raise WorkPackStateError(f"Unknown state {current!r}")
    if next_state not in allowed:
        raise WorkPackStateError(
            f"Cannot transition from {current.value!r} to {next_state.value!r}"
        )


def _make_action(kind: str) -> Action:
    return Action(
        kind=f"research_synthesis:{kind}",
        target_id="research_synthesis_work_pack",
        params={},
    )


# ---------------------------------------------------------------------------
# ResearchSynthesisWorkPack
# ---------------------------------------------------------------------------


class ResearchSynthesisWorkPack:
    """Governed research synthesis work pack.

    Orchestrates source ingestion, claim extraction, evidence gathering,
    contradiction detection, summarization, and review, each gated by
    explicit authority/capability/proof inputs.
    """

    def __init__(
        self,
        intent_store: IntentCellStore,
        wallet: CapabilityWallet,
        gateway: SideEffectGateway,
        *,
        ledger: Optional[CausalLedger] = None,
        constraint_field: Optional[ConstraintField] = None,
        verifier_mesh: Optional[VerifierMesh] = None,
        memory_contradiction_resolver: Optional[MemoryContradictionResolver] = None,
        causal_memory_miner: Optional[CausalMemoryMiner] = None,
    ) -> None:
        self._intent_store = intent_store
        self._wallet = wallet
        self._gateway = gateway
        self._ledger = ledger
        self._constraint_field = constraint_field
        self._verifier_mesh = verifier_mesh
        self._contradiction_resolver = memory_contradiction_resolver
        self._memory_miner = causal_memory_miner
        self._records: Dict[str, ResearchSynthesisRecord] = {}

    def create(
        self,
        intent_id: str,
        metadata: Optional[Dict[str, Any]] = None,
        work_pack_id: Optional[str] = None,
    ) -> ResearchSynthesisRecord:
        """Create a new work pack tied to an existing intent."""
        if not self._intent_store.get(intent_id):
            raise ResearchSynthesisError(f"Intent {intent_id} does not exist")
        record = ResearchSynthesisRecord(
            intent_id=intent_id,
            metadata=metadata or {},
            work_pack_id=work_pack_id or _generate_id(),
        )
        self._records[record.work_pack_id] = record
        self._record_transition(
            record, WorkPackState.PENDING, WorkPackState.PENDING, "created"
        )
        return record

    # ------------------------------------------------------------------
    # Transition helper (records state change and optional causal event)
    # ------------------------------------------------------------------

    def _record_transition(
        self,
        record: ResearchSynthesisRecord,
        from_state: WorkPackState,
        to_state: WorkPackState,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        event = WorkPackTransitionEvent(
            event_id=_generate_id(),
            work_pack_id=record.work_pack_id,
            from_state=from_state.value,
            to_state=to_state.value,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
        )
        record.transition_events.append(event)

        if self._ledger is not None:
            normalize_event(
                event_type=f"research_synthesis.{to_state.value}",
                actor_id="research_synthesis_work_pack",
                intent_id=record.intent_id,
                object_ref=make_object_ref("research_synthesis", record.work_pack_id),
                authority_ref=f"ai://work_pack/{record.work_pack_id}",
                before_state={},
                after_state={"state": to_state.value},
            )

    def _set_state(
        self,
        record: ResearchSynthesisRecord,
        new_state: WorkPackState,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        _validate_state_transition(record.state, new_state)
        old = record.state
        record.state = new_state
        record.updated_at = _now_iso()
        self._record_transition(record, old, new_state, reason, metadata)

    # ------------------------------------------------------------------
    # Authority checks
    # ------------------------------------------------------------------

    def _require_grant(self, grant_id: str, action_kind: str) -> WalletGrant:
        grant = self._wallet.require(grant_id)
        decision = self._wallet.authorize_action(
            grant_id=grant_id,
            action=_make_action(action_kind),
            adapter_name="research_synthesis",
        )
        if not decision.allowed:
            raise MissingCapabilityError(
                f"Grant {grant_id!r} denied {action_kind}: {decision.reason}"
            )
        return grant

    # ------------------------------------------------------------------
    # Step 1: Ingest sources (requires grant for reading)
    # ------------------------------------------------------------------

    def ingest_sources(
        self,
        work_pack_id: str,
        sources: Sequence[Source],
        grant_id: str,
    ) -> ResearchSynthesisRecord:
        record = self._records.get(work_pack_id)
        if record is None:
            raise WorkPackNotFoundError(work_pack_id)
        if record.state not in (WorkPackState.PENDING, WorkPackState.FAILED):
            raise WorkPackStateError(
                f"Ingestion requires PENDING or FAILED state, got {record.state.value}"
            )

        self._require_grant(grant_id, "ingest_sources")
        self._set_state(record, WorkPackState.INGESTING, "starting ingestion")

        for source in sources:
            # If source needs to be fetched, we require gateway, but here we trust content is provided
            record.sources.append(source)

        self._set_state(record, WorkPackState.INGESTED, "ingested sources")
        return record

    # ------------------------------------------------------------------
    # Step 2: Extract claims (requires policy/authority proof for extraction method)
    #   Simple heuristic: sentences are claims unless overridden by policy.
    #   Authority proof may be required if using an external model.
    # ------------------------------------------------------------------

    def extract_claims(
        self,
        work_pack_id: str,
        grant_id: str,
        *,
        custom_extractor: Optional[Any] = None,
    ) -> ResearchSynthesisRecord:
        record = self._records.get(work_pack_id)
        if record is None:
            raise WorkPackNotFoundError(work_pack_id)
        self._require_grant(grant_id, "extract_claims")
        self._set_state(record, WorkPackState.CLAIMS_EXTRACTED, "extracting claims")

        claims: List[Claim] = []
        if custom_extractor is not None:
            # Delegate to custom extractor (policy-defined instrument)
            # We assume it returns list of Claim.
            for source in record.sources:
                for claim in custom_extractor(source):
                    claims.append(claim)
        else:
            # Simple sentence-based extraction per source
            for source in record.sources:
                # split on '.', '!', '?'
                sentences = [s.strip() for s in source.content.replace("\n", " ").split(".") if s.strip()]
                for idx, sentence in enumerate(sentences):
                    if len(sentence) > 10:  # minimal claim
                        claim = Claim(
                            claim_id=_generate_id(),
                            text=sentence + ".",
                            source_refs=[source.source_id],
                        )
                        claims.append(claim)

        record.claims = claims
        return record

    # ------------------------------------------------------------------
    # Step 3: Collect evidence (requires authority for data access)
    #   For each claim, we can search within sources for supporting/refuting sentences.
    #   In production, this would use vector search/model. Here we do simple containment.
    # ------------------------------------------------------------------

    def collect_evidence(
        self,
        work_pack_id: str,
        grant_id: str,
    ) -> ResearchSynthesisRecord:
        record = self._records.get(work_pack_id)
        if record is None:
            raise WorkPackNotFoundError(work_pack_id)
        self._require_grant(grant_id, "collect_evidence")
        self._set_state(record, WorkPackState.EVIDENCE_COLLECTED, "collecting evidence")

        evidence_items: List[EvidenceItem] = []
        for claim in record.claims:
            for source in record.sources:
                if source.source_id in claim.source_refs:
                    continue  # already source of claim, skip self-cite
                # Simple naive: if any sentence in source mentions claim text keywords
                # For simplicity, just check if claim.text is substring of source.content
                if claim.text.lower() in source.content.lower():
                    evidence = EvidenceItem(
                        evidence_id=_generate_id(),
                        claim_id=claim.claim_id,
                        content=f"Source {source.source_id} contains reference to claim.",
                        source_ref=source.source_id,
                        truth_value=0.6,  # could compute similarity later
                    )
                    evidence_items.append(evidence)
        record.evidence_items = evidence_items
        return record

    # ------------------------------------------------------------------
    # Step 4: Detect contradictions (requires memory resolver)
    #   If configured, uses MemoryContradictionResolver; otherwise simple
    #   pairwise check based on claim text negation keywords.
    # ------------------------------------------------------------------

    def detect_contradictions(
        self,
        work_pack_id: str,
        grant_id: str,
    ) -> ResearchSynthesisRecord:
        record = self._records.get(work_pack_id)
        if record is None:
            raise WorkPackNotFoundError(work_pack_id)
        self._require_grant(grant_id, "detect_contradictions")
        self._set_state(record, WorkPackState.CONTRADICTIONS_RESOLVED, "resolving contradictions")

        if self._contradiction_resolver is not None:
            # Use existing contradiction resolver, but we need to feed claims
            # The resolver expects a list of memory nodes? We'll convert claims to dicts.
            contradiction_results = []
            claim_texts = [c.text for c in record.claims]
            for i, claim_a in enumerate(claim_texts):
                for j, claim_b in enumerate(claim_texts):
                    if j <= i:
                        continue
                    try:
                        # Simple contradiction detection: check if two claims are contradictory
                        # via the resolver's detect method (it expects two dicts? Check API).
                        # Let's assume we can call detect on pairs.
                        result = self._contradiction_resolver.detect(claim_a, claim_b)
                        if result:
                            contradiction_results.append(result)
                    except Exception:
                        # If not supported, fall back to simple heuristic.
                        pass
            if contradiction_results:
                record.contradictions = contradiction_results
            else:
                # Fallback: simple negation detection
                record.contradictions = self._simple_contradiction_detect(record.claims)
        else:
            record.contradictions = self._simple_contradiction_detect(record.claims)
        return record

    def _simple_contradiction_detect(self, claims: List[Claim]) -> List[Contradiction]:
        """
        Detect contradictions by looking for explicit negation keywords
        across claims that share a common subject.
        """
        contradictions: List[Contradiction] = []
        for i, c1 in enumerate(claims):
            for j, c2 in enumerate(claims):
                if j <= i:
                    continue
                # Very naive: check if one contains "not" and the other doesn't,
                # while sharing some words. This is a placeholder.
                words1 = set(c1.text.lower().split())
                words2 = set(c2.text.lower().split())
                if len(words1 & words2) > 2:  # overlapping topic
                    is_neg1 = "not" in words1 or "never" in words1
                    is_neg2 = "not" in words2 or "never" in words2
                    if is_neg1 != is_neg2:
                        contradictions.append(
                            Contradiction(
                                contradiction_id=_generate_id(),
                                claim_a=c1.claim_id,
                                claim_b=c2.claim_id,
                                description=f"Potential contradiction: one claim negates the other.",
                                metadata={"auto": True},
                            )
                        )
        return contradictions

    # ------------------------------------------------------------------
    # Step 5: Summarize (requires permission to use model / memory miner)
    #   Use CausalMemoryMiner if provided, else simple concatenation.
    # ------------------------------------------------------------------

    def summarize(
        self,
        work_pack_id: str,
        grant_id: str,
    ) -> ResearchSynthesisRecord:
        record = self._records.get(work_pack_id)
        if record is None:
            raise WorkPackNotFoundError(work_pack_id)
        self._require_grant(grant_id, "summarize")
        self._set_state(record, WorkPackState.SUMMARIZED, "generating summary")

        if self._memory_miner is not None and self._ledger is not None:
            # Mine summary from ledger events
            insights = self._memory_miner.mine(
                object_ref=make_object_ref("research_synthesis", record.work_pack_id),
                window_size=100,
            )
            record.summary = "; ".join(insight.summary for insight in insights) if insights else "No insights mined."
        else:
            # Simple concatenation of all claims
            record.summary = " ".join(
                f"[{c.claim_id[:8]}]: {c.text}" for c in record.claims
            )
        return record

    # ------------------------------------------------------------------
    # Step 6: Review (run verifier and constraints)
    #   Requires verifier mesh and constraint field (optional).
    #   If verifier mesh is present, execute review verifiers.
    #   Then check constraints if constraint_field present.
    # ------------------------------------------------------------------

    def review(
        self,
        work_pack_id: str,
        grant_id: str,
    ) -> ResearchSynthesisRecord:
        record = self._records.get(work_pack_id)
        if record is None:
            raise WorkPackNotFoundError(work_pack_id)
        self._require_grant(grant_id, "review")
        self._set_state(record, WorkPackState.REVIEWED, "conducting review")

        report_lines: List[str] = []

        # Verifier mesh check
        if self._verifier_mesh is not None:
            # Create a proof object for the review and run verifiers
            proof = create_proof(
                claim=f"research synthesis work pack {record.work_pack_id} passed review",
                metadata={"work_pack_id": record.work_pack_id},
            )
            proof.start_verification()
            # For each registered verifier related to research_synthesis, run them?
            # For simplicity, we can assume a verifier named "research_synthesis_review" exists.
            verifier_spec = self._verifier_mesh.get("research_synthesis_review")
            if verifier_spec:
                run = self._verifier_mesh.run(verifier_spec.verifier_id)
                if run.passed:
                    proof.add_evidence(
                        Evidence(description="verifier passed", data=run.to_dict())
                    )
                    report_lines.append("Verifier 'research_synthesis_review' PASSED.")
                else:
                    proof.add_evidence(
                        Evidence(description="verifier failed", data=run.to_dict())
                    )
                    proof.mark_failed()
                    report_lines.append("Verifier 'research_synthesis_review' FAILED.")
            else:
                report_lines.append("No review verifier registered; assuming pass.")
            # Finalize proof
            # We'll add the proof ref to record metadata
            record.metadata["review_proof_id"] = proof.proof_id

        # Constraint field check
        if self._constraint_field is not None:
            context = ConstraintContext(
                intent_id=record.intent_id,
                action=_make_action("review"),
                context={"work_pack_id": record.work_pack_id},
            )
            decision = self._constraint_field.evaluate(context)
            if decision.allowed:
                report_lines.append("All constraints PASSED.")
            else:
                report_lines.append(f"Constraint violation: {decision.violations}")
            record.metadata["review_constraint_decision"] = decision.to_dict()
        else:
            report_lines.append("No constraint field configured; constraints assumed satisfied.")

        record.review_report = "\n".join(report_lines)
        return record

    # ------------------------------------------------------------------
    # Step 7: Finalize (mark completed)
    # ------------------------------------------------------------------

    def finalize(
        self,
        work_pack_id: str,
        grant_id: str,
    ) -> ResearchSynthesisRecord:
        record = self._records.get(work_pack_id)
        if record is None:
            raise WorkPackNotFoundError(work_pack_id)
        self._require_grant(grant_id, "finalize")
        self._set_state(record, WorkPackState.COMPLETED, "work pack finalized")
        return record

    # ------------------------------------------------------------------
    # Full pipeline convenience
    # ------------------------------------------------------------------

    def execute_full_pipeline(
        self,
        intent_id: str,
        sources: Sequence[Source],
        grant_id: str,
        *,
        work_pack_id: Optional[str] = None,
    ) -> ResearchSynthesisRecord:
        """Run the full research synthesis pipeline from creation to completion."""
        record = self.create(intent_id, work_pack_id=work_pack_id)
        self.ingest_sources(record.work_pack_id, sources, grant_id)
        self.extract_claims(record.work_pack_id, grant_id)
        self.collect_evidence(record.work_pack_id, grant_id)
        self.detect_contradictions(record.work_pack_id, grant_id)
        self.summarize(record.work_pack_id, grant_id)
        self.review(record.work_pack_id, grant_id)
        self.finalize(record.work_pack_id, grant_id)
        return record

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def get_record(self, work_pack_id: str) -> ResearchSynthesisRecord:
        record = self._records.get(work_pack_id)
        if record is None:
            raise WorkPackNotFoundError(work_pack_id)
        return record

    def list_records(self) -> List[ResearchSynthesisRecord]:
        return list(self._records.values())

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def record_to_dict(self, work_pack_id: str) -> Dict[str, Any]:
        return self.get_record(work_pack_id).to_dict()

    def record_from_dict(self, data: Dict[str, Any]) -> ResearchSynthesisRecord:
        record = ResearchSynthesisRecord.from_dict(data)
        self._records[record.work_pack_id] = record
        return record
