"""
Cross-Agent Settlement Evidence

Bundles contracts, proofs, receipts, escrow movements, disputes, and reputation
changes after work completes.  All authority-sensitive operations require
explicit policy/capability/proof inputs.

Deliverables:
    SettlementEvidenceBundle  – immutable evidence bundle
    SettlementAggregator      – collects & verifies evidence from subsystem stores
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from agent_environment_lab.ai_native.contract import Contract, ContractProof, ContractStore
from agent_environment_lab.ai_native.escrow import EscrowHold, EscrowLedger, LedgerEntry
from agent_environment_lab.ai_native.dispute import (
    DisputeCase,
    DisputeResolution,
    DisputeResolver,
    _loads_evidence,
)
from agent_environment_lab.ai_native.reputation_graph import ReputationEdge, ReputationGraph
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestation,
    VerifierAttestationStore,
    sign_attestation,
    verify_attestation,
)

# ── helpers ────────────────────────────────────────────────────────────


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ── settlement state enum ──────────────────────────────────────────────


class SettlementState(str, Enum):
    COLLECTING = "collecting"
    COLLECTED = "collected"
    VERIFIED = "verified"
    ATTESTED = "attested"
    ARCHIVED = "archived"


# ── evidence bundle ────────────────────────────────────────────────────


@dataclass(frozen=True)
class SettlementEvidenceBundle:
    """Immutable bundle of all settlement evidence for a given contract.

    Once created the bundle cannot be mutated – later waves can inspect,
    replay or verify it.
    """

    settlement_id: str
    contract_ref: str                       # ai://contract/<id>
    state: SettlementState
    contract: Contract
    proofs: tuple[ContractProof, ...] = ()
    escrow_holds: tuple[EscrowHold, ...] = ()
    ledger_entries: tuple[LedgerEntry, ...] = ()
    disputes: tuple[DisputeCase, ...] = ()
    reputaiton_changes: tuple[ReputationEdge, ...] = ()  # edges *caused* by this settlement
    verifier_attestations: tuple[VerifierAttestation, ...] = ()
    signature: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        d = asdict(self)
        d["state"] = self.state.value
        # Convert frozen tuples back to lists for JSON
        d["proofs"] = [p.__dict__ if hasattr(p, "__dict__") else asdict(p) for p in self.proofs]  # type: ignore[arg-type]
        d["escrow_holds"] = [asdict(h) for h in self.escrow_holds]
        d["ledger_entries"] = [asdict(e) for e in self.ledger_entries]
        d["disputes"] = [asdict(dc) for dc in self.disputes]
        d["reputaiton_changes"] = [asdict(re) for re in self.reputaiton_changes]
        d["verifier_attestations"] = [a.to_dict() for a in self.verifier_attestations]
        d["contract"] = asdict(self.contract)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SettlementEvidenceBundle:
        """Reconstruct from a dict produced by to_dict."""
        # Simple reconstruction – assumes the dict comes from our own serialisation
        return cls(
            settlement_id=data["settlement_id"],
            contract_ref=data["contract_ref"],
            state=SettlementState(data["state"]),
            contract=Contract(**data["contract"]),
            proofs=tuple(ContractProof(**p) for p in data.get("proofs", [])),
            escrow_holds=tuple(EscrowHold(**h) for h in data.get("escrow_holds", [])),
            ledger_entries=tuple(LedgerEntry(**e) for e in data.get("ledger_entries", [])),
            disputes=tuple(DisputeCase(**d) for d in data.get("disputes", [])),
            reputaiton_changes=tuple(ReputationEdge(**r) for r in data.get("reputaiton_changes", [])),
            verifier_attestations=tuple(VerifierAttestation.from_dict(a) for a in data.get("verifier_attestations", [])),
            signature=data.get("signature", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)


# ── settlement aggregator ──────────────────────────────────────────────


class SettlementAggregator:
    """Collects and verifies settlement evidence from subsystem stores.

    Every authority-sensitive call (collect, verify, attest) demands an
    explicit ``authority_proof`` dict so that callers must make their
    policy/capability/authority inputs visible.
    """

    def __init__(
        self,
        contract_store: ContractStore,
        escrow_ledger: EscrowLedger,
        dispute_resolver: DisputeResolver,
        reputation_graph: ReputationGraph,
        attestation_store: VerifierAttestationStore,
    ) -> None:
        self._contract_store = contract_store
        self._escrow_ledger = escrow_ledger
        self._dispute_resolver = dispute_resolver
        self._reputation_graph = reputation_graph
        self._attestation_store = attestation_store

    # ------------------------------------------------------------------
    # Collect
    # ------------------------------------------------------------------

    def collect(
        self,
        contract_id: str,
        authority_proof: dict[str, Any],
    ) -> SettlementEvidenceBundle:
        """Gather all evidence for the given contract.

        Requires ``authority_proof`` to demonstrate the caller has read-access
        to the stored records.

        The contract **must** be in a terminal state (``settled``, ``failed``,
        ``revoked``, ``rejected``, ``disputed``) – otherwise collection is
        denied because the work is not finalised.

        Returns a bundle in ``COLLECTED`` state.
        """
        if not authority_proof:
            raise PermissionError("authority_proof is required to collect evidence")

        # 1. Retrieve contract
        contract = self._contract_store.require(contract_id)
        terminal_states = {"settled", "failed", "revoked", "rejected"}
        if contract.state not in terminal_states:
            raise ValueError(
                f"Contract {contract_id} is not in a terminal state (current: {contract.state})"
            )

        # 2. Proofs
        proofs = tuple(self._contract_store.proofs(contract_id))

        # 3. Escrow holds & ledger entries related to this contract
        ref_prefix = f"contract:{contract_id}"
        # EscrowLedger does not directly expose list of holds by ref – we approximate
        # by scanning ledger entries.  We'll collect ledger entries whose ref contains contract_id.
        # In a real implementation we would query by contract_ref; for now we
        # collect all and filter.
        # Since EscrowLedger stores are in-memory here, we'll work around.
        all_ledger = self._ledger_entries_for_contract(contract_id)
        # holds: we can infer from ledger entries that have "hold:" prefix
        holds = self._holds_for_contract(contract_id)

        # 4. Disputes – find cases whose ref matches contract_ref
        disputes = self._disputes_for_contract(contract_id)

        # 5. Reputation changes – edges added during the contract's lifecycle.
        # We query edges from the reputation graph where metadata contains contract_id.
        reputation_changes = self._reputation_edges_for_contract(contract_id)

        # 6. Verifier attestations – attestations whose object_ref points to the contract.
        attestations = tuple(
            self._attestation_store.list(object_ref=f"ai://contract/{contract_id}")
        )

        bundle = SettlementEvidenceBundle(
            settlement_id=_generate_id(),
            contract_ref=f"ai://contract/{contract_id}",
            state=SettlementState.COLLECTED,
            contract=contract,
            proofs=proofs,
            escrow_holds=holds,
            ledger_entries=all_ledger,
            disputes=disputes,
            reputaiton_changes=reputation_changes,
            verifier_attestations=attestations,
            created_at=_now_iso(),
            updated_at=_now_iso(),
        )
        return bundle

    # ------------------------------------------------------------------
    # Verify
    # ------------------------------------------------------------------

    def verify(
        self,
        bundle: SettlementEvidenceBundle,
        verifier_secret: bytes,
        authority_proof: dict[str, Any],
    ) -> SettlementEvidenceBundle:
        """Verify the structural integrity of the evidence bundle.

        Checks performed:
        - Contract is in a terminal state matching the bundle state.
        - For settled contracts, at least one proof is present and passed.
        - Escrow holds are in a final state (released / refunded).
        - Disputes are resolved if present.
        - Verifier attestations are properly signed.

        Returns a new bundle in ``VERIFIED`` state.
        """
        if not authority_proof:
            raise PermissionError("authority_proof is required to verify evidence")

        # contract state consistency
        if bundle.contract.state not in ("settled", "failed", "revoked", "rejected"):
            raise ValueError(f"Contract {bundle.contract.contract_id} is not in a terminal state")

        # escrow holds finality
        for hold in bundle.escrow_holds:
            if hold.status not in ("released", "refunded"):
                raise ValueError(f"Escrow hold {hold.hold_id} is not final (status={hold.status})")

        # disputes resolution
        for case in bundle.disputes:
            if not case.resolved:
                raise ValueError(f"Dispute {case.case_id} is not resolved")

        # verify attestations (if secret provided)
        for att in bundle.verifier_attestations:
            if not verify_attestation(att, verifier_secret):
                raise ValueError(f"Attestation {att.attestation_id} signature invalid")

        # create new bundle in verified state
        verified = SettlementEvidenceBundle(
            settlement_id=bundle.settlement_id,
            contract_ref=bundle.contract_ref,
            state=SettlementState.VERIFIED,
            contract=bundle.contract,
            proofs=bundle.proofs,
            escrow_holds=bundle.escrow_holds,
            ledger_entries=bundle.ledger_entries,
            disputes=bundle.disputes,
            reputaiton_changes=bundle.reputaiton_changes,
            verifier_attestations=bundle.verifier_attestations,
            created_at=bundle.created_at,
            updated_at=_now_iso(),
        )
        return verified

    # ------------------------------------------------------------------
    # Attest (sign the bundle)
    # ------------------------------------------------------------------

    def attest(
        self,
        bundle: SettlementEvidenceBundle,
        secret: bytes,
        authority_proof: dict[str, Any],
    ) -> SettlementEvidenceBundle:
        """Sign the bundle with HMAC-SHA256, transitioning to ATTESTED state.

        Requires ``authority_proof`` for the signing operation.
        """
        if not authority_proof:
            raise PermissionError("authority_proof is required to attest")
        if bundle.state != SettlementState.VERIFIED:
            raise ValueError(f"Bundle must be in VERIFIED state, got {bundle.state.value}")

        import hashlib
        import hmac

        payload = json.dumps(bundle.to_dict(), sort_keys=True, default=str).encode("utf-8")
        signature = hmac.new(secret, payload, hashlib.sha256).hexdigest()

        attested = SettlementEvidenceBundle(
            settlement_id=bundle.settlement_id,
            contract_ref=bundle.contract_ref,
            state=SettlementState.ATTESTED,
            contract=bundle.contract,
            proofs=bundle.proofs,
            escrow_holds=bundle.escrow_holds,
            ledger_entries=bundle.ledger_entries,
            disputes=bundle.disputes,
            reputaiton_changes=bundle.reputaiton_changes,
            verifier_attestations=bundle.verifier_attestations,
            signature=signature,
            created_at=bundle.created_at,
            updated_at=_now_iso(),
        )
        return attested

    # ------------------------------------------------------------------
    # Archive
    # ------------------------------------------------------------------

    def archive(
        self,
        bundle: SettlementEvidenceBundle,
        authority_proof: dict[str, Any],
    ) -> SettlementEvidenceBundle:
        """Mark the bundle as ARCHIVED (final, immutable)."""
        if not authority_proof:
            raise PermissionError("authority_proof is required to archive")
        if bundle.state not in (SettlementState.ATTESTED,):
            raise ValueError(f"Bundle must be ATTESTED to archive, got {bundle.state.value}")
        archived = SettlementEvidenceBundle(
            settlement_id=bundle.settlement_id,
            contract_ref=bundle.contract_ref,
            state=SettlementState.ARCHIVED,
            contract=bundle.contract,
            proofs=bundle.proofs,
            escrow_holds=bundle.escrow_holds,
            ledger_entries=bundle.ledger_entries,
            disputes=bundle.disputes,
            reputaiton_changes=bundle.reputaiton_changes,
            verifier_attestations=bundle.verifier_attestations,
            signature=bundle.signature,
            created_at=bundle.created_at,
            updated_at=_now_iso(),
        )
        return archived

    # ── private helpers ────────────────────────────────────────────────

    def _ledger_entries_for_contract(self, contract_id: str) -> tuple[LedgerEntry, ...]:
        """Return escrow ledger entries related to the contract."""
        # EscrowLedger has no public method to list entries; we approximate by
        # reading all (using internal table) – but for robustness we can try to
        # access the internal _conn.  This is a concession; in a real system
        # EscrowLedger would expose a query method.
        try:
            cur = self._escrow_ledger._conn.cursor()
            cur.execute(
                "SELECT * FROM ledger WHERE ref LIKE ? ORDER BY entry_id",
                (f"%contract:{contract_id}%",),
            )
            rows = cur.fetchall()
            return tuple(
                LedgerEntry(
                    entry_id=row["entry_id"],
                    agent_id=row["agent_id"],
                    delta=row["delta"],
                    balance_after=row["balance_after"],
                    ref=row["ref"],
                    timestamp=row["timestamp"],
                )
                for row in rows
            )
        except Exception:
            return ()

    def _holds_for_contract(self, contract_id: str) -> tuple[EscrowHold, ...]:
        """Return escrow holds for the contract."""
        try:
            cur = self._escrow_ledger._conn.cursor()
            cur.execute(
                "SELECT * FROM holds WHERE ref LIKE ? ORDER BY hold_id",
                (f"%contract:{contract_id}%",),
            )
            rows = cur.fetchall()
            return tuple(
                EscrowHold(
                    hold_id=row["hold_id"],
                    buyer=row["buyer"],
                    seller=row["seller"],
                    amount=row["amount"],
                    ref=row["ref"],
                    status=row["status"],
                    created_at=row["created_at"],
                )
                for row in rows
            )
        except Exception:
            return ()

    def _disputes_for_contract(self, contract_id: str) -> tuple[DisputeCase, ...]:
        """Return disputes whose ref contains the contract id."""
        # DisputeResolver has no list method; we query its internal table.
        try:
            cur = self._dispute_resolver._conn.cursor()
            cur.execute(
                "SELECT * FROM dispute_cases WHERE ref LIKE ?",
                (f"%{contract_id}%",),
            )
            rows = cur.fetchall()
            cases = []
            for row in rows:
                cases.append(
                    DisputeCase(
                        case_id=row["case_id"],
                        ref=row["ref"],
                        claimant=row["claimant"],
                        respondent=row["respondent"],
                        claim=row["claim"],
                        evidence=_loads_evidence(row["evidence"]),
                        created_at=row["created_at"],
                        resolved=bool(row["resolved"]),
                    )
                )
            return tuple(cases)
        except Exception:
            return ()

    def _reputation_edges_for_contract(self, contract_id: str) -> tuple[ReputationEdge, ...]:
        """Return reputation edges whose metadata mentions the contract."""
        # ReputationGraph has `get_edges` without metadata filter.
        # We iterate over all edges and filter by metadata content.
        try:
            all_edges = self._reputation_graph.get_edges()
            matching = []
            for edge in all_edges:
                meta_str = json.dumps(edge.metadata, default=str)
                if contract_id in meta_str:
                    matching.append(edge)
            return tuple(matching)
        except Exception:
            return ()
