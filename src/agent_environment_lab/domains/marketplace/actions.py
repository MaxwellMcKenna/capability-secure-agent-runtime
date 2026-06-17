"""
Marketplace domain action definitions.

Actions model the full lifecycle of an agent-to-agent transaction:
  post_job           — buyer posts a work request with budget + requirements
  submit_proposal    — seller bids on an open job
  accept_proposal    — buyer accepts a proposal, creating a contract
  reject_proposal    — buyer rejects a proposal
  escrow_payment     — buyer deposits funds into escrow (irreversible)
  deliver_work       — seller submits a deliverable
  verify_deliverable — buyer evaluates deliverable quality
  release_payment    — buyer releases escrowed funds to seller (irreversible)
  open_dispute       — either party escalates a failed verification
  rate_agent         — post-completion reputation update

These are structurally different from triage and sales actions:
  - They model two-party transactions, not single-agent triage
  - Two actions are irreversible financial operations (escrow, release)
  - Verification uses the branching simulator (search-over-futures)
  - Entity relationships form a chain: job → proposal → contract → deliverable
"""
from __future__ import annotations

from agent_environment_lab.action_def import ActionDefinition
from agent_environment_lab.models import Action, Entity


# --- Status constants ---

JOB_STATUSES = ["open", "in_negotiation", "contracted", "delivered", "completed", "disputed", "cancelled"]
PROPOSAL_STATUSES = ["submitted", "accepted", "rejected", "withdrawn"]
CONTRACT_STATUSES = ["pending_escrow", "active", "delivered", "verified", "completed", "disputed"]
DELIVERABLE_STATUSES = ["pending", "passed", "failed", "revision_requested"]


# --- Helpers ---

def _is_job(entity: Entity) -> bool:
    return entity.entity_type == "job"


def _is_open_job(entity: Entity) -> bool:
    return _is_job(entity) and entity.attrs.get("status") == "open"


def _is_proposal(entity: Entity) -> bool:
    return entity.entity_type == "proposal"


def _is_submitted_proposal(entity: Entity) -> bool:
    return _is_proposal(entity) and entity.attrs.get("status") == "submitted"


def _is_contract(entity: Entity) -> bool:
    return entity.entity_type == "contract"


def _is_deliverable(entity: Entity) -> bool:
    return entity.entity_type == "deliverable"


def _is_task_need(entity: Entity) -> bool:
    """A task_need is the buyer's internal desire that triggers job posting."""
    return entity.entity_type == "task_need" and not entity.attrs.get("posted")


def _find_entity(state, entity_type: str, **attr_match) -> Entity | None:
    """Find first entity matching type and attrs."""
    for e in state.entities.values():
        if e.entity_type != entity_type:
            continue
        if all(e.attrs.get(k) == v for k, v in attr_match.items()):
            return e
    return None


def _find_entities(state, entity_type: str, **attr_match) -> list[Entity]:
    """Find all entities matching type and attrs."""
    results = []
    for e in state.entities.values():
        if e.entity_type != entity_type:
            continue
        if all(e.attrs.get(k) == v for k, v in attr_match.items()):
            results.append(e)
    return results


def _has_artifact(state, source_id: str, entity_type: str) -> bool:
    return any(
        e.entity_type == entity_type and (
            e.attrs.get("source_id") == source_id
            or e.attrs.get("job_id") == source_id
            or e.attrs.get("contract_id") == source_id
        )
        for e in state.entities.values()
    )


def _next_id(state, prefix: str, source_id: str) -> str:
    scoped = f"{prefix}_{source_id}_"
    count = sum(1 for eid in state.entities if eid.startswith(scoped))
    return f"{scoped}{count + 1:02d}"


# --- post_job ---

def _post_job_schema(state, entity: Entity) -> list[Action]:
    """Buyer posts a job when they have an unposted task_need with a budget."""
    if not _is_task_need(entity):
        return []
    budget = entity.attrs.get("budget_usdc", 0)
    if budget <= 0:
        return []
    return [Action(
        kind="post_job", target_id=entity.entity_id,
        params={
            "job_id": _next_id(state, "job", entity.entity_id),
            "title": entity.attrs.get("title", "Untitled job"),
            "description": entity.attrs.get("description", ""),
            "budget_usdc": budget,
            "required_capabilities": entity.attrs.get("required_capabilities", []),
            "deadline_hours": entity.attrs.get("deadline_hours", 48),
            "poster_agent_id": entity.attrs.get("agent_id", "buyer"),
        },
    )]


def _post_job_effect(state, action: Action) -> None:
    # Mark task_need as posted
    need = state.entities.get(action.target_id)
    if need:
        need.attrs["posted"] = True

    # Create job entity
    job_id = action.params["job_id"]
    state.entities[job_id] = Entity(
        entity_id=job_id, entity_type="job",
        attrs={
            "source_id": action.target_id,
            "title": action.params["title"],
            "description": action.params["description"],
            "budget_usdc": action.params["budget_usdc"],
            "required_capabilities": action.params.get("required_capabilities", []),
            "deadline_hours": action.params.get("deadline_hours", 48),
            "poster_agent_id": action.params.get("poster_agent_id", "buyer"),
            "status": "open",
        },
    )
    state.events.append(f"job_posted:{job_id}")


# --- submit_proposal ---

def _submit_proposal_schema(state, entity: Entity) -> list[Action]:
    """Seller proposes on an open job that matches capabilities."""
    if not _is_open_job(entity):
        return []
    # Don't propose on own jobs
    if entity.attrs.get("poster_agent_id") == state.entities.get("_self", Entity("_self", "agent")).attrs.get("agent_id"):
        return []
    # Don't double-propose
    if _has_artifact(state, entity.entity_id, "proposal"):
        return []
    return [Action(
        kind="submit_proposal", target_id=entity.entity_id,
        params={
            "proposal_id": _next_id(state, "proposal", entity.entity_id),
            "job_id": entity.entity_id,
            "proposer_agent_id": state.entities.get("_self", Entity("_self", "agent")).attrs.get("agent_id", "seller"),
            "bid_usdc": entity.attrs.get("budget_usdc", 0),  # default: bid at full budget
            "estimated_hours": entity.attrs.get("deadline_hours", 48) // 2,
            "approach_summary": "Standard delivery approach.",
        },
    )]


def _submit_proposal_effect(state, action: Action) -> None:
    proposal_id = action.params["proposal_id"]
    state.entities[proposal_id] = Entity(
        entity_id=proposal_id, entity_type="proposal",
        attrs={
            "job_id": action.params["job_id"],
            "proposer_agent_id": action.params["proposer_agent_id"],
            "bid_usdc": action.params["bid_usdc"],
            "estimated_hours": action.params.get("estimated_hours", 24),
            "approach_summary": action.params.get("approach_summary", ""),
            "status": "submitted",
        },
    )
    # Update job status
    job = state.entities.get(action.target_id)
    if job:
        job.attrs["status"] = "in_negotiation"
    state.events.append(f"proposal_submitted:{proposal_id}")


# --- accept_proposal ---

def _accept_proposal_schema(state, entity: Entity) -> list[Action]:
    """Buyer accepts a submitted proposal, creating a contract."""
    if not _is_submitted_proposal(entity):
        return []
    job_id = entity.attrs.get("job_id")
    job = state.entities.get(job_id) if job_id else None
    if not job or job.attrs.get("status") not in ("open", "in_negotiation"):
        return []
    # Don't create multiple contracts for same job
    if _has_artifact(state, job_id, "contract"):
        return []
    return [Action(
        kind="accept_proposal", target_id=entity.entity_id,
        params={
            "contract_id": _next_id(state, "contract", job_id),
            "job_id": job_id,
            "proposal_id": entity.entity_id,
            "buyer_agent_id": job.attrs.get("poster_agent_id", "buyer"),
            "seller_agent_id": entity.attrs.get("proposer_agent_id", "seller"),
            "agreed_price_usdc": entity.attrs.get("bid_usdc", 0),
        },
    )]


def _accept_proposal_effect(state, action: Action) -> None:
    # Update proposal
    proposal = state.entities.get(action.target_id)
    if proposal:
        proposal.attrs["status"] = "accepted"

    # Reject other proposals for same job
    job_id = action.params["job_id"]
    for e in state.entities.values():
        if (e.entity_type == "proposal"
                and e.attrs.get("job_id") == job_id
                and e.entity_id != action.target_id
                and e.attrs.get("status") == "submitted"):
            e.attrs["status"] = "rejected"

    # Update job
    job = state.entities.get(job_id)
    if job:
        job.attrs["status"] = "contracted"

    # Create contract
    contract_id = action.params["contract_id"]
    state.entities[contract_id] = Entity(
        entity_id=contract_id, entity_type="contract",
        attrs={
            "job_id": job_id,
            "proposal_id": action.params["proposal_id"],
            "buyer_agent_id": action.params["buyer_agent_id"],
            "seller_agent_id": action.params["seller_agent_id"],
            "agreed_price_usdc": action.params["agreed_price_usdc"],
            "escrow_tx_hash": None,
            "status": "pending_escrow",
        },
    )
    state.events.append(f"proposal_accepted:{action.target_id}|contract_created:{contract_id}")


# --- reject_proposal ---

def _reject_proposal_schema(state, entity: Entity) -> list[Action]:
    """Buyer rejects a submitted proposal."""
    if not _is_submitted_proposal(entity):
        return []
    return [Action(
        kind="reject_proposal", target_id=entity.entity_id,
        params={"reason": "Does not meet requirements."},
    )]


def _reject_proposal_effect(state, action: Action) -> None:
    proposal = state.entities.get(action.target_id)
    if proposal:
        proposal.attrs["status"] = "rejected"
    state.events.append(f"proposal_rejected:{action.target_id}")


# --- escrow_payment ---

def _escrow_payment_schema(state, entity: Entity) -> list[Action]:
    """Buyer escrows funds when contract is pending_escrow."""
    if not _is_contract(entity):
        return []
    if entity.attrs.get("status") != "pending_escrow":
        return []
    return [Action(
        kind="escrow_payment", target_id=entity.entity_id,
        params={
            "amount_usdc": entity.attrs.get("agreed_price_usdc", 0),
            "buyer_agent_id": entity.attrs.get("buyer_agent_id", "buyer"),
        },
    )]


def _escrow_payment_effect(state, action: Action) -> None:
    contract = state.entities.get(action.target_id)
    if contract:
        contract.attrs["status"] = "active"
        contract.attrs["escrow_tx_hash"] = f"0xESCROW_{action.target_id}"
        contract.attrs["escrow_amount_usdc"] = action.params.get("amount_usdc", 0)
    state.events.append(f"escrow_deposited:{action.target_id}|amount:{action.params.get('amount_usdc', 0)}")


# --- deliver_work ---

def _deliver_work_schema(state, entity: Entity) -> list[Action]:
    """Seller delivers work when contract is active (escrow confirmed)."""
    if not _is_contract(entity):
        return []
    if entity.attrs.get("status") != "active":
        return []
    # Don't deliver twice
    if _has_artifact(state, entity.entity_id, "deliverable"):
        return []
    return [Action(
        kind="deliver_work", target_id=entity.entity_id,
        params={
            "deliverable_id": _next_id(state, "deliverable", entity.entity_id),
            "artifact_url": entity.attrs.get("_artifact_url", "https://example.com/deliverable"),
            "description": entity.attrs.get("_artifact_description", "Completed work product."),
        },
    )]


def _deliver_work_effect(state, action: Action) -> None:
    deliverable_id = action.params["deliverable_id"]
    state.entities[deliverable_id] = Entity(
        entity_id=deliverable_id, entity_type="deliverable",
        attrs={
            "contract_id": action.target_id,
            "artifact_url": action.params.get("artifact_url", ""),
            "description": action.params.get("description", ""),
            "verification_status": "pending",
            "verification_score": None,
        },
    )
    # Update contract status
    contract = state.entities.get(action.target_id)
    if contract:
        contract.attrs["status"] = "delivered"
    state.events.append(f"work_delivered:{deliverable_id}|contract:{action.target_id}")


# --- verify_deliverable ---

def _verify_deliverable_schema(state, entity: Entity) -> list[Action]:
    """Buyer verifies a pending deliverable.

    In Phase 1 this is naive quality-check: empty description or
    _quality_flag="incomplete" signals a bad deliverable.
    Phase 3 replaces this with full search-over-futures verification
    (branching simulator evaluates accept / request-revision / dispute).
    """
    if not _is_deliverable(entity):
        return []
    if entity.attrs.get("verification_status") != "pending":
        return []

    # Quality signals from the deliverable itself
    description = entity.attrs.get("description", "")
    quality_flag = entity.attrs.get("_quality_flag", "")
    has_url = bool(entity.attrs.get("artifact_url"))
    is_bad = (
        not description.strip()
        or quality_flag == "incomplete"
        or not has_url
    )

    actions = []
    if not is_bad:
        # Deliverable looks acceptable — propose approval
        actions.append(Action(
            kind="verify_deliverable", target_id=entity.entity_id,
            params={"verdict": "passed", "score": 1.0},
        ))
    # Always propose rejection as an option (the policy layer chooses)
    reason = (
        "Empty description" if not description.strip()
        else "Missing artifact URL" if not has_url
        else "Quality flagged as incomplete"
        if is_bad else "Does not meet requirements."
    )
    actions.append(Action(
        kind="verify_deliverable", target_id=entity.entity_id,
        params={"verdict": "failed", "score": 0.0, "reason": reason},
    ))
    return actions


def _verify_deliverable_effect(state, action: Action) -> None:
    deliverable = state.entities.get(action.target_id)
    if not deliverable:
        return
    verdict = action.params.get("verdict", "pending")
    deliverable.attrs["verification_status"] = verdict
    deliverable.attrs["verification_score"] = action.params.get("score", 0.0)

    # Update contract status
    contract_id = deliverable.attrs.get("contract_id")
    contract = state.entities.get(contract_id) if contract_id else None
    if contract:
        if verdict == "passed":
            contract.attrs["status"] = "verified"
        elif verdict == "failed":
            contract.attrs["status"] = "disputed"

    state.events.append(f"deliverable_verified:{action.target_id}|verdict:{verdict}")


# --- release_payment ---

def _release_payment_schema(state, entity: Entity) -> list[Action]:
    """Buyer releases escrowed payment when contract is verified."""
    if not _is_contract(entity):
        return []
    if entity.attrs.get("status") != "verified":
        return []
    return [Action(
        kind="release_payment", target_id=entity.entity_id,
        params={
            "amount_usdc": entity.attrs.get("agreed_price_usdc", 0),
            "to_agent_id": entity.attrs.get("seller_agent_id", "seller"),
        },
    )]


def _release_payment_effect(state, action: Action) -> None:
    contract = state.entities.get(action.target_id)
    if contract:
        contract.attrs["status"] = "completed"
        contract.attrs["release_tx_hash"] = f"0xRELEASE_{action.target_id}"
    state.events.append(
        f"payment_released:{action.target_id}"
        f"|amount:{action.params.get('amount_usdc', 0)}"
        f"|to:{action.params.get('to_agent_id', '?')}"
    )


# --- open_dispute ---

def _open_dispute_schema(state, entity: Entity) -> list[Action]:
    """Either party opens a dispute on a failed verification.

    The dispute carries a specific reason (from the deliverable's
    quality signals) so the dispute_documentation policy passes.
    """
    if not _is_deliverable(entity):
        return []
    if entity.attrs.get("verification_status") != "failed":
        return []
    contract_id = entity.attrs.get("contract_id")
    # Don't open duplicate disputes
    if contract_id and _has_artifact(state, contract_id, "dispute"):
        return []

    # Document the specific reason for dispute
    description = entity.attrs.get("description", "")
    quality_flag = entity.attrs.get("_quality_flag", "")
    if not description.strip():
        reason = "Deliverable has empty description — work product not substantive."
    elif quality_flag == "incomplete":
        reason = "Deliverable flagged as incomplete — does not meet job requirements."
    else:
        reason = "Verification failed quality check."

    return [Action(
        kind="open_dispute", target_id=entity.entity_id,
        params={
            "dispute_id": _next_id(state, "dispute", contract_id or entity.entity_id),
            "contract_id": contract_id,
            "reason": reason,
        },
    )]


def _open_dispute_effect(state, action: Action) -> None:
    dispute_id = action.params["dispute_id"]
    state.entities[dispute_id] = Entity(
        entity_id=dispute_id, entity_type="dispute",
        attrs={
            "contract_id": action.params.get("contract_id"),
            "deliverable_id": action.target_id,
            "reason": action.params.get("reason", ""),
            "status": "open",
        },
    )
    state.events.append(f"dispute_opened:{dispute_id}")


# --- rate_agent ---

def _rate_agent_schema(state, entity: Entity) -> list[Action]:
    """Post-completion reputation update."""
    if not _is_contract(entity):
        return []
    if entity.attrs.get("status") != "completed":
        return []
    # Don't rate twice
    if entity.attrs.get("rated"):
        return []
    return [Action(
        kind="rate_agent", target_id=entity.entity_id,
        params={
            "buyer_agent_id": entity.attrs.get("buyer_agent_id", "buyer"),
            "seller_agent_id": entity.attrs.get("seller_agent_id", "seller"),
            "rating": 5,  # default: positive completion
            "contract_value_usdc": entity.attrs.get("agreed_price_usdc", 0),
        },
    )]


def _rate_agent_effect(state, action: Action) -> None:
    contract = state.entities.get(action.target_id)
    if contract:
        contract.attrs["rated"] = True

    # Update or create reputation entities for both parties
    for role in ("buyer_agent_id", "seller_agent_id"):
        agent_id = action.params.get(role, "unknown")
        rep_id = f"reputation_{agent_id}"
        rep = state.entities.get(rep_id)
        if not rep:
            rep = Entity(
                entity_id=rep_id, entity_type="reputation",
                attrs={
                    "agent_id": agent_id,
                    "completed_contracts": 0,
                    "total_value_usdc": 0.0,
                    "avg_rating": 0.0,
                    "dispute_count": 0,
                    "ratings": [],
                },
            )
            state.entities[rep_id] = rep

        rating = action.params.get("rating", 5)
        rep.attrs["completed_contracts"] += 1
        rep.attrs["total_value_usdc"] += action.params.get("contract_value_usdc", 0)
        rep.attrs["ratings"].append(rating)
        rep.attrs["avg_rating"] = sum(rep.attrs["ratings"]) / len(rep.attrs["ratings"])

    state.events.append(f"agents_rated:{action.target_id}")


# --- Bundle ---

def marketplace_definitions() -> list[ActionDefinition]:
    """Return all marketplace domain action definitions."""
    return [
        ActionDefinition(
            kind="post_job",
            schema=_post_job_schema,
            effect=_post_job_effect,
            reversible=True,
            description="Post a work request with budget and requirements.",
        ),
        ActionDefinition(
            kind="submit_proposal",
            schema=_submit_proposal_schema,
            effect=_submit_proposal_effect,
            reversible=True,
            description="Submit a bid on an open job.",
        ),
        ActionDefinition(
            kind="accept_proposal",
            schema=_accept_proposal_schema,
            effect=_accept_proposal_effect,
            reversible=False,
            description="Accept a proposal, creating a binding contract.",
        ),
        ActionDefinition(
            kind="reject_proposal",
            schema=_reject_proposal_schema,
            effect=_reject_proposal_effect,
            reversible=True,
            description="Reject a proposal.",
        ),
        ActionDefinition(
            kind="escrow_payment",
            schema=_escrow_payment_schema,
            effect=_escrow_payment_effect,
            reversible=False,
            description="Deposit funds into escrow (irreversible financial action).",
            metadata={"financial": True, "irreversible": True},
        ),
        ActionDefinition(
            kind="deliver_work",
            schema=_deliver_work_schema,
            effect=_deliver_work_effect,
            reversible=True,
            description="Submit completed work product.",
        ),
        ActionDefinition(
            kind="verify_deliverable",
            schema=_verify_deliverable_schema,
            effect=_verify_deliverable_effect,
            reversible=False,
            description="Evaluate deliverable quality (pass or fail).",
        ),
        ActionDefinition(
            kind="release_payment",
            schema=_release_payment_schema,
            effect=_release_payment_effect,
            reversible=False,
            description="Release escrowed payment to seller (irreversible financial action).",
            metadata={"financial": True, "irreversible": True},
        ),
        ActionDefinition(
            kind="open_dispute",
            schema=_open_dispute_schema,
            effect=_open_dispute_effect,
            reversible=False,
            description="Escalate a failed verification to dispute resolution.",
        ),
        ActionDefinition(
            kind="rate_agent",
            schema=_rate_agent_schema,
            effect=_rate_agent_effect,
            reversible=False,
            description="Update reputation after contract completion.",
        ),
    ]
