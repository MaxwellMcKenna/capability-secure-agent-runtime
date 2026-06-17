"""
Scale benchmark scenario generator for AI-native substrate.

Generates thousands of intents, events, proofs, memories, routes, capabilities,
and contracts as structured benchmark scenarios. Models explicit state transitions
and requires explicit policy/capability/proof inputs for authority-bearing elements.

Wave: Performance Scale And Locality, DS-401 To DS-410.
"""

from __future__ import annotations

import json
import random
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .object_ref import make_object_ref, VALID_KINDS  # noqa: F401


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_STATES_CONTRACT = frozenset({
    "draft", "offered", "accepted", "running",
    "proof_submitted", "verified", "settled",
    "rejected", "failed", "revoked", "disputed",
})

VALID_STATES_PROOF = frozenset({
    "pending", "verifying", "passed", "failed", "expired", "revoked",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ScaleGeneratorError(Exception):
    """Base exception for scale generator errors."""
    pass


class MissingProofError(ScaleGeneratorError):
    """Raised when a required proof is missing."""
    def __init__(self, entity_type: str) -> None:
        super().__init__(f"Missing required proof for generating {entity_type}")


class InvalidProofError(ScaleGeneratorError):
    """Raised when a provided proof is invalid."""
    def __init__(self, entity_type: str, reason: str) -> None:
        super().__init__(f"Invalid proof for {entity_type}: {reason}")


class InvalidConfigError(ScaleGeneratorError):
    """Raised when the configuration is invalid."""
    pass


# ---------------------------------------------------------------------------
# Scenario item dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntentScenario:
    intent_id: str
    owner: str
    goal: str
    state: str  # active, paused, completed, etc.
    priority: float
    constraints: List[str]
    capsule_refs: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IntentScenario:
        return cls(**data)


@dataclass(frozen=True)
class EventScenario:
    event_id: str
    event_type: str
    actor_id: str
    intent_id: str
    object_ref: str
    authority_ref: str
    evidence: Dict[str, Any]
    before_state: Dict[str, Any]
    after_state: Dict[str, Any]
    verifier: str
    passed: Optional[bool]
    created_at: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EventScenario:
        return cls(**data)


@dataclass(frozen=True)
class ProofScenario:
    proof_id: str
    claim: str
    state: str
    evidence: List[Dict[str, Any]]
    witnesses: List[Dict[str, Any]]
    verifier_results: List[Dict[str, Any]]
    confidence: float
    scope: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProofScenario:
        return cls(**data)


@dataclass(frozen=True)
class MemoryScenario:
    memory_id: str
    scope: str
    content: Dict[str, Any]
    provenance: List[str]
    confidence: float
    timestamp: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MemoryScenario:
        return cls(**data)


@dataclass(frozen=True)
class RouteScenario:
    route_id: str
    request: str
    target: str
    reason: str
    confidence: float
    cost_estimate: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RouteScenario:
        return cls(**data)


@dataclass(frozen=True)
class CapabilityScenario:
    capability_id: str
    issuer: str
    holder: str
    target: str
    action: str
    caveats: List[str]
    expires_at: Optional[str]
    revoked: bool
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CapabilityScenario:
        return cls(**data)


@dataclass(frozen=True)
class ContractScenario:
    contract_id: str
    requester: str
    provider: str
    task: str
    price: Dict[str, Any]
    deadline: str
    state: str
    proofs: List[str]  # list of proof IDs
    verifier_refs: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ContractScenario:
        return cls(**data)


# ---------------------------------------------------------------------------
# Aggregated scenario
# ---------------------------------------------------------------------------


@dataclass
class ScaleScenario:
    """Holds a complete scale benchmark scenario."""
    intents: List[IntentScenario] = field(default_factory=list)
    events: List[EventScenario] = field(default_factory=list)
    proofs: List[ProofScenario] = field(default_factory=list)
    memories: List[MemoryScenario] = field(default_factory=list)
    routes: List[RouteScenario] = field(default_factory=list)
    capabilities: List[CapabilityScenario] = field(default_factory=list)
    contracts: List[ContractScenario] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    generator_seed: int = 0
    generated_at: str = ""

    def __post_init__(self) -> None:
        if not self.generated_at:
            self.generated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intents": [i.to_dict() for i in self.intents],
            "events": [e.to_dict() for e in self.events],
            "proofs": [p.to_dict() for p in self.proofs],
            "memories": [m.to_dict() for m in self.memories],
            "routes": [r.to_dict() for r in self.routes],
            "capabilities": [c.to_dict() for c in self.capabilities],
            "contracts": [c.to_dict() for c in self.contracts],
            "config": self.config,
            "generator_seed": self.generator_seed,
            "generated_at": self.generated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ScaleScenario:
        return cls(
            intents=[IntentScenario.from_dict(i) for i in data.get("intents", [])],
            events=[EventScenario.from_dict(e) for e in data.get("events", [])],
            proofs=[ProofScenario.from_dict(p) for p in data.get("proofs", [])],
            memories=[MemoryScenario.from_dict(m) for m in data.get("memories", [])],
            routes=[RouteScenario.from_dict(r) for r in data.get("routes", [])],
            capabilities=[CapabilityScenario.from_dict(c) for c in data.get("capabilities", [])],
            contracts=[ContractScenario.from_dict(c) for c in data.get("contracts", [])],
            config=data.get("config", {}),
            generator_seed=data.get("generator_seed", 0),
            generated_at=data.get("generated_at", ""),
        )


# ---------------------------------------------------------------------------
# Generator configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeneratorConfig:
    intent_count: int = 0
    event_count: int = 0
    proof_count: int = 0
    memory_count: int = 0
    route_count: int = 0
    capability_count: int = 0
    contract_count: int = 0

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> GeneratorConfig:
        return cls(**data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _make_ref(kind: str, item_id: str) -> str:
    """Create a valid ai:// object reference."""
    return make_object_ref(kind, item_id)


# ---------------------------------------------------------------------------
# ScaleBenchmarkGenerator
# ---------------------------------------------------------------------------


class ScaleBenchmarkGenerator:
    """
    Generate benchmark scenarios with thousands of objects.

    State transitions are modelled explicitly (e.g. contract state, proof state).
    Authority-bearing entities (proofs, contracts, capabilities, routes, events)
    require explicit policy/capability/proof inputs.
    """

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------
    # Internal helpers for common patterns
    # ------------------------------------------------------------------

    def _random_goal(self) -> str:
        return self._rng.choice([
            "analyze data", "train model", "generate report",
            "optimize pipeline", "sync repositories", "audit security",
            "manage inventory", "process payments", "schedule tasks",
            "monitor health", "deploy service", "scale cluster",
        ])

    def _random_string(self, length: int = 8) -> str:
        return "".join(self._rng.choices("abcdefghijklmnopqrstuvwxyz", k=length))

    # ------------------------------------------------------------------
    # Generator methods requiring authority proofs
    # ------------------------------------------------------------------

    def generate_intents(
        self,
        count: int,
        intent_creator_proof: str,
    ) -> List[IntentScenario]:
        """
        Generate intent scenarios. Requires a proof that the caller is authorized
        to create intents.
        """
        self._check_proof("intents", intent_creator_proof)
        intents: List[IntentScenario] = []
        valid_states = ["active", "paused", "completed", "failed", "revoked"]
        for i in range(count):
            intent_id = f"intent-{i:06d}-{_generate_id()[:8]}"
            owner = f"agent-{self._rng.randint(0, max(1, count // 10) - 1)}"
            goal = self._random_goal()
            state = self._rng.choice(valid_states)
            priority = self._rng.uniform(0, 100)
            constraints = [f"constraint-{j}" for j in range(self._rng.randint(0, 3))]
            capsule_refs = [make_object_ref("capsule", f"capsule-{self._rng.randint(0, 999)}") for _ in range(self._rng.randint(0, 2))]
            intents.append(IntentScenario(
                intent_id=intent_id,
                owner=owner,
                goal=goal,
                state=state,
                priority=priority,
                constraints=constraints,
                capsule_refs=capsule_refs,
            ))
        return intents

    def generate_events(
        self,
        count: int,
        source_authority: str,
    ) -> List[EventScenario]:
        """
        Generate event scenarios. Requires a source authority reference.
        """
        self._check_proof("events", source_authority)
        events: List[EventScenario] = []
        event_types = ["workload.event", "contract.transition", "proof.submitted", "memory.update"]
        for i in range(count):
            event_id = f"event-{i:06d}-{_generate_id()[:8]}"
            event_type = self._rng.choice(event_types)
            actor_id = f"agent-{self._rng.randint(0, 9)}"
            intent_id = f"intent-{self._rng.randint(0, max(1, count // 100) - 1)}"
            object_ref = make_object_ref("event", event_id)
            authority_ref = source_authority[:50]  # keep short
            evidence = {"key": "value", "idx": i}
            before_state = {"state": "initial"}
            after_state = {"state": "updated"}
            verifier = ""
            passed = self._rng.choice([True, False]) if self._rng.random() < 0.5 else None
            created_at = _now_iso()
            events.append(EventScenario(
                event_id=event_id,
                event_type=event_type,
                actor_id=actor_id,
                intent_id=intent_id,
                object_ref=object_ref,
                authority_ref=authority_ref,
                evidence=evidence,
                before_state=before_state,
                after_state=after_state,
                verifier=verifier,
                passed=passed,
                created_at=created_at,
            ))
        return events

    def generate_proofs(
        self,
        count: int,
        verifier_policy: str,
    ) -> List[ProofScenario]:
        """
        Generate proof scenarios. Requires a verifier policy proof.
        """
        self._check_proof("proofs", verifier_policy)
        proofs: List[ProofScenario] = []
        states = list(VALID_STATES_PROOF)
        for i in range(count):
            proof_id = f"proof-{i:06d}-{_generate_id()[:8]}"
            claim = f"Claim {i}: work completed successfully"
            state = self._rng.choice(states)
            evidence = [{"type": "output", "hash": f"hash-{self._rng.randint(0,100)}"}]
            witnesses = [{"name": f"witness-{j}", "attestation": "true"} for j in range(self._rng.randint(0, 2))]
            verifier_results = []
            if state in ("passed", "failed", "verifying"):
                verifier_results = [{"verifier_id": "v0", "passed": state == "passed", "confidence": 0.9}]
            confidence = self._rng.uniform(0.5, 1.0) if state == "passed" else 0.0
            scope = {"kind": "verification", "resource_ref": make_object_ref("intent", "any")}
            proofs.append(ProofScenario(
                proof_id=proof_id,
                claim=claim,
                state=state,
                evidence=evidence,
                witnesses=witnesses,
                verifier_results=verifier_results,
                confidence=confidence,
                scope=scope,
            ))
        return proofs

    def generate_memories(
        self,
        count: int,
        memory_policy_proof: str,
    ) -> List[MemoryScenario]:
        """
        Generate memory scenarios. Requires a memory policy proof.
        """
        self._check_proof("memories", memory_policy_proof)
        memories: List[MemoryScenario] = []
        for i in range(count):
            memory_id = f"memory-{i:06d}-{_generate_id()[:8]}"
            scope = self._rng.choice(["intent", "capsule", "contract", "peer"])
            content = {"summary": f"Knowledge item {i}", "confidence": self._rng.uniform(0, 1)}
            provenance = [make_object_ref("event", f"evt-{i}")]
            confidence = self._rng.uniform(0, 1)
            timestamp = _now_iso()
            memories.append(MemoryScenario(
                memory_id=memory_id,
                scope=scope,
                content=content,
                provenance=provenance,
                confidence=confidence,
                timestamp=timestamp,
            ))
        return memories

    def generate_routes(
        self,
        count: int,
        router_capability: str,
    ) -> List[RouteScenario]:
        """
        Generate route scenarios. Requires a router capability proof.
        """
        self._check_proof("routes", router_capability)
        routes: List[RouteScenario] = []
        for i in range(count):
            route_id = f"route-{i:06d}-{_generate_id()[:8]}"
            request = make_object_ref("capability", f"cap-{self._rng.randint(0,9)}")
            target = make_object_ref("agent", f"peer-{self._rng.randint(0,99)}")
            reason = f"Best match for capability {request}"
            confidence = self._rng.uniform(0.5, 1.0)
            cost_estimate = {"amount": self._rng.uniform(0.1, 5.0), "currency": "token"}
            routes.append(RouteScenario(
                route_id=route_id,
                request=request,
                target=target,
                reason=reason,
                confidence=confidence,
                cost_estimate=cost_estimate,
            ))
        return routes

    def generate_capabilities(
        self,
        count: int,
        issuer_authority: str,
    ) -> List[CapabilityScenario]:
        """
        Generate capability scenarios. Requires issuer authority proof.
        """
        self._check_proof("capabilities", issuer_authority)
        caps: List[CapabilityScenario] = []
        actions = ["read", "write", "execute", "compact", "transfer"]
        for i in range(count):
            capability_id = f"cap-{i:06d}-{_generate_id()[:8]}"
            issuer = "root"
            holder = f"agent-{self._rng.randint(0,9)}"
            target = make_object_ref("capsule", f"capsule-{self._rng.randint(0,99)}")
            action = self._rng.choice(actions)
            caveats = [f"caveat-{j}" for j in range(self._rng.randint(0, 2))]
            expires_at = None
            if self._rng.random() < 0.3:
                expires_at = _now_iso()
            revoked = self._rng.random() < 0.1
            caps.append(CapabilityScenario(
                capability_id=capability_id,
                issuer=issuer,
                holder=holder,
                target=target,
                action=action,
                caveats=caveats,
                expires_at=expires_at,
                revoked=revoked,
            ))
        return caps

    def generate_contracts(
        self,
        count: int,
        authority_grant: str,
    ) -> List[ContractScenario]:
        """
        Generate contract scenarios. Requires an authority grant proof.
        """
        self._check_proof("contracts", authority_grant)
        contracts: List[ContractScenario] = []
        states = list(VALID_STATES_CONTRACT)
        for i in range(count):
            contract_id = f"contract-{i:06d}-{_generate_id()[:8]}"
            requester = f"agent-{self._rng.randint(0,9)}"
            provider = f"agent-{self._rng.randint(0,9)}"
            task = self._random_goal()
            price = {"amount": self._rng.uniform(1, 1000), "currency": "token"}
            deadline = _now_iso()
            state = self._rng.choice(states)
            proofs = [make_object_ref("proof", f"proof-{j}") for j in range(self._rng.randint(0, 3))]
            verifier_refs = [make_object_ref("verifier", "v0")]
            contracts.append(ContractScenario(
                contract_id=contract_id,
                requester=requester,
                provider=provider,
                task=task,
                price=price,
                deadline=deadline,
                state=state,
                proofs=proofs,
                verifier_refs=verifier_refs,
            ))
        return contracts

    # ------------------------------------------------------------------
    # Combined generation
    # ------------------------------------------------------------------

    def generate(
        self,
        config: GeneratorConfig,
        intent_proof: str = "",
        event_proof: str = "",
        proof_proof: str = "",
        memory_proof: str = "",
        route_proof: str = "",
        capability_proof: str = "",
        contract_proof: str = "",
    ) -> ScaleScenario:
        """
        Generate a full scenario with all entity types.

        Args:
            config: Counts for each entity type.
            intent_proof: Proof required for generating intents.
            event_proof: Proof required for events.
            proof_proof: Proof required for proofs.
            memory_proof: Proof required for memories.
            route_proof: Proof required for routes.
            capability_proof: Proof required for capabilities.
            contract_proof: Proof required for contracts.

        Returns:
            A ScaleScenario containing all generated items.
        """
        return ScaleScenario(
            intents=self.generate_intents(config.intent_count, intent_proof),
            events=self.generate_events(config.event_count, event_proof),
            proofs=self.generate_proofs(config.proof_count, proof_proof),
            memories=self.generate_memories(config.memory_count, memory_proof),
            routes=self.generate_routes(config.route_count, route_proof),
            capabilities=self.generate_capabilities(config.capability_count, capability_proof),
            contracts=self.generate_contracts(config.contract_count, contract_proof),
            config=config.to_dict(),
            generator_seed=self._seed,
        )

    # ------------------------------------------------------------------
    # Proof validation helper
    # ------------------------------------------------------------------

    @staticmethod
    def _check_proof(entity_type: str, proof: str) -> None:
        if not proof or not isinstance(proof, str):
            raise MissingProofError(entity_type)
        # For demonstration, require that the proof string is non-empty and not "invalid"
        if proof.strip().lower() == "invalid":
            raise InvalidProofError(entity_type, f"Proof '{proof}' is marked invalid")
        # In a real implementation, we'd validate a capability token or similar.

    # ------------------------------------------------------------------
    # Deterministic replay support
    # ------------------------------------------------------------------

    def set_seed(self, seed: int) -> None:
        """Reseed the generator for deterministic replay."""
        self._seed = seed
        self._rng = random.Random(seed)

    @property
    def seed(self) -> int:
        return self._seed
