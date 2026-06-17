"""Integrated v0 runtime for the agent environment substrate."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

from agent_environment_lab.adapters import CRMAdapter, CalendarPollingAdapter, FixtureAdapter, GmailPollingAdapter
from agent_environment_lab.belief import Belief, BeliefStore, Surprise, make_surprise
from agent_environment_lab.bitemporal import BitemporalStore, utc_now
from agent_environment_lab.capabilities import (
    CapabilityGate,
    CapabilityToken,
    DurableRevocationStore,
    FileBackedRevocationStore,
    InMemoryRevocationStore,
    IssuerRegistry,
    RevocationFeed,
    ed25519_public_key_from_seed,
)
from agent_environment_lab.causal import CausalEdge, CausalGraph, CausalNode, assert_cause as assert_causal_edge, propagate
from agent_environment_lab.counterfactual import (
    CounterfactualBranch,
    CounterfactualEngine,
    Intervention,
    imagine as imagine_counterfactual,
    imagine_for_goal,
    regret as counterfactual_regret,
)
from agent_environment_lab.domains.triage import triage_definitions
from agent_environment_lab.domains.triage.policies import triage_policies
from agent_environment_lab.event_store import Event, EventStore, now_iso
from agent_environment_lab.federation import FederationNode, PeerRecord
from agent_environment_lab.agent_identity import AgentIdentityStore
from agent_environment_lab.agent_wallet import MockWalletProvider
from agent_environment_lab.goal import Goal, GoalStore, evaluate
from agent_environment_lab.mcp_middleware import CapabilityMiddleware, ToolCallRequest, ToolCallResponse
from agent_environment_lab.mcpfs import DirNode, Mcpfs, normalize_path
from agent_environment_lab.mcpfs_adapters import McpfsMountConfig, mount_mcpfs
from agent_environment_lab.mcpfs_belief import beliefs_dir
from agent_environment_lab.mcpfs_causal import causal_dir
from agent_environment_lab.mcpfs_counterfactual import counterfactual_dir
from agent_environment_lab.mcpfs_federation import mount_federation
from agent_environment_lab.mcpfs_goals import goals_dir
from agent_environment_lab.mcpfs_identity import agents_dir
from agent_environment_lab.mcpfs_memory import memory_dir
from agent_environment_lab.mcpfs_meta import meta_dir
from agent_environment_lab.mcpfs_skills import skills_dir
from agent_environment_lab.memory_vector import VectorIndex, toy_embed
from agent_environment_lab.meta_cognitive import (
    KnowledgeGap,
    MetaCognitiveStore,
    MetaState,
    Reflection,
    detect_stuck,
    identify_knowledge_gaps,
    prioritize_gaps,
    reflect as meta_reflect,
    snapshot as meta_snapshot,
)
from agent_environment_lab.models import Action, Entity
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime
from agent_environment_lab.skill_executor import SkillExecutor
from agent_environment_lab.skill_manifest import SkillManifestRegistry


DEFAULT_SIGNING_KEY = b"v0-runtime-demo-signing-key-32!!"
DEFAULT_AGENT_ID = "agent:local"
DEFAULT_SUBJECT = "agent:local"


class V0RuntimeConfigError(ValueError):
    """Raised when v0 runtime configuration is invalid."""


@dataclass
class RuntimeIdentity:
    agent_id: str = DEFAULT_AGENT_ID
    default_subject: str = DEFAULT_SUBJECT


@dataclass
class RuntimePaths:
    base_dir: Path
    event_log_path: Path
    memory_db_path: Path
    vector_index_path: Path


@dataclass
class V0Runtime:
    """Single bootable object that owns the v0 substrate components."""

    config: dict[str, Any]
    identity: RuntimeIdentity
    paths: RuntimePaths
    gate: CapabilityGate
    issuer_registry: IssuerRegistry
    revocation_store: DurableRevocationStore
    event_store: EventStore
    persistent_runtime: PersistentRuntime
    memory: BitemporalStore
    vectors: VectorIndex
    belief_store: BeliefStore
    goal_store: GoalStore
    causal_graph: CausalGraph
    counterfactual_engine: CounterfactualEngine
    meta_store: MetaCognitiveStore
    skill_registry: SkillManifestRegistry
    skill_executor: SkillExecutor
    mcpfs: Mcpfs
    middleware: CapabilityMiddleware
    adapter_names: list[str]
    revocation_store_kind: str
    gate_alg: str
    default_capability_id: str | None = None
    agent_identity_store: AgentIdentityStore | None = None
    wallet_provider: MockWalletProvider | None = None
    federation: FederationNode | None = None
    _task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _shutdown: bool = field(default=False, init=False, repr=False)

    @classmethod
    def boot(cls, config: dict[str, Any]) -> "V0Runtime":
        """Instantiate and wire the runtime from a config dictionary."""

        if not isinstance(config, dict):
            raise V0RuntimeConfigError("config must be a dictionary")
        raw_config = dict(config)
        base_dir = Path(str(raw_config.pop("__base_dir__", os.getcwd()))).resolve()
        identity = _identity(raw_config)
        paths = _paths(raw_config, base_dir)
        gate_config = _mapping(raw_config.get("gate"), "gate")

        issuer_registry = _issuer_registry(gate_config)
        revocation_store, revocation_kind = _revocation_store(gate_config, base_dir)
        signing_key = _signing_key(gate_config)
        gate_alg = str(gate_config.get("alg") or "HS256")
        audience = gate_config.get("audience") or ["v0-runtime", "memory", "mcpfs", "fixture"]
        gate = CapabilityGate(
            signing_key=signing_key,
            issuer_registry=issuer_registry,
            audience=audience,
            revocation_store=revocation_store,
        )
        _verify_gate_boot(gate, gate_alg, signing_key, issuer_registry, identity.default_subject)

        event_store = EventStore(paths.event_log_path)
        skill_registry = SkillManifestRegistry()
        skill_executor = SkillExecutor(skill_registry, gate, event_store)
        adapters = _adapters(raw_config, base_dir)
        default_token = _default_capability(gate, raw_config, identity)
        runtime_config = _runtime_config(raw_config)
        persistent = PersistentRuntime(
            event_store=event_store,
            adapters=adapters,
            auto_commit_threshold=float(runtime_config.get("auto_commit_threshold", 999.0)),
            max_staged=int(runtime_config.get("max_staged", 50)),
            weight_profile_path=paths.base_dir / "weights.json",
            capability_gate=gate,
            default_capability_id=default_token.token_id if default_token is not None else None,
        )

        memory = BitemporalStore(paths.memory_db_path)
        vectors = VectorIndex(paths.vector_index_path)
        substrate_dir = paths.memory_db_path.parent
        belief_store = BeliefStore(substrate_dir / "beliefs.sqlite")
        goal_store = GoalStore(substrate_dir / "goals.sqlite")
        causal_graph = CausalGraph(substrate_dir / "causal.sqlite", belief_store=belief_store, goal_store=goal_store)
        counterfactual_engine = CounterfactualEngine(substrate_dir / "counterfactual.sqlite", goal_store=goal_store)
        causal_graph.counterfactual_engine = counterfactual_engine
        meta_store = MetaCognitiveStore(substrate_dir / "meta.sqlite")
        identity_store, wallet_provider = _identity_layer(raw_config, paths, gate, default_token, identity)
        fs = _mcpfs(
            raw_config,
            persistent,
            gate,
            event_store,
            memory,
            vectors,
            belief_store,
            goal_store,
            causal_graph,
            counterfactual_engine,
            meta_store,
            identity,
            skill_registry,
            skill_executor,
        )
        if identity_store is not None:
            try:
                fs.root.remove("agents")
            except Exception:
                pass
            fs.root.add(agents_dir(identity_store, wallet_provider, gate))
        registry = getattr(persistent, "_action_registry")
        middleware = CapabilityMiddleware(
            gate=gate,
            registry=registry,
            adapter_name=_default_adapter_name(adapters),
            default_capability_id=default_token.token_id if default_token is not None else None,
            audit_emitter=lambda kind, payload: event_store.append(Event(kind=kind, ts=now_iso(), data=payload)),
        )

        runtime = cls(
            config=raw_config,
            identity=identity,
            paths=paths,
            gate=gate,
            issuer_registry=issuer_registry,
            revocation_store=revocation_store,
            event_store=event_store,
            persistent_runtime=persistent,
            memory=memory,
            vectors=vectors,
            belief_store=belief_store,
            goal_store=goal_store,
            causal_graph=causal_graph,
            counterfactual_engine=counterfactual_engine,
            meta_store=meta_store,
            skill_registry=skill_registry,
            skill_executor=skill_executor,
            mcpfs=fs,
            middleware=middleware,
            adapter_names=[adapter_config.adapter.name for adapter_config in adapters],
            revocation_store_kind=revocation_kind,
            gate_alg=gate_alg,
            default_capability_id=default_token.token_id if default_token is not None else None,
            agent_identity_store=identity_store,
            wallet_provider=wallet_provider,
        )
        if "federation" in raw_config:
            runtime.federation = _federation_node(raw_config, runtime)
            mount_federation(runtime.mcpfs, runtime.federation, runtime.mcpfs.authorizer)
        return runtime

    async def run_async(self) -> None:
        """Run polling and planning loops until shutdown is requested."""

        if self._task is not None and not self._task.done():
            await self._task
            return
        self._shutdown = False
        self._task = asyncio.create_task(self.persistent_runtime.run())
        mcp_config = _mapping(self.config.get("mcp"), "mcp")
        if mcp_config.get("transport") in {"stdio", "http"}:
            self.event_store.append(Event(
                kind="v0_mcp_transport_ready",
                ts=now_iso(),
                data={
                    "transport": mcp_config.get("transport"),
                    "server_name": mcp_config.get("server_name", "agent-environment-lab-v0"),
                },
            ))
        await self._task

    def run_once(self) -> dict[str, Any]:
        """Run one synchronous poll and planning tick."""

        return self.persistent_runtime.run_once()

    def shutdown(self) -> None:
        """Stop loops and close durable resources. Idempotent."""

        if self._shutdown:
            return
        self._shutdown = True
        self.persistent_runtime.stop()
        if self._task is not None and not self._task.done():
            self._task.cancel()
        try:
            self.memory.close()
        except Exception:
            pass
        for store in (
            self.belief_store,
            self.goal_store,
            self.causal_graph,
            self.counterfactual_engine,
            self.meta_store,
        ):
            try:
                store.close()
            except Exception:
                pass
        self.event_store.append(Event(kind="v0_runtime_shutdown", ts=now_iso(), data={"agent_id": self.identity.agent_id}))

    def status(self) -> dict[str, Any]:
        """Return a health snapshot for operators and demos."""

        tokens = getattr(self.gate, "_tokens", {})
        revoked = self.revocation_store.list_revoked(None)
        issuer_keys = getattr(self.issuer_registry, "_keys", {})
        issuers = getattr(self.issuer_registry, "_issuers", {})
        return {
            "ready": not self._shutdown,
            "identity": asdict(self.identity),
            "gate": {
                "algorithm": self.gate_alg,
                "token_count": len(tokens),
                "revoked_count": len(revoked),
                "revocation_store": self.revocation_store_kind,
                "audiences": sorted(getattr(self.gate, "_audiences", set())),
            },
            "issuer_registry": {
                "issuer_count": len(issuers),
                "key_count": len(issuer_keys),
                "issuers": sorted(issuers.keys()),
                "keys": sorted(f"{iss}:{kid}" for iss, kid in issuer_keys.keys()),
            },
            "mcpfs": {
                "root_children": self.mcpfs.ls("/"),
                "node_count": len(self.mcpfs.walk("/", max_depth=5)),
                "mount_paths": _mount_paths(self.config),
            },
            "memory": {
                "fact_count": len(self.memory.list_fact_ids()),
                "vector_count": len(self.vectors.ids()),
                "db_path": str(self.paths.memory_db_path),
            },
            "cognitive_layers": {
                "belief_count": len(self.belief_store.all_current()),
                "active_goal_count": len(self.goal_store.list_active()),
                "causal_node_count": self.causal_graph.count_nodes(),
                "causal_edge_count": self.causal_graph.count_edges(),
                "active_counterfactual_count": len(self.counterfactual_engine.list_active()),
                "active_knowledge_gap_count": len(self.meta_store.active_gaps()),
            },
            "skills": {
                "skill_count": len(self.skill_registry.list_all()),
            },
            "runtime": {
                "adapters": list(self.adapter_names),
                "queue_size": len(self.persistent_runtime.pending),
                "staged_count": len(self.persistent_runtime.review_staged()),
                "events": len(self.event_store.replay()),
                "stats": asdict(self.persistent_runtime.stats),
            },
            "identity_layer": {
                "enabled": self.agent_identity_store is not None,
                "agent_count": 0 if self.agent_identity_store is None else len(self.agent_identity_store.list_agents()),
                "wallet_provider": None if self.wallet_provider is None else "mock",
            },
            "federation": {
                "enabled": self.federation is not None,
                "node_id": None if self.federation is None else self.federation.node_id,
                "peer_count": 0 if self.federation is None else len(self.federation.get_peers()),
            },
        }

    def issue_capability(
        self,
        *,
        adapter: str,
        allowed_actions: Iterable[str],
        granted_capabilities: Iterable[str] = (),
        subject: str | None = None,
        target_ids: Iterable[str] | None = None,
        ttl_seconds: int = 3600,
        caveats: Iterable[str] = (),
    ) -> CapabilityToken:
        return self.gate.issue(
            subject=subject or self.identity.default_subject,
            adapter=adapter,
            allowed_actions=tuple(allowed_actions),
            granted_capabilities=tuple(granted_capabilities),
            target_ids=tuple(target_ids) if target_ids is not None else None,
            ttl_seconds=ttl_seconds,
            caveats=tuple(caveats),
        )

    def ls(self, path: str = "/") -> list[str]:
        return self.mcpfs.ls(path)

    def read(self, path: str, capability_id: str | None = None) -> bytes | str:
        return self.mcpfs.cat(path, capability_id)

    def write(self, path: str, content: bytes | str, capability_id: str | None = None) -> None:
        self.mcpfs.write(path, content, capability_id)

    def invoke_tool(self, tool_name: str, args: dict[str, Any], capability_id: str | None = None) -> dict[str, Any]:
        path = f"/tools/{tool_name}/invoke"
        self.mcpfs.write(path, json.dumps(args, sort_keys=True), capability_id)
        return json.loads(str(self.mcpfs.cat(path)))["last_result"]

    def intercept_tool(self, name: str, args: dict[str, Any], capability_id: str | None = None) -> ToolCallResponse:
        return self.middleware.intercept(ToolCallRequest(name=name, arguments=args, capability_id=capability_id))

    @property
    def coding_agent(self):
        """Return a CodingAgent factory bound to this runtime's gate and middleware."""

        from agent_environment_lab.coding_agent import CodingAgent

        def factory(task_prompt: str, repo_dir: Path, llm_client: Any, max_steps: int = 25) -> CodingAgent:
            return CodingAgent(
                task_prompt=task_prompt,
                repo_dir=repo_dir,
                llm_client=llm_client,
                max_steps=max_steps,
                gate=self.gate,
                middleware=self.middleware,
                subject=self.identity.default_subject,
            )

        return factory

    def insert_memory_fact(
        self,
        *,
        subject: str,
        predicate: str,
        object_value: Any,
        capability_id: str,
        fact_id: str | None = None,
        valid_from: str | None = None,
        tags: list[str] | None = None,
        confidence: float = 1.0,
    ) -> dict[str, Any]:
        payload = {
            "fact_id": fact_id or f"fact_{subject}_{predicate}".replace(":", "_").replace("/", "_"),
            "subject": subject,
            "predicate": predicate,
            "object_value": object_value,
            "valid_from": valid_from or utc_now(),
            "valid_to": None,
            "tx_from": "1970-01-01T00:00:00Z",
            "tx_to": None,
            "source": "v0-runtime",
            "confidence": confidence,
            "tags": tags or [],
            "embedding": toy_embed(f"{subject} {predicate} {object_value}", _vector_dim(self.config)),
        }
        self.mcpfs.write("/memory/insert", json.dumps(payload, sort_keys=True), capability_id)
        return json.loads(str(self.mcpfs.cat("/memory/insert")))["last_result"]

    def query_memory_as_of_valid(self, ts: str, capability_id: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        root = f"/memory/as-of/valid/{quote(ts, safe='')}"
        for fact_id in self.mcpfs.ls(root):
            text = str(self.mcpfs.cat(f"{root}/{fact_id}", capability_id))
            for line in text.splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    def intend(
        self,
        description: str,
        utility_spec: dict[str, Any],
        *,
        priority: float = 0.5,
        parent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Goal:
        """Create and register a first-class goal in the runtime."""

        goal = Goal(
            description=description,
            utility_spec=dict(utility_spec),
            parent_id=parent_id,
            priority=priority,
            metadata=metadata or {},
        )
        self.goal_store.register(goal)
        self.causal_graph.register_node(CausalNode(kind="goal", referent_id=goal.goal_id, description=goal.description))
        return goal

    def evaluation(self, goal_id: str, current_state: dict[str, Any]) -> float:
        """Evaluate a registered goal against a state dictionary."""

        goal = self.goal_store.get(goal_id)
        if goal is None:
            raise KeyError(goal_id)
        return float(evaluate(goal, current_state))

    def believe(
        self,
        proposition: str,
        point_estimate: Any,
        confidence: float,
        evidence_sources: Iterable[str] = (),
        *,
        dependencies: Iterable[str] = (),
    ) -> Belief:
        """Create and register a confidence-bearing belief."""

        belief = Belief(
            proposition=proposition,
            point_estimate=point_estimate,
            confidence=confidence,
            evidence_sources=tuple(evidence_sources),
            dependencies=tuple(dependencies),
        )
        self.belief_store.register(belief)
        self.causal_graph.register_node(CausalNode(kind="belief", referent_id=belief.belief_id, description=belief.proposition))
        return belief

    def surprise_check(self, belief_id: str, observed: Any) -> Surprise:
        """Record a surprise event against a belief and propagate its effects."""

        belief = self.belief_store.get(belief_id)
        if belief is None:
            raise KeyError(belief_id)
        dependent_ids = [belief.belief_id, *belief.dependencies]
        dependent_ids.extend(item.belief_id for item in self.belief_store.dependents_of(belief.belief_id))
        event = make_surprise(belief, observed, dependent_beliefs=dependent_ids)
        for node in self.causal_graph.nodes():
            if node.kind == "belief" and node.referent_id == belief.belief_id:
                self.causal_graph.apply_surprise(node.node_id, event)
        self.counterfactual_engine.apply_surprise(event)
        return event

    def assert_cause(
        self,
        source_id: str,
        target_id: str,
        mechanism: str,
        strength: float,
        evidence_type: str,
        confidence: float,
    ) -> CausalEdge:
        """Assert a direct causal edge in the runtime causal graph."""

        return assert_causal_edge(
            self.causal_graph,
            source_id,
            target_id,
            mechanism,
            strength,
            evidence_type,
            confidence,
        )

    def predict_effects(
        self,
        node_id: str,
        observed_state: dict[str, Any],
        *,
        max_depth: int = 3,
    ) -> dict[str, dict[str, Any]]:
        """Predict downstream effects from an observed causal node state."""

        return propagate(self.causal_graph, node_id, observed_state, max_depth=max_depth)

    def imagine(
        self,
        interventions: Iterable[Intervention],
        current_state: dict[str, Any] | None = None,
        *,
        max_depth: int = 4,
    ) -> CounterfactualBranch:
        """Create, persist, and return a counterfactual branch."""

        actual_state = dict(current_state if current_state is not None else self.counterfactual_engine.current_actual_state)
        branch = imagine_counterfactual(actual_state, list(interventions), self.causal_graph, max_depth=max_depth)
        self.counterfactual_engine.current_actual_state = actual_state
        self.counterfactual_engine.register_branch(branch)
        return branch

    def regret(self, branch_id: str, actual_outcome: dict[str, Any]) -> float:
        """Score regret against a persisted counterfactual branch."""

        branch = self.counterfactual_engine.get(branch_id)
        if branch is None:
            raise KeyError(branch_id)
        return float(counterfactual_regret(actual_outcome, branch, self.goal_store))

    def snapshot_self(self) -> MetaState:
        """Snapshot the runtime's self-model into the meta-cognitive store."""

        return meta_snapshot(
            self.belief_store,
            self.goal_store,
            self.causal_graph,
            self.counterfactual_engine,
            capability_metrics={"denial_rate": 0.0},
            recent_surprise_ids=[],
            meta_store=self.meta_store,
        )

    def knowledge_gaps(self) -> list[KnowledgeGap]:
        """Detect, persist, and return ranked active knowledge gaps."""

        gaps = identify_knowledge_gaps(self.belief_store, self.goal_store, self.causal_graph)
        if not gaps and not self.goal_store.list_active():
            gaps = [
                KnowledgeGap(
                    proposition="No active goals have been declared for the runtime.",
                    importance=0.1,
                )
            ]
        for gap in gaps:
            self.meta_store.register_gap(gap)
        return prioritize_gaps(self.meta_store.active_gaps(), self.goal_store)

    def reflect(self) -> list[Reflection]:
        """Reflect on current state and apply bounded meta-cognitive tie-ins."""

        state = self.snapshot_self()
        history = self.meta_store.state_history()
        reflections = meta_reflect(self.belief_store, self.goal_store, self.causal_graph, state, history=history)
        if not any(reflection.kind == "stuck" for reflection in reflections):
            stuck = detect_stuck(state, self.belief_store, self.goal_store, threshold_seconds=0)
            if stuck is not None:
                reflections.append(stuck)
        if not reflections:
            gaps = self.knowledge_gaps()
            if gaps:
                reflections.append(Reflection(
                    kind="needs_replan",
                    description=f"Identified {len(gaps)} runtime knowledge gaps.",
                    related_goal_ids=tuple(sorted({goal_id for gap in gaps for goal_id in gap.related_goal_ids})),
                    suggested_actions=("investigate_gaps",),
                ))
        for reflection in reflections:
            self.meta_store.register_reflection(reflection)
            if reflection.kind == "consistency_issue":
                self._lower_confidence(reflection.related_belief_ids)
            if reflection.kind == "stuck":
                current_state = {
                    goal.utility_spec.get("metric", goal.goal_id): 0
                    for goal in self.goal_store.all_current()
                }
                for goal_id in reflection.related_goal_ids:
                    for branch in imagine_for_goal(goal_id, current_state, self.causal_graph):
                        self.counterfactual_engine.register_branch(branch)
        return reflections

    def is_stuck(self) -> bool:
        """Return whether the latest self-model indicates stuck work."""

        state = self.snapshot_self()
        return bool(detect_stuck(state, self.belief_store, self.goal_store, threshold_seconds=0))

    def _lower_confidence(self, belief_ids: Iterable[str]) -> None:
        for belief_id in belief_ids:
            belief = self.belief_store.get(belief_id)
            if belief is None:
                continue
            self.belief_store.register(replace(belief, confidence=max(0.0, belief.confidence - 0.1)))


def load_config(path: str | Path) -> dict[str, Any]:
    """Load JSON or the small YAML subset used by the example config."""

    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    data = json.loads(text) if config_path.suffix.lower() == ".json" else _parse_tiny_yaml(text)
    if not isinstance(data, dict):
        raise V0RuntimeConfigError("top-level config must be an object")
    data["__base_dir__"] = str(config_path.parent.resolve())
    return data


def _identity(config: dict[str, Any]) -> RuntimeIdentity:
    raw = _mapping(config.get("identity"), "identity")
    return RuntimeIdentity(
        agent_id=str(raw.get("agent_id") or DEFAULT_AGENT_ID),
        default_subject=str(raw.get("default_subject") or raw.get("agent_id") or DEFAULT_SUBJECT),
    )


def _paths(config: dict[str, Any], base_dir: Path) -> RuntimePaths:
    audit = _mapping(config.get("audit"), "audit")
    memory = _mapping(config.get("memory"), "memory")
    data_dir = _path(memory.get("data_dir") or "data/v0_runtime", base_dir)
    db_path = _path(memory.get("db_path") or data_dir / "memory.sqlite", base_dir)
    vector_path = _path(memory.get("vector_index_path") or db_path.with_suffix(".vectors.json"), base_dir)
    event_log = _path(audit.get("event_log_path") or data_dir / "events.jsonl", base_dir)
    return RuntimePaths(base_dir=base_dir, event_log_path=event_log, memory_db_path=db_path, vector_index_path=vector_path)


def _runtime_config(config: dict[str, Any]) -> dict[str, Any]:
    return _mapping(config.get("runtime"), "runtime")


def _issuer_registry(gate_config: dict[str, Any]) -> IssuerRegistry:
    registry = IssuerRegistry()
    for raw in _list(gate_config.get("issuer_registry"), "gate.issuer_registry"):
        issuer = _mapping(raw, "gate.issuer_registry[]")
        registry.register_issuer(
            iss=_required_str(issuer, "iss", "issuer_registry"),
            kid=_required_str(issuer, "kid", "issuer_registry"),
            alg=str(issuer.get("alg") or "HS256"),  # type: ignore[arg-type]
            verifying_key=_decode_key(_required_str(issuer, "verifying_key", "issuer_registry")),
            issuer_jwks_url=issuer.get("issuer_jwks_url"),
            rotation_grace_seconds=issuer.get("rotation_grace_seconds"),
        )
    return registry


def _revocation_store(config: dict[str, Any], base_dir: Path) -> tuple[DurableRevocationStore, str]:
    raw = config.get("revocation_store", "in_memory")
    if isinstance(raw, str):
        if raw == "in_memory":
            return InMemoryRevocationStore(), "in_memory"
        if raw == "file":
            return FileBackedRevocationStore(_path("data/v0_runtime/revocations.jsonl", base_dir)), "file"
        raise V0RuntimeConfigError(f"unsupported gate.revocation_store: {raw}")
    mapping = _mapping(raw, "gate.revocation_store")
    kind = str(mapping.get("kind") or mapping.get("type") or "in_memory")
    if kind == "in_memory":
        return InMemoryRevocationStore(), "in_memory"
    if kind in {"file", "feed"}:
        store = FileBackedRevocationStore(_path(mapping.get("path") or "data/v0_runtime/revocations.jsonl", base_dir))
        if kind == "feed" and mapping.get("url"):
            RevocationFeed(store).sync(str(mapping["url"]))
        return store, kind
    raise V0RuntimeConfigError(f"unsupported gate.revocation_store.kind: {kind}")


def _signing_key(config: dict[str, Any]) -> bytes:
    return DEFAULT_SIGNING_KEY if "signing_key" not in config else _decode_key(str(config["signing_key"]))


def _verify_gate_boot(
    gate: CapabilityGate,
    alg: str,
    signing_key: bytes,
    registry: IssuerRegistry,
    subject: str,
) -> None:
    if alg not in {"HS256", "EdDSA"}:
        raise V0RuntimeConfigError(f"unsupported gate.alg: {alg}")
    try:
        token = gate.issue(
            subject=subject,
            adapter="v0-runtime",
            allowed_actions=("boot:verify",),
            alg=alg,  # type: ignore[arg-type]
            signing_key=signing_key,
        )
        decision = gate.authorize_action(
            Action(kind="boot:verify", target_id="self", params={}, capability_id=token.token_id),
            "v0-runtime",
            None,
            token.token_id,
        )
    except Exception as exc:
        raise V0RuntimeConfigError(f"gate boot verification failed: {exc}") from exc
    if not decision.allowed:
        raise V0RuntimeConfigError(f"gate boot verification failed: {decision.reason}")
    if alg == "EdDSA":
        registry.register_issuer("local:v0-runtime", "local", "EdDSA", ed25519_public_key_from_seed(signing_key))


def _default_capability(gate: CapabilityGate, config: dict[str, Any], identity: RuntimeIdentity) -> CapabilityToken | None:
    raw = _runtime_config(config)
    if raw.get("issue_default_capability", True) is False:
        return None
    return gate.issue(
        subject=identity.default_subject,
        adapter="*",
        allowed_actions=(
            "mark_triaged",
            "create_task",
            "request_approval",
            "add_internal_note",
            "draft_reply",
            "memory:read",
            "memory:write",
            "memory:vector_search",
            "actions:commit",
            "skill:invoke",
            "skill:publish",
            "identity:read",
            "identity:create",
            "identity:rotate",
            "identity:attest",
            "wallet:read",
            "wallet:debit",
            "wallet:credit",
            "capability:read",
        ),
        granted_capabilities=(
            "triage:read",
            "triage:write_internal",
            "triage:write_draft",
            "memory:read",
            "memory:write",
            "skill:invoke",
            "skill:publish",
            "identity:read",
            "wallet:read",
        ),
        ttl_seconds=int(raw.get("default_capability_ttl_seconds", 3600)),
    )


def _identity_layer(
    config: dict[str, Any],
    paths: RuntimePaths,
    gate: CapabilityGate,
    default_token: CapabilityToken | None,
    runtime_identity: RuntimeIdentity,
) -> tuple[AgentIdentityStore | None, MockWalletProvider | None]:
    raw = _mapping(config.get("identity_layer"), "identity_layer")
    if raw.get("enabled") is not True:
        return None, None
    data_dir = _path(raw.get("data_dir") or paths.base_dir / "data/v0_runtime", paths.base_dir)
    cap_id = default_token.token_id if default_token is not None else None
    store = AgentIdentityStore(
        _path(raw.get("identity_path") or data_dir / "agent_identities.jsonl", paths.base_dir),
        gate=gate,
        admin_capability_id=cap_id,
    )
    wallet = MockWalletProvider(
        _path(raw.get("wallet_path") or data_dir / "agent_wallets.jsonl", paths.base_dir),
        gate=gate,
        capability_id=cap_id,
    )
    if store.lookup(runtime_identity.agent_id) is None:
        store.create_agent(
            runtime_identity.agent_id,
            str(raw.get("display_name") or runtime_identity.agent_id),
            default_subject=runtime_identity.default_subject,
            default_audience=str(raw.get("default_audience") or "fixture"),
            capability_id=cap_id,
        )
    if wallet.balance(runtime_identity.agent_id, cap_id) == 0 and int(raw.get("initial_balance", 0)):
        wallet.credit(runtime_identity.agent_id, int(raw.get("initial_balance", 0)), "identity_layer_bootstrap", cap_id)
    return store, wallet


def _adapters(config: dict[str, Any], base_dir: Path) -> list[AdapterConfig]:
    specs = _list(config.get("adapters") or [{"kind": "Fixture"}], "adapters")
    out: list[AdapterConfig] = []
    for raw in specs:
        spec = {"kind": str(raw)} if isinstance(raw, str) else _mapping(raw, "adapters[]")
        if spec.get("enabled", True) is False:
            continue
        kind = str(spec.get("kind") or spec.get("type") or spec.get("name") or "Fixture").lower()
        poll_interval = float(spec.get("poll_interval", 10.0))
        if kind == "fixture":
            adapter = _fixture_adapter(spec)
        elif kind == "crm":
            adapter = CRMAdapter(str(_path(spec["db_path"], base_dir)) if spec.get("db_path") else None)
        elif kind == "gmail":
            adapter = GmailPollingAdapter(spec.get("token_path"), spec.get("query", "is:unread in:inbox"), int(spec.get("max_results", 15)))
        elif kind == "calendar":
            adapter = CalendarPollingAdapter(spec.get("token_path"), int(spec.get("hours_ahead", 48)))
        else:
            raise V0RuntimeConfigError(f"unsupported adapter kind: {kind}")
        out.append(AdapterConfig(adapter=adapter, poll_interval=poll_interval))
    if not out:
        raise V0RuntimeConfigError("at least one adapter is required")
    return out


def _fixture_adapter(spec: dict[str, Any]) -> FixtureAdapter:
    raw_entities = spec.get("entities") or [_default_fixture_entity()]
    entities: list[Entity] = []
    for raw in _list(raw_entities, "fixture.entities"):
        item = _mapping(raw, "fixture.entities[]")
        entities.append(Entity(
            entity_id=str(item.get("entity_id") or "msg_v0_001"),
            entity_type=str(item.get("entity_type") or "message"),
            attrs=dict(item.get("attrs") or {}),
        ))
    adapter = FixtureAdapter(entities)
    adapter.action_definitions = triage_definitions  # type: ignore[attr-defined]
    adapter.policy_rules = triage_policies  # type: ignore[attr-defined]
    return adapter


def _default_fixture_entity() -> dict[str, Any]:
    return {
        "entity_id": "msg_v0_001",
        "entity_type": "message",
        "attrs": {
            "incoming": True,
            "from": "customer@example.test",
            "subject": "Need help with account export",
            "body": "Please help me review an account export request.",
            "priority": "high",
            "requires_identity_verification": True,
            "contains_sensitive_data_request": True,
            "triaged": False,
        },
    }


def _mcpfs(
    config: dict[str, Any],
    runtime: PersistentRuntime,
    gate: CapabilityGate,
    event_store: EventStore,
    memory: BitemporalStore,
    vectors: VectorIndex,
    belief_store: BeliefStore,
    goal_store: GoalStore,
    causal_graph: CausalGraph,
    counterfactual_engine: CounterfactualEngine,
    meta_store: MetaCognitiveStore,
    identity: RuntimeIdentity,
    skill_registry: SkillManifestRegistry,
    skill_executor: SkillExecutor,
) -> Mcpfs:
    fs = mount_mcpfs(
        runtime,
        gate,
        event_store=event_store,
        config=McpfsMountConfig(
            recent_events=int(_mapping(config.get("mcpfs"), "mcpfs").get("recent_events", 25)),
            agent_id=identity.agent_id,
        ),
    )
    fs.root.remove("memory")
    fs.root.add(memory_dir(memory, vectors, gate))
    for child in ("beliefs", "goals", "causal", "counterfactual", "meta"):
        try:
            fs.root.remove(child)
        except Exception:
            pass
    fs.root.add(beliefs_dir(belief_store, fs.authorizer))
    fs.root.add(goals_dir(goal_store, fs.authorizer))
    fs.root.add(causal_dir(causal_graph, fs.authorizer))
    fs.root.add(counterfactual_dir(counterfactual_engine, causal_graph, goal_store, fs.authorizer, current_state_provider=lambda: {}))
    fs.root.add(meta_dir(
        meta_store,
        fs.authorizer,
        snapshot_cb=lambda: meta_snapshot(
            belief_store,
            goal_store,
            causal_graph,
            counterfactual_engine,
            capability_metrics={"denial_rate": 0.0},
            recent_surprise_ids=[],
            meta_store=meta_store,
        ),
        reflect_cb=lambda: meta_reflect(
            belief_store,
            goal_store,
            causal_graph,
            meta_store.latest_state(),
            history=meta_store.state_history(),
        ),
        gaps_resolve_cb=meta_store.resolve_gap,
    ))
    fs.root.add(skills_dir(skill_registry, skill_executor, fs.authorizer))
    _apply_mount_filter(fs.root, _mount_paths(config))
    return fs


def _federation_node(config: dict[str, Any], runtime: V0Runtime) -> FederationNode:
    raw = _mapping(config.get("federation"), "federation")
    signing_key = None
    if raw.get("signing_key") is not None:
        signing_key = _decode_key(str(raw["signing_key"]))
    node = FederationNode(
        runtime,
        str(raw.get("node_id") or runtime.identity.agent_id),
        signing_key=signing_key,
        endpoint=str(raw.get("endpoint")) if raw.get("endpoint") is not None else None,
    )
    for item in _list(raw.get("peers"), "federation.peers"):
        peer = _mapping(item, "federation.peers[]")
        node.announce(PeerRecord(
            node_id=_required_str(peer, "node_id", "federation.peers[]"),
            public_key=_decode_key(_required_str(peer, "public_key", "federation.peers[]")),
            endpoint=str(peer.get("endpoint") or f"local://{peer['node_id']}"),
            trust_level=str(peer.get("trust_level") or "untrusted"),  # type: ignore[arg-type]
            last_seen=_datetime(peer.get("last_seen")),
        ))
    return node


def _apply_mount_filter(root: DirNode, mount_paths: list[str]) -> None:
    if not mount_paths or "/" in mount_paths:
        return
    allowed = {normalize_path(path).strip("/").split("/")[0] for path in mount_paths}
    for child in list(root.list_children()):
        if child not in allowed:
            root.remove(child)


def _mount_paths(config: dict[str, Any]) -> list[str]:
    raw = _mapping(config.get("mcpfs"), "mcpfs").get("mount_paths")
    if raw is None:
        paths = [
            "/agents",
            "/capabilities",
            "/tools",
            "/adapters",
            "/actions",
            "/events",
            "/policies",
            "/verifiers",
            "/memory",
            "/beliefs",
            "/goals",
            "/causal",
            "/counterfactual",
            "/skills",
            "/meta",
        ]
        if "federation" in config:
            paths.append("/federation")
        return paths
    return [normalize_path(str(path).lstrip("/")) for path in _list(raw, "mcpfs.mount_paths")]


def _vector_dim(config: dict[str, Any]) -> int:
    return int(_mapping(config.get("memory"), "memory").get("vector_dim", 16))


def _default_adapter_name(adapters: list[AdapterConfig]) -> str:
    return adapters[0].adapter.name if adapters else "fixture"


def _path(value: Any, base_dir: Path) -> Path:
    path = value if isinstance(value, Path) else Path(str(value))
    return path if path.is_absolute() else (base_dir / path)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise V0RuntimeConfigError(f"{name} must be an object")
    return dict(value)


def _list(value: Any, name: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise V0RuntimeConfigError(f"{name} must be a list")
    return list(value)


def _required_str(mapping: dict[str, Any], key: str, name: str) -> str:
    if key not in mapping or mapping[key] in {None, ""}:
        raise V0RuntimeConfigError(f"{name}.{key} is required")
    return str(mapping[key])


def _decode_key(value: str) -> bytes:
    if value.startswith("hex:"):
        return bytes.fromhex(value[4:])
    if value.startswith("base64:"):
        return base64.b64decode(value[7:])
    if value.startswith("base64url:"):
        raw = value[10:]
        return base64.urlsafe_b64decode((raw + "=" * (-len(raw) % 4)).encode("ascii"))
    return value.encode("utf-8")


def _datetime(value: Any) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _parse_tiny_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    lines = text.splitlines()
    for index, raw_line in enumerate(lines):
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if stripped.startswith("- "):
            if not isinstance(parent, list):
                raise V0RuntimeConfigError(f"YAML list item has non-list parent: {raw_line}")
            item_text = stripped[2:].strip()
            if not item_text:
                item: Any = {}
                parent.append(item)
                stack.append((indent, item))
            elif ":" in item_text and not _quoted(item_text):
                key, value = item_text.split(":", 1)
                item = {key.strip(): _scalar(value.strip())}
                parent.append(item)
                stack.append((indent, item))
            else:
                parent.append(_scalar(item_text))
            continue
        key, value = stripped.split(":", 1) if ":" in stripped else (stripped, "")
        if not isinstance(parent, dict):
            raise V0RuntimeConfigError(f"YAML mapping entry has non-mapping parent: {raw_line}")
        if value.strip():
            parent[key.strip()] = _scalar(value.strip())
        else:
            child: Any = [] if _next_is_list(lines, index, indent) else {}
            parent[key.strip()] = child
            stack.append((indent, child))
    return root


def _next_is_list(lines: list[str], current_index: int, current_indent: int) -> bool:
    for line in lines[current_index + 1:]:
        stripped = line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        if indent <= current_indent:
            return False
        return stripped.strip().startswith("- ")
    return False


def _scalar(value: str) -> Any:
    if value in {"null", "~"}:
        return None
    if value == "true":
        return True
    if value == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        return [] if not inner else [_scalar(part.strip()) for part in inner.split(",")]
    if _quoted(value):
        return value[1:-1]
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d+", value):
        return float(value)
    return value


def _quoted(value: str) -> bool:
    return (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'"))


__all__ = ["V0Runtime", "V0RuntimeConfigError", "load_config"]
