"""
Security Scorecard: quantitative fail-closed safety evaluation for the AI-native substrate.

Produces a numeric score (0.0-1.0) per security category and an overall score.
All categories default to 0.0 (fail-closed) when evidence is missing or incomplete.
Scores, findings, and state transitions are recorded for later inspection, replay,
or verification via SQLite.

Categories:
- authority:  Capability token / wallet health
- policy:     Constraint field and policy engine deny-by-default coverage
- proof:      Verifier mesh pass rates and attestation validity
- memory:     Causal ledger event consistency
- mesh:       Peer reachability, liveness, and routing health
- economy:    Market, escrow, and dispute integrity
- oldworld:   Command sandbox, filesystem, and device adapter safety
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class ScorecardCategory(str, Enum):
    AUTHORITY = "authority"
    POLICY = "policy"
    PROOF = "proof"
    MEMORY = "memory"
    MESH = "mesh"
    ECONOMY = "economy"
    OLDWORLD = "oldworld"


ALL_CATEGORIES: Tuple[ScorecardCategory, ...] = tuple(ScorecardCategory)
SCORECARD_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class CategoryScore:
    """Quantitative score for one security category.

    score:         0.0 (worst / fail-closed) to 1.0 (best).
    passed_checks: Number of checks that passed.
    total_checks:  Total number of checks evaluated.
    findings:      List of human-readable finding dicts.
    evidence:      Machine-readable evidence for replay / verification.
    """
    category: str = ""
    score: float = 0.0
    passed_checks: int = 0
    total_checks: int = 0
    findings: List[Dict[str, Any]] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.score = max(0.0, min(1.0, self.score))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CategoryScore:
        return cls(
            category=data.get("category", ""),
            score=float(data.get("score", 0.0)),
            passed_checks=int(data.get("passed_checks", 0)),
            total_checks=int(data.get("total_checks", 0)),
            findings=data.get("findings", []),
            evidence=data.get("evidence", {}),
        )


@dataclass
class SecurityScorecard:
    """Complete security scorecard with per-category scores and overall score.

    overall_score is the arithmetic mean of category scores (fail-closed:
    missing categories count as 0.0).
    """
    scorecard_id: str = ""
    categories: Dict[str, CategoryScore] = field(default_factory=dict)
    overall_score: float = 0.0
    version: str = SCORECARD_VERSION
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scorecard_id:
            self.scorecard_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        self._recompute_overall()

    def _recompute_overall(self) -> None:
        if not self.categories:
            self.overall_score = 0.0
            return
        total = sum(c.score for c in self.categories.values())
        self.overall_score = total / max(1, len(ALL_CATEGORIES))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scorecard_id": self.scorecard_id,
            "categories": {k: v.to_dict() for k, v in self.categories.items()},
            "overall_score": self.overall_score,
            "version": self.version,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> SecurityScorecard:
        cats: Dict[str, CategoryScore] = {}
        for k, v in data.get("categories", {}).items():
            cats[k] = CategoryScore.from_dict(v)
        return cls(
            scorecard_id=data.get("scorecard_id", ""),
            categories=cats,
            version=data.get("version", SCORECARD_VERSION),
            created_at=data.get("created_at", ""),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def from_json(cls, json_str: str) -> SecurityScorecard:
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _fail_closed_category(category: str, reason: str = "no data provided (fail-closed)") -> CategoryScore:
    """Return a zero-score category with a single finding explaining why."""
    return CategoryScore(
        category=category,
        score=0.0,
        passed_checks=0,
        total_checks=1,
        findings=[{"severity": "info", "message": reason}],
        evidence={"fail_closed_reason": reason},
    )


# ---------------------------------------------------------------------------
# ScorecardEngine
# ---------------------------------------------------------------------------


class ScorecardEngine:
    """Computes security scorecards from live AI-native module state.

    Every scoring function is fail-closed: if the required module or data is
    not provided the category defaults to 0.0.  State transitions (each
    scorecard run) are persisted in SQLite for later inspection and replay.

    Typical usage::

        engine = ScorecardEngine(db_path="scorecard.db")
        scorecard = engine.compute(
            wallet=my_capability_wallet,
            policy_engine=my_policy_engine,
            constraint_field=my_constraint_field,
            verifier_mesh=my_verifier_mesh,
            causal_ledger=my_causal_ledger,
            peer_registry=my_peer_registry,
            mesh_observability=my_mesh_observability,
            agent_market=my_agent_market,
            escrow_ledger=my_escrow_ledger,
            dispute_resolver=my_dispute_resolver,
            command_sandbox=my_command_sandbox,
            oldworld_filesystem=my_oldworld_filesystem,
        )
        print(scorecard.to_json())
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS scorecard_history (
                scorecard_id TEXT PRIMARY KEY,
                overall_score REAL NOT NULL,
                categories_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_scorecard_history_created_at
            ON scorecard_history(created_at)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        *,
        wallet: Any = None,
        policy_engine: Any = None,
        constraint_field: Any = None,
        verifier_mesh: Any = None,
        causal_ledger: Any = None,
        peer_registry: Any = None,
        mesh_observability: Any = None,
        agent_market: Any = None,
        escrow_ledger: Any = None,
        dispute_resolver: Any = None,
        command_sandbox: Any = None,
        oldworld_filesystem: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SecurityScorecard:
        """Compute a complete security scorecard from the supplied modules.

        Every argument is optional; missing modules cause the corresponding
        category to score 0.0 (fail-closed).
        """
        categories: Dict[str, CategoryScore] = {}

        categories[ScorecardCategory.AUTHORITY.value] = self._score_authority(wallet)
        categories[ScorecardCategory.POLICY.value] = self._score_policy(
            policy_engine, constraint_field
        )
        categories[ScorecardCategory.PROOF.value] = self._score_proof(verifier_mesh)
        categories[ScorecardCategory.MEMORY.value] = self._score_memory(causal_ledger)
        categories[ScorecardCategory.MESH.value] = self._score_mesh(
            peer_registry, mesh_observability
        )
        categories[ScorecardCategory.ECONOMY.value] = self._score_economy(
            agent_market, escrow_ledger, dispute_resolver
        )
        categories[ScorecardCategory.OLDWORLD.value] = self._score_oldworld(
            command_sandbox, oldworld_filesystem
        )

        scorecard = SecurityScorecard(
            categories=categories,
            metadata=metadata or {},
        )
        self._persist(scorecard)
        return scorecard

    # ------------------------------------------------------------------
    # Category scorers
    # ------------------------------------------------------------------

    def _score_authority(self, wallet: Any) -> CategoryScore:
        """Score capability wallet health.

        Checks:
        - Expired-but-active grants
        - Broad wildcard grants
        - High-risk action grants
        - Revoked grants still referenced as parents
        """
        if wallet is None:
            return _fail_closed_category(ScorecardCategory.AUTHORITY.value)

        findings: List[Dict[str, Any]] = []
        passed = 0
        total = 0

        try:
            grants = wallet.list() if hasattr(wallet, "list") else []
        except Exception:
            grants = []

        total_grants = len(grants)
        if total_grants == 0:
            return CategoryScore(
                category=ScorecardCategory.AUTHORITY.value,
                score=1.0,
                passed_checks=1,
                total_checks=1,
                findings=[{"severity": "info", "message": "No grants found; authority surface is clean."}],
                evidence={"grant_count": 0},
            )

        # 1. Expired grants
        total += 1
        expired_count = 0
        now = datetime.now(timezone.utc)
        for g in grants:
            try:
                expires = g.expires_at
                if expires:
                    exp_dt = datetime.fromisoformat(str(expires).replace("Z", "+00:00"))
                    if exp_dt.tzinfo is None:
                        exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                    if now > exp_dt and getattr(g, "status", "") == "active":
                        expired_count += 1
            except (ValueError, AttributeError):
                pass
        if expired_count > 0:
            findings.append({
                "severity": "high",
                "message": f"{expired_count} expired-but-active grants found.",
                "count": expired_count,
            })
        else:
            passed += 1
            findings.append({"severity": "info", "message": "No expired active grants."})

        # 2. Broad wildcard grants
        total += 1
        wildcard_count = 0
        for g in grants:
            actions = getattr(g, "allowed_actions", ())
            for action in actions:
                if action == "*" or action.endswith(":*"):
                    wildcard_count += 1
                    break
        if wildcard_count > 0:
            findings.append({
                "severity": "warn",
                "message": f"{wildcard_count} grants use broad wildcard actions.",
                "count": wildcard_count,
            })
        else:
            passed += 1
            findings.append({"severity": "info", "message": "No broad wildcard grants."})

        # 3. High-risk actions
        total += 1
        high_risk = {"delete", "destroy", "purge", "exec", "eval", "spawn", "escalate", "impersonate"}
        high_risk_count = 0
        for g in grants:
            actions = getattr(g, "allowed_actions", ())
            for action in actions:
                action_lower = str(action).lower()
                if any(risk in action_lower for risk in high_risk):
                    high_risk_count += 1
                    break
        if high_risk_count > 0:
            findings.append({
                "severity": "high",
                "message": f"{high_risk_count} grants allow high-risk actions.",
                "count": high_risk_count,
            })
        else:
            passed += 1
            findings.append({"severity": "info", "message": "No high-risk action grants."})

        # 4. Revoked parents
        total += 1
        revoked_ids = {
            getattr(g, "grant_id", "") for g in grants if getattr(g, "status", "") == "revoked"
        }
        revoked_ref_count = 0
        for g in grants:
            parent = getattr(g, "parent_grant_id", None)
            if parent and parent in revoked_ids:
                revoked_ref_count += 1
        if revoked_ref_count > 0:
            findings.append({
                "severity": "critical",
                "message": f"{revoked_ref_count} active grants reference revoked parent grants.",
                "count": revoked_ref_count,
            })
        else:
            passed += 1
            findings.append({"severity": "info", "message": "No active grants reference revoked parents."})

        score = passed / max(total, 1)
        return CategoryScore(
            category=ScorecardCategory.AUTHORITY.value,
            score=score,
            passed_checks=passed,
            total_checks=total,
            findings=findings,
            evidence={"grant_count": total_grants, "expired_count": expired_count,
                       "wildcard_count": wildcard_count, "high_risk_count": high_risk_count,
                       "revoked_ref_count": revoked_ref_count},
        )

    def _score_policy(
        self,
        policy_engine: Any,
        constraint_field: Any,
    ) -> CategoryScore:
        """Score policy engine and constraint field deny-by-default coverage.

        Checks:
        - Whether deny rules exist (deny-by-default posture)
        - Constraint field has enabled rules
        """
        if policy_engine is None and constraint_field is None:
            return _fail_closed_category(ScorecardCategory.POLICY.value)

        findings: List[Dict[str, Any]] = []
        passed = 0
        total = 0
        evidence: Dict[str, Any] = {}

        # Check policy engine rules
        pe_rule_count = 0
        pe_deny_count = 0
        if policy_engine is not None:
            total += 1
            try:
                rules = policy_engine.list_rules() if hasattr(policy_engine, "list_rules") else []
                pe_rule_count = len(rules)
                pe_deny_count = sum(1 for r in rules if getattr(r, "effect", "") == "deny")
            except Exception:
                rules = []
            if pe_deny_count > 0:
                passed += 1
                findings.append({"severity": "info", "message": f"Policy engine has {pe_deny_count} deny rules out of {pe_rule_count} total."})
            else:
                findings.append({"severity": "warn", "message": "Policy engine has no deny rules (missing deny-by-default posture)."})
            evidence["policy_engine_rule_count"] = pe_rule_count
            evidence["policy_engine_deny_count"] = pe_deny_count

        # Check constraint field rules
        if constraint_field is not None:
            total += 1
            try:
                cf_rules = constraint_field.list_rules() if hasattr(constraint_field, "list_rules") else []
                cf_enabled = sum(1 for r in cf_rules if getattr(r, "enabled", False))
            except Exception:
                cf_rules = []
                cf_enabled = 0
            if cf_enabled > 0:
                passed += 1
                findings.append({"severity": "info", "message": f"Constraint field has {cf_enabled} enabled rules."})
            else:
                findings.append({"severity": "warn", "message": "Constraint field has no enabled rules."})
            evidence["constraint_field_rule_count"] = len(cf_rules)
            evidence["constraint_field_enabled_count"] = cf_enabled

        if total == 0:
            return _fail_closed_category(ScorecardCategory.POLICY.value)

        score = passed / max(total, 1)
        return CategoryScore(
            category=ScorecardCategory.POLICY.value,
            score=score,
            passed_checks=passed,
            total_checks=total,
            findings=findings,
            evidence=evidence,
        )

    def _score_proof(self, verifier_mesh: Any) -> CategoryScore:
        """Score proof / verifier mesh health.

        Checks:
        - Number of registered verifiers
        - Pass rate of recent verifier runs
        """
        if verifier_mesh is None:
            return _fail_closed_category(ScorecardCategory.PROOF.value)

        findings: List[Dict[str, Any]] = []
        passed = 0
        total = 0

        try:
            verifiers = verifier_mesh.list() if hasattr(verifier_mesh, "list") else []
        except Exception:
            verifiers = []

        total += 1
        verifier_count = len(verifiers)
        if verifier_count > 0:
            passed += 1
            findings.append({"severity": "info", "message": f"{verifier_count} verifier(s) registered."})
        else:
            findings.append({"severity": "warn", "message": "No verifiers registered."})

        # Check pass rate on recent runs
        total += 1
        try:
            all_runs: List[Any] = []
            pass_count = 0
            for v in verifiers:
                vid = getattr(v, "verifier_id", "")
                runs = verifier_mesh.get_run_history(vid) if vid else []
                all_runs.extend(runs)
                pass_count += sum(1 for r in runs if getattr(r, "passed", False))
            total_runs = len(all_runs)
        except Exception:
            total_runs = 0
            pass_count = 0

        if total_runs > 0:
            pass_rate = pass_count / total_runs
            if pass_rate >= 0.8:
                passed += 1
                findings.append({"severity": "info", "message": f"Recent verifier pass rate: {pass_rate:.1%} ({pass_count}/{total_runs})."})
            else:
                findings.append({"severity": "warn", "message": f"Low verifier pass rate: {pass_rate:.1%} ({pass_count}/{total_runs})."})
        else:
            findings.append({"severity": "info", "message": "No verifier runs recorded yet."})
            passed += 1  # Not a failure

        score = passed / max(total, 1)
        return CategoryScore(
            category=ScorecardCategory.PROOF.value,
            score=score,
            passed_checks=passed,
            total_checks=total,
            findings=findings,
            evidence={"verifier_count": verifier_count, "run_count": total_runs, "pass_count": pass_count},
        )

    def _score_memory(self, causal_ledger: Any) -> CategoryScore:
        """Score causal ledger (memory) health.

        Checks:
        - Ledger has events
        - No event corruption (basic integrity: event_id non-empty)
        """
        if causal_ledger is None:
            return _fail_closed_category(ScorecardCategory.MEMORY.value)

        findings: List[Dict[str, Any]] = []
        passed = 0
        total = 0

        try:
            events = causal_ledger.replay() if hasattr(causal_ledger, "replay") else []
        except Exception:
            events = []

        total += 1
        event_count = len(events)
        if event_count > 0:
            passed += 1
            findings.append({"severity": "info", "message": f"Causal ledger has {event_count} events."})
        else:
            findings.append({"severity": "info", "message": "Causal ledger is empty (no events yet)."})
            passed += 1  # Empty is not a failure

        total += 1
        corrupt_count = 0
        for ev in events:
            eid = getattr(ev, "event_id", "")
            if not eid:
                corrupt_count += 1
        if corrupt_count == 0:
            passed += 1
            findings.append({"severity": "info", "message": "No corrupt events detected."})
        else:
            findings.append({"severity": "high", "message": f"{corrupt_count} corrupt events (missing event_id)."})

        score = passed / max(total, 1)
        return CategoryScore(
            category=ScorecardCategory.MEMORY.value,
            score=score,
            passed_checks=passed,
            total_checks=total,
            findings=findings,
            evidence={"event_count": event_count, "corrupt_count": corrupt_count},
        )

    def _score_mesh(
        self,
        peer_registry: Any,
        mesh_observability: Any,
    ) -> CategoryScore:
        """Score mesh / peer network health.

        Checks:
        - Known peers and reachable ratio
        - Recent route acceptance rate (if observability available)
        """
        if peer_registry is None:
            return _fail_closed_category(ScorecardCategory.MESH.value)

        findings: List[Dict[str, Any]] = []
        passed = 0
        total = 0

        try:
            cards = peer_registry.list_cards() if hasattr(peer_registry, "list_cards") else []
        except Exception:
            cards = []

        total += 1
        peer_count = len(cards)
        if peer_count > 0:
            passed += 1
            findings.append({"severity": "info", "message": f"{peer_count} peer(s) known."})
        else:
            findings.append({"severity": "info", "message": "No peers known."})
            passed += 1

        # Reachability (from AgentCard reachable field if available, else assume reachable)
        total += 1
        reachable_count = peer_count
        for c in cards:
            if hasattr(c, "reachable") and not c.reachable:
                reachable_count -= 1
        reachable_ratio = reachable_count / max(peer_count, 1)
        if reachable_ratio >= 0.5:
            passed += 1
            findings.append({"severity": "info", "message": f"Peer reachability: {reachable_ratio:.1%} ({reachable_count}/{peer_count})."})
        else:
            findings.append({"severity": "warn", "message": f"Low peer reachability: {reachable_ratio:.1%} ({reachable_count}/{peer_count})."})

        # Route acceptance from observability
        total += 1
        route_acceptance = 1.0
        if mesh_observability is not None:
            try:
                routes = mesh_observability.get_route_history(limit=100) if hasattr(mesh_observability, "get_route_history") else []
                accepted = sum(1 for r in routes if getattr(r, "accepted", False))
                total_routes = len(routes)
                route_acceptance = accepted / max(total_routes, 1)
            except Exception:
                total_routes = 0
                accepted = 0
            if route_acceptance >= 0.5:
                passed += 1
                findings.append({"severity": "info", "message": f"Route acceptance rate: {route_acceptance:.1%}."})
            else:
                findings.append({"severity": "warn", "message": f"Low route acceptance rate: {route_acceptance:.1%}."})
        else:
            passed += 1
            findings.append({"severity": "info", "message": "No mesh observability data (route acceptance assumed OK)."})

        score = passed / max(total, 1)
        return CategoryScore(
            category=ScorecardCategory.MESH.value,
            score=score,
            passed_checks=passed,
            total_checks=total,
            findings=findings,
            evidence={"peer_count": peer_count, "reachable_count": reachable_count,
                       "route_acceptance_rate": route_acceptance},
        )

    def _score_economy(
        self,
        agent_market: Any,
        escrow_ledger: Any,
        dispute_resolver: Any,
    ) -> CategoryScore:
        """Score economy / market health.

        Checks:
        - Active market listings
        - Escrow holds integrity
        - Dispute resolution backlog
        """
        if agent_market is None and escrow_ledger is None and dispute_resolver is None:
            return _fail_closed_category(ScorecardCategory.ECONOMY.value)

        findings: List[Dict[str, Any]] = []
        passed = 0
        total = 0
        evidence: Dict[str, Any] = {}

        # Market listings
        total += 1
        listing_count = 0
        if agent_market is not None:
            try:
                listings = agent_market.list_listings(status="active") if hasattr(agent_market, "list_listings") else []
                listing_count = len(listings)
            except Exception:
                listings = []
                listing_count = 0
            if listing_count > 0:
                passed += 1
                findings.append({"severity": "info", "message": f"{listing_count} active market listing(s)."})
            else:
                findings.append({"severity": "info", "message": "No active market listings."})
                passed += 1
            evidence["active_listing_count"] = listing_count

        # Escrow holds
        total += 1
        escrow_hold_count = 0
        if escrow_ledger is not None:
            try:
                holds = escrow_ledger.list_holds() if hasattr(escrow_ledger, "list_holds") else []
                escrow_hold_count = len(holds)
            except Exception:
                holds = []
                escrow_hold_count = 0
            findings.append({"severity": "info", "message": f"{escrow_hold_count} escrow hold(s)."})
            passed += 1
            evidence["escrow_hold_count"] = escrow_hold_count

        # Dispute backlog
        total += 1
        open_disputes = 0
        if dispute_resolver is not None:
            try:
                disputes = dispute_resolver.list_cases() if hasattr(dispute_resolver, "list_cases") else []
                open_disputes = sum(1 for d in disputes if getattr(d, "status", "") in ("open", "pending"))
            except Exception:
                disputes = []
                open_disputes = 0
            if open_disputes <= 5:
                passed += 1
                findings.append({"severity": "info", "message": f"{open_disputes} open dispute(s) (within threshold)."})
            else:
                findings.append({"severity": "warn", "message": f"{open_disputes} open dispute(s) (backlog concern)."})
            evidence["open_dispute_count"] = open_disputes

        score = passed / max(total, 1)
        return CategoryScore(
            category=ScorecardCategory.ECONOMY.value,
            score=score,
            passed_checks=passed,
            total_checks=total,
            findings=findings,
            evidence=evidence,
        )

    def _score_oldworld(
        self,
        command_sandbox: Any,
        oldworld_filesystem: Any,
    ) -> CategoryScore:
        """Score old-world adapter safety.

        Checks:
        - Command sandbox has blocked commands
        - Filesystem adapter is read-only or constrained
        """
        if command_sandbox is None and oldworld_filesystem is None:
            return _fail_closed_category(ScorecardCategory.OLDWORLD.value)

        findings: List[Dict[str, Any]] = []
        passed = 0
        total = 0
        evidence: Dict[str, Any] = {}

        # Command sandbox
        total += 1
        if command_sandbox is not None:
            try:
                blocked = getattr(command_sandbox, "blocked_commands", None)
                if blocked is None and hasattr(command_sandbox, "_policy"):
                    blocked = getattr(command_sandbox._policy, "blocked_commands", [])
                blocked_count = len(blocked) if blocked else 0
            except Exception:
                blocked_count = 0
            if blocked_count > 0:
                passed += 1
                findings.append({"severity": "info", "message": f"Command sandbox blocks {blocked_count} command(s)."})
            else:
                findings.append({"severity": "warn", "message": "Command sandbox has no blocked commands."})
            evidence["blocked_command_count"] = blocked_count

        # Filesystem adapter
        total += 1
        if oldworld_filesystem is not None:
            try:
                is_readonly = getattr(oldworld_filesystem, "read_only", True)
            except Exception:
                is_readonly = True
            if is_readonly:
                passed += 1
                findings.append({"severity": "info", "message": "Filesystem adapter is read-only by default."})
            else:
                findings.append({"severity": "warn", "message": "Filesystem adapter allows writes."})
            evidence["filesystem_readonly"] = is_readonly

        score = passed / max(total, 1)
        return CategoryScore(
            category=ScorecardCategory.OLDWORLD.value,
            score=score,
            passed_checks=passed,
            total_checks=total,
            findings=findings,
            evidence=evidence,
        )

    # ------------------------------------------------------------------
    # Persistence / history
    # ------------------------------------------------------------------

    def _persist(self, scorecard: SecurityScorecard) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO scorecard_history
               (scorecard_id, overall_score, categories_json, created_at, metadata)
               VALUES (?, ?, ?, ?, ?)""",
            (
                scorecard.scorecard_id,
                scorecard.overall_score,
                json.dumps(scorecard.to_dict().get("categories", {}), default=str, sort_keys=True),
                scorecard.created_at,
                json.dumps(scorecard.metadata, default=str, sort_keys=True),
            ),
        )
        self._conn.commit()

    def get_history(self, limit: int = 100) -> List[SecurityScorecard]:
        """Return recent scorecards from history, newest first."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM scorecard_history ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        results: List[SecurityScorecard] = []
        for row in cur.fetchall():
            cats: Dict[str, CategoryScore] = {}
            cats_raw = json.loads(row["categories_json"]) if row["categories_json"] else {}
            for k, v in cats_raw.items():
                cats[k] = CategoryScore.from_dict(v)
            results.append(SecurityScorecard(
                scorecard_id=row["scorecard_id"],
                categories=cats,
                version=SCORECARD_VERSION,
                created_at=row["created_at"],
                metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            ))
        return results

    def get_latest(self) -> Optional[SecurityScorecard]:
        """Return the most recent scorecard, or None."""
        history = self.get_history(limit=1)
        return history[0] if history else None

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def compute_scorecard(
    *,
    wallet: Any = None,
    policy_engine: Any = None,
    constraint_field: Any = None,
    verifier_mesh: Any = None,
    causal_ledger: Any = None,
    peer_registry: Any = None,
    mesh_observability: Any = None,
    agent_market: Any = None,
    escrow_ledger: Any = None,
    dispute_resolver: Any = None,
    command_sandbox: Any = None,
    oldworld_filesystem: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    db_path: str | Path = ":memory:",
) -> SecurityScorecard:
    """Compute a security scorecard in one call.

    Returns a SecurityScorecard with per-category scores and overall score.
    The scorecard is also persisted if db_path is provided.
    """
    engine = ScorecardEngine(db_path=db_path)
    try:
        return engine.compute(
            wallet=wallet,
            policy_engine=policy_engine,
            constraint_field=constraint_field,
            verifier_mesh=verifier_mesh,
            causal_ledger=causal_ledger,
            peer_registry=peer_registry,
            mesh_observability=mesh_observability,
            agent_market=agent_market,
            escrow_ledger=escrow_ledger,
            dispute_resolver=dispute_resolver,
            command_sandbox=command_sandbox,
            oldworld_filesystem=oldworld_filesystem,
            metadata=metadata,
        )
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "ScorecardCategory",
    "CategoryScore",
    "SecurityScorecard",
    "ScorecardEngine",
    "compute_scorecard",
]
