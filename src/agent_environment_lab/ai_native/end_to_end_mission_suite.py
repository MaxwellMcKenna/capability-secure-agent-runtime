"""
End-to-end mission suite for the AI-native substrate.

Orchestrates a human goal through scheduling, authority, work, proof,
commit, memory, and review using the existing command model.
"""

from __future__ import annotations

import tempfile
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from agent_environment_lab.ai_native.command_model import (
    CommandModel,
    AuthorityDeniedError,
    ProofFailedError,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.ai_native.proof_review_queue import ProofReviewQueue


class MissionPhase(str, Enum):
    """Phases of a mission orchestration."""
    PENDING = "pending"
    PLANNING = "planning"
    SCHEDULING = "scheduling"
    AUTHORIZING = "authorizing"
    WORKING = "working"
    PROVING = "proving"
    COMMITTING = "committing"
    REVIEW = "review"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class MissionRun:
    """Represents the state of a mission run."""
    mission_id: str = ""
    goal: str = ""
    phase: str = MissionPhase.PENDING.value
    intents: list[str] = field(default_factory=list)
    work_result: Optional[str] = None
    proof_id: Optional[str] = None
    commit_record_id: Optional[str] = None
    review_item_id: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MissionRun:
        return cls(
            mission_id=data.get("mission_id", ""),
            goal=data.get("goal", ""),
            phase=data.get("phase", MissionPhase.PENDING.value),
            intents=data.get("intents", []),
            work_result=data.get("work_result"),
            proof_id=data.get("proof_id"),
            commit_record_id=data.get("commit_record_id"),
            review_item_id=data.get("review_item_id"),
            error=data.get("error"),
        )


class MissionSuite:
    """Orchestrates a human goal through the full AI-native pipeline."""

    def __init__(self, command_model: CommandModel, proof_review_queue: ProofReviewQueue) -> None:
        self._cm = command_model
        self._review_queue = proof_review_queue

    def run(
        self,
        goal: str,
        grant_id: str,
        *,
        work_command: Optional[list[str]] = None,
        verifier_id: str = "default-verifier",
        branch_dir: Optional[str] = None,
        commit_dest: Optional[str] = None,
    ) -> MissionRun:
        """
        Execute the full mission pipeline.

        Phases:
        1. Create mission
        2. Create intent(s) and add to mission
        3. Schedule and start intent
        4. Issue work grant
        5. Execute work command
        6. Create and verify proof
        7. Commit results
        8. Enqueue proof for review

        Args:
            goal: Human goal description.
            grant_id: Active capability grant ID for authorization checks.
            work_command: Shell command to execute as work (default: echo "mission-complete").
            verifier_id: ID of a registered verifier in the mesh.
            branch_dir: Directory to use as the commit branch source (created if None).
            commit_dest: Destination directory for the commit (created if None).

        Returns:
            MissionRun with the final phase and collected artifacts.
        """
        run = MissionRun(goal=goal)

        # -- Phase 1: Create mission ----------------------------------------
        mission = self._cm.create_mission(
            name=goal[:64],
            description=goal,
            owner="human",
            metadata={"goal": goal},
        )
        run.mission_id = mission.mission_id
        run.phase = MissionPhase.PLANNING.value

        # -- Phase 2: Create intent(s) and attach ---------------------------
        try:
            intent = self._cm.create_intent_cell(owner="human", goal=goal)
            self._cm.add_intent_to_mission(
                mission.mission_id, intent.intent_id, grant_id=grant_id
            )
            run.intents.append(intent.intent_id)
        except AuthorityDeniedError as e:
            run.phase = MissionPhase.FAILED.value
            run.error = str(e)
            return run

        run.phase = MissionPhase.SCHEDULING.value

        # -- Phase 3: Schedule and start ------------------------------------
        try:
            self._cm.register_intent(intent.intent_id, priority=0)
            self._cm.start_intent(intent.intent_id, grant_id=grant_id)
        except AuthorityDeniedError as e:
            run.phase = MissionPhase.FAILED.value
            run.error = str(e)
            return run

        run.phase = MissionPhase.AUTHORIZING.value

        # -- Phase 4: Issue work grant --------------------------------------
        try:
            work_grant = self._cm.issue_grant(
                intent_id=intent.intent_id,
                subject="worker",
                allowed_actions=["command:execute"],
                ttl_seconds=60,
            )
        except AuthorityDeniedError as e:
            run.phase = MissionPhase.FAILED.value
            run.error = str(e)
            return run

        run.phase = MissionPhase.WORKING.value

        # -- Phase 5: Execute work ------------------------------------------
        cmd = work_command if work_command else ["echo", "mission-complete"]
        try:
            exec_result = self._cm.run_command(cmd, grant_id=work_grant.grant_id)
            if exec_result.blocked:
                raise RuntimeError(f"Command blocked: {exec_result.reason}")
            if exec_result.returncode != 0:
                raise RuntimeError(
                    f"Command returned {exec_result.returncode}: {exec_result.stderr}"
                )
            run.work_result = exec_result.stdout
        except (AuthorityDeniedError, RuntimeError, Exception) as e:
            run.phase = MissionPhase.FAILED.value
            run.error = str(e)
            return run

        run.phase = MissionPhase.PROVING.value

        # -- Phase 6: Create and verify proof -------------------------------
        try:
            proof = self._cm.create_proof(
                claim=f"Work completed for: {goal}", scope_kind="commit"
            )
            self._cm.add_evidence_to_proof(
                proof, "stdout", data={"stdout": run.work_result}
            )
            verified_proof = self._cm.verify_proof(
                proof, verifier_id=verifier_id, grant_id=grant_id
            )
            run.proof_id = verified_proof.proof_id
        except (AuthorityDeniedError, ProofFailedError, Exception) as e:
            run.phase = MissionPhase.FAILED.value
            run.error = str(e)
            return run

        run.phase = MissionPhase.COMMITTING.value

        # -- Phase 7: Commit ------------------------------------------------
        branch_path = _ensure_dir(branch_dir, prefix="mission_branch_")
        dest_path = _ensure_dir(commit_dest, prefix="mission_commit_")
        # Create a dummy file in branch for commit to succeed
        (branch_path / "output.txt").write_text(run.work_result or "")

        try:
            proposal = self._cm.propose_commit(
                intent_id=intent.intent_id,
                branch_id=str(branch_path),
                destination=str(dest_path),
                summary=f"Commit for {goal}",
                required_verifiers=[verifier_id],
                grant_id=grant_id,
            )
            decision = self._cm.evaluate_commit(proposal.proposal_id)
            if not decision.allowed:
                raise RuntimeError(f"Commit not allowed: {decision.reason}")
            record = self._cm.execute_commit(proposal.proposal_id, grant_id=grant_id)
            run.commit_record_id = record.record_id
        except (AuthorityDeniedError, RuntimeError, Exception) as e:
            run.phase = MissionPhase.FAILED.value
            run.error = str(e)
            return run

        run.phase = MissionPhase.REVIEW.value

        # -- Phase 8: Review ------------------------------------------------
        try:
            review_item = self._review_queue.enqueue(verified_proof)
            run.review_item_id = review_item.item_id
        except Exception as e:
            run.phase = MissionPhase.FAILED.value
            run.error = str(e)
            return run

        run.phase = MissionPhase.COMPLETED.value
        return run


def _ensure_dir(path: Optional[str], prefix: str = "tmp") -> Path:
    if path is not None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        return p.resolve()
    return Path(tempfile.mkdtemp(prefix=prefix))
