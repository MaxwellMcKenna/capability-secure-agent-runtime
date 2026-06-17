"""
Tests for the build mission object model.
"""

import json
import pytest

from agent_environment_lab.ai_native.build_mission_object_model import (
    Mission,
    Wave,
    Task,
    Checkpoint,
    Proof,
    Reviewer,
    StopGoDecision,
    MissionStatus,
    WaveStatus,
    TaskStatus,
    CheckpointStatus,
    ReviewerKind,
    DecisionType,
    InvalidStatusTransitionError,
    ValidationError,
    SerializationError,
    create_mission,
    create_wave,
    create_task,
    create_checkpoint,
    create_proof,
    create_reviewer,
    create_decision,
    all_tasks_completed,
    all_waves_completed,
    all_checkpoints_passed,
    get_latest_decision,
    count_proofs,
)


# ---------------------------------------------------------------------------
# Mission tests
# ---------------------------------------------------------------------------


class TestMission:
    def test_create_mission_defaults(self) -> None:
        m = create_mission("test-mission")
        assert m.name == "test-mission"
        assert m.status == "draft"
        assert m.mission_id != ""
        assert m.created_at != ""
        assert m.updated_at != ""

    def test_create_mission_with_description(self) -> None:
        m = create_mission("test", description="a test mission")
        assert m.description == "a test mission"

    def test_create_mission_with_metadata(self) -> None:
        m = create_mission("test", metadata={"key": "value"})
        assert m.metadata["key"] == "value"

    def test_mission_status_transitions_success(self) -> None:
        m = create_mission("test")
        assert m.status == "draft"
        m.activate()
        assert m.status == "active"
        m.complete()
        assert m.status == "completed"

    def test_mission_status_transitions_pause_resume(self) -> None:
        m = create_mission("test")
        m.activate()
        m.pause()
        assert m.status == "paused"
        m.resume()
        assert m.status == "active"

    def test_mission_status_transitions_fail_retry(self) -> None:
        m = create_mission("test")
        m.activate()
        m.fail()
        assert m.status == "failed"
        m.activate()
        assert m.status == "active"

    def test_mission_status_transitions_cancel(self) -> None:
        m = create_mission("test")
        m.cancel()
        assert m.status == "cancelled"

    def test_mission_invalid_transition_raises(self) -> None:
        m = create_mission("test")
        with pytest.raises(InvalidStatusTransitionError):
            m.complete()  # draft -> completed is invalid

    def test_mission_invalid_transition_from_terminal(self) -> None:
        m = create_mission("test")
        m.activate()
        m.complete()
        with pytest.raises(InvalidStatusTransitionError):
            m.activate()  # completed -> active is invalid

    def test_mission_add_wave(self) -> None:
        m = create_mission("test")
        w = create_wave("wave-1")
        m.add_wave(w)
        assert len(m.waves) == 1
        assert m.waves[0]["name"] == "wave-1"

    def test_mission_add_proof(self) -> None:
        m = create_mission("test")
        p = create_proof("claim-1")
        m.add_proof(p)
        assert len(m.proofs) == 1

    def test_mission_add_decision(self) -> None:
        m = create_mission("test")
        d = create_decision("go", "all good")
        m.add_decision(d)
        assert len(m.decisions) == 1
        assert m.decisions[0]["decision_type"] == "go"

    def test_mission_serialization_roundtrip(self) -> None:
        m = create_mission("test")
        m.activate()
        w = create_wave("wave-1")
        m.add_wave(w)
        d = create_decision("go", "proceed")
        m.add_decision(d)
        data = m.to_dict()
        restored = Mission.from_dict(data)
        assert restored.mission_id == m.mission_id
        assert restored.name == m.name
        assert restored.status == m.status
        assert len(restored.waves) == 1
        assert len(restored.decisions) == 1

    def test_mission_json_roundtrip(self) -> None:
        m = create_mission("test")
        m.activate()
        json_str = m.to_json()
        restored = Mission.from_json(json_str)
        assert restored.mission_id == m.mission_id
        assert restored.name == m.name
        assert restored.status == m.status

    def test_mission_invalid_status_raises(self) -> None:
        with pytest.raises(ValidationError):
            Mission(status="invalid")

    def test_mission_from_dict_empty(self) -> None:
        restored = Mission.from_dict({})
        assert restored.mission_id == ""
        assert restored.name == ""
        assert restored.status == "draft"

    def test_mission_from_json_invalid(self) -> None:
        with pytest.raises(SerializationError):
            Mission.from_json("not json")


# ---------------------------------------------------------------------------
# Wave tests
# ---------------------------------------------------------------------------


class TestWave:
    def test_create_wave_defaults(self) -> None:
        w = create_wave("test-wave")
        assert w.name == "test-wave"
        assert w.status == "pending"
        assert w.wave_id != ""

    def test_wave_status_transitions(self) -> None:
        w = create_wave("test")
        assert w.status == "pending"
        w.activate()
        assert w.status == "active"
        w.complete()
        assert w.status == "completed"

    def test_wave_pause_resume(self) -> None:
        w = create_wave("test")
        w.activate()
        w.pause()
        assert w.status == "paused"
        w.resume()
        assert w.status == "active"

    def test_wave_fail_retry(self) -> None:
        w = create_wave("test")
        w.activate()
        w.fail()
        assert w.status == "failed"
        w.activate()
        assert w.status == "active"

    def test_wave_cancel(self) -> None:
        w = create_wave("test")
        w.cancel()
        assert w.status == "cancelled"

    def test_wave_invalid_transition_raises(self) -> None:
        w = create_wave("test")
        with pytest.raises(InvalidStatusTransitionError):
            w.complete()  # pending -> completed is invalid

    def test_wave_add_task(self) -> None:
        w = create_wave("test")
        t = create_task("task-1")
        w.add_task(t)
        assert len(w.tasks) == 1
        assert w.tasks[0]["name"] == "task-1"

    def test_wave_add_proof(self) -> None:
        w = create_wave("test")
        p = create_proof("claim")
        w.add_proof(p)
        assert len(w.proofs) == 1

    def test_wave_invalid_status_raises(self) -> None:
        with pytest.raises(ValidationError):
            Wave(status="invalid")


# ---------------------------------------------------------------------------
# Task tests
# ---------------------------------------------------------------------------


class TestTask:
    def test_create_task_defaults(self) -> None:
        t = create_task("test-task")
        assert t.name == "test-task"
        assert t.status == "pending"
        assert t.task_id != ""

    def test_task_status_transitions(self) -> None:
        t = create_task("test")
        assert t.status == "pending"
        t.activate()
        assert t.status == "active"
        t.complete()
        assert t.status == "completed"

    def test_task_pause_resume(self) -> None:
        t = create_task("test")
        t.activate()
        t.pause()
        assert t.status == "paused"
        t.resume()
        assert t.status == "active"

    def test_task_fail_retry(self) -> None:
        t = create_task("test")
        t.activate()
        t.fail()
        assert t.status == "failed"
        t.activate()
        assert t.status == "active"

    def test_task_cancel(self) -> None:
        t = create_task("test")
        t.cancel()
        assert t.status == "cancelled"

    def test_task_invalid_transition_raises(self) -> None:
        t = create_task("test")
        with pytest.raises(InvalidStatusTransitionError):
            t.complete()  # pending -> completed is invalid

    def test_task_add_checkpoint(self) -> None:
        t = create_task("test")
        cp = create_checkpoint("cp-1")
        t.add_checkpoint(cp)
        assert len(t.checkpoints) == 1
        assert t.checkpoints[0]["name"] == "cp-1"

    def test_task_add_proof(self) -> None:
        t = create_task("test")
        p = create_proof("claim")
        t.add_proof(p)
        assert len(t.proofs) == 1

    def test_task_invalid_status_raises(self) -> None:
        with pytest.raises(ValidationError):
            Task(status="invalid")


# ---------------------------------------------------------------------------
# Checkpoint tests
# ---------------------------------------------------------------------------


class TestCheckpoint:
    def test_create_checkpoint_defaults(self) -> None:
        cp = create_checkpoint("test-cp")
        assert cp.name == "test-cp"
        assert cp.status == "pending"
        assert cp.checkpoint_id != ""

    def test_checkpoint_status_transitions_success(self) -> None:
        cp = create_checkpoint("test")
        assert cp.status == "pending"
        cp.activate()
        assert cp.status == "active"
        cp.mark_passed()
        assert cp.status == "passed"

    def test_checkpoint_status_transitions_failure(self) -> None:
        cp = create_checkpoint("test")
        cp.activate()
        cp.mark_failed()
        assert cp.status == "failed"

    def test_checkpoint_skip_from_pending(self) -> None:
        cp = create_checkpoint("test")
        cp.skip()
        assert cp.status == "skipped"

    def test_checkpoint_skip_from_active(self) -> None:
        cp = create_checkpoint("test")
        cp.activate()
        cp.skip()
        assert cp.status == "skipped"

    def test_checkpoint_fail_retry(self) -> None:
        cp = create_checkpoint("test")
        cp.activate()
        cp.mark_failed()
        assert cp.status == "failed"
        cp.activate()
        assert cp.status == "active"

    def test_checkpoint_invalid_transition_raises(self) -> None:
        cp = create_checkpoint("test")
        with pytest.raises(InvalidStatusTransitionError):
            cp.mark_passed()  # pending -> passed is invalid

    def test_checkpoint_add_proof(self) -> None:
        cp = create_checkpoint("test")
        p = create_proof("claim")
        cp.add_proof(p)
        assert len(cp.proofs) == 1

    def test_checkpoint_add_reviewer(self) -> None:
        cp = create_checkpoint("test")
        r = create_reviewer("human", "Alice", "go", "looks good")
        cp.add_reviewer(r)
        assert len(cp.reviewers) == 1
        assert cp.reviewers[0]["name"] == "Alice"

    def test_checkpoint_set_decision(self) -> None:
        cp = create_checkpoint("test")
        d = create_decision("go", "proceed")
        cp.set_decision(d)
        assert cp.decision is not None
        assert cp.decision["decision_type"] == "go"

    def test_checkpoint_invalid_status_raises(self) -> None:
        with pytest.raises(ValidationError):
            Checkpoint(status="invalid")


# ---------------------------------------------------------------------------
# Proof tests
# ---------------------------------------------------------------------------


class TestProof:
    def test_create_proof_defaults(self) -> None:
        p = create_proof("claim-1")
        assert p.claim == "claim-1"
        assert p.proof_id != ""
        assert p.timestamp != ""

    def test_create_proof_with_evidence(self) -> None:
        p = create_proof("claim", {"key": "value"}, "verifier-1", 0.95)
        assert p.evidence["key"] == "value"
        assert p.verifier == "verifier-1"
        assert p.confidence == 0.95


# ---------------------------------------------------------------------------
# Reviewer tests
# ---------------------------------------------------------------------------


class TestReviewer:
    def test_create_reviewer_defaults(self) -> None:
        r = create_reviewer()
        assert r.kind == "verifier"
        assert r.reviewer_id != ""

    def test_create_reviewer_human(self) -> None:
        r = create_reviewer("human", "Alice", "go", "approved")
        assert r.kind == "human"
        assert r.name == "Alice"
        assert r.decision == "go"
        assert r.reason == "approved"

    def test_create_reviewer_invalid_kind_raises(self) -> None:
        with pytest.raises(ValidationError):
            Reviewer(kind="invalid")

    def test_create_reviewer_invalid_decision_raises(self) -> None:
        with pytest.raises(ValidationError):
            Reviewer(kind="human", decision="invalid")


# ---------------------------------------------------------------------------
# StopGoDecision tests
# ---------------------------------------------------------------------------


class TestStopGoDecision:
    def test_create_decision_defaults(self) -> None:
        d = create_decision()
        assert d.decision_type == "go"
        assert d.decision_id != ""

    def test_create_decision_with_reviewers_and_proofs(self) -> None:
        r = create_reviewer("human", "Alice", "go")
        p = create_proof("claim")
        d = create_decision("stop", "blocked", reviewers=[r], proofs=[p])
        assert d.decision_type == "stop"
        assert len(d.reviewers) == 1
        assert len(d.proofs) == 1

    def test_create_decision_invalid_type_raises(self) -> None:
        with pytest.raises(ValidationError):
            StopGoDecision(decision_type="invalid")


# ---------------------------------------------------------------------------
# Utility function tests
# ---------------------------------------------------------------------------


class TestUtilities:
    def test_all_tasks_completed_true(self) -> None:
        w = create_wave("test")
        t1 = create_task("t1")
        t1.activate()
        t1.complete()
        t2 = create_task("t2")
        t2.activate()
        t2.complete()
        w.add_task(t1)
        w.add_task(t2)
        assert all_tasks_completed(w) is True

    def test_all_tasks_completed_false(self) -> None:
        w = create_wave("test")
        t1 = create_task("t1")
        t1.activate()
        t1.complete()
        t2 = create_task("t2")
        t2.activate()
        w.add_task(t1)
        w.add_task(t2)
        assert all_tasks_completed(w) is False

    def test_all_tasks_completed_empty(self) -> None:
        w = create_wave("test")
        assert all_tasks_completed(w) is False

    def test_all_waves_completed_true(self) -> None:
        m = create_mission("test")
        w1 = create_wave("w1")
        w1.activate()
        w1.complete()
        w2 = create_wave("w2")
        w2.activate()
        w2.complete()
        m.add_wave(w1)
        m.add_wave(w2)
        assert all_waves_completed(m) is True

    def test_all_waves_completed_false(self) -> None:
        m = create_mission("test")
        w1 = create_wave("w1")
        w1.activate()
        w1.complete()
        w2 = create_wave("w2")
        w2.activate()
        m.add_wave(w1)
        m.add_wave(w2)
        assert all_waves_completed(m) is False

    def test_all_waves_completed_empty(self) -> None:
        m = create_mission("test")
        assert all_waves_completed(m) is False

    def test_all_checkpoints_passed_true(self) -> None:
        t = create_task("test")
        cp1 = create_checkpoint("cp1")
        cp1.activate()
        cp1.mark_passed()
        cp2 = create_checkpoint("cp2")
        cp2.skip()
        t.add_checkpoint(cp1)
        t.add_checkpoint(cp2)
        assert all_checkpoints_passed(t) is True

    def test_all_checkpoints_passed_false(self) -> None:
        t = create_task("test")
        cp1 = create_checkpoint("cp1")
        cp1.activate()
        cp1.mark_passed()
        cp2 = create_checkpoint("cp2")
        cp2.activate()
        cp2.mark_failed()
        t.add_checkpoint(cp1)
        t.add_checkpoint(cp2)
        assert all_checkpoints_passed(t) is False

    def test_all_checkpoints_passed_empty(self) -> None:
        t = create_task("test")
        assert all_checkpoints_passed(t) is True

    def test_get_latest_decision(self) -> None:
        m = create_mission("test")
        assert get_latest_decision(m) is None
        d1 = create_decision("go", "first")
        d2 = create_decision("stop", "second")
        m.add_decision(d1)
        m.add_decision(d2)
        latest = get_latest_decision(m)
        assert latest is not None
        assert latest["decision_type"] == "stop"

    def test_count_proofs_empty(self) -> None:
        m = create_mission("test")
        assert count_proofs(m) == 0

    def test_count_proofs_with_nested(self) -> None:
        m = create_mission("test")
        m.add_proof(create_proof("m1"))
        w = create_wave("w1")
        w.add_proof(create_proof("w1"))
        t = create_task("t1")
        t.add_proof(create_proof("t1"))
        cp = create_checkpoint("cp1")
        cp.add_proof(create_proof("cp1"))
        t.add_checkpoint(cp)
        w.add_task(t)
        m.add_wave(w)
        assert count_proofs(m) == 4


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_mission_cancel_from_draft(self) -> None:
        m = create_mission("test")
        m.cancel()
        assert m.status == "cancelled"

    def test_mission_cancel_from_active(self) -> None:
        m = create_mission("test")
        m.activate()
        m.cancel()
        assert m.status == "cancelled"

    def test_mission_cancel_from_paused(self) -> None:
        m = create_mission("test")
        m.activate()
        m.pause()
        m.cancel()
        assert m.status == "cancelled"

    def test_mission_cancel_from_failed(self) -> None:
        m = create_mission("test")
        m.activate()
        m.fail()
        m.cancel()
        assert m.status == "cancelled"

    def test_wave_cancel_from_pending(self) -> None:
        w = create_wave("test")
        w.cancel()
        assert w.status == "cancelled"

    def test_task_cancel_from_pending(self) -> None:
        t = create_task("test")
        t.cancel()
        assert t.status == "cancelled"

    def test_checkpoint_skip_from_pending(self) -> None:
        cp = create_checkpoint("test")
        cp.skip()
        assert cp.status == "skipped"

    def test_checkpoint_skip_from_active(self) -> None:
        cp = create_checkpoint("test")
        cp.activate()
        cp.skip()
        assert cp.status == "skipped"

    def test_mission_serialization_preserves_nested(self) -> None:
        m = create_mission("test")
        w = create_wave("wave-1")
        t = create_task("task-1")
        cp = create_checkpoint("cp-1")
        cp.activate()
        cp.mark_passed()
        t.add_checkpoint(cp)
        w.add_task(t)
        m.add_wave(w)
        data = m.to_dict()
        restored = Mission.from_dict(data)
        assert len(restored.waves) == 1
        assert len(restored.waves[0]["tasks"]) == 1
        assert len(restored.waves[0]["tasks"][0]["checkpoints"]) == 1
        assert restored.waves[0]["tasks"][0]["checkpoints"][0]["status"] == "passed"

    def test_mission_json_with_unicode(self) -> None:
        m = create_mission("测试任务")
        json_str = m.to_json()
        restored = Mission.from_json(json_str)
        assert restored.name == "测试任务"

    def test_mission_from_dict_partial(self) -> None:
        data = {"name": "partial", "status": "active"}
        m = Mission.from_dict(data)
        assert m.name == "partial"
        assert m.status == "active"
        assert m.mission_id == ""
        assert m.waves == []

    def test_proof_serialization(self) -> None:
        p = create_proof("test", {"a": 1}, "v1", 0.8)
        data = p.__dict__.copy()
        assert data["claim"] == "test"
        assert data["evidence"]["a"] == 1
        assert data["verifier"] == "v1"
        assert data["confidence"] == 0.8

    def test_reviewer_serialization(self) -> None:
        r = create_reviewer("human", "Bob", "stop", "blocked")
        data = r.__dict__.copy()
        assert data["kind"] == "human"
        assert data["name"] == "Bob"
        assert data["decision"] == "stop"
        assert data["reason"] == "blocked"

    def test_decision_serialization(self) -> None:
        d = create_decision("retry", "try again", metadata={"attempt": 2})
        data = d.__dict__.copy()
        assert data["decision_type"] == "retry"
        assert data["reason"] == "try again"
        assert data["metadata"]["attempt"] == 2
