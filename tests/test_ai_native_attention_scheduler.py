"""Tests for the attention scheduler."""

import time
import math
import pytest
from src.agent_environment_lab.ai_native.attention_scheduler import (
    AttentionItem,
    AttentionDecision,
    AttentionScheduler,
)


class TestAttentionScheduler:
    """Test suite for AttentionScheduler."""

    def test_enqueue_and_next(self):
        """Basic enqueue and retrieval."""
        scheduler = AttentionScheduler(":memory:")
        id1 = scheduler.enqueue("human", "Fix login bug", urgency=5.0, risk=8.0)
        id2 = scheduler.enqueue("model", "Refactor auth", urgency=3.0, risk=2.0)
        items = scheduler.next(limit=10)
        assert len(items) == 2
        # Higher risk/urgency should have higher score
        assert items[0].id == id1
        assert items[1].id == id2
        scheduler.close()

    def test_scoring_order(self):
        """Items with higher risk, urgency, uncertainty, near deadline, irreversible come first."""
        scheduler = AttentionScheduler(":memory:")
        # Low priority
        id_low = scheduler.enqueue("human", "Low", urgency=1, risk=1, uncertainty=1)
        # High risk
        id_high_risk = scheduler.enqueue("human", "High risk", urgency=1, risk=10, uncertainty=1)
        # High urgency
        id_high_urg = scheduler.enqueue("human", "High urgency", urgency=10, risk=1, uncertainty=1)
        # High uncertainty
        id_high_unc = scheduler.enqueue("human", "High uncertainty", urgency=1, risk=1, uncertainty=10)
        # Irreversible
        id_irrev = scheduler.enqueue("human", "Irreversible", urgency=1, risk=1, uncertainty=1, reversible=False)
        # Near deadline (1 second from now)
        near_deadline = time.time() + 1
        id_deadline = scheduler.enqueue("human", "Near deadline", urgency=1, risk=1, uncertainty=1, deadline=near_deadline)

        items = scheduler.next(limit=10)
        ids_in_order = [item.id for item in items]

        # All should be present
        assert id_low in ids_in_order
        assert id_high_risk in ids_in_order
        assert id_high_urg in ids_in_order
        assert id_high_unc in ids_in_order
        assert id_irrev in ids_in_order
        assert id_deadline in ids_in_order

        # The low priority item should be last (lowest score)
        assert ids_in_order[-1] == id_low

        # Irreversible and deadline items should be near the top
        assert ids_in_order.index(id_irrev) < ids_in_order.index(id_low)
        assert ids_in_order.index(id_deadline) < ids_in_order.index(id_low)

        scheduler.close()

    def test_defer(self):
        """Deferred items should not appear in next() until after the defer time."""
        scheduler = AttentionScheduler(":memory:")
        item_id = scheduler.enqueue("human", "Defer me", urgency=5, risk=5)
        # Defer far into the future
        scheduler.defer(item_id, time.time() + 1000)
        items = scheduler.next(limit=10)
        assert len(items) == 0
        scheduler.close()

    def test_defer_then_available(self):
        """After defer time passes, item should become available."""
        scheduler = AttentionScheduler(":memory:")
        item_id = scheduler.enqueue("human", "Defer short", urgency=5, risk=5)
        # Defer to 0.1 seconds in the past (immediately available)
        scheduler.defer(item_id, time.time() - 0.1)
        items = scheduler.next(limit=10)
        assert len(items) == 1
        assert items[0].id == item_id
        scheduler.close()

    def test_complete(self):
        """Completed items should not appear in next()."""
        scheduler = AttentionScheduler(":memory:")
        item_id = scheduler.enqueue("human", "Complete me", urgency=5, risk=5)
        scheduler.complete(item_id)
        items = scheduler.next(limit=10)
        assert len(items) == 0
        scheduler.close()

    def test_persistence(self):
        """Items should persist across scheduler instances when using a file DB."""
        import tempfile
        import os
        db_fd, db_path = tempfile.mkstemp(suffix=".db")
        os.close(db_fd)
        try:
            scheduler1 = AttentionScheduler(db_path)
            id1 = scheduler1.enqueue("human", "Persist me", urgency=5, risk=5)
            scheduler1.close()

            scheduler2 = AttentionScheduler(db_path)
            items = scheduler2.next(limit=10)
            assert len(items) == 1
            assert items[0].id == id1
            assert items[0].title == "Persist me"
            scheduler2.close()
        finally:
            os.unlink(db_path)

    def test_score_formula_components(self):
        """Verify that the score formula correctly weights components."""
        scheduler = AttentionScheduler(":memory:")
        # Base score: urgency*1 + risk*2 + uncertainty*1.5 = 1+2+1.5 = 4.5
        id_base = scheduler.enqueue("test", "Base", urgency=1, risk=1, uncertainty=1)
        item_base = scheduler.get_item(id_base)
        assert math.isclose(item_base.score, 4.5, rel_tol=1e-6)

        # Irreversible adds 5: 4.5 + 5 = 9.5
        id_irrev = scheduler.enqueue("test", "Irrev", urgency=1, risk=1, uncertainty=1, reversible=False)
        item_irrev = scheduler.get_item(id_irrev)
        assert math.isclose(item_irrev.score, 9.5, rel_tol=1e-6)

        # Deadline in 1 hour: hours_until=1, boost = max(0, 10-1) = 9, total = 4.5+9 = 13.5
        deadline = time.time() + 3600
        id_dead = scheduler.enqueue("test", "Deadline", urgency=1, risk=1, uncertainty=1, deadline=deadline)
        item_dead = scheduler.get_item(id_dead)
        assert math.isclose(item_dead.score, 13.5, rel_tol=1e-6)

        scheduler.close()

    def test_next_limit(self):
        """next() should respect the limit parameter."""
        scheduler = AttentionScheduler(":memory:")
        for i in range(20):
            scheduler.enqueue("test", f"Item {i}", urgency=1, risk=1)
        items = scheduler.next(limit=5)
        assert len(items) == 5
        scheduler.close()

    def test_get_item_nonexistent(self):
        """get_item should return None for missing IDs."""
        scheduler = AttentionScheduler(":memory:")
        assert scheduler.get_item(999) is None
        scheduler.close()

    def test_complete_nonexistent(self):
        """complete should return False for missing IDs."""
        scheduler = AttentionScheduler(":memory:")
        assert scheduler.complete(999) is False
        scheduler.close()

    def test_defer_nonexistent(self):
        """defer should return False for missing IDs."""
        scheduler = AttentionScheduler(":memory:")
        assert scheduler.defer(999, time.time() + 100) is False
        scheduler.close()
