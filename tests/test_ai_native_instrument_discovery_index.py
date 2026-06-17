"""
Tests for InstrumentDiscoveryIndex.
"""
import pytest
from agent_environment_lab.ai_native.instrument_discovery_index import (
    InstrumentDiscoveryIndex,
    InstrumentIndexEntry,
    InstrumentNotFoundError,
    InvalidFilterError,
    DiscoveryIndexError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _entry(instrument_id, capability="echo", trust_domain="local", proof_strength=0.9, cost=1.0, latency=0.5, reputation=5.0, policy_requirements=("human_approval_required", "no_irreversible"), schema_info={"input": {"type": "string"}, "output": {"type": "string"}}):
    return InstrumentIndexEntry(
        instrument_id=instrument_id,
        capability=capability,
        schema_info=schema_info,
        trust_domain=trust_domain,
        proof_strength=proof_strength,
        cost=cost,
        latency=latency,
        reputation=reputation,
        policy_requirements=tuple(policy_requirements),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestInstrumentIndexEntry:
    def test_entry_creation(self):
        entry = _entry("inst-1")
        assert entry.instrument_id == "inst-1"
        assert entry.capability == "echo"
        assert entry.policy_requirements == ("human_approval_required", "no_irreversible")

    def test_entry_to_dict_roundtrip(self):
        entry = _entry("inst-1")
        d = entry.to_dict()
        entry2 = InstrumentIndexEntry.from_dict(d)
        assert entry == entry2

    def test_entry_invalid_id(self):
        with pytest.raises(ValueError):
            InstrumentIndexEntry(
                instrument_id="", capability="x", schema_info={}, trust_domain="local",
                proof_strength=0.5, cost=0.0, latency=0.0, reputation=0.0,
                policy_requirements=(),
            )

    def test_entry_invalid_proof_strength(self):
        with pytest.raises(ValueError):
            _entry("i", proof_strength=-0.1)
        with pytest.raises(ValueError):
            _entry("i", proof_strength=1.2)

    def test_entry_negative_cost(self):
        with pytest.raises(ValueError):
            _entry("i", cost=-0.01)

    def test_entry_negative_latency(self):
        with pytest.raises(ValueError):
            _entry("i", latency=-0.01)


class TestDiscoveryIndexBasics:
    def test_index_and_get(self):
        idx = InstrumentDiscoveryIndex()
        entry = _entry("inst-1")
        idx.index(entry)
        got = idx.get("inst-1")
        assert got is not None
        assert got.instrument_id == "inst-1"

    def test_require_missing_raises(self):
        idx = InstrumentDiscoveryIndex()
        with pytest.raises(InstrumentNotFoundError):
            idx.require("missing")

    def test_remove(self):
        idx = InstrumentDiscoveryIndex()
        entry = _entry("inst-1")
        idx.index(entry)
        assert idx.remove("inst-1") is True
        assert idx.get("inst-1") is None
        assert idx.remove("inst-1") is False

    def test_list_active(self):
        idx = InstrumentDiscoveryIndex()
        idx.index(_entry("a"))
        idx.index(_entry("b"))
        entries = idx.list_active()
        assert len(entries) == 2
        ids = {e.instrument_id for e in entries}
        assert ids == {"a", "b"}

    def test_count(self):
        idx = InstrumentDiscoveryIndex()
        assert idx.count() == 0
        idx.index(_entry("a"))
        assert idx.count() == 1

    def test_index_overwrites_existing(self):
        idx = InstrumentDiscoveryIndex()
        entry = _entry("inst", capability="original")
        idx.index(entry)
        updated = _entry("inst", capability="updated")
        idx.index(updated)
        got = idx.get("inst")
        assert got.capability == "updated"


class TestSearch:
    def setup_method(self):
        self.idx = InstrumentDiscoveryIndex()
        # Populate with varied entries
        self.idx.index(_entry("a", capability="echo", trust_domain="local", proof_strength=0.9, cost=1.0, latency=0.5, reputation=5.0, policy_requirements=("human_approval_required",)))
        self.idx.index(_entry("b", capability="translate", trust_domain="public", proof_strength=0.5, cost=3.0, latency=2.0, reputation=3.0, policy_requirements=("no_external_communication",)))
        self.idx.index(_entry("c", capability="echo", trust_domain="local", proof_strength=0.95, cost=0.5, latency=0.8, reputation=4.0, policy_requirements=("human_approval_required", "no_irreversible")))
        self.idx.index(_entry("d", capability="validate_json", trust_domain="peer", proof_strength=0.8, cost=2.0, latency=1.0, reputation=2.0, policy_requirements=("require_capability",)))

    def test_search_by_capability(self):
        res = self.idx.search(capability="echo")
        ids = {e.instrument_id for e in res}
        assert ids == {"a", "c"}

    def test_search_by_trust_domain(self):
        res = self.idx.search(trust_domain="local")
        ids = {e.instrument_id for e in res}
        assert ids == {"a", "c"}

    def test_search_by_proof_strength_min(self):
        res = self.idx.search(min_proof_strength=0.9)
        ids = {e.instrument_id for e in res}
        assert ids == {"a", "c"}

    def test_search_by_cost_max(self):
        res = self.idx.search(max_cost=1.5)
        ids = {e.instrument_id for e in res}
        assert ids == {"a", "c"}

    def test_search_by_latency_max(self):
        res = self.idx.search(max_latency=0.6)
        ids = {e.instrument_id for e in res}
        assert ids == {"a"}

    def test_search_by_reputation_min(self):
        res = self.idx.search(min_reputation=4.0)
        ids = {e.instrument_id for e in res}
        assert ids == {"a", "c"}

    def test_search_by_required_policies(self):
        # Only entries that have both "human_approval_required" AND "no_irreversible"
        res = self.idx.search(required_policies=["human_approval_required", "no_irreversible"])
        ids = {e.instrument_id for e in res}
        assert ids == {"c"}   # a only has human_approval_required, c has both

    def test_search_by_multiple_filters(self):
        res = self.idx.search(capability="echo", trust_domain="local", min_proof_strength=0.9)
        ids = {e.instrument_id for e in res}
        assert ids == {"a", "c"}   # both match, but adding cost <= 0.5
        res2 = self.idx.search(capability="echo", max_cost=0.5)
        assert {e.instrument_id for e in res2} == {"c"}

    def test_search_no_results(self):
        res = self.idx.search(capability="nonexistent")
        assert res == []

    def test_invalid_filter_status(self):
        with pytest.raises(InvalidFilterError):
            self.idx.search(status="invalid_status")

    def test_invalid_min_proof_strength(self):
        with pytest.raises(InvalidFilterError):
            self.idx.search(min_proof_strength=-0.5)

    def test_invalid_max_cost(self):
        with pytest.raises(InvalidFilterError):
            self.idx.search(max_cost=-1.0)

    def test_invalid_max_latency(self):
        with pytest.raises(InvalidFilterError):
            self.idx.search(max_latency=-1.0)

    def test_search_by_empty_required_policies(self):
        # Empty required_policies should not filter anything
        res = self.idx.search(required_policies=[])
        assert len(res) == 4

    def test_search_by_required_policies_none_matching(self):
        res = self.idx.search(required_policies=["unknown_policy"])
        assert res == []


class TestEdgeCases:
    def test_empty_index(self):
        idx = InstrumentDiscoveryIndex()
        assert idx.search() == []
        assert idx.list_active() == []

    def test_roundtrip_metadata(self):
        idx = InstrumentDiscoveryIndex()
        entry = _entry("meta", capability="test")
        # Metadata is frozen, so create new with metadata
        from copy import copy
        e = InstrumentIndexEntry(
            instrument_id=entry.instrument_id,
            capability=entry.capability,
            schema_info=entry.schema_info,
            trust_domain=entry.trust_domain,
            proof_strength=entry.proof_strength,
            cost=entry.cost,
            latency=entry.latency,
            reputation=entry.reputation,
            policy_requirements=entry.policy_requirements,
            metadata={"custom": 42},
        )
        idx.index(e)
        got = idx.get("meta")
        assert got.metadata == {"custom": 42}
