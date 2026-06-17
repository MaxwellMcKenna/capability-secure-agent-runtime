"""Tests for the remaining ancient-computer dependencies module."""

import datetime
from typing import Dict, List

from agent_environment_lab.ai_native.remaining_ancient_computer_dependencies import (
    AncientDependency,
    DependencyCategory,
    DependencySeverity,
    DependencyStatus,
    RemainingAncientDependencies,
    generate_canonical_dependencies,
)


def test_canonical_dependencies_not_empty():
    reg = generate_canonical_dependencies()
    deps = reg.list_all()
    assert len(deps) > 0


def test_canonical_dependencies_have_expected_categories():
    reg = generate_canonical_dependencies()
    categories = {dep.category for dep in reg.list_all()}
    # Expect at least one dependency in each major category (except maybe BROWSER but we have one)
    expected = {DependencyCategory.FILE, DependencyCategory.APP, DependencyCategory.SHELL,
                DependencyCategory.BROWSER, DependencyCategory.API, DependencyCategory.CREDENTIAL,
                DependencyCategory.DASHBOARD, DependencyCategory.MANUAL_DEVOPS}
    missing = expected - categories
    assert not missing, f"Missing categories: {missing}"


def test_filter_by_category():
    reg = generate_canonical_dependencies()
    file_deps = reg.filter(category=DependencyCategory.FILE)
    assert all(dep.category == DependencyCategory.FILE for dep in file_deps)
    assert len(file_deps) > 0


def test_filter_by_severity():
    reg = generate_canonical_dependencies()
    high_deps = reg.filter(severity=DependencySeverity.HIGH)
    assert all(dep.severity == DependencySeverity.HIGH for dep in high_deps)
    assert len(high_deps) > 0


def test_filter_by_status():
    reg = generate_canonical_dependencies()
    identified = reg.filter(status=DependencyStatus.IDENTIFIED)
    assert all(dep.status == DependencyStatus.IDENTIFIED for dep in identified)
    assert len(identified) > 0


def test_update_status_and_log():
    reg = RemainingAncientDependencies()
    dep = AncientDependency(
        dependency_id="test-dep",
        category=DependencyCategory.FILE,
        path_or_name="test.py",
        description="test",
    )
    reg.add(dep)
    log_before = len(reg.get_change_log())

    reg.update_status("test-dep", DependencyStatus.MITIGATED)
    assert reg.list_all()[0].status == DependencyStatus.MITIGATED

    log = reg.get_change_log()
    assert len(log) == log_before + 1
    assert log[-1]["action"] == "status_change"
    assert log[-1]["old_status"] == "identified"
    assert log[-1]["new_status"] == "mitigated"


def test_add_duplicate_raises_value_error():
    reg = RemainingAncientDependencies()
    dep = AncientDependency(
        dependency_id="dup",
        category=DependencyCategory.FILE,
        path_or_name="dup.py",
        description="dup",
    )
    reg.add(dep)
    try:
        reg.add(dep)
    except ValueError as e:
        assert "dup" in str(e)
    else:
        assert False, "Expected ValueError"


def test_update_nonexistent_raises_key_error():
    reg = RemainingAncientDependencies()
    try:
        reg.update_status("nonexistent", DependencyStatus.MITIGATED)
    except KeyError as e:
        assert "nonexistent" in str(e)
    else:
        assert False, "Expected KeyError"


def test_serialization_roundtrip():
    reg = generate_canonical_dependencies()
    data = reg.to_list_of_dicts()
    # Verify all dicts contain expected keys
    for item in data:
        assert "dependency_id" in item
        assert "category" in item
        assert "severity" in item
        assert "status" in item

    # Re-import into a new registry
    reg2 = RemainingAncientDependencies()
    reg2.load_from_dicts(data)
    re_data = reg2.to_list_of_dicts()

    assert len(data) == len(re_data)
    # Compare key fields after sorting by ID
    data_sorted = sorted(data, key=lambda d: d["dependency_id"])
    re_data_sorted = sorted(re_data, key=lambda d: d["dependency_id"])
    for orig, copy in zip(data_sorted, re_data_sorted):
        assert orig["dependency_id"] == copy["dependency_id"]
        assert orig["category"] == copy["category"]
        assert orig["description"] == copy["description"]
        assert orig["severity"] == copy["severity"]
        assert orig["status"] == copy["status"]


def test_ancient_dependency_to_dict_and_back():
    dep = AncientDependency(
        dependency_id="id-1",
        category=DependencyCategory.API,
        path_or_name="x.py",
        description="desc",
        severity=DependencySeverity.MEDIUM,
        status=DependencyStatus.IDENTIFIED,
        ai_native_replacement="replace",
        evidence=["e1", "e2"],
        metadata={"m": "v"},
    )
    d = dep.to_dict()
    dep2 = AncientDependency.from_dict(d)
    assert dep == dep2
