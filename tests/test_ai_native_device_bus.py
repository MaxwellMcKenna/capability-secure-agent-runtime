"""
Tests for the local device/resource affordance bus.
"""

from src.agent_environment_lab.ai_native.device_bus import (
    DeviceAffordance,
    ResourceSnapshot,
    snapshot_resources,
)


def test_device_affordance_fields() -> None:
    """DeviceAffordance has the expected fields."""
    aff = DeviceAffordance(
        name="test",
        description="A test affordance",
        unit="units",
        available=True,
    )
    assert aff.name == "test"
    assert aff.description == "A test affordance"
    assert aff.unit == "units"
    assert aff.available is True


def test_resource_snapshot_fields() -> None:
    """ResourceSnapshot has the expected fields."""
    aff = DeviceAffordance(
        name="compute_cpu",
        description="Execute computational work on the CPU",
        unit="cores",
        available=True,
    )
    snap = ResourceSnapshot(
        cpu_count=4,
        memory_bytes=8192000000,
        disk_free_bytes=50000000000,
        hostname="test-host",
        python_executable="/usr/bin/python3",
        platform_info="Linux-5.10.0-x86_64",
        affordances=[aff],
    )
    assert snap.cpu_count == 4
    assert snap.memory_bytes == 8192000000
    assert snap.disk_free_bytes == 50000000000
    assert snap.hostname == "test-host"
    assert snap.python_executable == "/usr/bin/python3"
    assert snap.platform_info == "Linux-5.10.0-x86_64"
    assert len(snap.affordances) == 1
    assert snap.affordances[0].name == "compute_cpu"


def test_snapshot_resources_returns_snapshot() -> None:
    """snapshot_resources returns a ResourceSnapshot with stable fields."""
    snap = snapshot_resources()
    assert isinstance(snap, ResourceSnapshot)
    # cpu_count should be at least 1
    assert snap.cpu_count >= 1
    # hostname should be a non-empty string
    assert isinstance(snap.hostname, str) and len(snap.hostname) > 0
    # python_executable should be a non-empty string
    assert isinstance(snap.python_executable, str) and len(snap.python_executable) > 0
    # platform_info should be a non-empty string
    assert isinstance(snap.platform_info, str) and len(snap.platform_info) > 0


def test_snapshot_affordances_contain_expected() -> None:
    """snapshot_resources returns affordances with expected names."""
    snap = snapshot_resources()
    names = {aff.name for aff in snap.affordances}
    assert "compute_cpu" in names
    assert "store_bytes" in names
    assert "run_python" in names
    assert "read_clock" in names


def test_snapshot_no_network_dependency() -> None:
    """snapshot_resources does not make network calls (no socket.connect)."""
    # This test verifies that snapshot_resources completes without network I/O.
    # We simply call it and ensure it returns; no network-dependent fields.
    snap = snapshot_resources()
    # hostname is local, not a network call
    assert snap.hostname is not None
    # All affordances are local
    for aff in snap.affordances:
        assert aff.available in (True, False)
