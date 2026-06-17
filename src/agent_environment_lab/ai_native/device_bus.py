"""
Local device/resource affordance bus for VM resources.

Provides dataclasses and functions to discover local machine resources
and expose them as semantic affordances.
"""

from __future__ import annotations

import dataclasses
import os
import platform
import socket
import sys
from typing import Dict, List, Optional


@dataclasses.dataclass(frozen=True)
class DeviceAffordance:
    """A semantic affordance offered by the local device."""

    name: str
    description: str
    unit: str
    available: bool


@dataclasses.dataclass(frozen=True)
class ResourceSnapshot:
    """A snapshot of local device resources at a point in time."""

    cpu_count: int
    memory_bytes: Optional[int]
    disk_free_bytes: Optional[int]
    hostname: str
    python_executable: str
    platform_info: str
    affordances: List[DeviceAffordance]


def _discover_cpu_count() -> int:
    """Return the number of logical CPUs."""
    return os.cpu_count() or 1


def _discover_memory_bytes() -> Optional[int]:
    """Return total memory in bytes from /proc/meminfo if available."""
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        # Value is in kB
                        return int(parts[1]) * 1024
    except (FileNotFoundError, IOError, ValueError):
        pass
    return None


def _discover_disk_free_bytes(path: str = "/") -> Optional[int]:
    """Return free disk space in bytes for the given path."""
    try:
        stat = os.statvfs(path)
        return stat.f_frsize * stat.f_bavail
    except (AttributeError, OSError):
        return None


def _discover_hostname() -> str:
    """Return the network hostname."""
    return socket.gethostname()


def _discover_python_executable() -> str:
    """Return the path to the Python executable."""
    return sys.executable


def _discover_platform_info() -> str:
    """Return a string describing the platform."""
    return platform.platform()


def _build_affordances(cpu_count: int, memory_bytes: Optional[int]) -> List[DeviceAffordance]:
    """Build the list of semantic affordances based on discovered resources."""
    affordances: List[DeviceAffordance] = []

    affordances.append(
        DeviceAffordance(
            name="compute_cpu",
            description="Execute computational work on the CPU",
            unit="cores",
            available=cpu_count > 0,
        )
    )

    affordances.append(
        DeviceAffordance(
            name="store_bytes",
            description="Persist data to local storage",
            unit="bytes",
            available=True,
        )
    )

    affordances.append(
        DeviceAffordance(
            name="run_python",
            description="Execute Python code in the local interpreter",
            unit="sessions",
            available=True,
        )
    )

    affordances.append(
        DeviceAffordance(
            name="read_clock",
            description="Read the system clock for time-based operations",
            unit="timestamps",
            available=True,
        )
    )

    return affordances


def snapshot_resources() -> ResourceSnapshot:
    """Take a snapshot of local device resources and affordances."""
    cpu_count = _discover_cpu_count()
    memory_bytes = _discover_memory_bytes()
    disk_free_bytes = _discover_disk_free_bytes()
    hostname = _discover_hostname()
    python_executable = _discover_python_executable()
    platform_info = _discover_platform_info()
    affordances = _build_affordances(cpu_count, memory_bytes)

    return ResourceSnapshot(
        cpu_count=cpu_count,
        memory_bytes=memory_bytes,
        disk_free_bytes=disk_free_bytes,
        hostname=hostname,
        python_executable=python_executable,
        platform_info=platform_info,
        affordances=affordances,
    )
