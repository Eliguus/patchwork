"""Detect usable resources without dependencies: ``python -m patchwork.hardware``.

Host totals can be misleading inside containers. Model serving must also respect
the memory and CPU quotas assigned to the current workspace.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

GIB = 1024**3


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _positive(value: str) -> int | None:
    try:
        number = int(value)
    except ValueError:
        return None
    # cgroup v1 uses a huge integer to mean unlimited.
    return number if 0 < number < 2**60 else None


def memory_status(meminfo: Path = Path("/proc/meminfo"),
                  cgroup: Path = Path("/sys/fs/cgroup")) -> dict[str, int | None]:
    """Return byte counts for host RAM and the current cgroup, retaining unknowns.

    Raw headroom includes file cache. Availability also credits clean inactive file
    pages that Linux can reclaim, conservatively discounting dirty/writeback pages.
    Other processes sharing the cgroup count against the same budget.
    """
    fields = {}
    for line in _read(meminfo).splitlines():
        key, _, value = line.partition(":")
        parts = value.split()
        if parts and parts[0].isdigit():
            fields[key] = int(parts[0]) * 1024
    limit = _positive(_read(cgroup / "memory.max"))
    used = _read(cgroup / "memory.current")
    stat_path = cgroup / "memory.stat"
    if not (cgroup / "memory.max").exists():
        limit = _positive(_read(cgroup / "memory/memory.limit_in_bytes"))
        used = _read(cgroup / "memory/memory.usage_in_bytes")
        stat_path = cgroup / "memory/memory.stat"
    stats = {}
    for line in _read(stat_path).splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            stats[parts[0]] = int(parts[1])
    inactive = stats.get("total_inactive_file", stats.get("inactive_file", 0))
    dirty = stats.get("total_dirty", stats.get("file_dirty", stats.get("dirty", 0)))
    writeback = stats.get("total_writeback", stats.get("file_writeback",
                                                       stats.get("writeback", 0)))
    reclaimable = max(0, inactive - dirty - writeback)
    remaining = max(0, limit - int(used)) if limit is not None and used.isdigit() else None
    cgroup_available = (max(0, limit - int(used) + min(reclaimable, int(used)))
                        if limit is not None and used.isdigit() else None)
    available = [v for v in (fields.get("MemAvailable"), cgroup_available) if v is not None]
    totals = [v for v in (fields.get("MemTotal"), limit) if v is not None]
    return {"host_total_bytes": fields.get("MemTotal"),
            "host_available_bytes": fields.get("MemAvailable"),
            "cgroup_limit_bytes": limit, "cgroup_remaining_bytes": remaining,
            "cgroup_reclaimable_file_bytes": reclaimable,
            "effective_total_bytes": min(totals) if totals else None,
            "effective_available_bytes": min(available) if available else None}


def free_memory_gb() -> float:
    """Available GiB for the server safety monitor, including Linux cgroup limits."""
    if os.name == "nt":
        status = (ctypes.c_ulonglong * 8)()
        ctypes.cast(status, ctypes.POINTER(ctypes.c_ulong))[0] = 64
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status[4] / GIB
        return float("inf")
    available = memory_status()["effective_available_bytes"]
    return available / GIB if available is not None else float("inf")


def cpu_quota(cgroup: Path = Path("/sys/fs/cgroup")) -> float | None:
    """CPU equivalents allowed by a cgroup v2 or v1 bandwidth quota."""
    parts = _read(cgroup / "cpu.max").split()
    if len(parts) != 2:
        parts = [_read(cgroup / "cpu/cpu.cfs_quota_us"),
                 _read(cgroup / "cpu/cpu.cfs_period_us")]
    quota, period = (_positive(p) for p in parts)
    return quota / period if quota is not None and period is not None else None


def usable_cpu_threads() -> int:
    """Whole worker threads within both affinity and the workspace CPU quota."""
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return max(1, int(min(v for v in (affinity or 1, cpu_quota()) if v is not None)))


def _command(*args: str) -> str | None:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def detect(root: Path = Path(".")) -> dict:
    """Collect a shareable snapshot without usernames, hostnames or serial numbers."""
    cpu = _read(Path("/proc/cpuinfo"))
    model = next((line.split(":", 1)[1].strip() for line in cpu.splitlines()
                  if line.startswith("model name")), platform.processor() or None)
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    quota = cpu_quota()
    disk = shutil.disk_usage(root)
    gpu = _command("nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                   "--format=csv,noheader,nounits")
    gpus = []
    for line in (gpu or "").splitlines():
        name, total, free, driver = (v.strip() for v in line.split(","))
        gpus.append({"model": name, "total_mib": int(total), "free_mib": int(free),
                     "driver": driver})
    return {"schema": 2, "detected_at": dt.datetime.now(dt.UTC).isoformat(),
            "os": platform.system(), "os_release": platform.release(),
            "architecture": platform.machine(),
            "cpu": {"model": model, "host_threads": os.cpu_count(),
                    "affinity_threads": affinity, "quota_cores": quota,
                    "effective_cores": min(v for v in (affinity, quota) if v is not None)},
            "memory": memory_status(), "gpus": gpus,
            "disk": {"total_bytes": disk.total, "free_bytes": disk.free},
            "software": {"python": platform.python_version(),
                         "git": _command("git", "--version"),
                         "ripgrep": (_command("rg", "--version") or "").splitlines()[:1],
                         "docker": _command("docker", "--version"),
                         "docker_server": _command("docker", "info", "--format",
                                                   "{{.ServerVersion}}"),
                         "llama_server_on_path": shutil.which("llama-server") is not None,
                         "ollama": _command("ollama", "--version")},
            "unattended_hours_per_day": {"value": 8, "source": "unconfirmed prompt default"}}


def main() -> None:
    """Print the hardware snapshot; save only when an output path is explicitly given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(detect(), indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
