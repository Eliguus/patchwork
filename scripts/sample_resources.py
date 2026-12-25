"""Sample shared workspace RAM and GPU use while an owned experiment process runs.

Measurements are samples, not continuous peaks. Cgroup values can include other
processes sharing the workspace and are kept separate from reclaimable file cache.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path


def sample() -> dict:
    """Read resource counters without changing resource limits or process state."""
    row = {"recorded_at": datetime.now(UTC).isoformat()}
    root = Path("/sys/fs/cgroup")
    for name in ("memory.current", "memory.peak"):
        try:
            row[name] = int((root / name).read_text())
        except (OSError, ValueError):
            row[name] = None
    try:
        stats = dict(line.split() for line in (root / "memory.stat").read_text().splitlines())
        row["memory_breakdown"] = {k: int(stats[k]) for k in (
            "anon", "file", "inactive_file", "file_dirty", "file_writeback", "shmem")
                                  if k in stats}
    except (OSError, ValueError):
        row["memory_breakdown"] = {}
    try:
        out = subprocess.run([
            "nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        row["gpus"] = [dict(zip(("used_mib", "total_mib", "utilization_percent"),
                                 map(int, line.split(",")), strict=True))
                       for line in out.stdout.splitlines()] if out.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired, ValueError):
        row["gpus"] = []
    return row


def main() -> None:
    """Append samples until the explicitly supplied experiment PID exits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    if args.pid < 1 or args.interval <= 0:
        parser.error("PID and interval must be positive")
    with args.output.open("a", encoding="utf-8", buffering=1) as out:
        while Path(f"/proc/{args.pid}").exists():
            out.write(json.dumps(sample()) + "\n")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
