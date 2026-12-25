"""Run the approved first VM feasibility measurement, bounded to two hours.

Revalidates one dev task, runs only its first baseline trajectory, and samples
shared resource use. It never starts main or holdout work or another trajectory.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data/m0-vm-first-probe.json"
LOG = ROOT / "data/m0-vm-first-probe.log"
RESOURCES = ROOT / "data/m0-vm-first-resources.jsonl"


def bounded(command: list[str], deadline: float, log) -> None:
    """Run one stage within the shared deadline, retaining a one-GiB host disk reserve."""
    log.write(json.dumps({"command": command, "started": datetime.now(UTC).isoformat()}) + "\n")
    log.flush()
    child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    try:
        while child.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("the approved two-hour overall budget was reached")
            if shutil.disk_usage(ROOT).free < 1024**3:
                raise RuntimeError("stopped to retain one GiB of host disk")
            try:
                child.wait(timeout=min(2, remaining))
            except subprocess.TimeoutExpired:
                pass
        if child.returncode:
            raise RuntimeError(f"stage exited with code {child.returncode}; see {LOG}")
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def main() -> None:
    """Execute only the specifically approved task/configuration, once."""
    from patchwork.config import load_experiment
    from patchwork.model import LlamaServer
    from patchwork.runner import plan_runs
    from patchwork.tasks import load_tasks, read_list

    if STATE.exists():
        raise RuntimeError("a first-probe record already exists; inspect it before resuming")
    exp = load_experiment(ROOT / "experiments/m0-a40.yaml")
    tasks = read_list(ROOT / exp.tasks, load_tasks(ROOT / "data/tasks.jsonl"))
    first = plan_runs(exp, tasks)[0]
    if (first["task"], first["agent"], first["repeat"]) != ("nolar__kopf-1225", "none", 0):
        raise RuntimeError("the first scheduled run differs from the approved baseline")
    LlamaServer(exp.agent("none").model).verify()
    started = time.monotonic()
    record = {"started_at": datetime.now(UTC).isoformat(), "phase": "validation",
              "approved_overall_seconds": 7200, "task": first["task"], "agent": "none",
              "agent_stage_invoked": False}

    def save() -> None:
        record["wall_seconds"] = time.monotonic() - started
        temporary = STATE.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(STATE)

    save()
    monitor = subprocess.Popen([
        sys.executable, str(ROOT / "scripts/sample_resources.py"), "--pid", str(os.getpid()),
        "--output", str(RESOURCES)], cwd=ROOT)
    try:
        with LOG.open("w", encoding="utf-8", buffering=1) as log:
            bounded([sys.executable, "-m", "patchwork.lab", "validate", "--list", exp.tasks,
                     "--only", first["task"], "--times", "3", "--keep-images",
                     "--output", "data/validation-vm-kopf.json"], started + 7140, log)
            validation = json.loads((ROOT / "data/validation-vm-kopf.json").read_text())[
                first["task"]]
            if not (validation["valid"] and len(validation["gold"]) == 3
                    and len(validation["empty"]) == 3 and validation["non_root"]):
                raise RuntimeError("the task did not pass current-VM validation")
            record.update(phase="agent", agent_stage_invoked=True)
            save()
            bounded([sys.executable, "-m", "patchwork.lab", "run", "--config",
                     "experiments/m0-a40.yaml", "--yes", "--max-runs", "1"],
                    started + 7140, log)
        record["phase"] = "finished"
    except BaseException as error:
        record.update(phase="stopped", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record["finished_at"] = datetime.now(UTC).isoformat()
        save()
        monitor.terminate()
        monitor.wait(timeout=10)


if __name__ == "__main__":
    main()
