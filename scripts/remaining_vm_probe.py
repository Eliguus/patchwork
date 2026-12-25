"""Run the explicitly approved five remaining M0 trajectories, within six hours.

Pin task images to the inspected registry digests, validate before each repository,
and retain the outer-host five-GiB reserve throughout downloads and evaluation.
No main/holdout task or additional trajectory can be selected by this controller.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data/m0-vm-remaining.json"
PREFIX = ROOT / "data/m0-vm-remaining"
CONFIG = "experiments/m0-a40.yaml"
EXPERIMENT = "m0-a40-27b-pilot"
EXPECTED = [
    (72, "nolar__kopf-1225", "abcd"),
    (73, "BerriAI__litellm-16550", "abcd"),
    (74, "BerriAI__litellm-16550", "none"),
    (75, "python-markdown__markdown-1587", "none"),
    (76, "python-markdown__markdown-1587", "abcd"),
]
RESERVE = 5 * 1024**3
CAP_SECONDS = 6 * 3600


def queue() -> list[tuple]:
    """Read only the original development queue."""
    with sqlite3.connect(f"file:{ROOT / 'runs/results.sqlite'}?mode=ro", uri=True) as db:
        return db.execute("SELECT id,task,agent,state FROM runs WHERE experiment=? "
                          "ORDER BY position", (EXPERIMENT,)).fetchall()


def check_queue(rows: list[tuple], resume: bool) -> None:
    """Allow only a completed prefix followed by the original pending suffix."""
    if rows[:1] != [(71, "nolar__kopf-1225", "none", "done")]:
        raise RuntimeError("the original baseline must already be complete")
    if [r[:3] for r in rows[1:]] != EXPECTED:
        raise RuntimeError("remaining queue differs from the approved five runs")
    pending = False
    for row in rows[1:]:
        pending |= row[3] == "pending"
        if row[3] not in {"pending", "done"} or (pending and row[3] == "done"):
            raise RuntimeError("expected a completed prefix and a pending suffix")
        if not resume and row[3] != "pending":
            raise RuntimeError("use --resume to continue after inspecting the saved state")


def remaining_seconds(record: dict, now: datetime) -> float:
    """A restart cannot reset the original six-hour deadline."""
    return (datetime.fromisoformat(record["deadline_at"]) - now).total_seconds()


def storage_backend() -> str:
    """Physical cache placement changes resource accounting, not the agent's filesystem."""
    return json.loads((ROOT / "data/docker-vm/manifest.json").read_text()).get(
        "storage_backend", "file")


def check_ram_reserve() -> float | None:
    """Bound the disposable RAM cache as well as the persistent-disk reserve."""
    if storage_backend() != "tmpfs":
        return None
    from patchwork.hardware import free_memory_gb

    available = free_memory_gb()
    if available < 8:
        raise RuntimeError("stopped to preserve eight GiB of estimated available RAM")
    return available


def release_image(image: str, pinned: str, execute) -> None:
    """Removing the final tag may already delete its digest reference as well."""
    for reference in (image, pinned):
        inspected = subprocess.run(["docker", "image", "inspect", reference],
                                   capture_output=True, text=True, timeout=30)
        if inspected.returncode:
            if "no such image" in inspected.stderr.lower():
                continue
            raise RuntimeError(f"image inspection failed: {inspected.stderr[-300:]}")
        execute(["docker", "image", "rm", reference], "image-cleanup")


def ready(resume: bool = False) -> dict[str, dict]:
    """Refuse altered or already-started queues and unapproved configurations."""
    from patchwork.config import load_experiment
    from patchwork.model import LlamaServer

    check_queue(queue(), resume)
    exp = load_experiment(ROOT / CONFIG)
    if exp.name != EXPERIMENT or exp.repeats != 1 or len(exp.agents) != 2:
        raise RuntimeError("experiment design changed")
    for agent in exp.agents:
        if agent.limits.max_wall_seconds != 1800:
            raise RuntimeError("the approved agent deadline changed")
    LlamaServer(exp.agent("none").model).verify()
    if shutil.disk_usage(ROOT).free < RESERVE:
        raise RuntimeError("five-GiB host disk reserve unavailable")
    check_ram_reserve()
    images = json.loads((ROOT / "data/m0-vm-registry-image-budgets.json").read_text())
    return {x["task"]: x for x in images["images"]}


def save(record: dict) -> None:
    """Atomically update the operational record without editing experiment results."""
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(STATE)


def main() -> None:
    """Validate and run the approved repository groups in their frozen queue order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="preflight only; no evaluation")
    parser.add_argument("--resume", action="store_true", help="retain deadline and finished runs")
    args = parser.parse_args()
    if STATE.exists() != args.resume:
        raise RuntimeError("inspect the batch record and use --resume for a continuation")
    images = ready(args.resume)
    now = datetime.now(UTC)
    if args.resume:
        record = json.loads(STATE.read_text())
        if record["phase"] != "stopped" or remaining_seconds(record, now) <= 60:
            raise RuntimeError("batch must be stopped with time left before its original deadline")
    if args.check:
        print(json.dumps({"remaining": [r for r in queue() if r[3] == "pending"],
                          "overall_cap_seconds": CAP_SECONDS,
                          "outer_disk_reserve_bytes": RESERVE}, indent=2))
        return

    started, wall_start = time.monotonic(), datetime.now(UTC)
    if args.resume:
        STATE.with_name(STATE.stem + "-before-resume-" +
                        wall_start.strftime("%Y%m%dT%H%M%SZ") + ".json").write_text(
                            json.dumps(record, indent=2) + "\n")
        record.setdefault("prior_stops", []).append({
            key: record.pop(key) for key in ("error", "finished_at", "wall_seconds")
            if key in record})
        record["resumed_at"] = wall_start.isoformat()
    else:
        record = {"started_at": wall_start.isoformat(),
                  "deadline_at": (wall_start + timedelta(seconds=CAP_SECONDS)).isoformat(),
                  "approved_overall_seconds": CAP_SECONDS,
                  "approval": "user: do it, finish it all; approves preceding five-run proposal",
                  "expected": EXPECTED, "stages": [], "image_digests": images}
    record["phase"] = "preflight"
    deadline = started + remaining_seconds(record, wall_start) - 60
    save(record)
    Path(str(PREFIX) + ".pid").write_text(str(os.getpid()) + "\n")

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"controller received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    observer = subprocess.Popen([
        sys.executable, str(ROOT / "scripts/sample_resources.py"), "--pid", str(os.getpid()),
        "--output", str(PREFIX) + "-resources.jsonl"], cwd=ROOT)
    with (ROOT / "data/validation-vm-kopf.json").open() as stream:
        validation = json.load(stream)
    validation_path = ROOT / "data/validation-vm-remaining.json"
    if not validation_path.exists():
        validation_path.write_text(json.dumps(validation, indent=2) + "\n")

    with Path(str(PREFIX) + ".log").open("a", buffering=1) as log, Path(
            str(PREFIX) + "-disk.jsonl").open("a", buffering=1) as disk:

        def bounded(command: list[str], phase: str) -> None:
            record.update(phase=phase, command=command)
            stage = {"phase": phase, "command": command,
                     "started_at": datetime.now(UTC).isoformat()}
            record["stages"].append(stage)
            save(record)
            log.write(json.dumps(stage) + "\n")
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
            try:
                while child.poll() is None:
                    free = shutil.disk_usage(ROOT).free
                    available_ram = check_ram_reserve()
                    stat = (ROOT / "data/docker-vm/root.qcow2").stat()
                    disk.write(json.dumps({"recorded_at": datetime.now(UTC).isoformat(),
                                           "phase": phase, "host_free_bytes": free,
                                           "storage_backend": storage_backend(),
                                           "estimated_available_ram_gib": available_ram,
                                           "vm_overlay_allocated_bytes": stat.st_blocks * 512,
                                           "vm_overlay_file_bytes": stat.st_size}) + "\n")
                    if free < RESERVE:
                        raise RuntimeError("stopped to preserve five GiB of host disk")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("approved six-hour batch cap reached")
                    try:
                        child.wait(timeout=min(2, remaining))
                    except subprocess.TimeoutExpired:
                        pass
                if child.returncode:
                    raise RuntimeError(f"{phase} exited {child.returncode}; see batch log")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGINT)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                stage.update(finished_at=datetime.now(UTC).isoformat(),
                             returncode=child.returncode)
                save(record)

        try:
            groups: dict[str, int] = {}
            for _, task, _, state in queue():
                if state == "pending":
                    groups[task] = groups.get(task, 0) + 1
            for task, count in groups.items():
                record["task"] = task
                image = images[task]
                pinned = image["image"].rsplit(":", 1)[0] + "@" + image["digest"]
                bounded(["docker", "pull", "-q", pinned], "image")
                bounded(["docker", "tag", pinned, image["image"]], "image-tag")
                bounded([sys.executable, "-m", "patchwork.lab", "validate", "--list",
                         "experiments/tasks/m0-a40.json", "--only", task, "--times", "3",
                         "--keep-images", "--output", str(validation_path)], "validation")
                checked = json.loads(validation_path.read_text())[task]
                if not (checked["valid"] and checked["non_root"] and
                        checked["gold"] == ["resolved"] * 3 and
                        checked["empty"] == ["tests failed"] * 3):
                    raise RuntimeError(f"validation failed for {task}; no agent run started")
                before = [r for r in queue() if r[3] == "pending"]
                if any(r[1] != task for r in before[:count]) or len(before[:count]) != count:
                    raise RuntimeError("the next runs no longer match the validated task")
                bounded([sys.executable, "-m", "patchwork.lab", "run", "--config", CONFIG,
                         "--yes", "--max-runs", str(count), "--minutes", "18.3",
                         "--hours-per-day", "6", "--disk-gb", "4.972"], "agent-and-grade")
                # Only these exact pinned images belong to this bounded experiment.
                release_image(image["image"], pinned, bounded)
            if any(r[3] != "done" for r in queue()):
                raise RuntimeError("batch ended without all six original rows complete")
            record["phase"] = "finished"
        except BaseException as error:
            record.update(phase="stopped", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            record.update(finished_at=datetime.now(UTC).isoformat(),
                          wall_seconds=(datetime.now(UTC) - datetime.fromisoformat(
                              record["started_at"])).total_seconds(), final_queue=queue())
            save(record)
            observer.terminate()
            observer.wait(timeout=10)


if __name__ == "__main__":
    main()
