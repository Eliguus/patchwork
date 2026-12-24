"""Runs an experiment: plans the order, runs each trajectory, grades it, and can resume."""

from __future__ import annotations

import functools
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from .adapters import run_command_agent
from .agent import run_agent
from .config import AgentConfig, Experiment, digest
from .grading import collect_diff, grade
from .leaks import content_leaks, history_leaks, prompt_leaks, scrub_history
from .model import LlamaServer, make_model
from .sandbox import DockerSandbox, InfraError, Sandbox, docker, remove_stale_containers
from .store import Store, TrajectoryWriter
from .tasks import Task

GIB = 1024**3
MODEL_WAIT_SECONDS = 300
say = functools.partial(print, flush=True)


class Environment(Protocol):
    """Creates task sandboxes. Docker for real tasks, plain folders for the demo."""

    def prepare(self, tasks: list[Task]) -> None: ...
    def open(self, task: Task, for_agent: bool) -> Sandbox: ...
    def release(self, tasks: list[Task]) -> None: ...


class DockerEnvironment:
    """Task images from a registry, removed again when no longer needed."""

    def __init__(self, memory: str = "2g", cpus: float = 2.0, keep_images: bool = False,
                 ripgrep: str = "data/bin/rg"):
        self.memory, self.cpus, self.keep = memory, cpus, keep_images
        self.ripgrep = Path(ripgrep)
        self.pulled: set[str] = set()

    def prepare(self, tasks: list[Task]) -> None:
        """Pull missing images."""
        for image in sorted({t.image for t in tasks}):
            if docker("image", "inspect", image, check=False).returncode:
                docker("pull", "-q", image, timeout=3600)
                self.pulled.add(image)

    def open(self, task: Task, for_agent: bool) -> Sandbox:
        """Start a container. The agent's copy also gets ripgrep, in every configuration."""
        box = DockerSandbox(task.image, memory=self.memory, cpus=self.cpus)
        if for_agent and self.ripgrep.exists():
            docker("exec", box.name, "mkdir", "-p", "/opt/patchwork")
            docker("cp", str(self.ripgrep), f"{box.name}:/opt/patchwork/rg")
            docker("exec", box.name, "chmod", "755", "/opt/patchwork/rg")
        return box

    def release(self, tasks: list[Task]) -> None:
        """Delete images that this process pulled. Images you already had are kept."""
        for image in {t.image for t in tasks} & self.pulled:
            if not self.keep:
                docker("image", "rm", image, check=False)
                self.pulled.discard(image)


def plan_runs(exp: Experiment, tasks: list[Task]) -> list[dict[str, Any]]:
    """All runs in order: grouped by repository, random inside each group.

    Grouping lets each image be deleted after use. The random order stops laptop heat or
    background load from always hitting the same configuration.
    """
    rng = random.Random(exp.order_seed)
    repos = sorted({t.repo for t in tasks})
    rng.shuffle(repos)
    plan: list[dict[str, Any]] = []
    for repo in repos:
        group = [{"experiment": exp.name, "task": t.instance_id, "repo": repo, "agent": a.name,
                  "config_hash": a.hash(), "repeat": r}
                 for t in tasks if t.repo == repo for a in exp.agents for r in range(exp.repeats)]
        rng.shuffle(group)
        plan += group
    return [{**run, "position": i} for i, run in enumerate(plan)]


def run_seed(task: str, repeat: int) -> int:
    """Sampling seed. The same for all configurations, different for each repeat."""
    return int(digest([task, repeat])[:7], 16)


def git_state() -> dict[str, Any]:
    """Commit and whether tracked files were modified."""
    def git(*args: str) -> str:
        p = subprocess.run(["git", *args], capture_output=True, text=True,
                           cwd=Path(__file__).parent)
        return p.stdout.strip() if p.returncode == 0 else ""
    return {"commit": git("rev-parse", "HEAD"),
            "modified": bool(git("status", "--porcelain", "--untracked-files=no"))}


def provenance(exp: Experiment, tasks: list[Task]) -> dict[str, Any]:
    """What is needed to repeat the experiment."""
    hardware = Path("hardware.json")
    return {"git": git_state(), "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
            "python": platform.python_version(), "platform": platform.system(),
            "tasks_file": exp.tasks, "tasks_sha256": digest([t.hash() for t in tasks]),
            "models": {a.name: asdict(a.model) for a in exp.agents},
            "limits": {a.name: asdict(a.limits) for a in exp.agents},
            "hardware": json.loads(hardware.read_text()) if hardware.exists() else None}


class Lock:
    """Lets one runner at a time use a results folder. The system frees it on a crash."""

    def __init__(self, root: Path):
        self.file = open(root / "runner.lock", "a+b")  # noqa: SIM115

    def __enter__(self) -> Lock:
        try:
            if os.name == "nt":
                import msvcrt

                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError("another runner is using this results folder") from e
        return self

    def __exit__(self, *_: object) -> None:
        self.file.close()


def solve(env: Environment, task: Task, agent: AgentConfig, seed: int, record) -> dict[str, Any]:
    """Run one agent on one task and grade it. Returns the columns to store."""
    problems = prompt_leaks(task)
    with closing(env.open(task, for_agent=True)) as box:
        base = scrub_history(box)
        problems += history_leaks(box) + content_leaks(box, task)
        if problems:
            raise InfraError(f"leak check failed for {task.instance_id}: {problems}")
        non_root = box.drop_root() if isinstance(box, DockerSandbox) else None
        if agent.kind == "command":
            out = run_command_agent(agent, box, task.public(), seed, record)
        else:
            model = make_model(agent.model, task.instance_id, agent.name)
            out = run_agent(agent, model, box, task.issue, task.interface, seed, record)
        diff = collect_diff(box, base)
    with closing(env.open(task, for_agent=False)) as box:
        result = grade(box, task, diff)
    submitted = out.status == "submitted"
    return {"status": out.status, "resolved": int(submitted and result.resolved),
            "reason": result.reason if submitted else out.status, "steps": out.steps,
            "tokens": out.tokens, "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens, "seconds": out.seconds,
            "bad_calls": out.bad_calls, "grade": json.dumps(asdict(result)),
            "diff": diff.encode("utf-8", errors="replace").decode("utf-8"),
            "extra": json.dumps({"non_root": non_root})}


def check_models(exp: Experiment) -> None:
    """Fail unless every model server that our own agent needs is up and is the right one.

    Outside agents bring their own model, so nothing is assumed about them.
    """
    for settings in {a.model for a in exp.agents
                     if a.kind == "builtin" and a.model.kind == "llama-server"}:
        LlamaServer(settings).verify()


def wait_for_models(exp: Experiment) -> None:
    """Give a crashed model server time to restart. Fails if it is still down afterwards."""
    deadline = time.monotonic() + MODEL_WAIT_SECONDS
    while True:
        try:
            return check_models(exp)
        except InfraError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(5)


def run_experiment(exp: Experiment, tasks: list[Task], store: Store, env: Environment,
                   log: Callable[[str], None] = say,
                   max_runs: int | None = None) -> int:
    """Run everything still pending. Safe to stop at any moment and call again.

    Returns the number of runs finished by this call.
    """
    by_id = {t.instance_id: t for t in tasks}
    fingerprint = digest([asdict(exp), [t.hash() for t in tasks], [a.hash() for a in exp.agents]])
    with Lock(store.root):
        check_models(exp)
        store.create(exp.name, fingerprint, provenance(exp, tasks), exp.agents,
                     plan_runs(exp, tasks))
        if recovered := store.recover(exp.name):
            log(f"requeued {recovered} interrupted run(s)")
        if isinstance(env, DockerEnvironment):
            remove_stale_containers()
        total, finished, repo = len(store.runs(exp.name, only_done=False)), 0, None
        group: list[Task] = []
        try:
            while max_runs is None or finished < max_runs:
                free = shutil.disk_usage(store.root).free / GIB
                if free < exp.min_free_disk_gb:
                    raise RuntimeError(f"only {free:.1f} GB of disk left; stopped, can resume")
                run = store.claim(exp.name)
                if run is None:
                    break
                if run["repo"] != repo:
                    env.release(group)
                    repo, group = run["repo"], [t for t in tasks if t.repo == run["repo"]]
                task = by_id[run["task"]]
                writer = TrajectoryWriter(store.root, run["id"])
                try:
                    env.prepare([task])
                    values = solve(env, task, exp.agent(run["agent"]),
                                   run_seed(run["task"], run["repeat"]), writer)
                except InfraError as e:
                    writer.close()
                    try:  # a crash that heals still counts as a failure of this run
                        wait_for_models(exp)
                    except InfraError as down:  # do not spend the whole queue on a dead server
                        store.recover(exp.name)
                        raise RuntimeError(f"stopped, can resume: {down}") from e
                    again = store.infra_failure(run["id"], str(e), exp.infra_retries)
                    log(f"infrastructure failure on {run['task']} [{run['agent']}], "
                        f"{'will retry' if again else 'giving up'}: {e}")
                    finished += not again
                    continue
                store.finish(run["id"], trajectory=writer.close(), **values)
                finished += 1
                log(f"[{len(store.runs(exp.name))}/{total}] {run['task']} [{run['agent']}] "
                    f"{values['reason']}, {values['steps']} steps, {values['tokens']} tokens, "
                    f"{values['seconds'] / 60:.1f} min")
        finally:
            env.release(group)
    return finished
