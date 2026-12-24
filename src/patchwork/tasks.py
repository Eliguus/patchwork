"""Tasks: what the agent may see, what only the grader may see, and fixed task lists."""

from __future__ import annotations

import json
import random
import re
import shlex
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import digest


@dataclass(frozen=True)
class PublicTask:
    """The part of a task that may reach the agent."""

    instance_id: str
    repo: str
    image: str
    issue: str
    interface: str = ""


@dataclass(frozen=True)
class Task:
    """A full task. Hand agents ``public()``, never this object."""

    instance_id: str
    repo: str
    base_commit: str
    created_at: str
    image: str
    issue: str
    interface: str
    patch: str
    test_patch: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    test_command: str

    def public(self) -> PublicTask:
        """The agent's view."""
        return PublicTask(self.instance_id, self.repo, self.image, self.issue, self.interface)

    def hash(self) -> str:
        """Content hash, so a changed dataset cannot go unnoticed."""
        return digest(asdict(self))

    @property
    def files_changed(self) -> int:
        """Files the gold patch touches (the dataset's own field is always 0)."""
        return len(patch_files(self.patch))

    @property
    def lines_changed(self) -> int:
        """Added plus removed lines in the gold patch."""
        return len(re.findall(r"^[+-](?![+-]{2} )", self.patch, re.M))


def patch_files(patch: str) -> list[str]:
    """Paths a git diff touches, after the change."""
    return re.findall(r"^diff --git a/.+? b/(.+)$", patch, re.M)


def from_row(row: dict[str, Any]) -> Task:
    """Convert a SWE-rebench row."""
    return Task(
        instance_id=row["instance_id"], repo=row["repo"], base_commit=row["base_commit"],
        created_at=row["created_at"], image=row["docker_image"] or row["image_name"],
        issue=row["problem_statement"], interface=row.get("interface") or "",
        patch=row["patch"], test_patch=row["test_patch"],
        fail_to_pass=tuple(row["FAIL_TO_PASS"]), pass_to_pass=tuple(row["PASS_TO_PASS"]),
        test_command=full_test_command(row["install_config"]["test_cmd"], row["test_patch"]))


def full_test_command(command: str, test_patch: str) -> str:
    """Add the test files when the dataset's command names none.

    Older splits leave them out and expect the harness to take them from the test patch.
    Without them pytest runs the project's whole suite.
    """
    files = [f for f in patch_files(test_patch) if f.endswith(".py")]
    if any(word.split("::")[0].endswith(".py") for word in shlex.split(command)):
        return command
    tests = [f for f in files if re.search(r"(^|/)(test_[^/]*|[^/]*_test)\.py$", f)] or files
    return " ".join([command, *map(shlex.quote, sorted(set(tests)))])


def save_tasks(tasks: Iterable[Task], path: str | Path) -> None:
    """Write tasks as JSON lines."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for t in sorted(tasks, key=lambda t: t.instance_id):
            f.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")


def load_tasks(path: str | Path) -> dict[str, Task]:
    """Read tasks written by :func:`save_tasks`."""
    result = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            for key in ("fail_to_pass", "pass_to_pass"):
                raw[key] = tuple(raw[key])
            result[raw["instance_id"]] = Task(**raw)
    return result


def write_list(tasks: list[Task], path: str | Path, note: str) -> None:
    """Write a committed task list: ids with content hashes, plus a hash of the list."""
    entries = {t.instance_id: t.hash() for t in sorted(tasks, key=lambda t: t.instance_id)}
    Path(path).write_text(json.dumps(
        {"note": note, "count": len(entries), "sha256": digest(entries), "tasks": entries},
        indent=1) + "\n", encoding="utf-8", newline="\n")


def read_list(path: str | Path, tasks: dict[str, Task]) -> list[Task]:
    """Load a task list and refuse it if the list or any task has changed."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if digest(raw["tasks"]) != raw["sha256"]:
        raise ValueError(f"{path}: the list was edited after it was fixed")
    result = []
    for task_id, expected in raw["tasks"].items():
        if task_id not in tasks:
            raise ValueError(f"{path}: {task_id} is missing from the task data")
        if tasks[task_id].hash() != expected:
            raise ValueError(f"{path}: the content of {task_id} has changed")
        result.append(tasks[task_id])
    return result


def sample_pools(tasks: list[Task], sizes: dict[str, int], seed: int) -> dict[str, list[Task]]:
    """Split tasks at random into disjoint pools."""
    if sum(sizes.values()) > len(tasks):
        raise ValueError(f"need {sum(sizes.values())} tasks, only {len(tasks)} qualify")
    order = sorted(tasks, key=lambda t: t.instance_id)
    random.Random(seed).shuffle(order)
    pools, start = {}, 0
    for name, size in sizes.items():
        pools[name] = order[start:start + size]
        start += size
    return pools
