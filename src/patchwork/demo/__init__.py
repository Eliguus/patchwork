"""An offline demo: five toy tasks and hand-written replies. Its scores mean nothing."""

from __future__ import annotations

import difflib
import os
import shutil
import tempfile
from pathlib import Path

import yaml

from ..config import AgentConfig, Experiment, Limits, ModelSettings
from ..sandbox import LocalSandbox
from ..tasks import Task

REPLAY = Path(__file__).parent / "replies.yaml"


class _TemporarySandbox(LocalSandbox):
    """A local sandbox that deletes its own folder."""

    def close(self) -> None:
        def unlock(function, path, _):  # git marks its objects read-only on Windows
            os.chmod(path, 0o700)
            function(path)
        shutil.rmtree(self.root, onerror=unlock)


def _diff(files: dict[str, str], changed: dict[str, str]) -> str:
    """A git-style patch from ``files`` to ``changed``."""
    parts = []
    for path, text in sorted(changed.items()):
        old = files.get(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        if old is None:
            parts.append("new file mode 100644\n")
        parts += difflib.unified_diff(
            (old or "").splitlines(True), text.splitlines(True),
            "/dev/null" if old is None else f"a/{path}", f"b/{path}")
    return "".join(parts)


class DemoEnvironment:
    """Builds each toy repository in a temporary folder."""

    def __init__(self) -> None:
        path = Path(__file__).parent / "tasks.yaml"
        self.specs = yaml.safe_load(path.read_text(encoding="utf-8"))

    def tasks(self) -> list[Task]:
        """The toy tasks in the same form as real ones."""
        result = []
        for name, spec in self.specs.items():
            tests = spec["tests"]
            files = sorted(tests)
            ids = tuple(f"{f}::{line.split('(')[0].removeprefix('def ')}"
                        for f in files for line in tests[f].splitlines()
                        if line.startswith("def test_"))
            result.append(Task(
                instance_id=name, repo=f"demo/{name}", base_commit="base", created_at="",
                image="", issue=spec["issue"], interface="",
                patch=_diff(spec["files"], spec["fixed"]),
                test_patch=_diff(spec["files"], tests), fail_to_pass=ids, pass_to_pass=(),
                test_command="python -m pytest --no-header -rA --tb=line --color=no "
                             f"-p no:cacheprovider {' '.join(files)}"))
        return result

    def prepare(self, tasks: list[Task]) -> None:
        """Nothing to download."""

    def open(self, task: Task, for_agent: bool) -> _TemporarySandbox:
        """A fresh copy of the repository."""
        box = _TemporarySandbox(tempfile.mkdtemp(prefix="patchwork-demo-"))
        for path, text in self.specs[task.instance_id]["files"].items():
            box.write_file(path, text.encode())
        if not for_agent:  # the harness creates the agent's repository itself
            r = box.exec("git init -q && git config core.autocrlf false && git add -A && "
                         "git -c user.name=demo -c user.email=demo@localhost commit -qm base")
            if r.exit_code:
                raise RuntimeError(r.output)
        return box

    def release(self, tasks: list[Task]) -> None:
        """Nothing to delete."""


def experiment(name: str = "demo") -> Experiment:
    """The baseline against an agent with every factor on."""
    model = ModelSettings(kind="replay", replay_file=str(REPLAY), name="hand-written replies")
    limits = Limits(max_steps=8, command_seconds=60)
    return Experiment(name=name, tasks="demo", min_free_disk_gb=0.2, agents=(
        AgentConfig("none", "", limits=limits, model=model),
        AgentConfig("abcd", "abcd", limits=limits, model=model)))
