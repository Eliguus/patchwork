"""``patchwork fix``: run the agent on a copy of a local repository and show the diff."""

from __future__ import annotations

import io
import subprocess
import tarfile
from contextlib import closing
from pathlib import Path

from .agent import Outcome, run_agent
from .config import AgentConfig
from .grading import collect_diff
from .leaks import scrub_history
from .model import Model, make_model
from .sandbox import DockerSandbox, InfraError, docker

WORKDIR = "/testbed"


def archive(repo: Path) -> bytes:
    """Pack tracked and new files. Ignored files, such as ``.env``, stay on your machine."""
    p = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others",
                        "--exclude-standard"], capture_output=True)
    if p.returncode:
        raise ValueError(f"{repo} is not a git repository")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name in sorted(filter(None, p.stdout.decode().split("\0"))):
            if (repo / name).is_symlink() or (repo / name).is_file():
                tar.add(repo / name, arcname=name, recursive=False)
    return buffer.getvalue()


def fix(repo: Path, issue: str, config: AgentConfig, *, image: str, setup: str = "",
        model: Model | None = None, record=lambda _: None) -> tuple[Outcome, str]:
    """Returns how the run ended and the proposed diff. The original is only ever read.

    ``setup`` runs once with network access, before the agent starts. It can install the
    project's dependencies. The network is then removed.
    """
    data = archive(repo)
    with closing(DockerSandbox(image, workdir="/", network="bridge" if setup else "none")) as box:
        docker("exec", box.name, "mkdir", "-p", WORKDIR)
        docker("cp", "-", f"{box.name}:{WORKDIR}", data=data, timeout=600)
        box.workdir = WORKDIR
        if box.exec("command -v git && command -v python").exit_code:
            raise InfraError(f"the image {image} needs git and python")
        if setup:
            r = box.exec(setup, timeout=1800)
            if r.exit_code:
                raise InfraError(f"setup failed:\n{r.output[-3000:]}")
            docker("network", "disconnect", "bridge", box.name)
        base = scrub_history(box)
        box.drop_root()
        outcome = run_agent(config, model or make_model(config.model, "", ""), box, issue,
                            record=record)
        return outcome, collect_diff(box, base)
