"""Where agent commands run.

``DockerSandbox`` is the only isolated option. ``LocalSandbox`` runs trusted, recorded
commands for the unit tests and the offline demo, and must never be given a live model.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

#: Only the start and the end of a long output leave the sandbox, so a runaway command cannot
#: fill host RAM. The end matters most: pytest prints its results there.
KEEP_START_BYTES = 200_000
KEEP_END_BYTES = 2_000_000
AGENT_UID = "1000:1000"

# The command arrives on stdin: Windows limits a command line to 32K characters.
_WRAPPER = (
    'cmd=$(cat); timeout -k 5 "$1" bash -c "$cmd" </dev/null 2>&1 | '
    f"{{ head -c {KEEP_START_BYTES}; tail -c {KEEP_END_BYTES}; }}; "
    "exit ${PIPESTATUS[0]}"
)
# Some images have only /opt/conda, with base Python first in PATH. Without this the agent gets a
# Python that has none of the project's packages.
_ACTIVATE = (
    "for root in /opt/miniconda3 /opt/conda; do if [ -d $root/envs/testbed ]; then "
    ". $root/bin/activate testbed; break; fi; done; unset root; "
)


class InfraError(RuntimeError):
    """The harness failed, not the agent. Only these failures may be rerun."""


@dataclass(frozen=True)
class ExecResult:
    """Outcome of one command. stdout and stderr are combined, as on a terminal."""

    exit_code: int
    output: str
    timed_out: bool = False


class Sandbox(Protocol):
    """The interface that tools, grading and adapters use."""

    def exec(self, command: str, timeout: int = 120) -> ExecResult: ...
    def read_file(self, path: str) -> bytes: ...
    def write_file(self, path: str, data: bytes) -> None: ...
    def close(self) -> None: ...


def _result(p: subprocess.CompletedProcess[bytes]) -> ExecResult:
    out = p.stdout.decode("utf-8", errors="replace")
    return ExecResult(p.returncode, out, p.returncode in (124, 137))


@functools.cache
def find_bash() -> str:
    """Locate bash. On Windows, skip System32's bash.exe, which is WSL and not a local shell."""
    if os.name != "nt":
        return shutil.which("bash") or "/bin/bash"
    git = shutil.which("git")
    for parent in Path(git).resolve().parents if git else ():
        candidate = parent / "bin" / "bash.exe"
        if candidate.exists():
            return str(candidate)
    raise InfraError("Git Bash was not found; it is needed to run commands on Windows")


class LocalSandbox:
    """Runs commands in a host directory WITHOUT isolation. For recorded responses only."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def _path(self, path: str) -> Path:
        full = (self.root / path).resolve()
        if not full.is_relative_to(self.root):
            raise PermissionError(f"{path} is outside the repository")
        return full

    def exec(self, command: str, timeout: int = 120) -> ExecResult:
        """Run a shell command in the repository root."""
        p = subprocess.run(
            [find_bash(), "-c", _WRAPPER, "_", str(timeout)],
            input=command.encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=self.root, timeout=timeout + 30,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                 "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"},
        )
        r = _result(p)
        # Windows programs end lines with CRLF, which hid pytest's summary from the grader.
        return replace(r, output=r.output.replace("\r\n", "\n"))

    def read_file(self, path: str) -> bytes:
        """Read a file; raises FileNotFoundError when it is missing."""
        full = self._path(path)
        if not full.is_file():
            raise FileNotFoundError(path)
        return full.read_bytes()

    def write_file(self, path: str, data: bytes) -> None:
        """Write a file, creating parent directories."""
        full = self._path(path)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(data)

    def close(self) -> None:
        """Nothing to release; the caller owns the directory."""


def docker(*args: str, data: bytes | None = None, timeout: int = 120, check: bool = True):
    """Run the Docker CLI. Failures are infrastructure failures, never agent failures."""
    try:
        p = subprocess.run(
            ["docker", *args], input=b"" if data is None else data, capture_output=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise InfraError(f"docker {args[0]}: {e}") from e
    if check and p.returncode:
        raise InfraError(f"docker {args[0]}: {p.stderr.decode(errors='replace').strip()[:500]}")
    return p


class DockerSandbox:
    """A container with no network, limited resources and, where possible, a non-root user."""

    def __init__(self, image: str, *, workdir: str = "/testbed", memory: str = "2g",
                 cpus: float = 2.0, pids: int = 512, network: str = "none"):
        self.workdir = workdir
        self.user = "0:0"
        self.name = f"patchwork-{uuid.uuid4().hex[:12]}"
        docker(
            "run", "-d", "--name", self.name, "--label", "patchwork=1", "--network", network,
            "--memory", memory, "--memory-swap", memory, "--cpus", str(cpus),
            "--pids-limit", str(pids), "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
            "--cap-add", "CHOWN", "--cap-add", "DAC_OVERRIDE", "--cap-add", "FOWNER",
            "--entrypoint", "", image, "sleep", "infinity", timeout=300,
        )

    def drop_root(self) -> bool:
        """Give the repository to an ordinary user and run as that user. False if impossible."""
        done = self.exec(
            f"mkdir -p /tmp/home && chown -R {AGENT_UID} {self.workdir} /tmp/home", timeout=300
        )
        if done.exit_code == 0:
            self.user = AGENT_UID
            if self.exec("git status --short | head -1 && python --version").exit_code == 0:
                return True
        self.user = "0:0"
        return False

    def exec(self, command: str, timeout: int = 120) -> ExecResult:
        """Run a shell command in the repository, inside its conda environment if it has one."""
        env = ["-e", "HOME=/tmp/home"] if self.user != "0:0" else []
        p = docker(
            "exec", "-i", "-u", self.user, "-w", self.workdir, *env, self.name,
            "bash", "-c", _ACTIVATE + _WRAPPER, "_", str(timeout),
            data=command.encode(), timeout=timeout + 60, check=False,
        )
        if p.returncode in (125, 126) or b"No such container" in p.stderr:
            raise InfraError(p.stderr.decode(errors="replace")[:500])
        return _result(p)

    def read_file(self, path: str) -> bytes:
        """Read a file; raises FileNotFoundError when it is missing."""
        p = docker("exec", "-u", self.user, "-w", self.workdir, self.name, "cat", "--", path,
                   check=False)
        if p.returncode:
            raise FileNotFoundError(path)
        return p.stdout

    def write_file(self, path: str, data: bytes) -> None:
        """Write a file, creating parent directories."""
        script = 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"'
        p = docker("exec", "-i", "-u", self.user, "-w", self.workdir, self.name,
                   "bash", "-c", script, "_", path, data=data, check=False)
        if p.returncode:
            raise PermissionError(p.stderr.decode(errors="replace").strip()[:300])

    def close(self) -> None:
        """Remove the container."""
        docker("rm", "-f", "-v", self.name, check=False)


def remove_stale_containers() -> int:
    """Delete containers left by a killed runner. Only ours, found by label."""
    ids = docker("ps", "-aq", "--filter", "label=patchwork=1").stdout.decode().split()
    if ids:
        docker("rm", "-f", "-v", *ids)
    return len(ids)
