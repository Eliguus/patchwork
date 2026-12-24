"""Plug in any agent: repository and issue in, diff out.

An external agent is a command on the host. It finds its input in environment variables:

``PATCHWORK_ISSUE_FILE``  text file with the issue
``PATCHWORK_CONTAINER``   running container; use ``docker exec`` to work in it (Docker only)
``PATCHWORK_USER``        user for ``docker exec -u``, so files keep the right owner
``PATCHWORK_SEED``        seed for this run
``PATCHWORK_WORKDIR``     the repository's path (inside the container, if there is one)
``PATCHWORK_USAGE_FILE``  optional output: JSON with any of ``steps``, ``prompt_tokens``,
                          ``completion_tokens`` and ``status``

The diff is read from the repository afterwards. Exit code 0 means submitted; any other
code counts as unresolved. The command is stopped at the wall-clock limit.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from .agent import Outcome
from .config import AgentConfig
from .sandbox import DockerSandbox, InfraError, LocalSandbox
from .tasks import PublicTask


def _stop_tree(p: subprocess.Popen) -> None:
    """Stop the command we started, with its children."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        os.killpg(p.pid, signal.SIGKILL)
    p.wait()


def run_command_agent(config: AgentConfig, box: DockerSandbox | LocalSandbox, task: PublicTask,
                      seed: int, record) -> Outcome:
    """Run an external agent on one task."""
    started = time.monotonic()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        issue, usage, log = (Path(tmp) / n for n in ("issue.md", "usage.json", "log.txt"))
        text = task.issue + (f"\n\nRequired interface:\n{task.interface}" if task.interface else "")
        issue.write_text(text, encoding="utf-8")
        isolated = isinstance(box, DockerSandbox)
        env = {**os.environ, "PATCHWORK_ISSUE_FILE": str(issue), "PATCHWORK_SEED": str(seed),
               "PATCHWORK_USAGE_FILE": str(usage),
               "PATCHWORK_CONTAINER": box.name if isolated else "",
               "PATCHWORK_USER": box.user if isolated else "",
               "PATCHWORK_WORKDIR": box.workdir if isolated else str(box.root)}
        record({"type": "start", "command": list(config.command), "messages": [], "tools": []})
        with open(log, "wb") as out:
            try:
                p = subprocess.Popen(config.command, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                     stderr=subprocess.STDOUT, start_new_session=os.name != "nt",
                                     cwd=None if isolated else box.root)
            except OSError as e:
                raise InfraError(f"could not start {config.command[0]}: {e}") from e
            try:
                status = "submitted" if p.wait(config.limits.max_wall_seconds) == 0 \
                    else "agent_error"
            except subprocess.TimeoutExpired:
                _stop_tree(p)
                status = "limit_wall"
        used = json.loads(usage.read_text(encoding="utf-8")) if usage.exists() else {}
        output = log.read_text(encoding="utf-8", errors="replace")[-20_000:]
    if status == "submitted" and used.get("status", "submitted") != "submitted":
        status = "agent_error"
    outcome = Outcome(status, int(used.get("steps", 0)), int(used.get("prompt_tokens", 0)),
                      int(used.get("completion_tokens", 0)), time.monotonic() - started)
    record({"type": "log", "output": output, "usage_reported": bool(used)})
    record({"type": "end", "status": status, "seconds": round(outcome.seconds, 2)})
    return outcome
