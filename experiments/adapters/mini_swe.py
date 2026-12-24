"""Runs mini-swe-agent, unmodified, inside a Patchwork task container.

It has its own environment, so its dependencies never mix with ours:

    python -m venv .venv-mini
    .venv-mini/bin/pip install mini-swe-agent==3.1.0

Only its Docker environment is subclassed, to join the container that Patchwork made instead
of starting another. Agent, prompts, tools and context handling are its own. Usage:

    python mini_swe.py MODEL_NAME BASE_URL CONTEXT_LENGTH STEP_LIMIT WALL_SECONDS TEMPERATURE
"""

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MSWEA_COST_TRACKING", "ignore_errors")
os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

import minisweagent  # noqa: E402
import yaml  # noqa: E402
from minisweagent.agents.default import DefaultAgent  # noqa: E402
from minisweagent.environments.docker import DockerEnvironment  # noqa: E402
from minisweagent.models import get_model  # noqa: E402

ACTIVATE = "[ -f /opt/miniconda3/bin/activate ] && . /opt/miniconda3/bin/activate testbed; "


class JoinedContainer(DockerEnvironment):
    """A container that Patchwork started, and will remove."""

    def _start_container(self):
        self.container_id = os.environ["PATCHWORK_CONTAINER"]

    def cleanup(self):
        """Patchwork owns the container."""

    def execute(self, action, cwd="", *, timeout=None):
        """Run as the same ordinary user as Patchwork's own agent."""
        seconds = timeout or self.config.timeout
        env = [x for k, v in self.config.env.items() for x in ("-e", f"{k}={v}")]
        p = subprocess.run(
            ["docker", "exec", "-i", "-u", os.environ["PATCHWORK_USER"], "-e", "HOME=/tmp/home",
             *env, "-w", cwd or self.config.cwd, self.container_id, "bash", "-c",
             ACTIVATE + 'cmd=$(cat); timeout -k 5 "$1" bash -c "$cmd" </dev/null 2>&1',
             "_", str(seconds)],
            input=action.get("command", "").encode(), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        late = f"The command timed out after {seconds} seconds" if p.returncode == 124 else ""
        output = {"output": p.stdout.decode("utf-8", "replace"), "returncode": p.returncode,
                  "exception_info": late}
        self._check_finished(output)
        return output


def main() -> int:
    """Run one task. Exit code 0 means that the agent submitted."""
    name, url, context, steps, wall, temperature = sys.argv[1:7]
    package = Path(minisweagent.__file__).parent
    config = yaml.safe_load((package / "config/benchmarks/swebench.yaml").read_text("utf-8"))
    settings = {**config.get("model", {}), "model_name": f"openai/{name}",
                "context_window": int(context), "cost_tracking": "ignore_errors",
                "model_kwargs": {"api_base": url + "/v1", "api_key": "local", "drop_params": True,
                                 "temperature": float(temperature),
                                 "seed": int(os.environ["PATCHWORK_SEED"])}}
    env = {k: v for k, v in config.get("environment", {}).items()
           if k in ("env", "timeout", "interpreter")}
    env.setdefault("env", {}).pop("BASH_ENV", None)  # points at root's home
    box = JoinedContainer(image="unused", cwd=os.environ["PATCHWORK_WORKDIR"], **env)
    agent = DefaultAgent(get_model(config=settings), box, **{
        **config["agent"], "step_limit": int(steps), "cost_limit": 0,
        "wall_time_limit_seconds": int(wall)})
    status = "crashed"
    try:
        issue = Path(os.environ["PATCHWORK_ISSUE_FILE"]).read_text(encoding="utf-8")
        status = agent.run(issue).get("exit_status", "")
    finally:
        used = [(m.get("extra", {}).get("response") or {}) for m in agent.messages]
        usage = [r["usage"] for r in used if isinstance(r, dict) and r.get("usage")]
        Path(os.environ["PATCHWORK_USAGE_FILE"]).write_text(json.dumps({
            "steps": agent.n_calls, "status": "submitted" if status == "Submitted" else status,
            "prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in usage),
            "completion_tokens": sum(u.get("completion_tokens") or 0 for u in usage)}))
        print("exit status:", status)
    return 0 if status == "Submitted" else 1


if __name__ == "__main__":
    sys.exit(main())
