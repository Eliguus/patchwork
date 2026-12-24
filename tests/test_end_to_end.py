"""The whole pipeline with recorded replies, and an agent we did not write."""

import sys
from dataclasses import replace

import pytest

from patchwork.config import AgentConfig, Limits
from patchwork.demo import DemoEnvironment, experiment
from patchwork.runner import run_experiment
from patchwork.store import Store, read_trajectory

AGENT = """
import json, os, pathlib, sys
issue = open(os.environ["PATCHWORK_ISSUE_FILE"], encoding="utf-8").read()
if sys.argv[1] == "hang":
    import time; time.sleep(60)
f = pathlib.Path(os.environ["PATCHWORK_WORKDIR"]) / "numbers_util.py"
if "clamp" in issue:
    f.write_text(f.read_text().replace("if value > high:\\n        return low",
                                       "if value > high:\\n        return high"))
json.dump({"steps": 1, "prompt_tokens": 7}, open(os.environ["PATCHWORK_USAGE_FILE"], "w"))
"""


@pytest.fixture(scope="module")
def env():
    return DemoEnvironment()


def test_demo_tasks_give_the_expected_results(env, tmp_path):
    tasks = [t for t in env.tasks() if t.instance_id in ("clamp", "median")]
    store = Store(tmp_path)
    run_experiment(experiment(), tasks, store, env, lambda _: None)
    runs = {(r["task"], r["agent"]): r for r in store.runs("demo")}
    assert {k: r["resolved"] for k, r in runs.items()} == {
        ("clamp", "none"): 1, ("clamp", "abcd"): 1, ("median", "none"): 0, ("median", "abcd"): 1}
    guarded = read_trajectory(tmp_path, runs["median", "abcd"]["trajectory"])
    assert "edit rejected" in guarded[1]["calls"][0]["output"]
    store.close()


def test_external_agent_through_the_adapter(env, tmp_path):
    script = tmp_path / "agent.py"
    script.write_text(AGENT)
    command = (sys.executable, str(script))
    exp = replace(experiment("ext"), agents=(
        AgentConfig("other", kind="command", command=(*command, "go")),
        AgentConfig("slow", kind="command", command=(*command, "hang"),
                    limits=Limits(max_wall_seconds=2))))
    store = Store(tmp_path / "runs")
    task = next(t for t in env.tasks() if t.instance_id == "clamp")
    run_experiment(exp, [task], store, env, lambda _: None)
    runs = {r["agent"]: r for r in store.runs("ext")}
    assert runs["other"]["resolved"] == 1 and runs["other"]["prompt_tokens"] == 7
    assert (runs["slow"]["status"], runs["slow"]["resolved"]) == ("limit_wall", 0)
    store.close()
