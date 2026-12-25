"""The ``patchwork`` command: fix, compare and report."""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from . import __version__
from .analysis import Plan, export
from .compare import advice, only, verdict_text
from .config import AgentConfig, Limits, ModelSettings, load_experiment
from .fix import fix
from .report import build
from .runner import DockerEnvironment, run_experiment
from .sandbox import InfraError
from .store import Store
from .tasks import load_tasks, read_list

DEMO_NOTE = ("Demo: five toy tasks with hand-written replies in place of a model. It shows how "
             "the tool works. Its scores say nothing about any real agent.")


def _plan(path: str) -> Plan:
    if Path(path).exists():
        return Plan.load(path)
    if path != "experiments/analysis_plan.yaml":
        raise ValueError(f"no analysis plan at {path}")
    return Plan(0.05, 10_000, 0, "resolved", ("tokens", "seconds", "steps"), {})


def _fix(a: argparse.Namespace) -> int:
    issue = Path(a.issue).read_text(encoding="utf-8")
    config = AgentConfig("fix", a.factors, limits=Limits(max_steps=a.max_steps),
                         model=ModelSettings(url=a.model_url, context_length=a.context))

    def show(event: dict) -> None:
        for call in event.get("calls", ()):
            print(f"  step {event['n']}: {call['name']} {call['arguments'][:100]}",
                  file=sys.stderr)

    outcome, diff = fix(Path(a.repo), issue, config, image=a.image, setup=a.setup, record=show)
    print(f"{outcome.status} after {outcome.steps} steps and {outcome.tokens} tokens",
          file=sys.stderr)
    print(diff or "(no changes)")
    if a.output:
        Path(a.output).write_text(diff, encoding="utf-8", newline="\n")
    print("Your repository was not changed. Read the diff before you apply it.", file=sys.stderr)
    return 0 if outcome.status == "submitted" and diff else 1


def _compare(a: argparse.Namespace) -> int:
    store_path, plan = Path(a.store), _plan(a.plan)
    if a.demo:
        from .demo import DemoEnvironment, experiment

        env = DemoEnvironment()
        exp, tasks = experiment(), env.tasks()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = Store(tmp)
            try:
                run_experiment(exp, tasks, store, env)
                print("\n" + verdict_text(store, exp.name, "none", "abcd", plan))
                print("\n" + DEMO_NOTE)
                if a.html:
                    Path(a.html).write_text(build(store, exp.name, plan, DEMO_NOTE),
                                            encoding="utf-8", newline="\n")
                    print(f"Report: {a.html}")
            finally:
                store.close()
        return 0
    if not a.config:
        raise ValueError("give an experiment file, or use --demo")
    exp = load_experiment(a.config)
    names = [x.name for x in exp.agents]
    if len(names) < 2:
        raise ValueError(f"{a.config} needs at least two agents to compare")
    exp = only(exp, a.a or names[0], a.b or names[1])
    exp = replace(exp, repeats=a.repeats or exp.repeats)
    tasks = read_list(exp.tasks, load_tasks(a.task_data))
    print(advice(len(tasks), exp.repeats, a.gain, a.baseline, a.spread, a.minutes,
                 a.hours_per_day, plan.alpha, a.disk_gb))
    if not a.yes:
        print("\nNothing was run. Add --yes to start.")
        return 0
    store = Store(store_path)
    try:
        run_experiment(exp, tasks, store, DockerEnvironment())
        print("\n" + verdict_text(store, exp.name, exp.agents[0].name, exp.agents[1].name, plan))
    finally:
        store.close()
    return 0


def _report(a: argparse.Namespace) -> int:
    if not (Path(a.store) / "results.sqlite").exists():
        raise ValueError(f"no results in {a.store}")
    store = Store(a.store)
    try:
        names = [r["name"] for r in store.db.execute(
            "SELECT name FROM experiments ORDER BY created")]
        name = a.experiment or (names[-1] if names else "")
        Path(a.output).write_text(build(store, name, _plan(a.plan)), encoding="utf-8",
                                  newline="\n")
        done = export(store, name, _plan(a.plan))["done"]
        print(f"{a.output}: {name}, {done} runs")
    finally:
        store.close()
    return 0


def parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    p = argparse.ArgumentParser(
        prog="patchwork", description="A coding agent, and a tool that tells you whether a "
        "change to an agent really helped.",
        epilog="Start with: patchwork compare --demo --html demo.html")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(required=True, metavar="COMMAND")

    f = sub.add_parser("fix", help="propose a fix for an issue in a local repository",
                       description="Runs the agent in a container on a copy of the repository and "
                       "prints a diff. Never edits, commits or pushes. Needs Docker and a running "
                       "llama-server.")
    f.add_argument("repo", help="path of a git repository")
    f.add_argument("--issue", required=True, help="text file that describes the issue")
    f.add_argument("--image", default="python:3.12", help="image with git and python "
                   "(default: %(default)s)")
    f.add_argument("--setup", default="", help="command that installs dependencies, run with "
                   "network access before the agent starts")
    f.add_argument("--factors", default="abcd", help="agent features to switch on: a navigation, "
                   "b edit guard, c test runner, d context management (default: all)")
    f.add_argument("--max-steps", type=int, default=40)
    f.add_argument("--model-url", default="http://127.0.0.1:8080")
    f.add_argument("--context", type=int, default=32_768, help="the server's context length")
    f.add_argument("--output", help="also write the diff to this file")
    f.set_defaults(run=_fix)

    c = sub.add_parser("compare", help="find out whether agent B is better than agent A",
                       description="Shows how many runs are needed and what they cost. With --yes "
                       "it runs them and answers: better, worse or cannot tell.")
    c.add_argument("config", nargs="?", help="experiment file, such as experiments/control.yaml")
    c.add_argument("--demo", action="store_true", help="toy example, needs no Docker or model")
    c.add_argument("--html", help="with --demo: also write a report")
    c.add_argument("-a", help="first agent (default: first in the file)")
    c.add_argument("-b", help="second agent (default: second in the file)")
    c.add_argument("--repeats", type=int, help="runs per task and agent")
    c.add_argument("--gain", type=float, default=0.10, help="change you want to be able to see "
                   "(default: %(default)s, which is 10 points)")
    c.add_argument("--baseline", type=float, default=0.30, help="expected resolve rate of A")
    c.add_argument("--spread", type=float, default=2.5, help="how much task difficulty varies, "
                   "on the log-odds scale; measure it with repeats")
    c.add_argument("--minutes", type=float, help="measured minutes per run")
    c.add_argument("--disk-gb", type=float, help="measured peak disk needed, in GiB")
    c.add_argument("--hours-per-day", type=float, default=8)
    c.add_argument("--yes", action="store_true", help="start the runs")
    c.add_argument("--task-data", default="data/tasks.jsonl")
    c.set_defaults(run=_compare)

    r = sub.add_parser("report", help="build a self-contained HTML report")
    r.add_argument("experiment", nargs="?", help="default: the newest")
    r.add_argument("--output", default="report.html")
    r.set_defaults(run=_report)
    for s in (c, r):
        s.add_argument("--store", default="runs", help="results folder (default: %(default)s)")
        s.add_argument("--plan", default="experiments/analysis_plan.yaml")
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args(argv)
    try:
        return a.run(a)
    except (InfraError, ValueError, KeyError, OSError, RuntimeError) as e:
        print(f"patchwork: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped. Run the same command to resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
