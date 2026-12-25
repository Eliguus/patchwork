"""Commands for running this project's own experiments: ``python -m patchwork.lab``.

People who only want to use Patchwork need ``patchwork`` and not this module.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from contextlib import closing
from pathlib import Path

import numpy as np

from .analysis import Plan, export, outcome_array
from .budget import execution_budget
from .config import FACTORIAL_CELLS, load_experiment
from .failures import LABELS, compare_probes, probe_messages, probe_result, suggest
from .grading import grade
from .hardware import free_memory_gb, usable_cpu_threads
from .leaks import content_leaks, history_leaks, prompt_leaks, scrub_history
from .model import ContextOverflow, make_model
from .runner import GIB, DockerEnvironment, run_experiment
from .sandbox import DockerSandbox
from .stats import aa_check, compare_pair, estimate_spread, kappa, power
from .store import Store, read_trajectory
from .tasks import Task, from_row, load_tasks, read_list, sample_pools, save_tasks, write_list

DATASET = "nebius/SWE-rebench-leaderboard"
REVISION = "34d5a58864acf91613740a09ec5d205228dcfa39"
MODEL_RELEASED = "2026-03-02"
LISTS = Path("experiments/tasks")
VERIFIED = ("https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/resolve/main/data/"
            "test-00000-of-00001.parquet")


def download(a) -> None:
    """Download the pinned dataset and convert it to JSON lines."""
    import pyarrow.parquet as pq

    folder = Path("data/dataset")
    folder.mkdir(parents=True, exist_ok=True)
    tasks: dict[str, Task] = {}
    for split in a.splits:
        name = f"{split}-00000-of-00001.parquet"
        if not (folder / name).exists():
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/{name}"
            with urllib.request.urlopen(url, timeout=60) as r:
                (folder / name).write_bytes(r.read())
        for row in pq.read_table(folder / name).to_pylist():
            tasks[row["instance_id"]] = from_row(row)
    save_tasks(tasks.values(), a.task_data)
    fresh = sum(t.created_at[:10] > MODEL_RELEASED for t in tasks.values())
    print(f"{len(tasks)} tasks saved, {fresh} created after {MODEL_RELEASED}")


def pools(a) -> None:
    """Draw the fixed task lists. Difficulty uses only the size of the correct fix."""
    if any((LISTS / f"{p}.json").exists() for p in ("main", "holdout")) and "main" in a.sizes:
        sys.exit("main and holdout are already fixed; they must not be drawn again")
    tasks = load_tasks(a.task_data).values()
    fresh = a.pool == "fresh"
    fit = [t for t in tasks if (t.created_at[:10] > MODEL_RELEASED) == fresh
           and t.lines_changed <= a.max_lines and t.files_changed <= a.max_files
           and not prompt_leaks(t)]
    if a.valid:
        checked = json.loads(Path(a.valid).read_text())
        fit = [t for t in fit if checked.get(t.instance_id, {}).get("valid")]
    sizes = {k: int(v) for k, v in (s.split("=") for s in a.sizes.split(","))}
    print(f"{len(fit)} tasks qualify")
    LISTS.mkdir(parents=True, exist_ok=True)
    rule = (f"{DATASET}@{REVISION[:8]}, created {'after' if fresh else 'up to'} {MODEL_RELEASED}, "
            f"fix changes at most {a.max_lines} lines in {a.max_files} files, seed {a.seed}")
    for name, chosen in sample_pools(fit, sizes, a.seed).items():
        write_list(chosen, LISTS / f"{name}.json", rule)
        print(f"{name}: {len(chosen)} tasks from {len({t.repo for t in chosen})} repositories")


def validate(a) -> None:
    """The correct fix must pass and an empty one must fail, every time. Can be resumed."""
    tasks = load_tasks(a.task_data)
    chosen = read_list(a.list, tasks) if a.list else [
        t for t in tasks.values() if t.created_at[:10] > MODEL_RELEASED
        and t.lines_changed <= a.max_lines and t.files_changed <= a.max_files]
    out = Path(a.output)
    results = json.loads(out.read_text()) if out.exists() else {}
    env = DockerEnvironment(keep_images=a.keep_images)
    if a.only:
        chosen = [t for t in chosen if a.only in t.instance_id]
    chosen.sort(key=lambda t: (t.repo, t.instance_id))
    for i, task in enumerate(chosen[:a.limit]):
        if task.instance_id in results:
            continue
        if shutil.disk_usage(".").free / GIB < a.min_free_gb:
            sys.exit("stopped: not enough free disk. Run the same command to resume.")
        env.prepare([task])
        with closing(env.open(task, True)) as box:
            scrub_history(box)
            leaks = history_leaks(box) + content_leaks(box, task) + prompt_leaks(task)
            non_root = box.drop_root()
        grades: dict[str, list[str]] = {"gold": [], "empty": []}
        why = None
        for _ in range(a.times):
            for kind, diff in (("gold", task.patch), ("empty", "")):
                with closing(env.open(task, False)) as box:
                    g = grade(box, task, diff)
                grades[kind].append(g.reason)
                if kind == "gold" and not g.resolved:
                    why = {"fixed": g.fixed, "to_fix": g.to_fix, "broken": g.broken,
                           "failing": g.failing, "log": g.log_tail}
            if why:
                break  # one failure of the correct fix is enough to drop a task
        valid = (not leaks and set(grades["gold"]) == {"resolved"}
                 and set(grades["empty"]) == {"tests failed"})
        results[task.instance_id] = {"valid": valid, "leaks": leaks, "non_root": non_root,
                                     **grades, "why_gold_failed": why}
        out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
        env.release([task])
        print(f"[{i + 1}/{len(chosen)}] {task.instance_id}: "
              f"{'valid' if valid else 'DROPPED ' + str(results[task.instance_id])}", flush=True)
    good = sum(r["valid"] for r in results.values())
    print(f"{good} of {len(results)} checked tasks are valid")


def budget_text(tasks: int, agents: int, repeats: int, minutes: float | None,
                hours: float, disk_gb: float | None = None) -> str:
    """What a run costs."""
    return execution_budget(tasks, agents, repeats, minutes, hours, disk_gb)


def run(a) -> None:
    """Show the budget, then run an experiment if ``--yes`` is given."""
    exp = load_experiment(a.config)
    tasks = read_list(exp.tasks, load_tasks(a.task_data))
    print(budget_text(len(tasks), len(exp.agents), exp.repeats, a.minutes,
                      a.hours_per_day, a.disk_gb))
    if not a.yes:
        print("Nothing was run. Add --yes to start.")
        return
    store = Store(a.store)
    try:
        run_experiment(exp, tasks, store, DockerEnvironment(), max_runs=a.max_runs)
    finally:
        store.close()


def noise(a) -> None:
    """M2: spread, A/A check and, when there are two agents, the positive control."""
    store = Store(a.store)
    y, _ = outcome_array(store, a.experiment, "resolved", [a.agent])
    y = y[:, 0]
    if np.isnan(y).any():
        sys.exit("some runs are missing")
    print(f"resolve rate {y.mean():.1%} over {y.shape[0]} tasks and {y.shape[1]} repeats")
    print(f"A/A check: {aa_check(y):.1%} false alarms (should be 5% or less)")
    rate, spread = estimate_spread(y)
    print(f"difficulty spread {spread:.2f}")
    print_power(rate, spread, y.shape[0])
    if a.control:
        c, _ = outcome_array(store, a.control, "resolved", ["none", "crippled"])
        print(f"positive control: {compare_pair(c[:, 0], c[:, 1]).verdict()} (must be worse)")
    store.close()


def print_power(baseline: float, spread: float, tasks: int) -> None:
    """Power of the factorial for several true effects."""
    print(f"\nChance of detecting one active factor ({tasks} tasks, {baseline:.0%} baseline, "
          f"spread {spread:g})")
    print("effect   repeats  runs   at 5%   worst case after Holm")
    for gain in (0.05, 0.10, 0.15, 0.20):
        if baseline + gain >= 1:
            continue
        for repeats in (1, 2):
            kw = dict(tasks=tasks, repeats=repeats, baseline=baseline, spread=spread,
                      cells=FACTORIAL_CELLS, simulations=4000)
            print(f"{gain * 100:+5.0f}pt {repeats:7} {tasks * 8 * repeats:7} "
                  f"{power(gain, **kw):7.0%} {power(gain, alpha=0.0125, **kw):12.0%}")


def results(a) -> None:
    """Write the local results document from the database. Numbers are never typed by hand."""
    def measured(value, spec):
        return format(value, spec) if value is not None else "TBD"

    store, plan = Store(a.store), Plan.load(a.plan)
    lines = ["# Results", "", "Generated by `python -m patchwork.lab results`. Do not edit.", ""]
    for row in store.db.execute("SELECT name FROM experiments ORDER BY created").fetchall():
        r = export(store, row["name"], plan)
        lines += [f"## {r['name']}", "", f"Evidence scope: {r['evidence_scope']}.", "",
                  f"{r['done']} of {r['queued']} runs, {measured(r['hours'], '.1f')} "
                  f"agent hours, {r['infra_failures']} infrastructure failures, commit "
                  f"`{r['provenance']['git']['commit'][:10] or 'none'}`, data "
                  f"`{r['data_sha256'][:12]}`.", "",
                  "| Agent | Runs | Resolved | Tokens/run | Minutes/run | Token coverage | "
                  "Time coverage |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {x['agent']} | {x['runs']} | {x['resolved']} ({x['rate']:.1%}) | "
                  f"{measured(x['tokens_per_run'], ',.0f')} | "
                  f"{measured(x['minutes_per_run'], '.1f')} | "
                  f"{x['measurement_coverage']['tokens']}/{x['runs']} | "
                  f"{x['measurement_coverage']['seconds']}/{x['runs']} |"
                  for x in r["agents"]]
        if r["effects"]:
            lines += ["", "| Change | Outcome | Effect | Low | High | p | Detectable | Verdict |",
                      "|---|---|---|---|---|---|---|---|"]
            for outcome, effects in r["effects"].items():
                lines += [f"| {e['name']} | {outcome} | {e['estimate']:+.4g} | {e['low']:+.4g} | "
                          f"{e['high']:+.4g} | "
                          f"{e['p'] if e['p_adjusted'] is None else e['p_adjusted']:.4f} | "
                          f"{e['mde']:.4g} | {e['verdict']} |" for e in effects]
        lines.append("")
    store.close()
    Path(a.output).parent.mkdir(exist_ok=True)
    Path(a.output).write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(a.output)


def label(a) -> None:
    """M5: write a blind sheet for the human, or compare two finished sheets."""
    if a.compare:
        sheets = []
        for path in a.compare:
            with open(path, newline="", encoding="utf-8") as f:
                sheets.append({r["run"]: r["label"].strip() for r in csv.DictReader(f)})
        shared = sorted(set(sheets[0]) & set(sheets[1]))
        first, second = ([s[k] for k in shared] for s in sheets)
        if bad := (set(first) | set(second)) - set(LABELS):
            sys.exit(f"unknown labels: {bad}")
        print(f"{len(shared)} runs, kappa {kappa(first, second):.2f}")
        return
    store = Store(a.store)
    failed = [r for r in store.runs(a.experiment) if not r["resolved"]]
    random.Random(a.seed).shuffle(failed)
    folder = Path(a.output)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "label"])
        for r in failed[:a.count]:
            writer.writerow([r["id"], ""])
            steps = read_trajectory(a.store, r["trajectory"]) if r["trajectory"] else []
            (folder / f"{r['id']}.json").write_text(json.dumps(
                {"task": r["task"], "status": r["status"], "diff": r["diff"],
                 "grade": json.loads(r["grade"] or "null"), "steps": steps}, indent=1),
                encoding="utf-8")
    (folder / "labels.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in LABELS.items()) + "\n", encoding="utf-8")
    store.close()
    print(f"{folder}: {min(a.count, len(failed))} runs. The agent's name is left out on purpose.")


def taxonomy(a) -> None:
    """M5: label every failed run by rule and count the labels."""
    tasks, store = load_tasks(a.task_data), Store(a.store)
    rows, counts = [], {}
    for r in store.runs(a.experiment):
        if r["resolved"]:
            continue
        steps = read_trajectory(a.store, r["trajectory"]) if r["trajectory"] else []
        name = suggest(r, steps, tasks[r["task"]])
        rows.append([r["id"], name])
        counts[r["agent"], name] = counts.get((r["agent"], name), 0) + 1
    store.close()
    with open(a.output, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["run", "label"], *rows])
    for (agent, name), n in sorted(counts.items()):
        print(f"{agent:12} {name:16} {n}")


def probe(a) -> None:
    """M5: can the model name the file to fix without seeing the repository?"""
    import pyarrow.parquet as pq

    path = Path("data/dataset/verified.parquet")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(VERIFIED, timeout=120) as r:
            path.write_bytes(r.read())
    rows = sorted(pq.read_table(path).to_pylist(), key=lambda r: r["instance_id"])
    old = [Task(r["instance_id"], r["repo"], r["base_commit"], r["created_at"], "",
                r["problem_statement"], "", r["patch"], r["test_patch"], (), (), "")
           for r in random.Random(a.seed).sample(rows, a.count)]
    fresh = read_list(a.list, load_tasks(a.task_data))
    model = make_model(load_experiment(a.config).agents[0].model, "", "")
    found: dict[str, list] = {}
    for name, tasks in (("old", old), ("fresh", fresh)):
        found[name] = []
        for t in tasks:
            try:
                answer = model.complete(probe_messages(t), [], a.seed).content
            except ContextOverflow:
                print(f"skipped {t.instance_id}: the issue is too long")
                continue
            found[name].append(probe_result(t, answer))
    Path(a.output).write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(compare_probes(found["old"], found["fresh"]))


def serve(a) -> None:
    """Start the model server with the settings from a config, after checking the weights."""
    m = load_experiment(a.config).agents[0].model
    weights = Path(a.models) / f"{m.name}.gguf"
    with open(weights, "rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != m.weights_sha256:
        sys.exit(f"{weights} has checksum {actual}, the config expects {m.weights_sha256}")
    # The server's prompt cache may take 8 GB of ordinary RAM by default. Switch it off.
    command = [str(Path(a.server).resolve()), "-m", str(weights),
               "-c", str(m.context_length * m.parallel_slots),
               "-t", str(a.threads), "-tb", str(a.threads),
               "-np", str(m.parallel_slots), "-ngl", "99", "--cache-ram", "0", "-ctxcp", "2",
               "--host", "127.0.0.1", "--port", m.url.rsplit(":", 1)[1], "--jinja"]
    print(" ".join(command), flush=True)
    for crash in range(a.restarts + 1):
        server = subprocess.Popen(command)
        try:
            while server.poll() is None:
                if (free := free_memory_gb()) < a.min_free_memory:
                    sys.exit(f"stopped the model server: only {free:.1f} GB of memory left")
                time.sleep(3)
        finally:
            server.kill()
            server.wait()
        print(f"the model server ended with code {server.returncode}; crash {crash + 1}",
              flush=True)
        time.sleep(5)
    sys.exit("the model server keeps crashing")


def archive(a) -> None:
    """Pack the raw data for a release and write a manifest that can be committed."""
    root, files = Path(a.store), []
    with closing(Store(root)) as store:
        store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    with tarfile.open(a.output, "w:gz") as tar:
        for path in sorted(root.rglob("*")):
            name = path.relative_to(root).as_posix()
            if path.is_file() and (name == "results.sqlite" or name.endswith(".jsonl.gz")):
                tar.add(path, arcname=f"runs/{name}")
                files.append([name, hashlib.sha256(path.read_bytes()).hexdigest()])
    Path("experiments/manifest.json").write_text(json.dumps(
        {"files": len(files), "sha256": dict(files)}, indent=1) + "\n", encoding="utf-8")
    print(f"{a.output}: {len(files)} files")


def smoke(a) -> None:
    """Check Docker isolation on this machine with a real container."""
    with closing(DockerSandbox(a.image, workdir="/", memory="256m", cpus=0.5, pids=64)) as box:
        box.exec("mkdir -p /testbed && cd /testbed && touch a")
        box.workdir = "/testbed"
        checks = {
            "no network": "! timeout 5 bash -c 'echo > /dev/tcp/1.1.1.1/53' 2>/dev/null",
            # The first path is for cgroup v2, the second for v1, which older WSL kernels use.
            "memory limit": "test $(cat /sys/fs/cgroup/memory.max "
                            "/sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null) "
                            "-le 268435456",
            "CPU limit": "if test -r /sys/fs/cgroup/cpu.max; then "
                         "read quota period < /sys/fs/cgroup/cpu.max; else "
                         "root=/sys/fs/cgroup/cpu; test -r $root/cpu.cfs_quota_us || "
                         "root=/sys/fs/cgroup/cpu,cpuacct; "
                         "quota=$(cat $root/cpu.cfs_quota_us); "
                         "period=$(cat $root/cpu.cfs_period_us); fi; "
                         "test \"$quota\" != max && test \"$quota\" -gt 0 && "
                         "test $((quota * 2)) -le \"$period\"",
            "process limit": "test $(cat /sys/fs/cgroup/pids.max "
                             "/sys/fs/cgroup/pids/pids.max 2>/dev/null) -le 64"}
        ok = {name: box.exec(c).exit_code == 0 for name, c in checks.items()}
        box.exec("chown -R 1000:1000 /testbed; mkdir -p /tmp/home; chown 1000 /tmp/home")
        box.user = "1000:1000"
        ok["ordinary user"] = box.exec("id -u").output.strip() == "1000"
        ok["cannot write outside"] = box.exec("touch /etc/x").exit_code != 0
        ok["timeout"] = box.exec("sleep 30", timeout=2).timed_out
    for name, passed in ok.items():
        print(f"{'ok  ' if passed else 'FAIL'} {name}")
    if not all(ok.values()):
        sys.exit(1)


def main() -> None:
    """Entry point."""
    p = argparse.ArgumentParser(prog="python -m patchwork.lab", description=__doc__)
    sub = p.add_subparsers(required=True, metavar="COMMAND")

    def add(name, fn, **options):
        s = sub.add_parser(name, help=(fn.__doc__ or "").split("\n")[0])
        for flag, kw in options.items():
            s.add_argument("--" + flag.replace("_", "-"), **kw)
        s.add_argument("--store", default="runs")
        s.add_argument("--task-data", default="data/tasks.jsonl")
        s.set_defaults(run=fn)

    size = dict(max_lines=dict(type=int, default=50), max_files=dict(type=int, default=2))
    add("download", download, splits=dict(nargs="+", default=[
        "2025_11", "2025_12", "2026_01", "2026_02", "2026_03"]))
    add("pools", pools, sizes=dict(required=True, help="such as main=40,holdout=40"),
        pool=dict(choices=["fresh", "old"], default="fresh"), valid=dict(),
        seed=dict(type=int, default=20261224), **size)
    add("validate", validate, list=dict(), only=dict(help="part of a task id"),
        keep_images=dict(action="store_true", help="reuse validated images for a following run"),
        times=dict(type=int, default=3),
        limit=dict(type=int), output=dict(default="experiments/validation.json"),
        min_free_gb=dict(type=float, default=5), **size)
    add("run", run, config=dict(required=True), minutes=dict(type=float),
        disk_gb=dict(type=float),
        hours_per_day=dict(type=float, default=8), max_runs=dict(type=int),
        yes=dict(action="store_true"))
    add("noise", noise, experiment=dict(default="m2-baseline"), agent=dict(default="none"),
        control=dict())
    add("power", lambda a: print_power(a.baseline, a.spread, a.tasks),
        baseline=dict(type=float, default=0.3), spread=dict(type=float, default=2.5),
        tasks=dict(type=int, default=40))
    add("results", results, plan=dict(default="experiments/analysis_plan.yaml"),
        output=dict(default="docs/RESULTS.md"))
    add("label", label, experiment=dict(), count=dict(type=int, default=30),
        seed=dict(type=int, default=1), output=dict(default="data/labels"),
        compare=dict(nargs=2, metavar=("SHEET", "SHEET")))
    add("taxonomy", taxonomy, experiment=dict(required=True),
        output=dict(default="data/labels-by-rule.csv"))
    config = dict(default="experiments/baseline.yaml")
    add("probe", probe, config=config, list=dict(default="experiments/tasks/main.json"),
        count=dict(type=int, default=30), seed=dict(type=int, default=20261224),
        output=dict(default="data/probe.json"))
    server_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    add("serve", serve, config=config, server=dict(default=f"data/llama/bin/{server_name}"),
        threads=dict(type=int, default=usable_cpu_threads()),
        models=dict(default="data/models"), restarts=dict(type=int, default=20),
        min_free_memory=dict(type=float, default=1.0))
    add("archive", archive, output=dict(default="data/patchwork-runs.tar.gz"))
    add("smoke", smoke, image=dict(default="python:3.12-slim"))
    a = p.parse_args()
    try:
        a.run(a)
    except (RuntimeError, ValueError, OSError) as e:
        sys.exit(f"patchwork.lab: {e}")


if __name__ == "__main__":
    main()
