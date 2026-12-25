"""Queue, resume, infrastructure retries, task lists and the analysis of stored runs."""

import json

import pytest
import yaml

import patchwork.runner as runner
from patchwork.analysis import Plan, export, factorial, pair
from patchwork.compare import advice, only, verdict_text
from patchwork.config import FACTORIAL_CELLS, AgentConfig, Experiment, load_experiment
from patchwork.lab import free_memory_gb
from patchwork.report import build
from patchwork.sandbox import InfraError
from patchwork.store import Store, read_trajectory
from patchwork.tasks import read_list, sample_pools, write_list

PLAN = Plan(0.05, 500, 0, "resolved", ("tokens", "seconds", "steps"), {})


class NoEnvironment:
    def prepare(self, tasks): ...
    def open(self, task, for_agent): ...
    def release(self, tasks): ...


def result(resolved=1, reason="resolved", tokens=100):
    return dict(status="submitted", resolved=resolved, reason=reason, steps=2, tokens=tokens,
                prompt_tokens=90, completion_tokens=10, seconds=60.0, bad_calls=0, grade="{}",
                diff="<b>&", extra="{}")


@pytest.fixture
def setup(tmp_path, make_task, monkeypatch):
    tasks = [make_task(f"t{i}", f"r{i % 3}") for i in range(9)]
    store = Store(tmp_path / "runs")

    def start(agents=("none", "b"), solve=None, repeats=2, check=None, wait=0, **kw):
        exp = Experiment("e", "x", tuple(AgentConfig(a, a if a != "none" else "")
                                         for a in agents), repeats, min_free_disk_gb=0)
        calls = []

        def default(env, task, agent, seed, record):
            calls.append((task.instance_id, agent.name, seed))
            record({"type": "end", "status": "submitted", "seconds": 1})
            return result()
        monkeypatch.setattr(runner, "solve", solve or default)
        monkeypatch.setattr(runner, "check_models", check or (lambda exp: None))
        monkeypatch.setattr(runner, "MODEL_WAIT_SECONDS", wait)
        monkeypatch.setattr(runner.time, "sleep", lambda _: None)
        n = runner.run_experiment(exp, tasks, store, NoEnvironment(), lambda _: None, **kw)
        return exp, n, calls
    yield start, store, tasks
    store.close()


def test_kill_and_resume_loses_and_duplicates_nothing(setup):
    start, store, _ = setup
    seen = []

    def killed_on_fifth(env, task, agent, seed, record):
        seen.append((task.instance_id, agent.name, seed))
        record({"type": "start"})
        if len(seen) == 5:
            raise KeyboardInterrupt
        return result()
    with pytest.raises(KeyboardInterrupt):
        start(solve=killed_on_fifth)
    assert len(store.runs("e")) == 4
    _, n, calls = start()
    assert n == 32 and len(store.runs("e")) == 36
    assert calls[0] == seen[4]  # only the interrupted run is repeated
    assert len(set(seen[:4] + calls)) == 36
    assert start()[1] == 0
    assert all(read_trajectory(store.root, r["trajectory"]) for r in store.runs("e"))


def test_order_is_grouped_by_repository_and_random_inside(setup, make_task):
    start, store, _ = setup
    start()
    repos = [r["repo"] for r in store.runs("e")]
    assert sum(a != b for a, b in zip(repos, repos[1:], strict=False)) == 2
    assert len({r["agent"] for r in store.runs("e")[:6]}) == 2


def test_same_seed_across_agents_and_new_seed_per_repeat():
    assert runner.run_seed("t", 0) != runner.run_seed("t", 1) != runner.run_seed("u", 1)


def test_changed_definition_needs_a_new_name(setup):
    start, *_ = setup
    start(max_runs=1)
    with pytest.raises(ValueError, match="different"):
        start(repeats=3)


def test_infrastructure_failures_retry_twice_then_count_as_unresolved(setup):
    start, store, _ = setup
    tries = []

    def broken(env, task, agent, seed, record):
        if task.instance_id == "t0" and agent.name == "none":
            tries.append(seed)
            raise InfraError("docker went away")
        return result()
    start(solve=broken)
    bad = [r for r in store.runs("e") if r["status"] == "infra_failed"]
    assert len(bad) == 2 and all(r["resolved"] == 0 for r in bad)
    assert len(tries) == 6 and store.infra_count("e") == 6


def test_a_dead_model_server_stops_the_queue_without_spending_it(setup):
    start, store, _ = setup
    up = [True]

    def server_dies(env, task, agent, seed, record):
        if len(store.runs("e")) == 3:
            up[0] = False
            raise InfraError("connection refused")
        return result()

    def check(exp):
        if not up[0]:
            raise InfraError("server is down")
    with pytest.raises(RuntimeError, match="can resume"):
        start(solve=server_dies, check=check)
    assert len(store.runs("e")) == 3 and store.infra_count("e") == 0
    assert start()[1] == 33


def test_a_server_that_restarts_costs_the_run_a_retry(setup):
    start, store, _ = setup
    state = {"down_for": 0, "crashed": False}

    def crashes_once(env, task, agent, seed, record):
        if not state["crashed"]:
            state.update(crashed=True, down_for=3)
            raise InfraError("connection refused")
        return result()

    def check(exp):
        if state["down_for"]:
            state["down_for"] -= 1
            raise InfraError("server is down")
    assert start(solve=crashes_once, check=check, wait=60)[1] == 36
    assert store.infra_count("e") == 1


def test_free_memory_is_a_sensible_number():
    assert 0 < free_memory_gb() < 100_000


def test_only_one_runner(setup):
    _, store, _ = setup
    with runner.Lock(store.root), pytest.raises(RuntimeError), runner.Lock(store.root):
        pass


def test_pair_verdict_and_report(setup):
    start, store, _ = setup

    def b_wins(env, task, agent, seed, record):
        record({"type": "step", "n": 1, "content": "</script><script>alert(1)", "calls": [],
                "prompt_tokens": 1, "completion_tokens": 1, "elapsed": 0})
        won = agent.name == "b"
        return result(int(won), "resolved" if won else "tests failed", 50 if won else 100)
    start(solve=b_wins)
    assert pair(store, "e", "none", "b", PLAN)["resolved"].estimate == 1.0
    text = verdict_text(store, "e", "none", "b", PLAN)
    assert "b compared with none: BETTER" in text
    assert "WORSE" in verdict_text(store, "e", "b", "none", PLAN)
    data = export(store, "e", PLAN)
    assert data["mde_method"] == "paired_t_approximation"
    assert "not calibrated" in data["mde_note"]
    assert "paired-t approximations" in text
    assert data["effects"]["tokens"][0]["verdict"] == "better"  # fewer tokens
    page = build(store, "e", PLAN)
    assert "alert(1)" not in page and "http://" not in page and "https://" not in page
    assert "Answer: better" in page
    assert "not calibrated" in page and "Approx. smallest detectable" in page


def test_unfinished_experiment_gives_no_conclusion(setup):
    start, store, _ = setup
    start(max_runs=5)
    with pytest.raises(ValueError, match="missing"):
        pair(store, "e", "none", "b", PLAN)
    assert "not finished" in build(store, "e", PLAN)


@pytest.mark.parametrize("missing", ["some", "all"])
def test_unknown_costs_remain_unknown_in_exports_and_reports(setup, tmp_path, missing):
    from argparse import Namespace

    from patchwork.lab import results

    start, store, _ = setup
    start(max_runs=5)
    where = "" if missing == "all" else " WHERE id=(SELECT MIN(id) FROM runs)"
    store.db.execute("UPDATE runs SET tokens=NULL, seconds=NULL, bad_calls=NULL" + where)
    data = export(store, "e", PLAN)
    assert data["hours"] is None
    assert data["time_measured_runs"] == (0 if missing == "all" else 4)
    affected = [a for a in data["agents"]
                if a["measurement_coverage"]["tokens"] < a["runs"]]
    assert affected
    for a in affected:
        assert a["tokens_per_run"] is a["tokens_per_resolved"] is None
        assert a["minutes_per_run"] is a["bad_calls"] is None
    page = build(store, "e", PLAN)
    assert "TBD" in page and "omitted: token measurements are incomplete" in page
    assert "Token coverage" in page and "Time coverage" in page
    output = tmp_path / "RESULTS.md"
    results(Namespace(store=store.root, plan="experiments/analysis_plan.yaml", output=output))
    text = output.read_text()
    assert "TBD" in text and "Token coverage" in text and "Time coverage" in text


def test_measured_zero_costs_are_not_missing(setup):
    start, store, _ = setup
    start(max_runs=5)
    store.db.execute("UPDATE runs SET tokens=0, seconds=0, bad_calls=0")
    data = export(store, "e", PLAN)
    assert data["hours"] == 0 and data["time_measured_runs"] == 5
    for a in data["agents"]:
        assert a["tokens_per_run"] == a["minutes_per_run"] == a["bad_calls"] == 0
        assert a["measurement_coverage"]["tokens"] == a["runs"]
    assert "omitted: token measurements" not in build(store, "e", PLAN)


def test_dev_task_data_never_becomes_a_confirmatory_result(setup):
    start, store, _ = setup
    start()
    row = store.db.execute("SELECT provenance FROM experiments WHERE name='e'").fetchone()
    provenance = {**json.loads(row[0]), "tasks_file": "experiments\\tasks\\dev.json"}
    store.db.execute("UPDATE experiments SET provenance=? WHERE name='e'",
                     (json.dumps(provenance),))
    data = export(store, "e", PLAN)
    assert data["evidence_scope"] == "development"
    assert data["agents"] and data["effects"] == {}
    page = build(store, "e", PLAN)
    assert "Development data only" in page
    assert "Answer: better" not in page and "Effect on the resolve rate" not in page
    text = verdict_text(store, "e", "none", "b", PLAN)
    assert "Development data only" in text and "CANNOT TELL" not in text


def test_factorial_analysis_reads_cells_from_configs(setup):
    start, store, _ = setup

    def a_helps(env, task, agent, seed, record):
        return result(int(agent.has("a")), "x")
    start(tuple(c or "none" for c in FACTORIAL_CELLS), a_helps, repeats=1)
    effects = {e.name: e for e in factorial(store, "e", PLAN)["resolved"]}
    assert effects["A"].estimate == 1 and effects["B"].estimate == 0
    assert effects["A"].p_adjusted == pytest.approx(4 * 2 / 2**9)


def test_task_lists_detect_changes(tmp_path, make_task):
    tasks = {f"t{i}": make_task(f"t{i}") for i in range(6)}
    path = tmp_path / "main.json"
    write_list(list(tasks.values())[:3], path, "note")
    assert len(read_list(path, tasks)) == 3
    with pytest.raises(ValueError, match="changed"):
        read_list(path, {**tasks, "t1": make_task("t1", issue="other")})
    raw = json.loads(path.read_text())
    raw["tasks"].pop("t0")
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="edited"):
        read_list(path, tasks)


def test_pools_are_disjoint_and_repeatable(make_task):
    tasks = [make_task(f"t{i}") for i in range(20)]
    one = sample_pools(tasks, {"main": 8, "holdout": 8}, 1)
    assert one == sample_pools(tasks[::-1], {"main": 8, "holdout": 8}, 1)
    assert not set(one["main"]) & set(one["holdout"])
    with pytest.raises(ValueError, match="only 20"):
        sample_pools(tasks, {"main": 21}, 1)


def test_configs_load_and_typos_are_errors(tmp_path):
    exp = load_experiment("experiments/factorial.yaml")
    assert [a.factors for a in exp.agents] == list(FACTORIAL_CELLS)
    assert len({a.hash() for a in exp.agents}) == 8
    assert len({a.limits for a in exp.agents}) == 1
    raw = yaml.safe_load(open("experiments/factorial.yaml", encoding="utf-8"))
    raw["limits"] = {"max_step": 3}
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(TypeError):
        load_experiment(bad)
    assert Plan.load("experiments/analysis_plan.yaml").primary == "resolved"


def test_advice_states_power_and_cost():
    text = advice(40, 2, 0.10, 0.30, 2.5, 15, 8)
    assert "160 runs" in text and "40.0 hours" in text and "5 day(s)" in text
    with pytest.raises(ValueError):
        only(load_experiment("experiments/factorial.yaml"), "ad", "ad")
