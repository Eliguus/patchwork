"""Leak checks and grading, on real git repositories."""

import pytest

from patchwork.demo import DemoEnvironment
from patchwork.grading import collect_diff, grade, parse_results
from patchwork.leaks import content_leaks, history_leaks, prompt_leaks, scrub_history
from patchwork.sandbox import KEEP_END_BYTES, KEEP_START_BYTES, LocalSandbox
from patchwork.tasks import full_test_command

GIT = "git -c user.name=t -c user.email=t@t"
LOG = "=== short test summary info ===\n"


@pytest.fixture(scope="module")
def demo():
    env = DemoEnvironment()
    return env, {t.instance_id: t for t in env.tasks()}


def test_scrub_removes_future_commits_tags_branches_and_reflog(tmp_path):
    box = LocalSandbox(tmp_path)
    box.write_file("a.py", b"x = 1\n")
    r = box.exec(
        "git init -q && git config core.autocrlf false && git add -A && "
        f"{GIT} commit -qm one && echo 'x = 2' > a.py && "
        f"{GIT} commit -qam 'the fix' && git tag v2 && git branch future && "
        "git reset -q --hard HEAD~1 && git remote add origin https://example.invalid/x")
    assert r.exit_code == 0, r.output
    before = history_leaks(box)
    assert {"more than one commit", "tags", "remotes", "extra branches"} <= set(before)
    base = scrub_history(box)
    assert history_leaks(box) == []
    assert box.read_file("a.py") == b"x = 1\n"
    r = box.exec(f"echo new > b.txt && git add -A && {GIT} commit -qm agent && echo 'x = 3' > a.py")
    diff = collect_diff(box, base)
    assert "+x = 3" in diff and "b.txt" in diff  # committed and uncommitted work


def test_content_leaks_finds_an_applied_gold_patch(demo):
    env, tasks = demo
    task = tasks["clamp"]
    box = env.open(task, for_agent=True)
    scrub_history(box)
    assert content_leaks(box, task) == []
    for path, text in env.specs["clamp"]["fixed"].items():
        box.write_file(path, text.encode())
    assert content_leaks(box, task) == ["gold patch is present in the repository"]
    assert not list(box.root.glob(".git/patchwork-*"))
    box.close()


def test_prompt_leaks(make_task):
    assert prompt_leaks(make_task()) == []
    assert prompt_leaks(make_task(issue="test_x fails")) == []  # public already
    assert not {"patch", "test_patch", "fail_to_pass", "test_command"} & set(
        make_task().public().__dict__)


def test_gold_passes_and_empty_fails(demo):
    env, tasks = demo
    task = tasks["slug"]
    for diff, expected in ((task.patch, True), ("", False)):
        box = env.open(task, for_agent=False)
        g = grade(box, task, diff)
        box.close()
        assert g.resolved is expected, g


def test_agent_cannot_win_by_writing_the_test_file(demo):
    env, tasks = demo
    cheat = ("diff --git a/test_clamp.py b/test_clamp.py\nnew file mode 100644\n--- /dev/null\n"
             "+++ b/test_clamp.py\n@@ -0,0 +1,2 @@\n+def test_upper():\n+    pass\n")
    box = env.open(tasks["clamp"], for_agent=False)
    g = grade(box, tasks["clamp"], cheat)
    box.close()
    assert not g.resolved and g.reason == "tests failed"


def test_patch_that_does_not_apply(demo):
    env, tasks = demo
    box = env.open(tasks["clamp"], for_agent=False)
    g = grade(box, tasks["clamp"], tasks["slug"].patch)
    box.close()
    assert g.reason == "patch did not apply"


def test_result_parsing():
    log = ("PASSED t.py::printed_by_a_test\n" + LOG
           + "PASSED t.py::a\nFAILED t.py::b - assert 1 - 2\nPASSED t.py::c[x y]\n"
             "FAILED t.py::c[x z] - no\nXFAIL t.py::d - known\nSKIPPED [1] t.py:3: why\n")
    r = parse_results(log)
    assert "t.py::printed_by_a_test" not in r
    assert (r["t.py::a"], r["t.py::b"], r["t.py::d"]) == ("PASSED", "FAILED", "XFAIL")
    assert r["t.py::c[x y]"] == "PASSED" and r["t.py::c[x"] == "FAILED"
    assert parse_results("crashed") == {}


def test_a_test_missing_from_the_results_is_not_a_pass(memory, make_task):
    task = make_task(pass_to_pass=("tests/test_a.py::gone",))
    box = memory({}, {"pytest": LOG + "PASSED tests/test_a.py::test_x\n"})
    g = grade(box, task, "")
    assert (g.resolved, g.fixed, g.broken) == (False, 1, 1)


def test_windows_line_endings_do_not_hide_results(tmp_path):
    r = LocalSandbox(tmp_path).exec("printf 'a\\r\\nb\\r\\n'")
    assert r.output == "a\nb\n"


def test_very_long_output_keeps_the_results_at_the_end(tmp_path):
    box = LocalSandbox(tmp_path)
    r = box.exec("echo first; head -c 3000000 /dev/zero | tr '\\0' x; echo; "
                 "echo '=== short test summary info ==='; echo 'PASSED t.py::test_a'; exit 3")
    assert r.exit_code == 3 and r.output.startswith("first\n")
    assert len(r.output) <= KEEP_START_BYTES + KEEP_END_BYTES
    assert parse_results(r.output) == {"t.py::test_a": "PASSED"}

    short = box.exec("seq 1 60000")  # longer than the start alone, so both parts are used
    assert short.output == "".join(f"{i}\n" for i in range(1, 60001))


def test_local_sandbox_stays_in_its_folder_and_times_out(tmp_path):
    box = LocalSandbox(tmp_path)
    with pytest.raises(PermissionError):
        box.read_file("../secret")
    assert box.exec("sleep 20", timeout=1).timed_out


def test_test_files_are_added_only_when_the_command_names_none():
    patch = "".join(f"diff --git a/{f} b/{f}\n" for f in (
        "tests/test_b.py", "tests/conftest.py", "tests/data.json", "pkg/a_test.py"))
    assert full_test_command("pytest -rA", patch) == "pytest -rA pkg/a_test.py tests/test_b.py"
    assert full_test_command("pytest tests/test_z.py", patch) == "pytest tests/test_z.py"
