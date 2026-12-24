"""Failure labels and the contamination probe."""

import json

import pytest

from patchwork.failures import LABELS, compare_probes, probe_messages, probe_result, suggest

GOLD = "diff --git a/src/a.py b/src/a.py\n"


def step(name="bash", args="{}", ok=True):
    return {"type": "step", "calls": [{"name": name, "arguments": args, "ok": ok}]}


def run(status="submitted", diff=GOLD, **grade):
    return {"status": status, "diff": diff, "grade": json.dumps(
        {"reason": "tests failed", "fixed": 0, "to_fix": 1, "broken": 0, **grade})}


@pytest.mark.parametrize("row,steps,expected", [
    (run("infra_failed"), [], "environment"),
    (run(reason="tests did not run"), [step()], "environment"),
    (run(), [step(ok=False), step()], "malformed_calls"),
    (run("limit_steps"), [step()] * 4, "loop"),
    (run("limit_steps"), [step(args=str(i)) for i in range(9)], "limit"),
    (run(diff="diff --git a/b.py b/b.py\n"), [step()], "wrong_location"),
    (run(diff=""), [step()], "wrong_location"),
    (run(fixed=1, broken=2), [step()], "broke_tests"),
    (run(), [step()], "wrong_fix")])
def test_labels(make_task, row, steps, expected):
    assert suggest(row, steps, make_task(patch=GOLD)) == expected
    assert expected in LABELS


def test_probe_shows_only_the_issue_and_scores_the_file(make_task):
    task = make_task(patch=GOLD, issue="It crashes")
    text = probe_messages(task)[0]["content"]
    assert "It crashes" in text and "a.py" not in text
    assert probe_result(task, "Change src/a.py")["named_file"]
    assert not probe_result(task, "Change lib/a.py")["named_file"]
    assert probe_result(make_task(patch=GOLD, issue="see a.py"), "")["file_in_issue"]


def test_probe_comparison_ignores_given_away_files():
    def rows(hits, n, given=0):
        return [{"named_file": i < hits, "file_in_issue": False} for i in range(n)] + [
            {"named_file": True, "file_in_issue": True}] * given
    text = compare_probes(rows(20, 30, 5), rows(2, 30))
    assert "20 of 30" in text and "2 of 30" in text and "p = 0.000" in text
