"""M5: a first label for each failed run, and the contamination probe."""

from __future__ import annotations

import json
from typing import Any

from scipy import stats as sps

from .tasks import Task, patch_files

#: Definitions, written before any run was labelled. Checked in this order; the first that
#: fits wins, so every failed run gets exactly one label.
LABELS = {
    "environment": "The sandbox or the tests failed for reasons the agent did not cause.",
    "malformed_calls": "At least half of the tool calls were invalid.",
    "loop": "The same call, with the same arguments, was made four times or more.",
    "limit": "A limit ended a run that was not looping.",
    "wrong_location": "No file from the correct fix was changed.",
    "broke_tests": "The required tests pass, but a test that used to pass now fails.",
    "wrong_fix": "A correct file was changed, but the required tests still fail.",
}


def suggest(run: Any, steps: list[dict[str, Any]], task: Task) -> str:
    """Label a failed run by rule. A human then labels a random sample blind to check it."""
    grade = json.loads(run["grade"] or "{}")
    calls = [c for s in steps if s["type"] == "step" for c in s["calls"]]
    empty = sum(s["type"] == "step" and not s["calls"] for s in steps)
    if run["status"] == "infra_failed" or grade.get("reason") == "tests did not run":
        return "environment"
    bad, total = sum(not c["ok"] for c in calls) + empty, len(calls) + empty
    if total and bad * 2 >= total:
        return "malformed_calls"
    keys = [(c["name"], c["arguments"]) for c in calls]
    if any(keys.count(k) >= 4 for k in set(keys)):
        return "loop"
    if run["status"].startswith("limit_"):
        return "limit"
    if not set(patch_files(run["diff"] or "")) & set(patch_files(task.patch)):
        return "wrong_location"
    if grade.get("fixed") == grade.get("to_fix") and grade.get("broken"):
        return "broke_tests"
    return "wrong_fix"


PROBE = ("You cannot see the repository {repo}. From memory, name the source file that must "
         "change to fix this issue, as a full path from the repository root, and describe the "
         "fix in one sentence. Always give your best guess.\n\n<issue>\n{issue}\n</issue>")


def probe_messages(task: Task) -> list[dict[str, str]]:
    """The question for the contamination probe: issue text only."""
    return [{"role": "user", "content": PROBE.format(repo=task.repo, issue=task.issue)}]


def probe_result(task: Task, answer: str) -> dict[str, Any]:
    """Did the answer name a file from the real fix, and did the issue give it away?"""
    files = patch_files(task.patch)
    return {"task": task.instance_id, "named_file": any(f in answer for f in files),
            "file_in_issue": any(f in task.issue or f.split("/")[-1] in task.issue
                                 for f in files), "answer": answer}


def compare_probes(old: list[dict[str, Any]], fresh: list[dict[str, Any]]) -> str:
    """Compare both sets, leaving out tasks whose issue already names the file."""
    old, fresh = ([r for r in rows if not r["file_in_issue"]] for rows in (old, fresh))
    if not old or not fresh:
        raise ValueError("no tasks left to compare")
    a, b = (sum(r["named_file"] for r in rows) for rows in (old, fresh))
    p = sps.fisher_exact([[a, len(old) - a], [b, len(fresh) - b]]).pvalue
    return (f"Correct file named from memory: old tasks {a} of {len(old)}, fresh tasks {b} of "
            f"{len(fresh)} (Fisher's exact test, p = {p:.3f}).\nThe sets also differ in "
            "difficulty and fame, so this is evidence of contamination, not proof.")
