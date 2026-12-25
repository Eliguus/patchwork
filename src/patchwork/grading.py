"""Grade a diff in a fresh sandbox. Nothing here is ever shown to the agent."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass

from .sandbox import InfraError, Sandbox
from .tasks import Task, patch_files

_STATUS = re.compile(r"^(PASSED|FAILED|ERROR|XFAIL|XPASS|SKIPPED) (.+)$")
_GOOD = {"PASSED", "XFAIL"}


@dataclass(frozen=True)
class Grade:
    """The result of the hidden tests."""

    resolved: bool
    reason: str
    fixed: int = 0  # FAIL_TO_PASS tests that now pass
    to_fix: int = 0
    broken: int = 0  # PASS_TO_PASS tests that now fail
    log_tail: str = ""
    failing: tuple[str, ...] = ()  # up to ten required tests that did not pass


def collect_diff(box: Sandbox, base: str) -> str:
    """Everything that changed since ``base``, including new files and the agent's commits."""
    r = box.exec(f"git add -A && git diff --cached --binary --no-color --no-ext-diff {base} "
                 "> .git/patchwork.diff", timeout=120)
    if r.exit_code:
        raise InfraError(f"could not collect the diff: {r.output[-500:]}")
    return box.read_file(".git/patchwork.diff").decode("utf-8", errors="surrogateescape")


def parse_results(log: str) -> dict[str, str]:
    """Read the summary of ``pytest -rA``: test id to status.

    Only the last summary section counts, so text printed by a test cannot fake a pass.
    An id is also stored up to its first space, as SWE-bench stores it. When several tests
    share that short id, one failure marks it as failed.
    """
    parts = re.split(r"^=+ short test summary info =+$", log, flags=re.M)
    if len(parts) < 2:
        return {}
    results: dict[str, str] = {}
    for line in parts[-1].splitlines():
        m = _STATUS.match(line.strip())
        if not m:
            continue
        status, name = m.groups()
        name = name.split(" - ")[0].strip()
        for key in {name, name.split()[0]}:
            if results.get(key, "PASSED") in _GOOD:
                results[key] = status
    return results


def grade(box: Sandbox, task: Task, diff: str, timeout: int = 1200) -> Grade:
    """Apply the agent's diff, put the official tests in place, run them and read the result."""
    to_fix = len(task.fail_to_pass)
    if diff.strip():
        box.write_file(".git/agent.diff", diff.encode("utf-8", errors="surrogateescape"))
        r = box.exec("git apply --whitespace=nowarn .git/agent.diff")
        if r.exit_code:
            return Grade(False, "patch did not apply", 0, to_fix, 0, r.output[-1000:])

    tests = sorted(set(patch_files(task.test_patch)))
    restore = "".join(f"git checkout -q HEAD -- {q} 2>/dev/null || rm -f -- {q}\n"
                      for q in map(shlex.quote, tests))
    box.write_file(".git/tests.diff", task.test_patch.encode())
    r = box.exec(restore + "git apply --whitespace=nowarn .git/tests.diff")
    if r.exit_code:
        raise InfraError(f"{task.instance_id}: test patch did not apply: {r.output[-500:]}")

    run = box.exec(task.test_command, timeout=timeout)
    results = parse_results(run.output)
    fixed = sum(results.get(t) in _GOOD for t in task.fail_to_pass)
    broken = sum(results.get(t) not in _GOOD for t in task.pass_to_pass)
    resolved = not run.timed_out and fixed == to_fix > 0 and broken == 0
    if resolved:
        reason = "resolved"
    elif run.timed_out:
        reason = "tests timed out"
    elif not results:
        reason = "tests did not run"
    else:
        reason = "tests failed"
    failing = [f"{results.get(t, 'MISSING')} {t}" for t in (*task.fail_to_pass, *task.pass_to_pass)
               if results.get(t) not in _GOOD]
    return Grade(resolved, reason, fixed, to_fix, broken, run.output[-2000:], tuple(failing[:10]))

