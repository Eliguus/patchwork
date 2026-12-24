"""Remove everything that could reveal the fix, and prove that it is gone."""

from __future__ import annotations

import shlex

from .agent import first_messages
from .sandbox import InfraError, Sandbox
from .tasks import Task

_GIT = "git -c user.name=base -c user.email=base@localhost -c commit.gpgsign=false"


def scrub_history(box: Sandbox) -> str:
    """Replace ``.git`` with a single commit of the current files. Returns its id.

    Deleting future commits, tags and reflogs one by one can miss some. A new repository
    cannot contain them. The cost is that the agent loses ``git log`` and ``git blame``.
    """
    r = box.exec(
        "rm -rf .git && git init -q && git config core.autocrlf false && git add -A && "
        f"{_GIT} commit -q --allow-empty -m base && git rev-parse HEAD", timeout=300)
    if r.exit_code:
        raise InfraError(f"could not reset git history: {r.output[-500:]}")
    return r.output.strip().splitlines()[-1]


def history_leaks(box: Sandbox) -> list[str]:
    """Problems with the repository's history; empty when it is clean."""
    checks = {
        "more than one commit": "test $(git rev-list --all --count) -eq 1",
        "tags": 'test -z "$(git tag)"',
        "remotes": 'test -z "$(git remote)"',
        "extra branches": "test $(git for-each-ref | wc -l) -eq 1",
        "old reflog entries": "test $(git reflog --all | wc -l) -le 2",
        "unreachable objects": 'test -z "$(git fsck --unreachable --no-reflogs 2>/dev/null)"',
        "packed refs or alternates": "test ! -e .git/packed-refs -a "
                                     "! -e .git/objects/info/alternates",
    }
    return _failed(box, checks)


def _failed(box: Sandbox, checks: dict[str, str]) -> list[str]:
    """Run all checks in one command and return the names of those that fail."""
    script = "".join(f"( {command} ) >/dev/null 2>&1 || echo {shlex.quote(name)}\n"
                     for name, command in checks.items())
    r = box.exec(script + "echo finished", timeout=300)
    lines = r.output.splitlines()
    if not lines or lines[-1] != "finished":
        raise InfraError(f"leak checks did not finish: {r.output[-300:]}")
    return lines[:-1]


def content_leaks(box: Sandbox, task: Task) -> list[str]:
    """Check that neither the gold patch nor the test patch is already applied."""
    checks = {}
    for name, patch in (("gold", task.patch), ("test", task.test_patch)):
        path = f".git/patchwork-{name}.diff"
        box.write_file(path, patch.encode())
        checks[f"{name} patch is present in the repository"] = f"! git apply -R --check {path}"
    try:
        return _failed(box, checks)
    finally:
        # These files hold the answer. Prove that they are gone before the agent starts.
        r = box.exec("rm -f .git/patchwork-*.diff; ls .git/patchwork-*.diff 2>/dev/null | wc -l")
        if r.output.strip() != "0":
            raise InfraError("could not remove the check files")


def prompt_leaks(task: Task) -> list[str]:
    """Check that the opening prompt names no hidden test that the issue does not mention."""
    public = task.public()
    prompt = first_messages(public.issue, public.interface)[1]["content"]
    given = public.issue + public.interface
    names = {t.split("::")[-1].split("[")[0] for t in task.fail_to_pass}
    return [f"prompt names hidden test {n}" for n in sorted(names)
            if n in prompt and n not in given]
