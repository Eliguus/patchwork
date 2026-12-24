"""Shared helpers."""

import pytest

from patchwork.sandbox import ExecResult
from patchwork.tasks import Task


class MemorySandbox:
    """Files in a dict, and scripted answers for commands. Fast and deterministic."""

    def __init__(self, files=None, answers=None):
        self.files = {k: v if isinstance(v, bytes) else v.encode()
                      for k, v in (files or {}).items()}
        self.answers = answers or {}
        self.commands = []

    def exec(self, command, timeout=120):
        self.commands.append(command)
        for part, answer in self.answers.items():
            if part in command:
                return answer if isinstance(answer, ExecResult) else ExecResult(0, answer)
        return ExecResult(0, "")

    def read_file(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    def write_file(self, path, data):
        self.files[path] = data

    def close(self):
        pass


@pytest.fixture
def memory():
    return MemorySandbox


@pytest.fixture
def make_task():
    def make(name="t1", repo="r1", **kw):
        values = dict(instance_id=name, repo=repo, base_commit="b", created_at="2026-04-01",
                      image="img", issue="It is broken.", interface="", patch="", test_patch="",
                      fail_to_pass=("tests/test_a.py::test_x",), pass_to_pass=(),
                      test_command="pytest")
        return Task(**{**values, **kw})
    return make
