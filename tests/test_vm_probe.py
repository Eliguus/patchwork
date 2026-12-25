"""Operational batch resume must not repeat completed runs or extend approval."""

import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from subprocess import CompletedProcess

import pytest

spec = importlib.util.spec_from_file_location(
    "remaining_vm_probe", Path(__file__).parents[1] / "scripts/remaining_vm_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_cleanup_accepts_digest_removed_with_the_last_tag(monkeypatch):
    present, removed = True, []

    def inspect(command, **kwargs):
        return CompletedProcess(command, int(not present), "",
                                "" if present else "Error: No such image: repo@sha256:abc")

    def execute(command, phase):
        nonlocal present
        removed.append(command[-1])
        present = False  # Docker removes both tag and digest on the first call.

    monkeypatch.setattr(probe.subprocess, "run", inspect)
    probe.release_image("repo:latest", "repo@sha256:abc", execute)
    assert removed == ["repo:latest"]


def test_cleanup_does_not_hide_daemon_failure(monkeypatch):
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **k: CompletedProcess(
        a, 1, "", "Cannot connect to Docker daemon"))
    with pytest.raises(RuntimeError, match="inspection failed"):
        probe.release_image("repo:latest", "repo@sha256:abc", lambda *a: None)


def test_resume_keeps_finished_prefix_and_original_deadline():
    rows = [(71, "nolar__kopf-1225", "none", "done")]
    rows += [(*r, "done" if r[0] == 72 else "pending") for r in probe.EXPECTED]
    probe.check_queue(rows, resume=True)
    with pytest.raises(RuntimeError, match="--resume"):
        probe.check_queue(rows, resume=False)
    rows[-1] = (*rows[-1][:3], "done")
    with pytest.raises(RuntimeError, match="prefix"):
        probe.check_queue(rows, resume=True)
    record = {"deadline_at": "2026-12-25T17:11:12+00:00"}
    assert probe.remaining_seconds(record, datetime(2026, 12, 25, 12, 11, 12, tzinfo=UTC)) == 18000
    assert probe.remaining_seconds(record, datetime(2026, 12, 25, 17, 12, 12, tzinfo=UTC)) == -60


def test_temporary_cache_has_a_real_ram_reserve(monkeypatch):
    import patchwork.hardware

    monkeypatch.setattr(probe, "storage_backend", lambda: "tmpfs")
    monkeypatch.setattr(patchwork.hardware, "free_memory_gb", lambda: 7.9)
    with pytest.raises(RuntimeError, match="eight GiB"):
        probe.check_ram_reserve()
    monkeypatch.setattr(patchwork.hardware, "free_memory_gb", lambda: 9)
    assert probe.check_ram_reserve() == 9
