"""Guest disk maintenance must preserve data and refuse active or shrinking disks."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "docker_vm", Path(__file__).parents[1] / "scripts/docker_vm.py")
vm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vm)


def test_resize_refuses_a_running_vm(tmp_path, monkeypatch):
    monkeypatch.setattr(vm, "STATE", tmp_path)
    (tmp_path / "qemu.pid").write_text(str(os.getpid()))
    with pytest.raises(RuntimeError, match="power down"):
        vm.resize(16)


def test_resize_never_shrinks_and_records_verified_growth(tmp_path, monkeypatch):
    monkeypatch.setattr(vm, "STATE", tmp_path)
    current, commands = 10 * 1024**3, []

    def info(*args, **kwargs):
        return json.dumps({"virtual-size": current})

    def run(*args):
        nonlocal current
        commands.append(args)
        current = 16 * 1024**3

    monkeypatch.setattr(vm.subprocess, "check_output", info)
    monkeypatch.setattr(vm, "run", run)
    monkeypatch.setattr(vm.shutil, "disk_usage", lambda _: SimpleNamespace(free=20 * 1024**3))
    (tmp_path / "manifest.json").write_text(json.dumps({"image_sha256": "unchanged"}))
    with pytest.raises(ValueError, match="shrinking"):
        vm.resize(9)
    assert commands == []
    vm.resize(16)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert current == manifest["disk_virtual_bytes"] == 16 * 1024**3
    assert manifest["image_sha256"] == "unchanged"
    assert manifest["storage_history"][0]["previous_virtual_bytes"] == 10 * 1024**3
