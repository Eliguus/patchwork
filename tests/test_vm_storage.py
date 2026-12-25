"""Guest disk maintenance must preserve data and refuse active or shrinking disks."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux VM maintenance")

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


@pytest.mark.parametrize("corrupt", [False, True])
def test_ram_move_verifies_copy_before_releasing_original(tmp_path, monkeypatch, corrupt):
    import patchwork.hardware

    state, ram = tmp_path / "guest", tmp_path / "ram" / "root.qcow2"
    state.mkdir()
    monkeypatch.setattr(vm, "STATE", state)
    monkeypatch.setattr(vm, "RAM_DISK", ram)
    monkeypatch.setattr(patchwork.hardware, "free_memory_gb", lambda: 32)
    content = b"owned disposable cache, never a model or result"
    original = state / "root.qcow2"
    original.write_bytes(content)
    (state / "manifest.json").write_text("{}")
    if corrupt:
        monkeypatch.setattr(vm, "file_hash", lambda p: "original" if p == original else "bad")
        with pytest.raises(RuntimeError, match="verification failed"):
            vm.ramdisk()
        assert not original.is_symlink() and original.read_bytes() == content
        assert not ram.exists() and not ram.with_suffix(".partial").exists()
    else:
        vm.ramdisk()
        assert original.is_symlink() and original.resolve() == ram
        assert original.read_bytes() == content
        assert not (state / "root-before-ram.qcow2").exists()
        assert json.loads((state / "manifest.json").read_text())["storage_backend"] == "tmpfs"


@pytest.mark.skipif(not shutil.which("qemu-io"), reason="optional QEMU storage tools")
def test_restore_preserves_real_guest_blocks(tmp_path, monkeypatch):
    state, ram = tmp_path / "guest", tmp_path / "temporary.qcow2"
    state.mkdir()
    monkeypatch.setattr(vm, "STATE", state)
    monkeypatch.setattr(vm, "RAM_DISK", ram)
    subprocess.run(["qemu-img", "create", "-f", "qcow2", str(ram), "16M"], check=True)
    subprocess.run(["qemu-io", "-f", "qcow2", "-c", "write -P 0xa5 1048576 65536",
                    str(ram)], check=True)
    (state / "root.qcow2").symlink_to(ram)
    (state / "manifest.json").write_text(json.dumps({"storage_backend": "tmpfs"}))
    vm.restore_disk()
    disk = state / "root.qcow2"
    assert disk.is_file() and not disk.is_symlink() and not ram.exists()
    subprocess.run(["qemu-io", "-f", "qcow2", "-c", "read -P 0xa5 1048576 65536",
                    str(disk)], check=True)
    assert json.loads((state / "manifest.json").read_text())["storage_backend"] == "file"
