"""Prepare and boot a local QEMU guest for Docker on a restricted GPU pod.

Requires qemu-system-x86, qemu-utils and genisoimage. The model stays on the
outer GPU host. Docker's forwarded API listens only on host loopback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data/docker-vm"
IMAGE_URL = "https://cloud-images.ubuntu.com/noble/current/noble-server-cloudimg-amd64.img"
DOCKER_ARCHIVE = ROOT / "data/docker/29.4.1/docker-29.4.1.tgz"
DOCKER_SHA = "0fb3d2b72414ab862d68517f0b17b78c93c149d1c5c461acb969aacde1a2189d"
PORT = 23750


def guest_packages() -> list[dict]:
    """Download the host's matching Ubuntu networking packages without installing them."""
    folder = STATE / "debs"
    folder.mkdir(exist_ok=True)
    packages = ["iptables", "libip4tc2", "libip6tc2", "libnetfilter-conntrack3",
                "libnfnetlink0", "libnftnl11", "libmnl0", "libxtables12"]
    pinned = []
    for name in packages:
        version = subprocess.check_output(
            ["dpkg-query", "-W", "-f=${Version}", name], text=True).strip()
        pinned.append(f"{name}={version}")
    subprocess.run(["apt-get", "download", *pinned], cwd=folder, check=True)
    checksums, manifest = [], []
    for path in sorted(folder.glob("*.deb")):
        digest = file_hash(path)
        checksums.append(f"{digest}  {path.name}")
        manifest.append({"file": path.name, "sha256": digest, "bytes": path.stat().st_size})
    (folder / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
    return manifest


def run(*args: str) -> None:
    """Run a local provisioning command, stopping immediately on failure."""
    subprocess.run(args, check=True)


def file_hash(path: Path) -> str:
    """Return a file's streaming SHA-256 without loading it into RAM."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_offline() -> None:
    """Refuse to replace boot assets or resize a disk used by a live VM."""
    pidfile = STATE / "qemu.pid"
    if pidfile.exists() and Path(f"/proc/{int(pidfile.read_text())}").exists():
        raise RuntimeError("power down the owned VM before changing its boot assets or disk")


def prepare() -> None:
    """Download the checked Ubuntu image and create a bounded disk and seed ISO."""
    require_offline()
    STATE.mkdir(parents=True, exist_ok=True)
    if not DOCKER_ARCHIVE.exists() or file_hash(DOCKER_ARCHIVE) != DOCKER_SHA:
        raise RuntimeError("the pinned Docker archive must exist and match its checksum")
    sums_url = IMAGE_URL.rsplit("/", 1)[0] + "/SHA256SUMS"
    with urllib.request.urlopen(sums_url, timeout=60) as response:
        sums = response.read().decode()
    expected = next(line.split()[0] for line in sums.splitlines()
                    if line.split()[-1].lstrip("*") == Path(IMAGE_URL).name)
    image = STATE / "ubuntu-noble.img"
    if not image.exists():
        if shutil.disk_usage(STATE).free < 2 * 1024**3:
            raise RuntimeError("insufficient free disk for the guest base image")
        partial = image.with_suffix(".partial")
        print("Downloading the official Ubuntu guest image", flush=True)
        with urllib.request.urlopen(IMAGE_URL, timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=8 * 1024**2)
        if file_hash(partial) != expected:
            raise RuntimeError("Ubuntu image checksum mismatch; no VM was started")
        partial.rename(image)
    elif file_hash(image) != expected:
        raise RuntimeError("existing guest base differs from upstream; preserve and inspect it")
    disk = STATE / "root.qcow2"
    if not disk.exists():
        run("qemu-img", "create", "-f", "qcow2", "-F", "qcow2", "-b", str(image),
            str(disk), "10G")
    service = (
        "[Unit]\nDescription=Patchwork isolated guest Docker daemon\n"
        "After=network-online.target\nWants=network-online.target\n[Service]\n"
        "ExecStart=/usr/local/bin/dockerd --host=unix:///var/run/docker.sock "
        "--host=tcp://0.0.0.0:2375 --tls=false\nRestart=on-failure\n"
        "[Install]\nWantedBy=multi-user.target\n")
    packages = guest_packages()
    bootstrap = (
        "set -eu\nmkdir -p /mnt/bootstrap\n"
        "mount -o ro LABEL=cidata /mnt/bootstrap\n"
        f"echo '{DOCKER_SHA}  /mnt/bootstrap/docker.tgz' | sha256sum -c -\n"
        "cd /mnt/bootstrap/debs\nsha256sum -c SHA256SUMS\n"
        "dpkg -i ./*.deb\n"
        "tar xzf /mnt/bootstrap/docker.tgz -C /usr/local/bin --strip-components=1\n"
        "systemctl daemon-reload\nsystemctl enable --now patchwork-docker.service\n")
    config = {
        "package_update": False,
        "ssh_pwauth": False,
        "write_files": [{"path": "/etc/systemd/system/patchwork-docker.service",
                         "permissions": "0644", "content": service}],
        "runcmd": [["bash", "-eu", "-c", bootstrap]]}
    (STATE / "user-data").write_text("#cloud-config\n" + json.dumps(config, indent=2) + "\n")
    (STATE / "meta-data").write_text(
        "instance-id: patchwork-docker-vm-1\nlocal-hostname: patchwork-docker\n")
    run("genisoimage", "-quiet", "-output", str(STATE / "seed.iso"), "-volid", "cidata",
        "-joliet", "-rock", "-graft-points", f"user-data={STATE / 'user-data'}",
        f"meta-data={STATE / 'meta-data'}", f"docker.tgz={DOCKER_ARCHIVE}",
        f"debs={STATE / 'debs'}")
    (STATE / "manifest.json").write_text(json.dumps({
        "image_url": IMAGE_URL, "image_sha256": expected, "image_size_bytes": image.stat().st_size,
        "docker_sha256": DOCKER_SHA, "disk_virtual_bytes": json.loads(subprocess.check_output(
            ["qemu-img", "info", "--output=json", str(disk)], text=True))["virtual-size"],
        "bootstrap_iso_sha256": file_hash(STATE / "seed.iso"),
        "guest_packages": packages,
        "memory_mib": 4096, "vcpus": 2, "accelerator": "tcg",
        "docker_host": f"tcp://127.0.0.1:{PORT}",
        "qemu_version": subprocess.check_output(
            ["qemu-system-x86_64", "--version"], text=True).splitlines()[0]}, indent=2) + "\n")
    print("Guest image and read-only bootstrap ISO prepared.", flush=True)


def start() -> None:
    """Boot the prepared guest with software emulation and loopback-only API forwarding."""
    if not (STATE / "seed.iso").exists():
        raise RuntimeError("run prepare first")
    command = [
        "qemu-system-x86_64", "-name", "patchwork-docker", "-machine", "q35",
        "-accel", "tcg,thread=multi", "-cpu", "max", "-smp", "2", "-m", "4096",
        "-drive", f"file={STATE / 'root.qcow2'},if=virtio,format=qcow2,discard=unmap",
        "-drive", f"file={STATE / 'seed.iso'},if=virtio,format=raw,readonly=on",
        "-nic", f"user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:{PORT}-:2375",
        "-display", "none", "-serial", f"file:{STATE / 'console.log'}",
        "-monitor", "none", "-qmp", f"unix:{STATE / 'qmp.sock'},server=on,wait=off",
        "-pidfile", str(STATE / "qemu.pid"), "-daemonize"]
    run(*command)
    (STATE / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    print(f"VM started. Docker endpoint: tcp://127.0.0.1:{PORT}", flush=True)


def status() -> None:
    """Print only non-identifying guest Docker metadata, or an explicit startup status."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/info", timeout=5) as response:
            info = json.load(response)
    except (OSError, urllib.error.URLError):
        print("Docker API not ready; inspect data/docker-vm/console.log")
        return
    selected = {k: info.get(k) for k in ("ServerVersion", "KernelVersion", "OperatingSystem",
                                       "Architecture", "NCPU", "MemTotal", "Driver",
                                       "SecurityOptions")}
    (STATE / "docker-info.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(json.dumps(selected, indent=2))


def resize(disk_gib: int) -> None:
    """Grow an offline disposable guest disk, preserving its backing image and history."""
    if disk_gib < 1:
        raise ValueError("disk size must be a positive number of GiB")
    require_offline()
    disk = STATE / "root.qcow2"
    info = json.loads(subprocess.check_output(
        ["qemu-img", "info", "--output=json", str(disk)], text=True))
    before, requested = info["virtual-size"], disk_gib * 1024**3
    if requested < before:
        raise ValueError("shrinking the guest disk is not allowed")
    if shutil.disk_usage(STATE).free < 5 * 1024**3:
        raise RuntimeError("five GiB of host disk reserve is required")
    if requested > before:
        run("qemu-img", "resize", str(disk), f"{disk_gib}G")
    after = json.loads(subprocess.check_output(
        ["qemu-img", "info", "--output=json", str(disk)], text=True))["virtual-size"]
    if after != requested:
        raise RuntimeError("the guest virtual disk did not reach the requested size")
    manifest_path = STATE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.setdefault("storage_history", []).append({
        "at": datetime.now(UTC).isoformat(), "previous_virtual_bytes": before,
        "virtual_bytes": after, "reason": "grow-only operator action; no running container"})
    manifest["disk_virtual_bytes"] = after
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Guest disk expanded to {disk_gib} GiB; verify guest filesystem growth after boot.")


def main() -> None:
    """Run one explicit VM setup action."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "start", "status", "resize"])
    parser.add_argument("--disk-gib", type=int, help="grow-only size for an offline guest")
    args = parser.parse_args()
    if args.action == "resize":
        if args.disk_gib is None:
            parser.error("resize requires --disk-gib")
        resize(args.disk_gib)
    else:
        {"prepare": prepare, "start": start, "status": status}[args.action]()


if __name__ == "__main__":
    main()
