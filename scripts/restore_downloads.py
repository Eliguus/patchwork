"""List or explicitly restore pinned downloadable assets removed for transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def assets() -> dict:
    model = json.loads((ROOT / "experiments/models/qwen3.5-27b-q4_k_m.json").read_text())
    docker = json.loads((ROOT / "experiments/environment/docker-29.4.1.json").read_text())
    result = {
        "model-27b": {
            "url": f"https://huggingface.co/{model['repository']}/resolve/"
                   f"{model['revision']}/{model['filename']}",
            "path": f"data/models/{model['filename']}",
            "sha256": model["sha256"], "size_bytes": model["size_bytes"],
        },
        "docker": {"url": docker["source"], "sha256": docker["sha256"],
                   "size_bytes": docker["size_bytes"],
                   "path": "data/docker/29.4.1/docker-29.4.1.tgz"},
    }
    manifest = ROOT / "experiments/models/llama-b13683-linux-cuda12.8.json"
    for i, item in enumerate(json.loads(manifest.read_text())["assets"]):
        result[f"llama-linux-{i + 1}"] = {
            "url": item["url"], "sha256": item["sha256"],
            "size_bytes": item["size_bytes"],
            "path": f"data/llama-linux/{item['name']}",
        }
    return result


def restore(item: dict) -> None:
    target = ROOT / item["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"preserving existing file: {target}")
    partial = target.with_name(target.name + ".partial")
    output = partial.open("xb")
    try:
        with output as out:
            with urllib.request.urlopen(item["url"], timeout=120) as response:
                shutil.copyfileobj(response, out, length=8 * 1024**2)
        with partial.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if partial.stat().st_size != item["size_bytes"] or actual != item["sha256"]:
            raise RuntimeError(f"download verification failed: {partial}")
        # A hard link refuses replacement even if another process created the target.
        target.hardlink_to(partial)
        print(f"Verified {target}")
    finally:
        if partial.exists():
            partial.unlink()


def main() -> None:
    catalog = assets()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", nargs="+", choices=sorted(catalog))
    args = parser.parse_args()
    if not args.download:
        print(json.dumps(catalog, indent=2))
    else:
        for name in args.download:
            restore(catalog[name])


if __name__ == "__main__":
    main()
