"""Needs Docker and the small python:3.12-slim image; skipped without them."""

import shutil
import subprocess
from contextlib import closing

import pytest

from patchwork.sandbox import DockerSandbox

IMAGE = "python:3.12-slim"


def _image_ready() -> bool:
    return bool(shutil.which("docker")) and not subprocess.run(
        ["docker", "image", "inspect", IMAGE], capture_output=True).returncode


@pytest.mark.docker
@pytest.mark.skipif(not _image_ready(), reason=f"needs Docker and {IMAGE}")
@pytest.mark.parametrize("root", ["/opt/conda", "/opt/miniconda3"])
def test_the_agent_gets_the_projects_python_in_both_image_layouts(root):
    with closing(DockerSandbox(IMAGE, workdir="/")) as box:
        made = box.exec(
            f"mkdir -p {root}/bin {root}/envs/testbed/bin && "
            f"echo 'export PATH={root}/envs/testbed/bin:$PATH' > {root}/bin/activate && "
            f"ln -s $(command -v python) {root}/envs/testbed/bin/python"
        )
        assert made.exit_code == 0
        assert box.exec("command -v python").output.strip() == f"{root}/envs/testbed/bin/python"
