"""tools/best.sh must find the interpreter that the README tells users to create."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "best.sh"


def stub(path, name):
    path.parent.mkdir(parents=True)
    path.write_text(f'#!/bin/sh\necho {name} "$@"\n')
    path.chmod(0o755)
    return path


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_project_venv_is_found_and_explicit_python_wins(tmp_path):
    (tmp_path / "tools").mkdir()
    shutil.copy(SCRIPT, tmp_path / "tools")
    stub(tmp_path / ".venv/bin/python", "project")
    other = stub(tmp_path / "other/bin/python", "explicit")
    env = {k: v for k, v in os.environ.items() if k not in ("DDZ_PYTHON", "DDZ_CHECKPOINT")}

    def run(**extra):
        return subprocess.run(["bash", str(tmp_path / "tools/best.sh"), "--check-model"], cwd="/",
                              env={**env, **extra}, capture_output=True, text=True)

    args = "-m ddz.cli.advisor --checkpoint recommended --check-model\n"
    assert run().stdout == "project " + args
    assert run(DDZ_PYTHON=str(other)).stdout == "explicit " + args
    missing = run(DDZ_PYTHON=str(tmp_path / "missing"))
    assert missing.returncode == 1 and "DDZ_PYTHON" in missing.stderr
