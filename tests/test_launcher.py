"""Launchers must find the interpreter that the README tells users to create."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "best.sh"
ADVISOR_BAT = ROOT / "advisor.bat"


def stub(path, name):
    path.parent.mkdir(parents=True)
    path.write_text(f'#!/bin/sh\necho {name} "$@"\n', encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="POSIX bash launcher test")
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


@pytest.mark.skipif(os.name != "nt", reason="Windows batch launcher test")
def test_windows_advisor_bat_prefers_native_venv_and_explicit_python(tmp_path):
    shutil.copy(ADVISOR_BAT, tmp_path / "advisor.bat")
    # Minimal stub package so real sys.executable proves argument passing without loading weights.
    pkg = tmp_path / "ddz" / "cli"
    pkg.mkdir(parents=True)
    (tmp_path / "ddz" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "advisor.py").write_text(
        "import sys; print('STUB_ADVISOR', *sys.argv[1:])\n", encoding="utf-8"
    )
    venv_scripts = tmp_path / ".venv" / "Scripts"
    venv_scripts.mkdir(parents=True)
    # Create a lightweight real Windows venv launcher pointing at sys.executable's home.
    base_dir = Path(sys.base_prefix)
    (tmp_path / ".venv" / "pyvenv.cfg").write_text(
        f"home = {base_dir}\ninclude-system-site-packages = true\n", encoding="utf-8"
    )
    shutil.copy2(sys.executable, venv_scripts / "python.exe")
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in ("DDZ_PYTHON", "DDZ_CHECKPOINT", "DDZ_BACKEND")}
    env["DDZ_NO_PAUSE"] = "1"

    def run(**extra):
        return subprocess.run(
            ["cmd", "/c", "call", str(tmp_path / "advisor.bat"), "--check-model"],
            cwd=str(tmp_path),
            env={**env, **extra},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    auto = run()
    assert auto.returncode == 0
    assert "STUB_ADVISOR --checkpoint recommended --check-model" in auto.stdout

    ok = run(DDZ_PYTHON=sys.executable)
    assert ok.returncode == 0
    assert "STUB_ADVISOR --checkpoint recommended --check-model" in ok.stdout

    missing_py = run(DDZ_PYTHON=str(tmp_path / "missing.exe"))
    assert missing_py.returncode == 1 and "DDZ_PYTHON" in missing_py.stderr

    missing_ckpt = run(DDZ_PYTHON=sys.executable, DDZ_CHECKPOINT=str(tmp_path / "none.pt"))
    assert missing_ckpt.returncode == 1 and "DDZ_CHECKPOINT" in missing_ckpt.stderr
