"""What can be checked about Windows and about a wrong Python without having either."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from attention_drift_detector.alerts import notifier
from scripts import bootstrap

ROOT = Path(__file__).resolve().parents[1]


def test_a_windows_code_page_does_not_crash_the_program(tmp_path):
    # Piped output on Windows uses such a code page, which has no arrow for "report saved".
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "ATTENTION_DATA_DIR": str(tmp_path)}
    command = [sys.executable, "-m", "attention_drift_detector.cli.main", "realtime", "--dummy", "--max-seconds", "1"]

    done = subprocess.run([*command, "--no-preview", "--no-open"], env=env, capture_output=True, timeout=60)

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert b"report saved ?" in done.stdout


def test_without_a_pop_up_the_reminder_is_printed_once(monkeypatch, capsys):
    monkeypatch.setattr(notifier, "_SYSTEM", "Windows")

    notifier.send_notification("Title", "Look up")

    out = capsys.readouterr().out
    assert out.count("Look up") == 1
    assert "\a" in out


@pytest.mark.parametrize(
    ("version", "fits"), [((3, 10, 14), False), ((3, 11, 0), True), ((3, 12, 7), True), ((3, 13, 0), False)]
)
def test_only_python_3_11_and_3_12_are_supported(version, fits):
    assert bootstrap.supported(version) is fits


def test_an_existing_folder_with_a_wrong_python_is_explained_and_left_alone(tmp_path, monkeypatch):
    python = tmp_path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\necho 3 10\n")
    python.chmod(0o755)
    monkeypatch.setattr(bootstrap, "VENV_DIR", tmp_path / ".venv")
    monkeypatch.setattr(bootstrap, "_venv_python", lambda: python)
    monkeypatch.setattr(bootstrap, "_run", lambda command: pytest.fail(f"ran {command}"))
    monkeypatch.setattr(sys, "argv", ["bootstrap.py"])

    with pytest.raises(SystemExit) as stop:
        bootstrap.main()

    assert "mv .venv .venv-old" in str(stop.value.code)
    assert python.exists()


def test_the_setup_for_development_installs_all_that_the_tests_need(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(bootstrap, "VENV_DIR", tmp_path)
    monkeypatch.setattr(bootstrap, "_venv_fits", lambda: True)
    monkeypatch.setattr(bootstrap, "_run", commands.append)
    monkeypatch.setattr(sys, "argv", ["bootstrap.py", "--dev"])

    bootstrap.main()

    assert commands[-1][-1].endswith("[dev,ml]")  # four tests train a small model, which needs the ml part


@pytest.fixture()
def fresh_copy(tmp_path):
    """demo.sh in a folder without .venv. Call with the pretend Pythons: {name: version}."""

    def run(pythons: dict[str, tuple[int, int, int]]) -> subprocess.CompletedProcess:
        programs = tmp_path / "bin"
        programs.mkdir()
        for tool in ("bash", "dirname", "mkdir", "cat"):
            (programs / tool).symlink_to(shutil.which(tool))
        for name, version in pythons.items():
            fake = programs / name
            # "-c" is the question which version it is; anything else is the setup, which stops here
            answer = f'exec "{sys.executable}" -c "import sys; sys.version_info = {version}; $2"'
            fake.write_text(f'#!/bin/bash\n[ "$1" = -c ] && {answer}\necho "{name} runs $1"; exit 7\n')
            fake.chmod(0o755)
        (tmp_path / "scripts").mkdir()
        shutil.copy(ROOT / "scripts" / "demo.sh", tmp_path / "scripts")
        return subprocess.run(
            [str(programs / "bash"), "scripts/demo.sh"],
            cwd=tmp_path, env={"PATH": str(programs)}, capture_output=True, text=True, timeout=60,
        )  # fmt: skip

    return run


@pytest.mark.skipif(os.name == "nt", reason="demo.sh needs bash")
@pytest.mark.parametrize("version", [(3, 10, 14), (3, 13, 0)])
def test_the_demo_says_what_to_install_when_no_python_fits(fresh_copy, tmp_path, version):
    done = fresh_copy({"python3": version, "python3.12": version})

    assert done.returncode == 1
    assert "needs Python 3.11 or 3.12" in done.stderr
    assert not (tmp_path / ".venv").exists()


@pytest.mark.skipif(os.name == "nt", reason="demo.sh needs bash")
@pytest.mark.parametrize(
    ("pythons", "picked"),
    [
        ({"python3": (3, 13, 0), "python3.11": (3, 11, 0)}, "python3.11"),
        ({"python3": (3, 11, 0)}, "python3"),
        ({"python3": (3, 12, 7)}, "python3"),
    ],
)
def test_the_demo_sets_up_with_a_python_that_fits(fresh_copy, pythons, picked):
    done = fresh_copy(pythons)

    assert f"{picked} runs scripts/bootstrap.py" in done.stdout
    assert done.returncode == 7
