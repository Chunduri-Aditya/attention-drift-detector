"""An installed copy has all its parts, and does not write next to its own code."""
import tomllib
from fnmatch import fnmatch
from pathlib import Path

from attention_drift_detector.config.paths import data_root

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "attention_drift_detector"


def test_the_install_takes_every_package_and_every_data_file():
    options = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]

    [wanted] = options["packages"]["find"]["include"]
    for init in PACKAGE.rglob("__init__.py"):
        assert fnmatch(".".join(init.parent.relative_to(ROOT).parts), wanted)
    assert not any(fnmatch(folder, wanted) for folder in ("tests", "samples", "scripts", "docs", "reports", "sessions"))

    listed = {
        file for name, patterns in options["package-data"].items()
        for pattern in patterns for file in (ROOT / name.replace(".", "/")).glob(pattern)
    }  # fmt: skip
    assert listed == {PACKAGE / "tracking" / "face_landmarker.task", PACKAGE / "api" / "static" / "dashboard.html"}


def test_sessions_stay_in_the_project_folder_when_run_from_it(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")

    assert data_root(tmp_path) == tmp_path


def test_an_installed_copy_keeps_sessions_in_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")

    assert data_root(tmp_path / "site-packages") == tmp_path / "home" / ".attention-drift-detector"
