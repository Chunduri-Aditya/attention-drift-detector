from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = ROOT / ".venv"


def supported(version: tuple[int, ...]) -> bool:
    """The same range as requires-python in pyproject.toml."""
    return (3, 11) <= tuple(version[:2]) <= (3, 12)


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _venv_fits() -> bool:
    ask = [str(_venv_python()), "-c", "import sys; print(*sys.version_info[:2])"]
    try:
        answer = subprocess.run(ask, capture_output=True, text=True).stdout
    except OSError:  # the folder is there, but no Python in it
        return False
    return supported(tuple(int(number) for number in answer.split()))


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        raise SystemExit("\nThat step failed, see above. Setup needs the internet. Run this again to go on.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-platform project bootstrap.")
    parser.add_argument("--dev", action="store_true", help="Also install what the tests and the optional training need.")
    args = parser.parse_args()

    if not supported(sys.version_info):
        raise SystemExit(
            f"This needs Python 3.11 or 3.12, and you started it with {platform.python_version()}. "
            "Install one from python.org, then start this file with it."
        )

    print(f"Detected OS: {platform.system()} {platform.release()}")
    print(f"Using project root: {ROOT}")

    if not VENV_DIR.exists():
        _run([sys.executable, "-m", "venv", str(VENV_DIR)])
    elif not _venv_fits():
        raise SystemExit(
            "The folder .venv was made with a Python that does not fit (3.11 or 3.12 is needed), or is broken.\n"
            "Nothing was changed. Rename the folder, then run this again:\n\n    mv .venv .venv-old\n"
        )

    vpy = _venv_python()
    _run([str(vpy), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    _run([str(vpy), "-m", "pip", "install", "-e", str(ROOT)])
    if args.dev:
        _run([str(vpy), "-m", "pip", "install", "-e", f"{ROOT}[dev,ml]"])

    if os.name == "nt":
        activate = ".venv\\Scripts\\Activate.ps1"
    else:
        activate = "source .venv/bin/activate"

    print("\nBootstrap complete.")
    print("Activate venv:", activate)
    print("Run CLI: attention-drift-detector --help")


if __name__ == "__main__":
    main()

