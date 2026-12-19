"""
Builds the Software Brain desktop app with PyInstaller.

    pip install pyinstaller
    python packaging/build_app.py          # -> dist/SoftwareBrain/ (and .app on macOS)

The release workflow (.github/workflows/release.yml) runs this on Windows, macOS
and Linux and attaches the results to a GitHub Release.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    sep = ";" if sys.platform.startswith("win") else ":"
    argv = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
            "--name", "SoftwareBrain", "--paths", ROOT,
            "--hidden-import", "live_agent",
            "--collect-submodules", "src.agent.streaming",
            "--collect-submodules", "src.agent.security",
            "--collect-submodules", "src.agent.tools",
            "--add-data", f"{os.path.join(ROOT, 'live_agent.py')}{sep}.",
            os.path.join(ROOT, "app.py")]
    icon = os.path.join(ROOT, "assets", "icon.ico" if sys.platform.startswith("win") else "icon.icns")
    if os.path.exists(icon):
        argv[3:3] = ["--icon", icon]
    print(" ".join(argv))
    return subprocess.call(argv, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
