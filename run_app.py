"""One-command LeafSense launcher. Run: python3 run_app.py"""
from __future__ import annotations
import os, sys, subprocess, shutil, time, socket
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / "bin" / "python"

def say(message):
    print(f"\n[LeafSense] {message}", flush=True)

def find_python311():
    candidates = [shutil.which("python3.11"), shutil.which("python3.12"), "/opt/homebrew/bin/python3.11", "/opt/homebrew/bin/python3.12", "/usr/local/bin/python3.11", "/usr/local/bin/python3.12", "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11", "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12"]
    for item in candidates:
        if item and Path(item).exists():
            try:
                v = subprocess.check_output([item, "-c", "import sys;print('%d.%d'%sys.version_info[:2])"], text=True).strip()
                if v in ("3.11", "3.12"): return item
            except Exception: pass
    if sys.version_info[:2] in ((3, 11), (3, 12)): return sys.executable
    return None

def bootstrap():
    if Path(sys.prefix) == VENV or sys.prefix == str(VENV):
        return
    if not PYTHON.exists():
        source = find_python311()
        if not source:
            say("Python 3.11 or 3.12 is required for the supported TensorFlow setup.")
            say("Install Python 3.11 or 3.12 from https://www.python.org/downloads/macos/ and run this command again.")
            raise SystemExit(1)
        say("Creating an isolated Python 3.11 environment...")
        subprocess.run([source, "-m", "venv", str(VENV)], check=True)
    marker = VENV / ".leafsense_deps_installed"
    if not marker.exists():
        say("Installing LeafSense dependencies. First setup can take several minutes...")
        subprocess.run([str(PYTHON), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], check=True)
        subprocess.run([str(PYTHON), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)
        marker.write_text("ok")
    os.execv(str(PYTHON), [str(PYTHON), str(Path(__file__).resolve()), "--inside-venv"])

def main():
    if "--inside-venv" not in sys.argv:
        bootstrap()
    say("Launching the local web application...")
    os.chdir(ROOT)
    from server import start
    start()

if __name__ == "__main__":
    try: main()
    except subprocess.CalledProcessError as e:
        say(f"Setup command failed (exit code {e.returncode}). Check your internet connection and try again.")
        raise SystemExit(e.returncode)
