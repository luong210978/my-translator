#!/usr/bin/env python3
"""
MLX Setup Script — Auto-install dependencies for local translation pipeline.

Creates a Python venv, installs required packages, and pre-downloads models.
Reports progress via JSON lines to stdout for the Tauri frontend.

Usage:
    python3 setup_mlx.py [--check] [--env-dir DIR]

    --check     Only check if setup is complete (exit 0=ready, 1=not ready)
    --env-dir   Custom venv directory (default: ~/Library/Application Support/My Translator/mlx-env)
"""

import json
import os
import subprocess
import sys
import argparse
import shutil
import fcntl
import hashlib
from pathlib import Path

from local_models import ASR_MODEL, SPEAKER_MODEL, SPEAKER_PACKAGE, TRANSLATION_MODEL

SETUP_VERSION = 6


def emit(data):
    """Print JSON line to stdout for Tauri to read."""
    print(json.dumps(data, ensure_ascii=False), flush=True)


def get_default_env_dir():
    """Get default venv directory."""
    app_support = os.path.expanduser("~/Library/Application Support/My Translator")
    return os.path.join(app_support, "mlx-env")


def get_marker_path(env_dir):
    """Path to the setup-complete marker file."""
    return os.path.join(env_dir, ".setup_complete")


def is_setup_complete(env_dir):
    """Check if MLX setup is already done."""
    marker = get_marker_path(env_dir)
    if not os.path.exists(marker):
        return False
    # Check venv python exists
    venv_python = os.path.join(env_dir, "bin", "python3")
    if not os.path.exists(venv_python):
        return False
    # Check marker version
    try:
        with open(marker) as f:
            data = json.load(f)
            return (
                data.get("version") == SETUP_VERSION
                and TRANSLATION_MODEL[0] in data.get("models", [])
                and (Path(env_dir) / SPEAKER_MODEL[0]).stat().st_size == SPEAKER_MODEL[2]
            )
    except Exception:
        return False


def check_system_python(candidates=None):
    """Find a native Apple Silicon Python 3.11+."""
    candidates = candidates or [
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
        os.path.expanduser("~/.local/bin/python3"),  # uv
        shutil.which("python3"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            try:
                result = subprocess.run(
                    [path, "-c", "import platform; print(platform.machine(), platform.python_version())"],
                    capture_output=True, text=True, timeout=5, check=True,
                )
                machine, version = result.stdout.strip().split()
                major, minor = map(int, version.split(".")[:2])
                if machine == "arm64" and (major, minor) >= (3, 11):
                    return path, version
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
    return None, None


def create_venv(python_path, env_dir):
    """Create a Python virtual environment."""
    emit({"type": "progress", "step": "venv", "message": "Creating Python environment..."})

    os.makedirs(env_dir, exist_ok=True)

    result = subprocess.run(
        [python_path, "-m", "venv", env_dir, "--clear"],
        capture_output=True, text=True, timeout=60
    )
    if result.returncode != 0:
        raise RuntimeError(f"Failed to create venv: {result.stderr}")

    emit({"type": "progress", "step": "venv", "message": "Python environment created ✓", "done": True})


def install_packages(env_dir):
    """Install required Python packages."""
    venv_python = os.path.join(env_dir, "bin", "python3")
    emit({"type": "progress", "step": "packages", "message": "Installing local model runtimes..."})
    result = subprocess.run(
        [venv_python, "-m", "pip", "install", "mlx-audio==0.6.12", "mlx-lm==0.32.2", SPEAKER_PACKAGE],
        capture_output=True, text=True, timeout=600,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Failed to install MLX packages: {result.stderr[-1200:]}")
    emit({"type": "progress", "step": "packages", "message": "Local model runtimes installed",
          "progress": 100, "done": True})


def download_models(env_dir):
    """Pre-download ML models using the venv Python."""
    venv_python = os.path.join(env_dir, "bin", "python3")

    models = [
        (ASR_MODEL, "Nemotron Streaming 0.6B"),
        (TRANSLATION_MODEL, "Hy-MT3 1.8B"),
    ]

    script = (
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(sys.argv[1], revision=sys.argv[2])"
    )
    for index, ((model_id, revision), name) in enumerate(models):
        emit({
            "type": "progress",
            "step": "models",
            "message": f"Preparing {name} ({index + 1}/3)...",
            "progress": index / 3 * 100,
        })
        result = subprocess.run(
            [venv_python, "-c", script, model_id, revision],
            capture_output=True, text=True, timeout=1800,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to download {model_id}: {result.stderr[-1200:]}")

    emit({"type": "progress", "step": "models", "message": "Downloading speaker model (3/3)...",
          "progress": 67})
    download_speaker_model(env_dir)

    emit({
        "type": "progress",
        "step": "models",
        "message": "All models downloaded ✓",
        "progress": 100,
        "done": True,
    })


def download_speaker_model(env_dir):
    relative, url, size, sha256 = SPEAKER_MODEL
    target = Path(env_dir) / relative
    if target.is_file() and target.stat().st_size == size:
        with target.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == sha256:
                return
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".part")
    try:
        result = subprocess.run(
            ["/usr/bin/curl", "--fail", "--location", "--silent", "--show-error",
             "--connect-timeout", "15", "--max-time", "180", "--retry", "2",
             "--output", str(pending), url],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to download the speaker model: {result.stderr.strip()}")
        with pending.open("rb") as file:
            if pending.stat().st_size != size or hashlib.file_digest(file, "sha256").hexdigest() != sha256:
                raise RuntimeError("Speaker model checksum mismatch. Run setup again.")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def write_marker(env_dir):
    """Write setup-complete marker file."""
    marker = get_marker_path(env_dir)
    pending = marker + ".tmp"
    with open(pending, "w") as f:
        json.dump({
            "version": SETUP_VERSION,
            "python": os.path.join(env_dir, "bin", "python3"),
            "models": [ASR_MODEL[0], TRANSLATION_MODEL[0]],
        }, f, indent=2)
    os.replace(pending, marker)


def setup(env_dir):
    """Serialize upgrades without placing the lock inside the rebuilt venv."""
    os.makedirs(os.path.dirname(os.path.abspath(env_dir)), exist_ok=True)
    with open(env_dir + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if is_setup_complete(env_dir):
            return
        python_path, python_version = check_system_python()
        if not python_path:
            raise RuntimeError(
                "Apple Silicon Python 3.11+ is required. Install it via Homebrew: brew install python"
            )
        emit({"type": "progress", "step": "check",
              "message": f"Found Python {python_version} at {python_path}"})
        venv_python = os.path.join(env_dir, "bin", "python3")
        if check_system_python([venv_python])[0]:
            emit({"type": "progress", "step": "venv", "message": "Reusing MLX environment", "done": True})
        else:
            create_venv(python_path, env_dir)
        install_packages(env_dir)
        download_models(env_dir)
        write_marker(env_dir)


def main():
    parser = argparse.ArgumentParser(description="MLX Setup")
    parser.add_argument("--check", action="store_true", help="Check if setup is complete")
    parser.add_argument("--env-dir", default=None, help="Custom venv directory")
    args = parser.parse_args()

    env_dir = os.path.abspath(args.env_dir or get_default_env_dir())

    if args.check:
        if is_setup_complete(env_dir):
            emit({"type": "check", "ready": True, "env_dir": env_dir,
                  "python": os.path.join(env_dir, "bin", "python3")})
            sys.exit(0)
        else:
            emit({"type": "check", "ready": False, "env_dir": env_dir})
            sys.exit(1)

    # Full setup
    emit({"type": "start", "message": "Starting MLX setup...", "env_dir": env_dir})

    try:
        setup(env_dir)

        emit({
            "type": "complete",
            "message": "MLX setup complete! Ready to translate.",
            "python": os.path.join(env_dir, "bin", "python3"),
            "env_dir": env_dir,
        })

    except Exception as e:
        emit({"type": "error", "message": str(e)})
        sys.exit(1)


if __name__ == "__main__":
    main()
