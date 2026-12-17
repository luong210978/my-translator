#!/usr/bin/env python3
"""
Windows setup for the offline translation engine.

Creates a Python venv, installs ONNX Runtime GenAI, and downloads llama.cpp plus the
speech and translation models. Every download is pinned and checked by SHA-256.
Reports progress with the same JSON lines as setup_mlx.py.

Usage:
    python setup_windows.py --env-dir DIR [--check]
"""

import argparse
import hashlib
import json
import msvcrt
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

from local_models import SPEAKER_MODEL, SPEAKER_PACKAGE

SETUP_VERSION = 2
NO_WINDOW = subprocess.CREATE_NO_WINDOW
PACKAGES = ["onnxruntime-genai==0.20.0", "onnxruntime==1.32.0", "numpy>=2.4,<3", SPEAKER_PACKAGE]

_ASR = (
    "https://huggingface.co/onnx-community/nemotron-3.5-asr-streaming-0.6b-onnx-int4/resolve/"
    "8364d9e2dd9da23789b480bdbba9e423717e42ee/"
)
# (path inside the engine folder, URL, size in bytes, SHA-256)
LLAMA = (
    "llama.zip",
    "https://github.com/ggml-org/llama.cpp/releases/download/b13364/llama-b13364-bin-win-vulkan-x64.zip",
    30695494, "c4fcba215dbe23009d10d10db5622606cf757021ba3448855db5880b5f230c3c",
)
TRANSLATOR = (
    "models/hy-mt3/Hy-MT3-1.8B-Q4_K_M.gguf",
    "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/"
    "02969629feae5b30a9c084179517a5de188f8862/Hy-MT3-1.8B-Q4_K_M.gguf",
    1348432160, "bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942",
)
ASR_DIR = "models/nemotron"
ASR_FILES = [
    (f"{ASR_DIR}/{name}", _ASR + name, size, sha256)
    for name, size, sha256 in (
        ("audio_processor_config.json", 413, "ab28d41eb87ce3922006edeb9c3fad4d5ce451f9a56a12d84f470f02a5ec157b"),
        ("decoder.onnx", 4696, "6a9f608dcbab71ebd81ffa4c198e82a5b6bb10f1c1830a94c752c5f543454df3"),
        ("decoder.onnx.data", 59785216, "e5fd55cbeeb268f9d383e2ee72735b9fbbb13aea4bc7cd38cb73b8e16f1366c7"),
        ("encoder.onnx", 2677548, "0b05217594ec0bda442e43a90a298ac2471a3bdcea9b169de34214e61a730e17"),
        ("encoder.onnx.data", 690089984, "2f27295855aeb99ab1f8cd2254418d9ad7a087ea8dbe85f5596b4d887ea7d630"),
        ("genai_config.json", 1892, "39568fbeebbe848696a1e2a01c7f33df000f72c29f2285509fd12442bda9571e"),
        ("joint.onnx", 2136, "e2c7d2fa40a243bf82eaca36c15698c52129de9361d2875d7f223f67fcd9482d"),
        ("joint.onnx.data", 37830656, "2e0fb1c060f3777a1a76e78d5589dd54f01505a06dffbd2588e315508b402c12"),
        ("model_config.json", 365, "f41f943eeb1310a89dd58cf3e11e654a8ae1a788fceeb6cd1eacce3a6d081965"),
        ("silero_vad.onnx", 2243022, "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808"),
        ("tokenizer.json", 642525, "24e1e8335c8396884a86f06880271376ae46a29381cfc35c82c6295d407acec7"),
        ("tokenizer_config.json", 183, "ea4b35353f468fea11f436f837d9621a29b4ba9d1c73c1ed0aa5743f5a53919e"),
        ("vocab.txt", 64024, "ca88922ac5a92c911b79985b69634d7a4c2ef604d61b71bbe2982210dd77cd43"),
    )
]
DOWNLOADS = [LLAMA, *ASR_FILES, TRANSLATOR, SPEAKER_MODEL]


def emit(data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def progress(step, message, **extra):
    emit({"type": "progress", "step": step, "message": message, **extra})


def venv_python(env_dir):
    return os.path.join(env_dir, "venv", "Scripts", "python.exe")


def llama_server(env_dir):
    return os.path.join(env_dir, "llama", "llama-server.exe")


def marker_path(env_dir):
    return os.path.join(env_dir, ".setup_complete")


def is_setup_complete(env_dir):
    try:
        with open(marker_path(env_dir), encoding="utf-8") as file:
            if json.load(file).get("version") != SETUP_VERSION:
                return False
        installed = [venv_python(env_dir), llama_server(env_dir)]
        models = [*ASR_FILES, TRANSLATOR, SPEAKER_MODEL]
        return all(os.path.isfile(path) for path in installed) and all(
            os.path.getsize(os.path.join(env_dir, path)) == size for path, _, size, _ in models
        )
    except (OSError, ValueError):
        return False


def run(command, error):
    result = subprocess.run(
        command, capture_output=True, text=True, errors="replace", creationflags=NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{error}: {(result.stderr or result.stdout)[-1200:]}")


def install_python(env_dir):
    python = venv_python(env_dir)
    progress("venv", "Creating Python environment...")
    run([sys.executable, "-m", "venv", "--clear", os.path.join(env_dir, "venv")],
        "Failed to create the Python environment")
    progress("venv", "Python environment created ✓", done=True)

    progress("packages", "Installing ONNX Runtime GenAI...")
    run([python, "-m", "pip", "install", "--disable-pip-version-check", "--only-binary", ":all:", *PACKAGES],
        "Failed to install Python packages")
    progress("packages", "Python packages installed ✓", progress=100, done=True)


def file_sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url, path, size, sha256, report):
    """Download to a .part file, resuming after a dropped connection."""
    if os.path.isfile(path) and os.path.getsize(path) == size and file_sha256(path) == sha256:
        report(size)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    failures = 0
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.remove(part)
            have = 0
        if have == size:
            break
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "my-translator"})
            if have:
                request.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(request, timeout=60) as response:
                resumed = have and response.status == 206
                have = have if resumed else 0
                with open(part, "ab" if resumed else "wb") as file:
                    while block := response.read(1 << 20):
                        file.write(block)
                        have += len(block)
                        failures = 0
                        report(have)
            if have < size:
                raise OSError("connection closed early")
        except OSError as error:
            failures += 1
            if failures >= 5:
                raise RuntimeError(f"Failed to download {os.path.basename(path)}: {error}") from error
            time.sleep(2 * failures)
    if file_sha256(part) != sha256:
        os.remove(part)
        raise RuntimeError(f"Checksum mismatch for {os.path.basename(path)}. Run setup again.")
    os.replace(part, path)


def download_all(env_dir):
    total = sum(size for _, _, size, _ in DOWNLOADS)
    finished = 0
    last = 0.0

    def report(current):
        nonlocal last
        if time.monotonic() - last < 0.5:
            return
        last = time.monotonic()
        done = finished + current
        progress("models", f"Downloading models: {done / 1e9:.2f} / {total / 1e9:.2f} GB",
                 progress=done / total * 100)

    for path, url, size, sha256 in DOWNLOADS:
        download(url, os.path.join(env_dir, *path.split("/")), size, sha256, report)
        finished += size

    target = os.path.join(env_dir, "llama")
    shutil.rmtree(target, ignore_errors=True)
    with zipfile.ZipFile(os.path.join(env_dir, LLAMA[0])) as archive:
        archive.extractall(target)
    if not os.path.isfile(llama_server(env_dir)):
        raise RuntimeError("llama-server.exe is missing from the llama.cpp archive")
    progress("models", "All models downloaded ✓", progress=100, done=True)


def setup(env_dir):
    if platform.machine().upper() != "AMD64" or sys.version_info < (3, 11):
        raise RuntimeError("64-bit (x64) Python 3.11+ is required: winget install Python.Python.3.12")
    os.makedirs(env_dir, exist_ok=True)
    with open(os.path.join(env_dir, "setup.lock"), "a+b") as lock:
        # LK_LOCK gives up after ten seconds, so retry until the other setup finishes.
        while True:
            try:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                break
            except OSError:
                continue
        if is_setup_complete(env_dir):
            return
        progress("check", f"Found Python {platform.python_version()}", done=True)
        install_python(env_dir)
        download_all(env_dir)
        pending = marker_path(env_dir) + ".tmp"
        with open(pending, "w", encoding="utf-8") as file:
            json.dump({"version": SETUP_VERSION}, file)
        os.replace(pending, marker_path(env_dir))
        os.remove(os.path.join(env_dir, LLAMA[0]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Windows offline engine setup")
    parser.add_argument("--env-dir", required=True, help="Engine folder")
    parser.add_argument("--check", action="store_true", help="Only report whether setup is complete")
    args = parser.parse_args()
    env_dir = os.path.abspath(args.env_dir)

    if args.check:
        emit({"type": "check", "ready": is_setup_complete(env_dir), "env_dir": env_dir})
        return
    try:
        setup(env_dir)
        emit({"type": "complete", "message": "Offline models are ready.", "env_dir": env_dir})
    except Exception as error:
        emit({"type": "error", "message": str(error)})
        sys.exit(1)


if __name__ == "__main__":
    main()
