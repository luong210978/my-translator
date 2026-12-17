#!/usr/bin/env python3
"""
Windows sidecar for offline translation.

Reuses the segmentation and stdin/stdout protocol of local_pipeline.py, but runs Nemotron
with ONNX Runtime GenAI on the CPU and Hy-MT3 with llama.cpp on the GPU when there is one.
"""

import ctypes
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
import urllib.request
from collections import deque
from ctypes import wintypes

import numpy as np

from local_models import translation_prompt
from local_pipeline import LocalPipeline, emit, log, main
from setup_windows import ASR_DIR, NO_WINDOW, TRANSLATOR, llama_server

ENGINE_DIR = os.path.dirname(sys.prefix)  # the venv lives in <engine>/venv
# More threads are slower on hybrid CPUs, and translation needs the remaining cores.
ASR_THREADS = 3

# Prompt IDs from the model's prompt dictionary.
ASR_LANG_IDS = {
    "en-US": 0, "es-ES": 2, "zh-CN": 4, "hi-IN": 6, "ar-AR": 7, "fr-FR": 8, "de-DE": 9,
    "ja-JP": 10, "ru-RU": 11, "pt-BR": 12, "ko-KR": 14, "it-IT": 15, "nl-NL": 16, "pl-PL": 17,
    "tr-TR": 18, "uk-UA": 19, "ro-RO": 20, "cs-CZ": 22, "hu-HU": 23, "sv-SE": 24, "da-DK": 25,
    "fi-FI": 26, "sk-SK": 28, "hr-HR": 29, "bg-BG": 30, "vi-VN": 33, "et-EE": 60, "auto": 101,
    "nb-NO": 103,
}
LANGUAGE_TAG = re.compile(r"\s*<[a-z]{2,3}-[A-Z]{2}>\s*")


class JobLimits(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION. Only `flags` is used."""
    _fields_ = [
        ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wintypes.DWORD),
        ("min_set", ctypes.c_size_t), ("max_set", ctypes.c_size_t), ("active", wintypes.DWORD),
        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD),
        ("io_counters", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4),
    ]


def kill_with_parent(process):
    """Tie a child to this process, which the app may terminate without cleanup."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    limits = JobLimits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (
        job
        and kernel32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
        and kernel32.AssignProcessToJobObject(job, int(process._handle))
    ):
        process.kill()
        raise ctypes.WinError(ctypes.get_last_error())
    return job  # Windows closes the handle, and kills the child, when this process ends.


class Translator:
    """Hy-MT3 behind a private llama-server."""

    def __init__(self):
        try:
            self._start([])
        except RuntimeError as error:
            log(f"{error}; retrying without the GPU")
            self._start(["--device", "none"])

    def _start(self, extra):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.key = secrets.token_hex(16)
        self.process = subprocess.Popen(
            [llama_server(ENGINE_DIR), "-m", os.path.join(ENGINE_DIR, *TRANSLATOR[0].split("/")),
             "-ngl", "99", "-t", "4", "-c", "2048", "-np", "1", "--host", "127.0.0.1",
             "--port", str(port), *extra],
            env={**os.environ, "LLAMA_API_KEY": self.key},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        )
        self.job = kill_with_parent(self.process)
        try:
            deadline = time.monotonic() + 120
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError(f"llama-server exited with code {self.process.returncode}")
                try:
                    urllib.request.urlopen(self.url + "/health", timeout=2).close()
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError("llama-server did not become ready") from None
                    time.sleep(0.2)
            for _ in self.generate_chunks(translation_prompt("テスト", "vi")):
                pass
        except (OSError, RuntimeError) as error:
            self.process.kill()
            raise RuntimeError(f"Translator failed to start: {error}") from error

    def generate_chunks(self, prompt, max_tokens=192):
        request = urllib.request.Request(
            self.url + "/v1/chat/completions",
            json.dumps({
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": 0, "repeat_penalty": 1.05, "stream": True,
            }).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    return
                chunk = json.loads(payload)
                if "error" in chunk:
                    raise RuntimeError(str(chunk["error"]))
                for choice in chunk.get("choices", []):
                    if text := choice.get("delta", {}).get("content"):
                        yield text
            raise RuntimeError("Translator stream ended before completion")


class AsrSession:
    """One utterance, with the session interface of mlx-audio used by LocalPipeline."""

    def __init__(self, og, model, chunk_samples, lang_id):
        self.chunk_samples = chunk_samples
        self.processor = og.StreamingProcessor(model)
        self.processor.set_option("use_vad", "false")
        self.generator = og.Generator(model, og.GeneratorParams(model))
        self.generator.set_runtime_option("lang_id", str(lang_id))
        self.decoder = og.ASRPostProcessor(self.generator)
        self.audio = np.empty(0, dtype=np.float32)
        self.text = ""
        self.closed = False

    @property
    def done(self):
        return self.closed and not self.text

    def _decode(self, inputs):
        if inputs is None:
            return
        self.generator.set_inputs(inputs)
        while not self.generator.is_done():
            self.generator.generate_next_token()
            self.decoder.process_next()
            for result in self.decoder.get_next_results():
                self.text += result.text

    def feed(self, samples):
        self.audio = np.concatenate((self.audio, samples))
        while self.audio.size >= self.chunk_samples:
            chunk, self.audio = np.split(self.audio, [self.chunk_samples])
            self._decode(self.processor.process(chunk))

    def step(self, max_decode_tokens=None):
        text = LANGUAGE_TAG.sub(" ", self.text)
        # Keep a tag that is still arriving for the next step.
        start = -1 if self.closed else text.rfind("<")
        text, self.text = (text[:start], text[start:]) if start >= 0 else (text, "")
        return [text] if text else []

    def close(self):
        if self.audio.size:
            self._decode(self.processor.process(self.audio))
        self._decode(self.processor.flush())
        self.closed = True


class AsrModel:
    def __init__(self, path):
        import onnxruntime_genai as og

        self.og = og
        with open(os.path.join(path, "genai_config.json"), encoding="utf-8") as file:
            self.chunk_samples = json.load(file)["model"]["chunk_samples"]
        options = {"session_options": {
            "intra_op_num_threads": ASR_THREADS, "session.intra_op.allow_spinning": "0",
        }}
        config = og.Config(path)
        config.overlay(json.dumps({"model": {"encoder": options, "decoder": options, "joiner": options}}))
        self.model = og.Model(config)

    def create_streaming_session(self, language, transcription_delay_ms):
        return AsrSession(self.og, self.model, self.chunk_samples, ASR_LANG_IDS[language])


class WindowsPipeline(LocalPipeline):
    def __init__(self, source_lang="ja", target_lang="vi"):
        super().__init__(source_lang, target_lang)
        self.levels = deque(maxlen=100)  # ten seconds of 100 ms blocks

    def _load_models(self):
        emit({"type": "status", "message": "Loading Nemotron Streaming 0.6B..."})
        self.asr_model = AsrModel(os.path.join(ENGINE_DIR, *ASR_DIR.split("/")))
        emit({"type": "status", "message": "Loading Hy-MT3 1.8B..."})
        self.translator = Translator()
        self._load_speakers(ENGINE_DIR)
        emit({"type": "ready"})

    def _is_speech(self, samples):
        # Find pauses above steady room noise too.
        level = np.sqrt(np.mean(samples ** 2))
        if level > 0:
            self.levels.append(level)
        return level >= min(max(100, 3 * min(self.levels, default=0)), 1000)

    def _pause_seconds(self, utterance_seconds):
        # The ONNX model drops words in long utterances, so cut fast speech at short pauses.
        return 0.7 if utterance_seconds < 4 else 0.2

    def _pcm_chunks(self, size):
        # WASAPI loopback sends nothing while the PC is silent. Fill the gap so that the
        # last sentence is still finished.
        timeout = 0.4
        while True:
            with self.audio_ready:
                arrived = self.audio_ready.wait_for(
                    lambda: self.eof or len(self.audio_buffer) >= size, timeout,
                )
                available = min(size, len(self.audio_buffer)) // 2 * 2
                if self.eof and not available:
                    return
                chunk = bytes(self.audio_buffer[:available])
                del self.audio_buffer[:available]
            timeout = 0.4 if arrived else 0.1
            yield chunk if arrived else chunk.ljust(size, b"\0")

    def _generate_chunks(self, prompt, max_tokens=192):
        yield from self.translator.generate_chunks(prompt, max_tokens=max_tokens)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main(WindowsPipeline)
