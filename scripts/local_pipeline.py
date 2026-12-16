#!/usr/bin/env python3
"""
Local translation pipeline sidecar for My Translator.
Receives PCM audio via stdin, streams transcription with Nemotron, and translates with Hy-MT3.
Outputs JSON results via stdout.

Protocol:
  stdin  → raw PCM s16le 16kHz mono bytes (continuous stream)
  stdout → JSON lines: partial text, finalized source, and translation by segment ID
  stderr → log messages

Usage:
  python3 local_pipeline.py --source-lang ja --target-lang vi
"""

import sys
import os
import json
import time
import wave
import threading
import re
from queue import SimpleQueue
import numpy as np

from local_models import (
    ASR_MODEL, LANGUAGE_NAMES, TRANSLATION_MODEL, translation_prompt,
)

# Suppress warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def log(msg):
    """Log to stderr so it doesn't interfere with stdout protocol."""
    print(f"[pipeline] {msg}", file=sys.stderr, flush=True)


def emit(data):
    """Send JSON to stdout."""
    print(json.dumps(data, ensure_ascii=False), flush=True)


STREAMING_LOCALES = dict(
    (locale.split("-")[0], locale)
    for locale in (
        "ar-AR bg-BG cs-CZ da-DK de-DE en-US es-ES et-EE fi-FI fr-FR hi-IN hr-HR "
        "hu-HU it-IT ja-JP ko-KR nl-NL nb-NO pl-PL pt-BR ro-RO ru-RU "
        "sk-SK sv-SE tr-TR uk-UA vi-VN zh-CN"
    ).split()
)
# Treat a run of sentence terminators as one boundary.
SENTENCE_END = re.compile(r"[。！？!?]+[」』）”’]*|\.(?=\s)")
JAPANESE_CLAUSE_END = re.compile(r"、|(?<!\d)[,，]")
MIN_JAPANESE_CLAUSE_CHARS = 12


class LocalPipeline:
    def __init__(self, source_lang="ja", target_lang="vi"):
        if target_lang not in LANGUAGE_NAMES:
            raise ValueError(f"Offline mode does not support this target language: {target_lang}")
        if source_lang == "auto":
            self.source_lang, self.streaming_locale = None, "auto"
        else:
            self.source_lang = "nb" if source_lang == "no" else source_lang
            self.streaming_locale = STREAMING_LOCALES.get(self.source_lang)
            if self.streaming_locale is None:
                raise ValueError(f"Offline mode does not support this source language: {source_lang}")
        self.target_lang = target_lang
        self.translation_queue = SimpleQueue()
        self.segment_id = 0
        self.partial = ""
        self.sample_rate = 16000
        self.bytes_per_sample = 2  # s16le

        self.audio_buffer = bytearray()
        self.audio_ready = threading.Condition()
        self.eof = False

    def _load_models(self):
        from huggingface_hub import snapshot_download
        from mlx_audio.stt import load as load_asr
        from mlx_lm import load

        emit({"type": "status", "message": "Loading Nemotron Streaming 0.6B..."})
        self.asr_model = load_asr(snapshot_download(
            ASR_MODEL[0], revision=ASR_MODEL[1], local_files_only=True,
        ))

        emit({"type": "status", "message": "Loading Hy-MT3 1.8B..."})
        self.llm_model, self.llm_tokenizer = load(snapshot_download(
            TRANSLATION_MODEL[0], revision=TRANSLATION_MODEL[1], local_files_only=True,
        ))

        emit({"type": "status", "message": "Warming up local translator..."})
        self._generate(translation_prompt("テスト", self.target_lang))
        emit({"type": "ready"})

    def _generate(self, prompt):
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_logits_processors

        tokens = self.llm_tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        return generate(
            self.llm_model, self.llm_tokenizer, prompt=tokens, max_tokens=192,
            logits_processors=make_logits_processors(repetition_penalty=1.05),
        )

    def _translate(self, text, source_lang):
        if source_lang == self.target_lang:
            return text
        return " ".join(self._generate(translation_prompt(text, self.target_lang)).split())

    def _commit(self, text, language):
        text = text.strip()
        if not text:
            return
        self.segment_id += 1
        emit({"type": "source", "id": self.segment_id, "text": text, "language": language})
        self.translation_queue.put((self.segment_id, text, language))

    def _translate_pending(self):
        while (pending := self.translation_queue.get()) is not None:
            segment_id, text, language = pending
            start = time.monotonic()
            try:
                translation = self._translate(text, language)
            except Exception as error:
                log(f"Translation failed: {error}")
                translation = ""
            log(f"Translation {segment_id} took {time.monotonic() - start:.2f}s")
            emit({"type": "result", "id": segment_id, "translated": translation})

    def _append_deltas(self, deltas):
        if not deltas:
            return
        self.partial += "".join(deltas)
        while self.partial:
            boundary = SENTENCE_END.search(self.partial)
            if not boundary and self.source_lang == "ja":
                boundary = next(
                    (
                        comma for comma in JAPANESE_CLAUSE_END.finditer(self.partial)
                        if sum(char.isalnum() for char in self.partial[:comma.start()])
                        >= MIN_JAPANESE_CLAUSE_CHARS
                    ),
                    None,
                )
            if not boundary and len(self.partial) < 120:
                break
            if boundary:
                end = boundary.end()
            elif self.source_lang in {"ja", "zh"}:
                end = 120
            else:
                end = self.partial.rfind(" ", 0, 120)
                if end <= 0:
                    break
            self._commit(self.partial[:end], self.source_lang)
            self.partial = self.partial[end:]
        emit({"type": "partial", "text": self.partial.strip(), "language": self.source_lang})

    def _finish_utterance(self, session):
        session.close()
        while not session.done:
            self._append_deltas(session.step(max_decode_tokens=32))
        self._commit(self.partial, self.source_lang)
        self.partial = ""
        emit({"type": "partial", "text": "", "language": self.source_lang})

    def _is_speech(self, samples):
        return np.sqrt(np.mean(samples ** 2)) >= 100

    def _pause_seconds(self, utterance_seconds):
        """Silence that ends an utterance of this length."""
        return 0.7

    def _run_streaming(self, pcm_chunks):
        session = None
        silence = 0
        fed = 0
        for pcm in pcm_chunks:
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
            if self._is_speech(samples):
                silence = 0
                if session is None:
                    session = self.asr_model.create_streaming_session(
                        language=self.streaming_locale, transcription_delay_ms=560,
                    )
                    fed = 0
            elif session is None:
                continue
            else:
                silence += samples.size

            fed += samples.size
            session.feed(samples / 32768.0)
            self._append_deltas(session.step(max_decode_tokens=32))
            if silence >= self.sample_rate * self._pause_seconds(fed / self.sample_rate):
                self._finish_utterance(session)
                session = None

        if session is not None:
            self._finish_utterance(session)

    def stdin_reader(self):
        """Read native PCM without blocking the desktop while models load."""
        try:
            while data := sys.stdin.buffer.read1(4096):
                with self.audio_ready:
                    self.audio_buffer.extend(data)
                    self.audio_ready.notify()
        finally:
            with self.audio_ready:
                self.eof = True
                self.audio_ready.notify()

    def _pcm_chunks(self, size):
        while True:
            with self.audio_ready:
                self.audio_ready.wait_for(lambda: self.eof or len(self.audio_buffer) >= size)
                available = min(size, len(self.audio_buffer)) // 2 * 2
                if not available:
                    return
                chunk = bytes(self.audio_buffer[:available])
                del self.audio_buffer[:available]
            yield chunk

    def _run_with_translator(self, transcribe):
        self._load_models()
        worker = threading.Thread(target=self._translate_pending, daemon=True)
        worker.start()
        try:
            transcribe()
        finally:
            self.translation_queue.put(None)
            worker.join()
        emit({"type": "done"})

    def run(self):
        threading.Thread(target=self.stdin_reader, daemon=True).start()
        self._run_with_translator(lambda: self._run_streaming(self._pcm_chunks(3200)))

    def test_file(self, path):
        with wave.open(path, "r") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
                1, self.bytes_per_sample, self.sample_rate,
            ):
                raise ValueError("Test audio must be a 16 kHz mono 16-bit PCM WAV")
            pcm = audio.readframes(audio.getnframes())
        chunks = (pcm[index:index + 3200] for index in range(0, len(pcm), 3200))
        self._run_with_translator(lambda: self._run_streaming(chunks))


def main(pipeline_class=LocalPipeline):
    import argparse

    parser = argparse.ArgumentParser(description="Local translation pipeline")
    parser.add_argument("--source-lang", default="ja", help="Source language code, or auto")
    parser.add_argument("--target-lang", default="vi", help="Target language code")
    parser.add_argument("--test", action="store_true", help="Translate one complete WAV file")
    parser.add_argument("--test-file", default="/tmp/test_japanese.wav", help="Test audio file")
    args = parser.parse_args()

    try:
        pipeline = pipeline_class(
            source_lang=args.source_lang,
            target_lang=args.target_lang,
        )
        if args.test:
            pipeline.test_file(args.test_file)
        else:
            pipeline.run()
    except Exception as error:
        emit({"type": "error", "message": str(error)})
        raise


if __name__ == "__main__":
    main()
