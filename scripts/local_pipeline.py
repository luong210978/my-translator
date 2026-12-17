#!/usr/bin/env python3
"""
Local translation pipeline sidecar for My Translator.
Receives PCM audio via stdin, streams transcription with Nemotron, and translates with Hy-MT3.
Outputs JSON results via stdout.

Protocol:
  stdin  → raw PCM s16le 16kHz mono bytes (continuous stream)
  stdout → JSON lines: live source and draft translation, then final results by segment ID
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
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from local_models import (
    ASR_MODEL, LANGUAGE_NAMES, SPEAKER_MODEL, TRANSLATION_MODEL, translation_prompt,
)
from local_speakers import SpeakerTracker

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
JAPANESE_KANA = re.compile(r"[\u3040-\u30ff]")
JAPANESE_QUOTE = re.compile(r"[「」『』]")
JAPANESE_POLITE_BOUNDARY = re.compile(
    r"(?:でした|ました|ません|です|ます)(?:よね|ね|よ)?"
    r"(?=\s*(?:[一-龯ァ-ヺ][一-龯ぁ-ヺ]|そして|さらに|ただし|それでは))"
)
JAPANESE_CONTINUATION = re.compile(
    r"(?:[、，,]|ですが|ますが|ですから|ますから|ですので|ますので|なので|"
    r"けれど(?:も)?|けど|てから|について|それから|そして|たとえば|例えば)$"
)
DRAFT_INTERVAL_SECONDS = 0.75


def sentence_end(text, japanese):
    if not japanese:
        match = SENTENCE_END.search(text)
        return match.end() if match else None

    def outside_quote(position):
        depth = 0
        for mark in JAPANESE_QUOTE.finditer(text, 0, position):
            depth = depth + 1 if mark[0] in "「『" else max(0, depth - 1)
        return depth == 0

    # Japanese ASR can omit punctuation between a polite ending and a new sentence.
    # Require the start of the next phrase so that endings like ですけど stay together.
    explicit = next((match.end() for match in SENTENCE_END.finditer(text) if outside_quote(match.start())), None)
    inferred = next((
        match.end() for match in JAPANESE_POLITE_BOUNDARY.finditer(text)
        if match.end() >= 5 and outside_quote(match.start())
    ), None)
    return min((end for end in (explicit, inferred) if end is not None), default=None)


@dataclass(frozen=True)
class Translation:
    id: int
    text: str
    draft: bool = False
    has_draft: bool = False


class LocalPipeline:
    transcription_delay_ms = 560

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
        self.translation_ready = threading.Condition()
        self.final_translations = deque()
        self.translation_closed = False
        self.draft_text = ""
        self.last_draft_text = ""
        self.next_draft_at = 0
        self.visible_draft = ""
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
        self._load_speakers(sys.prefix)

        emit({"type": "status", "message": "Warming up local translator..."})
        for _ in self._generate_chunks(translation_prompt("テスト", self.target_lang)):
            pass
        emit({"type": "ready"})

    def _load_speakers(self, directory):
        emit({"type": "status", "message": "Loading local speaker recognition..."})
        self.speakers = SpeakerTracker(Path(directory) / SPEAKER_MODEL[0], self.sample_rate)

    def _generate_chunks(self, prompt, max_tokens=192):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_logits_processors

        tokens = self.llm_tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        for response in stream_generate(
            self.llm_model, self.llm_tokenizer, prompt=tokens, max_tokens=max_tokens,
            logits_processors=make_logits_processors(repetition_penalty=1.05),
        ):
            yield response.text

    def _translate(self, job):
        if self.source_lang == self.target_lang:
            return job.text
        output = ""
        last_preview = ""
        next_preview = 0
        prompt = translation_prompt(job.text, self.target_lang)
        with closing(self._generate_chunks(prompt, max_tokens=64 if job.draft else 192)) as chunks:
            for delta in chunks:
                if job.draft:
                    with self.translation_ready:
                        if job.id != self.segment_id + 1:
                            return ""
                output += delta
                now = time.monotonic()
                if not job.has_draft and now >= next_preview:
                    preview = " ".join(output.split())
                    if preview and preview != last_preview:
                        if job.draft:
                            self._publish_draft(job.id, preview)
                        else:
                            emit({"type": "translation_partial", "id": job.id, "text": preview})
                        last_preview = preview
                        next_preview = now + 0.08
        return " ".join(output.split())

    def _publish_partial(self):
        text = self.partial.strip()
        emit({"type": "partial", "id": self.segment_id + 1, "text": text,
              "language": self.source_lang, "speaker": self.speakers.speaker})
        with self.translation_ready:
            self.draft_text = text
            self.translation_ready.notify()

    def _publish_draft(self, segment_id, text):
        with self.translation_ready:
            if text and segment_id == self.segment_id + 1 and text != self.visible_draft:
                emit({"type": "translation_draft", "id": segment_id, "text": text})
                self.visible_draft = text

    def _commit(self, text):
        text = text.strip()
        if not text:
            return
        speaker = self.speakers.identify()
        with self.translation_ready:
            self.segment_id += 1
            emit({"type": "source", "id": self.segment_id, "text": text,
                  "language": self.source_lang, "speaker": speaker})
            self.final_translations.append(Translation(
                self.segment_id, text, has_draft=bool(self.visible_draft),
            ))
            self.draft_text = self.last_draft_text = ""
            self.next_draft_at = 0
            self.visible_draft = ""
            self.translation_ready.notify()

    def _draft_ready(self):
        if self.last_draft_text:
            added = self.draft_text[len(self.last_draft_text):]
            return sum(char.isalnum() for char in added) >= 5
        text = self.draft_text
        # Unspaced scripts reach a usable prefix sooner than whitespace-delimited text.
        if self.source_lang in {"ja", "zh", "th"} or re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text):
            return sum(char.isalnum() for char in text) >= 6
        return len(text.split()) >= 2 and sum(char.isalnum() for char in text) >= 8

    def _next_translation(self):
        with self.translation_ready:
            while not self.final_translations:
                if self.translation_closed:
                    return None
                if not self._draft_ready():
                    self.translation_ready.wait()
                    continue
                now = time.monotonic()
                if now < self.next_draft_at:
                    self.translation_ready.wait(self.next_draft_at - now)
                    continue
                # Keep only the newest prefix, so drafts cannot build up behind final work.
                self.last_draft_text = self.draft_text
                self.next_draft_at = now + DRAFT_INTERVAL_SECONDS
                return Translation(
                    self.segment_id + 1, self.draft_text,
                    draft=True, has_draft=bool(self.visible_draft),
                )
            return self.final_translations.popleft()

    def _translate_pending(self):
        while (job := self._next_translation()) is not None:
            start = time.monotonic()
            try:
                translation = self._translate(job)
            except Exception as error:
                log(f"Translation failed: {error}")
                translation = ""
            if job.draft:
                self._publish_draft(job.id, translation)
                continue
            log(f"Translation {job.id} took {time.monotonic() - start:.2f}s")
            emit({"type": "result", "id": job.id, "translated": translation})

    def _append_deltas(self, deltas):
        if not deltas:
            return
        self.partial += "".join(deltas)
        while self.partial:
            japanese = self._is_japanese(self.partial)
            end = sentence_end(self.partial, japanese)
            if end is None:
                if len(self.partial) < 120:
                    break
                end = 120 if japanese or self.source_lang == "zh" else self.partial.rfind(" ", 0, 120)
                if end < 1:
                    break
            self._commit(self.partial[:end])
            self.partial = self.partial[end:]
        self._publish_partial()

    def _finish_utterance(self, session):
        session.close()
        while not session.done:
            self._append_deltas(session.step(max_decode_tokens=32))
        self._commit(self.partial)
        self.partial = ""
        self._publish_partial()

    def _is_speech(self, samples):
        return np.sqrt(np.mean(samples ** 2)) >= 100

    def _is_japanese(self, text):
        return self.source_lang == "ja" or (self.source_lang is None and JAPANESE_KANA.search(text) is not None)

    def _pause_seconds(self, utterance_seconds):
        """Silence that ends an utterance of this length."""
        if self._is_japanese(self.partial) and JAPANESE_CONTINUATION.search(self.partial.rstrip()):
            return 0.9
        return 0.6

    def _run_streaming(self, pcm_chunks):
        session = None
        silence = 0
        fed = 0
        for pcm in pcm_chunks:
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
            normalized = samples / 32768.0
            if self._is_speech(samples):
                silence = 0
                if session is None:
                    session = self.asr_model.create_streaming_session(
                        language=self.streaming_locale,
                        transcription_delay_ms=self.transcription_delay_ms,
                    )
                    self.speakers.start_turn()
                    fed = 0
                self.speakers.feed(normalized)
            elif session is None:
                continue
            else:
                silence += samples.size

            fed += samples.size
            session.feed(normalized)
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
            with self.translation_ready:
                self.translation_closed = True
                self.translation_ready.notify()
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
    parser.add_argument("--fast-asr", action="store_true", help="Use 320 ms Nemotron decoding on macOS")
    parser.add_argument("--test", action="store_true", help="Translate one complete WAV file")
    parser.add_argument("--test-file", default="/tmp/test_japanese.wav", help="Test audio file")
    args = parser.parse_args()

    try:
        pipeline = pipeline_class(
            source_lang=args.source_lang,
            target_lang=args.target_lang,
        )
        if args.fast_asr:
            pipeline.transcription_delay_ms = 320
        if args.test:
            pipeline.test_file(args.test_file)
        else:
            pipeline.run()
    except Exception as error:
        emit({"type": "error", "message": str(error)})
        raise


if __name__ == "__main__":
    main()
