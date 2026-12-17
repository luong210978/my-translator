"""Assign stable speaker numbers to speech turns within one local session."""

import numpy as np


class SpeakerTracker:
    def __init__(self, model_path, sample_rate):
        import sherpa_onnx

        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(model_path), num_threads=1, provider="cpu",
            )
        )
        self.sample_rate = sample_rate
        self.profiles = []
        self.start_turn()

    def start_turn(self):
        self.frames = []
        self.samples = 0
        self.speaker = None

    def feed(self, samples):
        if self.speaker is not None or self.samples >= 1.4 * self.sample_rate:
            return
        self.frames.append(samples)
        self.samples += samples.size
        if self.samples >= 1.4 * self.sample_rate:
            self.identify()

    def identify(self):
        if self.speaker is not None or self.samples < 0.65 * self.sample_rate:
            return self.speaker
        stream = self.extractor.create_stream()
        stream.accept_waveform(self.sample_rate, np.concatenate(self.frames))
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            return None
        embedding = np.asarray(self.extractor.compute(stream), dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if not np.isfinite(norm) or norm == 0:
            return None
        embedding /= norm
        scores = [float(profile @ embedding) for profile in self.profiles]
        best = int(np.argmax(scores)) if scores else None
        if best is not None and scores[best] >= 0.45:
            self.speaker = best + 1
            # Keep short or ambiguous turns from drifting the voice profile.
            if self.samples >= self.sample_rate and scores[best] >= 0.60:
                updated = 0.85 * self.profiles[best] + 0.15 * embedding
                self.profiles[best] = updated / np.linalg.norm(updated)
        elif self.samples >= self.sample_rate or not self.profiles:
            self.profiles.append(embedding)
            self.speaker = len(self.profiles)
        if self.speaker is not None:
            self.frames.clear()
        return self.speaker
