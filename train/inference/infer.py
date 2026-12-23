"""audio -> phoneme frame logits.

Loads a trained WhisperCTC checkpoint and produces per-frame phoneme logits for
decoding. Audio is loaded as 16 kHz mono float32 and featurised with
`WhisperFeatureExtractor`.

The frame rate comes from the checkpoint (`output_hop_ms`, default 20): models
emit 50 fps or an upsampled 100 fps (10 ms). The same value drives frame
trimming and the timestamps used by callers.

Long audio: `WhisperFeatureExtractor` pads *and silently truncates* every
input to Whisper's fixed 30 s window. `logits()` therefore processes audio in
<= 30 s chunks and concatenates the per-chunk logits along time, so callers
(eval_boundaries, compare_backends, export_json) get one contiguous
[T_real, V] tensor for the whole clip instead of a truncated one.
"""

from __future__ import annotations

import librosa
import torch
from transformers import WhisperFeatureExtractor

from train.models.whisper_ctc import WhisperCTC

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30       # Whisper's fixed analysis window
CHUNK_SAMPLES = CHUNK_SECONDS * SAMPLE_RATE


class CTCInference:
    def __init__(self, checkpoint: str, device: str | None = None):
        ckpt = torch.load(checkpoint, map_location="cpu")
        self.output_hop_ms = int(ckpt.get("output_hop_ms", 20))
        self.frame_duration = self.output_hop_ms / 1000.0
        self.samples_per_frame = SAMPLE_RATE * self.output_hop_ms // 1000
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = WhisperCTC(
            model_name=ckpt["model_name"],
            num_classes=ckpt["num_classes"],
            output_hop_ms=self.output_hop_ms,
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(ckpt["model_name"])

    @torch.no_grad()
    def _chunk_logits(self, audio_chunk) -> torch.Tensor:
        """One <= 30 s chunk -> real (unpadded) logits [frames, V] on CPU."""
        features = self.feature_extractor(
            audio_chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(self.device)
        out = self.model(features).squeeze(0)  # [T, V]
        # Drop the 30 s padding region: keep only frames covering real audio.
        n_frames = max(
            1, min(out.shape[0], len(audio_chunk) // self.samples_per_frame)
        )
        return out[:n_frames].cpu()

    @torch.no_grad()
    def logits(self, audio_path: str) -> tuple[torch.Tensor, float]:
        """Return (logits [T, V] on CPU, audio_duration_seconds).

        Audio longer than 30 s is processed in 30 s chunks; the returned tensor
        covers the whole clip (T = duration / frame_duration).
        """
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        duration = len(audio) / SAMPLE_RATE

        chunks = [
            self._chunk_logits(audio[o : o + CHUNK_SAMPLES])
            for o in range(0, len(audio), CHUNK_SAMPLES)
        ]
        if not chunks:  # empty file
            return torch.zeros((0, self.model.head.out_features)), duration
        return torch.cat(chunks, dim=0), duration
