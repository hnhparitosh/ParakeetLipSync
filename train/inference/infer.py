"""audio -> phoneme frame logits.

Loads a trained WhisperCTC checkpoint and produces per-frame phoneme logits for
decoding. Audio is loaded as 16 kHz mono float32 and featurised with
`WhisperFeatureExtractor`.
"""

from __future__ import annotations

import librosa
import torch
from transformers import WhisperFeatureExtractor

from train.models.whisper_ctc import WhisperCTC

SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = 320  # 16 kHz / 50 fps encoder rate


class CTCInference:
    def __init__(self, checkpoint: str, device: str | None = None):
        ckpt = torch.load(checkpoint, map_location="cpu")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = WhisperCTC(
            model_name=ckpt["model_name"], num_classes=ckpt["num_classes"]
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(ckpt["model_name"])

    @torch.no_grad()
    def logits(self, audio_path: str) -> tuple[torch.Tensor, float]:
        """Return (logits [T, V] on CPU, audio_duration_seconds)."""
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        duration = len(audio) / SAMPLE_RATE
        features = self.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(self.device)
        out = self.model(features).squeeze(0)  # [T(=1500), V]
        # Drop the 30 s padding region: keep only frames covering real audio.
        n_frames = max(1, min(out.shape[0], len(audio) // SAMPLES_PER_FRAME))
        return out[:n_frames].cpu(), duration
