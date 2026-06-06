"""Phoneme recognition using the custom Whisper-CTC model (train/ Phase 1).

Drop-in alternative to ``PhonemeRecognizer``: same ``recognize`` /
``recognize_async`` / ``is_processing`` surface, producing a ``RecognitionResult``
with Preston-Blair mouth shapes. Selected via the app's "Model" -> "Custom"
dropdown (with automatic Allosaurus fallback on failure).

Requires the optional ``model`` extra (``transformers``); ``torch`` already comes
in via allosaurus. Model artifacts default to the ``train/`` folder and can be
overridden with env vars:
    PARAKEET_MODEL_CKPT   -> checkpoint .pt          (default train/checkpoints/best.pt)
    PARAKEET_VOCAB        -> phoneme_vocab.json       (default train/vocab/phoneme_vocab.json)
    PARAKEET_VISEME_MAP   -> viseme_map.json          (default train/vocab/viseme_map.json)
"""

import json
import os
import threading
from pathlib import Path
from typing import Callable, Optional

import torch  # available via allosaurus; only imported when this backend is selected

from parakeet_lipsync.models import PhonemeStep, RecognitionResult

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CKPT = _REPO_ROOT / "train" / "checkpoints" / "best.pt"
_DEFAULT_VOCAB = _REPO_ROOT / "train" / "vocab" / "phoneme_vocab.json"
_DEFAULT_VISEME = _REPO_ROOT / "train" / "vocab" / "viseme_map.json"

SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = 320   # 16 kHz / 50 fps encoder rate
FRAME_DURATION = 0.02     # seconds per encoder frame


def _greedy_collapse(pred_ids: list[int], blank_id: int = 0) -> list[tuple[int, int, int]]:
    """CTC collapse -> list of (token_id, start_frame, end_frame_exclusive)."""
    segments: list[tuple[int, int, int]] = []
    prev = blank_id
    start: Optional[int] = None
    for i, raw in enumerate(pred_ids):
        token = int(raw)
        if token == prev:
            continue
        if prev != blank_id and start is not None:
            segments.append((prev, start, i))
        start = i if token != blank_id else None
        prev = token
    if prev != blank_id and start is not None:
        segments.append((prev, start, len(pred_ids)))
    return segments


def _build_model(model_name: str, num_classes: int):
    """Minimal Whisper-encoder + linear CTC head (self-contained copy)."""
    import torch.nn as nn
    from transformers import WhisperModel

    class _WhisperCTC(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = WhisperModel.from_pretrained(model_name).encoder
            self.head = nn.Linear(self.encoder.config.d_model, num_classes)

        def forward(self, features):
            hidden = self.encoder(input_features=features).last_hidden_state
            return self.head(hidden)

    return _WhisperCTC()


class WhisperCTCRecognizer:
    """Whisper-CTC phoneme recognizer with the PhonemeRecognizer interface."""

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        vocab_path: Optional[str] = None,
        viseme_map_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self._ckpt_path = Path(checkpoint or os.environ.get("PARAKEET_MODEL_CKPT", _DEFAULT_CKPT))
        self._vocab_path = Path(vocab_path or os.environ.get("PARAKEET_VOCAB", _DEFAULT_VOCAB))
        self._viseme_path = Path(viseme_map_path or os.environ.get("PARAKEET_VISEME_MAP", _DEFAULT_VISEME))
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self._feature_extractor = None
        self._symbols: list[str] = []
        self._blank_id = 0
        self._viseme_map: dict[str, str] = {}

        self._is_processing = False
        self._worker_thread: Optional[threading.Thread] = None

    def _load_model(self):
        if self._model is not None:
            return
        if not self._ckpt_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at {self._ckpt_path}. Train it "
                f"(see train/PLAN.md) or set PARAKEET_MODEL_CKPT."
            )
        from transformers import WhisperFeatureExtractor

        print(f"Loading Whisper-CTC model from {self._ckpt_path}...")
        ckpt = torch.load(self._ckpt_path, map_location="cpu")
        with open(self._vocab_path, encoding="utf-8") as f:
            vocab = json.load(f)
        self._symbols = vocab["symbols"]
        self._blank_id = vocab["blank_id"]
        with open(self._viseme_path, encoding="utf-8") as f:
            self._viseme_map = json.load(f)

        model = _build_model(ckpt["model_name"], ckpt["num_classes"])
        model.load_state_dict(ckpt["model_state"])
        model.to(self._device).eval()
        self._model = model
        self._feature_extractor = WhisperFeatureExtractor.from_pretrained(ckpt["model_name"])
        print("Model loaded.")

    def recognize(self, audio_path: str) -> RecognitionResult:
        """Synchronously recognize phonemes -> Preston-Blair mouth shapes."""
        import librosa

        self._load_model()
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        features = self._feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(self._device)

        with torch.no_grad():
            logits = self._model(features).squeeze(0)  # [T(=1500), V]
        # Keep only frames covering real audio (drop the 30 s padding region).
        n_frames = max(1, min(logits.shape[0], len(audio) // SAMPLES_PER_FRAME))
        pred_ids = logits[:n_frames].argmax(-1).cpu().tolist()

        # Map each phoneme segment to a mouth shape, merging adjacent identical
        # shapes into one sustained step (avoids 20 ms flicker in animation).
        result = RecognitionResult()
        for token_id, start_frame, end_frame in _greedy_collapse(pred_ids, self._blank_id):
            shape = self._viseme_map.get(self._symbols[token_id], "rest")
            start = round(start_frame * FRAME_DURATION, 4)
            end = round(end_frame * FRAME_DURATION, 4)
            if result.steps and result.steps[-1].mouth_shape == shape and (
                abs(result.steps[-1].end_time - start) < 1e-6
            ):
                prev = result.steps[-1]
                prev.duration = round(end - prev.start_time, 4)
            else:
                result.add_step(
                    PhonemeStep(start_time=start, duration=round(end - start, 4), mouth_shape=shape)
                )
        return result

    def recognize_async(
        self,
        audio_path: str,
        on_complete: Callable[[RecognitionResult], None],
        on_error: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        if self._is_processing:
            return

        def worker():
            self._is_processing = True
            try:
                on_complete(self.recognize(audio_path))
            except Exception as e:  # noqa: BLE001 - surfaced to caller/UI
                if on_error:
                    on_error(e)
                else:
                    print(f"Recognition error: {e}")
            finally:
                self._is_processing = False

        self._worker_thread = threading.Thread(target=worker, daemon=True)
        self._worker_thread.start()

    @property
    def is_processing(self) -> bool:
        return self._is_processing
