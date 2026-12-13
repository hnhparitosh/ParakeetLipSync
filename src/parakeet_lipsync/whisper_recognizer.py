"""Phoneme recognition using the custom Whisper-CTC model.

Drop-in alternative to ``PhonemeRecognizer``: same ``recognize`` /
``recognize_async`` / ``is_processing`` surface, producing a ``RecognitionResult``
with Preston-Blair mouth shapes. Selected via the app's "Model" -> "Custom"
dropdown (with automatic Allosaurus fallback on failure).

``transformers`` and ``torch`` are installed with the app. Model artifacts
default to the ``train/`` folder and can be overridden with env vars:
    PARAKEET_MODEL_CKPT   -> checkpoint .pt   (auto: phase2_l2/best.pt,
                                               phase3c/best.pt, phase2/best.pt,
                                               phase1/best.pt, then legacy best.pt)
    PARAKEET_VOCAB        -> phoneme_vocab.json       (default train/vocab/phoneme_vocab.json)
    PARAKEET_VISEME_MAP   -> viseme_map.json          (default train/vocab/viseme_map.json)

The checkpoint's ``output_hop_ms`` drives frame trimming and timestamp
conversion, so models trained at different frame rates load unchanged.

Two behaviours fixed here:

  * **30 s window**: WhisperFeatureExtractor silently truncates any input to
    30 s. Audio is now processed in <= 30 s chunks and the per-chunk timelines
    are concatenated, so long dialogue lines are no longer cut in half.
  * **durations**: phone-CTC argmax emits 1-2 frame spikes (72 % of phones are
    a single 20 ms frame), so raw segment extents are not durations. Segment
    centres are used as anchors with boundaries at the midpoint between
    adjacent anchors, then the shared ``mouth_shapes`` pipeline merges short
    shapes and fills gaps with ``rest``.
"""

import json
import os
import threading
from collections.abc import Callable
from pathlib import Path

import torch  # available via allosaurus; only imported when this backend is selected

from parakeet_lipsync.models import PhonemeStep, RecognitionResult
from parakeet_lipsync.mouth_shapes import (
    DEFAULT_MIN_SHAPE_DURATION,
    build_shape_timeline,
    segments_midpoint_spans,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CKPT_CANDIDATES = (
    _REPO_ROOT / "train" / "checkpoints" / "phase2_l2" / "best.pt",
    _REPO_ROOT / "train" / "checkpoints" / "phase3c" / "best.pt",
    _REPO_ROOT / "train" / "checkpoints" / "phase2" / "best.pt",
    _REPO_ROOT / "train" / "checkpoints" / "phase1" / "best.pt",
    _REPO_ROOT / "train" / "checkpoints" / "best.pt",
)
_DEFAULT_CKPT = _DEFAULT_CKPT_CANDIDATES[-1]
_DEFAULT_VOCAB = _REPO_ROOT / "train" / "vocab" / "phoneme_vocab.json"
_DEFAULT_VISEME = _REPO_ROOT / "train" / "vocab" / "viseme_map.json"


def _resolve_default_checkpoint() -> Path:
    """Prefer the newest recipe checkpoint, falling back to the legacy best.pt."""
    for candidate in _DEFAULT_CKPT_CANDIDATES:
        if candidate.exists():
            return candidate
    return _DEFAULT_CKPT

SAMPLE_RATE = 16000
DEFAULT_HOP_MS = 20       # legacy checkpoints emit 50 fps
#: Whisper's fixed analysis window; longer audio is chunked to this size.
CHUNK_SECONDS = 30
CHUNK_SAMPLES = CHUNK_SECONDS * SAMPLE_RATE


def _greedy_collapse(pred_ids: list[int], blank_id: int = 0) -> list[tuple[int, int, int]]:
    """CTC collapse -> list of (token_id, start_frame, end_frame_exclusive)."""
    segments: list[tuple[int, int, int]] = []
    prev = blank_id
    start: int | None = None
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


def _build_model(model_name: str, num_classes: int, output_hop_ms: int = DEFAULT_HOP_MS):
    """Minimal Whisper-encoder + CTC head matching the training architecture."""
    from torch import nn
    from transformers import WhisperConfig, WhisperModel

    class _WhisperCTC(nn.Module):
        def __init__(self):
            super().__init__()
            config = WhisperConfig.from_pretrained(model_name)
            self.encoder = WhisperModel.from_pretrained(model_name, config=config).encoder
            self.d_model = self.encoder.config.d_model
            self.upsample = None
            if output_hop_ms == 10:
                self.upsample = nn.Sequential(
                    nn.ConvTranspose1d(
                        self.d_model, self.d_model, kernel_size=4, stride=2, padding=1
                    ),
                    nn.GELU(),
                    nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1),
                )
            self.head = nn.Linear(self.d_model, num_classes)

        def forward(self, features):
            hidden = self.encoder(input_features=features).last_hidden_state
            if self.upsample is not None:
                hidden = self.upsample(hidden.transpose(1, 2)).transpose(1, 2)
            return self.head(hidden)

    return _WhisperCTC()


class WhisperCTCRecognizer:
    """Whisper-CTC phoneme recognizer with the PhonemeRecognizer interface."""

    def __init__(
        self,
        checkpoint: str | None = None,
        vocab_path: str | None = None,
        viseme_map_path: str | None = None,
        device: str | None = None,
    ):
        self._ckpt_path = Path(
            checkpoint
            or os.environ.get("PARAKEET_MODEL_CKPT")
            or _resolve_default_checkpoint()
        )
        self._vocab_path = Path(vocab_path or os.environ.get("PARAKEET_VOCAB", _DEFAULT_VOCAB))
        self._viseme_path = Path(viseme_map_path or os.environ.get("PARAKEET_VISEME_MAP", _DEFAULT_VISEME))
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self._feature_extractor = None
        self._symbols: list[str] = []
        self._blank_id = 0
        self._viseme_map: dict[str, str] = {}
        self._output_hop_ms = DEFAULT_HOP_MS
        self._frame_duration = DEFAULT_HOP_MS / 1000.0
        self._samples_per_frame = SAMPLE_RATE * DEFAULT_HOP_MS // 1000

        self._is_processing = False
        self._worker_thread: threading.Thread | None = None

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

        self._output_hop_ms = int(ckpt.get("output_hop_ms", DEFAULT_HOP_MS))
        self._frame_duration = self._output_hop_ms / 1000.0
        self._samples_per_frame = SAMPLE_RATE * self._output_hop_ms // 1000

        model = _build_model(
            ckpt["model_name"], ckpt["num_classes"], self._output_hop_ms
        )
        model.load_state_dict(ckpt["model_state"])
        model.to(self._device).eval()
        self._model = model
        self._feature_extractor = WhisperFeatureExtractor.from_pretrained(ckpt["model_name"])
        print(f"Model loaded ({self._output_hop_ms} ms frames).")

    def _decode_chunk(self, audio_chunk) -> list[tuple[str, float, float]]:
        """One <= 30 s chunk -> shape spans (seconds, chunk-local)."""
        features = self._feature_extractor(
            audio_chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(self._device)

        with torch.no_grad():
            logits = self._model(features).squeeze(0)  # [T, V]
        # Keep only frames covering real audio (drop the 30 s padding region).
        n_frames = max(
            1, min(logits.shape[0], len(audio_chunk) // self._samples_per_frame)
        )
        pred_ids = logits[:n_frames].argmax(-1).cpu().tolist()

        segments = _greedy_collapse(pred_ids, self._blank_id)
        shape_of = lambda tok: self._viseme_map.get(self._symbols[tok], "rest")
        return segments_midpoint_spans(
            segments, shape_of, self._frame_duration, total_frames=n_frames
        )

    def recognize(self, audio_path: str) -> RecognitionResult:
        """Synchronously recognize phonemes -> Preston-Blair mouth shapes."""
        import librosa

        self._load_model()
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        total_duration = len(audio) / SAMPLE_RATE

        spans: list[tuple[str, float, float]] = []
        for offset in range(0, len(audio), CHUNK_SAMPLES):
            chunk = audio[offset : offset + CHUNK_SAMPLES]
            chunk_offset = offset / SAMPLE_RATE
            for shape, start, end in self._decode_chunk(chunk):
                spans.append((shape, chunk_offset + start, chunk_offset + end))

        result = RecognitionResult()
        for shape, start, end in build_shape_timeline(
            spans, total_duration, DEFAULT_MIN_SHAPE_DURATION
        ):
            result.add_step(
                PhonemeStep(start_time=round(start, 4), duration=round(end - start, 4), mouth_shape=shape)
            )

        if len(result) == 0 or all(s.mouth_shape == "rest" for s in result.steps):
            raise RuntimeError(
                f"Whisper-CTC produced no phonemes for '{Path(audio_path).name}'. "
                "The clip may contain no speech; check the audio."
            )
        return result

    def recognize_async(
        self,
        audio_path: str,
        on_complete: Callable[[RecognitionResult], None],
        on_error: Callable[[Exception], None] | None = None,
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
