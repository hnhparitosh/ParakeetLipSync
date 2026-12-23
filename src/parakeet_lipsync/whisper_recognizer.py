"""Phoneme recognition using the custom Whisper-CTC ONNX model.

Loads an exported ONNX graph through ONNX Runtime (no PyTorch / Transformers)
and produces Preston-Blair mouth shapes. Audio is processed in <=30 s chunks
and the chunk timelines concatenated.

The ONNX model is downloaded from Hugging Face and cached locally on first use.

Environment overrides:
    PARAKEET_MODEL_ONNX   -> use this local ONNX file instead of downloading
    PARAKEET_CACHE_DIR    -> model cache directory
    HF_TOKEN              -> optional Hugging Face token (private repo / rate limits)
    PARAKEET_VOCAB        -> phoneme_vocab.json
    PARAKEET_VISEME_MAP   -> viseme_map.json
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime as ort

from parakeet_lipsync.features import (
    CHUNK_SAMPLES,
    SAMPLE_RATE,
    load_audio,
    log_mel_features,
)
from parakeet_lipsync.models import PhonemeStep, RecognitionResult
from parakeet_lipsync.mouth_shapes import (
    DEFAULT_MIN_SHAPE_DURATION,
    build_shape_timeline,
    segments_midpoint_spans,
)

_PACKAGE_ROOT = Path(__file__).resolve().parent
HF_REPO_ID = "hnhparitosh/ParakeetLipSync"
HF_MODEL_FILENAME = "parakeet-lipsync-whisper-base-ctc-en-10ms.onnx"
HF_MODEL_URL = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/{HF_MODEL_FILENAME}"
HF_MODEL_SHA256 = "3ff66f92010ead445413842685611e38a0765f384d35b886da47b182c3fdba92"
_DEFAULT_VOCAB = _PACKAGE_ROOT / "resources" / "vocab" / "phoneme_vocab.json"
_DEFAULT_VISEME = _PACKAGE_ROOT / "resources" / "vocab" / "viseme_map.json"
DEFAULT_HOP_MS = 20


def _cache_dir() -> Path:
    if env := os.environ.get("PARAKEET_CACHE_DIR"):
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "parakeet-lipsync"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_model(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    headers = {"User-Agent": "parakeet-lipsync"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {HF_REPO_ID}/{HF_MODEL_FILENAME} to {dest}...")
    try:
        request = urllib.request.Request(HF_MODEL_URL, headers=headers)
        with urllib.request.urlopen(request) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        hint = " Set HF_TOKEN if the Hugging Face repository is private." if exc.code in (401, 403) else ""
        raise RuntimeError(
            f"Failed to download {HF_REPO_ID}/{HF_MODEL_FILENAME}: HTTP {exc.code}.{hint}"
        ) from exc
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    if dest.exists():
        dest.unlink()
    tmp.replace(dest)


def _resolve_model_path() -> Path:
    if env := os.environ.get("PARAKEET_MODEL_ONNX"):
        return Path(env)
    dest = _cache_dir() / HF_MODEL_FILENAME
    if dest.is_file() and _sha256_file(dest) == HF_MODEL_SHA256:
        return dest
    _download_model(dest)
    if _sha256_file(dest) != HF_MODEL_SHA256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for downloaded model: {HF_MODEL_FILENAME}")
    return dest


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


class WhisperCTCRecognizer:
    """Whisper-CTC phoneme recognizer backed by ONNX Runtime."""

    def __init__(
        self,
        model_path: str | None = None,
        vocab_path: str | None = None,
        viseme_map_path: str | None = None,
        providers: list[str] | None = None,
    ):
        self._model_path = Path(model_path) if model_path else _resolve_model_path()
        self._vocab_path = Path(vocab_path or os.environ.get("PARAKEET_VOCAB", _DEFAULT_VOCAB))
        self._viseme_path = Path(
            viseme_map_path or os.environ.get("PARAKEET_VISEME_MAP", _DEFAULT_VISEME)
        )
        self._providers = providers or (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )

        self._session: ort.InferenceSession | None = None
        self._input_name = "input_features"
        self._symbols: list[str] = []
        self._blank_id = 0
        self._viseme_map: dict[str, str] = {}
        self._output_hop_ms = DEFAULT_HOP_MS
        self._frame_duration = DEFAULT_HOP_MS / 1000.0
        self._samples_per_frame = SAMPLE_RATE * DEFAULT_HOP_MS // 1000

        self._is_processing = False
        self._worker_thread: threading.Thread | None = None

    def _load_model(self):
        if self._session is not None:
            return
        if not self._model_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at {self._model_path}. "
                "Set PARAKEET_MODEL_ONNX to a local model or check your network/cache."
            )
        print(f"Loading Whisper-CTC ONNX model from {self._model_path}...")
        session = ort.InferenceSession(str(self._model_path), providers=self._providers)
        meta = session.get_modelmeta().custom_metadata_map
        self._input_name = session.get_inputs()[0].name
        self._output_hop_ms = int(meta.get("output_hop_ms", DEFAULT_HOP_MS))
        self._frame_duration = self._output_hop_ms / 1000.0
        self._samples_per_frame = SAMPLE_RATE * self._output_hop_ms // 1000

        with open(self._vocab_path, encoding="utf-8") as f:
            vocab = json.load(f)
        self._symbols = vocab["symbols"]
        self._blank_id = int(vocab.get("blank_id", meta.get("blank_id", 0)))
        with open(self._viseme_path, encoding="utf-8") as f:
            self._viseme_map = json.load(f)

        self._session = session
        print(f"Model loaded ({self._output_hop_ms} ms frames).")

    def _decode_chunk(self, audio_chunk: np.ndarray) -> list[tuple[str, float, float]]:
        """One <=30 s chunk -> shape spans (seconds, chunk-local)."""
        assert self._session is not None
        features = log_mel_features(audio_chunk)[None, :, :]
        logits = self._session.run(None, {self._input_name: features})[0][0]  # [T, V]

        n_frames = max(
            1, min(logits.shape[0], len(audio_chunk) // self._samples_per_frame)
        )
        pred_ids = logits[:n_frames].argmax(-1).tolist()
        segments = _greedy_collapse(pred_ids, self._blank_id)
        shape_of = lambda tok: self._viseme_map.get(self._symbols[tok], "rest")
        return segments_midpoint_spans(
            segments, shape_of, self._frame_duration, total_frames=n_frames
        )

    def recognize(self, audio_path: str) -> RecognitionResult:
        """Synchronously recognize phonemes -> Preston-Blair mouth shapes."""
        self._load_model()
        audio = load_audio(audio_path, SAMPLE_RATE)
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
                PhonemeStep(
                    start_time=round(start, 4),
                    duration=round(end - start, 4),
                    mouth_shape=shape,
                )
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
