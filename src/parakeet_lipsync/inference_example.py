"""Minimal standalone ONNX Runtime inference example for the released model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import soxr

SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160
CHUNK = 30 * SAMPLE_RATE
MODEL_FILE = "parakeet-lipsync-whisper-base-ctc-en-10ms.onnx"
_HERE = Path(__file__).resolve().parent


def _resource(name: str) -> Path:
    for candidate in (
        _HERE / name,
        _HERE / "resources" / "vocab" / name,
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing resource: {name}")


def _hz_to_mel(freq):
    arr = np.asarray(freq, dtype=np.float64)
    lin = 3.0 * arr / 200.0
    log = 15.0 + np.log(np.maximum(arr, 1000.0) / 1000.0) * (27.0 / np.log(6.4))
    return np.where(arr >= 1000.0, log, lin)


def _mel_to_hz(mel):
    arr = np.asarray(mel, dtype=np.float64)
    lin = 200.0 * arr / 3.0
    log = 1000.0 * np.exp(np.log(6.4) / 27.0 * (arr - 15.0))
    return np.where(arr >= 15.0, log, lin)


def _mel_filters() -> np.ndarray:
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), 82)
    pts = _mel_to_hz(mel_pts)
    diff = np.diff(pts)
    slopes = pts[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    fb *= (2.0 / (pts[2:82] - pts[:80]))[None, :]
    return fb.astype(np.float32)


MEL = _mel_filters()


def log_mel(audio_path: str) -> np.ndarray:
    audio, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = soxr.resample(audio, sr, SAMPLE_RATE).astype(np.float32)
    return log_mel_from_array(audio)


def recognize(audio_path: str, model_path: str = MODEL_FILE) -> list[str]:
    vocab = json.loads(_resource("phoneme_vocab.json").read_text(encoding="utf-8"))
    viseme_map = json.loads(_resource("viseme_map.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("blank_id", 0))
    symbols = vocab["symbols"]
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    phones: list[str] = []
    audio, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = soxr.resample(audio, sr, SAMPLE_RATE).astype(np.float32)
    for start in range(0, len(audio), CHUNK):
        chunk = audio[start : start + CHUNK]
        features = np.pad(chunk, (0, max(0, CHUNK - len(chunk))))[:CHUNK]
        feats = log_mel_from_array(features)
        logits = session.run(None, {input_name: feats[None]})[0][0]
        n_frames = max(1, min(logits.shape[0], len(chunk) // (SAMPLE_RATE // 100)))
        prev = blank
        for token in logits[:n_frames].argmax(-1).tolist():
            if token != prev and token != blank:
                phones.append(viseme_map.get(symbols[token], "rest"))
            prev = token
    return phones


def log_mel_from_array(audio: np.ndarray) -> np.ndarray:
    if len(audio) < CHUNK:
        audio = np.pad(audio, (0, CHUNK - len(audio)))
    else:
        audio = audio[:CHUNK]
    window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    padded = np.pad(audio, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP][: CHUNK // HOP]
    spec = np.fft.rfft(frames * window, axis=-1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    mel = np.log10(np.maximum(power @ MEL, 1e-10))
    mel = np.maximum(mel, float(mel.max()) - 8.0)
    return ((mel + 4.0) / 4.0).T.astype(np.float32)


if __name__ == "__main__":
    audio_path = sys.argv[1] if len(sys.argv) > 1 else "audio.wav"
    model_path = sys.argv[2] if len(sys.argv) > 2 else MODEL_FILE
    print(recognize(audio_path, model_path=model_path))
