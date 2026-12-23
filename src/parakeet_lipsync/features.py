"""Whisper-compatible log-mel features in NumPy.

Produces ``[80, 3000]`` features for a 30 s (480,000-sample) 16 kHz mono
window: 25 ms Hann STFT (hop 10 ms), 80 Slaney mel filters, log10, 8-decade
clamp, and Whisper's /4 normalization. Matches ``WhisperFeatureExtractor`` to
roughly float32 rounding.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SECONDS = 30
CHUNK_SAMPLES = CHUNK_SECONDS * SAMPLE_RATE
N_MELS = 80
MEL_FILTERS = np.load(Path(__file__).with_name("resources") / "mel_filters.npy").astype(
    np.float32
)


def load_audio(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a mono float32 audio file and resample to ``sample_rate``."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1).astype(np.float32)
    if sr != sample_rate:
        wav = soxr.resample(wav, sr, sample_rate).astype(np.float32)
    return np.ascontiguousarray(wav)


def log_mel_features(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return Whisper input features [80, 3000] for a <=30 s clip."""
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sample_rate != SAMPLE_RATE:
        wav = soxr.resample(wav, sample_rate, SAMPLE_RATE).astype(np.float32)
    if len(wav) < CHUNK_SAMPLES:
        wav = np.pad(wav, (0, CHUNK_SAMPLES - len(wav)))
    else:
        wav = wav[:CHUNK_SAMPLES]

    window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    padded = np.pad(wav, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH]
    frames = frames[: CHUNK_SAMPLES // HOP_LENGTH]
    spectrum = np.fft.rfft(frames * window, axis=-1)
    power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)
    mel = power @ MEL_FILTERS
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    return ((log_spec + 4.0) / 4.0).T.astype(np.float32)
