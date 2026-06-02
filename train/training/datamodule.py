"""dataset wrapper + CTC collator.

Computes log-mel features with `WhisperFeatureExtractor` (stock 30 s / 3000-frame
window for the bootstrap) and builds the tensors `torch.nn.CTCLoss` expects:
concatenated targets plus `input_lengths` / `target_lengths`.

The Whisper encoder always emits 1500 frames (30 s window) regardless of clip
length, but `input_lengths` is the *real* per-clip frame count (samples // 320)
so CTC ignores the padding region. Feeding the full 1500 makes <blank> the
trivial loss minimiser (blank-collapse). See PLAN.md's 30 s-window note.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader
from transformers import WhisperFeatureExtractor

from train.preprocessing.prepare_speechocean762 import build_dataset

ENCODER_FRAMES = 1500  # whisper-base encoder output length for a 30 s window
SAMPLES_PER_FRAME = 320  # 16 kHz / 50 fps encoder rate -> 320 samples per output frame


def encoder_frames(num_samples: int, target_len: int = 1) -> int:
    """Real (unpadded) encoder frame count for an audio clip, clamped sensibly.

    Whisper pads mel input to 30 s (1500 frames); only ~num_samples/320 of those
    frames carry real audio. Feeding 1500 to CTCLoss makes <blank> the trivial
    minimiser (blank-collapse). Clamp >= target_len so CTC stays feasible.
    """
    frames = num_samples // SAMPLES_PER_FRAME
    return max(target_len, min(ENCODER_FRAMES, frames))


def decode_audio(audio_field: dict, target_sr: int) -> np.ndarray:
    """Decode an undecoded HF Audio field ({"bytes"|"path"}) to mono float32 @ target_sr."""
    if audio_field.get("bytes") is not None:
        wav, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
    else:
        wav, sr = sf.read(audio_field["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return np.ascontiguousarray(wav, dtype=np.float32)


@dataclass
class CTCCollator:
    feature_extractor: WhisperFeatureExtractor
    sample_rate: int = 16000

    def __call__(self, batch: list[dict]) -> dict:
        audios = [decode_audio(ex["audio"], self.sample_rate) for ex in batch]
        features = self.feature_extractor(
            audios, sampling_rate=self.sample_rate, return_tensors="pt"
        ).input_features  # [B, 80, 3000]

        targets = [torch.tensor(ex["phone_ids"], dtype=torch.long) for ex in batch]
        target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
        targets_concat = (
            torch.cat(targets) if targets else torch.zeros(0, dtype=torch.long)
        )
        # Real frame count per clip so CTC ignores the 30 s padding region.
        input_lengths = torch.tensor(
            [encoder_frames(len(wav), len(t)) for wav, t in zip(audios, targets)],
            dtype=torch.long,
        )

        return {
            "input_features": features,
            "targets": targets_concat,
            "input_lengths": input_lengths,
            "target_lengths": target_lengths,
        }


def build_dataloaders(cfg, vocab: dict):
    """Return (train_loader, eval_loader) for the speechocean762 splits."""
    fe = WhisperFeatureExtractor.from_pretrained(cfg.model.name)
    collator = CTCCollator(fe, sample_rate=cfg.data.sample_rate)

    train_ds = build_dataset("train", cfg.data.min_phone_accuracy, vocab)
    eval_ds = build_dataset("test", cfg.data.min_phone_accuracy, vocab)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        collate_fn=collator,
        drop_last=True,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        collate_fn=collator,
    )
    return train_loader, eval_loader
