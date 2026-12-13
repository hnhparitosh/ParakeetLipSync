"""Dataset wrapper + CTC/CE collator.

Computes log-mel features with `WhisperFeatureExtractor` (30 s / 3000-frame
window) and builds the tensors the losses expect:

  * CTC: concatenated `targets` + `input_lengths` / `target_lengths`.
  * Frame-level CE (MFA-aligned data only): `frame_targets` `[B, max_frames]`
    with the phone id covering each output frame and ``-100`` for
    silence/padding. This gives the model direct boundary supervision from
    `phone_spans` instead of only the sequence-level CTC loss.

The Whisper encoder emits 1500 frames at its native 50 fps (20 ms). A 2x
upsampler can emit 100 fps (10 ms); `output_hop_ms` controls the frame rate used
for `input_lengths` and `frame_targets`.

Guards:

  * Clips longer than Whisper's 30 s window are DROPPED, not truncated.
  * Clips whose target sequence cannot fit the available frames
    (2*len(targets)-1 > frames) are dropped instead of silently zeroed by
    `zero_infinity`.

Augmentation:
  * speed perturbation (0.9 / 1.0 / 1.1) on the waveform, with phone spans
    rescaled so frame-level labels stay aligned;
  * SpecAugment-style frequency/time masking on the log-mel features.

Both are training-only; dev/test/aligned-dev loaders get a clean collator.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass

import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Sequence, Value, concatenate_datasets, load_from_disk
from torch.utils.data import DataLoader
from transformers import WhisperFeatureExtractor

from train.preprocessing.prepare_speechocean762 import build_dataset

#: Whisper's native frame rate and encoder length for a 30 s window.
BASE_HOP_MS = 20
BASE_ENCODER_FRAMES = 1500
VALID_HOPS_MS = (10, 20)

#: Columns every dataset must share so heterogeneous corpora can be
#: concatenated. `phones`/`phone_spans` are optional (speechocean762 has no
#: boundaries) and are filled with empty lists when missing.
_CTC_COLUMNS = ("audio", "phone_ids")
_OPTIONAL_COLUMNS = ("phones", "phone_spans", "audio_path")

#: Label used by CrossEntropyLoss(ignore_index=...) for non-phone frames.
IGNORE_INDEX = -100


def max_output_frames(hop_ms: int = BASE_HOP_MS) -> int:
    """Model output length for a full 30 s window at the given hop."""
    if hop_ms not in VALID_HOPS_MS:
        raise ValueError(f"hop_ms must be one of {VALID_HOPS_MS}, got {hop_ms}")
    return BASE_ENCODER_FRAMES * (BASE_HOP_MS // hop_ms)


def samples_per_frame(sample_rate: int, hop_ms: int = BASE_HOP_MS) -> int:
    return sample_rate * hop_ms // 1000


def encoder_frames(num_samples: int, hop_ms: int = BASE_HOP_MS, sample_rate: int = 16000) -> int:
    """Real (unpadded) output frame count for an audio clip, capped at 30 s.

    Callers must ensure the target sequence fits (see `CTCCollator`); this
    function deliberately does not inflate the count to match a target length —
    that lied to CTCLoss about the audio length and caused blank-collapse.
    """
    frames = num_samples // samples_per_frame(sample_rate, hop_ms)
    return max(1, min(max_output_frames(hop_ms), frames))


def decode_audio(audio_field: dict, target_sr: int) -> np.ndarray:
    """Decode an undecoded HF Audio field ({"bytes"|"path"}) to mono float32 @ target_sr."""
    if audio_field.get("bytes") is not None:
        wav, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
    else:
        wav, sr = sf.read(audio_field["path"], dtype="float32")
    return _resample_mono(wav, sr, target_sr)


def decode_audio_path(path: str, target_sr: int) -> np.ndarray:
    """Decode an audio file path (used for MFA-aligned corpora).

    The HF ``Audio`` cast strips directories, so aligned datasets keep a separate
    absolute ``audio_path`` column; the collator must use that instead of the
    basename in ``audio["path"]``.
    """
    wav, sr = sf.read(str(path), dtype="float32")
    return _resample_mono(wav, sr, target_sr)


def _resample_mono(wav: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return np.ascontiguousarray(wav, dtype="float32")


def _ctc_feasible(n_targets: int, n_frames: int) -> bool:
    """CTC needs at least 2*T-1 frames for a target of length T (repeats need a
    separating blank). Anything tighter is infeasible and would be silently
    zeroed by zero_infinity=True."""
    return 2 * n_targets - 1 <= n_frames


def _speed_perturb(wav: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
    """Resample so the clip plays ``speed`` times faster/slower.

    speed > 1 -> shorter clip (faster); speed < 1 -> longer (slower). Pitch
    shifts with the resampling, which is the standard ASR speed-perturb recipe.
    """
    if abs(speed - 1.0) < 1e-6:
        return wav
    target_sr = max(1, round(sample_rate / speed))
    out = librosa.resample(wav, orig_sr=sample_rate, target_sr=target_sr)
    return np.ascontiguousarray(out, dtype="float32")


@dataclass
class CTCCollator:
    feature_extractor: WhisperFeatureExtractor
    sample_rate: int = 16000
    output_hop_ms: int = BASE_HOP_MS
    #: Drop clips longer than this many seconds (Whisper truncates at 30 s,
    #: which silently mismatches the labels). Set 0 to disable the guard.
    max_seconds: float = 30.0
    #: Training-only augmentation.
    augment: bool = False
    speed_perturb: tuple[float, ...] = ()
    spec_freq_masks: int = 0
    spec_freq_width: int = 0
    spec_time_masks: int = 0
    spec_time_width: float = 0.0

    def __post_init__(self):
        if self.output_hop_ms not in VALID_HOPS_MS:
            raise ValueError(
                f"output_hop_ms must be one of {VALID_HOPS_MS}, got {self.output_hop_ms}"
            )
        self.frame_duration = self.output_hop_ms / 1000.0
        self.max_frames = max_output_frames(self.output_hop_ms)
        self._warned: dict[str, int] = {}

    def _drop_reason(self, reason: str, example_id: str) -> None:
        self._warned[reason] = self._warned.get(reason, 0) + 1
        if self._warned[reason] == 1:
            print(f"[CTCCollator] dropping clips: {reason} (first: {example_id})")

    def _spec_augment(self, features: torch.Tensor, lengths: list[int]) -> None:
        """In-place frequency/time masking on [B, n_mels, T] log-mel features.

        Time masks are sized and placed inside each sample's *real* frame count,
        not the 3000-frame padded window. Sizing against padding made masks up to
        3 s long, which could erase most of a short speechocean762 clip and
        caused CTC blank collapse in the first recipe run.
        """
        n_mels = features.shape[1]
        for i, n in enumerate(lengths):
            n = max(1, min(n, features.shape[2]))
            for _ in range(self.spec_freq_masks):
                width = random.randint(0, self.spec_freq_width)
                if width <= 0:
                    continue
                start = random.randint(0, max(0, n_mels - width))
                features[i, start : start + width, :n] = 0.0
            max_t = int(self.spec_time_width * n)
            for _ in range(self.spec_time_masks):
                width = random.randint(0, max_t)
                if width <= 0:
                    continue
                start = random.randint(0, max(0, n - width))
                features[i, :, start : start + width] = 0.0

    def _frame_targets(
        self,
        kept: list[tuple[np.ndarray, list[int], list[str], list[list[float]], str]],
    ) -> torch.Tensor:
        """Build [B, max_frames] phone-id targets; -100 for silence/padding."""
        targets = torch.full((len(kept), self.max_frames), IGNORE_INDEX, dtype=torch.long)
        for i, (wav, ids, _phones, spans, _utt) in enumerate(kept):
            if not spans:
                continue
            n_frames = encoder_frames(len(wav), self.output_hop_ms, self.sample_rate)
            for phone_id, span in zip(ids, spans):
                if span is None or len(span) < 2:
                    continue
                start, end = float(span[0]), float(span[1])
                f0 = round(start / self.frame_duration)
                f1 = round(end / self.frame_duration)
                f0 = max(0, min(n_frames - 1, f0))
                f1 = max(f0 + 1, min(n_frames, f1))
                targets[i, f0:f1] = int(phone_id)
        return targets

    def __call__(self, batch: list[dict]) -> dict:
        kept: list[tuple[np.ndarray, list[int], list[str], list[list[float]], str]] = []
        for ex in batch:
            audio_path = ex.get("audio_path")
            if audio_path:
                wav = decode_audio_path(str(audio_path), self.sample_rate)
            else:
                wav = decode_audio(ex["audio"], self.sample_rate)
            ids = list(ex["phone_ids"])
            phones = list(ex.get("phones") or [])
            spans = [list(s) for s in (ex.get("phone_spans") or [])]
            utt = str(ex.get("utt_id", ex.get("text", "?")))

            speed = 1.0
            if self.augment and self.speed_perturb:
                speed = random.choice(self.speed_perturb)
                if abs(speed - 1.0) > 1e-6:
                    wav = _speed_perturb(wav, self.sample_rate, speed)
                    spans = [[s / speed, e / speed] for s, e in spans]

            seconds = len(wav) / self.sample_rate
            if self.max_seconds and seconds > self.max_seconds:
                self._drop_reason(
                    f"audio {seconds:.1f}s > {self.max_seconds:.0f}s window "
                    "(labels would outlive the audio)",
                    utt,
                )
                continue
            n_frames = encoder_frames(len(wav), self.output_hop_ms, self.sample_rate)
            if not _ctc_feasible(len(ids), n_frames):
                self._drop_reason(
                    f"target {len(ids)} phones infeasible for {n_frames} frames",
                    utt,
                )
                continue
            kept.append((wav, ids, phones, spans, utt))

        if self._warned and sum(self._warned.values()) % 500 == 0:
            print(f"[CTCCollator] dropped so far: {self._warned}")

        if not kept:  # entire batch dropped; hand back an empty batch
            return {
                "input_features": torch.zeros(0, 80, 3000),
                "targets": torch.zeros(0, dtype=torch.long),
                "input_lengths": torch.zeros(0, dtype=torch.long),
                "target_lengths": torch.zeros(0, dtype=torch.long),
                "frame_targets": torch.full(
                    (0, self.max_frames), IGNORE_INDEX, dtype=torch.long
                ),
                "phones": [],
                "phone_spans": [],
            }

        audios = [w for w, _, _, _, _ in kept]
        features = self.feature_extractor(
            audios, sampling_rate=self.sample_rate, return_tensors="pt"
        ).input_features  # [B, 80, 3000]
        input_lengths = torch.tensor(
            [
                encoder_frames(len(wav), self.output_hop_ms, self.sample_rate)
                for wav, _, _, _, _ in kept
            ],
            dtype=torch.long,
        )
        if self.augment:
            self._spec_augment(features, input_lengths.tolist())

        targets = [torch.tensor(ids, dtype=torch.long) for _, ids, _, _, _ in kept]
        target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
        targets_concat = torch.cat(targets)

        return {
            "input_features": features,
            "targets": targets_concat,
            "input_lengths": input_lengths,
            "target_lengths": target_lengths,
            "frame_targets": self._frame_targets(kept),
            "phones": [p for _, _, p, _, _ in kept],
            "phone_spans": [s for _, _, _, s, _ in kept],
        }


def _project_ctc(ds):
    """Keep only the columns the collator needs, so corpora concatenate.

    `phones`/`phone_spans` are optional: speechocean762 has no boundaries, so
    they are added as typed empty lists to keep the concatenated schema
    consistent (an untyped empty list would infer ``List(null)`` and break
    concatenation with the aligned corpora).
    """
    for col in _OPTIONAL_COLUMNS:
        if col not in ds.column_names:
            if col == "phones":
                ds = ds.add_column(col, [[] for _ in range(len(ds))])
                feature = Sequence(Value("string"))
            elif col == "phone_spans":
                ds = ds.add_column(col, [[] for _ in range(len(ds))])
                feature = Sequence(Sequence(Value("float64")))
            else:  # audio_path
                ds = ds.add_column(col, ["" for _ in range(len(ds))])
                feature = Value("string")
            ds = ds.cast_column(col, feature)
    drop = [c for c in ds.column_names if c not in (*_CTC_COLUMNS, *_OPTIONAL_COLUMNS)]
    return ds.remove_columns(drop)


def _load_aligned(aligned_dirs):
    """Load saved MFA-aligned datasets (prepare_aligned.py)."""
    datasets = []
    for path in aligned_dirs:
        datasets.append(_project_ctc(load_from_disk(str(path))))
    return datasets


def speaker_disjoint_indices(
    speakers: list[str],
    dev_utts: int,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Deterministically hold out whole speakers until >= dev_utts utterances.

    The old dev split took the first N rows, which leaked a speaker between dev
    and train. Grouping by speaker gives an honest model-selection signal.
    """
    n = len(speakers)
    if dev_utts <= 0:
        return [], list(range(n))
    if dev_utts >= n:
        raise ValueError(f"dev_utts={dev_utts} >= split size {n}")
    groups: dict[str, list[int]] = {}
    for i, spk in enumerate(speakers):
        groups.setdefault(str(spk), []).append(i)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    dev_idx: list[int] = []
    for name in names:
        if len(dev_idx) >= dev_utts:
            break
        dev_idx.extend(groups[name])
    dev_set = set(dev_idx)
    train_idx = [i for i in range(n) if i not in dev_set]
    return sorted(dev_idx), train_idx


def build_dataloaders(cfg, vocab: dict):
    """Return (train_loader, dev_loader, test_loader, aligned_dev_loader).

    Model selection uses DEV (speaker-disjoint speechocean762), never test.
    If `data.aligned_dev_dirs` is configured, a fourth loader over held-out
    MFA-aligned utterances is returned so the trainer can log boundary
    precision/recall/F1@20ms (MFA pseudo-gold) each epoch. Otherwise it is None.
    """
    hop_ms = int(cfg.model.get("output_hop_ms", BASE_HOP_MS))
    fe = WhisperFeatureExtractor.from_pretrained(cfg.model.name)
    data_cfg = cfg.data

    train_collator = CTCCollator(
        fe,
        sample_rate=data_cfg.sample_rate,
        output_hop_ms=hop_ms,
        augment=bool(data_cfg.get("augment", False)),
        speed_perturb=tuple(data_cfg.get("speed_perturb") or ()),
        spec_freq_masks=int(data_cfg.get("spec_freq_masks", 0)),
        spec_freq_width=int(data_cfg.get("spec_freq_width", 0)),
        spec_time_masks=int(data_cfg.get("spec_time_masks", 0)),
        spec_time_width=float(data_cfg.get("spec_time_width", 0.0)),
    )
    eval_collator = CTCCollator(
        fe,
        sample_rate=data_cfg.sample_rate,
        output_hop_ms=hop_ms,
    )

    train_ds = build_dataset("train", data_cfg.min_phone_accuracy, vocab)
    test_ds = build_dataset("test", data_cfg.min_phone_accuracy, vocab)

    dev_utts = int(data_cfg.get("dev_utts", 250) or 0)
    dev_idx, train_idx = speaker_disjoint_indices(
        train_ds["speaker"], dev_utts, int(data_cfg.get("dev_seed", 42))
    )
    dev_ds = train_ds.select(dev_idx)
    train_ds = train_ds.select(train_idx)
    dev_speakers = (
        len(set(dev_ds["speaker"])) if "speaker" in dev_ds.column_names else "?"
    )
    print(
        f"Speaker-disjoint dev: {len(dev_ds)} utts / {dev_speakers} held-out "
        f"speaker(s); training on {len(train_ds)}."
    )

    aligned_dirs = data_cfg.get("aligned_dirs", None)
    if aligned_dirs:
        parts = [_project_ctc(train_ds), *_load_aligned(aligned_dirs)]
        train_ds = concatenate_datasets(parts)
        print(
            f"Combined train corpus: {len(train_ds)} utts "
            f"(speechocean762 + {len(aligned_dirs)} aligned set(s))."
        )

    aligned_dev_loader = None
    aligned_dev_dirs = data_cfg.get("aligned_dev_dirs", None)
    if aligned_dev_dirs:
        aligned_dev_ds = concatenate_datasets(_load_aligned(aligned_dev_dirs))
        aligned_dev_loader = DataLoader(
            aligned_dev_ds,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            num_workers=cfg.training.num_workers,
            collate_fn=eval_collator,
            drop_last=False,
        )
        print(f"Aligned dev: {len(aligned_dev_ds)} utts (boundary metrics enabled).")

    def _make(ds, shuffle: bool, collator: CTCCollator) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=cfg.training.batch_size,
            shuffle=shuffle,
            num_workers=cfg.training.num_workers,
            collate_fn=collator,
            drop_last=shuffle,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=cfg.training.num_workers > 0,
        )

    return (
        _make(train_ds, True, train_collator),
        _make(dev_ds, False, eval_collator),
        _make(test_ds, False, eval_collator),
        aligned_dev_loader,
    )
